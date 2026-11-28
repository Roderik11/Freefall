#include "ocean_patch.hlsli"
#include "ocean_shade.hlsli"
#include "underwater.hlsli"
#include "water_ripples.hlsli"
#include "water_hulls.hlsli"
#include "water_screen_reflection.hlsli"
#include "river_ripples.hlsli"
#include "ocean_sea.hlsli"
// Both faces: from under the sea its surface is seen from below (PS, Snell's window). A back face seen from above is a
// crest folded over itself and is dropped, as the culling did before
// @RenderState(RenderTargets=1, CullMode=None)


// SampleNormal + SampleFoam merged into PS loop below

// ═══════════════════════════════════════════════════════════════════════
// HULL SHADER — screen-space adaptive tessellation
// ═══════════════════════════════════════════════════════════════════════

HullConstantOutput PatchConstantFunc(InputPatch<ControlPoint, 3> patch, uint patchID : SV_PrimitiveID)
{
    HullConstantOutput output;

    float3 p0 = patch[0].WorldPos;
    float3 p1 = patch[1].WorldPos;
    float3 p2 = patch[2].WorldPos;

    // Collapsed by a stitched edge (VS_Leaf), off screen or hidden behind the opaque scene — skip
    StructuredBuffer<OceanData> oceanData = ResourceDescriptorHeap[OceanDataIdx];
    if (DegeneratePatch(p0, p1, p2) || CullTriangle(p0, p1, p2, oceanData[patch[0].InstanceIdx].HiZSRV))
    {
        output.EdgeTess[0] = output.EdgeTess[1] = output.EdgeTess[2] = 0;
        output.InsideTess = 0;
        return output;
    }

    // By each edge's length in the world against a pixel's size there (WorldEdgeFactor)
    // Edge indices: edge[0] = opposite vertex 0 = edge(1,2)
    //               edge[1] = opposite vertex 1 = edge(0,2)
    //               edge[2] = opposite vertex 2 = edge(0,1)
    OceanData ocean = oceanData[patch[0].InstanceIdx];
    output.EdgeTess[0] = OceanEdgeFactor(p1, p2, ocean);
    output.EdgeTess[1] = OceanEdgeFactor(p2, p0, ocean);
    output.EdgeTess[2] = OceanEdgeFactor(p0, p1, ocean);

    output.InsideTess = (output.EdgeTess[0] + output.EdgeTess[1] + output.EdgeTess[2]) / 3.0;

    return output;
}

[domain("tri")]
[partitioning("fractional_odd")]
[outputtopology("triangle_cw")]
[outputcontrolpoints(3)]
[patchconstantfunc("PatchConstantFunc")]
ControlPoint HS(InputPatch<ControlPoint, 3> patch, uint cpID : SV_OutputControlPointID)
{
    return patch[cpID];
}

// ═══════════════════════════════════════════════════════════════════════
// DOMAIN SHADER — FFT texture displacement
// ═══════════════════════════════════════════════════════════════════════

struct DSOutput
{
    float4 Position : SV_POSITION;
    float3 WorldPos : TEXCOORD0;       // Displaced world position
    float4 UndisplacedXZ : TEXCOORD1;  // xy: pre-displacement XZ for PS texture sampling, z, w: the shore's damping of the
                                       // longest waves and the depth that sets each band's share of it (BandShoreAtten)
    float Depth : TEXCOORD2;
    nointerpolation uint InstanceIdx : TEXCOORD3;
    float4 SkyAmbient : TEXCOORD4;     // rgb: the sky's light on a level surface (SkyAmbient(up), the sky probe), constant per frame
};

[domain("tri")]
DSOutput DS(HullConstantOutput patchConstants,
            float3 bary : SV_DomainLocation,
            const OutputPatch<ControlPoint, 3> patch)
{
    DSOutput output;

    // Barycentric interpolation of world position. Precise: two patches that share an edge hold its ends in other slots,
    // and a multiply-add fused on one side and not the other would part them by a rounding (a crack between leaves)
    precise float3 worldPos = patch[0].WorldPos * bary.x
                            + patch[1].WorldPos * bary.y
                            + patch[2].WorldPos * bary.z;

    uint idx = patch[0].InstanceIdx;

    StructuredBuffer<OceanData> oceanData = ResourceDescriptorHeap[OceanDataIdx];
    OceanData ocean = oceanData[idx];

    // Camera distance for mip selection
    float3 camPos = ViewInverse[3].xyz;
    float camDist = length(worldPos - camPos);

    // The bands' displacement and near the shore the surf's (ocean_surf.hlsli, shared with the lip), the short ones
    // turned down in a hull's track (WakeCalmAt; the PS's bands likewise, and wake_draw.fx's SeaHeight)
    OceanShore shore;
    SurfWave surf;
    float3 displacement = OceanSurfaceDisplacement(ocean, worldPos.xz, camDist, WakeCalmAt(ocean, worldPos.xz), shore, surf);
    // The ships' waves round the camera (WakeAt: Graphics.WakeWaves), where this point of the sea ends up: the waves move
    // it sideways, metres in a storm, and the ships' waves (simulated in the world's xz round the hulls) read at the grid
    // point were drawn that far off the hull, wandering with the chop (a tester, 2026-11-22: "the intersection/displaced
    // area is moving around in rough weather"). wake_draw.fx's SeaHeight and the PS read them there too. The calm of a
    // hull's track stays at the grid point: it goes into the displacement itself, and its band is broad and soft
    // Toward a river's mouth they lie down with the sea (river_mouths.hlsli): the river's surface carries none
    displacement.y += WakeAt(ocean, worldPos.xz + displacement.xz).x
                    * (1.0 - RiverMouthWeight(ocean.MouthsSRV, ocean.MouthCount, ocean.MouthGateSRV, worldPos.xz));
    float3 displaced = worldPos + displacement;

    output.UndisplacedXZ = float4(worldPos.xz, shore.waveAtten, shore.shoreDepth);
    output.WorldPos = displaced;
    output.Position = mul(mul(float4(displaced, 1.0), View), Projection);
    output.Depth = output.Position.w;
    output.InstanceIdx = idx;
    output.SkyAmbient = float4(SkyAmbient(float3(0, 1, 0)), 1.0);

    return output;
}

// ═══════════════════════════════════════════════════════════════════════
// PIXEL SHADER — per-pixel normals from FFT slope maps
// ═══════════════════════════════════════════════════════════════════════

struct PSOutput
{
    float4 Color : SV_Target0;
};

// How far the surf's water must at least face the eye (the cosine of its normal's angle to the view): SeaSurfaceAt
static const float SURF_FACING = 0.15;

// The sea's surface at a pixel (ocean_sea.hlsli): the bands, the surf's warp, the ripples and the ships' waves made into
// the normal, the roughness and the foam's inputs. False where there is no sea to draw (outside the sea's mask or a
// river's cut, inside a hull, a fold of a crest, under a breaking lip): the forward pixel shader discards there, and the
// deferred sea's surface pass too. Everything after it is ShadeSea's
bool SeaSurfaceAt(DSOutput input, bool front, OceanData ocean, out SeaSurface s)
{
    s = (SeaSurface)0;
    float3 camPos = ViewInverse[3].xyz;

    if (OutsideSea(ocean, input.UndisplacedXZ.xy))
        return false;
    // Inside a ship's hull there is no sea (WaterHulls)
    if (InsideHull(ocean.HullsSRV, ocean.HullCount, input.WorldPos))
        return false;
    // A back face over the eye is the sea seen from under it; one under the eye is a fold of a choppy crest
    bool fromBelow = !front;
    if (fromBelow && camPos.y > input.WorldPos.y)
        return false;

    // Where a breaking lip stands, the lip pass (ocean_lip.fx) draws the strip ahead of the crest, the curl and a steep
    // face under it: this gentle face would stand in front of the tube. By the lip map (LipMapAt, decided once per frame)
    // and the blurred waves' phase (LipWave), as the lip pass reads them, so they meet. First, before the water's
    // shading: after the band loop it cost the shading of every pixel the lip covers (0.06 ms with a breaker in view)
    float2 worldXZ = input.UndisplacedXZ.xy;
    float shoreDepth = input.UndisplacedXZ.w;
    [branch]
    if (ocean.ShoreWarpSRV != 0 && shoreDepth < 1e3 && LipMapAt(ocean, worldXZ).x > LIP_MIN)
    {
        float lipPhase = LipPhase(LipWave(ocean, worldXZ));
        if (lipPhase > 0.08 && lipPhase < LIP_STRIP)
            return false;
    }

    float3 worldPos = input.WorldPos;
    // Where a river meets the sea (river_mouths.hlsli): how much of the river's water this is, 1 at its mouth's line,
    // where the river's own surface (water.fx) takes over. Everything below that the two shaders differ in goes from
    // the sea's to the river's by it, through the same functions the river draws with (river_ripples.hlsli), so the
    // line shows no change of water.
    // The mouth's record is read in each branch that wants it (RiverMouthAt), never held from here: loaded once up here
    // and kept through the shader it made every pixel of sea 1 ms slower over a screen of open sea, far from any river
    // (2026-11-26, ocean_system/overview.md §3e-2 "Cost")
    uint mouthIdx;
    float mouth = RiverMouthWeight(ocean.MouthsSRV, ocean.MouthCount, ocean.MouthGateSRV, worldXZ, mouthIdx);
    float2 gradX = ddx(worldXZ), gradY = ddy(worldXZ);
    float3 V = normalize(camPos - worldPos);
    float dist = distance(worldPos, camPos);

    // ── The bands at this water (ocean_shade.hlsli, shared with the lip) ──
    // The shore flattens each band's waves by its length (DS, BandShoreAtten): their slopes, crests and foam shrink with
    // them. Until 2026-10-18 only the heights did, and over the shelf a nearly flat sea was shaded as the full open-sea chop
    float shoreAtten = input.UndisplacedXZ.z;
    float calm = WakeCalmAt(ocean, worldXZ);   // a hull's track (Graphics.WakeWaves): the short waves turned down
    // With the slopes for the scene reflection's look-up only where it runs (water_screen_reflection.hlsli): a sample a band
    OceanBands bands = SampleOceanBands(ocean, worldXZ, shoreAtten, shoreDepth, calm, ocean.NearestDepthSRV != 0);
    WaterSlopes slopes = bands.slopes;
    float waveHeight = bands.waveHeight;
    SurfWave surfWave = bands.surf;

    // The DS's depth limit flattens the shoaled crests (DepthLimit): their slopes with them
    if (ocean.ShoreWarpSRV != 0 && shoreDepth < 1e3)
    {
        float capSlope;
        waveHeight = DepthLimit(waveHeight, shoreDepth, capSlope);
        slopes.mean *= capSlope;
        slopes.variance *= capSlope * capSlope;
        bands.look.mean *= capSlope;
        bands.look.variance *= capSlope * capSlope;
    }

    // Toward a river's mouth the river's ripples: the simulation's two finest bands drifting out with its current
    float resolvedTotal = bands.resolvedTotal;
    float riverResolved = 0.0;
    [branch]
    if (mouth > 0.0 && ocean.SlopeSRV != 0 && ocean.NumBands > 0)
    {
        RiverMouth river = RiverMouthAt(ocean.MouthsSRV, mouthIdx);
        RiverFlow riverFlow = RiverFlowAt(river.Seaward, 0.0, river.FlowSpeed, river.Time, true);
        Texture2DArray<float4> riverSlopes = ResourceDescriptorHeap[ocean.SlopeSRV];
        StructuredBuffer<float> riverTiles = ResourceDescriptorHeap[ocean.TileScalesSRV];
        uint bandB = ocean.NumBands - 1, bandA = max(ocean.NumBands, 2u) - 2u;     // C# WaterBody.RippleBands
        RiverRipples ripples = SampleRiverRipples(riverSlopes, OceanSampler, worldXZ, gradX, gradY, riverFlow, true, 0.0,
            river.RippleStrength, river.RippleSize, riverTiles[bandA], riverTiles[bandB], bandA, bandB, WATER_LOOKUP_BIAS, calm);
        slopes.mean = lerp(slopes.mean, ripples.slopes.mean, mouth);
        slopes.variance = lerp(slopes.variance, ripples.slopes.variance, mouth);
        bands.look.mean = lerp(bands.look.mean, ripples.look.mean, mouth);
        bands.look.variance = lerp(bands.look.variance, ripples.look.variance, mouth);
        riverResolved = ripples.resolvedTotal;
    }

    // What moves in the water round the camera ripples it (WaterRipples): rings, wakes, the steps of a wader
    float rippleHeight, rippleFoam;
    float2 ripple = RippleSlope(ocean.RipplesSRV, ocean.RipplesOrigin, ocean.RipplesSpan, worldPos.xz, rippleHeight, rippleFoam);
    slopes.mean += ripple;
    // The ships' waves (Graphics.WakeWaves): their slopes, and the white water they made (with the foam below)
    float4 wake = WakeAt(ocean, worldPos.xz);   // where the point is drawn, as the DS raised it (not the grid's worldXZ)
    wake *= 1.0 - mouth;                        // they lie down toward a river's mouth with the sea (DS)
    slopes.mean += wake.yz;
    // Both simulated on grids metres across, smooth over a few pixels: they bend the scene reflection's look-up too
    bands.look.mean += ripple + wake.yz;

    float3 N = normalize(float3(-slopes.mean.x, 1.0, -slopes.mean.y));
    // In the surf the swell's slopes, steepened through the shore's warp, can face away from a low eye on water it sees
    // (the back of a bore from in front of it: the grid's coarse surface faces the eye there, the slopes' normal does
    // not). Its mirror then fell under the horizon and a dark crease ran along the bore (user, 2026-10-19: "that crease
    // is just the shading", fine from behind). There the normal leans toward the eye until it faces it a little; over
    // the open sea the backs of waves facing away keep their dark mirror
    float facing = SURF_FACING * (1.0 - smoothstep(1.5, 4.0, shoreDepth)) * (1.0 - mouth);   // not a river's water
    float rawNdotV = dot(N, V);
    if (!fromBelow && facing > 0.0 && rawNdotV < facing)
        N = normalize(N + (facing - rawNdotV) * V);
    // The ripples under a pixel fill the roughness up to the wind's (Cox-Munk) less what the bands resolve; in a hull's
    // track they are what the hull smoothed first, so the calm takes its share of them too. Without it the track's
    // turned-down bands came back as unresolved roughness, and in a gale the smooth band shone as a white sheen
    float unresolved = WaterUnresolvedVariance(resolvedTotal);
    unresolved = max(unresolved * (1.0 - CALM_MOST * calm), 0.003);
    unresolved = lerp(unresolved, WaterUnresolvedVariance(riverResolved), mouth);

    // What the shading takes from the waves (ShadeSea)
    s.xz = worldXZ;
    s.viewDepth = input.Depth;
    s.shoreDepth = shoreDepth;
    s.N = N;
    s.alpha = WaterAlpha(slopes, unresolved);
    s.H = max(0.0, waveHeight);
    s.lookN = normalize(float3(-bands.look.mean.x, 1.0, -bands.look.mean.y));
    s.lookAlpha = WaterAlpha(bands.look, WATER_STILL_VARIANCE);
    float crestRise = smoothstep(CREST_GLOW_HEIGHT * 0.25, CREST_GLOW_HEIGHT, bands.windHeight);
    s.crestRise = crestRise * crestRise;
    s.capFoam = saturate(bands.capFoam);
    // The whitecaps, and the surf's white water from the waves themselves (ocean_shade.hlsli, shared with the lip)
    s.whitecap = OceanWhitecap(bands, dist);
    s.surfFoam = SurfWhiteWater(ocean, bands, shoreDepth, dist, s.surfTrail);
    // The white water the ships churned and their waves broke (WakeWaves), drawn as the surf's: lumps eroded into
    // bubbles, and a web as it thins. Cut flat from the lace texture it read as a band of white paint (2026-11-21)
    s.surfFoam = max(s.surfFoam, saturate(WakeFoamAt(ocean, worldPos.xz)));
    // The swash's cycle on a beach (the arriving wave's phase, as SwashLevel): its run-up, its backwash's film, its rise
    s.rise = 1.0;
    if (ocean.ShoreWarpSRV != 0)
    {
        float2 share = SurfShare(surfWave);
        s.advancing = SwashAdvancing(surfWave.phase.x) * share.x + SwashAdvancing(surfWave.phase.y) * share.y;
        float age0 = SwashBackwash(surfWave.phase.x), age1 = SwashBackwash(surfWave.phase.y);
        s.fresh = (age0 < 0.0 ? 0.0 : 1.0 - smoothstep(0.1, 0.9, age0)) * share.x
                + (age1 < 0.0 ? 0.0 : 1.0 - smoothstep(0.1, 0.9, age1)) * share.y;
        s.rise = SwashRise(surfWave.phase.x) * share.x + SwashRise(surfWave.phase.y) * share.y;
    }
    s.heading = SurfHeading(surfWave);
    s.rippleLen = length(ripple);
    s.rippleFoam = rippleFoam;
    s.footprint = SurfFoamFootprint(worldXZ);
    s.mouth = mouth;
    s.mouthIdx = mouthIdx;
    s.fromBelow = fromBelow;
    return true;
}

// The sea in one pass: its surface and its shading at each pixel the surface covers
PSOutput PS(DSOutput input, bool front : SV_IsFrontFace)
{
    PSOutput output;
    StructuredBuffer<OceanData> oceanData = ResourceDescriptorHeap[OceanDataIdx];
    OceanData ocean = oceanData[input.InstanceIdx];
    SeaSurface s;
    if (!SeaSurfaceAt(input, front, ocean, s))
        discard;
    output.Color = float4(ShadeSea(ocean, s, input.Position.xy, ShadowMapIdx), 1.0);
    return output;
}

// The deferred sea's surface pass (Graphics.OceanQuadtree, OceanRenderer.Deferred): the surface into the sea's G-buffer,
// shaded after by ocean_shade_cs.hlsl
SeaGBuffer PS_Surface(DSOutput input, bool front : SV_IsFrontFace)
{
    StructuredBuffer<OceanData> oceanData = ResourceDescriptorHeap[OceanDataIdx];
    OceanData ocean = oceanData[input.InstanceIdx];
    SeaSurface s;
    if (!SeaSurfaceAt(input, front, ocean, s))
        discard;
    return PackSea(s, input.WorldPos.xz);
}

// ═══════════════════════════════════════════════════════════════════════
// SHADOW PASS — tessellated, FFT displacement only
// ═══════════════════════════════════════════════════════════════════════

struct ShadowDSOutput { float4 Position : SV_POSITION; };

[domain("tri")]
[partitioning("fractional_odd")]
[outputtopology("triangle_cw")]
[outputcontrolpoints(3)]
[patchconstantfunc("PatchConstantFunc")]
ControlPoint HS_Shadow(InputPatch<ControlPoint, 3> patch, uint cpID : SV_OutputControlPointID)
{
    return patch[cpID];
}

[domain("tri")]
ShadowDSOutput DS_Shadow(HullConstantOutput patchConstants,
                         float3 bary : SV_DomainLocation,
                         const OutputPatch<ControlPoint, 3> patch)
{
    ShadowDSOutput output;

    float3 worldPos = patch[0].WorldPos * bary.x
                    + patch[1].WorldPos * bary.y
                    + patch[2].WorldPos * bary.z;

    StructuredBuffer<OceanData> oceanData = ResourceDescriptorHeap[OceanDataIdx];
    OceanData ocean = oceanData[patch[0].InstanceIdx];

    // Without the surf's warp: the sun's shadow of the water near the coast is the open sea's
    SurfWave surf;
    float3 displacement = SampleDisplacement(ocean, worldPos.xz, 1.0, 0.0, 1.0, 1e4, 0.5, false, 0.0, surf);
    float3 displaced = worldPos + displacement;

    output.Position = mul(mul(float4(displaced, 1.0), View), Projection);
    return output;
}

// ═══════════════════════════════════════════════════════════════════════
technique11 GBuffer
{
    pass Forward
    {
        SetVertexShader(CompileShader(vs_6_6, VS_Leaf()));
        SetHullShader(CompileShader(hs_6_6, HS()));
        SetDomainShader(CompileShader(ds_6_6, DS()));
        SetPixelShader(CompileShader(ps_6_6, PS()));
    }
}
