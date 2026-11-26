#include "ocean_patch.hlsli"
#include "ocean_shade.hlsli"
#include "underwater.hlsli"
#include "water_ripples.hlsli"
#include "water_hulls.hlsli"
#include "water_screen_reflection.hlsli"
#include "river_ripples.hlsli"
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

// How far the surf's water must at least face the eye (the cosine of its normal's angle to the view): PS below
static const float SURF_FACING = 0.15;

PSOutput PS(DSOutput input, bool front : SV_IsFrontFace)
{
    PSOutput output;

    float3 camPos = ViewInverse[3].xyz;

    StructuredBuffer<OceanData> oceanData = ResourceDescriptorHeap[OceanDataIdx];
    OceanData ocean = oceanData[input.InstanceIdx];

    if (OutsideSea(ocean, input.UndisplacedXZ.xy))
        discard;
    // Inside a ship's hull there is no sea (WaterHulls)
    if (InsideHull(ocean.HullsSRV, ocean.HullCount, input.WorldPos))
        discard;
    // A back face over the eye is the sea seen from under it; one under the eye is a fold of a choppy crest
    bool fromBelow = !front;
    if (fromBelow && camPos.y > input.WorldPos.y)
        discard;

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
            discard;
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
    // How much sky this pixel of sea sees past the terrain (per pixel, as water.fx: per vertex, corners on land darkened the coast).
    // The terrain only: the sky captures' 16 lookups per pixel cost 0.29 ms where the sea fills the view (the coast),
    // and over open water little but a pier stands in the sky's way
    float skyVisible = SkyVisibilityWith(worldPos, float3(0, 1, 0), 1.0);
    [branch]
    if (mouth > 0.0)
        skyVisible = lerp(skyVisible, SkyVisibility(worldPos, float3(0, 1, 0)), mouth);   // the river's: the captures too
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
            river.RippleStrength, river.RippleSize, riverTiles[bandA], riverTiles[bandB], bandA, bandB, WATER_LOOKUP_BIAS);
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
    float alpha = WaterAlpha(slopes, unresolved);

    float NdotV = saturate(dot(N, V));

    // ── Sun vectors ──
    float3 sunDir = normalize(ocean.SunDirection);
    float3 L = normalize(-sunDir);
    float NdotL = saturate(dot(N, L));
    // The directional light (sun or moon) in the older units, pre-exposed: what a white Lambert surface facing it
    // sends back, as in the deferred light (E / π). The specular BRDF takes the illuminance itself (× π): until
    // 2026-10-17 it got this radiance, and the water's sun was π times weaker than the deferred one.
    float3 sunRadiance = ocean.SunColor * ocean.SunIntensity * SunLightScale;
    sunRadiance *= CloudBeam(OceanSampler, worldPos - camPos, L);     // the clouds' beam: no glint under a deck
    // The cascades, and the terrain's shadow past them (a headland the sun stands behind), as the deferred light has them
    sunRadiance *= min(WaterSunShadow(ShadowMapIdx, worldPos - camPos, input.Position.xy), TerrainLightShadow(worldPos, L));
    sunRadiance *= TerrainOpen(worldPos, float3(0, 1, 0));   // a sea cave under a hill: no sun, whatever the shadow map holds

    // ── Seen from under the surface (the eye in the sea): Snell's window onto the air above, bent by the waves, and past it
    // the sea below mirrored (underwater.hlsli). The underwater pass fades it over the way through the water to it ──
    if (fromBelow)
    {
        float3 above = 0;
        if (ocean.CompositeSRV != 0)
        {
            Texture2D<float4> snapshot = ResourceDescriptorHeap[ocean.CompositeSRV];
            float2 bent = saturate(input.Position.xy * ocean.InvViewportSize - N.xz * 0.06);
            above = snapshot.SampleLevel(AtmosphereLinearClamp, bent, 0).rgb;
        }
        float visibility = ocean.UnderwaterVisibility > 0.0 ? ocean.UnderwaterVisibility : ocean.ShoreFadeDepth;
        float3 seaLight = WaterInscatter(ocean.OceanColor, sunRadiance, saturate(L.y), input.SkyAmbient.rgb * skyVisible,
                                         0.0, -V, ocean.ShallowColor, visibility);
        output.Color = float4(max(WaterUnderside(N, V, above, seaLight), 0.0), 1.0);
        return output;
    }

    float H = max(0.0, waveHeight);

    // ── Base color: dark deep ocean ──
    float depthBlend = saturate(dist / 4000.0);
    float3 baseColor = lerp(ocean.OceanColor, ocean.DeepColor, depthBlend);

    // ── Subsurface scattering ──
    float3 bubbleColor = float3(0.0, 0.008, 0.006);

    float k1 = 0.3 * H * pow(saturate(dot(L, -V)), 4.0)
             * pow(0.5 - 0.5 * dot(L, N), 3.0);
    float k2 = 0.1 * NdotV * NdotV;
    float k3 = 0.08 * NdotL;

    float3 scatter = ((k1 + k2) * baseColor + k3 * baseColor + 0.02 * bubbleColor) * sunRadiance
                   + baseColor * WaterSkyIrradiance(input.SkyAmbient.rgb * skyVisible) * 0.1;   // light from the sky above, too
    [branch]
    if (mouth > 0.0)
        scatter = lerp(scatter, RiverScatter(RiverMouthAt(ocean.MouthsSRV, mouthIdx).WaterColor, NdotV, NdotL, sunRadiance,
                                             input.SkyAmbient.rgb * skyVisible), mouth);

    // ── Reflectance, sky reflection and sun glint: shared with lakes and rivers (water_common.fx) ──
    // All from the mean normal and the slope variance under the pixel: no distance ramps.
    float F = WaterSpecularReflectance(NdotV, alpha);
    float3 reflectColor = WaterSkyReflection(V, N, alpha) * skyVisible;   // no sky to mirror under a cliff
    float3 specular = WaterSunSpecular(N, V, L, sunRadiance * 3.14159, alpha);

    // What stands round the sea where it is on the screen, over the sky's reflection, as on lakes and rivers
    // (water_screen_reflection.hlsli): coasts, cliffs, piers and ships. The trace starts at the wave along the mirror ray of
    // the waves' slopes over ~4 × 4 pixels (and the ripples' and the ships' waves), so what it finds tears with the waves;
    // what the snapshot shows under the still sea's level is the seabed, never mirrored. Blurred by the bands' finer slopes
    // alone, as the lakes' (user, 2026-11-13: the shading's Cox-Munk share "overblurred WAY too much")
    if (ocean.NearestDepthSRV != 0)
    {
        WaterScreenInputs screen;
        screen.DepthSRV = ocean.DepthGBufferSRV;
        screen.CompositeSRV = ocean.CompositeSRV;
        screen.NearestDepthSRV = ocean.NearestDepthSRV;
        screen.NearestDepthMips = ocean.ReflectionMips & 0xFF;
        screen.SceneColourSRV = ocean.SceneColourSRV;
        screen.SceneColourMips = (ocean.ReflectionMips >> 8) & 0xFF;
        screen.InvViewportSize = ocean.InvViewportSize;
        float3 look = normalize(float3(-bands.look.mean.x, 1.0, -bands.look.mean.y));
        float4 scene = WaterScreenReflection(screen, worldPos - camPos, ocean.OceanPlaneY - camPos.y, V, look,
                                             WaterAlpha(bands.look, WATER_STILL_VARIANCE));
        reflectColor = lerp(reflectColor, scene.rgb, scene.a);
    }

    // ── Water column: what is seen through the surface ──
    // pathLen  = distance the view ray travels under water before it hits the scene (depth buffer)
    // bedDepth = vertical water depth right under this pixel (terrain heightmap, view independent)

    // Terrain seabed. Its geometry and heightmap stop at the terrain border while the sea goes on, so
    // everything derived from it is faded out across the border (seabedFade) to avoid a straight seam:
    // show-through over the last 60 m inside, the heightmap depth over the first 150 m outside.
    float terrainDepth = 1000.0;
    float stillDepth = 1000.0;      // depth below the undisturbed sea level (no waves, no surge)
    float seabedFade = 1.0;
    float shallowFade = 0.0;
    float2 terrainSize = float2(ocean.TerrainSizeX, ocean.TerrainSizeZ);
    float2 clampedUV = 0.5;
    if (ocean.TerrainPages != 0)
    {
        float2 terrainUV = (worldPos.xz - float2(ocean.TerrainOriginX, ocean.TerrainOriginZ)) / terrainSize;
        clampedUV = clamp(terrainUV, 0.002, 0.998);
        float outside = length((terrainUV - clampedUV) * terrainSize);
        float2 toBorder = min(clampedUV, 1.0 - clampedUV) * terrainSize;

        seabedFade = smoothstep(0.0, 60.0, min(toBorder.x, toBorder.y));
        if (outside < 150.0)
        {
            float h = OceanTerrainHeight01(ocean.TerrainPages, clampedUV);
            float terrainY = ocean.TerrainBaseY + h * ocean.MaxTerrainHeight;
            terrainDepth = worldPos.y - terrainY;
            stillDepth = ocean.OceanPlaneY - terrainY;
            // The turquoise shelf is wherever the seabed is shallow (no floor rule since 2026-10-19, as in the DS)
            shallowFade = 1.0 - smoothstep(0.0, 150.0, outside);
            // Under the land: where the terrain stands more than 3 m above the still sea (far past any wave's run-up)
            // the sea shows only where the terrain does not cover what is under it, a sea cave under a hill or a
            // terrain hole. That is no beach: read as one, it was a sheet of "shore" foam. Open water there
            if (stillDepth < -3.0)
            {
                terrainDepth = 1000.0;
                stillDepth = 1000.0;
                shallowFade = 0.0;
            }
        }
    }

    // A ship's hull seen through the water fades within a metre of it (water_hulls.hlsli)
    // Toward a river's mouth the water is the river's: its clarity, its tint over the bed, its bending of the view
    float3 shallowColor = ocean.ShallowColor;
    float visibility = ocean.ShoreFadeDepth, refraction = ocean.RefractionStrength, columnFade = seabedFade;
    [branch]
    if (mouth > 0.0)
    {
        RiverMouth river = RiverMouthAt(ocean.MouthsSRV, mouthIdx);
        shallowColor = lerp(shallowColor, river.ShallowColor, mouth);
        visibility = lerp(visibility, river.Visibility, mouth);
        refraction = lerp(refraction, river.RefractionStrength, mouth);
        columnFade = lerp(columnFade, 1.0, mouth);
    }
    float clarity = WaterVisibilityOverHulls(ocean.HullsSRV, ocean.HullCount, ocean.DepthGBufferSRV, OceanSampler,
        input.Position.xy * ocean.InvViewportSize, input.Depth, dist, worldPos, V, visibility);
    WaterColumn column = GetWaterColumn(OceanSampler, ocean.DepthGBufferSRV, ocean.CompositeSRV,
        input.Position.xy * ocean.InvViewportSize, input.Depth, dist, abs(camPos.y - worldPos.y), N,
        refraction, scatter, shallowColor, clarity, columnFade);
    float3 body = column.body;
    float edgeFade = column.edgeFade;
    float pathLen = column.pathLen;
    float bufDepth = column.bufDepth;

    // Vertical water depth under the pixel: heightmap where there is one, depth buffer otherwise
    float bedDepth = (terrainDepth < 999.0) ? terrainDepth : bufDepth;

    // Light scattered back from a bright shallow bed: the turquoise shelf along the coast
    float3 skyAmbient = input.SkyAmbient.rgb * skyVisible;
    float shallow = exp(-max(bedDepth, 0.0) / max(0.01, ocean.ShoreFadeDepth)) * saturate(pathLen);
    shallow *= (ocean.TerrainPages != 0) ? shallowFade : 1.0;
    float3 shallowLight = ocean.ShallowColor * (sunRadiance * saturate(L.y) + WaterSkyIrradiance(skyAmbient)) * 0.08 * shallow;
    [branch]
    if (mouth > 0.0)
    {
        RiverMouth river = RiverMouthAt(ocean.MouthsSRV, mouthIdx);
        shallowLight = lerp(shallowLight, RiverShallowLight(river.ShallowColor, river.Visibility, bufDepth, pathLen,
                                                            sunRadiance, saturate(L.y), skyAmbient), mouth);
    }
    body += shallowLight;

    // Light through the crests: a wind wave's crest is a thin wall of water. Sky light (and the sun's, strongest when
    // looking toward it) entering its back and top scatters through it toward the eye, tinted by what ~1.5 m of water
    // lets through (ShallowColor is its per-metre transmittance): the teal glow of a storm sea's crests. It grows with the
    // crest's height above the mean (wind sea only: the long swell is thick) and on faces seen at a slant. Under a storm
    // sky the sun-only term above (k1) left the whole sea a dark sky mirror.
    float crestRise = smoothstep(CREST_GLOW_HEIGHT * 0.25, CREST_GLOW_HEIGHT, bands.windHeight);
    crestRise *= crestRise;
    float slant = 1.0 - NdotV;
    float3 throughCrest = pow(max(ocean.ShallowColor, 0.02), 2.5);
    throughCrest = lerp(dot(throughCrest, float3(0.2126, 0.7152, 0.0722)), throughCrest, 0.7);   // storm water is murky
    float3 crestLight = skyAmbient + sunRadiance * (0.2 + 3.0 * pow(saturate(dot(L, -V)), 4.0));
    body += crestLight * throughCrest * (CREST_GLOW * crestRise * lerp(0.3, 1.0, slant * slant)) * skyVisible * (1.0 - mouth);

    // Under a whitecap the water is full of the air the breaking crest carried down: the bubbles scatter the light
    // back up, pale turquoise water under the foam and behind it that lasts as long as the whitecap band's foam does
    // (its foam is the measure, as for the whitecaps below)
    body += (skyAmbient + sunRadiance * 0.3) * throughCrest * (AERATION * saturate(bands.capFoam)) * skyVisible * (1.0 - mouth);

    // ── Combine lighting ──
    float3 color = (1.0 - F) * body + (specular + F * reflectColor) * edgeFade;
    color = max(0.0, color);

    // ── Foam ──
    // Open water: foam's opacity comes straight from the bands' Jacobian foam, as in the reference implementation (the
    // GarrettGunnell port, 2026-02-28). From 2026-10-04 it went through the shore's coverage path below (eroded by the
    // cells, a soft fill past 150 m), which turned saturated foam into solid white sheets with holes and far foam into
    // blobs (user, 2026-10-18). With a wind sea the coarsest wind band's foam is the mask of where the whitecaps are,
    // and inside it the finer bands' crests, squeezed right now, raise the opacity: the small waves' crests light up
    // in the whitecap and move with it, and as the whitecap fades only they remain, a lace of the sea's own pattern
    // (the user's idea, 2026-10-18). Outside a whitecap they show nothing: on their own the finer bands' foam came up
    // as random blobs where no visible crest is. Without wind bands every band's foam is summed as in the reference.
    // The foam lives in mipmapped textures, so far away it averages out instead of aliasing.
    float t = ocean.WaveTime;
    // The whitecaps, and the surf's white water from the waves themselves (ocean_shade.hlsli, shared with the lip)
    float whitecap = OceanWhitecap(bands, dist);
    float surfTrailWeb;     // how much thinning trail there is, for the web (below)
    float surfFoam = SurfWhiteWater(ocean, bands, shoreDepth, dist, surfTrailWeb);
    // The white water the ships churned and their waves broke (WakeWaves), drawn as the surf's: lumps eroded into
    // bubbles, and a web as it thins. Cut flat from the lace texture it read as a band of white paint (2026-11-21)
    float wakeFoam = saturate(WakeFoamAt(ocean, worldPos.xz));
    surfFoam = max(surfFoam, wakeFoam);
    // No web where it thins: the surf's web (and its lumps' streaks, which the same trail value turns on) are drawn out
    // along the surf's heading, and in the open sea that heading is the chop's, turning every metre in a storm. Stretched
    // along it the web's cells lay in whorls of fine lines and pixel grain all over the ships' white water (user,
    // 2026-11-22: "the whitewater in the back looks like swirled pixelnoise"; "there is a local water sim for the ship
    // waves... isnt that drawing something on top": its foam was the input, the web drawn on it the pattern). The lumps
    // erode its thin edges on their own. (Until then: wakeFoam × (1 − smoothstep(0.3, 0.8, wakeFoam)) × 1.5 into the trail.)

    // The waterline: foam gathers where the water meets the sand, a rock or a pier, a ragged band that swells and pinches
    // along the coast; on a beach the swash's edge, crisp as a bore runs up and thinner as it drains. Everything below
    // builds a COVERAGE value, eroded by a cellular foam texture so the edge breaks up into bubbles.
    float coverage = 0.0;
    float foamTex = 0.5;
    float laceTex = 0.5;
    float streakFoam = 0.0;
    SurfFoamMass surfMass = (SurfFoamMass)0;     // the surf's white water as a mass of lumps (ocean_shade.hlsli)
    surfMass.height = 0.5;
    surfMass.cover = saturate((surfFoam * 1.3 - 0.5) * 2.0);
    float surfFootprint = SurfFoamFootprint(input.UndisplacedXZ.xy);
    if (ocean.NoiseSRV != 0)
    {
        Texture2D<float4> noiseTex = ResourceDescriptorHeap[ocean.NoiseSRV];
        float frontBroad = noiseTex.SampleLevel(OceanSampler, worldPos.xz * 0.045 + t * 0.004, 0).r;
        float frontFine = noiseTex.SampleLevel(OceanSampler, worldPos.xz * 0.21 - t * 0.006, 0).a;
        float edgeWidth = lerp(0.4, 2.4, saturate((frontBroad - 0.3) / 0.4)) * lerp(0.7, 1.3, frontFine);

        // The beach's steepness from the heightmap, over a 3 m baseline so it stays smooth: it converts the edge's width
        // along the beach into water depth, so the edge is as wide on a steep shore as on a flat one
        float beachSlope = 0.1;
        float2 downhill = float2(0.0, 1.0);
        float laceDepth = min(bedDepth, bufDepth);
        bool hasBeach = ocean.TerrainPages != 0 && terrainDepth < 999.0;
        if (hasBeach && laceDepth < 1.0)
        {
            float2 slopeStep = 3.0 / terrainSize;
            float2 uphill = float2(
                OceanTerrainHeight01(ocean.TerrainPages, clampedUV + float2(slopeStep.x, 0))
              - OceanTerrainHeight01(ocean.TerrainPages, clampedUV - float2(slopeStep.x, 0)),
                OceanTerrainHeight01(ocean.TerrainPages, clampedUV + float2(0, slopeStep.y))
              - OceanTerrainHeight01(ocean.TerrainPages, clampedUV - float2(0, slopeStep.y)));
            float steepness = length(uphill);
            downhill = -uphill / max(steepness, 1e-6);
            beachSlope = clamp(steepness * ocean.MaxTerrainHeight / 6.0, 0.03, 1.0);
        }
        static const float LaceWidth = 0.45;     // meters along the beach, before the variation (0.7 until 2026-10-19)
        float lace = 1.0 - smoothstep(0.0, min(LaceWidth * edgeWidth * beachSlope, 0.7), laceDepth);

        // On a beach the edge goes by the swash's cycle (the arriving wave's phase, as SwashLevel): crisp on the run-up,
        // thinner while the water drains. Objects standing in deeper water keep their lace.
        if (ocean.ShoreWarpSRV != 0 && hasBeach)
        {
            float2 share = SurfShare(surfWave);
            float advancing = SwashAdvancing(surfWave.phase.x) * share.x + SwashAdvancing(surfWave.phase.y) * share.y;
            float onBeach = 1.0 - smoothstep(0.0, 0.5, bedDepth);
            lace *= lerp(1.0, lerp(0.45, 1.0, advancing), onBeach);
        }

        // Stays below full coverage so the foam texture always breaks it up
        coverage = saturate(lace * 0.8 * ocean.ShoreFoam);

        // Foam texture: the foam's cells where the surface's water rests (OceanFoamCells)
        float2 foamPos = input.UndisplacedXZ.xy;
        float cells2;
        foamTex = OceanFoamCells(noiseTex, foamPos, t, cells2);
        [branch]
        if (surfFoam > 0.001)
            surfMass = SurfFoamLook(noiseTex, foamPos, t, surfFoam, surfTrailWeb, SurfHeading(surfWave), dist, surfFootprint);

        // The waterline's foam is fine: a ragged line of small bubbles (0.3 to 0.6 m), not the coarse cells above. Cut by
        // those it broke into round clusters along the edge like paw prints (user, 2026-10-19)
        float fine1 = noiseTex.SampleLevel(OceanSampler, foamPos * 1.75 - t * float2(0.013, 0.004), 0).g;
        float fine2 = noiseTex.SampleLevel(OceanSampler, foamPos * 3.7 + t * float2(0.009, 0.011), 0).g;
        laceTex = lerp(saturate((fine1 * 0.55 + fine2 * 0.45 - 0.15) / 0.6), 0.5, saturate(dist / 45.0));

        // The web (FoamWeb): the net of bubble films foam breaks into as it thins, where and when the waves leave thin
        // foam: the film of each wave's backwash draining off the sand, strongest at the top of its run-up and gone by
        // the time the next bore arrives, and the thinning trail behind the surf's broken crests. Its look only is
        // made up; until 2026-10-19 a clock decided when it showed too, and it went with the clock that day. Only near
        // the camera: far away the cells would only alias
        float film = 0.0;
        float rise = 1.0;
        if (ocean.ShoreWarpSRV != 0 && hasBeach)
        {
            float2 share = SurfShare(surfWave);
            float age0 = SwashBackwash(surfWave.phase.x), age1 = SwashBackwash(surfWave.phase.y);
            float fresh = (age0 < 0.0 ? 0.0 : 1.0 - smoothstep(0.1, 0.9, age0)) * share.x
                        + (age1 < 0.0 ? 0.0 : 1.0 - smoothstep(0.1, 0.9, age1)) * share.y;
            film = fresh * (1.0 - smoothstep(0.0, max(0.15, ocean.ShoreSurge * 1.5), bedDepth));   // in thin water only
            rise = SwashRise(surfWave.phase.x) * share.x + SwashRise(surfWave.phase.y) * share.y;
        }
        float webAmount = max(film, surfTrailWeb) * (1.0 - saturate(dist / 150.0));
        if (webAmount > 0.01)
        {
            // It floats on the water: the backwash's film is carried down the beach as the water drains and back up with
            // the next bore (a bounded shift that follows the swash, so a flow that bends along the coast cannot shear
            // it), the trail's is stretched along the waves' heading
            bool backwash = film >= surfTrailWeb;
            float2 flowDir = backwash ? downhill : SurfHeading(surfWave);
            float swashZone = 1.0 - smoothstep(0.0, 2.0 * SWASH_DEPTH, stillDepth);
            float waterTravel = min(2.0 * ocean.ShoreSurge / beachSlope, 8.0) * 0.6 * swashZone;
            float2 webBase = foamPos - flowDir * (backwash ? waterTravel * (1.0 - rise) : 0.0);

            const float webCellSize = 0.95;    // meters across a cell (before stretching and merging)
            const float webStretch = 2.0;      // cells are this much longer along the flow
            const float webRate = 0.9;         // how fast the cell points drift (radians per second of wave time)
            const float webDrop = 0.33;        // a fixed third of the points retired, for uneven cell sizes

            // Bend the space first: a large slow warp squeezes some regions and opens others (uneven cell sizes), a
            // medium one curves the strands, a little fine wobble roughens them
            float2 warpUV = webBase * 0.19;
            float2 bigWarp = float2(noiseTex.SampleLevel(OceanSampler, warpUV * 0.31 + 0.27, 0).r,
                                    noiseTex.SampleLevel(OceanSampler, warpUV * 0.31 + 0.83, 0).r) - 0.5;
            float2 warp = float2(noiseTex.SampleLevel(OceanSampler, warpUV + t * 0.006, 0).r,
                                 noiseTex.SampleLevel(OceanSampler, warpUV + 0.43 - t * 0.005, 0).r) - 0.5;
            float2 wobble = float2(noiseTex.SampleLevel(OceanSampler, warpUV * 2.9 + 0.11, 0).a,
                                   noiseTex.SampleLevel(OceanSampler, warpUV * 2.9 + 0.71, 0).a) - 0.5;
            float2 webPos = webBase + bigWarp * 4.5 + warp * 1.8 + wobble * 0.12;

            // A soft mask, 1 on a strand's centre line, swelling into knots where cells meet (thin hard lines of even
            // brightness read as drawn cracks), with a finer, fainter web inside the cells
            float2 web = FoamWeb(webPos / webCellSize, flowDir, webStretch, t * webRate, webDrop);
            float webLace = saturate(1.0 - web.x / (0.09 + 0.17 * smoothstep(0.4, 0.9, web.y)));
            float2 fine = FoamWeb(webPos / (webCellSize * 0.4) + 17.3, flowDir, webStretch, t * webRate * 1.3, webDrop);
            webLace = max(webLace, saturate(1.0 - fine.x / 0.11) * 0.6 * smoothstep(0.2, 0.55, web.x));

            // Patchy: it thins out and tears open in places instead of covering the water evenly
            float patches = noiseTex.SampleLevel(OceanSampler, webBase * 0.06 - t * 0.004, 0).b;
            webLace *= lerp(0.25, 1.0, smoothstep(0.38, 0.62, patches));

            // Strands are made of bubbles: the fine cells erode the soft mask, so the cores stay solid and the edges
            // break into ragged clusters (cells ~7 cm; flattened before they start to shimmer)
            float bubbles = noiseTex.SampleLevel(OceanSampler, webBase * 1.75 - t * float2(0.013, 0.004), 0).g;
            bubbles = lerp(saturate((bubbles - 0.15) / 0.55), 0.5, saturate(dist / 45.0));
            float webFoam = saturate((webLace * 1.35 - (1.0 - bubbles) * 0.75) * 2.2);

            // Translucent filaments, lightly broken up by the fine cells
            streakFoam = webFoam * webAmount * 0.85 * lerp(0.75, 1.0, cells2) * ocean.ShoreFoam;
        }
    }

    // Thin foam is translucent, thick foam keeps the cell structure as shading.
    // The noise texture has no mips: far away the cells would only alias, so fade to a soft
    // version of the coverage itself.
    float foamFar = saturate(dist / 150.0);
    float foam = saturate((coverage * 1.25 - (1.0 - laceTex)) * 3.0);
    foam = lerp(foam, saturate((coverage - 0.35) * 1.5) * 0.7, foamFar);
    // The surf's white water: a mass of bubbles, eroded more gently than the waterline's thin lace (cut as hard, its
    // edges looked like paper), solid where it is thick; far away as it is (the lace's fade is for thin lines)
    float surfNear = surfMass.cover;
    foam = max(foam, lerp(surfNear, surfFoam, foamFar));
    foam = max(foam, streakFoam * (1.0 - foamFar));   // the web of thinning foam
    foam = max(foam, smoothstep(0.45, 0.9, length(ripple)) * 0.6 * (1.0 - foamFar));   // churned by strokes (water.fx)
    // What splashes and waders left on the surface (WaterRipples.Foam), broken up by the lace's cells as the waterline's is
    foam = max(foam, saturate((saturate(rippleFoam) * 1.25 - (1.0 - laceTex)) * 3.0) * (1.0 - foamFar));
    float thickness = saturate(max(coverage, surfFoam));

    // Always feather the last few centimeters of water: whatever the foam pattern, it must not end
    // in the hard pixel edge where the water surface cuts into the beach.
    float feather = smoothstep(0.0, 0.025, pathLen);
    // The sea's whitecaps, surf and lace die away toward a river's mouth; the river's own foam comes below
    foam *= feather * (1.0 - mouth);
    whitecap *= feather * (1.0 - mouth);
    foamTex = lerp(foamTex, 0.5, foamFar);
    if (foam > 0.001 || whitecap > 0.001)
    {
        float3 skyOnFoam = SkyAmbient(N) * skyVisible;
        color = lerp(color, WaterFoamLit(float3(0.80, 0.80, 0.78), NdotL, sunRadiance, skyOnFoam), whitecap);
        // Thick foam is bright, thinning foam greys as the water shows through its bubbles. Where the surf's white water
        // is the foam, its lumps light it: their tops toward the sun, the shade between them (SurfFoamMass)
        float surfShare = saturate(surfNear * (1.0 - foamFar) / max(foam, 1e-3));
        float3 foamN = normalize(N - float3(surfMass.slope.x, 0.0, surfMass.slope.y) * surfShare);
        float shade = lerp(lerp(0.65, 1.0, foamTex), SurfFoamShade(surfMass, thickness), surfShare);
        float3 foamAlbedo = float3(0.80, 0.80, 0.78) * shade * lerp(0.78, 1.05, thickness);
        color = lerp(color, WaterFoamLit(foamAlbedo, saturate(dot(foamN, L)), sunRadiance, SkyAmbient(foamN) * skyVisible),
                     foam * 0.9);
    }

    // The river's foam toward its mouth, as water.fx has it: along the banks and round what stands in the water, and
    // where the water is churned
    [branch]
    if (mouth > 0.0)
    {
        RiverMouth river = RiverMouthAt(ocean.MouthsSRV, mouthIdx);
        RiverFlow riverFlow = RiverFlowAt(river.Seaward, 0.0, river.FlowSpeed, river.Time, true);
        float riverCover = saturate((1.0 - smoothstep(0.0, 0.12, bufDepth)) * river.EdgeFoam
                                  + smoothstep(0.45, 0.9, length(ripple)) * 0.6 + rippleFoam);
        float riverFoamTex;
        float riverFoam = RiverFoam(ocean.NoiseSRV, OceanSampler, worldPos.xz, riverFlow, true, river.Time, riverCover,
                                    dist, riverFoamTex) * feather;
        if (riverFoam > 0.001)
        {
            float3 riverFoamLit = WaterFoamLit(float3(0.80, 0.80, 0.78) * lerp(0.7, 1.0, riverFoamTex), NdotL, sunRadiance,
                SkyAmbient(N) * skyVisible);
            color = lerp(color, riverFoamLit, riverFoam * 0.9 * mouth);
        }
    }

    // ── The air between the camera and the water (the atmosphere's aerial perspective) ──
    color = ApplyAerialPerspective(color, input.Position.xy, input.Depth, skyVisible);

    // HDR output — no tonemapping/gamma here.
    // The finalize pass applies ACES + gamma to the entire Composite.

    // EngineSettings.ShowShipWaves: the ships' simulated waves painted over the sea, crests red and troughs blue (full at
    // ±0.3 m), to see the simulation through the sea's own chop
    // and their foam green (full at 1), the calm a hull left in its track yellow (WakeCalmAt, at half its share)
    if (ocean.WakeShow > 0.0)
    {
        float4 wakeShown = WakeAt(ocean, input.WorldPos.xz);
        float3 paint = wakeShown.x > 0.0 ? float3(1.0, 0.15, 0.1) : float3(0.1, 0.3, 1.0);
        float lum = max(dot(color, float3(0.3, 0.6, 0.1)), 0.05) * 3.0;
        color = lerp(color, paint * lum, saturate(abs(wakeShown.x) / 0.3));
        color = lerp(color, float3(0.1, 1.0, 0.2) * lum, saturate(wakeShown.w));
        color = lerp(color, float3(1.0, 0.85, 0.1) * lum, 0.5 * WakeCalmAt(ocean, worldXZ));
    }

    output.Color = float4(color, 1.0);
#if WATER_TRACE_DEBUG
    output.Color = float4(WaterTraceDebug * 0.6, 1.0);
#endif

    return output;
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
