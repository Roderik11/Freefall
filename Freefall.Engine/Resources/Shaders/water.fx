// Lakes and rivers (WaterBody component): a flat or gently sloping mesh generated from a spline.
// No FFT displacement — ripples are normals only, borrowed from the ocean simulation's finest bands.
// All lighting comes from water_common.fx, shared with ocean.fx.

cbuffer PushConstants : register(b3)
{
    // Slots 0-1: set by the forward pass for every forward batch
    uint ShadowMapIdx;              // 0: Shadow cascade array SRV
    uint _reserved1;                // 1: CompositeSnapshot SRV (taken from WaterData instead)
    // Slots 2-3: PER-DRAW (command signature writes these)
    uint MeshPartId;                // 2: Index into MeshRegistry
    uint InstanceBaseOffset;        // 3: Base offset for instance ID (per-command)
    // Slots 4-8: PER-BATCH (set before ExecuteIndirect)
    uint DescriptorBufIdx;          // 4: StructuredBuffer<InstanceDescriptor>
    uint SortedIndicesIdx;          // 5: StructuredBuffer<uint> - sorted draw order indices
    uint MeshRegistryIdx;           // 6: StructuredBuffer<MeshPartEntry>
    uint MaterialsIdx;              // 7: Index to materials buffer
    uint GlobalTransformBufferIdx;  // 8: Index to global TransformBuffer
    // Slots 9-15: Custom / Reserved
    uint _reserved9;                // 9: (the per-draw WaterData buffer until 2026-11-27: now WaterAt)
    uint _reserved10;
    uint _reserved11;
    uint _reserved12;
    uint _reserved13;
    uint _reserved14;
    uint _reserved15;
    // Slot 16: Debug
    uint DebugMode;                 // 16: Debug visualization mode
    uint IndexedDraw;               // 17: 1 = an indexed draw, the vertex index is SV_VertexID (common.fx MeshVertexIndex)
    uint _reserved18;
    uint _reserved19;
    // Slots 20-21: Shadow pass
    uint ExpansionBufferIdx;        // 20: SRV: expansion buffer
    uint CascadeBufferSRVIdx;       // 21: SRV: StructuredBuffer<CascadeData>
};

#include "common.fx"
#include "sky_common.fx"
#define WATER_FRAME_CONSTANTS            // the frame's water values in ObjectConstants (water_common.fx)
#include "water_common.fx"
#include "climate.hlsli"
#include "underwater.hlsli"
#include "water_ripples.hlsli"
#include "water_hulls.hlsli"
#include "water_screen_reflection.hlsli"
#include "river_ripples.hlsli"
// @RenderState(RenderTargets=1, CullMode=None)

// What the shading reads of a lake or river, put together per pixel by WaterAt from the water's own values (struct
// Instance) and the frame's (the scene's clock, the sun's light and the water constants in ObjectConstants). Until
// 2026-11-27 a per-draw buffer the WaterBody filled and enqueued every frame: 11 us of CPU a water, 1 ms for TestWorld's 99
struct WaterData
{
    float Time;
    float FlowSpeed;            // m/s along the spline (rivers)
    float RippleStrength;
    float RippleSize;
    float3 WaterColor;          // deep water
    float Visibility;           // meters of water at which the bed is mostly gone
    float3 ShallowColor;
    float RefractionStrength;
    float3 SunDirection;
    float SunIntensity;
    float3 SunColor;
    float EdgeFoam;
    float RapidsFoam;
    uint SlopeSRV;              // ocean FFT slope maps (Texture2DArray), 0 = flat water
    uint NoiseSRV;              // ocean noise texture (Perlin + Worley)
    uint DepthGBufferSRV;
    uint CompositeSRV;
    float2 InvViewportSize;
    float TileScaleA;           // 1 / tile size (m) of the two ripple bands
    float TileScaleB;
    uint BandA;
    uint BandB;
    float Flowing;              // 1 = river (open spline), 0 = lake
    float Ice;                  // WaterBody.Ice: how frozen this water is, 0..1
    float SnowCover;            // Graphics.Weather.SnowLaid: what the weather laid of late (the ice's snow by place: SnowCoverAt)
    uint ShoreField;            // Texture2D<float>: the share of the way from the shore to the middle (0 = none yet)
    float2 ShoreOrigin;         // world xz of its corner
    float2 ShoreSize;           // metres it spans
    float2 SnowAlong;           // Graphics.Weather.SnowLaidAlong: the way the snow's drifts on the ice run (xz, unit)
    uint NearestDepthSRV;       // Graphics.WaterReflections: the nearest 1 / view depth, half size and down (0 = no screen-space reflections)
    uint NearestDepthMips;
    uint SceneColourSRV;        // Graphics.WaterReflections: the composite snapshot averaged, half size and down
    uint SceneColourMips;
    uint RipplesSRV;            // Graphics.WaterRipples: the ripples round the camera (water_ripples.hlsli); 0 = still
    float2 RipplesOrigin;       // the ripple grid's corner (world xz)
    float RipplesSpan;          // metres it spans
    uint HullsSRV;              // Graphics.WaterHulls: where hulls keep the water out (water_hulls.hlsli); 0 = none
    uint HullCount;
    float2 _hullPad;
};

// One water's own values (WaterBody, written into its draw's instance slot by the component when they change: its
// settings, the shore field when it is made, the ice as it steps). Packed tightly; the defaults are WaterBody's
struct Instance
{
    float  FlowSpeed;            //= 1.2                    -- m/s along the spline (rivers)
    float  RippleStrength;       //= 0.35                   -- ripple height
    float  RippleSize;           //= 1                      -- ripple size multiplier
    float3 WaterColor;           //= 0.004, 0.02, 0.018     -- deep water
    float  Visibility;           //= 3.5                    -- metres of water at which the bed is mostly gone
    float3 ShallowColor;         //= 0.45, 0.7, 0.55        -- the bed's tint through shallow water
    float  RefractionStrength;   //= 0.02                   -- how much the ripples bend the view of the bed
    float  EdgeFoam;             //= 0.4                    -- foam along the banks
    float  RapidsFoam;           //= 1                      -- white water on steep stretches
    float  Flowing;              //= 0                      -- 1 = river (open spline), 0 = lake
    float  Ice;                  //= 0                      -- WaterBody.Ice: how frozen this water is, 0..1
    uint   ShoreField;           //= 0                      -- Texture2D<float> of the shore field (0 = none yet)
    float2 ShoreOrigin;          //= 0, 0                   -- world xz of its corner
    float2 ShoreSize;            //= 1, 1                   -- metres it spans
};

// The water a pixel shows: its own values from its instance slot, the rest the frame's
WaterData WaterAt(uint slot)
{
    ByteAddressBuffer all = ResourceDescriptorHeap[InstanceDataIdx];
    Instance own = all.Load<Instance>(slot * 128u);

    WaterData w;
    w.Time = Time;                                  // SceneConstants: Time.TotalTime, as WaterBody passed it
    w.FlowSpeed = own.FlowSpeed;
    w.RippleStrength = own.RippleStrength;
    w.RippleSize = own.RippleSize;
    w.WaterColor = own.WaterColor;
    w.Visibility = own.Visibility;
    w.ShallowColor = own.ShallowColor;
    w.RefractionStrength = own.RefractionStrength;
    w.SunDirection = LightDirection;                // the directional light's broadcast (DirectionalLight.BroadcastLightParams)
    w.SunIntensity = LightIntensity;
    w.SunColor = LightColor;
    w.EdgeFoam = own.EdgeFoam;
    w.RapidsFoam = own.RapidsFoam;
    w.SlopeSRV = WaterSlopeSRV;
    w.NoiseSRV = WaterNoiseSRV;
    w.DepthGBufferSRV = WaterDepthGBufferSRV;
    w.CompositeSRV = WaterCompositeSRV;
    w.InvViewportSize = WaterInvViewportSize;
    w.TileScaleA = WaterTileScaleA;
    w.TileScaleB = WaterTileScaleB;
    w.BandA = WaterBandA;
    w.BandB = WaterBandB;
    w.Flowing = own.Flowing;
    w.Ice = own.Ice;
    w.SnowCover = WaterSnowCover;
    w.ShoreField = own.ShoreField;
    w.ShoreOrigin = own.ShoreOrigin;
    w.ShoreSize = own.ShoreSize;
    w.SnowAlong = WaterSnowAlong;
    w.NearestDepthSRV = WaterNearestDepthSRV;
    w.NearestDepthMips = WaterNearestDepthMips;
    w.SceneColourSRV = WaterSceneColourSRV;
    w.SceneColourMips = WaterSceneColourMips;
    w.RipplesSRV = WaterRipplesSRV;
    w.RipplesOrigin = WaterRipplesOrigin;
    w.RipplesSpan = WaterRipplesSpan;
    w.HullsSRV = WaterHullsSRV;
    w.HullCount = WaterHullCount;
    w._hullPad = 0.0;
    return w;
}

SamplerState WaterSampler : register(s0);

// The ships' white water drawn as the sea draws it: a mass of lumps eroded into bubbles (surf_foam.hlsli)
#define SURF_FOAM_SAMPLER WaterSampler
#include "surf_foam.hlsli"

// How thick the ice is (0..1; 0 = open water) at a place shore of the way from the shore to the middle of its water
// (WaterBody's shore field) whose current runs at speed m/s, at the ice amount: one sheet growing out from the shore, the
// middle of a lake frozen over at 0.75; a current holds it off, slowing to nothing toward the banks, so a river freezes
// from its banks in and a fast one keeps an open channel; the sheet's edge is thin over 0.1 of the ice.
// Graphics.Weather.IceThickness has the same numbers (the ice collider)
float WaterIceThickness(float ice, float shore, float speed)
{
    float needed = 0.15 + 0.6 * shore + 0.4 * saturate(speed * shore / 2.5);
    return saturate((ice - needed) / 0.1);
}

#define ICE_ALBEDO  float3(0.28, 0.32, 0.35)    // white ice, grey with the air frozen into it (the dark palette's ice;
                                                // 0.36..0.45 read as near white in the noon sun)
#define SNOW_ON_ICE float3(0.70, 0.72, 0.76)    // decals_cs.hlsl SNOW_ALBEDO: the same snow as on the ground

// The plates of a sheet of ice: cells round jittered points (Voronoi) of a grid of 1 (scale p to the plates' size),
// the distance to the nearest border between two of them (F2 − F1: about the distance to the crack) and the cell's id
float IceCells(float2 p, out float2 id)
{
    float2 i = floor(p), f = frac(p);
    float d1 = 8.0, d2 = 8.0;
    id = i;
    [unroll] for (int y = -1; y <= 1; y++)
    [unroll] for (int x = -1; x <= 1; x++)
    {
        float2 g = float2(x, y);
        float2 r = g + 0.1 + 0.8 * float2(MacroHash(i + g), MacroHash(i + g + 17.3)) - f;
        float d = dot(r, r);
        if (d < d1) { d2 = d1; d1 = d; id = i + g; }
        else if (d < d2) d2 = d;
    }
    return sqrt(d2) - sqrt(d1);
}

// Value noise interpolated linearly, -0.5..0.5: kinks at its lattice, not curves (the cracks' zigzag)
float IceJag(float2 p)
{
    float2 i = floor(p), f = frac(p);
    float a = MacroHash(i), b = MacroHash(i + float2(1, 0)), c = MacroHash(i + float2(0, 1)), d = MacroHash(i + 1.0);
    return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y) - 0.5;
}

// A crack along the plates' borders, width metres wide in a sheet of plates cell metres across, as a share of the pixel
// it covers: no thinner than the pixel, fainter instead, so it never shimmers
float IceCrack(float edge, float width, float cell)
{
    float w = width / cell;
    float pixel = max(fwidth(edge), 1e-5);
    return (1.0 - smoothstep(0.0, max(w, pixel), edge)) * saturate(w / pixel);
}

// Water the sky does not reach (a flooded hall, a sea cave) has no sky to mirror, and it was a flat black sheet nobody could
// see (user, 2026-10-31). What stands round it is mirrored instead: one ray over the screen from the surface, walked as
// ssr_cs.hlsl walks them, steps growing with the distance, each compared with the linear depth there, a hit refined by
// halving; the scene's own picture at the hit is what the water shows. A ray that leaves the screen or meets nothing stays dark.
#define WATER_RAY_STEPS 36
#define WATER_RAY_FIRST 0.12    // m, growing by WATER_RAY_GROWTH a step (36 steps reach ~60 m)
#define WATER_RAY_GROWTH 1.12
#define WATER_RAY_REFINE 4

// The screen place (0..1) and view depth of a camera-relative place; false behind the camera
bool WaterRayProject(float3 rel, out float2 uv, out float viewZ)
{
    float4 clip = mul(float4(rel, 1.0), CameraRelativeVP);
    viewZ = clip.w;
    uv = 0;
    if (clip.w <= 0.05)
        return false;
    uv = clip.xy / clip.w * float2(0.5, -0.5) + 0.5;
    return true;
}

float3 WaterSceneReflection(WaterData water, float3 rel, float3 V, float3 N, float2 pixel)
{
    float3 r = reflect(-V, N);
    if (water.DepthGBufferSRV == 0 || water.CompositeSRV == 0 || r.y <= 0.0)
        return 0;
    Texture2D<float> depth = ResourceDescriptorHeap[water.DepthGBufferSRV];
    float2 size = 1.0 / water.InvViewportSize;

    // The steps' start dithered per pixel, so their bands do not line up
    float dither = frac(52.9829189 * frac(dot(pixel, float2(0.06711056, 0.00583715))));
    float stepLen = WATER_RAY_FIRST * (0.5 + dither);
    float t = stepLen, lastT = 0.0;
    [loop]
    for (uint i = 0; i < WATER_RAY_STEPS; i++)
    {
        float2 uv;
        float rayZ;
        if (!WaterRayProject(rel + r * t, uv, rayZ) || any(uv < 0.0) || any(uv >= 1.0))
            return 0;
        float sceneZ = depth.Load(int3(int2(uv * size), 0));
        // In front of the surface by less than a step's thickness: a hit (else the ray passed behind something)
        if (sceneZ > 0.0 && rayZ > sceneZ && rayZ - sceneZ < max(0.2, stepLen * 2.0))
        {
            float lo = lastT, hi = t;
            [unroll]
            for (uint k = 0; k < WATER_RAY_REFINE; k++)
            {
                float mid = 0.5 * (lo + hi);
                float2 mp;
                float midZ;
                WaterRayProject(rel + r * mid, mp, midZ);
                float midScene = depth.Load(int3(clamp(int2(mp * size), 0, int2(size) - 1), 0));
                if (midScene > 0.0 && midZ > midScene) hi = mid; else lo = mid;
            }
            float hz;
            WaterRayProject(rel + r * hi, uv, hz);
            Texture2D<float4> composite = ResourceDescriptorHeap[water.CompositeSRV];
            float edge = saturate(min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y)) / 0.08);
            return composite.SampleLevel(AtmosphereLinearClamp, uv, 0).rgb * edge;
        }
        lastT = t;
        stepLen *= WATER_RAY_GROWTH;
        t += stepLen;
    }
    return 0;
}

// RIPPLE_DEBUG 1 draws the ripples round the camera (WaterRipples): red up, blue down (±1 cm full), green their slope
#define RIPPLE_DEBUG 0

// The point lights' glints, as the sun's on open water: the lights that reach the place (light_clusters.hlsli). No shadows:
// a glint a pillar should hide costs nothing, a lookup per light per pixel of water would. rel: camera-relative.
float3 WaterPointSpecular(float3 rel, float3 N, float3 V, float alpha, float2 uv, float viewDepth)
{
    if (LightClustersIdx == 0 || ClusterLightsIdx == 0)
        return 0;
    ByteAddressBuffer clusters = ResourceDescriptorHeap[LightClustersIdx];
    StructuredBuffer<PointLightData> lights = ResourceDescriptorHeap[ClusterLightsIdx];
    LightClusterWalk walk;
    if (!LightClusterBegin(clusters, uv, viewDepth, walk))
        return 0;
    float3 sum = 0;
    uint s;
    [loop] while (LightClusterNext(clusters, walk, s))
    {
        PointLightData light = lights[s];
        float3 toLight = light.Position - rel;
        float3 E = PointLightIlluminance(light, toLight, 0.25);
        if (any(E > 0.0))
            sum += WaterSunSpecular(N, V, normalize(toLight), E, alpha);
    }
    return sum * Exposure;
}

// ── The rain on lakes and rivers (2026-11-28) ──
// The rings themselves are the sea's too (rain_rings.hlsli): born where the rain's drops struck near the eye, at hashed
// places past that. Here: how they ride a river's current on the ripples' two phases (RiverFlow), and the roughness the
// rain makes: the water turns matte and its reflection blurs
#include "rain_rings.hlsli"
#define RAIN_ROUGHNESS 0.02         // the slope variance heavy rain adds under a pixel
#define RAIN_LOOK_ROUGHNESS 0.004   // and to the scene reflection's look-up (its blur)

// near: how much of the place lies where the rain's drops are kept (1 within RAIN_IMPACT_NEAR.x of the eye)
float2 RainRings(float2 xz, RiverFlow flow, bool flowing, float rain, float t, float near)
{
    float2 struck = 0;
    if (WaterRainImpactsSRV != 0 && near > 0.0)
    {
        struck = RainImpactRingsAt(xz, WaterRainImpactsSRV, WaterRainNowMs);
        if (near >= 1.0)
            return struck;
    }
    else
        near = 0.0;
    float2 rings = RainRingsAt(xz - flow.drift * flow.phase0, rain, t);
    if (flowing)
        rings = lerp(RainRingsAt(xz - flow.drift * flow.phase1 + float2(5.1, 3.7), rain, t), rings, flow.w0);
    return lerp(rings, struck, near);
}

// No whitecaps of the wind's on lakes and rivers (tried 2026-11-28 and taken out): made where the bands' slope under a
// pixel stood out of their spread, they had no memory, so they flashed on and off as the waves ran ("a constant pulsing
// of these white crests", user). The sea's last: its whitecap band's foam builds up and fades (ocean_fft.hlsl)

struct VSOutput
{
    float4 Position : SV_POSITION;
    float3 WorldPos : TEXCOORD0;
    float2 UV : TEXCOORD1;             // rivers: x = meters along the spline, y = meters across
    float Depth : TEXCOORD2;
    nointerpolation uint InstanceSlot : TEXCOORD3;   // its instance slot (InstanceDescriptor.CustomDataIdx): WaterAt
    float4 SkyAmbient : TEXCOORD4;     // rgb: the sky's light on a level surface (SkyAmbient(up), the sky probe), constant per frame
    float3 Flow : TEXCOORD5;           // rivers: xy = world xz direction of the current, z = drop per meter
};

VSOutput VS(uint primitiveVertexID : SV_VertexID, uint instanceID : SV_InstanceID)
{
    VSOutput output;

    StructuredBuffer<InstanceDescriptor> descriptors = ResourceDescriptorHeap[DescriptorBufIdx];
    StructuredBuffer<row_major matrix> globalTransforms = ResourceDescriptorHeap[GlobalTransformBufferIdx];
    StructuredBuffer<uint> sortedIndices = ResourceDescriptorHeap[SortedIndicesIdx];

    StructuredBuffer<MeshPartEntry> meshRegistry = ResourceDescriptorHeap[MeshRegistryIdx];
    MeshPartEntry part = meshRegistry[MeshPartId];

    uint vertexID = MeshVertexIndex(part, primitiveVertexID, primitiveVertexID, IndexedDraw);
    StructuredBuffer<float3> positions = ResourceDescriptorHeap[part.PosBufferIdx];
    StructuredBuffer<float2> uvs = ResourceDescriptorHeap[part.UVBufferIdx];

    uint dataPos = InstanceBaseOffset + instanceID;
    uint idx = sortedIndices[dataPos] & 0x7FFFFFFFu;

    InstanceDescriptor desc = descriptors[idx];
    row_major matrix World = globalTransforms[desc.TransformSlot];

    float3 worldPos = mul(float4(positions[vertexID], 1.0f), World).xyz;

    // WaterBody stores the current in the normal stream of a river's mesh: xz = direction, y = steepness
    StructuredBuffer<float3> normals = ResourceDescriptorHeap[part.NormBufferIdx];
    float3 flow = normals[vertexID];
    output.Flow = float3(mul(float4(flow.x, 0.0f, flow.z, 0.0f), World).xz, flow.y);

    output.WorldPos = worldPos;
    output.UV = uvs[vertexID];
    output.Position = mul(mul(float4(worldPos, 1.0), View), Projection);
    output.Depth = output.Position.w;
    output.InstanceSlot = desc.CustomDataIdx;
    output.SkyAmbient = float4(SkyAmbient(float3(0, 1, 0)), 1.0);
    return output;
}

struct PSOutput
{
    float4 Color : SV_Target0;
};

PSOutput PS(VSOutput input, bool front : SV_IsFrontFace)
{
    PSOutput output;

    WaterData water = WaterAt(input.InstanceSlot);

    float3 camPos = ViewInverse[3].xyz;
    float3 worldPos = input.WorldPos;
    // Inside a boat's hull there is no water (WaterHulls)
    if (InsideHull(water.HullsSRV, water.HullCount, worldPos))
        discard;
    // How much sky this pixel of water sees past the terrain (per pixel: a lake is a few big triangles whose rim lies
    // under the banks, and per vertex those dark corners painted wedges across it)
    float skyVisible = SkyVisibility(worldPos, float3(0, 1, 0));
    float3 V = normalize(camPos - worldPos);
    float dist = distance(worldPos, camPos);
    float t = water.Time;
    bool flowing = water.Flowing > 0.5;

    // ── Flow frame (rivers) ──
    // The current's direction and how steeply this stretch falls (rapids) come per vertex from the
    // spline. Screen-space derivatives of the surface would be constant per triangle, and in a bend
    // the two triangles of a quad differ: that showed as stripes of white water.
    float2 flowDir = flowing && dot(input.Flow.xy, input.Flow.xy) > 1e-8 ? normalize(input.Flow.xy) : float2(1, 0);
    float2 acrossDir = float2(-flowDir.y, flowDir.x);
    float steep = flowing ? saturate(input.Flow.z) : 0.0;

    // ── Ice: how thick here, by how far out from the shore (WaterBody's shore field) and the current; the sheet's edge
    // jagged by noises interpolated linearly (kinks, not blobs: two smooth octaves made islands of ice all over a lake
    // whose middle sat at the threshold). The collider over it (WaterBody) follows the same rule without the edge ──
    float ice = 0.0, shore = 1.0;
    if (water.Ice > 0.0 && water.ShoreField != 0)
    {
        Texture2D<float> shoreField = ResourceDescriptorHeap[water.ShoreField];
        shore = shoreField.SampleLevel(AtmosphereLinearClamp, (worldPos.xz - water.ShoreOrigin) / water.ShoreSize, 0);
        float speed = flowing ? water.FlowSpeed * (1.0 + 4.0 * steep) : 0.0;
        float jag = IceJag(worldPos.xz / 23.0) * 0.55 + IceJag(worldPos.xz / 7.7 + 7.3) * 0.3 + IceJag(worldPos.xz / 2.3 - 2.9) * 0.15;
        ice = WaterIceThickness(water.Ice + jag * 0.09, shore, speed);
    }

    // Pattern space: world space for lakes and rivers alike. A river's is drifted down the current in two phases a half
    // period apart, each cross-faded out while it jumps back (a flow map), so the ripples move with the water however the
    // river bends or widens. Until 2026-11-25 rivers sampled the ribbon's own space (u along, v across): on a wide river in
    // a bend the inside squeezed it and the outside stretched it, which drew chevrons across 150 m rivers.
    // (river_ripples.hlsli: the sea draws the same ripples where a river meets it, river_mouths.hlsli)
    RiverFlow flow = RiverFlowAt(flowDir, steep, water.FlowSpeed, t, flowing);

    // ── The ships' waves round the camera (Graphics.WakeWaves, wake_waves.hlsli), read as the sea reads them: a ship on a
    // lake or a river raises its bow wave and Kelvin V, churns white water and leaves a calmer track behind it (as normals:
    // this water has no heights to raise). Until 2026-11-28 only the sea read them: a river lay still under a ship ──
    float foamFootprint = SurfFoamFootprint(worldPos.xz);      // outside any branch (ddx)
    float track = WakeWavesCalmAt(WaterWakeCalmSRV, WaterWakeOrigin, WaterWakeSpan, WaterSampler, worldPos.xz);
    float4 wake = WakeWavesAt(WaterWakeSRV, WaterWakeOrigin, WaterWakeSpan, WaterSampler, worldPos.xz);
    float wakeFoam = saturate(WakeWavesFoamAt(WaterWakeSRV, WaterWakeOrigin, WaterWakeSpan, WaterSampler, worldPos.xz));

    // ── Ripple normal and roughness: two ocean bands' slope moments (water_common.fx WaterSlopes), raised by the wind of
    // the moment (river_ripples.hlsli InlandWindShare) and turned down in a hull's track ──
    WaterSlopes slopes = (WaterSlopes)0;
    WaterSlopes calm = (WaterSlopes)0;      // the same over a footprint ~4× wider: the scene reflection's look-up
    float resolvedTotal = 0;
    if (water.SlopeSRV != 0)
    {
        Texture2DArray<float4> slopeTex = ResourceDescriptorHeap[water.SlopeSRV];
        RiverRipples ripples = SampleRiverRipples(slopeTex, WaterSampler, worldPos.xz, ddx(worldPos.xz), ddy(worldPos.xz),
            flow, flowing, steep, water.RippleStrength, water.RippleSize, water.TileScaleA, water.TileScaleB,
            water.BandA, water.BandB, WATER_LOOKUP_BIAS, track);
        slopes = ripples.slopes;
        calm = ripples.look;
        resolvedTotal = ripples.resolvedTotal;
    }

    // What moves in the water round the camera ripples it (WaterRipples): rings, wakes, the steps of a wader
    float rippleHeight, rippleFoam;
    float2 ripple = RippleSlope(water.RipplesSRV, water.RipplesOrigin, water.RipplesSpan, worldPos.xz, rippleHeight, rippleFoam);
    slopes.mean += ripple + wake.yz;
    calm.mean += ripple + wake.yz;          // simulated on grids metres across, smooth over a few pixels (as ocean.fx)

    // The rain on the water: rings where the drops strike, near the eye; past them only the roughness they make
    float rain = WaterRain * (1.0 - smoothstep(0.0, 0.3, ice));
    [branch]
    if (rain > 0.001)
    {
        float2 fromEye = abs(worldPos.xz - camPos.xz);
        float near = 1.0 - smoothstep(RAIN_IMPACT_NEAR.x, RAIN_IMPACT_NEAR.y, max(fromEye.x, fromEye.y));
        slopes.mean += RainRings(worldPos.xz, flow, flowing, rain, t, near) * (1.0 - smoothstep(0.012, 0.04, foamFootprint));
    }

    float3 N = normalize(float3(-slopes.mean.x, 1.0, -slopes.mean.y));
    // The ripples under a pixel fill the roughness up to the wind's (Cox-Munk) less what the bands resolve; a hull's track
    // smooths them too (as the sea's, ocean.fx); the rain's rings under it roughen it, and a rain-pocked lake turns matte
    float unresolved = WaterUnresolvedVariance(resolvedTotal);
    unresolved = max(unresolved * (1.0 - CALM_MOST * track), 0.003) + RAIN_ROUGHNESS * rain;
    float alpha = WaterAlpha(slopes, unresolved);
    float NdotV = saturate(dot(N, V));

    // ── Sun ──
    float3 L = normalize(-water.SunDirection);
    float NdotL = saturate(dot(N, L));
    // Pre-exposed E / π of the directional light, as the deferred light has it; the specular takes E (× π)
    float3 sunRadiance = water.SunColor * water.SunIntensity * SunLightScale;
    sunRadiance *= CloudBeam(WaterSampler, worldPos - camPos, L);     // the clouds' beam: no glint under a deck
    // The cascades, and the terrain's shadow past them (a mountain the sun stands behind), as the deferred light has them
    sunRadiance *= min(WaterSunShadow(ShadowMapIdx, worldPos - camPos, input.Position.xy), TerrainLightShadow(worldPos, L));
    sunRadiance *= TerrainOpen(worldPos, float3(0, 1, 0));   // a sea cave under a hill: no sun, whatever the shadow map holds
    float3 skyAmbient = input.SkyAmbient.rgb * skyVisible;

    // ── Seen from under the surface (the eye in the water; the mesh faces up): Snell's window onto the air above, bent by
    // the ripples, and past it the water below mirrored (underwater.hlsli). The underwater pass fades it over the way
    // through the water to it, as everything else down there. Under ice, a dim milky ceiling where it holds ──
    if (!front)
    {
        float3 above = 0;
        if (water.CompositeSRV != 0)
        {
            Texture2D<float4> snapshot = ResourceDescriptorHeap[water.CompositeSRV];
            float2 bent = saturate(input.Position.xy * water.InvViewportSize - N.xz * 0.06);
            above = snapshot.SampleLevel(AtmosphereLinearClamp, bent, 0).rgb;
        }
        float3 waterLight = WaterInscatter(water.WaterColor, sunRadiance, saturate(L.y), skyAmbient, 0.0, -V,
                                           water.ShallowColor, water.Visibility);
        float3 underside = WaterUnderside(N, V, above, waterLight);
        float3 iceCeiling = ICE_ALBEDO * (sunRadiance * saturate(L.y) * 0.25 + skyAmbient * 0.5) * 0.4;
        underside = lerp(underside, iceCeiling, smoothstep(0.0, 0.3, ice));
        output.Color = float4(max(underside, 0.0), 1.0);
        return output;
    }

    // ── Deep water color (same model as the ocean, without the wave-height term) ──
    float3 scatter = RiverScatter(water.WaterColor, NdotV, NdotL, sunRadiance, skyAmbient);

    // ── Shared water shading ──
    float F = WaterSpecularReflectance(NdotV, alpha);
    float3 reflectColor = WaterSkyReflection(V, N, alpha) * skyVisible;   // no sky to mirror under a hill
    float3 specular = WaterSunSpecular(N, V, L, sunRadiance * 3.14159, alpha);

    // What stands round the water, where it is on the screen, over the sky's reflection (WaterScreenReflection). Without
    // the pyramids (EngineSettings.ScreenSpaceReflections off) only water the sky does not reach walks its one ray, as it
    // did before: there it is all there is to see. Where the sky is mostly hidden the point lights' glints are added
    float3 rel = worldPos - camPos;
    float covered = saturate(1.0 - skyVisible * 2.0);
    if (water.NearestDepthSRV != 0 && water.SceneColourSRV != 0)
    {
        // Its own roughness: only the ripple bands' slopes under the look-up's footprint (the wind shows through them: the
        // ocean simulation follows it). The shading's unresolved slopes (Cox-Munk's sea, water_common.fx: 0.003 with no
        // wind, 0.00512 more a m/s) blurred every reflected shape ~3-10° up and down until no shape was left (user,
        // 2026-11-13: "overblurred WAY too much"); the sky's lobe and the glints keep them, against the smooth sky they
        // cannot be seen
        float3 look = normalize(float3(-calm.mean.x, 1.0, -calm.mean.y));
        WaterScreenInputs screen;
        screen.DepthSRV = water.DepthGBufferSRV;
        screen.CompositeSRV = water.CompositeSRV;
        screen.NearestDepthSRV = water.NearestDepthSRV;
        screen.NearestDepthMips = water.NearestDepthMips;
        screen.SceneColourSRV = water.SceneColourSRV;
        screen.SceneColourMips = water.SceneColourMips;
        screen.InvViewportSize = water.InvViewportSize;
        float4 scene = WaterScreenReflection(screen, rel, rel.y, V, look,
                                             WaterAlpha(calm, WATER_STILL_VARIANCE + RAIN_LOOK_ROUGHNESS * rain));
        reflectColor = lerp(reflectColor, scene.rgb, scene.a);
    }
    else if (covered > 0.0)
        reflectColor += WaterSceneReflection(water, rel, V, N, input.Position.xy) * covered;
    if (covered > 0.0)
        specular += WaterPointSpecular(rel, N, V, alpha, input.Position.xy * water.InvViewportSize, input.Depth) * covered;

    // A boat's hull seen through the water fades within a metre of it (water_hulls.hlsli)
    float clarity = WaterVisibilityOverHulls(water.HullsSRV, water.HullCount, water.DepthGBufferSRV, WaterSampler,
        input.Position.xy * water.InvViewportSize, input.Depth, dist, worldPos, V, water.Visibility);
    WaterColumn column = GetWaterColumn(WaterSampler, water.DepthGBufferSRV, water.CompositeSRV,
        input.Position.xy * water.InvViewportSize, input.Depth, dist, abs(camPos.y - worldPos.y), N,
        water.RefractionStrength, scatter, water.ShallowColor, clarity, 1.0);

    // Light scattered back from a bright shallow bed
    float3 body = column.body + RiverShallowLight(water.ShallowColor, water.Visibility, column.bufDepth, column.pathLen,
                                                  sunRadiance, saturate(L.y), skyAmbient);

    float3 color = (1.0 - F) * body + (specular + F * reflectColor) * column.edgeFade;
    color = max(0.0, color);

    // ── Foam: coverage eroded by a cellular texture (as on the ocean) ──
    float coverage = 0.0;

    // Along the banks and around anything standing in the water
    coverage += (1.0 - smoothstep(0.0, 0.12, column.bufDepth)) * water.EdgeFoam;

    // White water where the surface runs steeply downhill
    // (kept below full coverage so the cell texture always breaks it up into streaks of dark water)
    coverage += smoothstep(0.04, 0.3, steep) * 0.68 * water.RapidsFoam;

    // Churned where the ripples are steep: a swimmer's strokes, a splash; not the rings of one treading water (their
    // slopes reach ~0.25 at the body: from 0.25 they made a white rim round it)
    coverage += smoothstep(0.45, 0.9, length(ripple)) * 0.6;

    // What splashes and waders left on the surface (WaterRipples.Foam): a patch that fades over seconds
    coverage += rippleFoam;

    coverage = saturate(coverage);

    // Foam rides the current in world space, on the ripples' two phases (river_ripples.hlsli RiverFoam)
    float foamTex;
    float foam = RiverFoam(water.NoiseSRV, WaterSampler, worldPos.xz, flow, flowing, t, coverage, dist, foamTex);
    float feather = smoothstep(0.0, 0.025, column.pathLen);     // never end on the hard edge at the bank
    foam *= feather;

    // The ships' white water as the sea draws its own (surf_foam.hlsli, ocean_sea.hlsli): lumps a few decimetres across
    // eroded into bubbles and lit by their own relief, and farther the amount itself (the noise has no mips)
    float massAmount = wakeFoam;
    SurfFoamMass mass = (SurfFoamMass)0;
    mass.height = 0.5;
    [branch]
    if (massAmount > 0.001 && water.NoiseSRV != 0)
    {
        Texture2D<float4> noiseTex = ResourceDescriptorHeap[water.NoiseSRV];
        mass = SurfFoamLook(noiseTex, worldPos.xz, t, massAmount, 0.0, flowDir, dist, foamFootprint);
    }
    float massFar = saturate((dist - 60.0) / 90.0);
    float massCover = lerp(mass.cover, saturate((massAmount - 0.35) * 1.5) * 0.7, massFar) * feather;
    if (foam > 0.001 || massCover > 0.001)
    {
        float3 foamLit = WaterFoamLit(float3(0.80, 0.80, 0.78) * lerp(0.7, 1.0, foamTex), NdotL, sunRadiance,
            SkyAmbient(N) * skyVisible);
        color = lerp(color, foamLit, foam * 0.9);
        float3 foamN = normalize(N - float3(mass.slope.x, 0.0, mass.slope.y) * (1.0 - massFar));
        float3 massAlbedo = float3(0.80, 0.80, 0.78) * lerp(SurfFoamShade(mass, massAmount), 1.0, massFar)
                          * lerp(0.78, 1.05, saturate(massAmount));
        color = lerp(color, WaterFoamLit(massAlbedo, saturate(dot(foamN, L)), sunRadiance, SkyAmbient(foamN) * skyVisible),
                     massCover * 0.9);
    }

    // ── The ice over the water, and the snow on it ──
    if (ice > 0.0)
    {
        // A sheet of plates (~7 m, cracked again at ~2 m) with straight borders between their corners, jagged by a
        // small zigzag (a smooth warp bent them into curves: "cracks mustnt be smooth curves", user); each plate tilted
        // a little, so they catch the light each its own way. Two kinds of ice in broad patches: clear (black) ice that
        // shows the dark water under it and mirrors the sky, and white ice, grey with the air frozen into it. A crack
        // shows light in clear ice, dark in white ice
        float2 p = worldPos.xz;
        float2 bent = p + float2(IceJag(p * 3.0), IceJag(p * 3.0 + 9.1)) * 0.12 + float2(IceJag(p * 11.0 + 4.2), IceJag(p * 11.0 - 2.7)) * 0.04;
        float2 plate, shard;
        float plateEdge = IceCells(bent / 7.0, plate);
        float shardEdge = IceCells(bent / 2.0 + 31.7, shard);
        float cracks = max(IceCrack(plateEdge, 0.035, 7.0), 0.5 * IceCrack(shardEdge, 0.015, 2.0)) * smoothstep(0.3, 0.8, ice);
        float2 tilt = (float2(MacroHash(plate), MacroHash(plate + 5.3)) - 0.5) * 0.015;
        float3 Ni = normalize(float3(tilt.x + (MacroNoise(p / 9.0) - 0.5) * 0.03, 1.0, tilt.y + (MacroNoise(p / 3.1 + 7.7) - 0.5) * 0.03));
        float NdotLi = saturate(dot(Ni, L));
        // The oldest ice, along the shore where the sheet began, has frozen whiter; out from there it is clear black ice
        // to the newest at the sheet's edge. Mottled by frost and frozen-in air a few metres across (jagged noise). Big
        // soft patches of white ice over the whole sheet read as smears painted on it (user, 2026-10-23: "looks roughed
        // in"); the white of a frozen lake is its snow, laid in streaks
        float frost = IceJag(p / 3.0) + 0.5 * IceJag(p / 1.1 + 6.1);
        float white = smoothstep(0.4, 0.05, shore) * saturate(0.7 + frost) * smoothstep(0.5, 1.0, ice);

        // Thin ice is a skin over the dark water; the water under it keeps what it showed but its mirror
        float opacity = lerp(0.35, 0.9, ice) * lerp(0.2, 1.0, white) * (1.0 + 0.3 * frost);
        float roughness = lerp(0.04, 0.15, white);
        float3 albedo = ICE_ALBEDO * (1.0 + 0.3 * frost) * lerp(1.0, 0.6, cracks * white);
        opacity = lerp(opacity, 0.8, cracks * (1.0 - white));                  // a white crack in clear ice
        float3 lit = albedo * (sunRadiance * NdotLi + SkyAmbient(Ni) * skyVisible);
        float3 iceBody = lerp((1.0 - F) * body, lit, opacity);
        float Fi = WaterSpecularReflectance(saturate(dot(Ni, V)), roughness);
        float3 iceColor = (1.0 - Fi) * iceBody + (WaterSunSpecular(Ni, V, L, sunRadiance * 3.14159, roughness)
                        + Fi * WaterSkyReflection(V, Ni, roughness) * skyVisible) * column.edgeFade;

        // Snow lies on ice that holds it, as the cover grows (on the ground: decals_cs.hlsl), in streaks the wind laid
        // down along itself over the open sheet (round blots of noise read as foam); none on the thin ice at the edge. The
        // way it was laid, held while it lies: the gusty wind of the moment slid the drifts to and fro across the lake
        float2 windAlong = dot(water.SnowAlong, water.SnowAlong) > 1e-4 ? normalize(water.SnowAlong) : float2(1, 0);
        float2 windFrame = float2(dot(p, windAlong), dot(p, float2(-windAlong.y, windAlong.x)));
        float drift = MacroNoise(windFrame / float2(14.0, 3.5)) * 0.65 + MacroNoise(windFrame / float2(5.0, 1.4) + 21.0) * 0.35;
        // (as much as lies at this place by its own cold, climate.hlsli: a cold land's lakes are white while the camera's
        // weather is dry)
        float bare = 1.0 - saturate(SnowCoverAt(WaterClimateMap, WaterClimateRect, WaterClimateNow, AtmosphereLinearClamp,
                                                worldPos, water.SnowCover, WaterSnowUniform != 0u));
        float snow = smoothstep(bare - 0.08, bare + 0.08, (0.35 + 0.65 * drift) * smoothstep(0.5, 1.0, ice));
        float3 snowLit = SNOW_ON_ICE * (sunRadiance * saturate(L.y) + SkyAmbient(float3(0, 1, 0)) * skyVisible);
        iceColor = lerp(iceColor, snowLit, snow);

        // The sheet's edge a line, not a blur: the rippled open water stops at the glossy ice, and along it a thin rim of
        // grey slush (frazil the wind and the current pile against the edge), a metre or two wide
        float rim = smoothstep(0.0, 0.02, ice) * (1.0 - smoothstep(0.04, 0.12, ice)) * saturate(0.2 + 2.0 * frost);
        float3 slush = ICE_ALBEDO * (sunRadiance * saturate(L.y) + SkyAmbient(float3(0, 1, 0)) * skyVisible);
        iceColor = lerp(iceColor, slush, rim * 0.8);
        color = lerp(color, iceColor, smoothstep(0.0, 0.02, ice));
    }

    // ── Aerial perspective ──
    color = ApplyAerialPerspective(color, input.Position.xy, input.Depth, skyVisible);

    // HDR output — the finalize pass tonemaps the whole Composite
    output.Color = float4(color, 1.0);
#if WATER_TRACE_DEBUG
    output.Color = float4(WaterTraceDebug * 0.6, 1.0);
#endif
#if RIPPLE_DEBUG
    if (water.RipplesSRV != 0)
        output.Color = float4(saturate(rippleHeight * 50.0 + 0.5), saturate(length(ripple) * 2.0), saturate(-rippleHeight * 50.0 + 0.5), 1.0);
#endif
    return output;
}

technique11 GBuffer
{
    pass Forward
    {
        SetVertexShader(CompileShader(vs_6_6, VS()));
        SetPixelShader(CompileShader(ps_6_6, PS()));
    }
}
