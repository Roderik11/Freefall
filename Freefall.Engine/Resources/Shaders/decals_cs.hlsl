// Decals and the weather on the opaque G-buffer (DECALS_PLAN.md Parts A and D, WEATHER_PLAN.md stage 4), by
// Graphics/DecalPass.cs right after the opaque pass, after the cull and sort of decal_cull.hlsl:
//   CSTileDecals  a group per 16 × 16 tile: the tile's depth range and side planes; a bit per visible decal whose box
//                 reaches into them, in the tile's mask (the bit index is the sorted index: walking the bits is walking
//                 the order)
//   CSDecals      a group per tile, a thread per pixel: the surface's G-buffer values into registers, every decal of the
//                 tile's mask applied in order, then the weather (wet surfaces, snow), and one write per target
// The surface's place comes from the hardware depth (the undisplaced surface), its class from EntityId's top two bits.
// Docs: .agent/knowledge/rendering_engine/features/decals.md, atmospheric_effects/weather.md.

#pragma kernel CSTileDecals
#pragma kernel CSDecals

cbuffer PushConstants : register(b3)
{
    uint RecordsIdx;            // StructuredBuffer<DecalRecord>: the registry
    uint TransformsIdx;         // StructuredBuffer<row_major float4x4>: the global transform buffer
    uint FrameIdx;              // StructuredBuffer<DecalFrame>: [0]
    uint SortedIdx;             // StructuredBuffer<uint2>: (registry slot, asuint(fade)) of the visible decals in order
    uint CountUAVIdx;           // RWByteAddressBuffer: [0] = decals in the sorted list
    uint MasksUAVIdx;           // RWByteAddressBuffer: DECAL_MASK_WORDS per tile
    uint MaterialsIdx;          // StructuredBuffer<MaterialData>: the decal materials' settings blocks
    uint DepthTexIdx;           // the hardware depth (reverse Z, 0 = sky)
    uint EntityIdTexIdx;        // the surfaces' class in the top two bits
    uint AlbedoUAVIdx;          // the G-buffer, read and written: RGBA16F
    uint NormalUAVIdx;          // RGBA16 SNorm
    uint DataUAVIdx;            // RGBA8
    uint LinearDepthUAVIdx;     // R32F: the linear depth minus the height bias
    uint HeightUAVIdx;          // RG16F: the screen-space displacement vector
    uint HullsSrvIdx;           // StructuredBuffer<WaterHull>: the ships' hulls near the camera (WaterHulls.Srv), 0 = none
    uint HullCount;
    uint HullWetSrvIdx;         // StructuredBuffer<float>: how high the water has wetted each and has just been, 4 ×
                                // HULL_STATIONS a hull (WaterHulls.WetSrv)
    uint WeatherFramesIdx;      // StructuredBuffer<uint4>: (transform slot + 1, frame slot, frame index, 0), open-addressed
                                // (Graphics/WeatherFrames.cs), 0 = none
    uint WeatherFrameMask;      // its length − 1
    uint WeatherFrameCoversIdx; // StructuredBuffer<float4>: each frame's own cover map, 2 rows (WeatherFrames.CoversSrv)
};

#include "common.fx"
#include "atmosphere_common.hlsli"
#include "decals.hlsli"
#include "climate.hlsli"
#include "decal_settings.hlsli"
#include "weather_cover.hlsli"
#include "weather_frames.hlsli"
#include "water_hulls.hlsli"
#include "hull_outside.hlsli"
#include "body_weather.hlsli"

// ── The space the weather's patterns are laid in: the world's, or a moving thing's (Components/WeatherFrame.cs) ──
// weather_frames.hlsli, read with this pass's push constants

WeatherSpace WeatherSpaceOf(uint slot)
{
    return WeatherSpaceIn(WeatherFramesIdx, WeatherFrameMask, TransformsIdx, slot);
}

float FrameOpenness(WeatherShelter s, SamplerState linearClamp, WeatherSpace w, float3 world, float bias)
{
    return FrameOpennessIn(WeatherFrameCoversIdx, s, linearClamp, w, world, bias);
}

// ── Ships' hulls wet where the water has reached up their sides (WaterHull.Wet, kept by the ships) ──

// The cells the drops on a hull's running film stand in (metres; one drop in some of them)
#define HULL_DROP_CELL 0.04

float HullHash(float n)
{
    return frac(sin(n * 127.1) * 43758.5453);
}

float HullNoise(float x)
{
    float i = floor(x), t = frac(x);
    return lerp(HullHash(i), HullHash(i + 1.0), t * t * (3.0 - 2.0 * t));
}

// How wet a place on a hull's outside is (x, 0..1): under the line the water has wetted it to on that side, at that
// station (in the hull's frame), its top ragged along the hull and run down in streaks where it is drying; and how much
// of a running film is on it (y, 0..1): under the line the water has just been to (WaterHull.Fresh), and in thin
// rivulets over that line, the water the top left still running down to it; and where a drop of it stands (z, 0..1), on
// the film and at each rivulet's running head, with its roughness (w). Only on the outside of its planking, not on its
// deck, inside its bulwarks or on what stands within them: n is the surface's normal (world), turned to the eye
float4 HullWetness(float3 p, float3 n)
{
    if (HullsSrvIdx == 0 || HullWetSrvIdx == 0)
        return 0.0;
    StructuredBuffer<WaterHull> hulls = ResourceDescriptorHeap[HullsSrvIdx];
    StructuredBuffer<float> lines = ResourceDescriptorHeap[HullWetSrvIdx];
    float wet = 0.0, film = 0.0, drop = 0.0, dropRough = 0.1;
    for (uint i = 0; i < HullCount; i++)
    {
        float4 sphere = hulls[i].Sphere;
        float3 d = p - sphere.xyz;
        float r = sphere.w + 1.0;
        if (dot(d, d) > r * r)
            continue;
        float4 w = float4(p, 1.0);
        float3 l = float3(dot(hulls[i].Row0, w), dot(hulls[i].Row1, w), dot(hulls[i].Row2, w));
        uint ix;
        float tx;
        if (!HullOutside(hulls, i, l, n, ix, tx))
            continue;
        uint side = l.z >= 0.0 ? 0u : 1u;   // port (+z) first
        uint row = i * 4u * HULL_STATIONS + side * HULL_STATIONS;           // the wet lines, then the fresh ones
        float top = lerp(lines[row + ix], lines[row + ix + 1], tx);
        uint freshRow = row + 2u * HULL_STATIONS;
        float fresh = lerp(lines[freshRow + ix], lines[freshRow + ix + 1], tx);
        // The running film under the line the water has just been to, and rivulets over it: thin lanes along the hull,
        // each running up to its own length over the film's edge (the water the top left, draining down to it), and
        // never over the wet line
        float lane = HullNoise(l.x * 22.0 + i * 5.3 + side * 9.1);
        float rivulet = smoothstep(0.8, 0.93, lane) * (1.0 - smoothstep(fresh, fresh + 0.2 + 0.8 * HullNoise(l.x * 3.1 + i + side * 2.0), l.y));
        // Beads running down each rivulet, at a lane's own pace and phase
        float bead = frac(l.y * 1.6 + Time * (0.6 + 0.5 * HullNoise(l.x * 22.0 + 17.0)) + 3.0 * HullNoise(l.x * 22.0 + 40.0));
        float head = rivulet * (1.0 - smoothstep(0.04, 0.1, bead));
        rivulet *= 0.45 + 0.55 * smoothstep(0.0, 0.12, bead) * (1.0 - smoothstep(0.12, 0.45, bead));
        float under = 1.0 - smoothstep(fresh - 0.06, fresh + 0.02, l.y);
        float below = 1.0 - smoothstep(top - 0.05, top + 0.05, l.y);
        film = max(film, max(under, 0.8 * rivulet) * below);
        // Drops standing on the film, in the hull's frame so they ride with it: in some of the 4 cm cells a bead half a
        // centimetre to a centimetre across, in clumps (one even band of them read as a dotted pattern), more of them
        // near the film's top where the water is leaving; each with a gloss of its own, so some shine less
        float2 cell = l.xy / HULL_DROP_CELL;
        float2 c = floor(cell);
        float n = c.x * 0.137 + c.y * 3.71 + i * 1.3 + side * 0.7;
        float2 centre = 0.2 + 0.6 * float2(HullHash(n + 0.31), HullHash(n + 0.57));
        float2 dd = frac(cell) - centre;
        float size = 0.015 + 0.045 * HullHash(n + 0.83);
        float clump = HullNoise(l.x * 2.7 + i * 3.1 + side * 1.7) * HullNoise(l.y * 4.3 + l.x * 0.9 + 5.0 + side);
        float edge = saturate((l.y - fresh + 0.3) / 0.3);
        float spot = HullHash(n) < (0.02 + 0.6 * clump * clump) * (0.5 + 0.5 * edge)
                         ? 1.0 - smoothstep(size * 0.5, size, dot(dd, dd)) : 0.0;
        float here = max(spot * under, head) * below;
        if (here > drop)
        {
            drop = here;
            dropRough = spot * under >= head ? 0.06 + 0.2 * HullHash(n + 0.71) : 0.08;
        }
        // Ragged along the hull, and drying in streaks under the line: some run down further than others
        float ragged = (HullNoise(l.x * 1.3 + i * 7.1 + side * 3.3) - 0.5) * 0.14;
        float streak = HullNoise(l.x * 7.0 + i * 3.7 + side * 11.0);
        top += ragged;
        // Soaked at the water, drying towards the top of what the waves and spray reached: up there only damp. Wet evenly
        // up to the line, a storm's spray soaked the whole side to its wale and the water's edge did not show
        float damp = lerp(1.0, 0.4, saturate(l.y / max(top, 0.3)));
        wet = max(wet, damp * (1.0 - smoothstep(top - 0.08 - 0.3 * streak * streak, top + 0.02, l.y)));
    }
    return float4(max(wet, film), film, drop, dropRough);
}

SamplerState Sampler : register(s0);           // anisotropic wrap
SamplerState LinearClamp : register(s2);

uint VisibleCount()
{
    RWByteAddressBuffer countBuf = ResourceDescriptorHeap[CountUAVIdx];
    return min(countBuf.Load(0), MAX_VISIBLE_DECALS);
}

// ── Tiles ──

groupshared uint g_MinZ, g_MaxZ;
groupshared float3 g_Planes[4];
groupshared uint g_Mask[DECAL_MASK_WORDS];

[numthreads(DECAL_TILE, DECAL_TILE, 1)]
void CSTileDecals(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint gi : SV_GroupIndex)
{
    StructuredBuffer<DecalFrame> frames = ResourceDescriptorHeap[FrameIdx];
    DecalFrame f = frames[0];
    uint count = VisibleCount();
    uint words = (count + 31u) / 32u;

    if (gi == 0)
    {
        g_MinZ = 0x7F7FFFFFu;
        g_MaxZ = 0u;
    }
    for (uint w = gi; w < DECAL_MASK_WORDS; w += DECAL_TILE * DECAL_TILE)
        g_Mask[w] = 0u;
    // The tile's side planes through the camera: from the rays to its corners on the near plane (reverse Z: depth 1)
    if (gi < 4)
    {
        float2 lo = float2(gid.xy * DECAL_TILE) / ViewportSize;
        float2 hi = min(float2((gid.xy + 1u) * DECAL_TILE), ViewportSize) / ViewportSize;
        float2 corners[4] = { float2(lo.x, lo.y), float2(hi.x, lo.y), float2(hi.x, hi.y), float2(lo.x, hi.y) };
        float3 a = posFromDepth(corners[gi], 1.0, CameraInverse).xyz;
        float3 b = posFromDepth(corners[(gi + 1u) & 3u], 1.0, CameraInverse).xyz;
        float3 centre = posFromDepth(0.5 * (lo + hi), 1.0, CameraInverse).xyz;
        float3 n = normalize(cross(a, b));
        g_Planes[gi] = dot(n, centre) < 0.0 ? -n : n;
    }
    GroupMemoryBarrierWithGroupSync();

    // Its depth range (sky left out)
    uint2 px = gid.xy * DECAL_TILE + gtid.xy;
    if (all(float2(px) < ViewportSize))
    {
        Texture2D<float> depthTex = ResourceDescriptorHeap[DepthTexIdx];
        float depth = depthTex.Load(int3(px, 0));
        if (depth > 0.0)
        {
            float3 rel = posFromDepth((float2(px) + 0.5) / ViewportSize, depth, CameraInverse).xyz;
            uint z = asuint(max(dot(rel, f.CameraForward), 0.0));
            InterlockedMin(g_MinZ, z);
            InterlockedMax(g_MaxZ, z);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // The visible decals whose box reaches into the tile: its four planes and its depth range
    if (g_MaxZ > 0u)
    {
        float minZ = asfloat(g_MinZ), maxZ = asfloat(g_MaxZ);
        float margin = 0.05 + 0.002 * maxZ;
        StructuredBuffer<uint2> sorted = ResourceDescriptorHeap[SortedIdx];
        StructuredBuffer<DecalRecord> records = ResourceDescriptorHeap[RecordsIdx];
        for (uint i = gi; i < count; i += DECAL_TILE * DECAL_TILE)
        {
            float4x4 m = DecalMatrix(TransformsIdx, records[sorted[i].x]);
            float3 c = m[3].xyz - CamPos;
            float3 ax = 0.5 * m[0].xyz, ay = 0.5 * m[1].xyz, az = 0.5 * m[2].xyz;
            bool inside = true;
            [unroll]
            for (uint k = 0; k < 4; k++)
            {
                float3 n = g_Planes[k];
                float reach = abs(dot(n, ax)) + abs(dot(n, ay)) + abs(dot(n, az));
                inside = inside && dot(n, c) >= -reach;
            }
            float zc = dot(c, f.CameraForward);
            float zr = abs(dot(f.CameraForward, ax)) + abs(dot(f.CameraForward, ay)) + abs(dot(f.CameraForward, az));
            inside = inside && zc + zr >= minZ - margin && zc - zr <= maxZ + margin;
            if (inside)
                InterlockedOr(g_Mask[i >> 5], 1u << (i & 31u));
        }
    }
    GroupMemoryBarrierWithGroupSync();

    RWByteAddressBuffer masks = ResourceDescriptorHeap[MasksUAVIdx];
    uint tile = gid.y * f.TilesX + gid.x;
    for (uint w2 = gi; w2 < words; w2 += DECAL_TILE * DECAL_TILE)
        masks.Store((tile * DECAL_MASK_WORDS + w2) * 4u, g_Mask[w2]);
}

// ── Applying them ──

// The surface as the G-buffer holds it, in registers while the decals and the weather change it
struct Surface
{
    float4 Albedo;          // rgb colour, a the emissive mask (kept)
    float4 Normal;          // xyz world normal, w translucency or a mesh's shape normal (common.fx PackShapeNormal; kept)
    float4 Data;            // roughness, metal, AO, a the lighting model (kept)
    float Depth;            // linear depth minus the height bias
    float2 Displacement;    // the screen-space displacement vector
    float Dent;             // metres the decals sank it (puddles' hollows): the weather's relief is measured from there
    float Print;            // footprints here (Print decals), 0..1 after the snow that has filled them again
    float PrintDepth;       // metres the deepest of them sinks
    float3 PrintTilt;       // their slope, the tilt toward their floors (the weather applies it as the ground allows)
    float4 Blood;           // Blood decals here (BloodLayer): how much covers it, how thick, how dry; laid on after the weather
    float3 BloodTilt;       // the slope of their rims (the meniscus)
    float3 BloodTint;       // the most covering one's Tint
    uint BloodMaterial;     // ... and its material (ApplyBlood reads its colours)
};

// Metres of relief that count as a surface's high spot: the terrain's layers (gputerrain.fx, up to 0.05), a mesh's
// height map (gbuffer.fx: ~0.01 m at a tile a metre)
float ReliefScale(uint surfaceClass) { return surfaceClass == 1u ? 0.035 : surfaceClass == 2u ? PLANT_RELIEF : 0.008; }


// Camera-relative place of the surface at a pixel (the hardware depth; 0 = sky)
float3 SurfaceAt(Texture2D<float> depthTex, int2 px, out float depth)
{
    depth = depthTex.Load(int3(px, 0));
    return posFromDepth((float2(px) + 0.5) / ViewportSize, depth, CameraInverse).xyz;
}

// A lattice point's random value (0..1) by an integer hash (PCG's output step), with a seed for separate streams. No
// trig: the usual frac(sin(dot(p, k)) × big) loses its float precision at Eldermoor's coordinates (thousands of
// metres × the noise's scale), and the snow's patches came out as streaks along one axis (user, 2026-10-22).
float HashCell(int2 cell, uint seed)
{
    uint h = ((uint)cell.x * 0x8DA6B343u) ^ ((uint)cell.y * 0xD8163841u) ^ (seed * 0x9E3779B9u);
    h = h * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    return (h & 0xFFFFFFu) / 16777216.0;
}

// Rain striking a puddle: expanding rings in cells of 0.2 m, a drop a cell at a time, three layers out of step. The
// tilt of the water's surface in the decal's plane.
float2 RippleTilt(float2 p, float rate)
{
    float2 tilt = 0;
    [unroll]
    for (uint layer = 0; layer < 3; layer++)
    {
        float2 q = p * 5.0 + float2(layer * 0.37, layer * 0.71);
        int2 cell = (int2)floor(q);
        float h = HashCell(cell, 1u + layer);
        // Each cell strikes about once a second in heavy rain, less often in lighter
        float t = Time * (0.5 + 0.7 * rate) + h * 7.0;
        float dropTime = floor(t);
        float age = t - dropTime;
        uint drop = (uint)(int)dropTime * 4u + layer * 0x10000u;
        if (HashCell(cell, drop + 11u) > saturate(rate * 1.2))
            continue;
        float2 centre = 0.25 + 0.5 * float2(HashCell(cell, drop + 12u), HashCell(cell, drop + 13u));
        float2 d = frac(q) - centre;
        float r = length(d);
        float x = (r - age * 0.45) / 0.05;
        // A ring travelling out and fading: the slope of a damped wave across it
        float slope = cos(x * 3.14159) * exp(-x * x) * (1.0 - age) * (1.0 - age);
        tilt += d / max(r, 1e-3) * slope;
    }
    return tilt * 0.35;
}

// The screen-space displacement of the surface at `rel` raised h metres along `axis`, as gbuffer.fx writes it, faded at
// the screen's edges (the inversion never needs off-screen sources); viewZ its undisplaced view depth
float2 DisplacementFor(float3 rel, float3 axis, float h, out float viewZ)
{
    float4 clipPos = mul(float4(rel, 1.0), CameraRelativeVP);
    float4 clipDisp = mul(float4(rel + axis * h, 1.0), CameraRelativeVP);
    viewZ = clipPos.w;
    float2 ndcPos = clipPos.xy / clipPos.w;
    float2 displacement = (clipDisp.xy / clipDisp.w - ndcPos) * float2(0.5, -0.5);
    float2 screenUV = ndcPos * float2(0.5, -0.5) + 0.5;
    return displacement * saturate(min(min(screenUV.x, 1.0 - screenUV.x), min(screenUV.y, 1.0 - screenUV.y))
                                   / max(length(displacement), 1e-6));
}

// A blood decal (Settings.Blood) at this pixel: how much of it covers the surface (its spread so far, buried by the snow
// since), how thick and how dry it is there, and the tilt of its rim, kept on the surface for ApplyBlood, which lays it
// over the weather: blood on snow lies on the snow. Of several overlapping, the most covering one's material and tint;
// the rest is blended by cover. Its level (HeightOpacity) is the one part applied here, before the weather's relief
void BloodLayer(DecalRecord r, Settings S, Texture2D albedoTex, float2 uv, float2 uvDx, float2 uvDy, float2 tileSize,
    float3 invLen2, float3 tangent, float3 bitangent, float3 axis, float fade, float3 rel, float now, float snowFallen,
    inout Surface s)
{
    // Its age: a spawned one's since it was made; a placed one is spread out and as old as the material says
    bool spawned = (r.Flags & DECAL_SPAWNED) != 0u;
    float age = spawned ? max(now - r.SpawnTime, 0.0) : S.PlacedAge;
    float spread = spawned && S.SpreadTime > 0.0 ? saturate(age / S.SpreadTime) : 1.0;

    // The thickness's gradient (a mip as the screen needs, at least the first: the texels' steps are no slope): the
    // rim's slope, and how much the thickness changes from one pixel to the next
    uint tw, th;
    albedoTex.GetDimensions(tw, th);
    float2 size = float2(tw, th);
    float footprint = max(length(uvDx * size), length(uvDy * size));
    float mip = max(log2(max(footprint, 1e-6)), 1.0);
    float2 e = 1.5 * exp2(mip) / size;
    float2 grad = float2(albedoTex.SampleLevel(Sampler, uv + float2(e.x, 0), mip).a - albedoTex.SampleLevel(Sampler, uv - float2(e.x, 0), mip).a,
                         albedoTex.SampleLevel(Sampler, uv + float2(0, e.y), mip).a - albedoTex.SampleLevel(Sampler, uv - float2(0, e.y), mip).a)
                  / (2.0 * e);
    float perPixel = length(grad) * max(length(uvDx), length(uvDy));

    // The thickness, and the level its edge has reached: from the thickest part out, quick at first and slower as it
    // thins (the opacity's 1 at once, its 0 at SpreadTime). Read a mip and a half sharper than the screen asks: the edge
    // is a level of a smooth field, and drawn from a coarse mip it came out a polygon. A liquid's edge is sharp: 3 % of
    // the thickness wide, or a pixel where that is less
    float thick = albedoTex.SampleGrad(Sampler, uv, uvDx * 0.35, uvDy * 0.35).a;
    float level = 1.0 - sqrt(spread);
    float cover = smoothstep(level - 0.5 * perPixel, level + max(0.03, 0.5 * perPixel), thick) * fade;
    if (spawned && S.SnowFill > 0.0)
        cover *= 1.0 - saturate((snowFallen - r.SpawnSnow) / S.SnowFill);
    if (cover <= 0.001)
        return;

    // Dry: the thin parts first (a film a tenth as thick dries in half the time)
    float dry = saturate(age / max(S.DryTime, 1.0) * lerp(2.0, 0.75, thick));

    // The rim's slope per metre across the surface, × the depth of blood it stands for
    float2 slope = grad * tileSize * sqrt(float2(invLen2.x, invLen2.z));
    // Out of the blood, down its rim (the gradient points in, toward the thick)
    float3 tilt = -(tangent * slope.x + bitangent * slope.y) * (S.BloodDepth * S.Meniscus * (1.0 - 0.7 * dry));

    // Over what lies here already: the most covering one names the material
    if (cover >= s.Blood.x)
    {
        s.BloodMaterial = r.MaterialId;
        s.BloodTint = r.Tint;
    }
    float before = s.Blood.x;
    float total = cover + before * (1.0 - cover);
    float share = cover / max(total, 1e-4);
    s.Blood = float4(total, lerp(s.Blood.y, thick, share), lerp(s.Blood.z, dry, share), 0.0);
    s.BloodTilt = lerp(s.BloodTilt, tilt, share);

    // Its level: where it is thick it fills the ground's relief (HeightOpacity), its surface standing BloodDepth × the
    // thickness over the decal's plane (the screen-space displacement, as a puddle's water)
    float aH = cover * smoothstep(0.0, S.ThickAt, thick) * S.HeightOpacity;
    if (aH > 0.0)
    {
        float viewZ, h = S.BloodDepth * thick;
        float2 surface = DisplacementFor(rel, axis, h, viewZ);
        s.Displacement = lerp(s.Displacement, surface, aH);
        s.Depth = lerp(s.Depth, viewZ - h, aH);
    }
}

// The blood the decals left here (BloodLayer), laid over the surface after the weather: a red stain where thin, the
// blood's own colour where thick, darker and browner as it dries; level and glossy where it is wet and thick (the
// surface's own relief gone under it, a meniscus round its rim), dull once dried
void ApplyBlood(float3 geo, uint surfaceClass, inout Surface s)
{
    Settings S = LoadDecalSettings(MaterialsIdx, s.BloodMaterial);
    float cover = s.Blood.x, thick = s.Blood.y, dry = s.Blood.z;
    float body = smoothstep(0.0, max(S.ThickAt, 0.01), thick);
    // Soil and plants soak it up (the terrain, vegetation): it lies level only where it is thick, dull sooner, and never
    // glossier than SoakedRoughness. Glossy as on stone, its 4 % sheen of the sky outshone so dark a red at a glance and
    // splats on grass went mauve
    bool soaks = surfaceClass == 1u || surfaceClass == 2u;
    if (soaks)
    {
        body *= body;
        dry = max(dry, 0.5 * (1.0 - body));
    }

    float3 stain = s.Albedo.rgb * S.ThinColor;
    float3 colour = lerp(stain, S.Color * s.BloodTint, body);
    // Drying, darker and browner; its thin edge darkest (the ring a drying stain leaves)
    float ring = dry * (1.0 - smoothstep(0.0, 0.2, thick));
    colour *= lerp(1.0, S.DryColor, dry) * (1.0 - 0.35 * ring);
    s.Albedo.rgb = lerp(s.Albedo.rgb, colour, cover * S.AlbedoOpacity);

    // The film's surface: level where thick and wet (the depth's normal: the surface without its normal map), its rim.
    // Soaked into soil it keeps the ground's relief until it lies thick and fresh: flattened, an old splat on grass was
    // one smooth plate catching the sky
    float flat = cover * body * (soaks ? 1.0 - dry : 1.0 - 0.6 * dry);
    s.Normal.xyz = normalize(lerp(s.Normal.xyz, geo, flat) + s.BloodTilt * cover);
    // Soaked soil darkens as damp soil does, its sheen of the sky too (the ambient's occlusion): a dark red under the
    // sky's sheen at a glance read as pale pink
    if (soaks)
        s.Data.b *= 1.0 - 0.5 * cover;

    // Glossy while wet (a thin stain less so: the surface's own grain shows through), not metal
    float rough = lerp(S.WetRoughness, S.DryRoughness, dry);
    // Soaked in, thin or dried it is as rough as the soil it is in (any glossier, and its sheen at a glance washed so
    // dark a red out to pale pink); thick and fresh no glossier than SoakedRoughness
    if (soaks)
        rough = lerp(max(s.Data.r, S.SoakedRoughness), max(rough, S.SoakedRoughness), body * (1.0 - dry));
    s.Data.r = lerp(s.Data.r, rough, cover * lerp(0.6, 1.0, body));
    s.Data.g *= 1.0 - cover * body;
}

// One decal at this pixel: into its box, its receivers, its fades, its material, then its modes on the surface
void ApplyDecal(uint i, float3 rel, float3 geo, float3 dx, float3 dy, uint surfaceClass, float rain, float puddleFill,
    float snowFallen, float now, inout Surface s)
{
    StructuredBuffer<uint2> sorted = ResourceDescriptorHeap[SortedIdx];
    uint2 entry = sorted[i];
    StructuredBuffer<DecalRecord> records = ResourceDescriptorHeap[RecordsIdx];
    DecalRecord r = records[entry.x];
    float4x4 m = DecalMatrix(TransformsIdx, r);

    float3 d = rel - (m[3].xyz - CamPos);
    float3 lx = m[0].xyz, ly = m[1].xyz, lz = m[2].xyz;
    float3 invLen2 = 1.0 / float3(dot(lx, lx), dot(ly, ly), dot(lz, lz));
    float3 local = float3(dot(d, lx), dot(d, ly), dot(d, lz)) * invLen2;
    if (any(abs(local) > 0.5))
        return;

    Settings S = LoadDecalSettings(MaterialsIdx, r.MaterialId);
    if (((S.Receivers >> surfaceClass) & 1u) == 0u)
        return;

    float3 axis = normalize(ly);
    float3 tangent = normalize(lx), bitangent = -normalize(lz);  // the texture's u and v across the surface

    // Fades: by the angle between the surface and the axis, toward the box's top and bottom, with distance (the cull)
    float cosStart = cos(radians(S.AngleFade.x)), cosEnd = cos(radians(S.AngleFade.y));
    float fade = saturate((dot(geo, axis) - cosEnd) / max(cosStart - cosEnd, 1e-3));
    if (S.EdgeFade > 0.0)
        fade *= saturate((0.5 - abs(local.y)) / S.EdgeFade);
    fade *= asfloat(entry.y) * r.Opacity;
    if (fade <= 0.0)
        return;

    // The texture coordinates and their steps to the neighbouring pixels, from the neighbours' places
    uint cols = max(S.AtlasColumns, 1u), rows = max(S.AtlasRows, 1u);
    uint tile = DecalTile(r) % (cols * rows);
    float2 tileSize = 1.0 / float2(cols, rows);
    float2 uv = (float2(tile % cols, tile / cols) + float2(local.x + 0.5, 0.5 - local.z)) * tileSize;
    float2 uvDx = float2(dot(dx, lx) * invLen2.x, -dot(dx, lz) * invLen2.z) * tileSize;
    float2 uvDy = float2(dot(dy, lx) * invLen2.x, -dot(dy, lz) * invLen2.z) * tileSize;

    Texture2D albedoTex = ResourceDescriptorHeap[NonUniformResourceIndex(S.Albedo)];

    // A footprint: its depth from the opacity (a mip as the screen needs, at least the second: the tread's grain is no
    // depth), its slope the tilt toward its floor; filled in again by the snow fallen since it was made. What it does
    // is the ground's to say, so it only leaves itself on the surface here (ApplyWeather: Prints)
    if (S.Print)
    {
        uint tw, th;
        albedoTex.GetDimensions(tw, th);
        float2 size = float2(tw, th);
        float mip = max(log2(max(max(length(uvDx * size), length(uvDy * size)), 1e-6)), 1.0);
        float depth = albedoTex.SampleLevel(Sampler, uv, mip).a;
        float2 e = 1.5 * exp2(mip) / size;
        float2 grad = float2(albedoTex.SampleLevel(Sampler, uv + float2(e.x, 0), mip).a - albedoTex.SampleLevel(Sampler, uv - float2(e.x, 0), mip).a,
                             albedoTex.SampleLevel(Sampler, uv + float2(0, e.y), mip).a - albedoTex.SampleLevel(Sampler, uv - float2(0, e.y), mip).a);
        float2 pslope = grad / (2.0 * e) * tileSize * sqrt(float2(invLen2.x, invLen2.z));
        float refill = (r.Flags & DECAL_SPAWNED) != 0 ? saturate((snowFallen - r.SpawnSnow) / max(S.PrintFill, 1e-3)) : 0.0;
        float strength = fade * (1.0 - refill);
        s.Print = max(s.Print, depth * strength);
        s.PrintDepth = max(s.PrintDepth, S.PrintDepth * depth * strength);
        s.PrintTilt += (tangent * pslope.x + bitangent * pslope.y) * (S.PrintDepth * S.NormalStrength * strength);
        return;
    }

    if (S.Blood)
    {
        BloodLayer(r, S, albedoTex, uv, uvDx, uvDy, tileSize, invLen2, tangent, bitangent, axis, fade, rel, now,
                   snowFallen, s);
        return;
    }

    float4 albedo = albedoTex.SampleGrad(Sampler, uv, uvDx, uvDy);
    float3 colour = albedo.rgb * S.Color * r.Tint;

    // The opacity of colour and roughness, and that of normal and relief: one for plain decals; for a puddle the water
    // (all of them) and the damp (colour and roughness only), and its hollow and silt, there when dry too
    float paint = albedo.a, water = albedo.a;
    float body = 0.0, bowl = 0.0, level = 1.0, silt = 0.0, rim = 0.0;
    float2 slope = 0;
    if (S.RainFilled)
    {
        // The puddle's shape from the opacity blurred (mip 3 or coarser, as the screen needs): its specks are damp spots
        // round it, not water, and once the puddle was nearly full they speckled its edge with drops. The same depth
        // sinks the ground (DentDepth), and its slope per metre across the surface tilts the stones toward the middle
        uint tw, th;
        albedoTex.GetDimensions(tw, th);
        float2 size = float2(tw, th);
        float mip = max(log2(max(max(length(uvDx * size), length(uvDy * size)), 1e-6)) + 1.0, 3.0);
        // (faded out over the box's sides: blurred, the specks leave the depth above 0 out to the tile's edge, and the
        // box cut the silt off in a straight line)
        float sides = saturate((0.5 - max(abs(local.x), abs(local.z))) / 0.06);
        body = albedoTex.SampleLevel(Sampler, uv, mip).a * sides;
        // The hollow itself is a wide bowl, the depth two mips blurrier: from the outline's depth (flat middles, short
        // edges) its slope was a thin ring round the water and the hollow did not read
        float bowlMip = mip + 2.0;
        bowl = albedoTex.SampleLevel(Sampler, uv, bowlMip).a * sides;
        float2 e = 1.5 * exp2(bowlMip) / size;
        float2 grad = float2(albedoTex.SampleLevel(Sampler, uv + float2(e.x, 0), bowlMip).a - albedoTex.SampleLevel(Sampler, uv - float2(e.x, 0), bowlMip).a,
                             albedoTex.SampleLevel(Sampler, uv + float2(0, e.y), bowlMip).a - albedoTex.SampleLevel(Sampler, uv - float2(0, e.y), bowlMip).a);
        slope = grad / (2.0 * e) * tileSize * sqrt(float2(invLen2.x, invLen2.z)) * sides;
        // Rain makes it damp first, the damp spreading out from the middle; water once the rain's puddles are a quarter
        // full, its surface level with the shoreline. Drying runs back: the water goes, then the damp shrinks to the
        // middle, a stain that outlasts the water (the fill drains 4× slower than the ground dries: Weather.PuddleFill)
        float fill = saturate(puddleFill);
        float waterFill = saturate((fill - 0.25) / 0.75);
        level = 1.0 - waterFill;
        water = smoothstep(level, level + 0.08, body) * step(0.001, waterFill);
        float dampLevel = 1.0 - min(fill * 1.6, 1.0);
        paint = max(water, 0.6 * smoothstep(dampLevel, dampLevel + 0.15, albedo.a) * step(0.001, fill));
        // Dry, what the water left in the hollow: silt in the stones' joints, a dusting on their tops, and a darker line
        // where the water stood
        float relief = saturate((mul(float4(rel, 1.0), CameraRelativeVP).w - s.Depth) / ReliefScale(surfaceClass));
        silt = S.SiltOpacity * smoothstep(0.04, 0.35, bowl) * lerp(1.0, 0.5, relief);
        rim = smoothstep(0.1, 0.17, body) * (1.0 - smoothstep(0.17, 0.3, body)) * saturate(S.SiltOpacity * 2.0);
    }
    float aColour = paint * fade, aShape = water * fade;
    float aDent = S.RainFilled && S.DentDepth > 0.0 ? fade * S.HeightOpacity : 0.0;
    float aSilt = silt * fade;
    if (aColour <= 0.0 && aShape <= 0.0 && aDent <= 0.0 && aSilt <= 0.0 && rim <= 0.0)
        return;

    // Colour: a puddle's silt multiplies the ground by SiltColor (a set colour was a grey haze on bright sandstone and
    // would vanish on dark cobbles), and the water line darkens it; then the decal's colour (its water and damp darken
    // the silt too)
    if (aSilt > 0.0 || rim > 0.0)
        s.Albedo.rgb = lerp(s.Albedo.rgb, s.Albedo.rgb * S.SiltColor, aSilt) * (1.0 - 0.15 * rim * fade);
    float aA = aColour * S.AlbedoOpacity;
    if (S.AlbedoMode == 1u)
        s.Albedo.rgb *= lerp(1.0, colour, aA);
    else
        s.Albedo.rgb = lerp(s.Albedo.rgb, colour, aA);

    // A puddle's hollow: the silt evens out the stones in it, its slope tilts them toward the middle (a height field's
    // normal, axis + DentDepth × the depth's slope along the tangent and bitangent, steepened by NormalStrength)
    if (aDent > 0.0 || aSilt > 0.0)
    {
        float3 n0 = normalize(lerp(s.Normal.xyz, axis, aSilt * S.SiltFlatten));
        s.Normal.xyz = normalize(n0 + (tangent * slope.x + bitangent * slope.y) * (S.DentDepth * S.NormalStrength * aDent));
    }

    // Normal (the map's y flipped as gbuffer.fx does: OpenGL-convention maps), the rain's rings on a puddle's water
    float aN = aShape * S.NormalOpacity;
    if (aN > 0.0)
    {
        Texture2D normalTex = ResourceDescriptorHeap[NonUniformResourceIndex(S.Normal)];
        float2 nXY = (normalTex.SampleGrad(Sampler, uv, uvDx, uvDy).rg * 2.0 - 1.0) * S.NormalStrength;
        nXY.y = -nXY.y;
        // The rings fade out as a pixel grows past them (~2 cm): smaller, they lit single pixels, a sparkle far off
        float ripples = S.Ripples * (1.0 - smoothstep(0.01, 0.03, max(length(dx), length(dy))));
        if (ripples > 0.0 && rain > 0.0)
        {
            float3 world = rel + CamPos;
            nXY += RippleTilt(float2(dot(world, tangent), dot(world, bitangent)), rain) * ripples * water;
        }
        float3 n = normalize(tangent * nXY.x + bitangent * nXY.y + axis * sqrt(max(0.001, 1.0 - saturate(dot(nXY, nXY)))));
        s.Normal.xyz = S.NormalMode == 0u ? normalize(lerp(s.Normal.xyz, n, aN)) : normalize(s.Normal.xyz + (n - axis) * aN);
    }

    // Roughness, metal, AO (a puddle's dry silt first)
    if (aSilt > 0.0)
        s.Data.r = lerp(s.Data.r, S.SiltRoughness, aSilt);
    float aM = aColour * S.MaskOpacity;
    if (aM > 0.0)
    {
        Texture2D maskTex = ResourceDescriptorHeap[NonUniformResourceIndex(S.Mask)];
        float3 mask = maskTex.SampleGrad(Sampler, uv, uvDx, uvDy).rgb;
        s.Data.rgb = lerp(s.Data.rgb, float3(mask.r * S.Roughness, mask.g * S.Metal, mask.b), aM);
    }

    // Relief for the screen-space displacement: as gbuffer.fx writes it, along the axis out of the surface
    if (S.RainFilled)
    {
        // A puddle: the silt fills the stones' joints part of the way up (SiltFlatten × a high spot's relief), the
        // hollow sinks it all by the bowl × DentDepth; the water's surface flat, level with the shoreline (about the
        // depth at the water's edge)
        float viewZ;
        float hDent = -S.DentDepth * bowl;
        float2 dent = DisplacementFor(rel, axis, hDent, viewZ);
        if (aSilt > 0.0)
            s.Depth = lerp(s.Depth, min(s.Depth, viewZ - S.SiltFlatten * ReliefScale(surfaceClass)), saturate(aSilt * 2.0));
        if (aDent > 0.0)
        {
            s.Displacement += dent * aDent;
            s.Depth -= hDent * aDent;
            s.Dent -= hDent * aDent;
        }
        float aW = aShape * S.HeightOpacity;
        if (aW > 0.0)
        {
            float hWater = -S.DentDepth * level;
            float2 surface = DisplacementFor(rel, axis, hWater, viewZ);
            s.Displacement = lerp(s.Displacement, surface, aW);
            s.Depth = lerp(s.Depth, viewZ - hWater, aW);
        }
        return;
    }
    float aH = aShape * S.HeightOpacity;
    if (aH > 0.0)
    {
        Texture2D heightTex = ResourceDescriptorHeap[NonUniformResourceIndex(S.Height)];
        float h = lerp(S.HeightMin, S.HeightMax, heightTex.SampleGrad(Sampler, uv, uvDx, uvDy).r), viewZ;
        float2 displacement = DisplacementFor(rel, axis, h, viewZ);
        if (S.HeightMode == 1u)
        {
            s.Displacement = lerp(s.Displacement, displacement, aH);
            s.Depth = lerp(s.Depth, viewZ - h, aH);
        }
        else
        {
            s.Displacement += displacement * aH;
            s.Depth -= h * aH;
        }
    }
}

// Value noise for the snow's patches while it is thin (0..1)
float SnowNoise1(float2 p, uint seed)
{
    float2 i = floor(p), f = p - i;
    int2 c = (int2)i;
    float2 u = f * f * (3.0 - 2.0 * f);
    return lerp(lerp(HashCell(c, seed), HashCell(c + int2(1, 0), seed), u.x),
                lerp(HashCell(c + int2(0, 1), seed), HashCell(c + int2(1, 1), seed), u.x), u.y);
}
float SnowNoise(float2 xz) { return 0.65 * SnowNoise1(xz * 0.8, 101u) + 0.35 * SnowNoise1(xz * 3.1, 202u); }

#define SNOW_ALBEDO float3(0.70, 0.72, 0.76)   // packed old snow, a little blue: the dark palette's near white
#define SNOW_ROUGHNESS 0.8
// A leaf with a snow's shade (ApplyWeather): its share of snow is the cover that reaches it times how it faces up, times
// this, so an open leaf facing up is white from a cover of 1 / PLANT_SNOW_SHARE
#define PLANT_SNOW_SHARE 1.6
// Metres a pixel spans up to which a leaf's snow lies by its relief in full (its twigs first); by twice it, the plain
// share (ApplyWeather). Past it the height map's mips have averaged the twigs away and a cut on them misses the share:
// at 0.03 the spruces 45 m off were nearly bare beside the frosted ones past 90 m
#define PLANT_RELIEF_NEAR 0.01

// How much of the fall reaches a leaf by its snow's shade (1 open .. 0 shut in): linear, as the shade dims its light
// (gbuffer_foliage.fx), so that a blend of leaves takes the blend of their shares; none in the crown's most shut-in
// levels (from 4.9 of 7)
float PlantSnowExposure(float shade)
{
    return saturate((shade - 0.3) / 0.7);
}

// Value noise on a unit lattice (0..1) with its gradient, quintic fade (its slope is smooth too: lit normals show no
// lattice): x the value, yz d/dx, d/dy
float3 NoiseGrad(float2 p, uint seed)
{
    float2 i = floor(p), f = p - i;
    int2 c = (int2)i;
    float a = HashCell(c, seed), b = HashCell(c + int2(1, 0), seed);
    float d = HashCell(c + int2(0, 1), seed), e = HashCell(c + int2(1, 1), seed);
    float2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float2 du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
    float k = a - b - d + e;
    return float3(a + (b - a) * u.x + (d - a) * u.y + k * u.x * u.y,
                  du * float2(b - a + k * u.y, d - a + k * u.x));
}

// Deep snow's own surface over its large-scale normal `n` (world place, metres a pixel spans): a height field's slope
// tilting it, world-anchored so nothing swims. Drifts 20-100 cm high, 2-7 m across (value noise's typical slope is a
// third of its peak: lower ones did not read at all); wind ripples 1.5 cm high, 30 cm apart, in patches, their heading
// wandering slowly over the world (not today's wind, which would turn them); a fine grain,
// gone where a pixel outgrows it. Full snow cover had no shape at all, one flat white (user, 2026-10-23). `glint`: a
// crystal here (round, 1 in 25 cells of 6 mm, only while a pixel is smaller than a cell, so they cannot turn to noise
// far off) with its facet half-way between the light `toLight` and the eye `toEye`: a crystal flashes when it lines up
// so, and only ever brightens. Each with its own random tilt drew dark specks, most of them facing away from the sun.
// The caller makes it glossy. Laid in `space` (WeatherSpaceOf): the world's, or a moving thing's, so on a ship the
// drifts and crystals ride with it; its tilts turned back into the world by the space's axes
float3 SnowSurfaceNormal(WeatherSpace space, float3 world, float3 n, float footprint, float3 toLight, float3 toEye,
                         out float glint)
{
    float2 xz = WeatherPlace(space, world).xz;
    float2 slope = 0;
    float3 drift = NoiseGrad(xz / 7.0, 301u);
    slope += drift.yz * (1.0 / 7.0);
    float3 drift2 = NoiseGrad(xz / 2.3, 302u);
    slope += drift2.yz * (0.2 / 2.3);

    // Ripples: along their heading short (crests across it), across it longer, in patches. One prevailing heading that
    // wanders ±17° over 400 m, a 2.5 : 1 stretch and the lattice warped: a full turn every 90 m and 5.6 : 1 drew
    // straight parallel streaks (value noise's lattice rows) bending into swirls (user, 2026-10-23)
    float heading = 0.6 + (NoiseGrad(xz / 400.0, 303u).x - 0.5) * 0.6;
    float2 along = float2(cos(heading), sin(heading)), across = float2(-along.y, along.x);
    float2 q = float2(dot(xz, along) / 0.3, dot(xz, across) / 0.75);
    q += (float2(NoiseGrad(q * 0.37, 306u).x, NoiseGrad(q * 0.37 + 17.3, 307u).x) - 0.5) * 1.6;
    float3 ripple = NoiseGrad(q, 304u);
    float patches = smoothstep(0.35, 0.75, NoiseGrad(xz / 9.0, 308u).x);
    float rippleFade = (1.0 - smoothstep(0.02, 0.06, footprint)) * patches;
    slope += (along * (ripple.y / 0.3) + across * (ripple.z / 0.75)) * 0.015 * rippleFade;

    float3 grain = NoiseGrad(xz / 0.035, 305u);
    slope += grain.yz * (0.003 / 0.035) * (1.0 - smoothstep(0.003, 0.009, footprint));

    // The height field's normal on the large-scale surface (gentle slopes: the tilt added in the ground's plane, the
    // space's x and z: the world's, or the moving thing's as it heels and pitches)
    float3 sn = normalize(n - (space.X * slope.x + space.Z * slope.y));

    // Glints
    glint = 0.0;
    const float cell = 0.006;
    float glintFade = 1.0 - smoothstep(cell * 0.4, cell * 1.2, footprint);
    if (glintFade > 0.0)
    {
        int2 c = (int2)floor(xz / cell);
        if (HashCell(c, 401u) < 0.04 && toLight.y > 0.0)
        {
            float2 centre = 0.25 + 0.5 * float2(HashCell(c, 402u), HashCell(c, 403u));
            float2 d = frac(xz / cell) - centre;
            if (dot(d, d) < 0.1)
            {
                sn = normalize(toLight + toEye);
                glint = glintFade;
            }
        }
    }
    return sn;
}

// How much of the falling rain and snow reaches a surface (straight down, soft under eaves), looked for a little out
// from it: a wall in the open is not covered by its own top, a floor under a roof is. Vegetation takes the terrain's
// cover and how deep in its crown it lies (CrownExposure), not the crown's cover outright: that counted near the camera,
// where the cover map resolves a crown over its own lower branches, and not far off, where its coarse levels do not, so
// near trees stayed green and far ones white. A leaf that knows its depth brings its snow's shade in the vegetation flag
// (common.fx BroughtSnowShade; its share of the fall PlantSnowExposure): a far tree's cross-mesh card, since the map
// holds no top for vertical cards (they came out white where it had none and in green stripes where a card's edge had
// left one: user, 2026-10-23, "the snow on crossmeshes looks bad"), and a card with the generators' shade levels and its
// impostor (gbuffer_foliage.fx, gbuffer_impostor.fx), since the map is a still picture of a swaying crown in the LOD it
// had when the map was drawn (user, 2026-11-30)
// space: a place on something that moves under a WeatherFrame is sheltered by its own cover map too (FrameOpenness), so a
// ship's castles keep the fall off its decks wherever it sails; the world's map, which leaves it out under way, still
// gives what is over it where it stands now (a bridge)
float SurfaceOpenness(DecalFrame f, float3 rel, float3 geo, uint surfaceClass, float vegetationFlag, WeatherSpace space)
{
    WeatherShelter s;
    s.Levels = f.Shelter;
    s.Eye = f.ShelterEye;
    s.MinY = f.ShelterMinY;
    s.RangeY = f.ShelterRangeY;
    // The terrain's own pixels are the height field: it cannot cover them, and far off its coarse LODs lie under the
    // height map, which counted as cover and left the far slopes bare in streaks (2026-10-23)
    s.TerrainPages = surfaceClass == 1u ? 0u : f.TerrainPages;
    s.TerrainMaxHeight = f.TerrainMaxHeight;
    s.TerrainOrigin = f.TerrainOrigin;
    s.TerrainSize = f.TerrainSize;
    float crown = 1.0;
    if (surfaceClass == 2u)
    {
        float shade;
        crown = BroughtSnowShade(vegetationFlag, shade) ? PlantSnowExposure(shade) : CrownExposure(s, LinearClamp, rel + CamPos);
        [unroll]
        for (uint k = 0; k < SHELTER_LEVELS; k++)
            s.Levels[k].Size = 0.0;
    }
    float3 p = rel + CamPos + geo * 0.35;
    return crown * WeatherOpenness(s, LinearClamp, p + float3(0, 0.05, 0), 0.1) * FrameOpenness(s, LinearClamp, space, p, 0.15);
}

// The terrain's smooth normal at a place (world xz) from its heights (terrain_pages.hlsli): its own normal before its
// layers' normal maps (gputerrain.fx GetNormal), central differences a sample each way
float3 TerrainNormal(DecalFrame f, float2 xz)
{
    TerrainPagesParams t = LoadTerrain(f.TerrainPages);
    float2 s = (xz - t.Origin.xz) / t.Spacing;
    float scale = t.MaxHeight / (2.0 * t.Spacing);
    float dx = (TerrainHeight01AtSample(t, s + float2(1, 0)) - TerrainHeight01AtSample(t, s - float2(1, 0))) * scale;
    float dz = (TerrainHeight01AtSample(t, s + float2(0, 1)) - TerrainHeight01AtSample(t, s - float2(0, 1))) * scale;
    return normalize(float3(-dx, 1.0, -dz));
}

// The weather on an open surface (`open`: SurfaceOpenness; `normalVariance`: NormalVariance): wet (porous surfaces
// darken, smooth ones and flat open ground take a water film) and snow (on what faces up, patchy while it is thin,
// smoothing the relief). `geo` is the surface's smooth large-scale normal: on the terrain its height map's, on meshes
// their shape normal (gbuffer.fx), elsewhere the geometric normal from the depth. On the terrain that one is flat per
// triangle of the CDLOD mesh (on a low-poly rock too, 2026-10-24): deep snow was
// shaded in facets, steep triangles stayed bare edge to edge, and the normal bent halfway up lit the slopes that the
// shadow map darkens, so the terrain's shadow showed as long smears on the snow (user, 2026-10-23)
// hull: how wet a ship's hull is here from the water that reached up its side (x), how much of a running film is on it
// (y) and where its drops stand (z) with their gloss (w; HullWetness), wet as the rain makes it, in the open or not.
// space: what the snow's pattern is laid in (WeatherSpaceOf): the world, or a moving thing it rides with
// snowCover: how much snow lies at this place in the open, by its own cold (climate.hlsli SnowCoverAt)
void ApplyWeather(DecalFrame f, float3 rel, float3 geo, uint surfaceClass, float open, float snowCover, float normalVariance,
                  float4 hull, WeatherSpace space, inout Surface s)
{
    float hullWet = hull.x;
    // Emissive pixels (lamp glass, windows) hold their light in the albedo: left as they are
    if (s.Albedo.a > 0.01 || (open <= 0.0 && s.Print <= 0.0 && hullWet <= 0.0))
        return;
    float3 world = rel + CamPos;

    float3 N = normalize(s.Normal.xyz);
    float vegetation = s.Data.a < 0.75 ? 1.0 : 0.0;
    // How far this pixel stands up from its surface, 0..1: the linear depth's height bias (gbuffer.fx, gputerrain.fx)
    // over the terrain layers' 5 cm or a mesh's ~1 cm, from the floor of a puddle's hollow where one sank it. Snow lies
    // on the high spots first, the rain stands in the low ones; a hollow (0..1 over 5 cm of dent) gathers a little more
    // of it, its middle first, a little ahead of the ground round it. Saturated at 2 cm with a head start of 0.7 the
    // whole bowl went white at a cover of 0.2 while the street was still bare (user, 2026-10-23: "the puddles fill up
    // with snow too fast")
    float linearDepth = dot(rel, f.CameraForward);
    float relief = saturate(max(linearDepth - s.Depth + s.Dent, 0.0) / ReliefScale(surfaceClass));
    float hollow = saturate(s.Dent / 0.05);
    float footprint = linearDepth / f.PixelsPerMetre;   // metres a pixel spans

    // Snow: thin, it lies on the surface's high spots first (the stones' tops, pebbles, clods: their relief, which the
    // linear depth holds as its height bias, gbuffer.fx and gputerrain.fx), varied by soft drifts metres across; as it
    // deepens it fills down into the joints and hollows and buries them. Only what faces up; not on characters (they
    // move). A noise alone made random patches (user, 2026-10-22: "shouldnt it accumulate on the height spots first")
    float snow = 0.0;
    float cover = saturate(snowCover) * open;        // less falls where it is partly sheltered
    bool leafSnow = false;                           // a leaf that brought its snow's shade (below)
    if (cover > 0.0 && surfaceClass != 3u)
    {
        float up = smoothstep(0.35, 0.85, lerp(N.y, geo.y, cover)) * smoothstep(0.2, 0.6, geo.y);
        // Plants: their leaves are the high spots (they have no height bias of their own, so a crown in the open took
        // half the snow of the ground at full cover: user, 2026-10-23, "the trees dont have enough snow"), and their
        // drifts vary up the crown too, in clumps about a metre across: by the ground's position alone every column of
        // a crown had one value
        bool plant = surfaceClass == 2u;
        float shade;
        if (plant && BroughtSnowShade(s.Data.a, shade))
        {
            // A leaf that brought its snow's shade (its share of the fall is in `open` already, PlantSnowExposure): a
            // soft share, as much as falls on it and as much as it faces up, not a cut-off, and linear in both as its
            // light is. Its coarser LODs' larger cards and its impostor's texels stand for many leaves at once: a
            // cut-off on their blended level and normal went all white or all green (a spruce's coarse LOD white all
            // over, its impostor white only round its fringe: user, 2026-11-30), and so did a share through curves.
            // A linear share blended is the blend of the shares, so every form of the tree takes about as much as its
            // leaves would, as its light does (the generators set each LOD's levels for that). No noise: the world's
            // would slide over a crown swaying through it
            leafSnow = true;
            float share = saturate(cover * saturate(geo.y) * PLANT_SNOW_SHARE);
            // Up close the share lies on the sprig's high parts first, its twigs (its relief: the leaf's height map,
            // gbuffer_foliage.fx), a card flat white without it (user, 2026-11-30); where a pixel spans several twigs
            // (from PLANT_RELIEF_NEAR to twice it) the share as it is, so the coarser LODs and the impostor, all far,
            // keep taking the same
            float w = 0.08;
            float crisp = smoothstep(-w, w, relief - (1.0 + w - share * (1.0 + 2.0 * w)));
            snow = lerp(crisp, share, saturate(footprint / PLANT_RELIEF_NEAR - 1.0));
        }
        else
        {
            float lift = plant ? 1.0 : relief;
            float drift = plant ? SnowNoise((world.xz + world.y * float2(0.7, -0.5)) * 0.8)
                                : SnowNoise(WeatherPlace(space, world).xz * 0.35);
            float t = 1.0 - cover;
            snow = smoothstep(t - 0.06, t + 0.06, up * (0.1 + 0.5 * lift + 0.4 * drift + 0.2 * hollow)) * saturate(up * 3.0);
        }
    }

    // Footprints (Print decals, what they left in s.Print): thin snow is scraped off down to the ground, deep snow is
    // packed, the dent with the snow still in it, pressed smoother and a little darker. Soft ground (the terrain) takes
    // a shallow dent of its own, a dark damp one when wet; dry stone and paving none
    float snowHere = snow;      // before it was trodden off: where there is snow the print sinks in full
    float pressed = 0.0;
    float softGround = surfaceClass == 1u ? 1.0 : 0.0;
    if (s.Print > 0.0)
    {
        float deep = smoothstep(0.35, 0.85, cover);
        pressed = s.Print * deep;
        snow *= 1.0 - s.Print * (1.0 - deep);
    }

    float facing = geo.y >= 0.0 ? lerp(0.35, 1.0, geo.y) : saturate(0.35 + geo.y);
    float wet = saturate(f.Wetness) * open * facing * (surfaceClass == 3u ? 0.5 : 1.0) * (1.0 - snow);
    wet = max(wet, hullWet);
    if (wet > 0.0)
    {
        float rough = s.Data.r, metal = s.Data.g;
        float porosity = saturate((rough - 0.25) / 0.6) * (1.0 - metal) * (vegetation > 0.0 ? 0.5 : 1.0);
        s.Albedo.rgb *= lerp(1.0, 0.6, porosity * wet);
        // What the wet surface's roughness tends to: a water film on smooth ones, less on porous ones (the water sinks
        // in), glossier once flat open ground is soaked; never glossier than the pixel can hold of its normal map
        // (Kaplanyan & Hoffman's filtered roughness: the lobe widened by how much the normal changes to the next
        // pixel). Soaked flat ground went to a mirror (0.06) over the stones' bumps, and from mid distance, where the
        // bumps change from pixel to pixel, single pixels caught the sky: the plazas sparkled into noise (user,
        // 2026-10-23). Near, where a bump spans many pixels, the film stays glossy
        float soaked = saturate((wet - 0.6) / 0.4) * saturate((geo.y - 0.9) * 10.0)
                       * (surfaceClass == 3u ? 0.0 : 1.0) * (1.0 - vegetation);
        float film = lerp(0.1, rough * 0.4 + 0.1, porosity);
        film = lerp(film, min(film, 0.22), soaked);
        float film2 = film * film;
        film = sqrt(sqrt(saturate(film2 * film2 + min(2.0 * normalVariance, 0.18))));
        s.Data.r = lerp(rough, min(rough, film), wet);

        // A hull the sea has wetted: its colour deeper as well as darker (the water filling the wood's pores takes the
        // grey of its dry surface off: darkened alone it reads as painted darker), and under the water still running
        // off it a film, glossy and smooth over the planks' grain (filtered as above, so it does not sparkle from afar)
        if (hullWet > 0.0)
        {
            float lum = dot(s.Albedo.rgb, float3(0.3, 0.59, 0.11));
            s.Albedo.rgb = max(lerp(lum.xxx, s.Albedo.rgb, 1.0 + 0.2 * hullWet * porosity), 0.0);
            if (hull.y > 0.0)
            {
                float sheen = sqrt(sqrt(saturate(0.07 * 0.07 * 0.07 * 0.07 + min(2.0 * normalVariance, 0.18))));
                s.Data.r = lerp(s.Data.r, min(s.Data.r, sheen), hull.y);
                s.Normal.xyz = normalize(lerp(s.Normal.xyz, geo, 0.6 * hull.y));
                s.Albedo.rgb *= lerp(1.0, 0.88, hull.y * porosity);
            }
            // Its drops catch the light: a bead holds every normal round the hull's, so the one halfway between the
            // light and the eye shines (as the snow's crystals do, SnowSurfaceNormal). A drop smaller than a pixel would
            // flicker from pixel to pixel as the ship moves: they fade out from a centimetre a pixel
            float drop = hull.z * (1.0 - smoothstep(0.4, 1.0, footprint / HULL_DROP_CELL));
            if (drop > 0.0)
            {
                float3 toLight = float3(0, 1, 0);
                if (AtmosphereIdx != 0)
                {
                    AtmosphereParams A = LoadAtmosphere();
                    toLight = A.SunDirection.y > 0.0 ? A.SunDirection : A.MoonDirection;
                }
                float3 H = normalize(toLight - normalize(rel));
                drop *= smoothstep(0.05, 0.3, dot(H, geo));
                s.Normal.xyz = normalize(lerp(s.Normal.xyz, H, drop));
                s.Data.r = lerp(s.Data.r, hull.w, drop);
            }
        }

        // Water standing in the low spots of soaked flat ground, the joints first, rising as the rain's puddles fill:
        // flat (the surface's own normal, not the stones'), a mirror. Where a pixel spans more than the joints the
        // share blends instead of flickering between stone and water
        if (soaked > 0.0)
        {
            float level = 0.1 + 0.25 * saturate(f.PuddleFill);
            float soft = 0.05 + 0.3 * saturate(footprint / 0.02);
            float water = soaked * (1.0 - smoothstep(level - soft, level + soft, relief));
            s.Data.r = lerp(s.Data.r, 0.04, water);
            s.Normal.xyz = normalize(lerp(s.Normal.xyz, geo, water));
        }
    }
    // A print in wet soft ground: darker, water in it
    if (s.Print > 0.0 && wet > 0.0 && softGround > 0.0)
    {
        float muddy = s.Print * wet;
        s.Albedo.rgb *= lerp(1.0, 0.7, muddy);
        s.Data.r = lerp(s.Data.r, min(s.Data.r, 0.2), muddy);
    }

    if (snow > 0.0)
    {
        // A thin dusting lets the ground show through; deep snow is its own surface, smooth over the stones' relief
        // (their normals, AO and displacement buried under it). Thin, it lies on the relief and keeps it.
        // (deeper sooner in a hollow, the snow drifted into it)
        float dust = snow * lerp(0.45, 1.0, smoothstep(0.0, 0.6, cover + 0.1 * hollow));
        float buried = snow * smoothstep(0.3, 0.9, cover + 0.1 * hollow);
        s.Albedo.rgb = lerp(s.Albedo.rgb, SNOW_ALBEDO, dust);
        s.Data.rgb = lerp(s.Data.rgb, float3(SNOW_ROUGHNESS, 0.0, lerp(s.Data.b, 1.0, buried)), dust);
        // Deep snow's own surface (drifts, ripples, grain, a few glinting crystals)
        float glint;
        float3 toLight = float3(0, 1, 0);
        if (AtmosphereIdx != 0)
        {
            AtmosphereParams A = LoadAtmosphere();
            toLight = A.SunDirection.y > 0.0 ? A.SunDirection : A.MoonDirection;
        }
        // (not on a leaf with its snow's shade: the surface's drifts, ripples and crystals lie in the world, and a crown
        // swaying through them slid under its snow again; the leaf keeps its own normal)
        float3 snowN = N;
        glint = 0.0;
        if (!leafSnow)
            snowN = SnowSurfaceNormal(space, world, geo, footprint, toLight, -normalize(rel), glint);
        s.Normal.xyz = normalize(lerp(N, snowN, buried));
        s.Data.r = lerp(s.Data.r, 0.15, glint * buried * (1.0 - pressed));
        s.Displacement *= 1.0 - buried;
        // Packed by a foot: a little darker, smoother, no crystals
        s.Albedo.rgb *= lerp(1.0, 0.86, pressed * dust);
        s.Data.r = lerp(s.Data.r, 0.6, pressed * buried);
    }

    // The prints' dent, as deep as the ground lets it be: in full where there was snow (trodden off or packed), half on
    // soft ground without it, none on dry stone and paving
    if (s.PrintDepth > 0.0)
    {
        float give = max(softGround * 0.5, saturate(snowHere * 2.0));
        if (give > 0.0)
        {
            float h = -s.PrintDepth * give, viewZ;
            float2 disp = DisplacementFor(rel, geo, h, viewZ);
            s.Displacement += disp;
            s.Depth -= h;
            s.Normal.xyz = normalize(s.Normal.xyz + s.PrintTilt * give);
        }
    }
}

groupshared uint g_TileMask[DECAL_MASK_WORDS];
groupshared uint g_TileAny;
groupshared float3 g_Normals[DECAL_TILE * DECAL_TILE];

// How much the surface's normal changes from this pixel to the next (screen-space variance, Kaplanyan & Hoffman's
// filtered roughness: σ² 0.25 of a pixel's filter): the tile's normals as the opaque pass wrote them, the neighbour on
// the other side at the tile's edge, none toward the sky or off the screen
float NormalVariance(uint2 t, float3 n)
{
    uint ix = t.x + 1u < DECAL_TILE ? t.x + 1u : t.x - 1u;
    uint iy = t.y + 1u < DECAL_TILE ? t.y + 1u : t.y - 1u;
    float3 nx = g_Normals[t.y * DECAL_TILE + ix], ny = g_Normals[iy * DECAL_TILE + t.x];
    float3 dx = dot(nx, nx) > 0.25 ? nx - n : 0.0;
    float3 dy = dot(ny, ny) > 0.25 ? ny - n : 0.0;
    return 0.25 * (dot(dx, dx) + dot(dy, dy));
}

[numthreads(DECAL_TILE, DECAL_TILE, 1)]
void CSDecals(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint gi : SV_GroupIndex)
{
    StructuredBuffer<DecalFrame> frames = ResourceDescriptorHeap[FrameIdx];
    DecalFrame f = frames[0];
    uint count = VisibleCount();
    uint words = (count + 31u) / 32u;

    if (gi == 0)
        g_TileAny = 0u;
    GroupMemoryBarrierWithGroupSync();
    RWByteAddressBuffer masks = ResourceDescriptorHeap[MasksUAVIdx];
    uint tile = gid.y * f.TilesX + gid.x;
    for (uint w = gi; w < words; w += DECAL_TILE * DECAL_TILE)
    {
        uint bits = masks.Load((tile * DECAL_MASK_WORDS + w) * 4u);
        g_TileMask[w] = bits;
        if (bits != 0u)
            InterlockedOr(g_TileAny, 1u);
    }
    GroupMemoryBarrierWithGroupSync();

    if (g_TileAny == 0u && f.WeatherOn == 0u && HullCount == 0u)
        return;
    int2 px = int2(gid.xy * DECAL_TILE + gtid.xy);
    bool onScreen = all(float2(px) < ViewportSize);

    Texture2D<float> depthTex = ResourceDescriptorHeap[DepthTexIdx];
    RWTexture2D<float4> normalUav = ResourceDescriptorHeap[NormalUAVIdx];
    float depth;
    float3 rel = SurfaceAt(depthTex, px, depth);
    // The tile's normals before anything here changes them (NormalVariance); 0 where there is no surface
    g_Normals[gi] = onScreen && depth > 0.0 ? normalUav[px].xyz : 0.0;
    GroupMemoryBarrierWithGroupSync();
    if (!onScreen || depth <= 0.0)
        return;                                         // off the screen, the sky

    // The geometric normal and the steps to the neighbours, from the depth: of the two neighbours on each axis the one
    // whose step is smaller (an edge of the surface lies toward the other)
    float dl, dr, du, dd;
    float3 pl = SurfaceAt(depthTex, px + int2(-1, 0), dl), pr = SurfaceAt(depthTex, px + int2(1, 0), dr);
    float3 pu = SurfaceAt(depthTex, px + int2(0, -1), du), pd = SurfaceAt(depthTex, px + int2(0, 1), dd);
    float3 dx = abs(dr - depth) < abs(depth - dl) ? pr - rel : rel - pl;
    float3 dy = abs(dd - depth) < abs(depth - du) ? pd - rel : rel - pu;
    float3 geo = normalize(cross(dy, dx));
    if (dot(geo, -rel) < 0.0)
        geo = -geo;

    Texture2D<uint> ids = ResourceDescriptorHeap[EntityIdTexIdx];
    uint entityId = ids.Load(int3(px, 0));
    uint surfaceClass = entityId >> 30;

    RWTexture2D<float4> albedoUav = ResourceDescriptorHeap[AlbedoUAVIdx];
    RWTexture2D<float4> dataUav = ResourceDescriptorHeap[DataUAVIdx];
    RWTexture2D<float> depthUav = ResourceDescriptorHeap[LinearDepthUAVIdx];
    RWTexture2D<float2> heightUav = ResourceDescriptorHeap[HeightUAVIdx];
    Surface s;
    s.Albedo = albedoUav[px];
    s.Normal = normalUav[px];
    s.Data = dataUav[px];
    s.Depth = depthUav[px];
    s.Displacement = heightUav[px];
    s.Dent = 0.0;
    s.Print = 0.0;
    s.PrintDepth = 0.0;
    s.PrintTilt = 0.0;
    s.Blood = 0.0;
    s.BloodTilt = 0.0;
    s.BloodTint = 1.0;
    s.BloodMaterial = 0u;
    Surface before = s;

    // A mesh that follows a frame (a ship, a cart): the weather's pattern on it and its cover ride with it. Its transform
    // slot from EntityId (part in bits 0-7, slot in 8-29), looked up only while there is weather
    // The weather at this place: what the camera's has left on open surfaces (wet, puddles, the rain's rings) and the
    // snow by the place's own cold (climate.hlsli): a cold land is white while the camera stands in a dry one, and no
    // snow reaches a warm one from a snowfall elsewhere. Where none of it reaches the pixel its cover is not looked up
    float snowHere = 0.0;
    bool weatherHere = false;
    // A character takes the weather where it is drawn, from its body's own state, and says so in its normal's w
    // (gbuffer_skinned.fx); what hangs on a body takes the body's too (below)
    bool ownWeather = surfaceClass == 3u && s.Normal.w < 0.5;
    if ((f.WeatherOn & 1u) != 0u && !ownWeather)
    {
        snowHere = SnowCoverAt(f.ClimateMap, f.ClimateRect, f.ClimateNow, LinearClamp, rel + CamPos, f.SnowCover,
                               f.SnowUniform != 0u);
        // None on the seabed: the sea is no WaterBody, so the cover map does not hold its surface. A cold land's snow
        // shone white through its coast's shallows
        if (rel.y + CamPos.y < f.SeaLevel)
            snowHere = 0.0;
        weatherHere = snowHere > 0.0 || f.Wetness > 0.001 || f.PuddleFill > 0.001 || f.Rain > 0.001;
    }

    WeatherSpace space = WorldWeatherSpace();
    if (surfaceClass == 0u && (weatherHere || (f.WeatherOn & 2u) != 0u) && WeatherFramesIdx != 0)
    {
        space = WeatherSpaceOf((entityId & 0x3FFFFFFFu) >> 8);
        if (space.Body != 0u)
        {
            if (BodyWeatherIdx != 0u)
                weatherHere = false;
            else
                space = WorldWeatherSpace();    // bodies have no weather of their own: as a house's wall
        }
    }

    // The weather reaches puddles and surfaces alike: a puddle under a stall's roof stays dry, no rings under an eave
    float open = weatherHere ? SurfaceOpenness(f, rel, geo, surfaceClass, s.Data.a, space) : 1.0;
    if (g_TileAny != 0u)
    {
        for (uint w2 = 0; w2 < words; w2++)
        {
            uint bits = g_TileMask[w2];
            while (bits != 0u)
            {
                uint b = firstbitlow(bits);
                bits &= bits - 1u;
                ApplyDecal(w2 * 32u + b, rel, geo, dx, dy, surfaceClass, f.Rain * open, f.PuddleFill * open,
                           f.SnowFallen, f.Time, s);
            }
        }
    }
    // A ship's hull wet where the water has reached up its side (meshes only: the hulls are), on the outside of its
    // planking as its own shape faces (the mesh's normal without the normal map, else the depth's), turned to the eye
    float4 hull = 0.0;
    if (HullCount > 0u && surfaceClass == 0u)
    {
        float3 hullN = geo, meshN;
        if (UnpackShapeNormal(s.Normal.w, meshN))
            hullN = dot(meshN, geo) < 0.0 ? -meshN : meshN;
        hull = HullWetness(rel + CamPos, hullN);
    }
    // (also where footprints lie in dry weather: what they do there is the ground's to say)
    if (weatherHere || s.Print > 0.0 || hull.x > 0.0)
    {
        // (vegetation: its own dome normal, gbuffer_foliage.fx / gbuffer_crossmesh.fx: the depth's normal of a far tree's
        // vertical cards pointed sideways, and the snow stopped a few hundred metres out, far trees stood green)
        float3 largeN = geo, shapeN;
        if (surfaceClass == 1u && f.TerrainPages != 0)
            largeN = TerrainNormal(f, rel.xz + CamPos.xz);
        // Meshes: their shape without the normal map (gbuffer.fx, PackShapeNormal), smooth over the triangles as the
        // mesh's normals are. The depth's normal is flat per triangle: on a low-poly rock the deep snow lay and shaded
        // in facets, whole triangles white beside bare ones (user, 2026-10-24). Turned to the side the eye sees, as the
        // depth's normal is (a two-sided mesh from behind)
        else if (surfaceClass == 0u && UnpackShapeNormal(s.Normal.w, shapeN))
            largeN = dot(shapeN, geo) < 0.0 ? -shapeN : shapeN;
        else if (surfaceClass == 2u)
        {
            largeN = normalize(s.Normal.xyz);
            // A leaf seen from below shows its bare underside: the depth's normal (the leaf card, turned to the eye)
            // points down. The G-buffer's normal cannot say so: two-sided cards, and the dome normal faces up on both
            open *= smoothstep(-0.5, -0.15, geo.y);
        }
        ApplyWeather(f, rel, largeN, surfaceClass, open, snowHere, NormalVariance(gtid.xy, before.Normal.xyz), hull, space, s);
    }
    // A shield, a sword, a pack: its body's weather in its own axes (emissive pixels left alone, as ApplyWeather does)
    if (space.Body != 0u && s.Albedo.a <= 0.01)
    {
        StructuredBuffer<float4> bodies = ResourceDescriptorHeap[BodyWeatherIdx];
        float4 state = bodies[space.Body];
        float3 shapeN, largeN = geo;
        if (UnpackShapeNormal(s.Normal.w, shapeN))
            largeN = dot(shapeN, geo) < 0.0 ? -shapeN : shapeN;
        float3 place = WeatherPlace(space, rel + CamPos);
        float2 share = BodyBoneShare(space.Body, 0u, place, float3(dot(largeN, space.X), dot(largeN, space.Y), dot(largeN, space.Z)));
        BodyWeatherSurface(state, bodies[space.Body + 1u].y, place, share.x, share.y, dx, dy,
                           float3(dot(dx, space.X), dot(dx, space.Y), dot(dx, space.Z)),
                           float3(dot(dy, space.X), dot(dy, space.Y), dot(dy, space.Z)),
                           s.Data.b, s.Albedo.rgb, s.Data.r, s.Data.g, s.Data.b, s.Normal.xyz);
    }
    // Blood lies on whatever the weather left (snow, wet stone)
    if (s.Blood.x > 0.0)
        ApplyBlood(geo, surfaceClass, s);

    if (any(s.Albedo != before.Albedo))
        albedoUav[px] = s.Albedo;
    if (any(s.Normal != before.Normal))
        normalUav[px] = s.Normal;
    if (any(s.Data != before.Data))
        dataUav[px] = s.Data;
    if (s.Depth != before.Depth)
        depthUav[px] = s.Depth;
    if (any(s.Displacement != before.Displacement))
        heightUav[px] = s.Displacement;
}
