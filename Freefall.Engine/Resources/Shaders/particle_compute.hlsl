// GPU Particle System — Compute Pipeline
// One pool for every emitter (see particle_common.hlsli). Two dispatches per rendered view:
//   CSCull      one thread per emitter: frustum + Hi-Z test of its bounds -> Visibility[emitter]
//   CSSimulate  one group per pool chunk: respawn / integrate / collide every particle, then append
//               the live ones of visible emitters to the draw list of their render mode
// There is no dead list: each emitter's slots form a ring and the CPU says which slots respawn.
//
// Mesh emitters (PARTICLE_MODE_MESH) run the same two a phase earlier (Phase 1), at the head of the opaque pass, over their
// own chunks only: they are drawn into the G-buffer and the sun's cascades, which come before the transparent pass. Their
// particles go to a list per emitter (MeshList) with arguments per emitter row (MeshArgs); CSMeshShadow, in the shadow pass,
// lists each live one once per cascade it falls in.

// CSSeaField, before CSSimulate when the weather falls near the sea: the sea's surface with its waves at the points of a
// grid round the camera, where rain and snow end and the rain's splashes are born (the sea is in no capture, and moves).
#pragma kernel CSCull
#pragma kernel CSSimulate
#pragma kernel CSMeshShadow
#pragma kernel CSSeaField
#pragma kernel CSRainImpactsClear

#include "particle_common.hlsli"
#include "ocean_surf.hlsli"
#include "weather_cover.hlsli"

// The renderer's frustum constants for this view (root slot 1). Layout = cull_instances.hlsl.
cbuffer FrustumPlanes : register(b0)
{
    float4 Plane0;
    float4 Plane1;
    float4 Plane2;
    float4 Plane3;
    float4 Plane4;
    float4 Plane5;
    row_major float4x4 OcclusionProjection; // previous frame's VP: matches the Hi-Z pyramid
    uint HiZSrvIdx;        // 0 = disabled
    float2 HiZSize;
    uint HiZMipCount;
    float NearPlane;
    uint CullStatsUAVIdx;
    uint DebugMode;
    float ProjScale;
    float3 CameraPosition;
    uint SortDirection;
};

// Written once per frame by the view that simulates (root slot 2; ParticleSystem.FrameData)
cbuffer ParticleFrame : register(b1)
{
    row_major float4x4 CollisionViewProjection; // VP the depth GBuffer was rendered with
    row_major float4x4 ShelterViewProjection;   // world -> the sky captures' top-down slice (SkyCapture.Shelter)
    uint ShelterDepthIdx;                       // Texture2DArray<float>: the captures' depth; 0 = not drawn yet
    uint ShelterSlice;
    uint TerrainPagesIdx;                   // the terrain's baked heights (sky_visibility.hlsli TerrainCover); 0 = none
    float TerrainMaxHeight;
    float3 TerrainOrigin;
    uint BurstPlacesIdx;                    // StructuredBuffer<BurstPlace>: this frame's places (BurstAt), read only for an emitter with Places
    float2 TerrainSize;
    uint WaterSlice;                        // the captures' top-down slice of the lakes' and rivers' surfaces alone; 0 = none
    float SnowDrift;                        // Weather.SnowDrift: how much lying snow the wind lifts (SHAPE_SNOW_EDGE)
};

SamplerState LinearClampSampler : register(s2);

cbuffer PushConstants : register(b3)
{
    uint EmittersIdx;            //  0  StructuredBuffer<ParticleEmitter>
    uint ChunkMapIdx;            //  1  StructuredBuffer<uint>: chunk -> emitter row, PARTICLE_NO_EMITTER when free
    uint ParticleCoreUAVIdx;     //  2  RWStructuredBuffer<ParticleCore>
    uint ParticleVisualUAVIdx;   //  3  RWStructuredBuffer<ParticleVisual>
    uint VisibilityUAVIdx;       //  4  RWStructuredBuffer<uint>, one per emitter row
    uint DrawListUAVIdx;         //  5  RWStructuredBuffer<uint>, PoolSlots entries per render mode
    uint DrawArgsUAVIdx;         //  6  RWStructuredBuffer<uint>, 4 per render mode (DrawInstanced args)
    uint EmitterCount;           //  7
    uint PoolSlots;              //  8  slots in the pool = size of one draw list
    uint SimulateFlag;           //  9  0 = another view already advanced this frame: only build draw lists
    float DeltaTime;             // 10
    uint DepthTexIdx;            // 11  linear view-space depth GBuffer (0 = none)
    uint NormalTexIdx;           // 12  world-space normal GBuffer (0 = none)
    float SimTime;               // 13  seconds, moves the turbulence field
    uint OceanDataIdx;           // 14  StructuredBuffer<OceanData>, the ocean drawn this frame (shape Surf), 0 = none
    uint Phase;                  // 15  0 = the sprite emitters (transparent pass), 1 = the mesh emitters (opaque pass)
    uint MeshArgsUAVIdx;         // 16  RWStructuredBuffer<uint>, PARTICLE_MESH_ARGS per emitter row (mesh emitters')
    uint MeshListUAVIdx;         // 17  RWStructuredBuffer<uint>: the camera's mesh lists (Phase 1) / the cascades' (CSMeshShadow)
    uint ChunkOffset;            // 18  the chunk the dispatch's first group takes
    uint CascadesIdx;            // 19  StructuredBuffer<ParticleCascade>: the sun's cascades this frame (CSMeshShadow)
    uint CascadeCount;           // 20
    uint ParticleCoreIdx;        // 21  StructuredBuffer<ParticleCore>: the pool as the opaque pass left it (CSMeshShadow)
    uint SeaFieldIdx;            // 22  RWStructuredBuffer<float>: the sea's height round the camera (CSSeaField); 0 = none
    float SeaFieldOriginX;       // 23  world x, z of its first point
    float SeaFieldOriginZ;       // 24
    uint RainImpactsIdx;         // 25  RWStructuredBuffer<uint>: where the rain strikes the water (RainImpacts); 0 = none
    uint RainNowMs;              // 26  RainImpacts.NowMs: the clock its stamps are on
};

// common.fx CascadeData (GPUCuller.CascadeData, 240 bytes): only the planes are read
struct ParticleCascade
{
    float4 Planes[6];
    row_major float4x4 VP;
    row_major float4x4 PrevVP;
    float4 SplitDistances;
};

#define COLL_NONE    0
#define COLL_PLANE   1
#define COLL_DEPTH   2
#define COLL_CEILING 3      // a plane from below: a water surface for bubbles and what floats in the water

#define RESP_KILL   0
#define RESP_BOUNCE 1

// Must match C# EmissionShape / EmitDirectionMode
#define SHAPE_POINT      0
#define SHAPE_SPHERE     1
#define SHAPE_HEMISPHERE 2
#define SHAPE_CIRCLE     3
#define SHAPE_BOX        4
#define SHAPE_CONE       5
#define SHAPE_SURF       6
#define SHAPE_GROUND     7
#define SHAPE_SNOW_EDGE  8

#define DIR_DIRECTIONAL  0
#define DIR_RADIAL       1
#define DIR_RANDOM       2

// ────────────── Culling helpers (same tests as cull_instances.hlsl) ──────────────

bool IsVisible(float3 center, float radius)
{
    float4 planes[6] = { Plane0, Plane1, Plane2, Plane3, Plane4, Plane5 };

    for (uint i = 0; i < 6; i++)
    {
        if (dot(planes[i].xyz, center) + planes[i].w > radius)
            return false;
    }
    return true;
}

// True if the sphere is fully behind the previous frame's depth pyramid
bool IsOccluded(float3 worldCenter, float worldRadius)
{
    if (HiZSrvIdx == 0) return false;

    float4 clipCenter = mul(float4(worldCenter, 1.0), OcclusionProjection);
    // Camera inside or behind the sphere: cannot be tested
    if (clipCenter.w - worldRadius <= NearPlane) return false;

    float3 ndc = clipCenter.xyz / clipCenter.w;
    float2 uv = ndc.xy * float2(0.5, -0.5) + 0.5;
    if (any(uv < 0.0) || any(uv > 1.0)) return false;

    Texture2D<float> hiZ = ResourceDescriptorHeap[HiZSrvIdx];

    float w, h, levels;
    hiZ.GetDimensions(0, w, h, levels);

    float projScale = abs(OcclusionProjection._m11);
    projScale = projScale < 0.001 ? 1.0 : projScale;
    float screenRadius = (worldRadius * projScale / clipCenter.w) * h * 0.5;

    float mipLevel = min(ceil(log2(max(screenRadius * 2, 1.0))), levels - 1.0);
    uint mip = (uint)mipLevel;

    float mipW, mipH, unused;
    hiZ.GetDimensions(mip, mipW, mipH, unused);
    float2 mipSize = float2(mipW, mipH);

    int2 baseCoord = int2(uv * mipSize - 0.5);
    int2 maxCoord = int2(mipSize) - 1;

    float d0 = hiZ.Load(int3(clamp(baseCoord,             int2(0, 0), maxCoord), mip));
    float d1 = hiZ.Load(int3(clamp(baseCoord + int2(1, 0), int2(0, 0), maxCoord), mip));
    float d2 = hiZ.Load(int3(clamp(baseCoord + int2(0, 1), int2(0, 0), maxCoord), mip));
    float d3 = hiZ.Load(int3(clamp(baseCoord + int2(1, 1), int2(0, 0), maxCoord), mip));

    float sampledDepth = max(max(d0, d1), max(d2, d3));
    return clipCenter.w - worldRadius > sampledDepth;
}

// ────────────── RNG (PCG Hash) ──────────────

uint pcg_hash(uint input)
{
    uint state = input * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float rand01(uint seed)
{
    return float(pcg_hash(seed)) / 4294967295.0;
}

float rand_range(float lo, float hi, uint seed)
{
    return lerp(lo, hi, rand01(seed));
}

float3 rand_direction(uint seed)
{
    float z = rand01(seed) * 2.0 - 1.0;
    float a = rand01(seed + 1u) * 6.283185307;
    float r = sqrt(1.0 - z * z);
    return float3(r * cos(a), r * sin(a), z);
}

// Uniform random direction inside a cone of half-angle acos(cosMax) around +Z.
float3 rand_cone_z(float cosMax, uint seed)
{
    float z = lerp(cosMax, 1.0, rand01(seed));
    float a = rand01(seed + 1u) * 6.283185307;
    float r = sqrt(saturate(1.0 - z * z));
    return float3(r * cos(a), r * sin(a), z);
}

// Orthonormal basis around an arbitrary unit axis (Duff et al.)
void basis_from_axis(float3 n, out float3 t, out float3 b)
{
    float s = n.z >= 0.0 ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float c = n.x * n.y * a;
    t = float3(1.0 + s * n.x * n.x * a, s * c, -s * n.x);
    b = float3(c, s + n.y * n.y * a, -n.y);
}

// Random direction within a cone of half-angle acos(cosMax) around 'axis'.
float3 rand_cone(float3 axis, float cosMax, uint seed)
{
    float3 t, b;
    basis_from_axis(axis, t, b);
    float3 d = rand_cone_z(cosMax, seed);
    return t * d.x + b * d.y + axis * d.z;
}

// Uniform point on a unit disc (XZ plane), or on its rim when shell != 0.
float3 rand_disc_xz(uint seed, uint shell)
{
    float a = rand01(seed) * 6.283185307;
    float r = shell != 0 ? 1.0 : sqrt(rand01(seed + 1u));
    return float3(r * cos(a), 0.0, r * sin(a));
}

// ────────────── Turbulence ──────────────

float lattice(int3 p, uint seed)
{
    return rand01(((uint)p.x * 73856093u) ^ ((uint)p.y * 19349663u) ^ ((uint)p.z * 83492791u) ^ seed);
}

// Gradient of 3D value noise (quintic interpolation, analytic derivatives)
float3 noise_gradient(float3 x, uint seed)
{
    float3 cell = floor(x);
    float3 w = x - cell;
    int3 i = (int3)cell;

    float3 u = w * w * w * (w * (w * 6.0 - 15.0) + 10.0);
    float3 du = 30.0 * w * w * (w * (w - 2.0) + 1.0);

    float a = lattice(i, seed);
    float b = lattice(i + int3(1, 0, 0), seed);
    float c = lattice(i + int3(0, 1, 0), seed);
    float d = lattice(i + int3(1, 1, 0), seed);
    float e = lattice(i + int3(0, 0, 1), seed);
    float f = lattice(i + int3(1, 0, 1), seed);
    float g = lattice(i + int3(0, 1, 1), seed);
    float h = lattice(i + int3(1, 1, 1), seed);

    float k1 = b - a;
    float k2 = c - a;
    float k3 = e - a;
    float k4 = a - b - c + d;
    float k5 = a - c - e + g;
    float k6 = a - b - e + f;
    float k7 = -a + b + c - d + e - f - g + h;

    return du * float3(k1 + k4 * u.y + k6 * u.z + k7 * u.y * u.z,
                       k2 + k5 * u.z + k4 * u.x + k7 * u.z * u.x,
                       k3 + k6 * u.x + k5 * u.y + k7 * u.x * u.y);
}

// Curl of three noise fields: a flow without sources or sinks, so particles swirl instead of bunching up
float3 curl_noise(float3 x)
{
    float3 g1 = noise_gradient(x, 0x1F123BB5u);
    float3 g2 = noise_gradient(x, 0x5F356495u);
    float3 g3 = noise_gradient(x, 0x9E3779B9u);
    return float3(g3.y - g2.z, g1.z - g3.x, g2.x - g1.y);
}

// ────────────── Emission ──────────────

// Emitter-local → world rotation
float3 local_to_world(ParticleEmitter e, float3 v)
{
    return e.AxisX * v.x + e.AxisY * v.y + e.AxisZ * v.z;
}

// A burst place's turn (quaternion xyzw, as System.Numerics' Vector3.Transform) of an emitter-local vector
float3 place_to_world(float4 q, float3 v)
{
    float3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

// The place (BurstAt) a slot of the frame's emission is born at, if it is one of a place's
bool find_place(ParticleEmitter e, uint ringPos, out BurstPlace place)
{
    place = (BurstPlace)0;
    uint count = e.Places >> 24;
    [branch]
    if (count == 0u || BurstPlacesIdx == 0u) return false;
    StructuredBuffer<BurstPlace> Places = ResourceDescriptorHeap[BurstPlacesIdx];
    uint first = e.Places & 0xFFFFFFu;
    [loop]
    for (uint k = 0u; k < count; k++)
    {
        BurstPlace candidate = Places[first + k];
        if (ringPos >= candidate.Begin && ringPos < candidate.End)
        {
            place = candidate;
            return true;
        }
    }
    return false;
}

// Sample a spawn offset (emitter-local) and shape-derived direction hint.
// 'shapeDir' is the natural outward direction for the shape (used by Cone / Radial).
void sample_shape(ParticleEmitter e, uint seed, out float3 localPos, out float3 shapeDir)
{
    localPos = 0;
    shapeDir = float3(0, 1, 0);

    [branch]
    switch (e.Shape)
    {
        case SHAPE_SPHERE:
        {
            float3 d = rand_direction(seed);
            float r = e.EmitFromShell != 0 ? 1.0 : pow(rand01(seed + 2u), 1.0 / 3.0);
            localPos = d * r * e.ShapeRadius;
            shapeDir = d;
            break;
        }
        case SHAPE_HEMISPHERE:
        {
            float3 d = rand_direction(seed);
            d.y = abs(d.y);
            float r = e.EmitFromShell != 0 ? 1.0 : pow(rand01(seed + 2u), 1.0 / 3.0);
            localPos = d * r * e.ShapeRadius;
            shapeDir = d;
            break;
        }
        case SHAPE_CIRCLE:
        {
            float3 d = rand_disc_xz(seed, e.EmitFromShell);
            localPos = d * e.ShapeRadius;
            break;
        }
        case SHAPE_BOX:
        {
            float3 u = float3(rand01(seed), rand01(seed + 1u), rand01(seed + 2u)) * 2.0 - 1.0;
            if (e.EmitFromShell != 0)
            {
                // Snap one random axis to a face
                uint axis = pcg_hash(seed + 3u) % 3u;
                float sgn = rand01(seed + 4u) < 0.5 ? -1.0 : 1.0;
                if (axis == 0) u.x = sgn; else if (axis == 1) u.y = sgn; else u.z = sgn;
            }
            localPos = u * e.ShapeExtents;
            break;
        }
        case SHAPE_CONE:
        {
            // Spawn on a disc, velocity fans outward proportionally to distance from centre
            float3 d = rand_disc_xz(seed, e.EmitFromShell);
            localPos = d * e.ShapeRadius;
            shapeDir = normalize(float3(d.x * e.ConeTan, 1.0, d.z * e.ConeTan));
            break;
        }
        default: // SHAPE_POINT
            break;
    }
}

// Shape Surf: spray and mist where the ocean's surf breaks (ocean_surf.hlsli, the same waves the ocean draws). A
// candidate point is picked around the camera (ShapeExtents.xz half sizes) and the sea there decides whether anything
// is born: lip spray where a broken wave's crest is (its roller), thrown ahead along the wave's heading, a little up;
// mist (PARTICLE_FLAG_SURF_MIST) over the broken water and behind the crests, drifting slowly. Nothing is born where
// no wave breaks: no clock, no emitters along the shore. False = no candidate was used (the slot stays dead).
// A slot tries SURF_TRIES points: the surf is a thin band of the square (a breaker's roller a few metres wide), and with
// one try a slot was used so rarely that a 40 m breaker threw some 25 drops a second. Land and open sea fail the first,
// cheap test, enclosed ground below sea level the next (OutsideSea); only points in the coastal water sample the waves.
// With no surf anywhere in the box no slot tries at all (ParticleSystem.BuildRow, OceanRenderer.SurfNear).
#define SURF_TRIES 16
bool spawn_surf(ParticleEmitter e, uint seed, inout ParticleCore p)
{
    if (OceanDataIdx == 0) return false;
    StructuredBuffer<OceanData> oceans = ResourceDescriptorHeap[OceanDataIdx];
    OceanData ocean = oceans[0];
    if (ocean.ShoreWarpSRV == 0) return false;
    bool mist = (e.Flags & PARTICLE_FLAG_SURF_MIST) != 0;

    float2 xz = 0;
    OceanShore shore = (OceanShore)0;
    SurfWave wave = (SurfWave)0;
    float3 d = 0;
    float height = 0;
    float breaking = 0;
    bool found = false;
    [loop]
    for (uint attempt = 0; attempt < SURF_TRIES && !found; attempt++)
    {
        uint s = seed + attempt * 7u;
        xz = CameraPosition.xz + (float2(rand01(s), rand01(s + 1u)) * 2.0 - 1.0) * e.ShapeExtents.xz;
        shore = ShoreAt(ocean, xz);
        if (shore.shoreDepth > 1e3 || shore.waterDepth < SURF_FOAM_END.x) continue;
        // Ground below sea level is sea only where the open sea flows in (the sea mask, as the ocean draws it): until
        // 2026-12-16 the spray and mist were born over lake beds, halls under hills and rivers' courses below sea level,
        // at sea level in the air or under the lake's own water
        if (OutsideSea(ocean, xz)) continue;

        d = SampleDisplacement(ocean, xz, ocean.DisplacementAtten, distance(CameraPosition.xz, xz), shore.waveAtten,
                               shore.shoreDepth, shore.surfUV, true, 0.0, wave);
        breaking = SurfBreaking(wave, shore.shoreDepth) * smoothstep(SURF_FOAM_END.x, SURF_FOAM_END.y, shore.shoreDepth);
        float2 weight = wave.envelope / max(max(wave.envelope.x, wave.envelope.y), 1e-6);
        float2 rt0 = SurfRollerTrail(wave.phase.x) * weight.x;
        float2 rt1 = SurfRollerTrail(wave.phase.y) * weight.y;
        float roller = max(rt0.x, rt1.x), trail = max(rt0.y, rt1.y);
        // Spray tears off the lip, the very top of the crest (phase 0, about a tenth of a radian either way), not off
        // the whole white roller down the face: born across the roller it was a band of puffs over the broken water
        float lip = max(exp(-wave.phase.x * wave.phase.x / 0.02) * weight.x, exp(-wave.phase.y * wave.phase.y / 0.02) * weight.y);
        // The bigger the breaker, the more it throws: a knee-high wave hardly any
        height = 2.0 * SurfEnvelope(wave);
        float chance = breaking * (mist ? max(trail, 0.5 * roller) : lip) * saturate(height / 1.5);
        found = rand01(s + 2u) < chance;
    }
    if (!found) return false;

    float slopeScale;
    float crest = DepthLimit(d.y, shore.shoreDepth, slopeScale);
    float2 heading = SurfHeading(wave);
    float celerity = sqrt(9.81 * max(shore.shoreDepth, 0.3));       // the breaker's speed in shallow water

    // Where the ocean draws this point (its DS, OceanSurfaceDisplacement): pushed sideways no further than the water is deep
    float2 side = d.xz * min(1.0, max(shore.shoreDepth, 0.05) / max(length(d.xz), 1e-4));
    // xz is the world's (x, z): float3(xz + side, y) made it (x, z, y), every drop born ~500 m up with its height as z
    float3 from = float3(xz.x + side.x, ocean.OceanPlaneY + crest, xz.y + side.y);
    // With a lip standing (ocean_lip.fx, by the same lip map and blurred waves), the spray leaves from its tip where the
    // lip pass draws it, not from the crest top inside the curl; once the tip points down at the trough (the plunge) it
    // splashes up off the water. A spilling breaker has no lip and throws its spray from the crest
    float falling = 0.0;
    if (!mist)
    {
        float3 lipMap = LipMapAt(ocean, xz);
        float thrown = lipMap.y > 0.0 ? lipMap.x : 0.0;
        if (thrown > LIP_MIN)
        {
            SurfWave lipWave = LipWave(ocean, xz);
            float2 lipHeading = LipSecondBand(lipWave) ? lipWave.heading.zw : lipWave.heading.xy;
            float blend = thrown * smoothstep(LIP_MIN, LIP_MIN + 0.15, thrown);     // as the lip pass bends its sheet
            float3 tip = LipTip(from, float3(lipHeading.x, 0.0, lipHeading.y), 2.0 * SurfEnvelope(lipWave),
                                LipThrow(lipMap.z), falling);
            from = lerp(from, tip, blend);
            falling *= blend;
        }
    }
    float3 velocity;
    if (mist)
    {
        // Mist rises off the broken water and drifts on with it, slowly
        float forward = celerity * 0.3;
        velocity = float3(heading.x * forward, rand_range(e.SpeedRange.x, e.SpeedRange.y, seed + 4u), heading.y * forward);
    }
    else
    {
        // The lip is thrown ahead of the wave, faster than the crest runs, and only a little up (about 10 to 30 degrees
        // over the heading); SpeedRange adds to it, more for a bigger breaker. Until 2026-10-19 it went mostly up
        // (SpeedRange straight up, a fraction of the crest's speed forward): "should launch in wave direction, not up"
        float speed = celerity * rand_range(1.0, 1.4, seed + 3u)
                    + rand_range(e.SpeedRange.x, e.SpeedRange.y, seed + 4u) * saturate(0.3 + height / 3.0);
        float lift = rand_range(0.18, 0.55, seed + 6u);
        // Where the tip lands the water splashes up off the trough, steeper and slower than the lip is thrown
        lift = lerp(lift, rand_range(0.8, 1.6, seed + 11u), falling);
        speed *= lerp(1.0, 0.7, falling);
        velocity = normalize(float3(heading.x, lift, heading.y)) * speed;
    }
    float speed = length(velocity);

    p.Position = from + float3(0.0, mist ? 0.3 : 0.1, 0.0);
    p.Velocity = rand_cone(velocity / max(speed, 1e-4), e.SpreadCos, seed + 5u) * speed;
    return true;
}

// ────────────── The sea's surface (rain and snow end on it, the rain's splashes are born on it) ──────────────

#define SEA_FIELD_CELLS 128         // points a side of the field round the camera (ParticleSystem.SeaFieldCells)
#define SEA_FIELD_CELL 0.5          // metres between them (ParticleSystem.SeaFieldCell): 64 m, the weather's boxes and more
#define SEA_NONE -1e30              // a point where there is no sea

// The sea's surface over a place with its waves, as the ocean draws it (the hulls' calm and the ships' waves left out):
// the point of its grid that ends up over xz is found by going back by its sideways displacement, three steps, as the
// underwater probe does (underwater_cs.hlsl SeaHeight). False where the sea does not reach (the sea mask, up a river from
// its mouth) or no ocean is drawn this frame.
bool SeaHeightAt(float2 xz, out float height)
{
    height = 0.0;
    if (OceanDataIdx == 0)
        return false;
    StructuredBuffer<OceanData> oceans = ResourceDescriptorHeap[OceanDataIdx];
    OceanData ocean = oceans[0];
    if (OutsideSea(ocean, xz))
        return false;
    // The mips the ocean's own surface takes there, by the distance from the eye
    float camDist = distance(CameraPosition.xz, xz);
    float2 p = xz;
    float3 d = 0.0;
    [unroll]
    for (int k = 0; k < 3; k++)
    {
        OceanShore shore;
        SurfWave surf;
        d = OceanSurfaceDisplacement(ocean, p, camDist, shore, surf);
        p = xz - d.xz;
    }
    height = ocean.OceanPlaneY + d.y;
    return true;
}

// The sea's height over a place from the field CSSeaField made this frame: bilinear between its points, the nearest
// point's where one of the four has no sea (a beach's edge). 0 = the place is off the field (or there is none), 1 = no
// sea there, 2 = the sea, at `height`
uint SeaFieldAt(float2 xz, out float height)
{
    height = 0.0;
    if (SeaFieldIdx == 0)
        return 0u;
    float2 t = (xz - float2(SeaFieldOriginX, SeaFieldOriginZ)) / SEA_FIELD_CELL;
    if (any(t < 0.0) || any(t >= SEA_FIELD_CELLS - 1.0))
        return 0u;
    uint2 i = (uint2)t;
    float2 f = t - (float2)i;
    RWStructuredBuffer<float> field = ResourceDescriptorHeap[SeaFieldIdx];
    uint at = i.y * SEA_FIELD_CELLS + i.x;
    float h00 = field[at], h10 = field[at + 1u];
    float h01 = field[at + SEA_FIELD_CELLS], h11 = field[at + SEA_FIELD_CELLS + 1u];
    if (min(min(h00, h10), min(h01, h11)) <= SEA_NONE * 0.5)
    {
        float nearest = f.y < 0.5 ? (f.x < 0.5 ? h00 : h10) : (f.x < 0.5 ? h01 : h11);
        if (nearest <= SEA_NONE * 0.5)
            return 1u;
        height = nearest;
        return 2u;
    }
    height = lerp(lerp(h00, h10, f.x), lerp(h01, h11, f.x), f.y);
    return 2u;
}

// Whether a place lies under the sea's surface, by more than `bias`: only on the field (the weather's boxes go with the
// camera, well inside it); off it, never
bool UnderSea(float3 p, float bias)
{
    float h;
    return SeaFieldAt(p.xz, h) == 2u && p.y < h - bias;
}

// The surface the sky sees at a place (world xz): the highest mesh in the sky captures' top-down slice (a roof, a street,
// a crown, a lake's or a river's surface), the terrain, the sea's surface with its waves, whichever is highest. Over a
// mesh's edge (its four texels more than 0.3 m apart) the nearest texel, else the four blended: a roof's slope keeps its
// splashes on it, an eave does not hang them in the air. False when nothing is known there (no capture, no terrain, no sea).
// onSea: the sea is the highest there (the surface is its water)
bool SurfaceUnderSky(float2 xz, out float height, out bool onSea)
{
    height = -1e9;
    onSea = false;
    bool found = false;
    if (TerrainPagesIdx != 0)
    {
        float2 uv = (xz - TerrainOrigin.xz) / TerrainSize;
        if (all(uv >= 0.0) && all(uv <= 1.0))
        {
            height = TerrainHeight(LoadTerrain(TerrainPagesIdx), xz);
            found = true;
        }
    }
    // The sea where it reaches, with its waves: the field round the camera, or off it the waves themselves (a splash is
    // born once, so that costs little). Until 2026-11-28 the sea's plane at rest everywhere, the sea mask unasked: the
    // splashes stood in the air over the troughs and hid inside the crests
    float sea;
    uint seaHere = SeaFieldAt(xz, sea);
    if (seaHere == 0u)
        seaHere = SeaHeightAt(xz, sea) ? 2u : 1u;
    if (seaHere == 2u)
    {
        height = max(height, sea);
        found = true;
    }
    if (ShelterDepthIdx != 0)
    {
        // Looking down the depth depends on y alone: height = (depth - depth at y 0) / VP._23
        float4 clip0 = mul(float4(xz.x, 0.0, xz.y, 1.0), ShelterViewProjection);
        float2 uv = float2(clip0.x * 0.5 + 0.5, 0.5 - clip0.y * 0.5);
        if (all(uv >= 0.0) && all(uv < 1.0))
        {
            Texture2DArray<float> depths = ResourceDescriptorHeap[ShelterDepthIdx];
            uint w, h, n;
            depths.GetDimensions(w, h, n);
            float2 t = uv * float2(w, h) - 0.5;
            int2 i = (int2)floor(t);
            float2 f = t - i;
            int2 hi = int2(w, h) - 1;
            float d00 = depths.Load(int4(clamp(i, 0, hi), ShelterSlice, 0));
            float d10 = depths.Load(int4(clamp(i + int2(1, 0), 0, hi), ShelterSlice, 0));
            float d01 = depths.Load(int4(clamp(i + int2(0, 1), 0, hi), ShelterSlice, 0));
            float d11 = depths.Load(int4(clamp(i + int2(1, 1), 0, hi), ShelterSlice, 0));
            float invY = 1.0 / ShelterViewProjection._23;
            float4 hs = (float4(d00, d10, d01, d11) - clip0.z) * invY;
            float mesh;
            if (max(max(hs.x, hs.y), max(hs.z, hs.w)) - min(min(hs.x, hs.y), min(hs.z, hs.w)) < 0.3)
                mesh = lerp(lerp(hs.x, hs.y, f.x), lerp(hs.z, hs.w, f.x), f.y);
            else
                mesh = f.y < 0.5 ? (f.x < 0.5 ? hs.x : hs.y) : (f.x < 0.5 ? hs.z : hs.w);
            // A cleared texel (depth 1) is the captured box's floor: nothing there
            if (min(min(d00, d10), min(d01, d11)) < 1.0)
            {
                height = max(height, mesh);
                found = true;
            }
        }
    }
    onSea = seaHere == 2u && height <= sea + 1e-3;
    return found;
}

// ────────────── Where the rain strikes the water (Graphics/RainImpacts.cs): water.fx's rain rings are born there ──────────────

#define RAIN_CELL 0.3                   // water.fx RAIN_CELL, RainImpacts.Cell: metres
#define RAIN_IMPACT_SIZE 160            // RainImpacts.Size: cells a side of a layer (48 m)
#define RAIN_STAMP_WRAP 1048575u        // RainImpacts.StampWrap: stamps are (ms % this) + 1, 0 = never struck
#define RAIN_RING_MS 900u               // a ring's life (water.fx): a cell takes no new drop until its ring has run
#define RAIN_IMPACT_REACH 23.0          // metres from the camera a strike is kept: inside the buffer's 24 (it wraps past)

// The rain struck the water at a place: in one of the three layers (by `pick`), the cell's stamp and where in it. A drop
// leaves a cell whose ring is still running alone (else rings restarted under each other in heavy rain); a splash
// (`always`) takes it, so its crown stands in the middle of its ring
void RainImpact(float2 xz, uint pick, bool always)
{
    if (RainImpactsIdx == 0 || any(abs(xz - CameraPosition.xz) > RAIN_IMPACT_REACH))
        return;
    uint layer = pick % 3u;
    float2 q = xz / RAIN_CELL + float2(layer * 0.37, layer * 0.71);
    int2 cell = (int2)floor(q);
    uint2 inCell = min((uint2)((q - (float2)cell) * 64.0), 63u);
    int2 wrapped = ((cell % RAIN_IMPACT_SIZE) + RAIN_IMPACT_SIZE) % RAIN_IMPACT_SIZE;
    uint at = layer * RAIN_IMPACT_SIZE * RAIN_IMPACT_SIZE + (uint)wrapped.y * RAIN_IMPACT_SIZE + (uint)wrapped.x;
    RWStructuredBuffer<uint> impacts = ResourceDescriptorHeap[RainImpactsIdx];
    uint now = RainNowMs % RAIN_STAMP_WRAP + 1u;
    if (!always)
    {
        uint stamp = impacts[at] & 0xFFFFFu;
        if (stamp != 0u && (now + RAIN_STAMP_WRAP - stamp) % RAIN_STAMP_WRAP < RAIN_RING_MS)
            return;
    }
    impacts[at] = now | (inCell.x << 20) | (inCell.y << 26);
}

// Whether a surface at `height` over a place is a lake's or a river's: the captures' water slice holds their surfaces alone
// (SkyCapture.DrawWaters, drawn with the shelter slice: the same view), and a surface within `within` metres of it is the
// water
bool LakeOrRiverAt(float2 xz, float height, float within = 0.15)
{
    if (WaterSlice == 0 || ShelterDepthIdx == 0)
        return false;
    float4 clip = mul(float4(xz.x, height, xz.y, 1.0), ShelterViewProjection);
    float2 uv = float2(clip.x * 0.5 + 0.5, 0.5 - clip.y * 0.5);
    if (any(uv < 0.0) || any(uv >= 1.0))
        return false;
    Texture2DArray<float> depths = ResourceDescriptorHeap[ShelterDepthIdx];
    uint w, h, n;
    depths.GetDimensions(w, h, n);
    float water = depths.Load(int4(int2(uv * float2(w, h)), WaterSlice, 0));
    // A cleared texel (depth 1): no water there. Looking down, the depth grows by -VP._23 a metre
    return water < 1.0 && abs((water - clip.z) / ShelterViewProjection._23) < within;
}

// Shape Ground: born on the surface the sky sees at a random place within ShapeExtents.xz of the emitter (rain's
// splashes: they land where the drops do, on the open surfaces, nothing under a roof). Moves off along EmitDirection at
// SpeedRange (0 for a splash that stays where it struck). False = nothing known there: the slot stays dead. A Water one
// (the rain's splashes) born on the sea, a lake or a river is a strike there: water.fx's ring is born round its crown
// (onWater; RainImpact)
bool spawn_ground(ParticleEmitter e, uint seed, inout ParticleCore p, out bool onWater)
{
    onWater = false;
    float2 xz = e.Position.xz + (float2(rand01(seed), rand01(seed + 1u)) * 2.0 - 1.0) * e.ShapeExtents.xz;
    float height;
    bool onSea;
    if (!SurfaceUnderSky(xz, height, onSea))
        return false;
    onWater = (e.Flags & PARTICLE_FLAG_WATER) != 0 && (onSea || LakeOrRiverAt(xz, height));
    if (onWater)
        RainImpact(xz, seed, true);
    p.Position = float3(xz.x, height, xz.y);
    float speed = rand_range(e.SpeedRange.x, e.SpeedRange.y, seed + 4u);
    p.Velocity = speed > 0.0 ? rand_cone(local_to_world(e, e.EmitDirection), e.SpreadCos, seed + 5u) * speed : 0.0;
    return true;
}

// Shape SnowEdge: snow blown off the edges by the wind, as the surf's mist is born where a wave breaks (spawn_surf). A
// candidate place is picked round the camera (ShapeExtents.xz half sizes) and the surface the sky sees decides whether
// anything is born: an edge the wind blows over, where the surface falls away downwind (a cliff's top, a ridge, a
// roof's eave, a wall's top) and nothing stands higher just upwind, more the deeper the drop and the more lying snow the
// wind lifts (SnowDrift). Born just past the edge, a little over it, and carried off by the wind (the emitter's Wind,
// which the EnvironmentController sets to the weather's) plus SpeedRange up. Not on water. False = no candidate was
// used (the slot stays dead)
#define EDGE_TRIES 16           // places a slot tries: edges are thin lines across the square
#define EDGE_PROBE 1.5          // m downwind and upwind the surface is asked for
#define EDGE_DROP 0.6           // m it must fall away downwind for snow to be blown off ...
#define EDGE_FULL 3.0           // ... and how far for the most
#define EDGE_SHELTER 0.3        // m something just upwind may stand higher and still leave the edge in the wind
bool spawn_snow_edge(ParticleEmitter e, uint seed, inout ParticleCore p)
{
    float wl = length(e.Wind.xz);
    if (SnowDrift <= 0.0 || wl < 0.5)
        return false;
    float2 way = e.Wind.xz / wl;
    float2 xz = 0;
    float height = 0;
    bool found = false;
    [loop]
    for (uint attempt = 0; attempt < EDGE_TRIES && !found; attempt++)
    {
        uint s = seed + attempt * 7u;
        xz = CameraPosition.xz + (float2(rand01(s), rand01(s + 1u)) * 2.0 - 1.0) * e.ShapeExtents.xz;
        bool sea;
        if (!SurfaceUnderSky(xz, height, sea) || sea || LakeOrRiverAt(xz, height))
            continue;
        float below, above;
        bool seaBelow, seaAbove;
        if (!SurfaceUnderSky(xz + way * EDGE_PROBE, below, seaBelow))
            continue;
        if (SurfaceUnderSky(xz - way * EDGE_PROBE, above, seaAbove) && above > height + EDGE_SHELTER)
            continue;
        float chance = SnowDrift * smoothstep(EDGE_DROP, EDGE_FULL, height - below);
        found = rand01(s + 2u) < chance;
    }
    if (!found)
        return false;
    p.Position = float3(xz.x + way.x * 0.3, height + rand_range(0.05, 0.4, seed + 3u), xz.y + way.y * 0.3);
    float carried = rand_range(0.4, 0.9, seed + 4u);
    p.Velocity = float3(e.Wind.x * carried, rand_range(e.SpeedRange.x, e.SpeedRange.y, seed + 5u), e.Wind.z * carried);
    return true;
}

// ringPos: the slot's place in the frame's emission (Jets picks a jet by it); atPlace: born at a burst's place of its own
// (BurstAt), as if the emitter stood there turned by its rotation, with its velocity
void spawn(ParticleEmitter e, uint seed, uint ringPos, bool atPlace, BurstPlace place, out ParticleCore p, out ParticleVisual v)
{
    [branch]
    if (e.Shape == SHAPE_SURF || e.Shape == SHAPE_GROUND || e.Shape == SHAPE_SNOW_EDGE)
    {
        p.Age = 0.0;
        p.Position = e.Position;
        p.Velocity = 0.0;
        p.Lifetime = max(0.01, e.Lifetime * rand_range(1.0 - e.LifetimeRandomness, 1.0 + e.LifetimeRandomness, seed + 3u));
        bool onWater = false;
        bool born = e.Shape == SHAPE_SURF ? spawn_surf(e, seed + 300u, p)
                  : e.Shape == SHAPE_SNOW_EDGE ? spawn_snow_edge(e, seed + 300u, p)
                  : spawn_ground(e, seed + 300u, p, onWater);
        if (!born)
            p.Lifetime = 0.0;                                       // nothing breaking or nothing known here: the slot stays dead
        v.SizeScale = rand_range(1.0 - e.SizeRandomness, 1.0 + e.SizeRandomness, seed + 5u);
        v.Rotation = (e.RotationRange > 0) ? rand_range(0, 6.283185, seed + 7u) : 0.0;
        v.RotationSpeed = rand_range(-e.RotationRange, e.RotationRange, seed + 8u);
        v.Random = rand01(seed + 9u);
        return;
    }

    // Jets (ParticleEmitter.Jets): the frame's particles share a few starts, ways and speeds, one per jet, and each goes
    // a little round its jet's way at a share of its speed, so they string out along its arc
    uint jets = e.Jets & 0xFFFFu;
    uint pick = seed;
    if (jets > 0u)
    {
        // A place's jets are its own: counted from its first slot, hashed with where it starts in the emission
        uint jetPos = atPlace ? ringPos - place.Begin : ringPos;
        pick = pcg_hash(e.RandomSeed ^ ((jetPos % jets) * 0x9E3779B9u + 0x68E31DA4u) ^ (atPlace ? (place.Begin + 1u) * 0x85EBCA6Bu : 0u));
    }

    float3 localPos, shapeDir;
    sample_shape(e, pick + 100u, localPos, shapeDir);

    float3 localDir;
    [branch]
    if (e.DirectionMode == DIR_RANDOM)
    {
        localDir = rand_direction(pick + 200u);
    }
    else if (e.DirectionMode == DIR_RADIAL)
    {
        // Outward from the origin; fall back to the shape's natural direction at the centre
        float len = length(localPos);
        float3 radial = len > 1e-5 ? localPos / len : shapeDir;
        localDir = rand_cone(radial, e.SpreadCos, pick + 200u);
    }
    else // DIR_DIRECTIONAL
    {
        // Cone shape steers the base direction outward; other shapes use EmitDirection
        float3 baseDir = (e.Shape == SHAPE_CONE) ? shapeDir : e.EmitDirection;
        localDir = rand_cone(baseDir, e.SpreadCos, pick + 200u);
    }

    float speed = rand_range(e.SpeedRange.x, e.SpeedRange.y, pick + 4u);
    if (jets > 0u)
    {
        localDir = rand_cone(localDir, e.JetSpreadCos, seed + 210u);
        speed *= rand_range(((e.Jets >> 16) & 0xFFu) / 255.0, 1.0, seed + 4u);
    }

    p.Age = 0.0;
    // Its own way and speed, and what it is given of the emitter's motion (InheritVelocity): then the drag takes it
    [branch]
    if (atPlace)
    {
        p.Position = place.Position + place_to_world(place.Rotation, localPos);
        p.Velocity = place_to_world(place.Rotation, localDir) * speed + place.Velocity;
    }
    else
    {
        p.Position = e.Position + local_to_world(e, localPos);
        p.Velocity = local_to_world(e, localDir) * speed + e.Inherit;
    }
    p.Lifetime = max(0.01, e.Lifetime * rand_range(1.0 - e.LifetimeRandomness, 1.0 + e.LifetimeRandomness, seed + 3u));

    // One random scale factor for start and end size so the size curve keeps its shape
    v.SizeScale = rand_range(1.0 - e.SizeRandomness, 1.0 + e.SizeRandomness, seed + 5u);
    v.Rotation = (e.RotationRange > 0) ? rand_range(0, 6.283185, seed + 7u) : 0.0;
    v.RotationSpeed = rand_range(-e.RotationRange, e.RotationRange, seed + 8u);
    v.Random = rand01(seed + 9u);
}

// ────────────── Shelter (StopUnderCover) ──────────────

#define COVER_BIAS 0.1      // m under a surface before it covers: a drop dies once it has passed into the roof it fell on
#define SEA_BIAS 0.05       // m under the sea's surface before a drop dies there (a waterline view sees no streak go on under)

// Whether something covers a place from the sky (weather_cover.hlsli): the terrain's surface over it (a cave, the hill
// under the ground a drop falls on) or a mesh over it in the sky captures' top-down slice (a roof, a crown, an overhang).
// Off screen as on it: rain fell through every roof over the camera when only the screen's depth stopped it.
bool UnderCover(float3 p)
{
    WeatherCover c;
    c.ShelterVP = ShelterViewProjection;
    c.ShelterDepth = ShelterDepthIdx;
    c.ShelterSlice = ShelterSlice;
    c.TerrainPages = TerrainPagesIdx;
    c.TerrainMaxHeight = TerrainMaxHeight;
    c.TerrainOrigin = TerrainOrigin;
    c.TerrainSize = TerrainSize;
    return WeatherUnderCover(c, LinearClampSampler, p, COVER_BIAS);
}

// ────────────── Simulation ──────────────

// Integrate one live particle. Returns false when it died this step. bounced: it bounced off what it met this step
bool integrate(ParticleEmitter e, inout ParticleCore p, out bool bounced)
{
    bounced = false;
    p.Age += DeltaTime;
    if (p.Age >= p.Lifetime) return false;

    // Forces: drag pulls velocity toward the air velocity (Wind), then gravity.
    // With Drag > 0 this converges on a terminal velocity of Wind + Gravity / Drag.
    if (e.Drag > 0.0)
        p.Velocity += (e.Wind - p.Velocity) * saturate(e.Drag * DeltaTime);
    p.Velocity += e.Gravity * DeltaTime;

    // Turbulence: the field drifts upward over time, so a particle standing still is stirred too
    [branch]
    if (e.Turbulence > 0.0)
    {
        float3 at = p.Position * e.TurbulenceFrequency - float3(0.0, SimTime * 0.7, 0.0);
        p.Velocity += curl_noise(at) * (e.Turbulence * DeltaTime);
    }

    // Carried along by a moving emitter (FollowEmitter): the flame of a torch goes where the torch goes
    float3 newPos = p.Position + e.Carry + p.Velocity * DeltaTime;

    // Weather round the camera (WrapInBox): what the wind blows out of the box sideways comes back in on the far side, so
    // the box stays full however far a flake drifts in its fall and wherever the camera goes (the box goes with it)
    if ((e.Flags & PARTICLE_FLAG_WRAP) != 0)
    {
        float2 size = 2.0 * max(e.ShapeExtents.xz, 0.5);
        float2 rel = newPos.xz - e.Position.xz;
        newPos.xz = e.Position.xz + rel - size * round(rel / size);
    }

    // Rain and snow stop where the sky is covered: on the roof, in the crown, on the ground off screen, on a lake or a
    // river (their surfaces are in the top-down capture), and on the sea's waves (the field round the camera). Until
    // 2026-11-28 they fell on through the water to its bed, seen from a swimmer's eye at the waterline
    if ((e.Flags & PARTICLE_FLAG_COVER) != 0)
    {
        bool sea = UnderSea(newPos, SEA_BIAS);
        if (sea || UnderCover(newPos))
        {
            // A raindrop that met the water strikes it there: water.fx's ring is born where it fell (RainImpacts). On a
            // lake or a river the cover it went under is the water's surface, within the step it fell this frame
            if (RainImpactsIdx != 0 && (e.Flags & PARTICLE_FLAG_WATER) != 0
                && (sea || LakeOrRiverAt(newPos.xz, newPos.y + COVER_BIAS, 0.15 + abs(p.Velocity.y) * DeltaTime)))
                RainImpact(newPos.xz, pcg_hash(asuint(newPos.x) ^ (asuint(newPos.z) * 0x9E3779B9u)), false);
            return false;
        }
    }

    bool hit = false;
    float3 hitNormal = float3(0, 1, 0);

    [branch]
    if (e.CollisionMode == COLL_PLANE)
    {
        if (newPos.y <= e.PlaneHeight && p.Velocity.y < 0.0)
        {
            hit = true;
            newPos.y = e.PlaneHeight;
        }
    }
    else if (e.CollisionMode == COLL_CEILING)
    {
        if (newPos.y >= e.PlaneHeight && p.Velocity.y > 0.0)
        {
            hit = true;
            hitNormal = float3(0, -1, 0);
            newPos.y = e.PlaneHeight;
        }
    }
    else if (e.CollisionMode == COLL_DEPTH && DepthTexIdx != 0)
    {
        float4 clip = mul(float4(newPos, 1.0), CollisionViewProjection);
        if (clip.w > 0.0)
        {
            float2 ndc = clip.xy / clip.w;
            float2 uv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
            if (all(uv >= 0.0) && all(uv <= 1.0))
            {
                Texture2D<float> DepthTex = ResourceDescriptorHeap[DepthTexIdx];
                uint w, h;
                DepthTex.GetDimensions(w, h);
                int2 px = min(int2(uv * float2(w, h)), int2(w, h) - 1);
                float sceneDepth = DepthTex.Load(int3(px, 0));

                // 0 = sky. Particle is behind the surface but within thickness → hit.
                float behind = clip.w - sceneDepth;
                if (sceneDepth > 0.001 && behind > 0.0 && behind < e.CollisionThickness)
                {
                    hit = true;
                    if (NormalTexIdx != 0)
                    {
                        Texture2D NormalTex = ResourceDescriptorHeap[NormalTexIdx];
                        float3 n = NormalTex.Load(int3(px, 0)).xyz;
                        float nl = length(n);
                        if (nl > 0.1) hitNormal = n / nl;
                    }
                    // Push back out along the normal so we don't re-hit next frame
                    newPos += hitNormal * behind;
                }
            }
        }
    }

    if (hit)
    {
        if (e.CollisionResponse != RESP_BOUNCE)
            return false;

        float vn = dot(p.Velocity, hitNormal);
        if (vn < 0.0)
            p.Velocity = (p.Velocity - hitNormal * vn * 2.0) * e.Bounciness;
        bounced = true;
    }

    p.Position = newPos;
    return true;
}

// ────────────── CSCull ──────────────
// Dispatch: ceil(EmitterCount / 64)

[numthreads(64, 1, 1)]
void CSCull(uint3 dtid : SV_DispatchThreadID)
{
    uint idx = dtid.x;

    // First thread starts this view's draw lists: DrawInstanced(6 verts per quad, 0 instances)
    if (idx == 0 && Phase == 0)
    {
        RWStructuredBuffer<uint> DrawArgs = ResourceDescriptorHeap[DrawArgsUAVIdx];
        for (uint mode = 0; mode < PARTICLE_MODE_COUNT; mode++)
        {
            DrawArgs[mode * 4 + 0] = 6;
            DrawArgs[mode * 4 + 1] = 0;
            DrawArgs[mode * 4 + 2] = 0;
            DrawArgs[mode * 4 + 3] = 0;
        }
    }

    if (idx >= EmitterCount) return;

    StructuredBuffer<ParticleEmitter> Emitters = ResourceDescriptorHeap[EmittersIdx];
    ParticleEmitter e = Emitters[idx];

    // A mesh emitter starts its own two lists, the camera's and the cascades': DrawInstanced(its parts' indices, 0 instances)
    if (Phase == 1 && e.RenderMode == PARTICLE_MODE_MESH)
    {
        RWStructuredBuffer<uint> MeshArgs = ResourceDescriptorHeap[MeshArgsUAVIdx];
        uint at = idx * PARTICLE_MESH_ARGS;
        [unroll]
        for (uint k = 0; k < PARTICLE_MESH_ARGS; k += 4)
        {
            MeshArgs[at + k + 0] = e.MeshVertices;
            MeshArgs[at + k + 1] = 0;
            MeshArgs[at + k + 2] = 0;
            MeshArgs[at + k + 3] = 0;
        }
    }

    bool visible = IsVisible(e.BoundsCenter, e.BoundsRadius)
        && !IsOccluded(e.BoundsCenter, e.BoundsRadius);

    RWStructuredBuffer<uint> Visibility = ResourceDescriptorHeap[VisibilityUAVIdx];
    Visibility[idx] = visible ? 1u : 0u;
}

// ────────────── CSSimulate ──────────────
// Dispatch: one group per pool chunk, up to the highest chunk in use.

[numthreads(PARTICLE_CHUNK_SIZE, 1, 1)]
void CSSimulate(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    StructuredBuffer<uint> ChunkMap = ResourceDescriptorHeap[ChunkMapIdx];
    uint chunk = gid.x + ChunkOffset;
    uint emitterIdx = ChunkMap[chunk];
    if (emitterIdx >= EmitterCount) return; // free chunk

    StructuredBuffer<ParticleEmitter> Emitters = ResourceDescriptorHeap[EmittersIdx];
    ParticleEmitter e = Emitters[emitterIdx];

    // Mesh emitters' chunks in their own phase (the opaque pass), the sprites' in theirs
    bool mesh = e.RenderMode == PARTICLE_MODE_MESH;
    if (mesh != (Phase == 1)) return;

    uint slot = chunk * PARTICLE_CHUNK_SIZE + gtid.x;
    uint local = slot - e.FirstSlot;
    if (local >= e.Capacity) return;

    RWStructuredBuffer<ParticleCore> Particles = ResourceDescriptorHeap[ParticleCoreUAVIdx];
    ParticleCore p = Particles[slot];
    bool alive = p.Age < p.Lifetime;

    if (SimulateFlag != 0)
    {
        // The ring window [EmitStart, EmitStart + EmitCount) respawns this frame
        uint ringPos = local >= e.EmitStart ? local - e.EmitStart : local + e.Capacity - e.EmitStart;

        if (ringPos < e.EmitCount)
        {
            ParticleVisual v;
            BurstPlace place;
            bool atPlace = find_place(e, ringPos, place);
            spawn(e, pcg_hash(e.RandomSeed + local * 7919u + slot * 6271u), ringPos, atPlace, place, p, v);

            // None born under a roof (the box over a camera in a hall), none over a ceiling (what floats in the water, born
            // in a box round the camera that reaches out of the water)
            if ((e.Flags & PARTICLE_FLAG_COVER) != 0 && (UnderCover(p.Position) || UnderSea(p.Position, SEA_BIAS)))
                p.Lifetime = 0.0;
            if (e.CollisionMode == COLL_CEILING && p.Position.y >= e.PlaneHeight)
                p.Lifetime = 0.0;

            RWStructuredBuffer<ParticleVisual> Visuals = ResourceDescriptorHeap[ParticleVisualUAVIdx];
            Visuals[slot] = v;
            Particles[slot] = p;
            alive = p.Age < p.Lifetime;     // a Surf candidate where nothing breaks is born dead, so is one under cover
        }
        else if ((e.Flags & PARTICLE_FLAG_RESET) != 0)
        {
            if (p.Lifetime != 0.0)
            {
                p.Lifetime = 0.0;
                Particles[slot] = p;
            }
            alive = false;
        }
        else if (alive)
        {
            bool bounced;
            alive = integrate(e, p, bounced);
            if (!alive) p.Age = p.Lifetime;
            Particles[slot] = p;

            // A mesh that bounces keeps Bounciness of its tumble, its angle where it is (Rotation + RotationSpeed x Age):
            // a piece come down on the ground stops turning within a few bounces instead of spinning where it lies
            if (bounced && alive && mesh)
            {
                RWStructuredBuffer<ParticleVisual> Visuals = ResourceDescriptorHeap[ParticleVisualUAVIdx];
                ParticleVisual v = Visuals[slot];
                v.Rotation += v.RotationSpeed * (1.0 - e.Bounciness) * p.Age;
                v.RotationSpeed *= e.Bounciness;
                Visuals[slot] = v;
            }
        }
    }

    if (!alive) return;

    RWStructuredBuffer<uint> Visibility = ResourceDescriptorHeap[VisibilityUAVIdx];
    if (Visibility[emitterIdx] == 0 || !IsVisible(p.Position, e.ParticleRadius)) return;

    uint index;
    if (mesh)
    {
        // A mesh: on its emitter's own list, counted in its own arguments (one draw per emitter and part)
        RWStructuredBuffer<uint> MeshArgs = ResourceDescriptorHeap[MeshArgsUAVIdx];
        InterlockedAdd(MeshArgs[emitterIdx * PARTICLE_MESH_ARGS + 1], 1, index);
        RWStructuredBuffer<uint> MeshList = ResourceDescriptorHeap[MeshListUAVIdx];
        MeshList[e.MeshList + index] = slot;
        return;
    }

    RWStructuredBuffer<uint> DrawArgs = ResourceDescriptorHeap[DrawArgsUAVIdx];
    InterlockedAdd(DrawArgs[e.RenderMode * 4 + 1], 1, index);

    RWStructuredBuffer<uint> DrawList = ResourceDescriptorHeap[DrawListUAVIdx];
    DrawList[e.RenderMode * PoolSlots + index] = slot;
}

// ────────────── CSMeshShadow ──────────────
// In the sun's shadow pass: every live particle of a mesh emitter, once for each cascade its sphere falls in, on its
// emitter's cascade list (gbuffer.fx VS_ParticlesShadow reads the entries: cascade << 29 | pool slot). Not only those the
// camera sees: a piece flying over the eye shadows what it sees. Dispatch: one group per chunk over the mesh emitters'
// chunks (ChunkOffset onward).

[numthreads(PARTICLE_CHUNK_SIZE, 1, 1)]
void CSMeshShadow(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    StructuredBuffer<uint> ChunkMap = ResourceDescriptorHeap[ChunkMapIdx];
    uint chunk = gid.x + ChunkOffset;
    uint emitterIdx = ChunkMap[chunk];
    if (emitterIdx >= EmitterCount) return;

    StructuredBuffer<ParticleEmitter> Emitters = ResourceDescriptorHeap[EmittersIdx];
    ParticleEmitter e = Emitters[emitterIdx];
    if (e.RenderMode != PARTICLE_MODE_MESH) return;

    uint slot = chunk * PARTICLE_CHUNK_SIZE + gtid.x;
    if (slot - e.FirstSlot >= e.Capacity) return;

    StructuredBuffer<ParticleCore> Particles = ResourceDescriptorHeap[ParticleCoreIdx];
    ParticleCore p = Particles[slot];
    if (!(p.Age < p.Lifetime)) return;

    StructuredBuffer<ParticleCascade> cascades = ResourceDescriptorHeap[CascadesIdx];
    RWStructuredBuffer<uint> MeshArgs = ResourceDescriptorHeap[MeshArgsUAVIdx];
    RWStructuredBuffer<uint> MeshList = ResourceDescriptorHeap[MeshListUAVIdx];
    uint count = min(CascadeCount, PARTICLE_MESH_CASCADES);
    for (uint c = 0; c < count; c++)
    {
        ParticleCascade cascade = cascades[c];
        bool inside = true;
        [unroll]
        for (uint i = 0; i < 6; i++)
            inside = inside && dot(cascade.Planes[i].xyz, p.Position) + cascade.Planes[i].w <= e.ParticleRadius;
        if (!inside) continue;
        uint index;
        InterlockedAdd(MeshArgs[emitterIdx * PARTICLE_MESH_ARGS + 5], 1, index);
        MeshList[e.MeshList * PARTICLE_MESH_CASCADES + index] = (c << 29) | slot;
    }
}

// ────────────── CSRainImpactsClear ──────────────
// Empties the strikes (RainImpacts: made, or the rain was away for a while). Dispatch: (Layers × Size²) / 64.

[numthreads(64, 1, 1)]
void CSRainImpactsClear(uint3 id : SV_DispatchThreadID)
{
    if (RainImpactsIdx == 0 || id.x >= 3u * RAIN_IMPACT_SIZE * RAIN_IMPACT_SIZE)
        return;
    RWStructuredBuffer<uint> impacts = ResourceDescriptorHeap[RainImpactsIdx];
    impacts[id.x] = 0u;
}

// ────────────── CSSeaField ──────────────
// The sea's surface at the points of a SEA_FIELD_CELLS² grid SEA_FIELD_CELL apart from SeaFieldOrigin (round the camera,
// snapped to the grid), SEA_NONE where there is no sea: what the weather's particles read in CSSimulate (SeaFieldAt).
// Three steps of the ocean's displacement per point, once, where each of the 75 000 drops of a downpour would have
// taken them every frame. Dispatch: (SEA_FIELD_CELLS / 8)², then a UAV barrier.

[numthreads(8, 8, 1)]
void CSSeaField(uint3 id : SV_DispatchThreadID)
{
    if (SeaFieldIdx == 0 || any(id.xy >= SEA_FIELD_CELLS))
        return;
    float2 xz = float2(SeaFieldOriginX, SeaFieldOriginZ) + float2(id.xy) * SEA_FIELD_CELL;
    float height;
    RWStructuredBuffer<float> field = ResourceDescriptorHeap[SeaFieldIdx];
    field[id.y * SEA_FIELD_CELLS + id.x] = SeaHeightAt(xz, height) ? height : SEA_NONE;
}
