// ═══════════════════════════════════════════════════════════════════════════
// Grass/Decorator Compute Prepass
//
// Pipeline:
//   0. CS_CullCells:          the grid's cells in range, in view and not behind last frame's Hi-Z, near ones first;
//      CS_CellArgs:           the spawn's indirect dispatch from their count
//   1. CS_SpawnInstances:     single-pass: camera-centered grid → instance placement + cull → append.
//                             The control texture names decorators (coverage only); each decorator is a
//                             group of variants, and density + clumping are evaluated per variant here.
//                             Card instances near the camera go to a separate buffer, drawn as blade clumps.
//   2. CS_BuildDrawArgs:      reads append counters → writes DispatchMesh indirect args (cards, blade clumps)
//   3. CS_BladeColors:        per card variant, blade colour root → tip from its texture (when variants change)
//
// Output: StructuredBuffer<DecoInstance> consumed by the lean AS/MS in grass.fx and grass_blades.fx
// ═══════════════════════════════════════════════════════════════════════════

#pragma kernel CS_CullCells
#pragma kernel CS_CellArgs
#pragma kernel CS_SpawnInstances
#pragma kernel CS_BuildDrawArgs
#pragma kernel CS_BinMeshInstances
#pragma kernel CS_BladeColors
#pragma kernel CS_DecoratorTints

#include "decoration_noise.hlsli"   // DecoClusterMask, DecoHeightFactor
#include "ground_shape.hlsli"       // GroundShape, GroundShapeTint, PackGroundTint
#include "terrain_holes.hlsli"      // TerrainHoleAt
#include "terrain_grid.hlsli"       // the terrain's grid of samples
#include "terrain_paint.hlsli"      // the layers' weights for the plants' tint, from the paint pages
#include "terrain_deco.hlsli"       // the top 8 decorators per metre, from the decoration pages
#include "weather_cover.hlsli"      // ShelterTexels: how much the cover map keeps the snow off a plant's root
#include "climate.hlsli"            // SnowCoverAt: the snow by the cold of the place a plant stands at

// Push constants (root parameter 0, register b3) — bindless indices only
cbuffer PushConstants : register(b3)
{
    uint DecoratorSlotsIdx;         // slot 0  — SRV
    uint LODTableIdx;               // slot 1  — SRV
    uint MeshRegistryIdx;           // slot 2  — SRV
    uint TerrainPagesIdx;           // slot 3  — this terrain's TerrainPagesParams (terrain_pages.hlsli): its heights
    uint DecoControlIdx;            // slot 4  — the decoration pages' TerrainDecoParams (terrain_deco.hlsli)
    uint _unusedSlot5;              // slot 5  — was the baked normals (gone in 5c: from the heights, below)
    uint CellListUAVIdx;            // slot 6  — UAV: the cells CS_CullCells kept, by their place in the spiral
    uint DecoMapsIdx;               // slot 7  — SRV
    uint DecoInstanceUAVIdx;        // slot 8  — UAV (spawn kernel)
    uint InstanceCounterUAVIdx;     // slot 9  — UAV
    uint DispatchArgsUAVIdx;        // slot 10 — UAV (build args kernel)
    uint MeshDecoInstanceUAVIdx;    // slot 11 — UAV (spawn), SRV (binning)
    uint SortedMeshInstanceUAVIdx;  // slot 12 — UAV (binning kernel)
    uint MeshDrawArgsUAVIdx;        // slot 13 — UAV (binning kernel)
    uint MeshDrawCountUAVIdx;       // slot 14 — UAV (binning kernel)
    uint DrawSortedSRVIdx;          // slot 15 — SRV: → draw cmd slot 4
    uint DrawSlotsSRVIdx;           // slot 16 — SRV: → draw cmd slot 5
    uint DrawLODSRVIdx;             // slot 17 — SRV: → draw cmd slot 6
    uint DrawMeshRegSRVIdx;         // slot 18 — SRV: → draw cmd slot 7
    uint DrawMaterialsSRVIdx;       // slot 19 — SRV: → draw cmd slot 14
    uint DecoratorGroupsIdx;        // slot 20 — SRV: StructuredBuffer<DecoratorGroup> (spawn kernel)
    uint BladeInstanceUAVIdx;       // slot 21 — UAV: card instances near the camera, drawn as blade clumps
    uint BladeColorsUAVIdx;         // slot 22 — UAV: per card variant, blade colour root → tip (CS_BladeColors)
    uint DecoratorTintsUAVIdx;      // slot 23 — UAV: per decorator, the colour the ground under it takes (CS_DecoratorTints)
    uint CellArgsUAVIdx;            // slot 24 — UAV: the spawn's indirect dispatch (CS_CellArgs)
    uint LayerPlantTintIdx;         // slot 25 — SRV: StructuredBuffer<float4>, TerrainLayer.PlantTint per channel
    uint SplatLayerCount;           // slot 26 — layers in the palette (0 = no plant tint)
    uint HoleTexIdx;                // slot 27 — the hole pages' TerrainHoleParams (HoleStamp, terrain_holes.hlsli), 0 = no holes
    uint DecoRowsIdx;               // slot 28 — SRV: StructuredBuffer<DecoRow>, 0 = nothing grows in rows
};

// Camera frustum in terrain-local space (root slot 1 → register b0, uploaded by the terrain quadtree pass).
// Normals point out: a point is outside a plane when dot(n, p) + w > 0.
cbuffer FrustumPlanes : register(b0)
{
    float4 Planes[6];
};

// Hi-Z occlusion parameters (root slot 2 → register b1, shared with terrain_quadtree.hlsl)
cbuffer HiZParams : register(b1)
{
    row_major float4x4 OcclusionProjection;
    uint HiZSrvIdx;
    float2 HiZSize;
    uint HiZMipCount;
    float NearPlane;
    uint CullStatsUAVIdx;
    uint FrustumDebugMode;
    float _hiZPad;
};

// Hi-Z occlusion test: project bounding sphere, pick mip, sample depth pyramid.
// Returns true if the sphere is FULLY behind solid geometry (should be culled).
bool IsCellOccluded(float3 worldCenter, float worldRadius)
{
    if (HiZSrvIdx == 0) return false;

    float4 clipCenter = mul(float4(worldCenter, 1.0), OcclusionProjection);
    float3 ndc = clipCenter.xyz / clipCenter.w;
    float2 uv = ndc.xy * float2(0.5, -0.5) + 0.5;

    if (any(uv < 0.0) || any(uv > 1.0)) return false;

    Texture2D<float> hiZ = ResourceDescriptorHeap[HiZSrvIdx];
    float2 mip0Size = HiZSize;

    // Project sphere radius to screen pixels for mip selection.
    // For standard perspective, _m00 * mip0Size.x == _m11 * mip0Size.y,
    // so vertical-only calculation is sufficient.
    float projScale = abs(OcclusionProjection._m11);
    projScale = projScale < 0.001 ? 1.0 : projScale;
    float screenRadius = (worldRadius * projScale / clipCenter.w) * mip0Size.y * 0.5;

    // Conservative +1 mip bias to widen the 4-tap footprint
    float mipLevel = ceil(log2(max(screenRadius*2, 1.0)));
    mipLevel = min(mipLevel, float(HiZMipCount) - 1.0f);

    uint mip = (uint)mipLevel;
    float mipW, mipH, unused;
    hiZ.GetDimensions(mip, mipW, mipH, unused);
    float2 mipSize = float2(mipW, mipH);

    float2 texCoordFloat = uv * mipSize - 0.5;
    int2 baseCoord = int2(texCoordFloat);
    int2 maxCoord = int2(mipSize) - 1;

    float d0 = hiZ.Load(int3(clamp(baseCoord,             int2(0,0), maxCoord), mip));
    float d1 = hiZ.Load(int3(clamp(baseCoord + int2(1,0), int2(0,0), maxCoord), mip));
    float d2 = hiZ.Load(int3(clamp(baseCoord + int2(0,1), int2(0,0), maxCoord), mip));
    float d3 = hiZ.Load(int3(clamp(baseCoord + int2(1,1), int2(0,0), maxCoord), mip));

    float sampledDepth = max(max(d0, d1), max(d2, d3));
    float sphereNearestDepth = clipCenter.w - worldRadius;
    return sphereNearestDepth > sampledDepth;
}

// ─── Per-dispatch parameters ───────────────────────────────────────────────
cbuffer DecoParams : register(b4)
{
    float2 TerrainSize;
    float  MaxHeight;
    float  DecoRadius;
    float3 CamPos;
    float  TileSize;
    float3 TerrainOrigin;
    float  DecorationDensity;
    float  DecoReach;           // farthest any decorator reaches from its root (m)
    float  _decoPad;
    uint   ControlWidth;
    uint   ControlHeight;
    uint   SlotCount;
    int    BaseTileX;
    int    BaseTileZ;
    uint   MaxInstances;
    uint2  HeightmapSize;
    float3 ShadowSweep;         // light direction x longest decorator shadow (0 = shadows off)
    uint   GridSize;            // cells per side of the dispatch (odd: the camera's cell in the middle)
    uint   MaxBladeInstances;
    // The snow lying on the ground buries what grows in it (SnowBurial): Weather.SnowCover, and the cover map's two
    // finest levels (ShelterMap: left, top, size; its map, 0 = not drawn) for where crowns and roofs keep it off
    float  SnowCover;
    float  ShelterMinY;
    float  ShelterRangeY;
    float3 ShelterLevel0;
    uint   ShelterMap0;
    float3 ShelterLevel1;
    uint   ShelterMap1;
    // ... and the snow lies by the cold of each plant's own place (climate.hlsli; SnowCover is what the weather laid):
    // ClimateMap.Rect, .Now and .Srv, whether the cover is set by hand (Weather.SnowUniform), and whether snow may lie
    // anywhere now (Weather.SnowAnywhere: 0 = nothing to bury)
    float4 ClimateRect;
    float3 ClimateNow;
    uint   ClimateMapIdx;
    uint   SnowUniform;
    uint   SnowAnywhere;
    // Decorators on materials (Graphics/DecoSurfaceMap.cs): the meshes round the camera whose material names a
    // decorator, from straight above. Texture2D<uint>, (height << 16) | ((slot + 1) << 8) | coverage; 0 = no map.
    // SurfaceRect: left, top, size (world x at u 0, world z at v 0, metres across)
    uint   SurfaceMapIdx;
    float  SurfaceMinY;
    float  SurfaceRangeY;
    float3 SurfaceRect;
};

// The decorated surface over a place (world x, z): its code (((slot + 1) << 8) | coverage, 0 = none) and its height.
uint SurfaceAt(float2 xz, out float y)
{
    y = 0;
    if (SurfaceMapIdx == 0) return 0;
    float2 uv = float2(xz.x - SurfaceRect.x, SurfaceRect.y - xz.y) / SurfaceRect.z;
    if (any(uv < 0.0) || any(uv >= 1.0)) return 0;
    Texture2D<uint> map = ResourceDescriptorHeap[SurfaceMapIdx];
    uint w, h;
    map.GetDimensions(w, h);
    uint v = map.Load(int3(uv * float2(w, h), 0));
    y = SurfaceMinY + float(v >> 16) / 65535.0 * SurfaceRangeY;
    return v & 0xFFFFu;
}

#define BLADE_CLUMPS_PER_AS 32  // grass_blades.fx: one AS group launches this many clump MS groups
#define BLADE_COLOR_BANDS 4     // grass_blades.fx: blade colour bands, root to tip
#define COLORS_PER_VARIANT 6    // CS_BladeColors: the height bands, then foliage and bloom

// True when a sphere (terrain-local), or the shadow it throws along ShadowSweep, can reach the camera frustum.
bool CellInFrustum(float3 center, float radius)
{
    [unroll]
    for (uint i = 0; i < 6; i++)
    {
        float d = dot(Planes[i].xyz, center) + Planes[i].w;
        float dSwept = d + dot(Planes[i].xyz, ShadowSweep);
        if (min(d, dSwept) > radius)
            return false;
    }
    return true;
}

// ─── GPU structs (must match grass.fx and TerrainRenderer.cs) ──────────────

// A DecoStamp's rows (C# DecoRowGPU, 32 bytes): a control texel channel with slot 254 (DECO_ROW_MARKER) names one in
// its low byte (1-based). The spawn moves its decorator's plants onto the nearest row.
struct DecoRow
{
    float2 Normal;      // world XZ, across the rows
    float  Spacing;     // metres between row centres
    float  Width;       // the band a row's plants stand in (m)
    uint   Slot;        // the decorator they apply to
    uint3  _pad;
};
#define DECO_ROW_MARKER 254u

// One TerrainDecorator: the slot index stored in the control texture. Its variants are a run of
// DecoratorSlots.
struct DecoratorGroup
{
    uint VariantOffset;
    uint VariantCount;
};

// One decorator variant. Instances carry the index of this record (DecoInstance.SlotIdx).
struct DecoratorSlot
{
    float Density;
    float MinH, MaxH;
    float MinW, MaxW;
    uint LODCount;
    uint LODTableOffset;
    // Root rotation: 9 floats instead of float3x3 to match C# struct packing
    float Rot00, Rot01, Rot02;
    float Rot10, Rot11, Rot12;
    float Rot20, Rot21, Rot22;
    float SlopeBias;
    uint Seed;                  // decorrelates this variant's scatter and noise fields from the others
    uint BandModes;             // distance bands near → far: one mode per byte, 0xFF = no band (Mode out to DecoRadius)
    uint Mode;
    uint TextureIdx;
    float3 HealthyColor;
    float3 DryColor;
    float NoiseSpread;
    uint BandEnds01;            // far ends of bands 0, 1 (m, two halves)
    uint BandEnds23;            // bands 2, 3
    float ClusterScale;         // world size of density clumps in m (0 = off)
    float ClusterAmount;        // 0 = uniform, 1 = full clumps + bare gaps
    uint AlphaClip;             // mesh mode: 1 = alpha-test albedo (foliage), 0 = opaque (rocks, pebbles)
    float HeightNoiseScale;     // world size of short vs. lush patches in m (0 = off)
    float HeightNoiseAmount;    // 0 = none, 1 = 0.4x .. 1.4x height
    uint PlantPartsIdx;         // Flowers / Spikes: parts atlas (grass_plants.fx), 0 = none
};

struct LODEntry { uint MeshPartId; float MaxDistance; uint MaterialId; uint _pad; };

struct MeshPartEntry
{
    uint PosBufferIdx, NormBufferIdx, UVBufferIdx, IndexBufferIdx;
    uint BaseIndex, VertexCount;
    uint BoneWeightsBufferIdx, NumBones;
    float BoundsCenterX, BoundsCenterY, BoundsCenterZ, BoundsRadius;
    uint Reserved4, Reserved5, Reserved6, Reserved7, Reserved8, Reserved9;
    uint WindBufferIdx, WindBranchBufferIdx;      // 80 bytes, as C# MeshRegistry.MeshPartEntry
};

// Per-instance output — consumed by the lean MS in grass.fx
struct DecoInstance
{
    float3 Position;        // world-space base position
    float  Rotation;        // Y-axis rotation angle (radians)
    float3 TerrainNormal;   // pre-sampled from baked normal map
    float  FadeFactor;      // distance fade [0-1]
    float2 Scale;           // (width, height) after density + fade bias
    uint   GroundTint;      // what the ground at the root does to the plant's colour (PackGroundTint): layer, shape
    float  Kept;            // share of the plants here the distance thinning kept (1 = all): the survivors grow by 1 / it
    uint   SlotIdx;         // decorator variant index (DecoratorSlot)
    uint   LOD;             // selected LOD index
    float  InstanceSeed;    // for color variation in PS
    uint   Mode;            // how this instance is drawn (MODE_*): its distance band's mode, else the variant's
};  // 64 bytes — cache line aligned



#define MODE_MESH      0
#define MODE_BILLBOARD 1
#define MODE_CROSS     2
#define MODE_BLADES    3        // MODE_BLADES and up: procedural, drawn by grass_blades.fx
#define MODE_FLOWERS   4
#define MODE_SPIKES    5
#define MODE_FERNS     6
#define MODE_GRAIN     7
#define MAX_BANDS      4

// Distance thinning of the procedural plants (CS_SpawnInstances): how many of one variant's plants a steradian of view
// holds before they thin out, and the flattest view of the ground counted (a grazing view would keep next to nothing).
// 20000 until 2026-12-16: a kept clump then covered for up to 16 dropped ones; with the cap at 3 (grass_blades.fx
// BLADE_MAX_GROWTH) the mid-ground needs the plants themselves. crop_canopy.fx mirrors the number
#define THIN_PLANTS_PER_SR 40000.0
#define THIN_MIN_COS 0.02

// ─── Distance bands (DecoratorVariant.Bands) ──────────────────────────────

uint BandMode(DecoratorSlot s, uint band) { return (s.BandModes >> (8 * band)) & 0xFF; }

// Far end of a band (m), packed as halves two per uint
float BandEnd(DecoratorSlot s, uint band)
{
    uint packed = band < 2 ? s.BandEnds01 : s.BandEnds23;
    return f16tof32((packed >> (16 * (band & 1))) & 0xFFFF);
}

uint BandCount(DecoratorSlot s)
{
    uint n = 0;
    while (n < MAX_BANDS && BandMode(s, n) != 0xFF) n++;
    return n;
}

// How far the variant is drawn: the end of its last band, never past the decoration radius
float VariantRange(DecoratorSlot s)
{
    uint n = BandCount(s);
    return n > 0 ? min(DecoRadius, BandEnd(s, n - 1)) : DecoRadius;
}

// ─── Distance thinning (CS_SpawnInstances) ─────────────────────────────────

bool ThinningMode(uint mode) { return (mode >= MODE_BLADES && mode <= MODE_SPIKES) || mode == MODE_GRAIN; }

// Whether every instance of the variant is a kind the thinning takes (whatever band it is in)
bool AlwaysThins(DecoratorSlot s)
{
    uint n = BandCount(s);
    if (n == 0) return ThinningMode(s.Mode);
    for (uint b = 0; b < n; b++)
        if (!ThinningMode(BandMode(s, b))) return false;
    return true;
}

// The share of a variant's plants kept at squared distance 'distSq' on ground facing the view, before saturating:
// THIN_PLANTS_PER_SR over the plants a steradian there holds. 'weight' = the cell's highest weight (cubed coverage x
// clumps): the same for every plant of the cell, so a cell can tell how many of its candidates any point keeps.
float ThinFacing(float weight, DecoratorSlot s, float distSq)
{
    float density = weight * 64.0 * s.Density * DecorationDensity / (TileSize * TileSize);   // plants per m²
    return THIN_PLANTS_PER_SR / max(density * distSq, 1e-6);
}

// Every variant thins out over the last 30% of its range: the share kept falls linearly to nothing
float EndKeep(DecoratorSlot s, float dist)
{
    float range = VariantRange(s);
    return saturate((range - dist) / (range * 0.3));
}

// ─── Samplers ──────────────────────────────────────────────────────────────

SamplerState HeightSampler : register(s0);
SamplerState ClampSampler  : register(s2);

// ─── Snow ──────────────────────────────────────────────────────────────────

// What winter does to a plant at `root` (`vary` 0..1: this plant's own share, so they do not all end at one line).
//   Depth  the metres of snow it stands in: the snow cover as far as the fall reaches the ground there (the cover map's
//          share over the root, as the ground's own snow takes it: a crown lets half through, a roof none), SNOW_DEPTH
//          deep where it is whole. Whatever is shorter is gone, whatever is taller stands that much out of it. Grass and
//          flowers stood coloured in the snow out to the decoration's radius, and the white ground past it drew a line
//          across the land (user, 2026-10-23). Until 2026-12-16 it was a share of each plant's own height: short grass
//          went under and a 1.6 m rush still stood half a metre tall, in summer green on white ground
//   Wither how far the cold has taken it, 0 green .. 1 straw (climate.hlsli SnowCoverAt's winter), plants turning one by
//          one as it comes on
//   Frost  how much rime and snow sits on what still stands: as much as lies round it
struct PlantWinter
{
    float Depth;
    float Wither;
    float Frost;
};

PlantWinter PlantWinterAt(float3 root, float vary)
{
    PlantWinter w = (PlantWinter)0;
    float winter;
    float cover = SnowCoverAt(ClimateMapIdx, ClimateRect, ClimateNow, ClampSampler, root, SnowCover, SnowUniform != 0u, winter);
    w.Wither = PlantWither(winter, vary);
    if (cover <= 0.0 || SnowAnywhere == 0u)
        return w;
    WeatherShelter s = (WeatherShelter)0;
    s.MinY = ShelterMinY;
    s.RangeY = ShelterRangeY;
    ShelterLevel l;
    l.Left = ShelterLevel0.x;
    l.Top = ShelterLevel0.y;
    l.Size = ShelterLevel0.z;
    l.Map = ShelterMap0;
    if (l.Size <= 0.0 || ShelterInside(l, root.xz) <= 0.0)
    {
        l.Left = ShelterLevel1.x;
        l.Top = ShelterLevel1.y;
        l.Size = ShelterLevel1.z;
        l.Map = ShelterMap1;
    }
    float covered = 0.0;
    if (l.Size > 0.0 && l.Map != 0u)
    {
        float4 tops, shares;
        float2 f;
        ShelterTexels(s, l, ClampSampler, root.xz, tops, shares, f);
        covered = WeatherBilinear(shares * step(root.y + 0.5, tops), f);
    }
    float lying = cover * (1.0 - covered);
    // A thin cover lies on the ground's high spots only and has no depth yet
    w.Depth = SNOW_DEPTH * saturate((lying - 0.1) / 0.9) * lerp(0.8, 1.2, vary);
    w.Frost = saturate(lying * 1.4);
    return w;
}

// ─── PCG Hash ──────────────────────────────────────────────────────────────

uint pcg(uint v)
{
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

uint pcg2d(uint2 v)
{
    v = v * uint2(1664525u, 1013904223u) + uint2(1013904223u, 1664525u);
    v.x += v.y * 1664525u;
    v.y += v.x * 1664525u;
    v.x ^= v.x >> 16u;
    v.y ^= v.y >> 16u;
    v.x += v.y * 1664525u;
    return v.x ^ v.y;
}

float hash21(float2 p)
{
    uint2 ip = uint2(asuint(p.x), asuint(p.y));
    return float(pcg2d(ip)) / 4294967295.0;
}

float2 hash22(float2 p)
{
    uint2 ip = uint2(asuint(p.x), asuint(p.y));
    uint h0 = pcg2d(ip);
    uint h1 = pcg(h0);
    return float2(float(h0), float(h1)) / 4294967295.0;
}

// ═══════════════════════════════════════════════════════════════════════════
// CS_SpawnInstances — Single-pass instance spawning
//
// Dispatch(N, N, 1) where N = GridSize = cells per side around the camera, walked as a spiral from its cell.
// Each group = one cell, culled as a whole against the camera frustum and Hi-Z. [8,8,1] = 64 threads
// cooperate per cell.
// Thread 0 turns the cell's control data into a list of (variant, instance count) entries in
// groupshared; all threads read from there. Doing the per-variant clump noise once per cell rather
// than once per thread is what keeps it cheap.
// ═══════════════════════════════════════════════════════════════════════════

#define MAX_CELL_ENTRIES 64     // the (decorator, variant) pairs a cell weighs, one thread each: 8 decorators x 8 variants
#define MAX_VARIANTS 8

#define MAX_DECORATORS 32       // TerrainBaker.MaxDecorators: decorator indices in the control texture

// An entry is one variant of a decorator present round the cell. Entries with no candidates stay in the list with none
// (gs_entryStart repeats), so every variant's entry is written by its own thread and nothing is compacted.
groupshared uint  gs_entrySlot[MAX_CELL_ENTRIES];    // variant index (DecoratorSlot)
groupshared uint  gs_entryStart[MAX_CELL_ENTRIES + 1]; // first candidate of each entry in the cell's list; [entries] = total
groupshared uint  gs_entryTried[MAX_CELL_ENTRIES];   // candidates the cell tries of it (0: none)
groupshared uint  gs_entryGroup[MAX_CELL_ENTRIES];   // its decorator (row of gs_cov)
groupshared uint  gs_groupVariants[MAX_DECORATORS];  // per decorator present: its variants (at most MAX_VARIANTS), 0 = absent
groupshared uint  gs_groupOffset[MAX_DECORATORS];    // ... its first variant's index
groupshared float gs_groupCoverMax[MAX_DECORATORS];  // ... its highest coverage round the cell (a decorated surface's included)
groupshared float gs_groupCoverMin[MAX_DECORATORS];  // ... its lowest
groupshared float gs_entryKeep[MAX_CELL_ENTRIES];    // share of the candidates kept at the highest weight (expected / count)
groupshared float gs_entryInvMax[MAX_CELL_ENTRIES];  // 1 / that weight: a survivor is kept with probability weight / it
groupshared float gs_entryEven[MAX_CELL_ENTRIES];    // >= 0: coverage, even around the cell; -1 bilinear; -2 + edge offset
groupshared uint  gs_entryCount[MAX_CELL_ENTRIES];   // candidates the cell has (the thinning ranks them); it tries the first of them
groupshared uint  gs_entryThins[MAX_CELL_ENTRIES];   // 1: every kind the variant draws thins with distance (AlwaysThins)
groupshared uint  gs_entries;
groupshared uint  gs_groupMask;                      // bit N: decorator N covers one of the 3x3 texels
groupshared float gs_cov[MAX_DECORATORS][9];         // coverage 0..1 per decorator at the 3x3 texel centres, row = z offset
groupshared uint  gs_row[9];                         // per texel: 1 + the DecoRow it holds, 0 = no rows (the spawn reads [4])
groupshared uint  gs_surfMask;                       // bit N: a decorated surface in the cell grows decorator N (SurfaceAt)
groupshared uint  gs_surfCover[MAX_DECORATORS];      // ... with this coverage (0..255)

// The heights round the cell (normalized), for the plants' normals: samples from a metre before the cell to a metre past it
// (a plant moved onto a crop row may leave its cell), and one more each side for the central differences. At most 10 a side
// (0.5 m per vertex); NORMAL_GRID a side of room.
#define NORMAL_GRID 12
groupshared float gs_h[NORMAL_GRID * NORMAL_GRID];

// The i-th cell of a square spiral around the centre cell: ring k holds the 8k cells at Chebyshev distance k.
int2 SpiralCell(uint i)
{
    if (i == 0) return int2(0, 0);
    uint k = (uint)((sqrt((float)i) + 1.0) * 0.5);
    if ((2 * k + 1) * (2 * k + 1) <= i) k++;            // float rounding at ring boundaries
    if ((2 * k - 1) * (2 * k - 1) > i) k--;
    uint j = i - (2 * k - 1) * (2 * k - 1);             // 0 .. 8k-1 along the ring
    uint side = j / (2 * k);
    int t = int(j % (2 * k));
    int r = int(k);
    if (side == 0) return int2(-r + t, -r);
    if (side == 1) return int2(r, -r + t);
    if (side == 2) return int2(r - t, r);
    return int2(-r, r - t);
}

// The layers' plant tints (TerrainLayer.PlantTint) where they show, weighted as the terrain surface weights the
// layers: a later channel covers the ones before it (gputerrain.fx, without its height blend). Ground no layer
// covers tints nothing. The weights from the paint pages (terrain_paint.hlsli) at a place in terrain UV.
float3 LayerPlantTint(float2 terrainUV)
{
    StructuredBuffer<float4> plantTints = ResourceDescriptorHeap[LayerPlantTintIdx];
    uint layerCount = min(SplatLayerCount, 32u);
    float4 weights[8];
    PaintWeights(LoadPaint(LoadTerrain(TerrainPagesIdx)), terrainUV, ClampSampler, weights);
    float3 tint = 0;
    float remaining = 1.0;
    for (int slice = int((layerCount + 3) / 4) - 1; slice >= 0; slice--)
    {
        float4 w = weights[min(slice, 7)];
        for (int c = 3; c >= 0; c--)
        {
            uint layer = uint(slice) * 4 + uint(c);
            if (layer >= layerCount) continue;
            tint += plantTints[layer].rgb * (w[c] * remaining);
            remaining *= saturate(1.0 - w[c]);
        }
    }
    return tint + remaining.xxx;
}

// ═══════════════════════════════════════════════════════════════════════════
// Stage 0: CS_CullCells, CS_CellArgs
//
// A thread a cell of the square round the camera, in the spiral's order: the cells in the decoration's range, in the
// camera's frustum and not behind last frame's Hi-Z, listed for the spawn (a wave's in its lanes' order, so the list
// stays near to far). Until 2026-12-16 the spawn ran a group a cell of the whole square and its thread 0 culled it
// while 63 waited: 0.18 of the spawn's 0.38 ms over TestWorld's meadow at 3440x1440, most of the cells out of view.
// ═══════════════════════════════════════════════════════════════════════════

#define CELL_ROW 256        // the spawn's groups a row of its dispatch: a cell list longer than 65,535 fits

// A cell's place in the list: one atomic add a wave for the lanes that reach it together, each lane its slot after
// the ones before it, so a wave's cells keep their lanes' order
uint WaveAppend(RWByteAddressBuffer counter, uint offset)
{
    uint count = WaveActiveCountBits(true);
    uint base = 0;
    if (WaveIsFirstLane())
        counter.InterlockedAdd(offset, count, base);
    return WaveReadLaneFirst(base) + WavePrefixCountBits(true);
}

[numthreads(64, 1, 1)]
void CS_CullCells(uint3 dtid : SV_DispatchThreadID)
{
    uint k = dtid.x;
    if (k >= GridSize * GridSize) return;
    int2 spiral = SpiralCell(k);
    int cellX = BaseTileX + int(GridSize / 2) + spiral.x;
    int cellZ = BaseTileZ + int(GridSize / 2) + spiral.y;
    float ts = TileSize;
    float dx2 = TerrainOrigin.x + (float(cellX) + 0.5) * ts - CamPos.x;
    float dz2 = TerrainOrigin.y + (float(cellZ) + 0.5) * ts - CamPos.z;
    float maxR = DecoRadius + ts;
    if (cellX < 0 || cellX >= int(ControlWidth) || cellZ < 0 || cellZ >= int(ControlHeight) || dx2 * dx2 + dz2 * dz2 > maxR * maxR)
        return;

    // Against the camera frustum, then against last frame's Hi-Z, both in terrain-local positions. The frustum sphere
    // sits on the ground at the cell centre and holds the largest decorator; two cells of slack cover the slope across
    // the cell.
    TerrainPagesParams cellPages = LoadTerrain(TerrainPagesIdx);
    float2 cellLocal = (float2(cellX, cellZ) + 0.5) * ts;
    float h = TerrainHeight01AtSample(cellPages, cellLocal / cellPages.Spacing) * MaxHeight;
    if (!CellInFrustum(float3(cellLocal.x, h + 0.5 * DecoReach, cellLocal.y), 2.0 * ts + DecoReach))
        return;
    if (HiZSrvIdx != 0 && IsCellOccluded(float3(cellLocal.x, h, cellLocal.y), ts * 0.707 + MaxHeight * 0.05))
        return;

    RWByteAddressBuffer counters = ResourceDescriptorHeap[InstanceCounterUAVIdx];
    RWStructuredBuffer<uint> cells = ResourceDescriptorHeap[CellListUAVIdx];
    cells[WaveAppend(counters, 12)] = k;
}

[numthreads(1, 1, 1)]
void CS_CellArgs(uint3 dtid : SV_DispatchThreadID)
{
    RWByteAddressBuffer counters = ResourceDescriptorHeap[InstanceCounterUAVIdx];
    RWByteAddressBuffer args = ResourceDescriptorHeap[CellArgsUAVIdx];
    uint count = counters.Load(12);
    args.Store3(0, uint3(min(count, (uint)CELL_ROW), (count + CELL_ROW - 1) / CELL_ROW, 1));
}

[numthreads(8, 8, 1)]
void CS_SpawnInstances(uint3 gid : SV_GroupID, uint3 gtid3 : SV_GroupThreadID)
{
    uint flatThread = gtid3.y * 8 + gtid3.x;  // 0..63

    // A cell CS_CullCells kept. Near cells first: groups launch in order, so the n-th group takes the n-th cell of the
    // list, which follows a spiral around the camera's cell, and the instances come out roughly near-to-far.
    // Alpha-tested grass gets little early-Z, but far-to-near still cost ~7% more on Eldermoor (2026-10-15); the plain
    // grid was far-to-near looking south.
    RWByteAddressBuffer cellCounters = ResourceDescriptorHeap[InstanceCounterUAVIdx];
    uint listed = gid.y * CELL_ROW + gid.x;
    if (listed >= cellCounters.Load(12)) return;         // the same for the whole group
    RWStructuredBuffer<uint> cellList = ResourceDescriptorHeap[CellListUAVIdx];
    int2 spiral = SpiralCell(cellList[listed]);
    int cellX = BaseTileX + int(GridSize / 2) + spiral.x;
    int cellZ = BaseTileZ + int(GridSize / 2) + spiral.y;

    // The decoration pages (terrain_deco.hlsli): a cell is a level 0 texel, (cellX, cellZ), +Z up (the whole-map texture
    // before 5c was Y-flipped)
    TerrainDecoParams deco = LoadDeco(DecoControlIdx);

    float ts = TileSize;
    float tileWorldX = TerrainOrigin.x + (float(cellX) + 0.5) * ts;
    float tileWorldZ = TerrainOrigin.y + (float(cellZ) + 0.5) * ts;
    float3 camPos = CamPos;
    float dx2 = tileWorldX - camPos.x;
    float dz2 = tileWorldZ - camPos.z;

    // ── Thread 0 reads BAKED control texture and populates groupshared ──
    // The baked control texture (RGBA16_UINT, 2 slices) was built by decoration_prepass.hlsl.
    // Each channel packs (decoratorSlot << 8) | coverage. Up to 8 decorators per texel.
    StructuredBuffer<DecoratorSlot> slots = ResourceDescriptorHeap[DecoratorSlotsIdx];
    if (flatThread == 0)
    {
        gs_entries = 0;
        gs_groupMask = 0;
        gs_surfMask = 0;
    }
    GroupMemoryBarrierWithGroupSync();

    // The cell's 3x3 control texels, one thread each. An instance looks its coverage up bilinearly between the
    // texel centres around it, so a patch of decorators ends in a ramp instead of a staircase of 1 m squares that
    // are each all in or all out. Each thread owns one column of the per-decorator table (clears it, then writes its
    // texel's decorators), so nothing is merged serially: a thread-0 merge of the 72 channels cost as much as the old
    // spawn did.
    if (flatThread < 9)
    {
        for (uint z = 0; z < MAX_DECORATORS; z++) gs_cov[z][flatThread] = 0;
        gs_row[flatThread] = 0;
        int2 d = int2(flatThread % 3, flatThread / 3) - 1;                 // cell offset in x, z
        uint4 s0, s1;
        DecoTexel(deco, int2(cellX + d.x, cellZ + d.y), s0, s1);   // edges clamp
        [unroll] for (uint ch = 0; ch < 8; ch++)
        {
            uint packed = ch < 4 ? s0[ch] : s1[ch - 4];
            uint groupIdx = packed >> 8;
            uint coverage = packed & 0xFF;
            if (groupIdx == DECO_ROW_MARKER && DecoRowsIdx != 0) { gs_row[flatThread] = coverage; continue; }
            if (groupIdx >= MAX_DECORATORS || coverage == 0) continue;
            gs_cov[groupIdx][flatThread] = float(coverage) / 255.0;
            InterlockedOr(gs_groupMask, 1u << groupIdx);
        }
    }
    // Decorated surfaces in the cell (decorators on materials): 4 x 4 places of it, one thread each. What one grows is
    // present in the cell as what the terrain's texels hold is; where each plant stands is asked again below.
    if (flatThread < 16 && SurfaceMapIdx != 0)
    {
        float2 at = float2(TerrainOrigin.x + float(cellX) * ts, TerrainOrigin.y + float(cellZ) * ts)
                  + (float2(flatThread % 4, flatThread / 4) + 0.5) * (ts * 0.25);
        float surfaceY;
        uint code = SurfaceAt(at, surfaceY);
        uint slot = (code >> 8) - 1;
        if (code != 0 && slot < MAX_DECORATORS)
        {
            gs_surfCover[slot] = code & 0xFFu;      // the same from every thread that finds this decorator, nearly always
            InterlockedOr(gs_surfMask, 1u << slot);
            InterlockedOr(gs_groupMask, 1u << slot);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (gs_groupMask == 0) return;      // nothing grows round the cell (the same for the whole group)

    // Per decorator present (threads 0..31, one decorator each): its variants and its extremes of coverage round the cell
    StructuredBuffer<DecoratorGroup> groups = ResourceDescriptorHeap[DecoratorGroupsIdx];
    if (flatThread < MAX_DECORATORS)
    {
        uint gk = flatThread;
        uint variants = 0;
        if ((gs_groupMask >> gk) & 1u)
        {
            DecoratorGroup group = groups[gk];
            variants = min(group.VariantCount, (uint)MAX_VARIANTS);
            float coverMax = 0, coverMin = 1;
            [unroll] for (uint gt = 0; gt < 9; gt++)
            {
                coverMax = max(coverMax, gs_cov[gk][gt]);
                coverMin = min(coverMin, gs_cov[gk][gt]);
            }
            // A decorated surface in the cell: its decorator may grow as densely as the surface says, and no plant
            // of the cell takes the even-coverage shortcut (each asks where it stands)
            if ((gs_surfMask >> gk) & 1u)
                coverMax = max(coverMax, float(gs_surfCover[gk]) / 255.0);
            if (gs_surfMask != 0)
                coverMin = min(coverMin, coverMax - 0.1);
            gs_groupOffset[gk] = group.VariantOffset;
            gs_groupCoverMax[gk] = coverMax;
            gs_groupCoverMin[gk] = coverMin;
        }
        gs_groupVariants[gk] = variants;
    }
    GroupMemoryBarrierWithGroupSync();

    // Per variant of every decorator present, one thread each (entry e = the e-th in the order of decorator, then variant):
    // how many candidates the cell tries. The count is made for the highest weight any point of the cell can look up; each
    // candidate is then kept with probability (its own weight / that), see below. Until 2026-12-16 thread 0 went through
    // every variant alone while the other 63 waited: each one's clump noise is three octaves of gradient noise, and with
    // the flowers per biome a cell holds many variants (0.34 of the spawn's 0.54 ms in a meadow at 3440x1440).
    {
        uint e = flatThread;
        uint gk = 0, v = 0, entry = 0;
        bool found = false;
        uint present = gs_groupMask;
        while (present != 0)
        {
            uint g = firstbitlow(present);
            present &= present - 1;
            uint variants = gs_groupVariants[g];
            if (e < entry + variants)
            {
                gk = g;
                v = e - entry;
                found = true;
                break;
            }
            entry += variants;
        }
        if (flatThread == 0)
        {
            // The number of entries: every present decorator's variants (thread 0 walks them all: its own e is 0,
            // so it stopped at the first; walk on for the total)
            uint total = 0;
            uint all = gs_groupMask;
            while (all != 0)
            {
                total += gs_groupVariants[firstbitlow(all)];
                all &= all - 1;
            }
            gs_entries = min(total, (uint)MAX_CELL_ENTRIES);
        }

        uint tried = 0;
        if (found && e < MAX_CELL_ENTRIES)
        {
            uint variantIdx = gs_groupOffset[gk] + v;
            DecoratorSlot variant = slots[variantIdx];
            float coverMax = gs_groupCoverMax[gk], coverMin = gs_groupCoverMin[gk];

            // A cell past the variant's range (the end of its last band) spawns nothing of it
            float variantReach = VariantRange(variant) + ts;
            if (dx2 * dx2 + dz2 * dz2 <= variantReach * variantReach)
            {
                // Clumps are evaluated per instance; for the count, the cell centre's plus a margin for how far the
                // field moves within a cell (an underestimate only thins a steep clump edge slightly). The cell centre
                // in the frame the clump noise is defined in (terrain-local metres, Z measured from the far edge like
                // the control texture rows).
                float clumpMax = 1.0;
                if (variant.ClusterScale > 0 && variant.ClusterAmount > 0)
                {
                    float2 clumpPos = float2((float(cellX) + 0.5) * ts, TerrainSize.y - (float(cellZ) + 0.5) * ts);
                    clumpMax = lerp(1.0, saturate(DecoClusterMask(clumpPos, variant.ClusterScale, variant.Seed) + 0.35), saturate(variant.ClusterAmount));
                }

                float wMax = coverMax * clumpMax;
                wMax = wMax * wMax * wMax;          // density = weight cubed: thin coverage thins out fast
                float expected = wMax * 64.0 * variant.Density * DecorationDensity;
                uint count = min(64u, (uint)ceil(expected - 0.001));
                if (count > 0)
                {
                    // The distance thinning keeps the lowest ranks, and a candidate's rank grows with its index: the
                    // cell tries only as many as its nearest point (horizontally: never farther than in 3D) can keep
                    tried = count;
                    bool thins = AlwaysThins(variant);
                    if (thins)
                    {
                        float nearest = max(0.0, sqrt(dx2 * dx2 + dz2 * dz2) - 0.71 * ts);
                        float keepMax = saturate(ThinFacing(wMax, variant, nearest * nearest)) * EndKeep(variant, nearest);
                        tried = min(count, (uint)ceil(keepMax * count));
                    }
                    gs_entrySlot[e] = variantIdx;
                    gs_entryCount[e] = count;
                    gs_entryGroup[e] = gk;
                    gs_entryThins[e] = thins ? 1u : 0u;
                    // How much lookup the instances need: none inside a patch (coverage within 0.03 everywhere around,
                    // the mean of the extremes), plain bilinear where it changes gently, and the edge offset (4 noises
                    // per instance) only across a real edge. Offset everywhere doubled the spawn's cost on Eldermoor.
                    float spread = coverMax - coverMin;
                    gs_entryEven[e] = spread < 0.03 ? 0.5 * (coverMax + coverMin) : (spread < 0.2 ? -1.0 : -2.0);
                    gs_entryKeep[e] = min(expected, 64.0) / float(count);
                    gs_entryInvMax[e] = 1.0 / wMax;
                }
            }
        }
        if (e < MAX_CELL_ENTRIES)
            gs_entryTried[e] = tried;
    }
    GroupMemoryBarrierWithGroupSync();

    // Where each entry's candidates start in the cell's list (thread 0: a running sum over group memory)
    if (flatThread == 0)
    {
        uint candidates = 0;
        uint entries = gs_entries;
        for (uint e = 0; e < entries; e++)
        {
            gs_entryStart[e] = candidates;
            candidates += gs_entryTried[e];
        }
        gs_entryStart[entries] = candidates;
    }
    GroupMemoryBarrierWithGroupSync();

    if (gs_entryStart[gs_entries] == 0) return;

    StructuredBuffer<LODEntry>      lodTbl = ResourceDescriptorHeap[LODTableIdx];

    float tileOriginX = TerrainOrigin.x + float(cellX) * ts;
    float tileOriginZ = TerrainOrigin.y + float(cellZ) * ts;

    RWStructuredBuffer<DecoInstance> outBuffer = ResourceDescriptorHeap[DecoInstanceUAVIdx];
    RWByteAddressBuffer instCounter = ResourceDescriptorHeap[InstanceCounterUAVIdx];
    uint maxInst = MaxInstances;

    TerrainPagesParams pages = LoadTerrain(TerrainPagesIdx);

    // The heights round the cell into group memory (gs_h): samples hBase .. hBase + hSide - 1 a side, from a metre before
    // the cell to a metre past it and one more each side, clamped to the terrain. A plant's normal is made from them below
    // as the baked normal map made it (central differences at the samples, bilinear between); since 5c there is no map
    // (it took every second sample past 16 km at 1 m, and 1 GB there).
    float2 cellSample0 = float2(cellX, cellZ) * ts / pages.Spacing;
    int2 hBase = int2(floor(cellSample0 - 1.0 / pages.Spacing)) - 1;
    int2 hEnd = int2(floor(cellSample0 + (ts + 1.0) / pages.Spacing)) + 2;
    int2 hSides = hEnd - hBase + 1;   // the two axes can differ by one where a cell starts between samples (2 m)
    int hSide = min(max(hSides.x, hSides.y), NORMAL_GRID);
    for (uint hk = flatThread; hk < uint(hSide * hSide); hk += 64)
        gs_h[hk] = TerrainSample01(pages, hBase + int2(hk % uint(hSide), hk / uint(hSide)));
    GroupMemoryBarrierWithGroupSync();
    float normalScale = MaxHeight / (2.0 * pages.Spacing);

    // All of the cell's candidates as one list, 64 threads over it. One pass per variant left most threads idle in
    // each (a sparse variant has a candidate or two) while every pass still paid a full round of texture latency.
    uint entryCount = min(gs_entries, (uint)MAX_CELL_ENTRIES);
    uint totalCandidates = gs_entryStart[entryCount];
    for (uint cand = flatThread; cand < totalCandidates; cand += 64)
    {
        uint ci = 0;
        // The last entry starting at or before it (entries with no candidates start where the next does)
        uint hi = entryCount;
        while (hi - ci > 1)
        {
            uint mid = (ci + hi) >> 1;
            if (gs_entryStart[mid] <= cand) ci = mid; else hi = mid;
        }
        uint instanceIdx = cand - gs_entryStart[ci];
        uint slotIdx = gs_entrySlot[ci];
        uint coverGroup = gs_entryGroup[ci];
        float keepShare = gs_entryKeep[ci];
        float invMaxWeight = gs_entryInvMax[ci];
        float evenCover = gs_entryEven[ci];

        DecoratorSlot slot = slots[slotIdx];
        uint bandCount = BandCount(slot);
        float range = VariantRange(slot);

        {
            // Per-instance jitter: seed from integer cell coords to avoid float hash correlation
            uint cellSeed = pcg(uint(cellX) * 1664525u ^ uint(cellZ) * 1013904223u);
            uint instSeed = pcg(cellSeed + instanceIdx * 747796405u + slot.Seed * 2891336453u);
            // First half of the keep test (the count was rounded up): before any noise is evaluated, so the extra
            // candidate a sparse variant gets in every cell costs next to nothing
            if (float(pcg(instSeed + 5099u)) / 4294967295.0 >= keepShare) continue;
            float rngX = float(instSeed) / 4294967295.0;
            float rngY = float(pcg(instSeed)) / 4294967295.0;
            float2 tileOrig = float2(tileOriginX, tileOriginZ);
            float overshoot = 0;// 0.5f * normalizedWeight;
            float wx = tileOrig.x + (rngX * (1.0 + 2.0 * overshoot) - overshoot) * ts;
            float wz = tileOrig.y + (rngY * (1.0 + 2.0 * overshoot) - overshoot) * ts;

            // A crop in rows (DecoStamp.RowSpacing): the cell's texel names the rows, and a plant of their decorator
            // moves across them onto the nearest row, somewhere within the row's width. In world XZ, so a row runs on
            // unbroken from cell to cell; the coverage below is read where the plant ends up.
            uint rowRef = gs_row[4];
            if (rowRef != 0)
            {
                StructuredBuffer<DecoRow> rows = ResourceDescriptorHeap[DecoRowsIdx];
                DecoRow row = rows[rowRef - 1];
                if (row.Slot == coverGroup)
                {
                    float across = dot(float2(wx, wz), row.Normal);
                    float jitter = (float(pcg(instSeed + 7577u)) / 4294967295.0 - 0.5) * row.Width;
                    float move = round(across / row.Spacing) * row.Spacing + jitter - across;
                    wx += row.Normal.x * move;
                    wz += row.Normal.y * move;
                    rngX += row.Normal.x * move / ts;
                    rngY += row.Normal.y * move / ts;
                }
            }

            // The candidate's rank in the distance thinning (below): its index in the cell's list, jittered. Where
            // every kind the variant draws thins, the share its spot keeps on ground facing the view (the most it can
            // keep) is known before any noise or texture is read.
            float rank = (float(instanceIdx) + float(pcg(instSeed + 4243u)) / 4294967295.0) / float(gs_entryCount[ci]);
            if (gs_entryThins[ci] != 0)
            {
                float2 flat = float2(wx, wz) - camPos.xz;
                float flatSq = dot(flat, flat);
                if (rank >= saturate(ThinFacing(1.0 / invMaxWeight, slot, flatSq)) * EndKeep(slot, sqrt(flatSq))) continue;
            }

            // Terrain UV
            float2 texelUV = float2(
                (wx - TerrainOrigin.x) / TerrainSize.x,
                (wz - TerrainOrigin.y) / TerrainSize.y
            );
            if (texelUV.x < 0 || texelUV.x > 1 || texelUV.y < 0 || texelUV.y > 1) continue;

            // Weight here: the decorator's coverage bilinear between the 3x3 texel centres (grid 0..2 = the centres of
            // cell offsets -1..1), looked up a little off the instance (DecoEdgeWarp, also in the ground tint) so a
            // patch edge wobbles; times the variant's clumps here; cubed. Kept with probability weight / the cell's
            // highest weight, which (with the first half above) makes the density weight-cubed x Density everywhere,
            // down to a ragged, thinning edge.
            float2 localXZ = float2(wx - TerrainOrigin.x, wz - TerrainOrigin.y);
            // On a decorated surface (decorators on materials): what the surface grows, as densely as it says, and
            // nothing of the terrain's own cover under it
            float surfaceY = 0;
            uint surface = gs_surfMask != 0 ? SurfaceAt(float2(wx, wz), surfaceY) : 0u;
            float w = evenCover;
            if (surface != 0)
                w = ((surface >> 8) - 1 == coverGroup) ? float(surface & 0xFFu) / 255.0 : 0.0;
            else if (w < 0)
            {
                float2 offset = evenCover < -1.5 ? DecoEdgeWarp(localXZ) / ts : 0.0.xx;
                float2 g = clamp(float2(rngX, rngY) + offset + 0.5, 0.0, 2.0);
                uint2 g0 = min(uint2(g), uint2(1, 1));
                float2 gf = g - float2(g0);
                uint gi = g0.y * 3 + g0.x;
                w = lerp(lerp(gs_cov[coverGroup][gi], gs_cov[coverGroup][gi + 1], gf.x),
                         lerp(gs_cov[coverGroup][gi + 3], gs_cov[coverGroup][gi + 4], gf.x), gf.y);
            }
            if (slot.ClusterScale > 0 && slot.ClusterAmount > 0)
                w *= lerp(1.0, DecoClusterMask(float2(localXZ.x, TerrainSize.y - localXZ.y), slot.ClusterScale, slot.Seed), saturate(slot.ClusterAmount));
            float weight = w * w * w;
            if (float(pcg(instSeed + 6211u)) / 4294967295.0 >= weight * invMaxWeight) continue;

            // Nothing grows where a hole opens the terrain (the edge the terrain is cut at)
            if (surface == 0 && TerrainHoleAt(HoleTexIdx, ClampSampler, localXZ, TerrainSize)) continue;

            // ── Heightmap sample (or the surface's height) ──
            float h = TerrainHeight01AtSample(pages, texelUV * (float)pages.Cells);
            float3 instancePos = float3(wx, surface != 0 ? surfaceY : TerrainOrigin.z + h * MaxHeight, wz);

            // Distance cull (squared — avoids sqrt for rejected instances)
            float3 toCam = instancePos - camPos;
            float camDistSq = dot(toCam, toCam);
            if (camDistSq >= range * range) continue;
            float camDist = sqrt(camDistSq);
            float instanceSeedVal = float(pcg(instSeed + 991u)) / 4294967295.0;

            // How this instance is drawn: the first of the variant's distance bands it is inside. Each instance
            // switches at its own point within ±15% of a band's end, so a hand-over has no ring; the last band
            // ends at the variant's range (the thinning below).
            uint mode = slot.Mode;
            if (bandCount > 0)
            {
                float switchAt = 0.85 + 0.3 * frac(instanceSeedVal * 13.37);
                mode = BandMode(slot, bandCount - 1);
                for (uint band = 0; band + 1 < bandCount; band++)
                {
                    if (camDist < BandEnd(slot, band) * switchAt)
                    {
                        mode = BandMode(slot, band);
                        break;
                    }
                }
            }

            // Thinning. Procedural plants (blades, flowers, spikes) are drawn in full until they would crowd the
            // view: past THIN_PLANTS_PER_SR of a variant's plants per steradian (the cell's density times the solid
            // angle a square metre of ground fills, which falls with the square of the distance and with how flat
            // the view meets the ground) the share kept falls to that, and the survivors grow to cover for the ones
            // dropped (grass_blades.fx, grass_plants.fx: di.Kept). The meadow keeps its coverage and colour while
            // its plants get fewer and bigger, so nothing has to switch to a card (Cook et al. 2007, "Stochastic
            // Simplification of Aggregate Detail"). Every variant also thins out over the last 30% of its range
            // (density falls linearly to nothing, into the sward). Each plant has a rank: it is there while the
            // share kept is above it and shrinks away over the last quarter of the share before it leaves, so no
            // plant pops and no two leave at the same distance. (Until 2026-10-23 grass switched to cross cards at
            // 15 m and flowers at 20 m: the cards read as different plants. Instances dropped out at random in the
            // last 30%, popping, and all survivors shrank in the last 8%.)
            bool thins = ThinningMode(mode);
            float thinFacing = thins ? ThinFacing(1.0 / invMaxWeight, slot, camDistSq) : 1.0;   // ground facing the view
            float endKeep = EndKeep(slot, camDist);
            if (rank >= saturate(thinFacing) * endKeep) continue;      // before the normal: ground at an angle keeps less

            // ── Terrain normal: the four samples' round the plant, bilinear (gs_h above) ──
            float2 sc = texelUV * (float)pages.Cells;
            int2 sAt = int2(floor(sc));
            float2 sf = sc - float2(sAt);
            float2 nxz = 0;
            [unroll] for (uint nk = 0; nk < 4; nk++)
            {
                int2 o = int2(nk & 1, nk >> 1);
                int2 g = clamp(sAt + o - hBase, 1, hSide - 2);
                float hL = gs_h[g.y * hSide + g.x - 1], hR = gs_h[g.y * hSide + g.x + 1];
                float hD = gs_h[(g.y - 1) * hSide + g.x], hU = gs_h[(g.y + 1) * hSide + g.x];
                float3 sn = normalize(float3((hL - hR) * normalScale, 1.0, (hD - hU) * normalScale));
                nxz += sn.xz * ((o.x ? sf.x : 1.0 - sf.x) * (o.y ? sf.y : 1.0 - sf.y));
            }            float ny = sqrt(max(0.0, 1.0 - nxz.x * nxz.x - nxz.y * nxz.y));
            float3 terrainNormal = normalize(float3(nxz.x, ny, nxz.y));
            if (surface != 0) terrainNormal = float3(0, 1, 0);      // the map keeps no normal: upright on a surface

            float thin = thins ? saturate(thinFacing * max(abs(dot(toCam, terrainNormal)) / camDist, THIN_MIN_COS)) : 1.0;
            float keep = thin * endKeep;
            if (rank >= keep) continue;
            float fadeFactor = smoothstep(0.0, 1.0, (keep - rank) / (0.25 * keep));

            // ── LOD selection ──
            uint lod = 0;
            // DIAGNOSTIC: skip LOD culling to test if all 8 slots render
            //uint maxLod = min(slot.LODCount, 8u);
            //for (uint il = 0; il < maxLod; il++)
            //{
            //    if (camDist > lodTbl[slot.LODTableOffset + il].MaxDistance)
            //        lod = il + 1;
            //}
            //if (lod >= slot.LODCount) continue;

            // ── Per-instance scale & rotation ──
            uint scaleSeed = pcg(instSeed + 337u);
            float densityBias = lerp(0.3, 1.0, weight);       // thin grass at a patch edge is short grass too
            float randH = float(scaleSeed) / 4294967295.0;
            float randW = float(pcg(scaleSeed + 779u)) / 4294967295.0;
            float scaleH = lerp(slot.MinH, slot.MaxH, randH * densityBias);
            float scaleW = lerp(slot.MinW, slot.MaxW, randW * densityBias);

            // Patch-scale height variation, independent of density (lush hollows vs. short grazed patches).
            // Density already couples to height via densityBias (clump fringes stay short).
            if (slot.HeightNoiseScale > 0 && slot.HeightNoiseAmount > 0)
                scaleH *= DecoHeightFactor(texelUV * TerrainSize, slot.HeightNoiseScale, saturate(slot.HeightNoiseAmount), slot.Seed);

            // A plant the thinning is about to drop shrinks away instead of popping
            scaleH *= fadeFactor;
            scaleW *= fadeFactor;

            // What the ground here does to the plant's colour: the layers' plant tints (dry grass yellows what grows
            // on it), then the shape of the land as the terrain's own colour takes it (ground_shape.hlsli), so the
            // pattern of the bare ground past the decoration radius runs on through the sward
            float3 groundTint = 1.0.xxx;
            if (surface == 0)       // (a plant on a surface takes nothing from the terrain's paint or shape under it)
            {
                if (SplatLayerCount > 0 && LayerPlantTintIdx != 0)
                    groundTint = LayerPlantTint(texelUV);
                float shape;    // as the paint's page bake left it, the same the ground under the plant reads
                if (!PaintShape(LoadPaint(pages), texelUV, ClampSampler, shape))
                    shape = GroundShape(pages, pages.Origin.xz + texelUV * pages.Size, ClampSampler);
                groundTint *= GroundShapeTint(shape, smoothstep(0.7, 0.9, terrainNormal.y));
            }
            groundTint *= SwardGrain(localXZ);       // the sward's grain, as the ground under it from afar

            float instanceRot = float(pcg(instSeed + 731u)) / 4294967295.0 * 6.2831853;

            // ── Append to output ──
            DecoInstance di;
            di.Position = instancePos;
            di.Rotation = instanceRot;
            di.TerrainNormal = terrainNormal;
            di.FadeFactor = fadeFactor;
            di.Scale = float2(scaleW, scaleH);
            di.GroundTint = PackGroundTint(groundTint);
            di.Kept = thin;
            di.SlotIdx = slotIdx;
            di.LOD = lod;
            di.InstanceSeed = instanceSeedVal;
            di.Mode = mode;

            // Winter (PlantWinterAt): what the snow is deeper than is gone, what is taller stands that much out of it,
            // withered and frosted as its place's cold has it (ground_shape.hlsli WinterColour, by each plant shader).
            // Flowers die back: most are gone once withered, the rest stand as dead stalks. Not the meshes: stones and
            // bushes stand out of the snow as they are
            if (mode != MODE_MESH)
            {
                PlantWinter winter = PlantWinterAt(instancePos, frac(instanceSeedVal * 7.31));
                di.Scale.y -= winter.Depth;
                if (di.Scale.y < 0.03) continue;
                if ((mode == MODE_FLOWERS || mode == MODE_SPIKES) && frac(instanceSeedVal * 3.77) < winter.Wither * 0.85) continue;
                di.GroundTint = PackGroundTint(groundTint, winter.Wither, winter.Frost, frac(instanceSeedVal * 11.9));
            }

            if (mode == MODE_MESH)
            {
                // Mesh instances → separate buffer, counter at offset 4
                uint outIdx;
                instCounter.InterlockedAdd(4, 1, outIdx);
                if (outIdx >= maxInst) continue;
                RWStructuredBuffer<DecoInstance> meshBuffer = ResourceDescriptorHeap[MeshDecoInstanceUAVIdx];
                meshBuffer[outIdx] = di;
            }
            else if (mode >= MODE_BLADES)
            {
                // Procedural (grass_blades.fx: blade clumps; grass_plants.fx: flowers, spikes, ferns, grain) → own
                // buffer, counter at offset 8
                uint bladeIdx;
                instCounter.InterlockedAdd(8, 1, bladeIdx);
                if (bladeIdx >= MaxBladeInstances) continue;
                RWStructuredBuffer<DecoInstance> bladeBuffer = ResourceDescriptorHeap[BladeInstanceUAVIdx];
                bladeBuffer[bladeIdx] = di;
            }
            else
            {
                // Billboard/Cross → main buffer, counter at offset 0
                uint outIdx;
                instCounter.InterlockedAdd(0, 1, outIdx);
                if (outIdx >= maxInst) continue;
                outBuffer[outIdx] = di;
            }
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Stage 3: CS_BuildDrawArgs
//
// Single-thread: reads instance counter, writes DispatchMesh indirect args.
// ═══════════════════════════════════════════════════════════════════════════

[numthreads(1, 1, 1)]
void CS_BuildDrawArgs(uint3 dtid : SV_DispatchThreadID)
{
    RWByteAddressBuffer instCounter = ResourceDescriptorHeap[InstanceCounterUAVIdx];
    uint instanceCount = instCounter.Load(0);
    instanceCount = min(instanceCount, MaxInstances);

    // Write DispatchMesh indirect args: (groupsX, groupsY, groupsZ)
    // Each MS group handles up to 16 instances (128 threads / 8 verts per instance)
    uint groupsX = (instanceCount + 15) / 16;

    RWByteAddressBuffer argsBuffer = ResourceDescriptorHeap[DispatchArgsUAVIdx];
    argsBuffer.Store(0, groupsX);
    argsBuffer.Store(4, 1u);
    argsBuffer.Store(8, 1u);
    // Store mesh instance count at offset 12 for CS_BinMeshInstances
    uint meshCount = instCounter.Load(4);
    meshCount = min(meshCount, MaxInstances);
    argsBuffer.Store(12, meshCount);

    // Blade clumps: DispatchMesh args at offset 16. Every AS group launches BLADE_CLUMPS_PER_AS clumps, so the
    // last group's tail is padded with empty instances (zero scale), which the MS skips.
    uint bladeCount = min(instCounter.Load(8), MaxBladeInstances);
    uint bladeGroups = (bladeCount + BLADE_CLUMPS_PER_AS - 1) / BLADE_CLUMPS_PER_AS;
    argsBuffer.Store(16, bladeGroups);
    argsBuffer.Store(20, 1u);
    argsBuffer.Store(24, 1u);
    RWStructuredBuffer<DecoInstance> blades = ResourceDescriptorHeap[BladeInstanceUAVIdx];
    for (uint pad = bladeCount; pad < bladeGroups * BLADE_CLUMPS_PER_AS; pad++)
        blades[pad] = (DecoInstance)0;
}

// ═══════════════════════════════════════════════════════════════════════════
// CS_BladeColors
//
// One group per decorator variant: the colours its procedural stand-ins (grass_blades.fx) take, from its card
// texture. COLORS_PER_VARIANT float4 (rgb, coverage):
//   0..3  alpha-weighted mean of all texels in BLADE_COLOR_BANDS height bands, root → tip (grass blades)
//   4     foliage: the green-dominant texels (stems and leaves of flowers)
//   5     bloom: the other texels, weighted by brightness² so dark stems and shading barely count
// Read at full resolution on a 128 x 128 grid: the transparent texels of the cards are near-black, so any mip
// would darken the means. Runs when the variants change.
// ═══════════════════════════════════════════════════════════════════════════

groupshared float4 gs_colorSum[COLORS_PER_VARIANT][64];   // (rgb x weight, weight)
groupshared float  gs_coverage[COLORS_PER_VARIANT][64];

[numthreads(64, 1, 1)]
void CS_BladeColors(uint3 gid : SV_GroupID, uint gtid : SV_GroupIndex)
{
    StructuredBuffer<DecoratorSlot> slots = ResourceDescriptorHeap[DecoratorSlotsIdx];
    DecoratorSlot slot = slots[gid.x];

    float4 sums[COLORS_PER_VARIANT];
    float coverage[COLORS_PER_VARIANT];
    [unroll] for (uint b = 0; b < COLORS_PER_VARIANT; b++) { sums[b] = 0; coverage[b] = 0; }

    if (slot.Mode != MODE_MESH && slot.TextureIdx != 0)
    {
        Texture2D tex = ResourceDescriptorHeap[slot.TextureIdx];
        uint w, h, mips;
        tex.GetDimensions(0, w, h, mips);
        for (uint row = gtid; row < 128; row += 64)
        {
            uint y = (row * h + h / 2) / 128;                               // row 0 = top of the card = tips
            uint band = min(BLADE_COLOR_BANDS - 1, (127 - row) * BLADE_COLOR_BANDS / 128);
            for (uint col = 0; col < 128; col++)
            {
                float4 c = tex.Load(int3((col * w + w / 2) / 128, y, 0));
                [unroll] for (uint b2 = 0; b2 < BLADE_COLOR_BANDS; b2++)
                {
                    if (b2 == band)
                    {
                        sums[b2] += float4(c.rgb * c.a, c.a);
                        coverage[b2] += c.a;
                    }
                }

                float brightest = max(c.r, max(c.g, c.b));
                if (c.g > max(c.r, c.b) * 1.05)
                {
                    // By how green it is: an off-white floret's shaded texels are a shade greener than grey too
                    // (yarrow's 0.36, 0.38, 0.28), and counted in full they made its stems near white
                    float wGreen = c.a * (c.g - max(c.r, c.b)) / max(c.g, 1e-4);
                    sums[4] += float4(c.rgb * wGreen, wGreen);
                    coverage[4] += c.a;
                }
                else
                {
                    float wBloom = c.a * brightest * brightest;
                    sums[5] += float4(c.rgb * wBloom, wBloom);
                    coverage[5] += c.a;
                }
            }
        }
    }

    [unroll] for (uint b3 = 0; b3 < COLORS_PER_VARIANT; b3++)
    {
        gs_colorSum[b3][gtid] = sums[b3];
        gs_coverage[b3][gtid] = coverage[b3];
    }
    GroupMemoryBarrierWithGroupSync();

    if (gtid < COLORS_PER_VARIANT)
    {
        float4 s = 0;
        float cover = 0;
        for (uint t = 0; t < 64; t++)
        {
            s += gs_colorSum[gtid][t];
            cover += gs_coverage[gtid][t];
        }
        float samples = 128.0 * 128.0 / (gtid < BLADE_COLOR_BANDS ? BLADE_COLOR_BANDS : 1);
        RWStructuredBuffer<float4> colors = ResourceDescriptorHeap[BladeColorsUAVIdx];
        colors[gid.x * COLORS_PER_VARIANT + gtid] = float4(s.a > 0 ? s.rgb / s.a : 0.0.xxx, cover / samples);
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// CS_DecoratorTints
//
// One thread per decorator: the colour the ground under it takes (gputerrain.fx), as its plants look from afar —
// each card variant's mean colour (CS_BladeColors' height bands, as the card PS shades it: x 0.8 average
// brightness x HealthyColor), weighted by the opaque area it puts on a square metre (one control cell) of fully
// covered ground: 64 x Density x DecorationDensity instances times the leaf area of one. A card is two quads of mean
// W x H x the texture's coverage; a fern (Ferns band) FERN_FRONDS fronds of its length (instance height) and the
// atlas frond's width, x the frond's coverage, seen from above. Mesh variants do not count.
// Two float4 per decorator:
//   [2g]     rgb = colour, a = the weight of its unclumped variants (gputerrain.fx saturates the sum)
//   [2g + 1] the clumps of its heaviest strongly clumped variant (ClusterAmount > 0.5): scale, seed x 2 + amount,
//            its range, weight. The terrain evaluates the same clump field (DecoClusterMask) as the spawn, so from
//            afar the ground shows the patches the plants grow in instead of an even wash, and takes over exactly as
//            the spawn thins the instances out (the last 30% of the range): no visible band where the plants end.
//            Weakly clumped variants (grass, 0.3..0.45) count as even.
// Runs after CS_BladeColors, when the variants change. (Until 2026-10-15 the colour was also halved, for vegetation
// then lit at 0.4x by a 1.14-for-pi in light_directional_cs.hlsl; with that fixed, the ground past the cards
// rendered half as bright as the cards before it. The fern area was first taken as two cards: ~5x too little.)
// ═══════════════════════════════════════════════════════════════════════════

// = grass_plants.fx: fronds per fern, the atlas frond's half-width (u) and its squeeze. Mean frond area: lengths
// lerp(1.1, 0.55, young) x the height, squared and averaged = 0.706 x H^2; seen from above at ~0.8 of it.
#define FERN_FRONDS_TINT 10.0
#define FERN_FROND_HALF_U 0.245
#define FERN_FROND_WIDTH 0.85

[numthreads(64, 1, 1)]
void CS_DecoratorTints(uint3 dtid : SV_DispatchThreadID)
{
    StructuredBuffer<DecoratorGroup> groups = ResourceDescriptorHeap[DecoratorGroupsIdx];
    StructuredBuffer<DecoratorSlot> slots = ResourceDescriptorHeap[DecoratorSlotsIdx];
    RWStructuredBuffer<float4> colors = ResourceDescriptorHeap[BladeColorsUAVIdx];
    RWStructuredBuffer<float4> tints = ResourceDescriptorHeap[DecoratorTintsUAVIdx];

    uint groupCount, stride;
    groups.GetDimensions(groupCount, stride);
    if (dtid.x >= groupCount) return;

    DecoratorGroup g = groups[dtid.x];
    float3 colorSum = 0;
    float weightSum = 0;
    float evenWeight = 0;
    float4 clumps = 0;          // scale, seed x 2 + amount, range, weight of the heaviest strongly clumped variant
    for (uint v = 0; v < g.VariantCount; v++)
    {
        uint slotIdx = g.VariantOffset + v;
        DecoratorSlot slot = slots[slotIdx];
        if (slot.Mode == MODE_MESH || slot.TextureIdx == 0) continue;

        float3 bandColor = 0;
        float coverage = 0;
        [unroll] for (uint b = 0; b < BLADE_COLOR_BANDS; b++)
        {
            float4 c = colors[slotIdx * COLORS_PER_VARIANT + b];
            bandColor += c.rgb * c.a;
            coverage += c.a;
        }
        if (coverage <= 0) continue;
        float3 cardColor = bandColor / coverage * 0.8 * slot.HealthyColor;
        coverage /= BLADE_COLOR_BANDS;      // the texture's opaque share

        float meanH = 0.5 * (slot.MinH + slot.MaxH);
        float area = 2.0 * 0.5 * (slot.MinW + slot.MaxW) * meanH * coverage;
        if (slot.Mode == MODE_FERNS || BandMode(slot, 0) == MODE_FERNS)
        {
            // A fern crown shades itself (fronds over fronds, darker towards the crown in grass_plants.fx): as flat
            // ground at the cards' 0.8 its patches were brighter and greener than the ferns up close
            cardColor *= 0.6;
            float frondWidth = 2.0 * FERN_FROND_HALF_U / 0.98 * FERN_FROND_WIDTH;     // x the frond's length
            float frondCoverage = saturate(coverage / (2.0 * FERN_FROND_HALF_U * 0.98));
            area = FERN_FRONDS_TINT * 0.706 * meanH * meanH * frondWidth * frondCoverage * 0.8;
        }
        float weight = 64.0 * slot.Density * DecorationDensity * area;
        colorSum += cardColor * weight;
        weightSum += weight;
        if (slot.ClusterScale > 0 && slot.ClusterAmount > 0.5)
        {
            if (weight > clumps.w)
            {
                evenWeight += clumps.w;     // a lighter clumped variant counts as even
                clumps = float4(slot.ClusterScale, float(slot.Seed) * 2.0 + saturate(slot.ClusterAmount), VariantRange(slot), weight);
            }
            else
                evenWeight += weight;
        }
        else
            evenWeight += weight;
    }
    tints[dtid.x * 2] = float4(weightSum > 0 ? colorSum / weightSum : 0.0.xxx, evenWeight);
    tints[dtid.x * 2 + 1] = clumps;
}

// ═══════════════════════════════════════════════════════════════════════════
// Stage 4: CS_BinMeshInstances
//
// Groups mesh-mode instances by meshPartId, writes sorted instances and
// builds per-mesh-type DrawInstanced indirect args for BindlessCommandSignature.
//
// Input:  unsorted MeshDecoInstance buffer + mesh instance count
// Output: SortedMeshInstance buffer + BindlessDrawCommand args buffer + draw count
//
// BindlessCommandSignature command layout (72 bytes):
//   [0..55]  14 uint root constants (slots 2-15 of push constants)
//   [56..71] DrawInstancedArguments { VertexCount, InstanceCount, StartVertex, StartInstance }
//
// Push constants (reuses same register b3):
//   MeshDecoInstanceUAVIdx (11) = unsorted mesh instance (UAV in spawn, SRV in binning)
//   Binning-specific slots set per-dispatch from C#:
//     DispatchArgsUAVIdx (10)    = reused: read mesh count from offset 12
//     SortedMeshInstanceUAVIdx   = UAV for sorted output
//     MeshDrawArgsUAVIdx         = UAV for bindless draw commands
//     MeshDrawCountUAVIdx        = UAV for draw count (1 uint)
// ═══════════════════════════════════════════════════════════════════════════

// Binning push constant slots (12-19) are named fields in cbuffer PushConstants above.

#define MAX_MESH_TYPES 32

groupshared uint gs_typeCounts[MAX_MESH_TYPES];
groupshared uint gs_typePartId[MAX_MESH_TYPES];
groupshared uint gs_typeBaseOffset[MAX_MESH_TYPES];
groupshared uint gs_numTypes;
groupshared uint gs_meshCount;

[numthreads(64, 1, 1)]
void CS_BinMeshInstances(uint gtid : SV_GroupThreadID)
{
    StructuredBuffer<DecoratorSlot> slots = ResourceDescriptorHeap[DecoratorSlotsIdx];
    StructuredBuffer<LODEntry> lodTbl = ResourceDescriptorHeap[LODTableIdx];
    StructuredBuffer<MeshPartEntry> meshReg = ResourceDescriptorHeap[MeshRegistryIdx];

    // Read mesh instance count from argsBuffer offset 12 (written by CS_BuildDrawArgs)
    RWByteAddressBuffer argsBuffer = ResourceDescriptorHeap[DispatchArgsUAVIdx];
    if (gtid == 0)
    {
        gs_meshCount = argsBuffer.Load(12);
        gs_numTypes = 0;
        for (uint i = 0; i < MAX_MESH_TYPES; i++)
        {
            gs_typeCounts[i] = 0;
            gs_typePartId[i] = 0xFFFFFFFF;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    uint meshCount = gs_meshCount;
    if (meshCount == 0) return;

    StructuredBuffer<DecoInstance> meshInstances = ResourceDescriptorHeap[MeshDecoInstanceUAVIdx];

    // Pass 1: Count instances per meshPartId
    // (single workgroup iterates all instances — fine for terrain decorator counts)
    for (uint i = gtid; i < meshCount; i += 64)
    {
        DecoInstance di = meshInstances[i];
        DecoratorSlot slot = slots[di.SlotIdx];
        LODEntry lod = lodTbl[slot.LODTableOffset + di.LOD];
        uint partId = lod.MeshPartId;

        // Find or register this meshPartId
        uint typeIdx = 0xFFFFFFFF;
        for (uint t = 0; t < MAX_MESH_TYPES; t++)
        {
            uint expected = 0xFFFFFFFF;
            // Try to claim this slot for our partId
            InterlockedCompareExchange(gs_typePartId[t], expected, partId, expected);
            if (expected == 0xFFFFFFFF || expected == partId)
            {
                // We either claimed it or it was already ours
                if (gs_typePartId[t] == partId)
                {
                    typeIdx = t;
                    break;
                }
            }
        }

        if (typeIdx < MAX_MESH_TYPES)
        {
            uint dummy;
            InterlockedAdd(gs_typeCounts[typeIdx], 1, dummy);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Count how many unique types and compute prefix sum (single thread)
    if (gtid == 0)
    {
        uint numTypes = 0;
        uint offset = 0;
        for (uint t = 0; t < MAX_MESH_TYPES; t++)
        {
            if (gs_typePartId[t] == 0xFFFFFFFF) continue;
            gs_typeBaseOffset[t] = offset;
            offset += gs_typeCounts[t];
            gs_typeCounts[t] = 0; // reset for pass 2 scatter
            numTypes++;
        }
        gs_numTypes = numTypes;
    }
    GroupMemoryBarrierWithGroupSync();

    // Pass 2: Scatter instances into sorted buffer
    RWStructuredBuffer<DecoInstance> sortedBuffer = ResourceDescriptorHeap[SortedMeshInstanceUAVIdx];

    for (uint j = gtid; j < meshCount; j += 64)
    {
        DecoInstance di = meshInstances[j];
        DecoratorSlot slot = slots[di.SlotIdx];
        LODEntry lod = lodTbl[slot.LODTableOffset + di.LOD];
        uint partId = lod.MeshPartId;

        // Find type index
        uint typeIdx = 0;
        for (uint t = 0; t < MAX_MESH_TYPES; t++)
        {
            if (gs_typePartId[t] == partId) { typeIdx = t; break; }
        }

        uint localOffset;
        InterlockedAdd(gs_typeCounts[typeIdx], 1, localOffset);
        sortedBuffer[gs_typeBaseOffset[typeIdx] + localOffset] = di;
    }
    GroupMemoryBarrierWithGroupSync();

    // Pass 3: Build per-type BindlessDrawCommand indirect args (single thread)
    // BindlessCommandSignature: 14 root constants (56 bytes) + DrawInstancedArgs (16 bytes) = 72 bytes
    if (gtid == 0)
    {
        RWByteAddressBuffer drawArgsBuffer = ResourceDescriptorHeap[MeshDrawArgsUAVIdx];
        RWByteAddressBuffer drawCountBuffer = ResourceDescriptorHeap[MeshDrawCountUAVIdx];

        uint drawIdx = 0;
        for (uint t = 0; t < MAX_MESH_TYPES; t++)
        {
            if (gs_typePartId[t] == 0xFFFFFFFF) continue;

            uint partId = gs_typePartId[t];
            MeshPartEntry part = meshReg[partId];
            uint baseOffset = gs_typeBaseOffset[t];
            uint instanceCount = gs_typeCounts[t];

            // Write 14 root constants (slots 2-15 of push constants)
            // These map to grass_mesh.fx push constant layout
            uint cmdOffset = drawIdx * 72;
            drawArgsBuffer.Store(cmdOffset + 0,  partId);                // slot 2: MeshPartId
            drawArgsBuffer.Store(cmdOffset + 4,  baseOffset);           // slot 3: InstanceBaseOffset
            drawArgsBuffer.Store(cmdOffset + 8,  DrawSortedSRVIdx);     // slot 4: SortedInstancesIdx
            drawArgsBuffer.Store(cmdOffset + 12, DrawSlotsSRVIdx);      // slot 5: DecoratorSlotsIdx
            drawArgsBuffer.Store(cmdOffset + 16, DrawLODSRVIdx);        // slot 6: LODTableIdx
            drawArgsBuffer.Store(cmdOffset + 20, DrawMeshRegSRVIdx);    // slot 7: MeshRegistryIdx
            drawArgsBuffer.Store(cmdOffset + 24, 0u);                   // slot 8
            drawArgsBuffer.Store(cmdOffset + 28, 0u);                   // slot 9
            drawArgsBuffer.Store(cmdOffset + 32, 0u);                   // slot 10
            drawArgsBuffer.Store(cmdOffset + 36, 0u);                   // slot 11
            drawArgsBuffer.Store(cmdOffset + 40, 0u);                   // slot 12
            drawArgsBuffer.Store(cmdOffset + 44, 0u);                   // slot 13
            drawArgsBuffer.Store(cmdOffset + 48, DrawMaterialsSRVIdx);  // slot 14: MaterialsIdx
            drawArgsBuffer.Store(cmdOffset + 52, 0u);                   // slot 15

            // DrawInstancedArguments: { VertexCount, InstanceCount, StartVertex, StartInstance }
            drawArgsBuffer.Store(cmdOffset + 56, part.VertexCount);  // VertexCountPerInstance (= numIndices)
            drawArgsBuffer.Store(cmdOffset + 60, instanceCount);     // InstanceCount
            drawArgsBuffer.Store(cmdOffset + 64, 0u);                // StartVertexLocation
            drawArgsBuffer.Store(cmdOffset + 68, 0u);                // StartInstanceLocation

            drawIdx++;
        }
        drawCountBuffer.Store(0, drawIdx);
    }
}
