// The far forest's cull (Graphics/FarForest.cs), as the grass's spawn picks its plants each frame: by cell first, then
// the trees of the cells left. One far forest holds every owner's trees, so this runs once per view for all of them.
//   CSResetCamera      a thread per kind: its camera draw command with no instances yet (at FarKind.Command: the
//                      commands stand run after run, FarForest.Sync); thread 0: no cells yet
//   CSCullCells        a thread per cell: on the far side of its nearest hand-over (FarCell.Profile, one share for the
//                      whole cell), its box in view and not behind last frame's depth (Hi-Z, as grass_compute.hlsl
//                      IsCellOccluded): onto the cell list, which is the indirect dispatch of CSCullTrees (a group per cell)
//   CSCullTrees        a group per listed cell, its threads over its trees: on the far side of its own kind's hand-over,
//                      in view and at least MinPixels across, a tree goes on its kind's visible list; the command's
//                      instance count is the list's length
//   CSResetShadow      as CSResetCamera, for the shadow commands and the shadow cell list
//   CSCullShadowCells  a thread per cell that casts (the far side past half way, common.fx FarTierCasts): the cascades
//                      its box touches and can darken something the camera sees through (ShadesReceivers) as a
//                      mask, onto the shadow cell list
//   CSCullShadowTrees  a group per listed cell: for a tree past half way through its own kind's band, an entry
//                      (far_forest.hlsli) for every cascade of the mask the tree touches and shades a receiver in;
//                      past the first cascade only trees covering ShadowMinCasterTexels texels (as InstanceBatch's
//                      shadow culling, CoversShadowTexels). The camera's thinning applies.
//   CSClampShadow      a thread per kind: a list that ran over its room draws only what it holds
// A draw command is far_forest.hlsli's FAR_COMMAND_UINTS (an indexed draw of the kind's part); a dispatch is 3 uints.

#pragma kernel CSResetCamera
#pragma kernel CSCullCells
#pragma kernel CSCullTrees
#pragma kernel CSResetShadow
#pragma kernel CSCullShadowCells
#pragma kernel CSCullShadowTrees
#pragma kernel CSClampShadow

cbuffer PushConstants : register(b3)
{
    uint TreesIdx;              // StructuredBuffer<FarTree>, by cell
    uint TreeCount;
    uint KindsIdx;              // StructuredBuffer<FarKind>
    uint KindCount;
    uint VisibleUAVIdx;         // RWStructuredBuffer<uint>: the camera's lists, a tree index each
    uint ArgsUAVIdx;            // RWByteAddressBuffer: the camera's draw commands, a kind each
    uint ShadowUAVIdx;          // RWStructuredBuffer<uint>: the shadow lists, (cascade << 28 | tree) each
    uint ShadowArgsUAVIdx;      // RWByteAddressBuffer: the shadow draw commands
    uint CascadeIdx;            // StructuredBuffer<CascadeData> (DirectionalLight.CurrentCascadeSrvIndex)
    uint CascadeCount;
    uint CellsIdx;              // StructuredBuffer<FarCell>
    uint CellCount;
    uint CellListUAVIdx;        // RWStructuredBuffer<uint>: the camera's cells left (cell index)
    uint CellArgsUAVIdx;        // RWByteAddressBuffer: CSCullTrees' dispatch (groups, 1, 1)
    uint ShadowCellListUAVIdx;  // RWStructuredBuffer<uint>: the shadow cells left (cell | cascade mask << 24)
    uint ShadowCellArgsUAVIdx;  // RWByteAddressBuffer: CSCullShadowTrees' dispatch
    uint ProfilesIdx;           // StructuredBuffer<float2>: the far tier profiles' (from, band) (Graphics.FarTier.ProfilesSrv)
    float MinPixels;            // a tree's radius on screen below this is not drawn
    float ThinPixels;           // a crown narrower on screen than this is thinned (far_forest.hlsli); 0 = never
    float MaxGrow;              // how far a kept tree may grow
    uint ReceiversUAVIdx;       // RWStructuredBuffer<uint>: the sun's receiver tiles (shadow_receivers.hlsli,
                                // DirectionalLight.CurrentShadowReceiversUav); 0 = no test. The cascades' kernels only
};

// The view's (a compute shader's constant buffer is one per frame: anything that differs per dispatch is a push constant)
cbuffer FarForestView : register(b4)
{
    row_major float4x4 ViewProjection;
    row_major float4x4 OcclusionProjection;   // last frame's, which the Hi-Z pyramid was drawn with
    float3 CamPos;
    float ClipSlackX;           // clip units a metre of radius can reach across, at a view depth of one metre (P11 + 1)
    float ClipSlackY;
    float PixelsPerMetre;       // pixels a metre spans at a distance of one metre
    float MinCasterClip;        // clip units a caster must span in the cascades after the first
    uint HiZTexture;            // the camera's Hi-Z pyramid (linear depth, farthest of 2x2); 0 = none
    float2 HiZSize;
    uint HiZMipCount;
    float LodFactor;            // LODScale x sqrt(FoVFactor): x FarKind.HandTerm x a tree's scale = where its impostor takes over
    float SmallPixels;          // a small kind's radius on screen below which its mesh would not be drawn (Mesh.LODCullScreenSize)
};

#include "far_forest.hlsli"
#include "shadow_receivers.hlsli"

// As common.fx CascadeData (240 bytes)
struct CascadeData
{
    float4 Planes[6];
    row_major float4x4 VP;
    row_major float4x4 PrevVP;
    float4 SplitDistances;
};

// The far side's share of a cell for a far tier profile, quantized as common.fx FarTierShows does (0..127)
uint FarShare(float3 cellCentre, uint profile)
{
    StructuredBuffer<float2> profiles = ResourceDescriptorHeap[ProfilesIdx];
    float2 p = profiles[profile];   // (from, band)
    if (p.y <= 0.0)
        return 0u;
    float share = saturate((length(cellCentre - CamPos) - p.x) / p.y);
    return (uint)(share * 127.0 + 0.5);
}

// A tree's cell as common.fx FarTierCellOf gives it: the cell's centre at the tree's own height
float3 TreeCell(FarCell c, FarTree t)
{
    return float3(c.Centre.x, t.Position.y, c.Centre.y);
}

// A cell's centre at the end of its box's height that is farther from the camera: what shows no share from there,
// shows none from anywhere in the cell
float3 CellFarEnd(FarCell c)
{
    float y = abs(c.Min.y - CamPos.y) > abs(c.Max.y - CamPos.y) ? c.Min.y : c.Max.y;
    return float3(c.Centre.x, y, c.Centre.y);
}

// A sphere against the view's sides (clip space), in front of the camera
bool InView(float3 centre, float radius)
{
    float4 clip = mul(float4(centre, 1.0), ViewProjection);
    if (clip.w < -radius) return false;
    if (abs(clip.x) > clip.w + radius * ClipSlackX) return false;
    if (abs(clip.y) > clip.w + radius * ClipSlackY) return false;
    return true;
}

// Behind what last frame drew (grass_compute.hlsl IsCellOccluded): the sphere's nearest depth past the farthest depth
// of the pyramid texels under it
bool Occluded(float3 centre, float radius)
{
    if (HiZTexture == 0u) return false;
    float4 clipCenter = mul(float4(centre, 1.0), OcclusionProjection);
    if (clipCenter.w <= radius) return false;
    float3 ndc = clipCenter.xyz / clipCenter.w;
    float2 uv = ndc.xy * float2(0.5, -0.5) + 0.5;
    if (any(uv < 0.0) || any(uv > 1.0)) return false;

    Texture2D<float> hiZ = ResourceDescriptorHeap[HiZTexture];
    float projScale = abs(OcclusionProjection._m11);
    projScale = projScale < 0.001 ? 1.0 : projScale;
    float screenRadius = (radius * projScale / clipCenter.w) * HiZSize.y * 0.5;
    float mipLevel = min(ceil(log2(max(screenRadius * 2.0, 1.0))), float(HiZMipCount) - 1.0);
    uint mip = (uint)mipLevel;
    float mipW, mipH, levels;
    hiZ.GetDimensions(mip, mipW, mipH, levels);
    float2 mipSize = float2(mipW, mipH);
    int2 baseCoord = int2(uv * mipSize - 0.5);
    int2 maxCoord = int2(mipSize) - 1;
    float d0 = hiZ.Load(int3(clamp(baseCoord, int2(0, 0), maxCoord), mip));
    float d1 = hiZ.Load(int3(clamp(baseCoord + int2(1, 0), int2(0, 0), maxCoord), mip));
    float d2 = hiZ.Load(int3(clamp(baseCoord + int2(0, 1), int2(0, 0), maxCoord), mip));
    float d3 = hiZ.Load(int3(clamp(baseCoord + int2(1, 1), int2(0, 0), maxCoord), mip));
    float farthest = max(max(d0, d1), max(d2, d3));
    return clipCenter.w - radius > farthest;
}

void WriteCommand(RWByteAddressBuffer args, FarKind k, uint baseOffset)
{
    if (k.Command == FAR_NO_COMMAND) return;    // a slot no kind has
    uint at = k.Command * FAR_COMMAND_UINTS * 4u;
    args.Store(at + 0u, k.MeshPartId);
    args.Store(at + 4u, baseOffset);
    args.Store(at + 8u, k.IndexAddressLo);
    args.Store(at + 12u, k.IndexAddressHi);
    args.Store(at + 16u, k.IndexBytes);
    args.Store(at + 20u, 42u);                  // DXGI_FORMAT_R32_UINT
    args.Store(at + 24u, k.IndexCount);
    args.Store(at + 28u, 0u);                   // instances: the cull counts them
    args.Store(at + 32u, k.BaseIndex);
    args.Store(at + 36u, 0u);                   // base vertex: the indices are the mesh's own
    args.Store(at + 40u, 0u);
    args.Store(at + 44u, 0u);
}

void TreeSphere(FarTree t, FarKind k, out float3 centre, out float radius)
{
    float scale = FarTreeScale(t);
    centre = t.Position + float3(0.0, k.CentreY * scale, 0.0);
    radius = k.Radius * scale;
}

uint FarHash(uint v)
{
    v = v * 747796405u + 2891336453u;
    uint w = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return (w >> 22u) ^ w;
}

// Thinned out at this distance (far_forest.hlsli): its crown's width on screen against ThinPixels; which trees stay is
// fixed by where they stand, so nothing flickers. A kept one's growth, else 1
bool Thinned(FarTree t, FarKind k, float distance, out float grow)
{
    grow = 1.0;
    if (ThinPixels <= 0.0) return false;
    float width = 2.0 * k.HalfWidth * FarTreeScale(t) * PixelsPerMetre / distance;
    if (width >= ThinPixels) return false;
    float share = width / ThinPixels;
    share *= share;
    grow = min(rsqrt(max(share, 1e-6)), max(MaxGrow, 1.0));
    uint h = FarHash(asuint(t.Position.x) ^ FarHash(asuint(t.Position.z)));
    return (float)(h & 0xFFFFFFu) * (1.0 / 16777216.0) >= share;
}

// ─── The camera ──────────────────────────────────────────────────────────────

[numthreads(64, 1, 1)]
void CSResetCamera(uint3 id : SV_DispatchThreadID)
{
    if (id.x == 0u)
    {
        RWByteAddressBuffer cellArgs = ResourceDescriptorHeap[CellArgsUAVIdx];
        cellArgs.Store3(0u, uint3(0u, 1u, 1u));
    }
    if (id.x >= KindCount) return;
    StructuredBuffer<FarKind> kinds = ResourceDescriptorHeap[KindsIdx];
    RWByteAddressBuffer args = ResourceDescriptorHeap[ArgsUAVIdx];
    FarKind k = kinds[id.x];
    WriteCommand(args, k, k.VisibleBase);
}

[numthreads(64, 1, 1)]
void CSCullCells(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= CellCount) return;
    StructuredBuffer<FarCell> cells = ResourceDescriptorHeap[CellsIdx];
    FarCell c = cells[id.x];

    // Nearer than the band of its nearest hand-over, its instances draw all of it
    if (c.ByLod == 0u && FarShare(CellFarEnd(c), c.Profile) == 0u) return;

    float3 centre = (c.Min + c.Max) * 0.5;
    float radius = length(c.Max - c.Min) * 0.5 * max(MaxGrow, 1.0);   // its trees may grow (thinning)
    if (!InView(centre, radius) || Occluded(centre, radius)) return;

    RWByteAddressBuffer cellArgs = ResourceDescriptorHeap[CellArgsUAVIdx];
    RWStructuredBuffer<uint> list = ResourceDescriptorHeap[CellListUAVIdx];
    uint slot;
    cellArgs.InterlockedAdd(0u, 1u, slot);
    list[slot] = id.x;
}

[numthreads(64, 1, 1)]
void CSCullTrees(uint3 group : SV_GroupID, uint gi : SV_GroupIndex)
{
    RWStructuredBuffer<uint> list = ResourceDescriptorHeap[CellListUAVIdx];   // read through its UAV (no SRV bound)
    StructuredBuffer<FarCell> cells = ResourceDescriptorHeap[CellsIdx];
    StructuredBuffer<FarTree> trees = ResourceDescriptorHeap[TreesIdx];
    StructuredBuffer<FarKind> kinds = ResourceDescriptorHeap[KindsIdx];
    RWByteAddressBuffer args = ResourceDescriptorHeap[ArgsUAVIdx];
    RWStructuredBuffer<uint> visible = ResourceDescriptorHeap[VisibleUAVIdx];
    FarCell c = cells[list[group.x]];

    for (uint i = gi; i < c.Count; i += 64u)
    {
        uint index = c.First + i;
        FarTree t = trees[index];
        uint kind = FarTreeKind(t);
        FarKind k = kinds[kind];
        float3 centre; float radius;
        TreeSphere(t, k, centre, radius);
        float distance = max(length(centre - CamPos), 1.0);
        uint bits;
        if (k.HandTerm > 0.0)
        {
            // In place of its mesh's last LOD: from just before that LOD would start, by its own distance
            float from = k.HandTerm * FarTreeScale(t) * LodFactor;
            float share = saturate((distance - FAR_LOD_FROM * from) / max((FAR_LOD_FULL - FAR_LOD_FROM) * from, 1.0));
            // and whole by where its mesh's instances end, whatever the view (far_forest.hlsli RingTerm)
            if (k.RingTerm > 0.0)
            {
                float ring = k.RingTerm * FarTreeScale(t);
                share = max(share, saturate((distance - 0.9 * ring) / max(0.1 * ring, 1.0)));
            }
            // A small thing ends where its mesh would: too small on screen (cull_instances.hlsl CullK), dithered out
            // over the last of its way there. A tree or a large rock stays to MinPixels: it is the far land's look.
            if ((k.Impostor & FAR_IMPOSTOR_SMALL) != 0u)
                share = min(share, saturate((radius * PixelsPerMetre / distance - SmallPixels) / max(0.25 * SmallPixels, 0.01)));
            if (share <= 0.0) continue;
            bits = max((uint)(share * 255.0 + 0.5), 1u);
        }
        else
        {
            if (FarShare(TreeCell(c, t), k.Profile) == 0u) continue;   // its own instances still draw it
            float grow;
            if (Thinned(t, k, distance, grow)) continue;
            centre = t.Position + (centre - t.Position) * grow;
            radius *= grow;
            bits = FarGrowBits(grow, 255u);
        }
        if (!InView(centre, radius)) continue;
        if (radius * PixelsPerMetre / distance < MinPixels) continue;

        uint slot;
        args.InterlockedAdd(k.Command * FAR_COMMAND_UINTS * 4u + FAR_COMMAND_INSTANCES, 1u, slot);
        visible[k.VisibleBase + slot] = index | (bits << 24);
    }
}

// ─── The sun's cascades ──────────────────────────────────────────────────────

// Metres past a tree (towards the camera and away) within which its shadow is looked for
#define FAR_SHADOW_REACH 60.0

[numthreads(64, 1, 1)]
void CSResetShadow(uint3 id : SV_DispatchThreadID)
{
    if (id.x == 0u)
    {
        RWByteAddressBuffer cellArgs = ResourceDescriptorHeap[ShadowCellArgsUAVIdx];
        cellArgs.Store3(0u, uint3(0u, 1u, 1u));
    }
    if (id.x >= KindCount) return;
    StructuredBuffer<FarKind> kinds = ResourceDescriptorHeap[KindsIdx];
    RWByteAddressBuffer args = ResourceDescriptorHeap[ShadowArgsUAVIdx];
    FarKind k = kinds[id.x];
    WriteCommand(args, k, k.ShadowBase);
}

// A sphere against a cascade's square (orthographic: its reach in clip units is the same everywhere)
bool InCascade(row_major float4x4 vp, float3 centre, float radius, out float reachX)
{
    float4 clip = mul(float4(centre, 1.0), vp);
    reachX = radius * length(float3(vp._11, vp._21, vp._31));
    float reachY = radius * length(float3(vp._12, vp._22, vp._32));
    return abs(clip.x) <= 1.0 + reachX && abs(clip.y) <= 1.0 + reachY;
}

// Whether a caster can darken anything the camera sees through a cascade (EngineSettings.ShadowReceiverCulling, the
// receiver mask of shadow_receivers.hlsli, read as cull_instances.hlsl ShadesReceivers reads it): under its footprint,
// widened by the shadow filter's reach, some receiver lies farther from the sun than its nearest point. A cascade's
// square bounds a sphere round its slice of the view, several times what the camera sees through it: with the Dwarf
// massif all round the camera (TestWorld, 2026-11-30) most of the rock drawn into the cascades stood beside or
// behind the view and shaded nothing in it.
bool ShadesReceivers(row_major float4x4 vp, uint cascade, float3 centre, float radius)
{
    if (ReceiversUAVIdx == 0u || cascade >= RECEIVER_MAX_CASCADES) return true;
    RWStructuredBuffer<uint> receivers = ResourceDescriptorHeap[ReceiversUAVIdx];
    if (receivers[RECEIVER_MODE] != RECEIVER_MODE_CULL) return true;
    float marginUV = asfloat(receivers[RECEIVER_MARGIN]);

    float4 clip = mul(float4(centre, 1.0), vp);    // orthographic: w = 1
    float casterNear = clip.z - radius * length(float3(vp._13, vp._23, vp._33));
    float2 uv = clip.xy * float2(0.5, -0.5) + 0.5;
    float radiusUV = 0.5 * radius * length(float3(vp._11, vp._21, vp._31)) + marginUV;
    float2 lo = saturate(uv - radiusUV) * RECEIVER_TILES;
    float2 hi = saturate(uv + radiusUV) * RECEIVER_TILES;

    // The pyramid level whose cells are at least as wide as the footprint: it touches at most 2 x 2 of them
    float extent = max(hi.x - lo.x, hi.y - lo.y);
    uint level = min((uint)ceil(log2(max(extent, 1.0))), RECEIVER_LEVELS - 1u);
    uint size = RECEIVER_TILES >> level;
    uint2 a = min((uint2)lo >> level, size - 1u);
    uint2 b = min((uint2)hi >> level, size - 1u);
    uint base = ReceiverLevelBase(cascade, level);
    uint deepest = max(max(receivers[base + a.y * size + a.x], receivers[base + a.y * size + b.x]),
                       max(receivers[base + b.y * size + a.x], receivers[base + b.y * size + b.x]));
    return deepest != 0u && casterNear <= asfloat(deepest);
}

[numthreads(64, 1, 1)]
void CSCullShadowCells(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= CellCount) return;
    StructuredBuffer<FarCell> cells = ResourceDescriptorHeap[CellsIdx];
    FarCell c = cells[id.x];

    // The far side casts from half way through the band (the instances before): the nearest hand-over's for the cell
    if (c.ByLod == 0u && FarShare(CellFarEnd(c), c.Profile) < 64u) return;

    float3 centre = (c.Min + c.Max) * 0.5;
    float radius = length(c.Max - c.Min) * 0.5;
    StructuredBuffer<CascadeData> cascades = ResourceDescriptorHeap[CascadeIdx];
    uint mask = 0u;
    for (uint s = 0; s < CascadeCount; s++)
    {
        float reach;
        if (InCascade(cascades[s].VP, centre, radius, reach) && ShadesReceivers(cascades[s].VP, s, centre, radius))
            mask |= 1u << s;
    }
    if (mask == 0u) return;

    RWByteAddressBuffer cellArgs = ResourceDescriptorHeap[ShadowCellArgsUAVIdx];
    RWStructuredBuffer<uint> list = ResourceDescriptorHeap[ShadowCellListUAVIdx];
    uint slot;
    cellArgs.InterlockedAdd(0u, 1u, slot);
    list[slot] = id.x | (mask << 24);
}

[numthreads(64, 1, 1)]
void CSCullShadowTrees(uint3 group : SV_GroupID, uint gi : SV_GroupIndex)
{
    RWStructuredBuffer<uint> list = ResourceDescriptorHeap[ShadowCellListUAVIdx];   // read through its UAV
    StructuredBuffer<FarCell> cells = ResourceDescriptorHeap[CellsIdx];
    StructuredBuffer<FarTree> trees = ResourceDescriptorHeap[TreesIdx];
    StructuredBuffer<FarKind> kinds = ResourceDescriptorHeap[KindsIdx];
    StructuredBuffer<CascadeData> cascades = ResourceDescriptorHeap[CascadeIdx];
    RWByteAddressBuffer args = ResourceDescriptorHeap[ShadowArgsUAVIdx];
    RWStructuredBuffer<uint> entries = ResourceDescriptorHeap[ShadowUAVIdx];
    uint packed = list[group.x];
    FarCell c = cells[packed & 0xFFFFFFu];
    uint mask = packed >> 24;

    for (uint i = gi; i < c.Count; i += 64u)
    {
        uint index = c.First + i;
        FarTree t = trees[index];
        uint kind = FarTreeKind(t);
        FarKind k = kinds[kind];
        float3 centre; float radius;
        TreeSphere(t, k, centre, radius);
        float grow = 1.0;
        if (k.HandTerm > 0.0)
        {
            // In its mesh's place: it casts from half way through its dither-in (the mesh until half way through its
            // dither-out, HAND_LAG later: both cast in between, never neither), or from where its instances end
            bool casts = length(centre - CamPos) >= 0.5 * (FAR_LOD_FROM + FAR_LOD_FULL) * k.HandTerm * FarTreeScale(t) * LodFactor;
            if (!casts && k.RingTerm > 0.0)
                casts = length(centre - CamPos) >= 0.95 * k.RingTerm * FarTreeScale(t);
            if (!casts) continue;
            if ((k.Impostor & FAR_IMPOSTOR_SMALL) != 0u
                && radius * PixelsPerMetre < SmallPixels * 1.125 * max(length(centre - CamPos), 1.0)) continue;   // half way through its dither
        }
        else
        {
            if (FarShare(TreeCell(c, t), k.Profile) < 64u) continue;   // its own instances still cast
            // The trees the camera keeps cast, grown as it draws them (thinned by its distance)
            if (Thinned(t, k, max(length(centre - CamPos), 1.0), grow)) continue;
            centre = t.Position + (centre - t.Position) * grow;
            radius *= grow;
        }
        uint growBits = FarGrowBits(grow, 127u) << 22;
        // A cascade is read by what lies in its slice of view depth, and a far tree's shadow falls near the tree: only
        // the cascades whose slice comes within FAR_SHADOW_REACH of it take it. The cascades' squares overlap widely
        // (two of four had the same radius), so without this a tree was listed for nearly all of them, more than its
        // kind's list has room for (FarForest.ShadowEntriesPerTree), and which of them were then drawn changed from
        // frame to frame: the shadows flickered (seen on rock impostors, 2026-11-28).
        float viewDepth = length(centre - CamPos);
        for (uint s = 0; s < CascadeCount; s++)
        {
            if ((mask & (1u << s)) == 0u) continue;
            float2 slice = cascades[s].SplitDistances.xy;
            if (viewDepth + radius + FAR_SHADOW_REACH < slice.x || viewDepth - radius - FAR_SHADOW_REACH > slice.y) continue;
            float reach;
            if (!InCascade(cascades[s].VP, centre, radius, reach)) continue;
            if (s > 0u && 2.0 * reach < MinCasterClip) continue;   // a texel or two: screen-space shadows carry it
            if (!ShadesReceivers(cascades[s].VP, s, centre, radius)) continue;   // nothing the camera sees lies in its shadow
            uint slot;
            args.InterlockedAdd(k.Command * FAR_COMMAND_UINTS * 4u + FAR_COMMAND_INSTANCES, 1u, slot);
            if (slot < k.ShadowCapacity)
                entries[k.ShadowBase + slot] = (s << 29) | growBits | index;
        }
    }
}

[numthreads(64, 1, 1)]
void CSClampShadow(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= KindCount) return;
    StructuredBuffer<FarKind> kinds = ResourceDescriptorHeap[KindsIdx];
    RWByteAddressBuffer args = ResourceDescriptorHeap[ShadowArgsUAVIdx];
    FarKind k = kinds[id.x];
    if (k.Command == FAR_NO_COMMAND) return;
    uint at = k.Command * FAR_COMMAND_UINTS * 4u + FAR_COMMAND_INSTANCES;
    args.Store(at, min(args.Load(at), k.ShadowCapacity));
}
