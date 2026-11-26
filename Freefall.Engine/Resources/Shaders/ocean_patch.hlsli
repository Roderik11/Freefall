// The ocean's grid as ocean.fx and ocean_lip.fx draw it: their push constants, includes, the screen-space tessellation
// and patch culling, and the control points (VS_Control). Moved out of ocean.fx for the lip (2026-10-19).
#ifndef OCEAN_PATCH_HLSLI
#define OCEAN_PATCH_HLSLI

cbuffer PushConstants : register(b3)
{
    // Slots 0-1: set by the forward pass for every forward batch
    uint ShadowMapIdx;              // 0: Shadow cascade array SRV
    uint _reserved1;                // 1: CompositeSnapshot SRV (taken from OceanData instead)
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
    uint OceanDataIdx;              // 9: Per-instance OceanData buffer (the surface: Graphics.OceanQuadtree's, an entry per view)
    // The surface's quadtree (Graphics.OceanQuadtree.Record, VS_Leaf; the lips are a batch and do not read these)
    uint OceanLeavesIdx;            // 10: StructuredBuffer<uint>: the leaves the walk wrote (ocean_leaf.hlsli)
    uint OceanSlot;                 // 11: this draw's OceanData entry
    float OceanRootMinX;            // 12: the root square's corner (world xz)
    float OceanRootMinZ;            // 13
    uint _reserved14;               // 14: Material.Apply's materials buffer
    float OceanFinestCell;          // 15: a cell of the deepest leaves (m): every control point lies on its lattice
    // Slot 16: Debug
    uint DebugMode;                 // 16: Debug visualization mode
    uint OceanMaxDepth;             // 17: the deepest level
    float OceanPixelsPerEdge;       // 18: EngineSettings.OceanPixelsPerEdge (OceanEdgePixels)
    float OceanFineDistance;        // 19: EngineSettings.OceanFineDistance (OceanEdgeFactor)
    // Slots 20-21: Shadow pass
    uint ExpansionBufferIdx;        // 20: SRV: expansion buffer
    uint CascadeBufferSRVIdx;       // 21: SRV: StructuredBuffer<CascadeData>
};

#include "common.fx"
#include "sky_common.fx"
#include "water_common.fx"

#include "ocean_surf.hlsli"
#include "ocean_leaf.hlsli"

// Tessellation params
static const float TessMinFactor = 1.0;
static const float TessMaxFactor = 48.0;
// Tessellate until edges are ~20 pixels of a 1024-high screen (WorldEdgeFactor), ~16 render pixels under DLSS Quality at
// 1249. It was 10 until 2026-11-21: with the quadtree's 2 m cells that put ~10 px triangles everywhere the sea is near,
// and the pixel shader on them cost 0.6 ms more at TestWorld's ship bench (3.0 against 2.42) for no visible difference.
// The default; EngineSettings.OceanPixelsPerEdge sets it (push slot 18, OceanEdgePixels)
static const float TargetPixelsPerEdge = 20.0;

// The surface's edge length on screen: the setting, or the default where nothing set it (a draw that does not set slot 18
// leaves whatever the last draw put there, so anything outside the setting's range reads as unset)
float OceanEdgePixels()
{
    float p = OceanPixelsPerEdge;
    return p >= 4.0 && p <= 64.0 ? p : TargetPixelsPerEdge;
}

// An edge's tessellation factor by its length in the world against a pixel's size at its distance, whichever way it
// faces (pixelsPerEdge: the segments' length on screen). The control points lie flat at sea level, and seen low that
// flat edge is a sliver on screen while the waves bent out of it stand tall. Measured on screen, the edges running
// away from a camera at a wader's height got a few segments each: near crests stood in saw teeth metres wide (the
// "spikes" seen from the beach, 2026-10-19), and the lip's sheet ran in patch-sized stairs
float WorldEdgeFactor(float3 p0, float3 p1, float pixelsPerEdge, float maxFactor)
{
    float dist = max(distance(0.5 * (p0 + p1), ViewInverse[3].xyz), 0.5);
    float edgePixels = distance(p0, p1) * abs(Projection[1][1]) * 512.0 / dist;
    return clamp(edgePixels / pixelsPerEdge, TessMinFactor, maxFactor);
}

// How much finer the surf's warp wants the surface at a point: its largest squeeze of a carried band's waves
// (WarpStretch), at most SURF_TESS_MOST. Sized by distance alone (until 2026-11-23) the triangles were too long for the
// waves the warp had shortened: a vertex here and there caught a sharp crest and stood up from it, saw teeth and spikes
// along the crests off TestWorld's coasts, gone with the surface tessellated four times finer
#define SURF_TESS_MOST 4.0
// Edges a squeezed wave wants at least (its shortest waves, after the squeeze), before the surf makes the surface finer.
// Only where the surface's own edge is longer than that: by the squeeze alone (until 2026-11-26) the swell's slight
// shortening over TestWorld's flat 40 m floor (1.3) made the whole sea finer, near the eye too where its triangles were
// far smaller than those 60 m waves: 0.7 ms of a 4 ms sea under a ship (ocean_system/overview.md §3f-3)
#define SURF_TESS_EDGES_PER_WAVE 8.0
// edge: the surface's own edge length here (m), as the distance alone would make it
float SurfTessScale(OceanData ocean, float2 xz, float edge)
{
    if (ocean.ShoreWarpSRV == 0) return 1.0;
    float2 uv = (xz - float2(ocean.TerrainOriginX, ocean.TerrainOriginZ)) / float2(ocean.TerrainSizeX, ocean.TerrainSizeZ);
    if (any(uv < 0.0) || any(uv > 1.0)) return 1.0;
    StructuredBuffer<float> tileScales = ResourceDescriptorHeap[ocean.TileScalesSRV];
    float s = 1.0;
    [unroll] for (uint slice = 0; slice < 2; slice++)
    {
        uint band = slice == 0 ? (ocean.WarpSlots & 0xFFu) : ((ocean.WarpSlots >> 8) & 0xFFu);
        if (band == 0) continue;
        band -= 1;
        // The band's shortest waves: where the next finer band takes over, a quarter of its tile (C# SpectrumParameters'
        // LowCutoff); a carried band is never the finest
        float shortest = band + 1 < ocean.NumBands ? 0.25 / tileScales[band + 1] : 4.0 / tileScales[band] / 512.0;
        float stretch = WarpStretch(SampleBandWarp(ocean, slice, xz, uv));
        s = max(s, min(stretch, edge * stretch * SURF_TESS_EDGES_PER_WAVE / shortest));
    }
    return min(s, SURF_TESS_MOST);
}

// The surface's edges (ocean.fx HS): OceanEdgePixels within EngineSettings.OceanFineDistance of the eye (push slot 19; 0,
// or anything a draw that does not set it left there, keeps that size everywhere), growing in proportion to the distance
// beyond it: past a few hundred metres a wave's height is a pixel or two, and the sea's look is its normal maps. The
// pixel shader is most of the sea's cost and runs more often on small triangles (2 x 2 quads along their edges). Finer
// by the surf's squeeze of the waves at the edge's middle (SurfTessScale). Both sides of an edge get the same factor: it
// depends on the edge's two ends alone, in either order
float OceanEdgeFactor(float3 p0, float3 p1, OceanData ocean)
{
    float pixels = OceanEdgePixels();
    float fine = OceanFineDistance;
    float3 mid = 0.5 * (p0 + p1);
    if (fine > 0.0 && fine <= 2000.0)
        pixels *= max(1.0, distance(mid, ViewInverse[3].xyz) / fine);
    // The edge those pixels make here in the world (WorldEdgeFactor's own measure)
    float edge = pixels * max(distance(mid, ViewInverse[3].xyz), 0.5) / (abs(Projection[1][1]) * 512.0);
    pixels /= SurfTessScale(ocean, mid.xz, edge);
    return WorldEdgeFactor(p0, p1, pixels, TessMaxFactor);
}

// How far the waves can move a point of the grid, in every direction (metres): patch bounds are widened by it
static const float PatchDisplacementBound = 20.0;

// Whether a patch can be left out (tessellation factors 0): its box, widened by the waves, lies outside the
// view, or behind the opaque scene in the Hi-Z pyramid. This used to test only "entirely behind the camera",
// so every patch in front of the camera plane was tessellated and displaced, on screen or not, hidden behind
// terrain or not (0.74 ms with no water in view on Eldermoor, 2026-10-15).
bool CullTriangle(float3 p0, float3 p1, float3 p2, uint hiZSrv)
{
    float3 minP = min(min(p0, p1), p2) - PatchDisplacementBound;
    float3 maxP = max(max(p0, p1), p2) + PatchDisplacementBound;

    // Clip-space corners; frustum planes as half-spaces (valid for corners behind the camera too)
    uint outside = 0x1F;
    float2 ndcMin = 1e30, ndcMax = -1e30;
    float nearestW = 1e30;
    bool reachesBehind = false;
    [unroll]
    for (uint i = 0; i < 8; i++)
    {
        float3 c = float3((i & 1) ? maxP.x : minP.x, (i & 2) ? maxP.y : minP.y, (i & 4) ? maxP.z : minP.z);
        float4 clip = mul(mul(float4(c, 1.0), View), Projection);

        uint beyond = 0;
        if (clip.x < -clip.w) beyond |= 1;
        if (clip.x >  clip.w) beyond |= 2;
        if (clip.y < -clip.w) beyond |= 4;
        if (clip.y >  clip.w) beyond |= 8;
        if (clip.w <= 0.0)    beyond |= 16;
        outside &= beyond;

        if (clip.w <= 0.01) reachesBehind = true;
        else
        {
            float2 ndc = clip.xy / clip.w;
            ndcMin = min(ndcMin, ndc);
            ndcMax = max(ndcMax, ndc);
            nearestW = min(nearestW, clip.w);
        }
    }

    if (outside != 0) return true;              // all corners beyond one plane of the view
    if (hiZSrv == 0 || reachesBehind) return false;

    // Hi-Z: linear view depth (clip w), max over each texel's footprint, sky = FLT_MAX (never occludes).
    // At the mip where the box's screen rectangle spans at most one texel, it touches at most 2x2 texels;
    // it is hidden if even its nearest point is behind the farthest opaque depth there.
    ndcMin = max(ndcMin, -1.0);
    ndcMax = min(ndcMax, 1.0);
    float2 uvMin = float2(ndcMin.x, -ndcMax.y) * 0.5 + 0.5;
    float2 uvMax = float2(ndcMax.x, -ndcMin.y) * 0.5 + 0.5;

    Texture2D<float> hiZ = ResourceDescriptorHeap[hiZSrv];
    float w, h, levels;
    hiZ.GetDimensions(0, w, h, levels);
    float2 extent = (uvMax - uvMin) * float2(w, h);
    uint mip = (uint)min(ceil(log2(max(max(extent.x, extent.y), 1.0))), levels - 1.0);

    float mw, mh, unused;
    hiZ.GetDimensions(mip, mw, mh, unused);
    int2 maxCoord = int2(mw, mh) - 1;
    int2 t0 = clamp(int2(uvMin * float2(mw, mh)), int2(0, 0), maxCoord);
    int2 t1 = clamp(int2(uvMax * float2(mw, mh)), int2(0, 0), maxCoord);

    float occluder = max(max(hiZ.Load(int3(t0.x, t0.y, mip)), hiZ.Load(int3(t1.x, t0.y, mip))),
                         max(hiZ.Load(int3(t0.x, t1.y, mip)), hiZ.Load(int3(t1.x, t1.y, mip))));
    return nearestW > occluder;
}

// ═══════════════════════════════════════════════════════════════════════
// CONTROL POINT SHADER — a quadtree leaf's cells (the surface; the lips have their own, ocean_lip.fx VS_Lip)
// ═══════════════════════════════════════════════════════════════════════

struct ControlPoint
{
    float3 WorldPos : WORLDPOS;
    nointerpolation uint InstanceIdx : TEXCOORD0;   // the OceanData entry
};

// A cell's two triangles as the old grid's index buffer had them, (x, z+1) (x+1, z) (x, z), then (x, z+1) (x+1, z+1)
// (x+1, z): the same winding, so the pixel shader's front face (from above or from under the sea) is unchanged
static const uint2 OceanCellCorners[6] = { uint2(0, 1), uint2(1, 0), uint2(0, 0), uint2(0, 1), uint2(1, 1), uint2(1, 0) };

// Instance = a leaf of the walk (Graphics.OceanQuadtree, ocean_quadtree.hlsl), vertex = a corner of one of its cells.
// Every point is placed on the lattice of the deepest level's cells by an integer, so a point two leaves share comes out
// the same to the bit on both sides. On an edge whose neighbour is a level coarser, every second point is moved onto the
// one before it: that edge then runs between the neighbour's own points, and the triangle it collapses has no area (the
// hull shader leaves it out)
ControlPoint VS_Leaf(uint vertexID : SV_VertexID, uint instanceID : SV_InstanceID)
{
    ControlPoint output;

    StructuredBuffer<uint> leaves = ResourceDescriptorHeap[OceanLeavesIdx];
    uint depth, stitch, ix, iz;
    UnpackOceanNode(leaves[instanceID], depth, stitch, ix, iz);

    uint cell = vertexID / 6;
    uint2 local = uint2(cell % OCEAN_LEAF_CELLS, cell / OCEAN_LEAF_CELLS) + OceanCellCorners[vertexID % 6];
    if ((stitch & 1) && local.x == 0)                local.y &= ~1u;
    if ((stitch & 2) && local.x == OCEAN_LEAF_CELLS) local.y &= ~1u;
    if ((stitch & 4) && local.y == 0)                local.x &= ~1u;
    if ((stitch & 8) && local.y == OCEAN_LEAF_CELLS) local.x &= ~1u;

    uint2 lattice = (uint2(ix, iz) * OCEAN_LEAF_CELLS + local) << (OceanMaxDepth - depth);
    StructuredBuffer<OceanData> oceanData = ResourceDescriptorHeap[OceanDataIdx];
    output.WorldPos = float3(OceanRootMinX + (float)lattice.x * OceanFinestCell,
                             oceanData[OceanSlot].OceanPlaneY,
                             OceanRootMinZ + (float)lattice.y * OceanFinestCell);
    output.InstanceIdx = OceanSlot;
    return output;
}

// A patch with two corners on one point (a stitched edge collapsed it): nothing to draw
bool DegeneratePatch(float3 p0, float3 p1, float3 p2)
{
    return all(p0 == p1) || all(p1 == p2) || all(p2 == p0);
}

struct HullConstantOutput
{
    float EdgeTess[3] : SV_TessFactor;
    float InsideTess : SV_InsideTessFactor;
};

#endif
