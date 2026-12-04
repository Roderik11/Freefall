// The far forest (Graphics/FarForest.cs): every owner's trees drawn past their hand-over as the grass is, from one
// buffer of 16 bytes a tree, picked each frame on the GPU (far_forest_cull.hlsl) and drawn by gbuffer_crossmesh.fx's
// FarForest passes. Shared by both.

#ifndef FAR_FOREST_HLSLI
#define FAR_FOREST_HLSLI

#include "lod_fade.hlsli"

// One tree: its world position, and packed: yaw (8 bits, of a turn), scale across (7 bits) and up (7 bits, by octaves:
// FarScaleOf), its kind (10 bits). Turn: for a kind that is turned freely (an impostor of the whole sphere, a rock), its
// turn in place of the yaw (FarTreeTurn)
struct FarTree
{
    float3 Position;
    uint Packed;
    uint Turn;
};

// A kind of tree: the part it draws (the coarsest LOD's cards) and its indices (an indexed draw: a card's corners are
// shaded once), where its lists start in the visible buffer and the shadow buffer, its material, the part's bounding
// sphere (centre height, radius) and its crown's half width (the part's box across) in the tree's own frame.
// An impostor kind (Graphics.Impostor, impostor.hlsli) draws a quad instead and brings what its atlas holds: its views
// a side and flags, a view's size in texels, the window every view was taken in (centre, half size, the depth range)
// and the two surface values its atlas does not hold.
struct FarKind
{
    uint MeshPartId;
    uint IndexCount;
    uint VisibleBase;
    uint ShadowBase;
    uint ShadowCapacity;
    uint MaterialId;
    float CentreY;
    float Radius;
    uint IndexAddressLo;      // the mesh's index buffer (Mesh.IndexBufferView)
    uint IndexAddressHi;
    uint IndexBytes;
    uint BaseIndex;           // the part's first index
    float HalfWidth;          // what thinning measures on screen
    uint Profile;             // the far tier profile it hands over at (common.fx FarTierProfile; 0 = FarTierFrom)
    uint Impostor;            // 0 = cards; else views a side (low 8 bits) | FAR_IMPOSTOR_*
    float ImpostorTile;
    float3 ImpostorCentre;
    float ImpostorDepth;
    float2 ImpostorHalfSize;
    float2 ImpostorSurface;   // the G-buffer's Data.r and Data.g of its surface
    float HandTerm;           // > 0: an impostor, shown by each tree's own distance (below); 0: cards, at their profile's ring
    float RingTerm;           // > 0: x a tree's scale = metres its mesh's instances are sure to reach (below)
    float3 ImpostorBox;       // FAR_IMPOSTOR_BOXED: half its box about ImpostorCentre, which it is drawn on in place of the quad
    uint Command;             // its draw command's place in the command buffers (FarForest.Sync: the kinds run after run,
                              // each run one effect's pass); FAR_NO_COMMAND: a slot no kind has
};

#define FAR_NO_COMMAND 0xFFFFFFFFu

// An impostor in place of a mesh's last LOD (a tree's, whose last LOD was its cards): it shows where that LOD would,
// by the tree's own distance to the camera, not by a ring over the ground. The mesh's last LOD starts at
// HandTerm x the tree's scale x LodFactor metres (LODScale x sqrt(FoVFactor), as cull_instances.hlsl switches); the
// impostor dithers in from FAR_LOD_FROM of that and is whole by FAR_LOD_FULL, before the mesh leaves. Its share
// rides in its list entry where a card's growth does.
// With RingTerm it also shows past RingTerm x the tree's scale whatever the view (the larger share of the two): its
// mesh is instances of the world cells, which reach that far and no farther (WorldCells.RingOf), worked out for the
// view the rings were made for (Impostors.SetReference). A view that grew since, or a camera that zoomed in, puts
// HandTerm's distance past it: without this the tree was gone in between. Without it the mesh is an entity, drawn at
// any distance (World.LooseTrees).
#define FAR_LOD_FROM HAND_FROM      // lod_fade.hlsli: the mesh dithers out over the same band, on the other pixels
#define FAR_LOD_FULL HAND_FULL

#define FAR_IMPOSTOR_HEMI       (1u << 8)   // views of the upper half only: it stands upright and turns about up
#define FAR_IMPOSTOR_VEGETATION (1u << 9)   // a plant: its own tint (TreeTint), the vegetation flag and translucency
#define FAR_IMPOSTOR_SMALL      (1u << 10)  // a bush, a small rock: gone where its mesh would be too small to draw (SmallPixels)
#define FAR_IMPOSTOR_SHADE_LEVELS (1u << 11) // a plant whose leaves carry shade levels: its snow from its occlusion (ImpostorSnowShade)
#define FAR_IMPOSTOR_BOXED      (1u << 12)  // turned freely (a rock): drawn on the sides of its box that face the viewer (ImpostorBox)

// Thinning (as the grass's plants, stochastic simplification): a tree whose crown is narrower on screen than ThinPixels
// is kept with the share (width / ThinPixels)^2, so the trees per bit of screen stay the same however far, and a kept
// tree grows by 1 / sqrt(share), up to MaxGrow, so they cover what they covered. Its growth rides in its list entry:
//   the camera's: tree (24 bits) | growth (8 bits << 24)
//   the shadows': tree (22 bits) | growth (7 bits << 22) | cascade (3 bits << 29)
// growth over 1 .. 1 + FAR_GROW_RANGE
#define FAR_GROW_RANGE 3.0

uint FarGrowBits(float grow, uint levels)
{
    return (uint)(saturate((grow - 1.0) / FAR_GROW_RANGE) * (float)levels + 0.5);
}

float FarGrowOf(uint bits, uint levels)
{
    return 1.0 + (float)bits / (float)levels * FAR_GROW_RANGE;
}

// What a kind's list entry carries as growth: a tree in place of its mesh's last LOD never thins (its bits are its share)
float FarEntryGrow(float handTerm, uint bits, uint levels)
{
    return handTerm > 0.0 ? 1.0 : FarGrowOf(bits, levels);
}

// The tree's world matrix grown about its foot
row_major float4x4 FarGrow(row_major float4x4 world, float grow)
{
    world[0].xyz *= grow;
    world[1].xyz *= grow;
    world[2].xyz *= grow;
    return world;
}

// A draw command (InstanceBatch's IndexedDrawCommand, 12 uints, GraphicsDevice.IndexedCommandSignature): MeshPartId,
// InstanceBaseOffset, the index buffer view (address lo, hi, bytes, format), then DrawIndexed (index count, instance
// count, start index, base vertex, start instance) and a pad
#define FAR_COMMAND_UINTS 12u
#define FAR_COMMAND_INSTANCES 28u   // the instance count's byte offset in a command

// A cell of the far tier (Graphics.FarTier.CellSize) with one owner's trees, which the buffer holds together from First
// on: the box round their bounding spheres, the cell's centre the far tier fades it by (every tree of it alike), and the
// nearest hand-over of its trees' kinds (a far tier profile): the cell cull goes by it, each tree then by its own kind's
struct FarCell
{
    float3 Min;
    uint First;
    float3 Max;
    uint Count;
    float2 Centre;
    uint Profile;
    uint ByLod;               // 1: it holds trees that hand over by their own distance: no ring decides for the cell
};

// A scale from its 7 bits: 16 steps an octave, 64 = 1, so 0.066 to 15.1 (FarForest.ScaleBits). Steps of 0.025 until
// 2026-12-01 ended at 3.175, and rocks placed at 3 to 10 times were drawn a third of their size
float FarScaleOf(uint bits)
{
    return exp2(((float)bits - 64.0) / 16.0);
}

uint FarTreeKind(FarTree t)
{
    return t.Packed >> 22;
}

// The tree's world matrix: scale, then a turn about up, then its position (as the placement's)
row_major float4x4 FarTreeWorld(FarTree t)
{
    float yaw = (float)(t.Packed & 0xFFu) * (6.28318530718 / 256.0);
    float across = FarScaleOf((t.Packed >> 8) & 0x7Fu);
    float up = FarScaleOf((t.Packed >> 15) & 0x7Fu);
    float s, c;
    sincos(yaw, s, c);
    return float4x4(c * across, 0, -s * across, 0,
                    0, up, 0, 0,
                    s * across, 0, c * across, 0,
                    t.Position.x, t.Position.y, t.Position.z, 1);
}

// A freely turned tree's turn (FarForest.PackTurn): which of x, y, z, w is the largest (2 bits) and the other three in
// 10 bits each over ±1/√2
float4 FarTreeTurn(uint packed)
{
    uint largest = packed >> 30;
    float3 v = (float3(packed & 1023u, (packed >> 10) & 1023u, (packed >> 20) & 1023u) / 1023.0 * 2.0 - 1.0) * 0.70710678;
    float w = sqrt(saturate(1.0 - dot(v, v)));
    return largest == 0u ? float4(w, v.x, v.y, v.z)
         : largest == 1u ? float4(v.x, w, v.y, v.z)
         : largest == 2u ? float4(v.x, v.y, w, v.z)
                         : float4(v.x, v.y, v.z, w);
}

// The world matrix of a tree that is turned freely: scale, then its turn, then its position
row_major float4x4 FarTreeWorldTurned(FarTree t)
{
    float4 q = FarTreeTurn(t.Turn);
    float across = FarScaleOf((t.Packed >> 8) & 0x7Fu);
    float up = FarScaleOf((t.Packed >> 15) & 0x7Fu);
    float xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
    float xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
    float wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;
    float3 r0 = float3(1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy));
    float3 r1 = float3(2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx));
    float3 r2 = float3(2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy));
    return float4x4(float4(r0 * across, 0), float4(r1 * up, 0), float4(r2 * across, 0), float4(t.Position, 1));
}

// The tree's world matrix as its kind turns it
row_major float4x4 FarTreeWorldOf(FarTree t, FarKind k)
{
    if (k.Impostor != 0u && (k.Impostor & FAR_IMPOSTOR_HEMI) == 0u)
        return FarTreeWorldTurned(t);
    return FarTreeWorld(t);
}

// The larger of the two scales: what the bounding sphere grows by
float FarTreeScale(FarTree t)
{
    return FarScaleOf(max((t.Packed >> 8) & 0x7Fu, (t.Packed >> 15) & 0x7Fu));
}

#endif
