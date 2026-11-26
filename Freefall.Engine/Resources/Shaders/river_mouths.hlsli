// Where rivers meet the sea (C# Graphics/RiverMouths.cs, WaterBody.MeetsSea). A mouth is the line across a river's
// channel at its last cross-section, at the sea's level. Up the river from the line the water is the river's mesh
// (water.fx), seaward of it the sea's (ocean.fx); neither is drawn over the other:
//   - the sea is cut at the line per pixel (RiverMouthCut, through ocean_surf.hlsli OutsideSea: the surface, the lips),
//     and its sea mask is closed up the river's course (C# SeaMask), so the bed may lie under sea level;
//   - round the line, over the mouth's Blend metres, the sea lies down flat (RiverMouthWeight in
//     OceanSurfaceDisplacement: everything that asks where the sea is, the ships and swimmers too) and takes on the
//     river's look (ocean.fx's PS: its ripples drifting with the current, its colours and clarity, no whitecaps, surf
//     or lace), so at the line both sides draw the same water at the same height.
// Before 2026-11-26 the two waters did not know of each other: a river ended in a bar, a sill or a rapid to keep the
// sea out of its bed, or dipped under the sea and was drawn through it (user: "we need a seamless transition from river
// to sea. no sills, no rapids, and no river rendered on top of ocean or vice versa").
// Docs: .agent/knowledge/ocean_system/overview.md "Where a river meets the sea".
#ifndef RIVER_MOUTHS_HLSLI
#define RIVER_MOUTHS_HLSLI

struct RiverMouth
{
    float2 Centre;              // the middle of the line (world xz)
    float2 Seaward;             // the way the river runs out across it (unit)
    float HalfWidth;            // half the line's length (m)
    float Blend;                // how far from the line the sea is the open sea again (m)
    float CutLength;            // how far up the river from the line the sea is cut per pixel (m): the mask ends within it
    float FlowSpeed;            // the river's look, as water.fx's WaterData has it
    float3 WaterColor;
    float Visibility;
    float3 ShallowColor;
    float RefractionStrength;
    float RippleStrength;
    float RippleSize;
    float EdgeFoam;
    float Time;                 // the clock the river's ripples drift by (WaterData.Time)
};

// Mouths in the buffer at most (C# RiverMouths.MaxDrawn). A count over it is no count: shaders reloaded into an editor
// built before OceanData had the mouths read past its elements there
#define RIVER_MOUTHS_MAX 64

// The sea overlaps the river's last cross-section by this much (m): both draw the same level water there, and a pixel
// whose centre falls between the mesh's edge and the cut is drawn by one of them
#define RIVER_MOUTH_OVERLAP 0.05

// How much of the river's water a place of the sea is: 1 at the mouth's line and within a couple of metres of it (the
// sea's grid there lies flat whatever its cells), falling to 0 at Blend from the line
float RiverMouthWeightOf(RiverMouth m, float2 xz)
{
    float2 q = xz - m.Centre;
    float reach = m.Blend + m.HalfWidth;
    if (dot(q, q) > reach * reach)
        return 0.0;
    float along = dot(q, m.Seaward);
    float across = max(abs(dot(q, float2(-m.Seaward.y, m.Seaward.x))) - m.HalfWidth, 0.0);
    float r = sqrt(along * along + across * across);
    return 1.0 - smoothstep(min(2.0, 0.05 * m.Blend), m.Blend, r);
}

// Whether any mouth reaches a place at all (gate: C# RiverMouths.GateSrv, a bit per cell over where the mouths' blends
// and cuts reach, made when a mouth changes): the sea's pixels and vertices far from every mouth pay this one load, not a
// search over the mouths (0.15 ms over a screen of sea with TestWorld's 11 mouths, ~0.9 ms with 64). 0 = no gate (an
// editor on a build before it, or no mouths): search
bool RiverMouthNear(uint gate, float2 xz)
{
    if (gate == 0)
        return true;
    StructuredBuffer<uint> bits = ResourceDescriptorHeap[gate];
    float2 origin = asfloat(uint2(bits[0], bits[1]));
    float invCell = asfloat(bits[2]);
    uint2 cells = uint2(bits[3] & 0xFFFF, bits[3] >> 16);
    float2 c = floor((xz - origin) * invCell);
    if (any(c < 0.0) || any(c >= float2(cells)))
        return false;
    uint i = (uint)c.y * cells.x + (uint)c.x;
    return ((bits[4 + (i >> 5)] >> (i & 31)) & 1) != 0;
}

// The most any mouth makes of a place, and which mouth (srv: RiverMouths.Srv, 0 = none; gate: RiverMouthNear)
float RiverMouthWeight(uint srv, uint count, uint gate, float2 xz, out uint nearest)
{
    nearest = 0;
    if (srv == 0 || count == 0 || count > RIVER_MOUTHS_MAX || !RiverMouthNear(gate, xz))
        return 0.0;
    StructuredBuffer<RiverMouth> mouths = ResourceDescriptorHeap[srv];
    float most = 0.0;
    for (uint i = 0; i < count; i++)
    {
        float w = RiverMouthWeightOf(mouths[i], xz);
        if (w > most)
        {
            most = w;
            nearest = i;
        }
    }
    return most;
}

float RiverMouthWeight(uint srv, uint count, uint gate, float2 xz)
{
    uint nearest;
    return RiverMouthWeight(srv, count, gate, xz, nearest);
}

// One mouth of the buffer (srv: RiverMouths.Srv), read where its look is wanted and not held across a shader
RiverMouth RiverMouthAt(uint srv, uint i)
{
    StructuredBuffer<RiverMouth> mouths = ResourceDescriptorHeap[srv];
    return mouths[i];
}

// Whether a place of the sea lies up a river from its mouth's line, where the river's own surface is the water
bool RiverMouthCut(uint srv, uint count, uint gate, float2 xz)
{
    if (srv == 0 || count == 0 || count > RIVER_MOUTHS_MAX || !RiverMouthNear(gate, xz))
        return false;
    StructuredBuffer<RiverMouth> mouths = ResourceDescriptorHeap[srv];
    for (uint i = 0; i < count; i++)
    {
        RiverMouth m = mouths[i];
        float2 q = xz - m.Centre;
        float along = dot(q, m.Seaward);
        if (along >= -RIVER_MOUTH_OVERLAP || along < -m.CutLength)
            continue;
        if (abs(dot(q, float2(-m.Seaward.y, m.Seaward.x))) < m.HalfWidth)
            return true;
    }
    return false;
}

#endif
