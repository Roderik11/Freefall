// Plants pushed aside by bodies (Graphics/GrassBending.cs): one step of the bend field round the camera a tick. The
// field holds, per world cell, which way and how far a plant there is laid over (xz of its tip's lean per metre of
// height, common.fx GrassBendAt). Cells are wrapped into the texture (cell (i, j) at (i mod N, j mod N)): the field
// follows the camera without being moved, and a cell that has just come into the window starts upright. A step lets
// every plant spring back by the time since the last one, then the frame's bodies press theirs down: each a capsule's
// ground line (two points and a radius), the plants under it laid the way it moves, those at its side pushed out
// from it. A cell keeps the stronger of what it had and what a body gives it now, so a body standing still holds its
// plants down and one walking leaves a trail that rises behind it.
// Docs: .agent/knowledge/terrain_system/implementation/grass_bending.md.

#pragma kernel CSStep

cbuffer PushConstants : register(b3)
{
    uint PrevSrvIdx;        // Texture2D<float2>: the field as the last step left it
    uint OutUAVIdx;         // RWTexture2D<float2>: this step's
    uint BendersSrvIdx;     // StructuredBuffer<GrassBender>
    uint BenderCount;
    int OriginX;            // the window's corner now, in cells
    int OriginZ;
    int PrevOriginX;        // ... at the last step; a cell outside that window was never written
    int PrevOriginZ;
    uint KeptBits;          // share of a bend left after this step's time (springing back)
    uint Fresh;             // 1: nothing before (the field was asleep): every cell starts upright
};

#define SIZE 512
#define CELL (64.0 / SIZE)
#define MOST 0.9            // how far a plant is laid over at most (its tip's lean per metre of height)

struct GrassBender
{
    float2 A;               // the capsule's ground line, world xz
    float2 B;
    float Radius;           // m
    float Press;            // 0..1
    float2 Velocity;        // m/s over the ground
};

[numthreads(8, 8, 1)]
void CSStep(uint3 id : SV_DispatchThreadID)
{
    Texture2D<float2> prev = ResourceDescriptorHeap[PrevSrvIdx];
    RWTexture2D<float2> output = ResourceDescriptorHeap[OutUAVIdx];

    // This texel's world cell in the window now: origin + ((texel − origin) mod N)
    int2 texel = int2(id.xy);
    int2 origin = int2(OriginX, OriginZ);
    int2 cell = origin + ((texel - origin) & (SIZE - 1));
    int2 before = cell - int2(PrevOriginX, PrevOriginZ);
    bool known = Fresh == 0u && all(before >= 0) && all(before < SIZE);
    float2 bend = known ? prev.Load(int3(texel, 0)) * asfloat(KeptBits) : 0.0;

    if (BenderCount > 0)
    {
        StructuredBuffer<GrassBender> benders = ResourceDescriptorHeap[BendersSrvIdx];
        float2 world = (float2(cell) + 0.5) * CELL;
        for (uint i = 0; i < BenderCount; i++)
        {
            GrassBender g = benders[i];
            float reach = g.Radius * 1.6 + 0.1;
            float2 ab = g.B - g.A;
            float along = saturate(dot(world - g.A, ab) / max(dot(ab, ab), 1e-6));
            float2 away = world - (g.A + ab * along);
            float dist = length(away);
            if (dist >= reach)
                continue;

            // Full under the body, fading out past its side
            float strength = g.Press * (1.0 - smoothstep(g.Radius * 0.55, reach, dist));
            // Out from the body at its side, along its way under it; still and dead under it, whichever way the plant
            // already leaned (or a way of the cell's own)
            float speed = length(g.Velocity);
            float2 ahead = speed > 0.05 ? g.Velocity / speed : 0.0;
            float side = smoothstep(0.0, g.Radius, dist);
            float2 dir = (dist > 1e-4 ? away / dist : 0.0) * (0.35 + 0.65 * side) + ahead * (0.8 * saturate(speed / 1.2)) * (1.0 - 0.5 * side);
            if (dot(dir, dir) < 1e-4)
                dir = dot(bend, bend) > 1e-6 ? bend : float2(frac(sin(dot(float2(cell), float2(12.9898, 78.233))) * 43758.5453) - 0.5, 0.3);
            float2 pressed = normalize(dir) * (strength * MOST);
            float now = length(pressed), had = length(bend);
            // The stronger wins; turning towards the new way rather than snapping to it
            if (now > had)
                bend = normalize(lerp(had > 1e-4 ? bend / had : pressed / now, pressed / now, 0.5) + 1e-5) * now;
        }
    }
    output[texel] = bend;
}
