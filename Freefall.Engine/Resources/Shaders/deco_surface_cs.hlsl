// The decoration surface map's reduce (Graphics/DecoSurfaceMap.cs): the top-down depth of the meshes drawn with one
// decorated material (Material "Decorator") into the map, per texel the surface's height and what grows on it. Run
// once per decorator and coverage the materials in view name: the first writes (and clears where it drew nothing), the
// rest keep the higher surface. Read by the decoration spawn (grass_compute.hlsl SurfaceAt), which plants on the
// surface instead of the terrain there. Docs: .agent/knowledge/terrain_system/implementation/decoration_surfaces.md

#pragma kernel CSReduce

cbuffer PushConstants : register(b3)
{
    uint DepthIdx;              // Texture2DArray<float>: the drawn depth (slice 0), standard Z, 1 = nothing
    uint OutputUAVIdx;          // RWTexture2D<uint>: the map, (height << 16) | code
    uint Code;                  // ((decorator's slot + 1) << 8) | coverage (0..255): what these meshes grow
    uint Merge;                 // 0: written; 1: merged in, the higher surface kept
    uint Resolution;            // the map's (and the depth's) texels a side
};

[numthreads(8, 8, 1)]
void CSReduce(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= Resolution))
        return;
    Texture2DArray<float> depth = ResourceDescriptorHeap[DepthIdx];
    RWTexture2D<uint> output = ResourceDescriptorHeap[OutputUAVIdx];

    // The height as 16 bits of the range drawn: depth 0 at its top, 1 at its bottom (and where nothing was drawn)
    float d = depth.Load(int4(id.xy, 0, 0));
    uint here = d < 1.0 ? (((uint)round((1.0 - d) * 65535.0)) << 16) | (Code & 0xFFFFu) : 0u;
    if (Merge != 0u)
    {
        uint before = output[id.xy];
        if (here == 0u || (before != 0u && (before >> 16) >= (here >> 16)))
            return;
    }
    output[id.xy] = here;
}
