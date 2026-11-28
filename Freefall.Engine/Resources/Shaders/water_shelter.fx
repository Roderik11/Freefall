// The lakes' and rivers' surfaces (WaterBody) into the sky captures' top-down slice (SkyCapture.Shelter): rain and snow
// end on them and the rain's splashes are born on them (particle_compute.hlsl UnderCover, SurfaceUnderSky), as on a roof.
// water.fx draws them in the forward pass and has no Shadow pass, so the slice never held them and the weather fell on
// through to the bed. Depth only, one draw per surface part, everything per draw in push constants (a material's
// constant buffer is one per frame). The pass is named Shadow: a depth-only pipeline as the captures' batches have,
// drawn with their rasterizer (Material.SkyCaptureRaster).

cbuffer PushConstants : register(b3)
{
    uint PosBufferIdx;        // 0: the mesh's positions
    uint IndexBufferIdx;      // 1: its indices
    uint BaseIndex;           // 2: the part's first index
    uint _reserved3;          // 3
    // Mesh space to the slice's clip space (the water's world matrix times the slice's view-projection), row by row
    float4 Row0;              // 4-7
    float4 Row1;              // 8-11
    float4 Row2;              // 12-15
    float4 Row3;              // 16-19
};

#include "common.fx"

struct ShelterVSOutput
{
    float4 Position : SV_POSITION;
};

ShelterVSOutput VS(uint vertexID : SV_VertexID)
{
    StructuredBuffer<uint> indices = ResourceDescriptorHeap[IndexBufferIdx];
    StructuredBuffer<float3> positions = ResourceDescriptorHeap[PosBufferIdx];
    float3 pos = positions[indices[vertexID + BaseIndex]];
    ShelterVSOutput output;
    output.Position = mul(float4(pos, 1.0), float4x4(Row0, Row1, Row2, Row3));
    return output;
}

// Depth only
void PS(ShelterVSOutput input)
{
}

technique11 WaterShelter
{
    pass Shadow
    {
        SetVertexShader(CompileShader(vs_6_6, VS()));
        SetPixelShader(CompileShader(ps_6_6, PS()));
    }
}
