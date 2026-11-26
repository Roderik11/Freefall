// The deferred sea's shading pass (Graphics.OceanQuadtree, OceanRenderer.Deferred): every pixel the surface pass
// (ocean.fx PS_Surface) left in the sea's G-buffer is shaded once by ShadeSea (ocean_sea.hlsli) into the HDR composite,
// at the head of the forward pass where the sea draws. The forward pixel shader (ocean.fx PS) runs the same two halves
// per pixel of every tessellated triangle, its 2 x 2 quads along their edges twice.
// Docs: .agent/knowledge/ocean_system/overview.md "The deferred sea".

#pragma kernel CSShadeSea

cbuffer PushConstants : register(b3)
{
    uint ShadowMapIdx;      // the cascades (DeferredRenderer.ShadowMapIndex, the forward pass's slot 0)
    uint OceanDataIdx;      // StructuredBuffer<OceanData>: the surface's (OceanQuadtree), an entry per view
    uint OceanSlot;         // this view's entry
    uint Sea0Idx;           // the sea's G-buffer (SeaGBuffer: T0..T6), the surface pass's targets
    uint Sea1Idx;
    uint Sea2Idx;
    uint Sea3Idx;
    uint Sea4Idx;
    uint Sea5Idx;
    uint Sea6Idx;
    uint CompositeUAVIdx;   // RWTexture2D<float4>: the HDR composite
    uint Width;             // the render target's size
    uint Height;
};

#include "common.fx"
#include "sky_common.fx"
#include "water_common.fx"
#include "ocean_surf.hlsli"
#include "ocean_shade.hlsli"
#include "underwater.hlsli"
#include "water_ripples.hlsli"
#include "water_hulls.hlsli"
#include "water_screen_reflection.hlsli"
#include "river_ripples.hlsli"
#include "ocean_sea.hlsli"

[numthreads(8, 8, 1)]
void CSShadeSea(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= Width || id.y >= Height)
        return;
    Texture2D<float4> g0 = ResourceDescriptorHeap[Sea0Idx];
    float4 t0 = g0[id.xy];
    if (t0.z <= 0.0)
        return;                                   // no sea at this pixel (the surface pass clears T0 to 0)
    Texture2D<float4> g1 = ResourceDescriptorHeap[Sea1Idx];
    Texture2D<float4> g2 = ResourceDescriptorHeap[Sea2Idx];
    Texture2D<float4> g3 = ResourceDescriptorHeap[Sea3Idx];
    Texture2D<float4> g4 = ResourceDescriptorHeap[Sea4Idx];
    Texture2D<float4> g5 = ResourceDescriptorHeap[Sea5Idx];
    Texture2D<float4> g6 = ResourceDescriptorHeap[Sea6Idx];
    SeaSurface s = UnpackSea(t0, g1[id.xy], g2[id.xy], g3[id.xy], g4[id.xy], g5[id.xy], g6[id.xy]);

    StructuredBuffer<OceanData> oceanData = ResourceDescriptorHeap[OceanDataIdx];
    OceanData ocean = oceanData[OceanSlot];
    float3 color = ShadeSea(ocean, s, float2(id.xy) + 0.5, ShadowMapIdx);

    RWTexture2D<float4> composite = ResourceDescriptorHeap[CompositeUAVIdx];
    composite[id.xy] = float4(color, 1.0);
}
