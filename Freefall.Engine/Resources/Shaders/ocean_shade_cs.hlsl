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
    uint Sea0Idx;           // the sea's G-buffer (SeaGBuffer: T0..T3), the surface pass's targets
    uint Sea1Idx;
    uint Sea2Idx;
    uint Sea3Idx;           // T3: the view depth, where the water is drawn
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
    Texture2D<uint4> g0 = ResourceDescriptorHeap[Sea0Idx];
    uint4 t0 = g0[id.xy];
    if (!SeaHere(t0.x))
        return;                                   // no sea at this pixel (the surface pass clears T0 to 0)
    Texture2D<uint4> g1 = ResourceDescriptorHeap[Sea1Idx];
    Texture2D<uint2> g2 = ResourceDescriptorHeap[Sea2Idx];
    Texture2D<float> g3 = ResourceDescriptorHeap[Sea3Idx];

    StructuredBuffer<OceanData> oceanData = ResourceDescriptorHeap[OceanDataIdx];
    OceanData ocean = oceanData[OceanSlot];
    // Where the water is drawn, from its view depth (as ShadeSea rebuilds it)
    float2 pixel = float2(id.xy) + 0.5;
    float viewDepth = g3[id.xy];
    float3 drawn = ViewInverse[3].xyz
                 + posFromDepth(pixel * ocean.InvViewportSize, Projection._33 + Projection._43 / viewDepth, CameraInverse).xyz;
    SeaSurface s = UnpackSea(t0, g1[id.xy], g2[id.xy], drawn.xz, viewDepth);

    float3 color = ShadeSea(ocean, s, pixel, ShadowMapIdx);

    RWTexture2D<float4> composite = ResourceDescriptorHeap[CompositeUAVIdx];
    composite[id.xy] = float4(color, 1.0);
}
