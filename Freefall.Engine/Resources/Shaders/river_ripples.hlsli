// A river's surface as water.fx draws it: its ripples (two of the ocean simulation's bands, drifting with the current),
// the light its water sends back, and its foam. Shared with ocean.fx, which draws the same water where a river meets the
// sea (river_mouths.hlsli): what both compute here is the same to the bit at the mouth's line. After water_common.fx.
#ifndef RIVER_RIPPLES_HLSLI
#define RIVER_RIPPLES_HLSLI

// A river's pattern space is the world's, drifted down the current in two phases a half period apart, each cross-faded
// out while it jumps back (a flow map), so the ripples move with the water however the river bends or widens. Until
// 2026-11-25 rivers sampled the ribbon's own space (u along, v across): on a wide river in a bend the inside squeezed
// it and the outside stretched it, which drew chevrons across 150 m rivers.
#define RIVER_FLOW_PERIOD 2.5

struct RiverFlow
{
    float2 drift;       // how far the pattern travels in a period (m, world xz); 0 on still water
    float phase0;       // the two phases' share of their period
    float phase1;
    float w0;           // the first phase's weight (0 at its jump, 1 half way); 1 on still water
};

// flowDir: the current's way (unit, world xz); steep: how steeply the surface falls there (0..1); t: WaterData.Time
RiverFlow RiverFlowAt(float2 flowDir, float steep, float flowSpeed, float t, bool flowing)
{
    RiverFlow f;
    f.phase0 = frac(t / RIVER_FLOW_PERIOD);
    f.phase1 = frac(t / RIVER_FLOW_PERIOD + 0.5);
    f.w0 = flowing ? 1.0 - abs(2.0 * f.phase0 - 1.0) : 1.0;
    f.drift = flowing ? flowDir * flowSpeed * (1.0 + 2.0 * steep) * RIVER_FLOW_PERIOD : float2(0, 0);
    return f;
}

struct RiverRipples
{
    WaterSlopes slopes;     // the ripples' slope moments under the pixel (water_common.fx)
    WaterSlopes look;       // the same over a footprint ~4× wider: the scene reflection's look-up
    float resolvedTotal;
};

// The ripples at a place: bands bandA and bandB of the ocean's slope maps (their 1 / tile: tileA, tileB), scaled by the
// water's RippleStrength (rapids ripple harder) and RippleSize. gradX, gradY: the place's change per pixel
// (ddx/ddy of worldXZ, taken where the caller's flow is uniform): the mips go by them, not by the drifted position's
// (whose drift differs per pixel where the current turns)
RiverRipples SampleRiverRipples(Texture2DArray<float4> slopeTex, SamplerState s, float2 worldXZ, float2 gradX, float2 gradY,
                                RiverFlow flow, bool flowing, float steep, float rippleStrength, float rippleSize,
                                float tileA, float tileB, uint bandA, uint bandB, float lookBias)
{
    RiverRipples r = (RiverRipples)0;
    float scale = rippleStrength * (1.0 + steep * 4.0);
    float size = max(0.05, rippleSize);
    float2 gxA = gradX / size * tileA, gyA = gradY / size * tileA;
    float2 gxB = gradX / size * tileB, gyB = gradY / size * tileB;
    float wide = exp2(lookBias);

    float2 p = (worldXZ - flow.drift * flow.phase0) / size;
    float3 coordA = float3(p * tileA, bandA);
    float3 coordB = float3(p * tileB + 0.37, bandB);
    float4 a = slopeTex.SampleGrad(s, coordA, gxA, gyA);
    float4 b = slopeTex.SampleGrad(s, coordB, gxB, gyB);
    float4 a2 = slopeTex.SampleGrad(s, coordA, gxA * wide, gyA * wide);
    float4 b2 = slopeTex.SampleGrad(s, coordB, gxB * wide, gyB * wide);
    if (flowing)
    {
        // the second phase, cross-faded in (slope moments blend linearly)
        float2 q = (worldXZ - flow.drift * flow.phase1 + float2(17.3, 9.1)) / size;
        float3 qA = float3(q * tileA, bandA), qB = float3(q * tileB + 0.37, bandB);
        a = lerp(slopeTex.SampleGrad(s, qA, gxA, gyA), a, flow.w0);
        b = lerp(slopeTex.SampleGrad(s, qB, gxB, gyB), b, flow.w0);
        a2 = lerp(slopeTex.SampleGrad(s, qA, gxA * wide, gyA * wide), a2, flow.w0);
        b2 = lerp(slopeTex.SampleGrad(s, qB, gxB * wide, gyB * wide), b2, flow.w0);
    }
    AddWaterBand(r.slopes, a, a.xy, scale);
    AddWaterBand(r.slopes, b, b.xy, scale);
    AddWaterBand(r.look, a2, a2.xy, scale);
    AddWaterBand(r.look, b2, b2.xy, scale);
    r.resolvedTotal = WaterBandTotalVariance(slopeTex, s, bandA, scale) + WaterBandTotalVariance(slopeTex, s, bandB, scale);
    return r;
}

// Light scattered back from the water itself (the ocean's model without its wave-height term)
float3 RiverScatter(float3 waterColor, float NdotV, float NdotL, float3 sunRadiance, float3 skyAmbient)
{
    return (0.1 * NdotV * NdotV + 0.08 * NdotL) * waterColor * sunRadiance + waterColor * skyAmbient * 0.15;
}

// Light scattered back from a bright shallow bed (bufDepth, pathLen: the water column's, GetWaterColumn)
float3 RiverShallowLight(float3 shallowColor, float visibility, float bufDepth, float pathLen, float3 sunRadiance,
                         float sunUp, float3 skyAmbient)
{
    float shallow = exp(-max(bufDepth, 0.0) / max(0.01, visibility)) * saturate(pathLen);
    return shallowColor * (sunRadiance * sunUp + skyAmbient) * 0.06 * shallow;
}

// A river's foam from its coverage (0..1: along the banks, on rapids, where it is churned), eroded by a cellular
// texture that rides the current on the ripples' two phases (1.6 times as fast); on still water it creeps by t.
// foamTex: the cells' value, for shading the foam. dist: the eye's distance (the noise has no mips)
float RiverFoam(uint noiseSRV, SamplerState s, float2 worldXZ, RiverFlow flow, bool flowing, float t, float coverage,
                float dist, out float foamTex)
{
    foamTex = 0.5;
    if (noiseSRV != 0 && coverage > 0.001)
    {
        Texture2D<float4> noiseTex = ResourceDescriptorHeap[noiseSRV];
        float2 foamPos = flowing ? worldXZ - flow.drift * 1.6 * flow.phase0 : worldXZ + t * float2(0.01, 0.006);
        float cells1 = noiseTex.SampleLevel(s, foamPos * 0.23, 0).g;
        float cells2 = noiseTex.SampleLevel(s, foamPos * 0.83 + 0.5, 0).g;
        if (flowing)
        {
            float2 foamPos1 = worldXZ - flow.drift * 1.6 * flow.phase1 + float2(5.1, 3.7);
            cells1 = lerp(noiseTex.SampleLevel(s, foamPos1 * 0.23, 0).g, cells1, flow.w0);
            cells2 = lerp(noiseTex.SampleLevel(s, foamPos1 * 0.83 + 0.5, 0).g, cells2, flow.w0);
        }
        foamTex = saturate((cells1 * 0.6 + cells2 * 0.4 - 0.15) / 0.6);
        foamTex = lerp(foamTex, 0.5, saturate(dist / 150.0));   // no mips on the noise texture
    }
    return saturate((coverage * 1.25 - (1.0 - foamTex)) * 3.0);
}

#endif
