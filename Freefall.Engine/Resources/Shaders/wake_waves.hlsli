// The ships' waves round the camera (Graphics/WakeWaves.cs, wake_waves_cs.hlsl) as the water's shaders read them: the
// sea (ocean_surf.hlsli WakeAt, WakeFoamAt, WakeCalmAt, from OceanData) and lakes and rivers (water.fx, from the water
// frame constants) alike, so a ship's bow wave, Kelvin V, white water and calm track look the same on any water.
// srv: WakeWaves.Srv (Texture2D<float4>: height m, ∂h/∂x, ∂h/∂z, foam 0..1.5; 0 = still), calmSrv: WakeWaves.CalmSrv
// (Texture2D<float>), origin: the grid's corner (world xz), span: the metres it spans. Moved out of ocean_surf.hlsli
// for lakes and rivers (2026-11-27)
#ifndef WAKE_WAVES_HLSLI
#define WAKE_WAVES_HLSLI

// How calm the hulls have left the water at a point, 0..1 (wake_waves_cs.hlsl CSFoam): made behind a moving hull's stern,
// carried with the water and fading over CALM_LIFE. Read only by what draws the water: a ship's buoyancy and the
// swimmers' readback feel the full sea
float WakeWavesCalmAt(uint calmSrv, float2 origin, float span, SamplerState s, float2 xz)
{
    if (calmSrv == 0)
        return 0.0;
    float2 uv = (xz - origin) / span;
    if (any(uv <= 0.0) || any(uv >= 1.0))
        return 0.0;
    Texture2D<float> calm = ResourceDescriptorHeap[calmSrv];
    return saturate(calm.SampleLevel(s, uv, 0));
}

// What of a band's waves stands in a hull's track: a hull going through the water breaks up the short waves and leaves a
// smoother band behind it (the wake's slick), while the swell runs on under it. The shortest band is turned down by
// CALM_MOST at full calm, the bands down to CALM_LONG less by their length (log scale: the 64 m band about half),
// longer ones not at all. Until 2026-11-21 the ships' waves only added to the sea, and in a storm the track was the
// busiest water round the ship (user: "shouldn't the wake calm the water? it seems to do the opposite")
#define CALM_MOST 0.8
#define CALM_SHORT 17.0
#define CALM_LONG 250.0
float CalmShare(float calm, float tileScale)
{
    if (calm <= 0.0)
        return 1.0;
    float shortness = saturate((log2(CALM_LONG) + log2(tileScale)) / (log2(CALM_LONG) - log2(CALM_SHORT)));
    return 1.0 - CALM_MOST * calm * shortness;
}

// The ships' waves at a point: height (m), its slopes (∂h/∂x, ∂h/∂z) and the white water they made (0..1.5); 0 off the
// grid or while no ship is near
float4 WakeWavesAt(uint srv, float2 origin, float span, SamplerState s, float2 xz)
{
    if (srv == 0)
        return 0.0;
    float2 uv = (xz - origin) / span;
    if (any(uv <= 0.0) || any(uv >= 1.0))
        return 0.0;
    Texture2D<float4> wake = ResourceDescriptorHeap[srv];
    return wake.SampleLevel(s, uv, 0);
}

// The ships' white water at a point (WakeWavesAt's .w) through a cubic B-spline over its cells (four bilinear reads):
// read bilinearly, each half-metre cell showed as a square as its foam rose past the white water's threshold, new bright
// cells popping in ahead of the bow (user, 2026-11-21)
float WakeWavesFoamAt(uint srv, float2 origin, float span, SamplerState s, float2 xz)
{
    if (srv == 0)
        return 0.0;
    float2 uv = (xz - origin) / span;
    if (any(uv <= 0.0) || any(uv >= 1.0))
        return 0.0;
    Texture2D<float4> wake = ResourceDescriptorHeap[srv];
    float w, h;
    wake.GetDimensions(w, h);
    float2 size = float2(w, h);
    float2 p = uv * size - 0.5;
    float2 i = floor(p);
    float2 f = p - i;
    float2 f2 = f * f, f3 = f2 * f;
    float2 w0 = (1.0 - 3.0 * f + 3.0 * f2 - f3) / 6.0;
    float2 w1 = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0;
    float2 w2 = (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0;
    float2 w3 = f3 / 6.0;
    float2 g0 = w0 + w1, g1 = w2 + w3;
    float2 h0 = (i - 1.0 + w1 / g0 + 0.5) / size;
    float2 h1 = (i + 1.0 + w3 / g1 + 0.5) / size;
    return g0.y * (g0.x * wake.SampleLevel(s, float2(h0.x, h0.y), 0).w
                 + g1.x * wake.SampleLevel(s, float2(h1.x, h0.y), 0).w)
         + g1.y * (g0.x * wake.SampleLevel(s, float2(h0.x, h1.y), 0).w
                 + g1.x * wake.SampleLevel(s, float2(h1.x, h1.y), 0).w);
}

#endif
