// The sunlight under a water surface, focused by its real waves (Graphics/WaterCaustics.cs): the caustics on what lies
// below and the shafts in the water itself, for the underwater pass (underwater_cs.hlsl WaterLightAt).
//
// Every texel of a window round the camera is a facet of the surface as the water draws it: the sea's FFT bands
// (displacement and slopes, as ocean.fx has them) or a lake's two ripple bands (water.fx), and the ripples round the
// camera (WaterRipples) on either. A facet takes the sun's light over its slant (less as it turns away, Fresnel), none
// where the sun's cascades say something stands over it (a hull, a pier: shadows in the water), bends it in (Snell)
// and lets it down: at each of a stack of slices of fixed depths (WaterLightDepth) its share lands somewhere, and many
// facets' light meeting there makes the bright lines, few the dark. Nothing is invented: the net under the waves is
// the waves' own, moving with them.
//
// A slice's texel (u, v) is the point at its depth that sunlight entering a flat surface at (u, v) would reach, so the
// pattern of every slice stands over where its light came in, and a ray down through the slices meets shafts running
// along the sun's way in. Light 1 = what a flat surface lets in.
//   CSClear    the tallies to 0 (once, when made)
//   CSSplat    one thread per facet: its light into every slice, bilinear, as fixed-point tallies
//   CSResolve  the tallies as light into mip 0, and back to 0 for the next frame
//   CSMip      each next mip, a Gaussian of the one above: the reader averages its footprint by mip
// Docs: .agent/knowledge/ocean_system/underwater.md "The light under the waves"

#pragma kernel CSClear
#pragma kernel CSSplat
#pragma kernel CSResolve
#pragma kernel CSMip

cbuffer PushConstants : register(b3)
{
    uint TallyUAVIdx;       // RWTexture2DArray<uint>: per slice texel, the light landed there (WATER_LIGHT_ONE = a flat surface's)
    uint LightUAVIdx;       // RWTexture2DArray<float>: the mip this dispatch writes
    uint SourceIdx;         // Texture2DArray<float>: the mip above it (CSMip)
    uint OceanDataIdx;      // StructuredBuffer<OceanData> (ocean_surf.hlsli): the sea; 0 = a lake's bands below
    uint SlopeIdx;          // a lake: the FFT slope maps (Texture2DArray), 0 = flat
    uint BandA;             // a lake: its two ripple bands (WaterBody), slices of the slope maps...
    uint BandB;
    float TileScaleA;       // ...their 1 / tile (m) over RippleSize
    float TileScaleB;
    float RippleStrength;   // ...and what their slopes are multiplied by
    float PlaneY;           // a lake: its level (world)
    uint RipplesIdx;        // a lake: WaterRipples (0 = still); the sea's come in its OceanData
    float RipplesOriginX;
    float RipplesOriginZ;
    float RipplesSpan;
    uint ShadowMapIdx;      // the sun's cascades (Texture2DArray); 0 = none this frame
    uint CascadeBufferIdx;  // StructuredBuffer<CascadeData>
    uint CascadeCount;
    uint Size;              // texels a side of the mip this dispatch writes (CSSplat: of mip 0, one facet each)
    float OriginX;          // the window's corner (world xz)
    float OriginZ;
    float Texel;            // metres a texel of mip 0
    float ToSunX;           // toward the sun (unit)
    float ToSunY;
    float ToSunZ;
};

#include "common.fx"
#include "sky_common.fx"
#include "ocean_surf.hlsli"
#include "water_ripples.hlsli"
#include "underwater.hlsli"

SamplerComparisonState CausticShadowSampler : register(s3);   // comparison, less-equal (standard Z shadow maps)

#define WATER_IOR 1.333
#define WATER_LIGHT_ONE 1024.0      // a flat surface's light in a texel, in tally units

[numthreads(8, 8, 1)]
void CSClear(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= Size || id.y >= Size)
        return;
    RWTexture2DArray<uint> tally = ResourceDescriptorHeap[TallyUAVIdx];
    tally[id] = 0;
}

// The sun's shadow at a place on the surface: the first cascade that holds it, one bilinear comparison. 1 outside
// every cascade and without shadow maps
float SurfaceShadow(float3 worldPos)
{
    if (ShadowMapIdx == 0 || CascadeBufferIdx == 0)
        return 1.0;
    StructuredBuffer<CascadeData> cascades = ResourceDescriptorHeap[CascadeBufferIdx];
    Texture2DArray<float> shadowMap = ResourceDescriptorHeap[ShadowMapIdx];
    float viewDepth = mul(float4(worldPos, 1.0), View).z;
    for (uint c = 0; c < CascadeCount; c++)
    {
        CascadeData cd = cascades[c];
        if (viewDepth > cd.SplitDistances.y)
            continue;
        float4 p = mul(float4(worldPos, 1.0), cd.VP);
        float2 uv = p.xy * float2(0.5, -0.5) + 0.5;
        if (any(uv < 0.0) || any(uv > 1.0))
            continue;
        // 0.2 m toward the light: the waves' own crests are not in the cascades, only what stands over them
        float zPerMetre = length(float3(cd.VP._13, cd.VP._23, cd.VP._33));
        return shadowMap.SampleCmpLevelZero(CausticShadowSampler, float3(uv, c), p.z - 0.2 * zPerMetre);
    }
    return 1.0;
}

// What of the sun's light gets through a surface whose normal makes cos θ with the way to the sun (1 − Schlick's
// Fresnel from the air, F0 0.02)
float Transmitted(float cosTheta)
{
    float m = 1.0 - saturate(cosTheta);
    float m2 = m * m;
    return 1.0 - (0.02 + 0.98 * m2 * m2 * m);
}

[numthreads(8, 8, 1)]
void CSSplat(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= Size || id.y >= Size)
        return;
    float2 origin = float2(OriginX, OriginZ);
    float2 xz = origin + (float2(id.xy) + 0.5) * Texel;

    // The facet: where the surface draws this texel's point (displaced) and its slope, at the window's texel size
    float3 disp = 0;
    float2 slope = 0;
    float planeY = PlaneY;
    if (OceanDataIdx != 0)
    {
        StructuredBuffer<OceanData> oceans = ResourceDescriptorHeap[OceanDataIdx];
        OceanData ocean = oceans[0];
        planeY = ocean.OceanPlaneY;
        Texture2DArray<float4> dispTex = ResourceDescriptorHeap[ocean.DisplacementSRV];
        Texture2DArray<float4> slopeTex = ResourceDescriptorHeap[ocean.SlopeSRV];
        StructuredBuffer<float> tileScales = ResourceDescriptorHeap[ocean.TileScalesSRV];
        float bandSize, h, elements;
        dispTex.GetDimensions(bandSize, h, elements);
        OceanShore shore = ShoreAt(ocean, xz);
        [loop]
        for (uint i = 0; i < ocean.NumBands; ++i)
        {
            float scale = tileScales[i];
            float atten = BandShoreAtten(shore.waveAtten, shore.shoreDepth, scale);
            float2 uv = RotateUV(xz, BandAngles[i]) * scale;
            // A band's texels under one of the window's: what is finer averages out (its slopes, as the moments' mean)
            float mip = log2(max(1.0, Texel * scale * bandSize));
            float3 d = dispTex.SampleLevel(OceanSampler, float3(uv, i), mip).xyz;
            d.xz = RotateUV(d.xz, -BandAngles[i]);
            disp += d * atten;
            float2 m = slopeTex.SampleLevel(OceanSampler, float3(uv, i), mip).xy;
            slope += RotateUV(m, -BandAngles[i]) * (ocean.NormalAtten * atten);
        }
        disp *= ocean.DisplacementAtten;
        float rippleHeight, rippleFoam;
        slope += RippleSlope(ocean.RipplesSRV, ocean.RipplesOrigin, ocean.RipplesSpan, xz + disp.xz, rippleHeight, rippleFoam);
    }
    else
    {
        if (SlopeIdx != 0)
        {
            Texture2DArray<float4> slopeTex = ResourceDescriptorHeap[SlopeIdx];
            float bandSize, h, elements;
            slopeTex.GetDimensions(bandSize, h, elements);
            float2 uvA = xz * TileScaleA, uvB = xz * TileScaleB + 0.37;
            float mipA = log2(max(1.0, Texel * TileScaleA * bandSize));
            float mipB = log2(max(1.0, Texel * TileScaleB * bandSize));
            slope += slopeTex.SampleLevel(OceanSampler, float3(uvA, BandA), mipA).xy * RippleStrength;
            slope += slopeTex.SampleLevel(OceanSampler, float3(uvB, BandB), mipB).xy * RippleStrength;
        }
        float rippleHeight, rippleFoam;
        slope += RippleSlope(RipplesIdx, float2(RipplesOriginX, RipplesOriginZ), RipplesSpan, xz, rippleHeight, rippleFoam);
    }

    // Its light: over its slant (cos θ per unit of ground: n·L / n.y), less what the surface sends back, none in a
    // shadow; against a flat surface's
    float3 L = float3(ToSunX, ToSunY, ToSunZ);
    float3 n = normalize(float3(-slope.x, 1.0, -slope.y));
    float cosI = dot(n, L);
    if (cosI <= 0.0 || L.y <= 0.0)
        return;
    float light = (cosI / n.y) / L.y * Transmitted(cosI) / Transmitted(L.y);
    light *= SurfaceShadow(float3(xz.x + disp.x, planeY + disp.y, xz.y + disp.z));
    if (light <= 0.0)
        return;

    // Bent in, and down: per metre of depth the light moves `bent` sideways, a flat surface's `flat`; a slice's texel
    // is where flat light would have come in, so the facet's light lands at base + depth × (bent − flat) there
    float3 T = refract(-L, n, 1.0 / WATER_IOR);
    float3 T0 = refract(-L, float3(0.0, 1.0, 0.0), 1.0 / WATER_IOR);
    float2 bent = T.xz / max(-T.y, 0.05);
    float2 flat = T0.xz / max(-T0.y, 0.05);
    float2 base = xz + disp.xz + disp.y * bent;     // a crest lets its light down from higher: further along

    RWTexture2DArray<uint> tally = ResourceDescriptorHeap[TallyUAVIdx];
    float amount = light * WATER_LIGHT_ONE;
    [loop]
    for (uint s = 0; s < WATER_LIGHT_SLICES; s++)
    {
        float depth = WaterLightDepth(s);
        // Where the slice lies over the water (a trough deeper than it) its light is left as a flat surface's: the reader
        // takes the depths from the mean level and cannot tell, and left dark these places made a dark band in the water
        // wherever a ray ran near the surface toward the horizon
        float2 e = depth + disp.y > 0.0 ? base + depth * (bent - flat) : xz;
        float2 t = (e - origin) / Texel - 0.5;
        float2 i0 = floor(t);
        float2 f = t - i0;
        int2 c = int2(i0);
        if (any(c < -1) || any(c >= int2(Size, Size)))
            continue;
        float w[4] = { (1.0 - f.x) * (1.0 - f.y), f.x * (1.0 - f.y), (1.0 - f.x) * f.y, f.x * f.y };
        int2 o[4] = { int2(0, 0), int2(1, 0), int2(0, 1), int2(1, 1) };
        [unroll]
        for (uint k = 0; k < 4; k++)
        {
            int2 at = c + o[k];
            uint add = (uint)(w[k] * amount + 0.5);
            if (add > 0 && all(at >= 0) && all(at < int2(Size, Size)))
                InterlockedAdd(tally[uint3(at, s)], add);
        }
    }
}

[numthreads(8, 8, 1)]
void CSResolve(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= Size || id.y >= Size)
        return;
    RWTexture2DArray<uint> tally = ResourceDescriptorHeap[TallyUAVIdx];
    RWTexture2DArray<float> light = ResourceDescriptorHeap[LightUAVIdx];
    uint v = tally[id];
    tally[id] = 0;
    light[id] = v / WATER_LIGHT_ONE;
}

#define MIP_SIGMA 1.3

[numthreads(8, 8, 1)]
void CSMip(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= Size || id.y >= Size)
        return;
    Texture2DArray<float> source = ResourceDescriptorHeap[SourceIdx];
    RWTexture2DArray<float> light = ResourceDescriptorHeap[LightUAVIdx];
    // A Gaussian over 8 x 8 of the mip above (sigma MIP_SIGMA of its texels), so the mip holds nothing finer than about
    // two of its own texels. Box-filtered (the mean of the 2 x 2 under it) or even tent-filtered, a mip kept detail at its
    // own texels' scale, and read bilinearly its texels' edges showed in the shafts as a lattice of creases
    int2 last = int2(Size * 2 - 1, Size * 2 - 1);
    float2 centre = float2(id.xy) * 2.0 + 0.5;      // the output texel's centre among the source texels
    float sum = 0.0, total = 0.0;
    [unroll] for (int y = -3; y <= 4; y++)
    [unroll] for (int x = -3; x <= 4; x++)
    {
        int2 q = int2(id.xy) * 2 + int2(x, y);
        float2 off = float2(q) - centre;
        float w = exp(-dot(off, off) / (2.0 * MIP_SIGMA * MIP_SIGMA));
        sum += w * source.Load(int4(clamp(q, 0, last), id.z, 0));
        total += w;
    }
    light[id] = sum / total;
}
