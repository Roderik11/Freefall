// ground_shape.hlsli — the shape of the land in the colour of what lies and grows on it. Shared by the terrain
// surface (gputerrain.fx) and the decorators standing on it (grass_compute.hlsl, per instance), so the grass in a
// hollow darkens like the bare ground of the hollow next to it and the pattern runs on past the decoration radius.
// Both read it as the paint's page bake left it (terrain_paint.hlsli PaintShape, baked by terrain_splat_bake.hlsl with
// GroundShape below) and compute it only where there is none: computed per pixel its nine heights 6 and 24 m apart were
// 0.5 ms of a TestWorld view's terrain in scattered reads (2026-11-16).

#ifndef GROUND_SHAPE_HLSLI
#define GROUND_SHAPE_HLSLI

#include "terrain_pages_near.hlsli"   // includes terrain_pages.hlsli; TerrainHeight01Near

// How far the ground at a place lies below (+) or above (-) its surroundings, in metres: the mean height of a ring
// of four points 'radius' samples away minus the height here. Hollows and gullies come out positive, ridges negative.
float GroundCavity(TerrainPagesParams t, float2 worldXZ, float radius)
{
    float d = radius * t.Spacing;
    float ring = TerrainHeight01(t, worldXZ + float2(d, 0))
               + TerrainHeight01(t, worldXZ - float2(d, 0))
               + TerrainHeight01(t, worldXZ + float2(0, d))
               + TerrainHeight01(t, worldXZ - float2(0, d));
    return (ring * 0.25 - TerrainHeight01(t, worldXZ)) * t.MaxHeight;
}

// The ring's four heights for GroundShape (its sum)
float GroundRing(TerrainPagesParams t, TerrainPageCursor c, float2 worldXZ, float radius, SamplerState anySampler)
{
    float d = radius * t.Spacing;
    return TerrainHeight01Near(t, c, (worldXZ + float2(d, 0) - t.Origin.xz) / t.Spacing, anySampler)
         + TerrainHeight01Near(t, c, (worldXZ - float2(d, 0) - t.Origin.xz) / t.Spacing, anySampler)
         + TerrainHeight01Near(t, c, (worldXZ + float2(0, d) - t.Origin.xz) / t.Spacing, anySampler)
         + TerrainHeight01Near(t, c, (worldXZ - float2(0, d) - t.Origin.xz) / t.Spacing, anySampler);
}

// Rings at ~6 m (gullies, crevices in rock) and ~24 m (hollows between hills), with a 1 m sample spacing; about +-1 for
// a metre or two of relief. GroundCavity's sums, the same to the bit, for a fifth of the reads
// (terrain_pages_near.hlsli TerrainHeight01Near): the nine heights share the centre's page-table read where they lie in
// its page, and each is one gather. Any sampler.
float GroundShape(TerrainPagesParams t, float2 worldXZ, SamplerState anySampler)
{
    float2 s = (worldXZ - t.Origin.xz) / t.Spacing;
    TerrainPageCursor c = TerrainCursorAt(t, s);
    float here = TerrainHeight01Near(t, c, s, anySampler);
    return (GroundRing(t, c, worldXZ, 6.0, anySampler) * 0.25 - here) * t.MaxHeight * 0.8
         + (GroundRing(t, c, worldXZ, 24.0, anySampler) * 0.25 - here) * t.MaxHeight * 0.25;
}

// Colour multiplier for a GroundShape value: hollows collect shade, damp and soil and read darker and lusher, ridges
// and crests dry out and catch the light. 'growing' 0 = rock (only darker and lighter), 1 = ground that grows.
float3 GroundShapeTint(float shape, float growing)
{
    float hollow = saturate(shape), crest = saturate(-shape);
    float3 tint = lerp(1.0.xxx, lerp(0.66.xxx, float3(0.62, 0.7, 0.62), growing), hollow);
    tint *= lerp(1.0.xxx, lerp(1.17.xxx, float3(1.16, 1.12, 1.06), growing), crest);
    return tint;
}

// Per-instance ground tint as DecoInstance carries it: three 9-bit channels over 0..2. The five bits above them hold
// what winter has done to the plant (grass_compute.hlsl PlantWinterAt): how far it has withered in 3 bits and how much
// frost sits on it in 2. Few levels, so the spawn rounds each plant up or down by `dither` (0..1, the plant's own): a
// meadow's mix of plants carries the gradient
uint PackGroundTint(float3 tint, float wither, float frost, float dither)
{
    uint3 q = (uint3)round(saturate(tint * 0.5) * 511.0);
    uint w = (uint)min(floor(saturate(wither) * 7.0 + dither), 7.0);
    uint f = (uint)min(floor(saturate(frost) * 3.0 + frac(dither * 7.13)), 3.0);
    return q.x | (q.y << 9) | (q.z << 18) | (w << 27) | (f << 30);
}

uint PackGroundTint(float3 tint)
{
    return PackGroundTint(tint, 0.0, 0.0, 0.0);
}

float3 UnpackGroundTint(uint packed)
{
    return float3(packed & 511, (packed >> 9) & 511, (packed >> 18) & 511) * (2.0 / 511.0);
}

// The plant's winter: x how far it has withered, y how much frost sits on it, both 0..1
#define PLANT_WINTER_BITS 0xF8000000u
float2 UnpackPlantWinter(uint packed)
{
    return float2(float((packed >> 27) & 7) / 7.0, float(packed >> 30) / 3.0);
}

// A plant's colour in winter. Withered, it keeps its light and dark and loses its green to a muted straw, a little
// paler than it was alive (a golden straw read as a wheat field: scattering_and_culling.md 10.6). Frost and snow sit on
// its upper part first (`up` 0 at the root .. 1 at the tip) and never whiten it whole: a stalk in the snow stays a stalk
float3 WinterColour(float3 colour, float2 winter, float up)
{
    float lum = dot(colour, float3(0.2126, 0.7152, 0.0722));
    float3 straw = lum * 1.7 * float3(1.16, 0.985, 0.69);
    colour = lerp(colour, straw, winter.x);
    float white = winter.y * 0.7 * smoothstep(0.15, 0.9, up);
    return lerp(colour, float3(0.78, 0.8, 0.84), white);
}

#endif // GROUND_SHAPE_HLSLI
