// The surface the sky sees at a place: what the falling rain ends on, and where its splashes stand. The highest of the
// meshes in the sky captures' top-down slice (a roof, a street, a crown, a lake's or a river's surface: SkyCapture), the
// terrain, and the sea with its waves from the field of its heights round the camera (Graphics/SeaField.cs).
// Everything it reads is handed in (WeatherSurface), so any compute pass can use it: the rain field
// (rain_field_cs.hlsl). particle_compute.hlsl still has its own copies of these (its emitters' weather), from before the
// rain became a field. Docs: .agent/knowledge/atmospheric_effects/weather.md §3.

#ifndef WEATHER_SURFACE_HLSLI
#define WEATHER_SURFACE_HLSLI

#include "ocean_surf.hlsli"
#include "terrain_grid.hlsli"
#include "terrain_pages.hlsli"

#define SEA_FIELD_CELLS 128         // points a side of each of the field's two grids (SeaField.Cells)
#define SEA_FIELD_CELL 0.5          // metres between the near grid's points (SeaField.Cell): 64 m across
#define SEA_FIELD_FAR_CELL 2.0      // and the far grid's (SeaField.FarCell): 256 m across, the swell without the chop
#define SEA_NONE -1e30              // a point where there is no sea

struct WeatherSurface
{
    row_major float4x4 ShelterVP;   // world -> the sky captures' top-down slice (SkyCapture.Shelter)
    uint ShelterDepth;              // Texture2DArray<float>: the captures' depth; 0 = not drawn yet
    uint ShelterSlice;              // its slice of the meshes under the sky
    uint WaterSlice;                // its slice of the lakes' and rivers' surfaces alone; 0 = none
    uint TerrainPages;              // the terrain's heights (terrain_pages.hlsli); 0 = none
    float3 TerrainOrigin;
    uint Ocean;                     // StructuredBuffer<OceanData>, the ocean drawn this frame; 0 = none
    float2 TerrainSize;
    float2 Eye;                     // the camera's xz: the sea's waves take the detail the ocean draws at that distance
    uint SeaField;                  // StructuredBuffer<float>: the sea's heights, the near grid then the far; 0 = none
    float2 SeaOrigin;               // world xz of the near grid's first point
    float2 SeaFarOrigin;            // and of the far grid's
};

// The sea's surface over a place with its waves, as the ocean draws it (the hulls' calm and the ships' waves left out):
// the point of its grid that ends up over xz is found by going back by its sideways displacement, three steps, as the
// underwater probe does (underwater_cs.hlsl SeaHeight). False where the sea does not reach (the sea mask, up a river from
// its mouth) or no ocean is drawn this frame
bool SeaHeightAt(uint oceanData, float2 eye, float2 xz, out float height)
{
    height = 0.0;
    if (oceanData == 0)
        return false;
    StructuredBuffer<OceanData> oceans = ResourceDescriptorHeap[oceanData];
    OceanData ocean = oceans[0];
    if (OutsideSea(ocean, xz))
        return false;
    float camDist = distance(eye, xz);
    float2 p = xz;
    float3 d = 0.0;
    [unroll]
    for (int k = 0; k < 3; k++)
    {
        OceanShore shore;
        SurfWave surf;
        d = OceanSurfaceDisplacement(ocean, p, camDist, shore, surf);
        p = xz - d.xz;
    }
    height = ocean.OceanPlaneY + d.y;
    return true;
}

// One grid of the sea's field at a place: bilinear between its points, the nearest point's where one of the four has no
// sea (a beach's edge). 0 = the place is off the grid, 1 = no sea there, 2 = the sea, at `height`
uint SeaGridAt(StructuredBuffer<float> field, uint first, float2 origin, float cell, float2 xz, out float height)
{
    height = 0.0;
    float2 t = (xz - origin) / cell;
    if (any(t < 0.0) || any(t >= SEA_FIELD_CELLS - 1.0))
        return 0u;
    uint2 i = (uint2)t;
    float2 f = t - (float2)i;
    uint at = first + i.y * SEA_FIELD_CELLS + i.x;
    float h00 = field[at], h10 = field[at + 1u];
    float h01 = field[at + SEA_FIELD_CELLS], h11 = field[at + SEA_FIELD_CELLS + 1u];
    if (min(min(h00, h10), min(h01, h11)) <= SEA_NONE * 0.5)
    {
        float nearest = f.y < 0.5 ? (f.x < 0.5 ? h00 : h10) : (f.x < 0.5 ? h01 : h11);
        if (nearest <= SEA_NONE * 0.5)
            return 1u;
        height = nearest;
        return 2u;
    }
    height = lerp(lerp(h00, h10, f.x), lerp(h01, h11, f.x), f.y);
    return 2u;
}

// The sea's height over a place from the field made this frame: the near grid where it reaches, the far one past it.
// 0 = off both (or there is no field), 1 = no sea there, 2 = the sea, at `height`
uint SeaFieldAt(WeatherSurface s, float2 xz, out float height)
{
    height = 0.0;
    if (s.SeaField == 0)
        return 0u;
    StructuredBuffer<float> field = ResourceDescriptorHeap[s.SeaField];
    uint here = SeaGridAt(field, 0u, s.SeaOrigin, SEA_FIELD_CELL, xz, height);
    if (here == 0u)
        here = SeaGridAt(field, SEA_FIELD_CELLS * SEA_FIELD_CELLS, s.SeaFarOrigin, SEA_FIELD_FAR_CELL, xz, height);
    return here;
}

// The surface the sky sees at a place (world xz), whichever is highest of the terrain, the sea and the meshes seen from
// above. Over a mesh's edge (its four texels more than 0.3 m apart) the nearest texel, else the four blended: a roof's
// slope keeps its splashes on it, an eave does not hang them in the air. False when nothing is known there.
// onSea: the sea is the highest there (the surface is its water)
bool SurfaceUnderSky(WeatherSurface s, float2 xz, out float height, out bool onSea)
{
    height = -1e9;
    onSea = false;
    bool found = false;
    if (s.TerrainPages != 0)
    {
        float2 uv = (xz - s.TerrainOrigin.xz) / s.TerrainSize;
        if (all(uv >= 0.0) && all(uv <= 1.0))
        {
            height = TerrainHeight(LoadTerrain(s.TerrainPages), xz);
            found = true;
        }
    }
    // The sea where it reaches, with its waves: from the field, or off it the waves themselves
    float sea;
    uint seaHere = SeaFieldAt(s, xz, sea);
    if (seaHere == 0u)
        seaHere = SeaHeightAt(s.Ocean, s.Eye, xz, sea) ? 2u : 1u;
    if (seaHere == 2u)
    {
        height = max(height, sea);
        found = true;
    }
    if (s.ShelterDepth != 0)
    {
        // Looking down the depth depends on y alone: height = (depth - depth at y 0) / VP._23
        float4 clip0 = mul(float4(xz.x, 0.0, xz.y, 1.0), s.ShelterVP);
        float2 uv = float2(clip0.x * 0.5 + 0.5, 0.5 - clip0.y * 0.5);
        if (all(uv >= 0.0) && all(uv < 1.0))
        {
            Texture2DArray<float> depths = ResourceDescriptorHeap[s.ShelterDepth];
            uint w, h, n;
            depths.GetDimensions(w, h, n);
            float2 t = uv * float2(w, h) - 0.5;
            int2 i = (int2)floor(t);
            float2 f = t - i;
            int2 hi = int2(w, h) - 1;
            float d00 = depths.Load(int4(clamp(i, 0, hi), s.ShelterSlice, 0));
            float d10 = depths.Load(int4(clamp(i + int2(1, 0), 0, hi), s.ShelterSlice, 0));
            float d01 = depths.Load(int4(clamp(i + int2(0, 1), 0, hi), s.ShelterSlice, 0));
            float d11 = depths.Load(int4(clamp(i + int2(1, 1), 0, hi), s.ShelterSlice, 0));
            float invY = 1.0 / s.ShelterVP._23;
            float4 hs = (float4(d00, d10, d01, d11) - clip0.z) * invY;
            float mesh;
            if (max(max(hs.x, hs.y), max(hs.z, hs.w)) - min(min(hs.x, hs.y), min(hs.z, hs.w)) < 0.3)
                mesh = lerp(lerp(hs.x, hs.y, f.x), lerp(hs.z, hs.w, f.x), f.y);
            else
                mesh = f.y < 0.5 ? (f.x < 0.5 ? hs.x : hs.y) : (f.x < 0.5 ? hs.z : hs.w);
            // A cleared texel (depth 1) is the captured box's floor: nothing there
            if (min(min(d00, d10), min(d01, d11)) < 1.0)
            {
                height = max(height, mesh);
                found = true;
            }
        }
    }
    onSea = seaHere == 2u && height <= sea + 1e-3;
    return found;
}

// The highest mesh over a place in the top-down slice, from one texel, unblended: for walking along a slanted way, where
// a wall is a step in it. Very low where the slice holds nothing there or does not reach
float MeshTopAt(WeatherSurface s, float2 xz)
{
    if (s.ShelterDepth == 0)
        return -1e9;
    float4 clip0 = mul(float4(xz.x, 0.0, xz.y, 1.0), s.ShelterVP);
    float2 uv = float2(clip0.x * 0.5 + 0.5, 0.5 - clip0.y * 0.5);
    if (any(uv < 0.0) || any(uv >= 1.0))
        return -1e9;
    Texture2DArray<float> depths = ResourceDescriptorHeap[s.ShelterDepth];
    uint w, h, n;
    depths.GetDimensions(w, h, n);
    float depth = depths.Load(int4(int2(uv * float2(w, h)), s.ShelterSlice, 0));
    return depth < 1.0 ? (depth - clip0.z) / s.ShelterVP._23 : -1e9;
}

// Whether a surface at `height` over a place is a lake's or a river's: the captures' water slice holds their surfaces
// alone (SkyCapture.DrawWaters, drawn with the shelter slice: the same view), and a surface within `within` metres of it
// is the water
bool LakeOrRiverAt(WeatherSurface s, float2 xz, float height, float within)
{
    if (s.WaterSlice == 0 || s.ShelterDepth == 0)
        return false;
    float4 clip = mul(float4(xz.x, height, xz.y, 1.0), s.ShelterVP);
    float2 uv = float2(clip.x * 0.5 + 0.5, 0.5 - clip.y * 0.5);
    if (any(uv < 0.0) || any(uv >= 1.0))
        return false;
    Texture2DArray<float> depths = ResourceDescriptorHeap[s.ShelterDepth];
    uint w, h, n;
    depths.GetDimensions(w, h, n);
    float water = depths.Load(int4(int2(uv * float2(w, h)), s.WaterSlice, 0));
    // A cleared texel (depth 1): no water there. Looking down, the depth grows by -VP._23 a metre
    return water < 1.0 && abs((water - clip.z) / s.ShelterVP._23) < within;
}

#endif
