// The cold by place (Graphics/ClimateMap.cs): the biomes' climates laid over the terrain, and the snow that lies by the
// freezing level of the place it lies at, not the camera's. Whoever reads it passes the three constants its own way
// (the decal pass's frame, the grass's params, the water's effect parameters):
//   map   ClimateMap.Srv: Texture2D RGBA16F over the terrain: the place's freezing level (m above sea level) at the depth
//         of winter (r) and the height of summer (g), the metres its spells move it by (b), and 1 + the cover its snow
//         stands at (a: the climates' StandingSnow; under 1 = not written); 0 = no map
//   rect  ClimateMap.Rect: the map's corner in world xz, and 1 / its size each way; without a map its x is 1 + the
//         cover the snow stands at everywhere
//   now   ClimateMap.Now: with a map the season (0 winter .. 1 summer), the spell (-1 .. 1) and the metres a held preset
//         or a weather zone moves the freezing level by; without one 0, 0 and the freezing level itself
// Docs: .agent/knowledge/atmospheric_effects/weather.md, 6c.
#ifndef CLIMATE_HLSLI
#define CLIMATE_HLSLI

#define SNOW_MELT_DEPTH 300.0       // Weather.MeltDepth: metres under the freezing level over which falling snow melts
#define SNOW_STANDS_OVER 250.0      // Weather.StandsOver: metres over the freezing level at which the standing snow is whole
#define SNOW_STANDS_AT 0.7          // Weather.StandsAt: the cover the standing snow reaches where the map or the rectangle does not say it
#define SNOW_LINGERS_UNDER 1000.0   // Weather.LingersUnder: metres under it down to which some of it still lies
#define SNOW_PATCH_LEVEL 500.0      // Weather.PatchLevel: the most the patches move the freezing level (m)
#define SNOW_DEPTH 0.5              // metres a whole cover lies deep: how far up it buries what stands in it (grass_compute.hlsl)

// The freezing level at a place (world xz), m above sea level (ClimateMap.FreezingLevelAt), and the cover the snow
// stands at there where it is cold enough (ClimateMap.StandingAt: its climates' StandingSnow)
float ClimateFreezingLevel(uint map, float4 rect, float3 now, SamplerState linearClamp, float2 xz, out float standsAt)
{
    if (map == 0u)
    {
        standsAt = rect.x >= 1.0 ? rect.x - 1.0 : SNOW_STANDS_AT;
        return now.z;
    }
    Texture2D<float4> levels = ResourceDescriptorHeap[map];
    float4 m = levels.SampleLevel(linearClamp, (xz - rect.xy) * rect.zw, 0);
    standsAt = m.a >= 1.0 ? m.a - 1.0 : SNOW_STANDS_AT;
    return lerp(m.r, m.g, now.x) + m.b * now.y + now.z;
}

// Value noise over the plane, -1..1, from an integer hash of the lattice (never a sine hash on world coordinates);
// Weather.PatchNoise is the same, bit for bit in the hash
float ClimateNoise(float2 p)
{
    float2 cell = floor(p);
    float2 t = p - cell;
    t = t * t * (3.0 - 2.0 * t);
    int2 c = int2(cell);
    float4 corners;
    for (int k = 0; k < 4; k++)
    {
        int2 q = c + int2(k & 1, k >> 1);
        uint h = (uint)q.x * 0x9E3779B1u ^ (uint)q.y * 0x85EBCA77u;
        h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12; h *= 0x297A2D39u; h ^= h >> 15;
        corners[k] = float(h & 0xFFFFFFu) / 16777215.0 * 2.0 - 1.0;
    }
    return lerp(lerp(corners.x, corners.y, t.x), lerp(corners.z, corners.w, t.x), t.y);
}

// What the lie of the land does to where snow stays, as metres on the freezing level: patches some 200 m and 60 m
// across (hollows and shaded sides keep it, open backs lose it), so where the snow gives out, at a cold land's edge or
// up a mountain, it breaks into fields and patches instead of ending at a line (Weather.SnowPatches)
float SnowPatches(float2 xz)
{
    return 0.7 * SNOW_PATCH_LEVEL * ClimateNoise(xz / 220.0) + 0.3 * SNOW_PATCH_LEVEL * ClimateNoise(xz / 60.0 + 37.3);
}

// How much snow lies at a height whose place has this freezing level, 0..1, of what the weather has laid of late
// (Weather.SnowLying): it stands at `standsAt` (its climate's StandingSnow) from SNOW_STANDS_OVER above the freezing
// level and gives out down to SNOW_LINGERS_UNDER below it (what lingers into the thaw: wide, since a land's cold ends
// within a kilometre here where the real one takes a hundred); what was laid lies where what falls there is snow
float SnowLying(float height, float freezingLevel, float laid, float standsAt)
{
    float standing = standsAt * smoothstep(-SNOW_LINGERS_UNDER, SNOW_STANDS_OVER, height - freezingLevel);
    float cold = saturate(2.0 * (height - (freezingLevel - SNOW_MELT_DEPTH)) / SNOW_MELT_DEPTH);
    // The fresh snow on top of what stands, filling what that left open: a fall shows from its first minute (with
    // max() a cold land's standing cover did not change until the fall had laid more than that, two minutes in)
    return standing + (1.0 - standing) * laid * cold;
}

// The snow cover at a world place. uniformCover: the cover is set by hand (Settings, OverrideWeatherSurfaces) and
// `laid` is it, everywhere.
// winter: how far the cold has taken what grows there, 0 (the growing season) .. 1 (frost: the grass is straw). It comes
// on over the same SNOW_LINGERS_UNDER below the freezing level that the first snow lingers in, so a land yellows as its
// snow patches appear, and a land frozen all year never greens. Under a cover set by hand it follows the cover
float SnowCoverAt(uint map, float4 rect, float3 now, SamplerState linearClamp, float3 world, float laid, bool uniformCover,
                  out float winter)
{
    if (uniformCover)
    {
        winter = saturate(laid * 4.0);
        return laid;
    }
    float standsAt;
    float level = ClimateFreezingLevel(map, rect, now, linearClamp, world.xz, standsAt);
    // The patches only where they can change anything: between whole and none
    float over = world.y - level;
    if (over > -SNOW_LINGERS_UNDER - SNOW_PATCH_LEVEL && over < SNOW_STANDS_OVER + SNOW_PATCH_LEVEL)
        level += SnowPatches(world.xz);
    winter = smoothstep(-SNOW_LINGERS_UNDER, 0.0, world.y - level);
    return SnowLying(world.y, level, laid, standsAt);
}

float SnowCoverAt(uint map, float4 rect, float3 now, SamplerState linearClamp, float3 world, float laid, bool uniformCover)
{
    float winter;
    return SnowCoverAt(map, rect, now, linearClamp, world, laid, uniformCover, winter);
}

// How far one plant has withered in a place's winter (SnowCoverAt's): they turn one by one as it comes on, each by its
// own `vary` (0..1). 0.5 is the mean of them, for the ground under the plants (gputerrain.fx)
float PlantWither(float winter, float vary)
{
    return smoothstep(0.0, 1.0, saturate(winter * 1.5 - 0.5 * vary));
}

#endif
