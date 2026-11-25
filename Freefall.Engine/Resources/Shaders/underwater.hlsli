// ────────────────────────────────────────────────
// Seen from in the water: the light through it and the surface from below. Shared by the underwater pass
// (underwater_cs.hlsl, Graphics/Underwater.cs) and the water surfaces drawn from under them (water.fx, ocean.fx), so the
// fog the view fades into and the mirror past Snell's window are the same water.
// Docs: .agent/knowledge/ocean_system/underwater.md
// ────────────────────────────────────────────────
#ifndef UNDERWATER_HLSLI
#define UNDERWATER_HLSLI

// What d metres of water let through: the Beer-Lambert the surfaces show their bed through from above (water_common.fx
// GetWaterColumn), ShallowColor per Visibility and e^-1.5 a Visibility: at one Visibility the bed is tinted and mostly gone
float3 WaterTransmittance(float d, float3 shallowColor, float visibility)
{
    float x = max(d, 0.0) / max(0.01, visibility);
    return pow(max(shallowColor, 0.02), x) * exp(-1.5 * x);
}

// The daylight left at a depth under the surface: it comes down from all of the sky and is scattered on the way, so it
// fades more slowly with depth than a view through the same water (UNDERWATER_DOWN of the rate)
#define UNDERWATER_DOWN 0.5
float3 WaterDaylightAt(float depth, float3 shallowColor, float visibility)
{
    return WaterTransmittance(depth * UNDERWATER_DOWN, shallowColor, visibility);
}

// The water's own light at a depth, seen along dir (camera-relative, unit): what the view fades into. The daylight that
// gets in, scattered toward the eye by the water itself: brighter the more of it there is (the visibility is short because
// the water scatters), brighter looking up toward the light and darker looking down, dimmed by the water over it. Its hue
// is the water's deep colour's (WaterColor / OceanColor), its strength not: that colour is the little light deep water
// sends back up out of it (the surface's scatter), far less than the glow inside it
// Its hue is the deep colour's, square-rooted and 40 % toward grey: the deep colours are strongly tinted (a lake's teal, the
// sea's blue) and as they were the water inside glowed a swimming pool's cyan
#define UNDERWATER_GLOW 0.05
#define UNDERWATER_GREY 0.4
float3 WaterInscatter(float3 waterColor, float3 sunRadiance, float sunUp, float3 skyAmbient, float depth, float3 dir,
                      float3 shallowColor, float visibility)
{
    float3 hue = sqrt(waterColor / max(max(waterColor.r, max(waterColor.g, waterColor.b)), 1e-4));
    hue = lerp(hue, dot(hue, float3(0.2126, 0.7152, 0.0722)), UNDERWATER_GREY);
    float3 daylight = sunRadiance * (0.3 + 0.7 * sunUp) + skyAmbient;
    float look = lerp(0.35, 1.6, saturate(dir.y * 0.5 + 0.5));
    return hue * daylight * (UNDERWATER_GLOW * look) * WaterDaylightAt(depth, shallowColor, visibility);
}

// A water surface seen from under it (the eye in the water). Inside Snell's window, ~48.6° round the upward normal as seen
// from the water, the air above shows through, bent; past it the surface is a perfect mirror of the water below (total
// internal reflection). The Fresnel from the water's side reaches 1 at the window's rim, so it closes without a hard edge.
//   N: the surface's normal (up, out of the water); V: from the surface to the eye (down into the water)
//   above: what the air above shows along the bent ray; water: the water's own light just under the surface
float3 WaterUnderside(float3 N, float3 V, float3 above, float3 water)
{
    float cosI = saturate(dot(-N, V));
    float sinT2 = 1.7689 * (1.0 - cosI * cosI);     // (1.33 sin θi)²: past 1 no light gets out
    float cosT = sqrt(saturate(1.0 - sinT2));
    float F = sinT2 >= 1.0 ? 1.0 : 0.02 + 0.98 * pow(1.0 - cosT, 5.0);
    return lerp(above, water, F);
}

// The light under the waves (Graphics/WaterCaustics.cs, water_caustics_cs.hlsl): the sunlight the surface's real waves
// let down, in slices at fixed depths under its mean level, close together near it where the light focuses fast and
// further apart down where it has spread. C#: WaterCaustics.Slices
#define WATER_LIGHT_SLICES 12
#define WATER_LIGHT_FIRST 0.3       // the first slice's depth (m)
#define WATER_LIGHT_POWER 1.8       // slice s at FIRST (s + 1)^POWER: 0.3, 1.0, 2.2, 3.6, 5.4, 7.6, 10, 12.8, 15.8, 19, 22.6, 26.4 m
float WaterLightDepth(float s)
{
    return WATER_LIGHT_FIRST * pow(s + 1.0, WATER_LIGHT_POWER);
}
// The slice (fractional) at a depth: −1 at the surface, where the light is a flat surface's everywhere
float WaterLightSlice(float depth)
{
    return pow(max(depth, 0.0) / WATER_LIGHT_FIRST, 1.0 / WATER_LIGHT_POWER) - 1.0;
}

// This frame's water at the camera (Graphics/Underwater.cs Frame, 144 bytes): the underwater pass's, and the particles'
// while the eye is under (Underwater.FrameSrv, particle_draw.fx UnderwaterParticle)
struct UnderwaterFrame
{
    float2 Slope;           // how the surface rises per metre of x and z near the camera
    float SurfaceY;         // its height over the camera's xz (world)
    uint Sea;               // 1: the sea's, from the probe's first place instead
    float3 ShallowColor;    // the water's look (WaterBody.ShallowColor / OceanRenderer.ShallowColor)
    float Visibility;       // metres (WaterBody.Visibility / OceanRenderer.ShoreFadeDepth)
    float3 WaterColor;      // its deep colour (WaterBody.WaterColor / OceanRenderer.OceanColor)
    float Caustics;         // EngineSettings.UnderwaterCaustics
    float3 SunDirection;    // the way the directional light travels
    float SunUp;            // how high it stands (−SunDirection.y, ≥ 0)
    float3 SunColor;
    float SunIntensity;     // × SunLightScale: pre-exposed E / π, as the water shaders take it
    uint DepthSrv;          // the hardware depth, with the water in it (reverse Z: 0 = sky)
    uint NormalsSrv;        // the G-buffer's world normals
    uint ProbeCount;
    uint OceanData;         // StructuredBuffer<OceanData> of this frame (OceanRenderer.SurfDataSrv); 0 = no sea
    uint LinearDepthSrv;    // the opaque scene's view depth (0 = sky): where the full depth is nearer, the water was drawn
    float Shafts;           // EngineSettings.UnderwaterShafts
    uint LightSrv;          // the light under the waves (WaterCaustics: Texture2DArray<float>, WATER_LIGHT_SLICES, mips); 0 = none
    float LightTexel;       // metres a texel of its mip 0
    float2 LightOrigin;     // its window's corner (world xz)
    float2 SunShear;        // how far sunlight entering a flat surface goes sideways per metre down (xz)
    float LightPlaneY;      // the level its depths count from (world: the sea's mean, a lake's level)
    float LightSpan;        // metres its window spans
    float LightMips;
    float Motes;            // EngineSettings.UnderwaterMotes: the specks floating in the water (CSMotes), 0 = none
};

#endif
