// The camera in the water (Graphics/Underwater.cs), on the HDR composite after the forward pass has drawn the water and
// before the glass and particles. A pixel is under water when its point on the near plane is under the surface near the
// camera (a level lake, a river's slope, the sea's waves measured at the camera by CSProbe): there
//   - what it sees fades into the water's own light over the way through the water (underwater.hlsli: the same water
//     the surfaces show from above), to the scene or to the surface drawn from below, or to where the ray leaves the
//     water where nothing was drawn;
//   - what lies under the surface gets the daylight the water above it lets down, and the sun's play over it (caustics);
//   - where the near plane crosses the surface (the eye half in) a thin dark meniscus marks the waterline.
// CSProbe: the sea's height and slope at a few places (the camera's first), from the ocean's own displacement
// (ocean_surf.hlsli), for this pass and, read back, for swimmers (Components/Water.cs).
// CSShafts: the light shafts at half the resolution, before CSUnderwater, which adds them.
// CSMotes: the specks floating in the water round the eye, after CSUnderwater over what it made.
// Docs: .agent/knowledge/ocean_system/underwater.md

#pragma kernel CSUnderwater
#pragma kernel CSProbe
#pragma kernel CSMotes
#pragma kernel CSMoteClear
#pragma kernel CSShafts

cbuffer PushConstants : register(b3)
{
    uint FrameIdx;          // StructuredBuffer<UnderwaterFrame>: [0]
    uint PlacesIdx;         // StructuredBuffer<float4>: the probe's places (xz)
    uint ProbeUAVIdx;       // RWStructuredBuffer<float4>: per place the sea's height, its slope over x and z, 1
    uint CompositeUAVIdx;   // RWTexture2D<float4>: the HDR composite, pre-exposed
    uint MoteMaskUAVIdx;    // RWTexture2D<unorm float>: where CSMotes drew specks, for the temporal upscaler's reactive mask
    uint ShaftsUAVIdx;      // RWTexture2D<float4>: CSShafts' half-resolution shafts (written)...
    uint ShaftsIdx;         // ...read by CSUnderwater; 0 = no shafts this frame
};

#include "common.fx"
#include "sky_common.fx"
#include "ocean_surf.hlsli"
#include "underwater.hlsli"

// Underwater.Frame (144 bytes): UnderwaterFrame in underwater.hlsli

// ── The sea at a place ──

// Where the sea's surface stands over a place: the ocean displaces each point of its grid sideways too, so the point that
// ends up over xz is found by going back by its sideways displacement (three steps settle it)
float SeaHeight(OceanData ocean, float2 xz)
{
    float2 p = xz;
    float3 d = 0;
    [unroll]
    for (int k = 0; k < 3; k++)
    {
        OceanShore shore;
        SurfWave surf;
        d = OceanSurfaceDisplacement(ocean, p, 0.0, shore, surf);
        p = xz - d.xz;
    }
    return ocean.OceanPlaneY + d.y;
}

[numthreads(8, 1, 1)]
void CSProbe(uint3 id : SV_DispatchThreadID)
{
    StructuredBuffer<UnderwaterFrame> frames = ResourceDescriptorHeap[FrameIdx];
    UnderwaterFrame f = frames[0];
    if (id.x >= f.ProbeCount || f.OceanData == 0)
        return;
    StructuredBuffer<OceanData> oceans = ResourceDescriptorHeap[f.OceanData];
    OceanData ocean = oceans[0];
    StructuredBuffer<float4> places = ResourceDescriptorHeap[PlacesIdx];
    float2 xz = places[id.x].xy;

    // The slope over 0.35 m: a body's breadth, not the ripples'
    const float e = 0.35;
    float h = SeaHeight(ocean, xz);
    float hx = SeaHeight(ocean, xz + float2(e, 0.0));
    float hz = SeaHeight(ocean, xz + float2(0.0, e));
    RWStructuredBuffer<float4> probe = ResourceDescriptorHeap[ProbeUAVIdx];
    probe[id.x] = float4(h, (hx - h) / e, (hz - h) / e, 1.0);
}

// ── Caustics: the sunlight focused by the waves into a moving net of bright lines on what lies below. From the surface's
// own waves (WaterCaustics, WaterLightAt below) when the frame has them, else the stand-in net (caustics.hlsli) ──
#include "caustics.hlsli"

// The light under the waves at a place (world): 1 = what a flat surface lets down there, 0 in the shadow of what stands
// over the water, several times that where the waves focus it. along: the stretch of the surface's light (metres, xz of
// a slice) the reader wants averaged along a line (a step of a ray), across: the width it wants averaged (a pixel's): an
// anisotropic read over the slices' mips, so a ray's step takes the light along its own line and neighbouring pixels
// still see different shafts. Down there each facet's light has spread over a cone (the sun's disc, the ripples finer
// than a texel): WATER_LIGHT_SPREAD a metre of depth at least. Toward the window's edges it fades to 1
#define WATER_LIGHT_SPREAD 0.03
#define WATER_LIGHT_FULL 0.3        // in full out to this share of the window's span from the camera's own entry point...
#define WATER_LIGHT_FADED 0.47      // ...faded to 1 here: inside the window wherever its snapping puts it (WaterCaustics.Snap)
float WaterLightAt(UnderwaterFrame f, float3 world, float2 along, float across)
{
    float depth = f.LightPlaneY - world.y;
    if (f.LightSrv == 0 || depth <= 0.0)
        return 1.0;
    float2 entry = world.xz + depth * f.SunShear;
    float2 uv = (entry - f.LightOrigin) / f.LightSpan;
    // Round where the light reaching the camera came in, not the window's square edges (they showed as lines in the
    // water), nor its middle, which jumps as the window snaps
    float2 eyeEntry = CamPos.xz + max(f.LightPlaneY - CamPos.y, 0.0) * f.SunShear;
    float edge = 1.0 - smoothstep(WATER_LIGHT_FULL, WATER_LIGHT_FADED, length(entry - eyeEntry) / f.LightSpan);
    if (edge <= 0.0)
        return 1.0;
    // The footprint's two axes in the window's uv: along the line, and across it (at least the spread both ways)
    float spread = depth * WATER_LIGHT_SPREAD;
    float alongLength = length(along);
    float2 alongDir = alongLength > 1e-5 ? along / alongLength : float2(1.0, 0.0);
    float2 gx = alongDir * (max(alongLength, spread) / f.LightSpan);
    float2 gy = float2(-alongDir.y, alongDir.x) * (max(across, spread) / f.LightSpan);
    float s = min(WaterLightSlice(depth), WATER_LIGHT_SLICES - 1.0);
    float s0 = floor(s);
    Texture2DArray<float> slices = ResourceDescriptorHeap[f.LightSrv];
    float a = s0 < 0.0 ? 1.0 : slices.SampleGrad(OceanSampler, float3(uv, s0), gx, gy);
    float b = slices.SampleGrad(OceanSampler, float3(uv, min(s0 + 1.0, WATER_LIGHT_SLICES - 1.0)), gx, gy);
    return lerp(1.0, lerp(a, b, s - s0), edge);
}

// ── Light shafts: the same light seen in the water itself, along the view ray: brighter and darker than the water's mean
// glow where the waves have focused or a hull has shaded the sunlight that reaches each place, lit as the daylight
// there is and seen through the water up to it. Every step reads the light averaged along the stretch of the surface's
// light the step passes under (WaterLightAt's along), so the march needs no dither: it was a static per-pixel one with
// the stand-in net, a screen-door pattern the upscalers made worse ──
#define SHAFT_STEPS 16
#define SHAFT_SIDE 0.5           // how strongly the shafts show looking across the light...
#define SHAFT_TOWARD 1.5         // ...and how much more looking toward the sun

// The surface near the camera, camera-relative: its height over a place xz is rise + slope · xz (the waterline, what is
// under it). And the level the depths of what is in view count from (the daylight, the caustics, the glow, the shafts,
// the motes): the sea's mean. The waves measured at the camera, carried out by their slope, swung the depth of
// everything further off with every wave the camera rode, and the caustics on the bed danced as it moved (user,
// 2026-11-25). A lake's level and a river's fall (from the CPU) are both
void WaterPlanes(UnderwaterFrame f, out float rise, out float2 slope, out float depthRise, out float2 depthSlope)
{
    float surfaceY = f.SurfaceY;
    slope = f.Slope;
    if (f.Sea != 0)
    {
        RWStructuredBuffer<float4> probe = ResourceDescriptorHeap[ProbeUAVIdx];
        float4 sea = probe[0];
        if (sea.w > 0.0)
        {
            surfaceY = sea.x;
            slope = sea.yz;
        }
    }
    rise = surfaceY - CamPos.y;
    depthRise = rise;
    depthSlope = slope;
    if (f.Sea != 0 && f.OceanData != 0)
    {
        StructuredBuffer<OceanData> oceans = ResourceDescriptorHeap[f.OceanData];
        depthRise = oceans[0].OceanPlaneY - CamPos.y;
        depthSlope = 0.0;
    }
}

// A pixel's view ray through the water: its point on the near plane (reverse Z: depth 1) and how far under the surface
// that lies, and what the ray meets: the scene, the surface drawn from below, or nothing (the sky's depth 0)
struct WaterRay
{
    float2 uv;
    float3 nearRel;         // its point on the near plane, camera-relative
    float3 dir;
    float under;            // how far that point lies under the surface (≤ 0: the pixel is in the air)
    float d;                // the hardware depth there
    float3 sceneRel;        // what it meets, camera-relative
    float dist;             // how far it goes through the water
    float sceneSurface;     // the level over what it meets, camera-relative (the depths' plane)
    bool sceneUnder;        // what it meets lies under that level
    bool surface;           // what it meets is the water's surface, drawn from below
};

WaterRay TraceWaterRay(UnderwaterFrame f, int2 px, float2 size, float rise, float2 slope, float depthRise, float2 depthSlope)
{
    WaterRay r;
    r.uv = (float2(px) + 0.5) / size;
    r.nearRel = posFromDepth(r.uv, 1.0, CameraInverse).xyz;
    r.dir = normalize(r.nearRel);
    r.under = rise + dot(slope, r.nearRel.xz) - r.nearRel.y;
    Texture2D<float> depthTex = ResourceDescriptorHeap[f.DepthSrv];
    r.d = depthTex.Load(int3(px, 0));
    r.sceneRel = r.d > 0.0 ? posFromDepth(r.uv, r.d, CameraInverse).xyz : r.dir * 1e5;
    r.dist = length(r.sceneRel);
    r.sceneSurface = depthRise + dot(depthSlope, r.sceneRel.xz);
    r.sceneUnder = r.sceneRel.y < r.sceneSurface;

    // What the ray meets is the water itself (its surface drawn from below) where the full depth is nearer than the opaque
    // scene's: the plane measured at the camera is no guide far off, where a wave's trough lies under it
    Texture2D<float> opaqueDepth = ResourceDescriptorHeap[f.LinearDepthSrv];
    float opaqueW = opaqueDepth.Load(int3(px, 0));
    float viewW = r.d > 0.0 ? Projection._43 / max(r.d - Projection._33, 1e-9) : 1e9;
    r.surface = r.d > 0.0 && (opaqueW <= 0.0 || viewW < opaqueW - 0.05);

    // Past the surface where nothing was drawn there (the far side of a lake's outline, the sky through a gap): the
    // water ends where the ray goes up through its plane
    if (!r.sceneUnder && !r.surface)
    {
        float leaves = r.dir.y - dot(slope, r.dir.xz);
        if (leaves > 1e-4)
            r.dist = min(r.dist, length(r.nearRel) + r.under / leaves);
    }
    return r;
}

// The water's own light along a ray, the glow the view fades into (as at the depth half way along what can be seen of
// it), and what of the way through lets the light behind through
void WaterGlow(UnderwaterFrame f, float3 dir, float dist, float depthRise, float2 depthSlope, out float3 fog, out float3 T,
               out float midDepth)
{
    float tMid = 0.5 * min(dist, 3.0 * f.Visibility);
    float3 mid = dir * tMid;
    midDepth = max(0.0, depthRise + dot(depthSlope, mid.xz) - mid.y);
    T = WaterTransmittance(dist, f.ShallowColor, f.Visibility);
    float3 sunRadiance = f.SunColor * f.SunIntensity * SunLightScale;
    fog = WaterInscatter(f.WaterColor, sunRadiance, f.SunUp, SkyAmbient(float3(0.0, 1.0, 0.0)), midDepth, dir,
                         f.ShallowColor, f.Visibility);
}

// The shafts: the sun's share of that glow, brighter where the waves focused the sunlight that reaches each place
// along the way and darker where they spread it or something over the water shades it, more so looking toward the
// sun (light in water scatters mostly forward). Each step weighs what the water over it adds to the glow (its share
// of the fading, seen through the water before it), in the daylight at its depth against the glow's: the deepest
// shadow takes away no more than the sun's share of the glow. What it adds to the pixel (negative where darker)
float3 ShaftLight(UnderwaterFrame f, float3 dir, float dist, float pixelAngle, float depthRise, float2 depthSlope)
{
    float3 fog, T;
    float midDepth;
    WaterGlow(f, dir, dist, depthRise, depthSlope, fog, T, midDepth);
    float3 L = -normalize(f.SunDirection);
    float3 sunRadiance = f.SunColor * f.SunIntensity * SunLightScale;
    float3 sky = SkyAmbient(float3(0.0, 1.0, 0.0));
    // The steps at the same places along every ray, out to 3 Visibility, each only as far as the ray goes through the
    // water: spaced by each ray's own length, a ray to the seabed and its neighbour past it sampled different places,
    // and every outline far off in the water showed as a faint line
    float dt = 3.0 * f.Visibility / SHAFT_STEPS;
    // How fast the ray runs over the surface's light per metre along it: the shafts it crosses within a step
    // average out, the one it looks down stays whole
    float2 sweep = dir.xz - dir.y * f.SunShear;
    float3 adds = 1.0 - WaterTransmittance(dt, f.ShallowColor, f.Visibility);
    float3 glowDaylight = max(WaterDaylightAt(midDepth, f.ShallowColor, f.Visibility), 1e-4);
    float3 shaft = 0;
    [loop]
    for (uint k = 0; k < SHAFT_STEPS; k++)
    {
        float t = (k + 0.5) * dt;
        float3 p = dir * t;
        float depthHere = max(0.0, depthRise + dot(depthSlope, p.xz) - p.y);
        float inside = saturate((dist - k * dt) / dt);
        if (inside <= 0.0)
            break;
        float3 weight = WaterTransmittance(k * dt, f.ShallowColor, f.Visibility) * adds * inside
                      * WaterDaylightAt(depthHere, f.ShallowColor, f.Visibility) / glowDaylight;
        shaft += weight * (WaterLightAt(f, p + CamPos, sweep * dt, t * pixelAngle) - 1.0);
    }
    float toward = saturate(dot(dir, L));
    float phase = SHAFT_SIDE + SHAFT_TOWARD * toward * toward * toward;
    // The sun's share of the glow (WaterInscatter's daylight: the sun by its height, the sky)
    float sunPart = dot(sunRadiance, float3(0.2126, 0.7152, 0.0722)) * (0.3 + 0.7 * f.SunUp);
    float sunShare = sunPart / max(sunPart + dot(sky, float3(0.2126, 0.7152, 0.0722)), 1e-6);
    float strength = f.Shafts * phase * smoothstep(0.02, 0.15, f.SunUp);
    return fog * sunShare * max(shaft * strength, -(1.0 - T));
}

// The shafts at half the resolution (they are soft across pixels; a march per pixel cost ~1 ms at 1450 × 832): texel i
// for the pixel 2i, rgb what they add, a the length of the way they were marched over (the pixel's way through the
// water, at most 3 Visibility), by which CSUnderwater matches them to its own pixels across an edge
[numthreads(8, 8, 1)]
void CSShafts(uint3 id : SV_DispatchThreadID)
{
    RWTexture2D<float4> shafts = ResourceDescriptorHeap[ShaftsUAVIdx];
    uint hw, hh;
    shafts.GetDimensions(hw, hh);
    if (id.x >= hw || id.y >= hh)
        return;
    RWTexture2D<float4> composite = ResourceDescriptorHeap[CompositeUAVIdx];
    uint width, height;
    composite.GetDimensions(width, height);
    StructuredBuffer<UnderwaterFrame> frames = ResourceDescriptorHeap[FrameIdx];
    UnderwaterFrame f = frames[0];
    float rise, depthRise;
    float2 slope, depthSlope;
    WaterPlanes(f, rise, slope, depthRise, depthSlope);
    int2 px = min(int2(id.xy) * 2, int2(width, height) - 1);
    float2 size = float2(width, height);
    WaterRay r = TraceWaterRay(f, px, size, rise, slope, depthRise, depthSlope);
    float reach = min(r.dist, 3.0 * f.Visibility);
    if (r.under <= 0.0 || f.Shafts <= 0.0 || f.SunUp <= 0.02 || f.LightSrv == 0)
    {
        shafts[id.xy] = float4(0.0, 0.0, 0.0, reach);
        return;
    }
    float pixelAngle = 2.0 / (size.y * Projection._22);
    shafts[id.xy] = float4(ShaftLight(f, r.dir, r.dist, pixelAngle, depthRise, depthSlope), reach);
}

// The half-resolution shafts at a pixel: the four texels round it, each weighed by how near it is and by how alike the
// way it was marched over is to this pixel's (across an edge only those of the same side count)
float3 UpsampledShafts(int2 px, float reach)
{
    Texture2D<float4> shafts = ResourceDescriptorHeap[ShaftsIdx];
    uint hw, hh;
    shafts.GetDimensions(hw, hh);
    float2 hp = float2(px) * 0.5;
    int2 i0 = int2(floor(hp));
    float2 fr = hp - float2(i0);
    float3 sum = 0;
    float total = 0.0;
    float3 nearest = 0;
    float nearestGap = 1e9;
    [unroll]
    for (int y = 0; y < 2; y++)
    [unroll]
    for (int x = 0; x < 2; x++)
    {
        int2 q = clamp(i0 + int2(x, y), 0, int2(hw, hh) - 1);
        float4 s = shafts.Load(int3(q, 0));
        float gap = abs(s.a - reach);
        float w = (x == 1 ? fr.x : 1.0 - fr.x) * (y == 1 ? fr.y : 1.0 - fr.y) * exp(-gap / (0.05 * reach + 0.05));
        sum += s.rgb * w;
        total += w;
        if (gap < nearestGap)
        {
            nearestGap = gap;
            nearest = s.rgb;
        }
    }
    return total > 1e-4 ? sum / total : nearest;
}

[numthreads(8, 8, 1)]
void CSUnderwater(uint3 id : SV_DispatchThreadID)
{
    RWTexture2D<float4> composite = ResourceDescriptorHeap[CompositeUAVIdx];
    uint width, height;
    composite.GetDimensions(width, height);
    if (id.x >= width || id.y >= height)
        return;

    StructuredBuffer<UnderwaterFrame> frames = ResourceDescriptorHeap[FrameIdx];
    UnderwaterFrame f = frames[0];
    float rise, depthRise;
    float2 slope, depthSlope;
    WaterPlanes(f, rise, slope, depthRise, depthSlope);
    float2 size = float2(width, height);
    WaterRay r = TraceWaterRay(f, int2(id.xy), size, rise, slope, depthRise, depthSlope);

    // The waterline: a meniscus a few pixels wide where the near plane crosses the surface (the near plane's own pixel
    // size, as the line is drawn on it)
    float3 nextRel = posFromDepth(r.uv + float2(0.0, 1.0 / size.y), 1.0, CameraInverse).xyz;
    float pixel = max(length(nextRel - r.nearRel), 1e-6);
    float meniscus = 1.0 - smoothstep(0.0, 3.0 * pixel, abs(r.under));
    float4 here = composite[id.xy];
    if (r.under <= 0.0)
    {
        if (meniscus > 0.0)
            composite[id.xy] = float4(here.rgb * (1.0 - 0.5 * meniscus), here.a);
        return;
    }

    float3 color = here.rgb;
    float3 L = -normalize(f.SunDirection);
    // A pixel's breadth per metre away: the footprint the light under the waves is read over
    float pixelAngle = 2.0 / (size.y * Projection._22);

    // The daylight that reaches what lies down there, and the sun's play over its tops
    if (r.d > 0.0 && r.sceneUnder && !r.surface)
    {
        float depthThere = r.sceneSurface - r.sceneRel.y;
        float3 daylight = WaterDaylightAt(depthThere, f.ShallowColor, f.Visibility);
        float play = 0.0;
        if (f.Caustics > 0.0 && f.SunUp > 0.02)
        {
            Texture2D<float4> normals = ResourceDescriptorHeap[f.NormalsSrv];
            float3 n = normals.Load(int3(id.xy, 0)).xyz;
            // The sunlight comes down steeper than in the air, bent at the surface
            float3 Lw = -refract(-L, float3(0.0, 1.0, 0.0), 1.0 / 1.333);
            float facing = saturate(dot(n, Lw)) * smoothstep(0.02, 0.15, f.SunUp);
            float3 world = r.sceneRel + CamPos;
            if (f.LightSrv != 0)
            {
                float fade = smoothstep(0.05, 0.4, depthThere);
                if (facing * fade > 0.0)
                    play = f.Caustics * facing * fade * (WaterLightAt(f, world, 0.0, r.dist * pixelAngle) - 1.0);
            }
            else
            {
                float fade = smoothstep(0.05, 0.4, depthThere) * (1.0 - smoothstep(18.0, 35.0, r.dist));
                if (facing * fade > 0.0)
                {
                    float2 entered = world.xz + depthThere * L.xz / max(L.y, 0.25);
                    play = f.Caustics * facing * fade * (Caustics(entered, Time) - CAUSTICS_MEAN) * 2.0;
                }
            }
        }
        color *= daylight * max(0.0, 1.0 + play);
    }

    // The way through the water fades into its own light
    float3 fog, T;
    float midDepth;
    WaterGlow(f, r.dir, r.dist, depthRise, depthSlope, fog, T, midDepth);
    color = color * T + fog * (1.0 - T);

    // The shafts, made at half the resolution (CSShafts)
    if (ShaftsIdx != 0)
        color += UpsampledShafts(int2(id.xy), min(r.dist, 3.0 * f.Visibility));

    color *= 1.0 - 0.5 * meniscus;
    composite[id.xy] = float4(max(color, 0.0), here.a);
}

// ── Motes: the specks floating in the water (EngineSettings.UnderwaterMotes) ──
// No emitter: a grid of cells fixed in the world round the camera, MOTE_CELL metres each and MOTE_CELLS a side, one
// thread a cell. A cell holds a speck by its hash (more of them with the setting), at a place of its own in it, swaying
// slowly about it and carried by the waves: in the sea each FFT band moves it as the band moves the surface, its orbits
// fading with depth as a wave's do (e^(−k depth), k of the band's waves). It is lit by the light under the waves at its
// place (bright in a shaft, dark in a hull's shadow), far brighter looking toward the sun (small things scatter forward),
// a flake now and then glinting as it turns, and seen through the water to it. Drawn into the composite at its true
// size, blended over the pixels it touches, so one smaller than a pixel neither flickers nor vanishes; right at the eye
// it would be out of focus and is left out. Two specks on one pixel in one dispatch may lose one's light: they are rare
#define MOTE_CELLS 32               // Underwater.MoteCells
#define MOTE_CELL 0.5               // metres
#define MOTE_SHARE 0.3              // of the cells hold a speck at UnderwaterMotes 1
#define MOTE_NEAR 0.35              // nearer than this a speck is out of focus
#define MOTE_PIXELS 2.5             // the widest a speck is drawn (radius in pixels)
#define MOTE_MIN_PIXELS 1.0         // the narrowest (radius): a smaller speck's light is spread over that
#define MOTE_ALBEDO 1.5
#define MOTE_WAVE_SHARE 0.3         // a band's waves are mostly this share of its tile long: their orbits fade over depth by it

uint MoteHash(uint x)
{
    uint state = x * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float MoteRandom(inout uint seed)
{
    seed = MoteHash(seed);
    return float(seed) / 4294967295.0;
}

// How far the sea's waves carry what floats at a place (xz of its rest, depth under the mean level): each band as it
// moves the surface (its displacement, coarse: the ripples' orbits are gone a hand's breadth down), fading with depth
float3 MoteWaves(OceanData ocean, float2 xz, float depth)
{
    Texture2DArray<float4> dispTex = ResourceDescriptorHeap[ocean.DisplacementSRV];
    StructuredBuffer<float> tileScales = ResourceDescriptorHeap[ocean.TileScalesSRV];
    OceanShore shore = ShoreAt(ocean, xz);
    float3 carried = 0;
    [loop]
    for (uint i = 0; i < ocean.NumBands; ++i)
    {
        float scale = tileScales[i];
        float fade = exp(-6.2831853 * scale / MOTE_WAVE_SHARE * depth) * BandShoreAtten(shore.waveAtten, shore.shoreDepth, scale);
        if (fade < 0.01)
            continue;
        float3 d = dispTex.SampleLevel(OceanSampler, float3(RotateUV(xz, BandAngles[i]) * scale, i), 3.0).xyz;
        d.xz = RotateUV(d.xz, -BandAngles[i]);
        carried += d * fade;
    }
    return carried * ocean.DisplacementAtten;
}

[numthreads(64, 1, 1)]
void CSMotes(uint3 id : SV_DispatchThreadID)
{
    StructuredBuffer<UnderwaterFrame> frames = ResourceDescriptorHeap[FrameIdx];
    UnderwaterFrame f = frames[0];
    if (f.Motes <= 0.0)
        return;

    // This thread's cell, and whether it holds a speck
    uint3 c = uint3(id.x % MOTE_CELLS, (id.x / MOTE_CELLS) % MOTE_CELLS, id.x / (MOTE_CELLS * MOTE_CELLS));
    int3 cell = int3(floor(CamPos / MOTE_CELL)) - MOTE_CELLS / 2 + int3(c);
    uint seed = MoteHash(uint(cell.x) * 1973u + MoteHash(uint(cell.y) * 9277u + MoteHash(uint(cell.z) * 26699u)));
    if (MoteRandom(seed) >= MOTE_SHARE * f.Motes)
        return;
    float3 rest = (float3(cell) + float3(MoteRandom(seed), MoteRandom(seed), MoteRandom(seed))) * MOTE_CELL;
    float3 phase = 6.2831853 * float3(MoteRandom(seed), MoteRandom(seed), MoteRandom(seed));
    float sway = 0.12 + 0.2 * MoteRandom(seed);
    float radius = 0.0008 + 0.0022 * MoteRandom(seed) * MoteRandom(seed);     // 1.6-6 mm across, most small
    float glintRate = 1.0 + 3.0 * MoteRandom(seed);
    float glintPhase = 6.2831853 * MoteRandom(seed);
    bool flake = MoteRandom(seed) < 0.5;

    float rise, depthRise;
    float2 slope, depthSlope;
    WaterPlanes(f, rise, slope, depthRise, depthSlope);

    // Where it is: swaying slowly about its place, carried by the waves
    float3 pos = rest + float3(0.15, 0.06, 0.15) * sin(Time * sway + phase);
    float3 rel = pos - CamPos;
    float depth = depthRise + dot(depthSlope, rel.xz) - rel.y;
    if (depth < 0.05)
        return;
    if (f.Sea != 0 && f.OceanData != 0)
    {
        StructuredBuffer<OceanData> oceans = ResourceDescriptorHeap[f.OceanData];
        pos += MoteWaves(oceans[0], pos.xz, depth);
        rel = pos - CamPos;
        depth = depthRise + dot(depthSlope, rel.xz) - rel.y;
        if (depth < 0.05)
            return;
    }
    float dist = length(rel);
    float reach = 0.5 * MOTE_CELLS * MOTE_CELL;
    float seenFade = smoothstep(MOTE_NEAR, 2.0 * MOTE_NEAR, dist) * (1.0 - smoothstep(0.7 * reach, reach - MOTE_CELL, dist));
    if (seenFade <= 0.0)
        return;

    // On the screen
    RWTexture2D<float4> composite = ResourceDescriptorHeap[CompositeUAVIdx];
    uint width, height;
    composite.GetDimensions(width, height);
    float4 clip = mul(float4(rel, 1.0), CameraRelativeVP);
    if (clip.w <= 0.0)
        return;
    float3 ndc = clip.xyz / clip.w;
    float2 at = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5) * float2(width, height);
    float pixelSize = clip.w * 2.0 / (Projection._22 * height);
    float r = radius / pixelSize;
    if (any(at < -MOTE_PIXELS - 1.0) || any(at > float2(width, height) + MOTE_PIXELS + 1.0))
        return;

    // Its light: the sunlight down here as the waves let it through to this place, scattered toward the eye (far more
    // looking toward the sun), and the water's own daylight from all round; a flake's glint as it turns
    float3 dir = rel / dist;
    float3 L = -normalize(f.SunDirection);
    float3 Lw = -refract(-L, float3(0.0, 1.0, 0.0), 1.0 / 1.333);
    float toward = saturate(dot(dir, Lw));
    float toward2 = toward * toward;
    float forward = 0.4 + 4.0 * toward2 * toward2 * toward2;
    float3 sunRadiance = f.SunColor * f.SunIntensity * SunLightScale;
    float3 daylight = WaterDaylightAt(depth, f.ShallowColor, f.Visibility);
    float sunLit = f.LightSrv != 0 ? WaterLightAt(f, pos, 0.0, radius) : 1.0;
    float glint = flake ? 0.5 + 3.0 * pow(saturate(sin(Time * glintRate + glintPhase)), 24.0) : 1.0;
    float3 sky = SkyAmbient(float3(0.0, 1.0, 0.0));
    float3 light = sunRadiance * (sunLit * forward * glint * smoothstep(0.02, 0.15, f.SunUp)) + 0.5 * sky;
    float3 radiance = MOTE_ALBEDO * light * daylight * WaterTransmittance(dist, f.ShallowColor, f.Visibility) * seenFade;

    // The light it sends to the pixels it touches: all of its light (its true size's, at most a MOTE_PIXELS disc's) spread
    // over a soft dot never narrower than MOTE_MIN_PIXELS, so a speck smaller than a pixel lights the same few pixels
    // from frame to frame: blended over just the four round it, the camera's jitter moved it between them every frame and
    // the temporal upscaler took it for noise and averaged it away
    Texture2D<float> depthTex = ResourceDescriptorHeap[f.DepthSrv];
    float drawnArea = min(r, MOTE_PIXELS);
    float total = 3.14159265 * drawnArea * drawnArea;     // its light in pixels' worth of radiance
    float spread = clamp(r, MOTE_MIN_PIXELS, MOTE_PIXELS) + 0.5;
    float2 centre = at - 0.5;
    int2 lo = int2(floor(centre - spread)), hi = int2(ceil(centre + spread));
    float sum = 0.0;
    for (int y = lo.y; y <= hi.y; y++)
    for (int x = lo.x; x <= hi.x; x++)
    {
        float w = saturate(1.0 - length(float2(x, y) - centre) / spread);
        sum += w * w;
    }
    if (sum <= 0.0)
        return;
    float3 perWeight = radiance * (total / sum);
    // Where it lies the upscaler is told to trust this frame (Underwater.MoteMaskSrv): a speck carries no motion of its own
    RWTexture2D<unorm float> moteMask = ResourceDescriptorHeap[MoteMaskUAVIdx];
    for (int y2 = lo.y; y2 <= hi.y; y2++)
    for (int x2 = lo.x; x2 <= hi.x; x2++)
    {
        if (x2 < 0 || y2 < 0 || x2 >= int(width) || y2 >= int(height))
            continue;
        float w = saturate(1.0 - length(float2(x2, y2) - centre) / spread);
        if (w <= 0.0)
            continue;
        if (ndc.z < depthTex.Load(int3(x2, y2, 0)))
            continue;       // behind what is drawn there (reverse Z)
        composite[int2(x2, y2)] += float4(perWeight * (w * w), 0.0);
        if (MoteMaskUAVIdx != 0)
            moteMask[int2(x2, y2)] = saturate(2.0 * w * w);
    }
}

// The specks' mask to 0 before CSMotes draws them (render size)
[numthreads(8, 8, 1)]
void CSMoteClear(uint3 id : SV_DispatchThreadID)
{
    RWTexture2D<unorm float> moteMask = ResourceDescriptorHeap[MoteMaskUAVIdx];
    uint width, height;
    moteMask.GetDimensions(width, height);
    if (id.x < width && id.y < height)
        moteMask[id.xy] = 0.0;
}
