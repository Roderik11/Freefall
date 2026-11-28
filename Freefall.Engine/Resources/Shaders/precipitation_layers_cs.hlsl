// The falling rain and snow past the near particles (Graphics/PrecipitationLayers.cs, after the forward pass, on the HDR
// composite): layers of streaks and flakes on spheres round the camera from 10 to 70 m. The near particles end ~12 m out
// (the emitters' boxes); with them alone the fall was specks round the camera and nothing past them (user, 2026-10-23).
//
// Each layer holds a field of cells in metres on its sphere (mapped by direction, so it holds still as the camera turns;
// a whole number of cells round it, so there is no seam), scrolled down at the fall speed over its distance and sheared
// by the wind across the view (streaks lean and drift with it). A cell holds one drop or flake or none, as many as the
// rate: the far layers hold more per pixel, each thinner and fainter (widened to a pixel and dimmed as much, as the
// particles' PIXEL_FLOOR), so the distance fills to a veil instead of lines. A layer is drawn only in front of the scene
// (the linear depth), off covered places (the cover map at the layer's point: no rain inside an arcade seen through its
// arch; the terrain's heights over it: none in a cave) and faded into the haze (Weather.HazeKm) with its distance. Rain takes the sky's light from above (a drop is a
// tiny lens: the particles' Water), snow is lit as a white speck by the sky round it; with the fog volume (FroxelLamps)
// as much of that as gets to the place past walls, roofs, crowns and shadows, and the lamps' light near them.
// Docs: .agent/knowledge/atmospheric_effects/weather.md §3.

#pragma kernel CSLayers

cbuffer PushConstants : register(b3)
{
    uint CompositeUAVIdx;       // RWTexture2D<float4>: the HDR composite, pre-exposed
    uint LinearDepthIdx;        // Texture2D<float>: view depth (0 = sky)
    uint FrameIdx;              // StructuredBuffer<PrecipFrame>: [0]
    uint LitFroxelsIdx;         // Texture3D<float4>: the fog volume's lit froxels (VolumetricFog.LitFroxels); 0 = none
    uint LitLampsIdx;           // Texture3D<float4>: its froxel lamps (VolumetricFog.LitLamps); 0 = none
    uint DepthIdx;              // Texture2D<float>: the hardware depth (reverse Z), the water's surfaces in it; 0 = none
};

#include "common.fx"
#include "sky_common.fx"
#include "weather_cover.hlsli"

// PrecipitationLayers.Frame (96 bytes)
struct PrecipFrame
{
    ShelterLevel Shelter[SHELTER_LEVELS];   // the cover map (WeatherShelter's levels)
    float ShelterMinY;
    float ShelterRangeY;
    float Rain;                 // Weather.Rain, Snow at the camera (0..1)
    float Snow;
    float2 Wind;                // the steady wind (Wind.Current, xz, m/s)
    float HazeKm;               // Weather.HazeKm
    float PixelAngle;           // radians a pixel spans (vertically, at the screen's middle)
    float RainDensity;          // drops per m³ in a heavy fall, and the fall speed (m/s): the near emitters' own
    float RainFall;             // (Weather.RainDensity and the rest: EmitRate over the box's area × the fall speed,
    float SnowDensity;          // gravity over drag), so the far field holds as many drops as the near one and leans
    float SnowFall;             // alike. Constants held six to ten times the near rain ("there's far more rain in the far")
};

#define LinearClampS AtmosphereLinearClamp   // s2, the linear clamp sampler (atmosphere_common.hlsli declares it)

#define LAYERS 5
#define FIRST_LAYER 11.0        // m; each layer 1.38× the last (11, 15, 21, 29, 40 m): past them the haze is the veil
#define LAYER_STEP 1.38

#define RAIN_CELL_DOWN 0.5      // m: a cell's height (a streak is 12-22 cm of it)
#define RAIN_WIDTH 0.004        // m: a drop's streak
#define RAIN_ALPHA 0.3          // as the near emitter's
#define SNOW_RADIUS 0.012
#define SNOW_ALPHA 0.8
#define MIN_CELL_PIXELS 6.0     // cells are never narrower: past that the far layers hold fewer drops than the air
#define MIN_STREAK_PIXELS 10.0  // a far streak as long as a camera's exposure smears it on the screen
#define MAX_ALPHA 0.15          // a layer's drop at most: denser, the far layers turned to static
#define DISTANCE_FALLOFF 1.0    // a layer's drops dim as (FIRST_LAYER / d)^this: the far field a soft veil behind the
                                // near drops. Equal in strength (more drops per pixel, each dimmer) every layer was as
                                // intense as the first and the far field read bright and even (user, 2026-10-23)
#define CURTAIN_WIDTH 9.0       // m across, the denser and thinner sheets of a fall
#define CURTAIN_HEIGHT 14.0     // m up

float LayerHash(int3 c, uint seed)
{
    uint h = ((uint)c.x * 0x8DA6B343u) ^ ((uint)c.y * 0xD8163841u) ^ ((uint)c.z * 0xCB1AB31Fu) ^ (seed * 0x9E3779B9u);
    h = h * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    return (h & 0xFFFFFFu) / 16777216.0;
}

// The sheets of a fall (0..1): value noise on the layer's sphere in metres, a whole number of cells round it (no
// seam), drifting with the wind across each direction (sheets are the air's, the drops fall through them)
float Curtain(float az, float el, float d, float drift, uint layer)
{
    float n = max(1.0, round(6.2831853 * d / CURTAIN_WIDTH));
    float cellWidth = 6.2831853 * d / n;
    float x = az / 6.2831853 * n - fmod(drift * Time / cellWidth, n);
    float y = el * d / CURTAIN_HEIGHT;
    float2 i = floor(float2(x, y)), f = float2(x, y) - i;
    int x0 = (int)((uint)((int)i.x % (int)n + (int)n) % (uint)n);
    int x1 = (int)((uint)(x0 + 1) % (uint)n);
    int y0 = (int)i.y;
    float a = LayerHash(int3(x0, y0, (int)layer), 21u), b = LayerHash(int3(x1, y0, (int)layer), 21u);
    float c = LayerHash(int3(x0, y0 + 1, (int)layer), 21u), e = LayerHash(int3(x1, y0 + 1, (int)layer), 21u);
    float2 s = f * f * (3.0 - 2.0 * f);
    return lerp(lerp(a, b, s.x), lerp(c, e, s.x), s.y);
}

// The coverage (0..1) of one layer's field at a direction: rain streaks or snow flakes. az, el: the direction's azimuth
// and elevation; d: the layer's distance; wind: the steady wind (xz, m/s); layer: its index
float LayerCoverage(float az, float el, float d, float2 wind, uint layer, bool snow, float rate, float pixelAngle,
    float density, float fall)
{
    // The slab of air the layer stands for (half way to its neighbours) holds density × slab drops per m² of it: cells
    // that size (in heavy rain or snow; the rate decides how many hold one), never narrower than MIN_CELL_PIXELS
    float slab = d * 0.5 * (LAYER_STEP - 1.0 / LAYER_STEP);
    float perArea = max(density, 1e-3) * slab;
    float pixelMetres = d * pixelAngle;
    float2 cell;
    if (snow)
        cell = max(sqrt(1.0 / perArea), MIN_CELL_PIXELS * pixelMetres).xx;
    else
        cell = float2(max(1.0 / (perArea * RAIN_CELL_DOWN), MIN_CELL_PIXELS * pixelMetres), RAIN_CELL_DOWN);
    fall = max(fall, 0.1);
    // Each drop dimmer with the layer's distance
    float gain = pow(FIRST_LAYER / d, DISTANCE_FALLOFF);
    // Cells round the sphere, a whole number of them; down it, scrolled by the fall
    // The field in the falling air's own frame: the drops move (wind, -fall) metres a second on the sphere (x along
    // +azimuth, y up), so a place on it at time t holds the drop that was at (x - wind t, y + fall t). A streak lies along
    // that motion: across the field u = x + slant y holds still, down it v = y + fall t scrolls, and the drops slide down
    // their own lean. With the shear on the scrolled v the cells fell straight down under streaks leaning the other way
    // (user, 2026-10-23: "falling straight down ... sometimes flying against their lean"). The lean of each direction is
    // the wind across that direction (along +azimuth): fixed to the world, so turning the camera changes nothing; one
    // lean for the screen from the wind across the view bent the far field round as the camera turned. The wind is
    // capped at 0.8 × the fall: the field's cells across stay in order (they would fold where the lean changes faster
    // with the azimuth than the azimuth itself, past 1 / 0.8 rad of elevation)
    float speed = length(wind);
    float2 capped = speed > 0.8 * fall ? wind * (0.8 * fall / speed) : wind;
    float slant = dot(capped, float2(cos(az), -sin(az))) / fall;
    float around = max(1.0, round(6.2831853 * d / cell.x));
    float u = az / 6.2831853 * around + slant * el * d / cell.x;
    // (the scroll wraps after 2^16 cells, an hour and more, so the cell's fraction keeps its precision)
    float v = el * d / cell.y + fmod(fall * Time / cell.y, 65536.0);

    int2 c = int2(floor(u), floor(v));
    c.x = (int)((uint)(c.x % (int)around + (int)around) % (uint)around);
    float2 f = frac(float2(u, v));
    int3 key = int3(c, (int)layer + (snow ? 64 : 0));
    // As many cells hold a drop as the rate, more in a curtain's dense sheets, few between them
    float sheet = lerp(0.2, 1.6, Curtain(az, el, d, slant * fall, layer + (snow ? 64u : 0u)));
    if (LayerHash(key, 11u) > saturate(rate * sheet))
        return 0.0;

    if (snow)
    {
        float2 centre = 0.2 + 0.6 * float2(LayerHash(key, 12u), LayerHash(key, 13u));
        centre.x += 0.12 * sin(Time * (0.9 + LayerHash(key, 14u)) + LayerHash(key, 15u) * 6.2831853);
        float r = SNOW_RADIUS * (0.6 + 0.8 * LayerHash(key, 16u));
        float w = max(r, 1.2 * pixelMetres);
        float2 dm = (f - centre) * cell;
        return min(SNOW_ALPHA * exp(-2.0 * dot(dm, dm) / (w * w)) * (r * r) / (w * w), MAX_ALPHA) * gain;
    }
    float x0 = 0.15 + 0.7 * LayerHash(key, 12u);
    float len = min(max(0.12 + 0.1 * LayerHash(key, 14u), MIN_STREAK_PIXELS * pixelMetres) / cell.y, 0.8);
    float y0 = (1.0 - len) * LayerHash(key, 13u);
    float w = max(RAIN_WIDTH, 1.2 * pixelMetres);
    float dx = (f.x - x0) * cell.x / w;
    float across = exp(-2.0 * dx * dx);
    float t = (f.y - y0) / len;
    float along = smoothstep(0.0, 0.25, t) * (1.0 - smoothstep(0.75, 1.0, t));
    return min(RAIN_ALPHA * across * along * RAIN_WIDTH / w, MAX_ALPHA) * gain;
}

#define SNOW_LIGHT 0.9          // a flake sends back this much of the light on it (rain: all of it, a lens)
#define LAMP_GAIN 4.0           // a drop's light from the lamps over the air's: the air scatters it as its haze does,
                                // sharply forward (Mie, g 0.76) and sideways six times less than evenly; a drop shows the
                                // lamps from every side. At 8 the rain round the fountain's lights was a bright sheet
                                // ("rain is too krass", user, 2026-10-23)

// What lights a drop or a flake at view depth `viewDepth` on this pixel, from the fog volume (volumetric_fog_cs.hlsl
// CSFogScatter's lit froxels and froxel lamps): the share of the open sky's, the sun's and the moon's light that gets to
// the place past walls, roofs, crowns, shadows and the terrain (`share`: the far rain darker in the street's shade and
// under the eaves), and the lamps' light there (`lamps`, × Exposure: what one of the air's particles there sends to the
// eye, the lamps' light per km over the air's extinction per km). The sky's light itself stays the one the drops took
// before, so in the open they look as they did: matched on the air's own light alone, the far field was darker in a
// storm than in the snow and a white curtain once bright enough round the lamps. False without the volume or past it
bool FroxelLamps(float2 pixel, float viewDepth, out float share, out float3 lamps)
{
    share = 1.0;
    lamps = 0;
    if (LitFroxelsIdx == 0 || LitLampsIdx == 0 || FogVolumeIdx == 0 || viewDepth >= FogVolumeRange)
        return false;
    Texture3D<float4> lit = ResourceDescriptorHeap[LitFroxelsIdx];
    Texture3D<float4> lampsTex = ResourceDescriptorHeap[LitLampsIdx];
    float w, h, n;
    lit.GetDimensions(w, h, n);
    // Froxel centres: x, y in tiles of FOG_TILE pixels, slice k round view depth ((k + 0.5) / n)² × the range
    float3 uvw = float3(pixel / (FOG_TILE * float2(w, h)), sqrt(viewDepth / FogVolumeRange));
    float extinction = lit.SampleLevel(LinearClampS, uvw, 0).a;
    float4 l = lampsTex.SampleLevel(LinearClampS, uvw, 0);
    share = saturate(l.a);
    if (extinction > 1e-5)
        lamps = l.rgb / extinction;
    return true;
}

[numthreads(8, 8, 1)]
void CSLayers(uint3 id : SV_DispatchThreadID)
{
    if (any(float2(id.xy) >= ViewportSize))
        return;
    StructuredBuffer<PrecipFrame> frames = ResourceDescriptorHeap[FrameIdx];
    PrecipFrame P = frames[0];
    Texture2D<float> linearDepth = ResourceDescriptorHeap[LinearDepthIdx];
    RWTexture2D<float4> composite = ResourceDescriptorHeap[CompositeUAVIdx];

    float sceneZ = linearDepth.Load(int3(id.xy, 0));
    if (sceneZ <= 0.0)
        sceneZ = 1e9;
    float2 uv = (float2(id.xy) + 0.5) / ViewportSize;
    float3 dir = normalize(posFromDepth(uv, 1.0, CameraInverse).xyz);   // reverse Z: depth 1 = the near plane
    float viewZPerMetre = max(mul(float4(dir, 0.0), View).z, 1e-3);
    // The water's surfaces (lakes, rivers, the sea) are in the hardware depth, not in the opaque view depth: the layers
    // end at them as at the ground. Until 2026-11-28 they went on under the water, rain drawn over the sea past its surface
    if (DepthIdx != 0)
    {
        Texture2D<float> hardware = ResourceDescriptorHeap[DepthIdx];
        float device = hardware.Load(int3(id.xy, 0));
        if (device > 0.0)
            sceneZ = min(sceneZ, mul(float4(posFromDepth(uv, device, CameraInverse).xyz, 0.0), View).z);
    }
    float az = atan2(dir.x, dir.z), el = asin(clamp(dir.y, -1.0, 1.0));
    // Toward the zenith (and the nadir) the fields' cells pinch into thinner and thinner wedges round the pole and the
    // lean folds them past ~72°: arcs and noise looking up (user, 2026-10-23). They fade out between 50° and 65°; the
    // near particles, falling at the eye, are the rain seen from below
    float poleFade = 1.0 - smoothstep(0.87, 1.13, abs(el));
    if (poleFade <= 0.0)
        return;

    WeatherShelter s;
    s.Levels = P.Shelter;
    s.Eye = CamPos.xz;
    s.MinY = P.ShelterMinY;
    s.RangeY = P.ShelterRangeY;
    s.TerrainPages = 0;
    s.TerrainMaxHeight = 0;
    s.TerrainOrigin = 0;
    s.TerrainSize = 1;

    // Without the fog volume: drops show the sky above them; flakes are white specks in the sky's light
    float3 skyRainLight = SkyAmbient(float3(0, 1, 0));
    float3 skySnowLight = (skyRainLight + SkyAmbient(float3(0, -1, 0))) * 0.5 * SNOW_LIGHT;

    float clear = 1.0;          // how much of the scene still shows through the layers in front of it
    float3 light = 0;
    float d = FIRST_LAYER;
    [loop]
    for (uint k = 0; k < LAYERS; k++, d *= LAYER_STEP)
    {
        float z = d * viewZPerMetre;
        if (z > sceneZ - 0.5)
            break;
        float3 place = CamPos + dir * d;
        // The hill over a cave is the terrain's, not in the cover map's meshes: without it the far field fell in the
        // cave's air down a tunnel (user, 2026-10-24)
        float open = (1.0 - ShelterCoverAt(s, LinearClampS, place.xz, place.y)) * TerrainOpen(place, float3(0, 1, 0));
        if (open <= 0.0)
            continue;
        float fade = open * poleFade * exp(-P.HazeKm * d * 0.001) * saturate((sceneZ - z) / 2.0);
        float rain = P.Rain > 0.0
            ? LayerCoverage(az, el, d, P.Wind, k, false, P.Rain, P.PixelAngle, P.RainDensity, P.RainFall) * fade : 0.0;
        float snow = P.Snow > 0.0
            ? LayerCoverage(az, el, d, P.Wind, k, true, P.Snow, P.PixelAngle, P.SnowDensity, P.SnowFall) * fade : 0.0;
        if (rain + snow <= 0.0)
            continue;
        float3 rainLight = skyRainLight, snowLight = skySnowLight, lamps;
        float share;
        if (FroxelLamps(float2(id.xy) + 0.5, z, share, lamps))
        {
            rainLight = skyRainLight * share + lamps * LAMP_GAIN;
            snowLight = skySnowLight * share + lamps * (LAMP_GAIN * SNOW_LIGHT);
        }
        light += clear * (rain * rainLight + snow * snowLight);
        clear *= (1.0 - rain) * (1.0 - snow);
    }
    if (clear >= 1.0)
        return;
    float4 c = composite[id.xy];
    composite[id.xy] = float4(c.rgb * clear + light, c.a);
}
