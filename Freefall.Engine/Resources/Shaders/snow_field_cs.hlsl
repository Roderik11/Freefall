// The snow as a field (Graphics/SnowField.cs): every flake's place is a function of its number and the clock, nothing is
// simulated, on the rain's lattice (weather_field.hlsli): flakes fixed in the world that fall at slow speeds of their own,
// sway on circles of their own and are carried by the wind, in boxes round the eye, each FIELD_STEP times the one inside
// it. A flake is drawn while it is over the surface it falls onto: the surface the sky sees under it, the first mesh its
// slanted way meets (a wall in a gale, and nothing in its lee) or what the screen shows (a deck). Snow throws nothing up
// where it lands: it just ends there.
//
// Until 2026-11-29 the snow was an emitter of simulated particles in a ±16 m box that followed the camera, drifting in a
// wind capped at 0.8 of its fall (Weather.FallWind, for the far layers' sake): even full snow read as "light christmas
// snow, we cant do a snow storm like this" (user). The field takes the whole wind, gusts and all, and reaches 100 m out.
//
//   CSBegin   this view's list starts empty
//   CSField   one thread per flake: its place, whether it is drawn
// Docs: .agent/knowledge/atmospheric_effects/weather.md §3.

#pragma kernel CSBegin
#pragma kernel CSField

// The renderer's frustum constants for this view (root slot 1). Layout = cull_instances.hlsl.
cbuffer FrustumPlanes : register(b0)
{
    float4 Plane0;
    float4 Plane1;
    float4 Plane2;
    float4 Plane3;
    float4 Plane4;
    float4 Plane5;
    row_major float4x4 OcclusionProjection;
    uint HiZSrvIdx;
    float2 HiZSize;
    uint HiZMipCount;
    float NearPlane;
    uint CullStatsUAVIdx;
    uint DebugMode;
    float ProjScale;
    float3 CameraPosition;
    uint SortDirection;
};

cbuffer PushConstants : register(b3)
{
    uint FrameIdx;          // 0  StructuredBuffer<RainFrame>: [0]
    uint FlakesUAVIdx;      // 1  RWStructuredBuffer<SnowFlake>: this view's flakes
    uint ArgsUAVIdx;        // 2  RWStructuredBuffer<uint>: DrawInstanced arguments
    uint DepthIdx;          // 3  Texture2D<float>: this frame's view depth of the opaque scene (0 = sky); 0 = none
    uint NormalsIdx;        // 4  Texture2D: its world normals; 0 = none
};

#include "weather_field.hlsli"
#include "snow_field.hlsli"

#define SWAY_MIN 0.04           // m: the circle a flake sways on in still air, at least ...
#define SWAY_MAX 0.16           // ... and at most
#define SWAY_GALE 2.5           // in a gale (GALE_SPEED) the eddies swing it this many times as wide again
#define GALE_SPEED 15.0         // m/s of wind that make a gale here
#define SWAY_TURNS_MIN 90.0     // whole turns of its sway a loop (FIELD_LOOP): a turn in 2.8 s ...
#define SWAY_TURNS_MAX 220.0    // ... to 1.2 s
#define SWAY_RISE 0.45          // in a gale the eddies lift and drop it too, by this share of its sway
#define WAY_RUN 24.0            // m along the ground its slanted way is walked back for what stands upwind (WayStrike)

struct Flake
{
    float3 position;    // world
    float3 velocity;    // m/s: its fall, the wind's carry and its sway
    float fade;         // 0..1: by its box's faces and the cascades' hand-over
    uint id;            // its own number
};

// Flake `index` of cascade `cascade`. Its place in the field is a hash; it falls a whole number of times through its box
// in FIELD_LOOP seconds and is carried by the wind's way so far, as a raindrop is; it also sways on two circles of its
// own, a whole number of turns a loop (so the loop stays exact), wider in a gale and lifted and dropped by its eddies
Flake FlakeAt(RainFrame F, uint cascade, uint index)
{
    Flake f;
    f.id = FieldHash(index * 0x9E3779B9u + cascade * 0x85EBCA6Bu + 0x6C8E9CF5u);
    float scale = pow(FIELD_STEP, (float)cascade);
    float3 period = float3(2.0 * F.Extent.x, F.Extent.y, 2.0 * F.Extent.z) * scale;
    float3 at = float3(FieldRand(f.id), FieldRand(f.id + 1u), FieldRand(f.id + 2u));
    float speed = lerp(F.SpeedMin, F.SpeedMax, FieldRand(f.id + 3u));
    float falls = max(round(FIELD_LOOP * speed / period.y), 1.0);
    speed = falls * period.y / FIELD_LOOP;
    at.y -= falls * F.Loop;
    at.xz += F.Drift / period.xz;

    float gale = saturate(length(F.Wind) / GALE_SPEED);
    float radius = lerp(SWAY_MIN, SWAY_MAX, FieldRand(f.id + 4u)) * (1.0 + SWAY_GALE * gale);
    float turns1 = floor(lerp(SWAY_TURNS_MIN, SWAY_TURNS_MAX, FieldRand(f.id + 5u)));
    float turns2 = floor(lerp(SWAY_TURNS_MIN, SWAY_TURNS_MAX, FieldRand(f.id + 6u)) * 0.7);
    float a1 = 6.283185 * frac(turns1 * F.Loop + FieldRand(f.id + 7u));
    float a2 = 6.283185 * frac(turns2 * F.Loop + FieldRand(f.id + 8u));
    float rise = SWAY_RISE * gale;
    float3 sway = radius * float3(sin(a1), rise * sin(a2), cos(a2));
    float w1 = 6.283185 * turns1 / FIELD_LOOP, w2 = 6.283185 * turns2 / FIELD_LOOP;
    float3 swayVelocity = radius * float3(w1 * cos(a1), rise * w2 * cos(a2), -w2 * sin(a2));
    at += sway / period;

    float flat;
    FieldWrap(F, cascade, at, period, f.position, f.fade, flat);
    f.velocity = float3(F.Wind.x, -speed, F.Wind.y) + swayVelocity;
    return f;
}

// ────────────── CSBegin ──────────────
// Dispatch: 1. DrawInstanced(6 vertices a quad, 0 instances)

[numthreads(1, 1, 1)]
void CSBegin(uint3 id : SV_DispatchThreadID)
{
    RWStructuredBuffer<uint> args = ResourceDescriptorHeap[ArgsUAVIdx];
    args[0] = 6;
    args[1] = 0;
    args[2] = 0;
    args[3] = 0;
}

// ────────────── CSField ──────────────
// Dispatch: (Cascades × DropsPerCascade) / 64

[numthreads(64, 1, 1)]
void CSField(uint3 id : SV_DispatchThreadID)
{
    StructuredBuffer<RainFrame> frames = ResourceDescriptorHeap[FrameIdx];
    RainFrame F = frames[0];
    uint cascade = id.x / F.DropsPerCascade;
    if (cascade >= F.Cascades || F.Share <= 0.0)
        return;
    uint index = id.x - cascade * F.DropsPerCascade;

    // In the first cascade every flake is drawn on its own; past it every SNOW_SHEET_EVERY-th carries a sheet of the
    // flakes round it (snow_field.fx) and the others are not drawn: snow strikes nothing that needs them
    bool sheet = cascade > 0u;
    if (sheet && index % SNOW_SHEET_EVERY != 0u)
        return;
    Flake f = FlakeAt(F, cascade, index);
    if (f.fade <= 0.0)
        return;
    float sheetScale = pow(FIELD_STEP, (float)cascade - 1.0);
    float halfLength = sheet ? 0.5 * SNOW_SHEET_LENGTH * sheetScale : 0.0;
    if (!InView(f.position, sheet ? 0.6 * (SNOW_SHEET_LENGTH + SNOW_SHEET_WIDTH) * sheetScale : F.StreakRadius))
        return;

    // How much falls here: a single flake falls or not, a sheet's flakes thin out; in sheets that drift with the wind
    float keep = F.Share * lerp(0.45, 1.35, smoothstep(0.25, 0.75, Curtain(F, f.position.xz)));
    float falls = saturate((keep - FieldRand(f.id + 9u)) * 10.0 + 0.5);
    if (sheet ? keep <= 0.02 : falls <= 0.0)
        return;

    // The surface it falls onto: under the sky straight under it, the first mesh its slanted way meets from above (in a
    // gale it goes twenty metres along the ground for one down: what stands upwind is walked back to, WAY_RUN, and a
    // flake in the lee of a wall or a tower is not drawn), and what the screen shows on its way
    WeatherSurface surface = FieldSurface(F);
    float height;
    bool onSea;
    bool known = SurfaceUnderSky(surface, f.position.xz, height, onSea);
    float3 fall = normalize(f.velocity);
    float slant = length(fall.xz) / max(-fall.y, 1e-3);
    bool onWall = false;
    float3 wayPlace = 0.0, wallNormal = float3(0.0, 1.0, 0.0);
    if (known && cascade < 2u
        && WayStrike(surface, f.position, fall, height, wayPlace, onWall, wallNormal, clamp(WAY_RUN / max(slant, 1e-3), 2.0, WAY_UP)))
        height = wayPlace.y;
    if (DepthIdx != 0 && known && fall.y < -0.02)
    {
        float3 foot = f.position + fall * ((height - f.position.y) / fall.y) + fall * (onWall ? WALL_PAST : 0.0);
        float3 screenPlace, screenNormal;
        bool onScreen;
        if (onWall)
            onScreen = InView(foot, 2.0) && ScreenContact(F, foot, fall, WALL_PAST + WALL_BEFORE, screenPlace, screenNormal);
        else
            onScreen = InView(foot - fall * (0.5 * SCREEN_REACH), 0.5 * SCREEN_REACH + 1.0)
                    && ScreenContact(F, foot, fall, SCREEN_REACH, screenPlace, screenNormal);
        if (onScreen)
            height = screenPlace.y;
    }
    // A sheet is drawn while any of it stands over the surface: its lower part ends on the ground or the water by depth
    if (known && f.position.y + halfLength <= height - SURFACE_BIAS)
        return;
    // Dust (Kind 1) hugs the ground: thinning by e every DustScale metres over the surface under it
    if (F.Kind == 1u)
    {
        f.fade *= known ? exp(-max(f.position.y - height, 0.0) / F.DustScale) : 0.0;
        if (f.fade < 0.01)
            return;
    }

    SnowFlake flake;
    flake.Position = f.position;
    flake.Fade = sheet ? floor(saturate(keep) * 250.0) + f.fade * 0.999 : f.fade * falls * 0.999;
    flake.Velocity = f.velocity;
    flake.Random = (float)cascade + min(FieldRand(f.id + 10u), 0.999);
    RWStructuredBuffer<uint> args = ResourceDescriptorHeap[ArgsUAVIdx];
    uint at;
    InterlockedAdd(args[1], 1u, at);
    RWStructuredBuffer<SnowFlake> flakes = ResourceDescriptorHeap[FlakesUAVIdx];
    flakes[at] = flake;
}
