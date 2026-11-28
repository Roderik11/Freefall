// The rain as a field (Graphics/RainField.cs): every drop's place is a function of its number and the clock, nothing is
// simulated. The field is a lattice of drops fixed in the world that fall at steady speeds of their own and are carried
// by the wind; the camera moves through it. Round the camera stand RainFrame.Cascades boxes, each FIELD_STEP times the one
// inside it and holding as many drops: a drop is wrapped into its cascade's box, so the box is always full, however fast
// the camera moves, turns or is put somewhere else, and no drop ever moves with the camera. A drop is drawn while it is
// over the surface the sky sees under it (weather_surface.hlsli); where it has passed that surface it has struck it: the
// strike rings the water (RainImpacts) and, for every RainFrame.SplashStride-th drop, throws up a splash for
// RainFrame.SplashLife seconds. So streak, ring and splash are one drop's, at any distance.
//
// Until 2026-11-28 the rain was an emitter of simulated particles in a box that followed the camera, a second emitter of
// splashes born at random places, and screen-space layers of streaks past them ("the emitter has the typical cant move any
// faster than X or particles cant catch up issue ... the far shells have pattern repetition and obv move with the camera",
// user).
//
//   CSBegin         this view's lists start empty
//   CSClearImpacts  empties the strikes (RainImpacts: made, or the rain was away for a while)
//   CSField         one thread per drop: its place, whether it is drawn, its strike
// Docs: .agent/knowledge/atmospheric_effects/weather.md §3.

#pragma kernel CSBegin
#pragma kernel CSClearImpacts
#pragma kernel CSField

#include "weather_surface.hlsli"
#include "rain_field.hlsli"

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
    uint DropsUAVIdx;       // 1  RWStructuredBuffer<RainDrop>: this view's streaks
    uint SplashesUAVIdx;    // 2  RWStructuredBuffer<RainSplash>: this view's splashes
    uint ArgsUAVIdx;        // 3  RWStructuredBuffer<uint>: DrawInstanced arguments, the streaks' then the splashes'
    uint ImpactsUAVIdx;     // 4  RWStructuredBuffer<uint>: where the rain strikes the water (RainImpacts); 0 = not written
    uint DepthIdx;          // 5  Texture2D<float>: this frame's view depth of the opaque scene (0 = sky); 0 = none
    uint NormalsIdx;        // 6  Texture2D: its world normals; 0 = none
};

#define FIELD_EDGE 0.3             // the outer share of a box over which its drops fade into the next cascade's
#define FIELD_RAISE 0.2             // the boxes stand this share of their height higher than centred on the eye
#define FIELD_LOOP 256.0            // seconds after which the fall repeats (RainField.LoopSeconds)
#define CURTAIN_CELL 9.0            // m: the denser and thinner sheets of a fall, carried by the wind
#define CURTAIN_BEAT 5.0            // s: and how long one lasts where it is
#define STRIKE_REACH 23.0           // m from the eye a strike rings the water (inside the impacts' 24: they wrap past)
#define SURFACE_BIAS 0.03           // m a drop passes into the surface before it is gone
#define SLOPE_STEP 0.15             // m: the surface's slope under a splash, taken over this far
#define WAY_UP 20.0                 // m over a drop its slanted way is walked back up for what it met on it (WayStrike)
#define WAY_STEP 1.0                // m along the ground between the places asked on it ...
#define WAY_STEPS 32.0              // ... and how many at most
#define WALL_PAST 0.6               // m past a wall's side found on it that the screen is asked for the wall itself
#define WALL_BEFORE 0.8             // ... and m before it
#define SCREEN_REACH 24.0           // m up a drop's way from the surface under the sky that the screen is asked over
#define SCREEN_STEPS 24             // places asked on that way at most, before the halving
#define SCREEN_FINE 0.2             // m: the shortest step down it ...
#define SCREEN_COARSE 3.0           // ... and the longest, far from anything
#define SCREEN_THICK 0.3            // m behind what the screen shows that still counts as having passed through it
#define SCREEN_UNDER 0.1            // m under the shown surface, along its normal, that does too ...
#define SCREEN_NEAR 0.7             // ... within this far of the shown place
#define SPLASH_GROW 0.03            // a splash is this much larger a metre past 8 m from the eye

uint FieldHash(uint input)
{
    uint state = input * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float FieldRand(uint seed) { return float(FieldHash(seed)) / 4294967295.0; }

bool InView(float3 centre, float radius)
{
    float4 planes[6] = { Plane0, Plane1, Plane2, Plane3, Plane4, Plane5 };
    for (uint i = 0; i < 6; i++)
    {
        if (dot(planes[i].xyz, centre) + planes[i].w > radius)
            return false;
    }
    return true;
}

// The sheets of a fall: value noise over the ground in the wind's frame (it is carried along with the drops) that also
// changes where it is, 0..1. Wrapped where the largest box's wind carry wraps, so it never jumps
float Curtain(RainFrame F, float2 xz)
{
    float span = pow(FIELD_STEP, (float)F.Cascades - 1.0);
    float2 period = 2.0 * F.Extent.xz * span;
    float2 cells = max(round(period / CURTAIN_CELL), 1.0);
    float2 q = frac((xz - F.Drift) / period) * cells;
    float beats = round(FIELD_LOOP / CURTAIN_BEAT);
    float w = F.Loop * beats;
    int3 i = int3(floor(q), (int)floor(w));
    float3 f = float3(q - floor(q), w - floor(w));
    f = f * f * (3.0 - 2.0 * f);
    int3 n = int3((int2)cells, (int)beats);
    float v = 0.0;
    [unroll]
    for (uint k = 0; k < 8; k++)
    {
        int3 o = int3(k & 1u, (k >> 1u) & 1u, k >> 2u);
        int3 c = (i + o) % n;
        float h = FieldRand(((uint)c.x * 73856093u) ^ ((uint)c.y * 19349663u) ^ ((uint)c.z * 83492791u) ^ 0x51ED270Bu);
        float3 wgt = lerp(1.0 - f, f, (float3)o);
        v += h * wgt.x * wgt.y * wgt.z;
    }
    return v;
}

struct FieldDrop
{
    float3 position;    // world
    float3 velocity;    // m/s: its fall and the wind's carry
    float speed;        // its fall, m/s
    float fade;         // 0..1: by its box's faces and the cascades' hand-over
    float flat;         // the same by the box's sides alone, whatever its height: for what it does on the surface
    float height;       // its box's height: the field repeats every this far up and down
    uint id;            // its own number
};

// Drop `index` of cascade `cascade`. Its place in the field is a hash; it falls a whole number of times through its box
// in FIELD_LOOP seconds (so the clock can be handed over as the share of that loop gone, exact however long the game has
// run) and is carried by the wind's way so far; then wrapped into the box round the eye
FieldDrop FieldDropAt(RainFrame F, uint cascade, uint index)
{
    FieldDrop d;
    d.id = FieldHash(index * 0x9E3779B9u + cascade * 0x85EBCA6Bu + 0x2545F491u);
    float scale = pow(FIELD_STEP, (float)cascade);
    float3 period = float3(2.0 * F.Extent.x, F.Extent.y, 2.0 * F.Extent.z) * scale;
    float3 at = float3(FieldRand(d.id), FieldRand(d.id + 1u), FieldRand(d.id + 2u));
    float speed = lerp(F.SpeedMin, F.SpeedMax, FieldRand(d.id + 3u));
    float falls = max(round(FIELD_LOOP * speed / period.y), 1.0);
    d.speed = falls * period.y / FIELD_LOOP;
    at.y -= falls * F.Loop;
    at.xz += F.Drift / period.xz;

    float3 centre = F.Eye + float3(0.0, FIELD_RAISE * period.y, 0.0);
    float3 rel = frac(at - centre / period + 0.5) - 0.5;
    d.position = centre + rel * period;
    d.height = period.y;
    d.velocity = float3(F.Wind.x, -d.speed, F.Wind.y);

    // Fading out toward its box's faces, and in from where the box inside it fades out: the density hands over smoothly
    float3 m = abs(rel) * 2.0;
    d.fade = 1.0 - smoothstep(1.0 - FIELD_EDGE, 1.0, max(m.x, max(m.y, m.z)));
    d.flat = 1.0 - smoothstep(1.0 - FIELD_EDGE, 1.0, max(m.x, m.z));
    if (cascade > 0u)
    {
        float3 inner = period / FIELD_STEP;
        float3 r = abs(d.position - (F.Eye + float3(0.0, FIELD_RAISE * inner.y, 0.0))) / inner * 2.0;
        d.fade *= smoothstep(1.0 - FIELD_EDGE, 1.0, max(r.x, max(r.y, r.z)));
        d.flat *= smoothstep(1.0 - FIELD_EDGE, 1.0, max(r.x, r.z));
    }
    return d;
}

// The share of the drops that fall at a place now: the rain's own share, thinned and thickened in sheets that drift with
// the wind. A drop falls while its number is under it, coming and going over a tenth of the range
float FieldShare(RainFrame F, FieldDrop d)
{
    return F.Share * lerp(0.45, 1.35, smoothstep(0.25, 0.75, Curtain(F, d.position.xz)));
}

// The rain struck the water at a place: in one of the three layers of water.fx's rings (by `pick`), the cell's stamp and
// where in it (Graphics/RainImpacts.cs). A cell whose ring is still running is left alone (else rings restarted under
// each other in heavy rain)
#define RAIN_CELL 0.3                   // water.fx RAIN_CELL, RainImpacts.Cell: metres
#define RAIN_IMPACT_SIZE 160            // RainImpacts.Size: cells a side of a layer (48 m)
#define RAIN_STAMP_WRAP 1048575u        // RainImpacts.StampWrap: stamps are (ms % this) + 1, 0 = never struck
#define RAIN_RING_MS 900u               // a ring's life (water.fx)
void RingWater(RainFrame F, float2 xz, uint pick)
{
    uint layer = pick % 3u;
    float2 q = xz / RAIN_CELL + float2(layer * 0.37, layer * 0.71);
    int2 cell = (int2)floor(q);
    uint2 inCell = min((uint2)((q - (float2)cell) * 64.0), 63u);
    int2 wrapped = ((cell % RAIN_IMPACT_SIZE) + RAIN_IMPACT_SIZE) % RAIN_IMPACT_SIZE;
    uint at = layer * RAIN_IMPACT_SIZE * RAIN_IMPACT_SIZE + (uint)wrapped.y * RAIN_IMPACT_SIZE + (uint)wrapped.x;
    RWStructuredBuffer<uint> impacts = ResourceDescriptorHeap[ImpactsUAVIdx];
    uint now = F.NowMs % RAIN_STAMP_WRAP + 1u;
    uint stamp = impacts[at] & 0xFFFFFu;
    if (stamp != 0u && (now + RAIN_STAMP_WRAP - stamp) % RAIN_STAMP_WRAP < RAIN_RING_MS)
        return;
    impacts[at] = now | (inCell.x << 20) | (inCell.y << 26);
}

// ────────────── A slanted way ──────────────
// In a wind the rain falls at a slant, and the surface under the sky straight under a drop is not what it falls onto: it
// may meet a wall's side on the way, or have passed through a tower before and be in its lee, where no rain falls. Taken
// straight under the drop alone, a wall was struck only by drops that happened to sit past the tower, which showed from
// one side and not from another ("i can only see the wall splashes when viewed along the rain direction", user).

// Where a drop's way first meets a mesh of the top-down slice, coming from above: walked from WAY_UP metres over the
// drop (or over the surface straight under it, `under`, if that is higher) down to the lower of the two, a place every
// WAY_STEP metres along the ground, then halved. wall: it went into the mesh's side (the mesh stands well over the
// way there), which faces `normal` (down the slice's heights round the place). False: it meets none on that stretch,
// or falls too straight for it to matter
bool WayStrike(WeatherSurface s, float3 position, float3 fall, float under, out float3 strike, out bool wall, out float3 normal)
{
    strike = position;
    wall = false;
    normal = float3(0.0, 1.0, 0.0);
    float slant = length(fall.xz) / max(-fall.y, 1e-3);     // metres along the ground a metre of fall
    if (slant < 0.03)
        return false;
    float top = max(position.y, under) + WAY_UP, bottom = min(position.y, under);
    float steps = clamp(ceil((top - bottom) * slant / WAY_STEP), 1.0, WAY_STEPS);
    float drop = (top - bottom) / steps, over = top;
    for (float i = 0.0; i <= steps; i += 1.0)
    {
        float y = top - drop * i;
        float3 p = position + fall * ((y - position.y) / fall.y);
        if (y < MeshTopAt(s, p.xz) - 0.05)
        {
            if (i == 0.0)
                return false;           // it starts under something higher than this looks: the place straight under it stands
            float lo = y;
            for (uint k = 0; k < 4; k++)
            {
                float mid = 0.5 * (over + lo);
                float3 m = position + fall * ((mid - position.y) / fall.y);
                if (mid < MeshTopAt(s, m.xz) - 0.05)
                    lo = mid;
                else
                    over = mid;
            }
            strike = position + fall * ((0.5 * (over + lo) - position.y) / fall.y);
            float3 inside = position + fall * ((lo - position.y) / fall.y);
            wall = MeshTopAt(s, inside.xz) - lo > 0.4;
            if (wall)
            {
                // Its side faces down the heights round the place (no higher than a couple of metres over it counts)
                const float e = 0.35;
                float cap = strike.y + 2.0;
                float2 rise = float2(
                    min(MeshTopAt(s, strike.xz + float2(e, 0.0)), cap) - min(MeshTopAt(s, strike.xz - float2(e, 0.0)), cap),
                    min(MeshTopAt(s, strike.xz + float2(0.0, e)), cap) - min(MeshTopAt(s, strike.xz - float2(0.0, e)), cap));
                rise = clamp(rise, -4.0, 4.0);
                float2 out2 = dot(rise, rise) > 0.01 ? -normalize(rise) : -normalize(fall.xz);
                normal = float3(out2.x, 0.0, out2.y);
            }
            return true;
        }
        over = y;
    }
    return false;
}

// ────────────── What the screen shows (the depth G-buffer) ──────────────
// The top-down capture holds only what stands still: what moves is left out of it (MeshRenderer.InSkyCaptures off: a ship
// sailing out from under its own capture), as are characters. By the capture alone the rain fell through decks to the sea
// under them and nothing splashed on a ship ("i noticed there are no splashes on ships ... could it do both?", user).
// So where it is on the screen, the opaque scene's depth is asked too.

// How far a place lies in front of what the screen shows there, in metres of view depth (under 0: behind it). False off
// the screen
bool ScreenAhead(RainFrame F, float3 p, out float ahead, out int2 pixel)
{
    ahead = 0.0;
    pixel = 0;
    float4 clip = mul(float4(p, 1.0), F.ViewProjection);
    if (clip.w <= 0.1)
        return false;
    float2 uv = float2(clip.x, -clip.y) / clip.w * 0.5 + 0.5;
    if (any(uv < 0.0) || any(uv >= 1.0))
        return false;
    Texture2D<float> depth = ResourceDescriptorHeap[DepthIdx];
    uint w, h;
    depth.GetDimensions(w, h);
    pixel = int2(uv * float2(w, h));
    float scene = depth.Load(int3(pixel, 0));
    ahead = scene > 0.001 ? scene - clip.w : 1e6;       // 0 = the sky: nothing there
    return true;
}

// The highest place on a drop's way down to `foot` (where it meets the surface under the sky) at which it passes through
// what the screen shows: walked down from `reach` metres up the way, in steps of half its distance from the scene behind
// it; where it goes from in front of the scene to behind it, or the other way (a sail seen from below), the place is
// found by halving. It is a surface only if the side behind lies right behind it (SCREEN_THICK): else the drop went
// behind something nearer the eye, a mast, and falls on. fall: its way, a unit vector
bool ScreenContact(RainFrame F, float3 foot, float3 fall, float reach, out float3 place, out float3 normal)
{
    place = foot;
    normal = float3(0.0, 1.0, 0.0);
    float up = reach, upBefore = reach, aheadBefore = 0.0;
    bool before = false;                // the place before was on the screen
    for (uint i = 0; i < SCREEN_STEPS && up > SCREEN_FINE; i++)
    {
        float ahead;
        int2 pixel;
        bool on = ScreenAhead(F, foot - fall * up, ahead, pixel);
        if (on && before && (ahead > 0.0) != (aheadBefore > 0.0))
        {
            float hi = upBefore, lo = up, aheadHi = aheadBefore, aheadLo = ahead;
            for (uint k = 0; k < 9; k++)
            {
                float mid = 0.5 * (hi + lo), a;
                int2 at;
                if (!ScreenAhead(F, foot - fall * mid, a, at))
                    break;
                if ((a > 0.0) == (aheadHi > 0.0))
                {
                    hi = mid;
                    aheadHi = a;
                }
                else
                {
                    lo = mid;
                    aheadLo = a;
                }
            }
            // The place just behind what the screen shows, what is shown there and how that faces
            float3 hidden = foot - fall * (aheadHi > 0.0 ? lo : hi);
            float behind;
            int2 at;
            if (!ScreenAhead(F, hidden, behind, at))
                return false;
            Texture2D<float> depth = ResourceDescriptorHeap[DepthIdx];
            float3 toHidden = hidden - F.Eye;
            float4 clip = mul(float4(hidden, 1.0), F.ViewProjection);
            float3 shown = F.Eye + toHidden * (depth.Load(int3(at, 0)) / clip.w);
            float3 faces = float3(0.0, 1.0, 0.0);
            if (NormalsIdx != 0)
            {
                Texture2D normals = ResourceDescriptorHeap[NormalsIdx];
                float3 n = normals.Load(int3(at, 0)).xyz;
                float nl = length(n);
                if (nl > 0.1)
                    faces = n / nl;
            }
            // A surface the drop went into, if that place lies right behind what is shown along the view (SCREEN_THICK),
            // or right under the shown surface itself and near it (SCREEN_UNDER, SCREEN_NEAR). The second is for faces
            // seen along themselves: just inside the edge of a round tower a place 2 cm deep lies 0.4 m behind the wall
            // along the view, and by the first alone no wall seen from its side took a splash ("i can only see the wall
            // splashes when viewed along the rain direction", user). Else the drop went behind something nearer the eye
            if (-behind < SCREEN_THICK
                || (abs(dot(hidden - shown, faces)) < SCREEN_UNDER && distance(hidden, shown) < SCREEN_NEAR))
            {
                place = foot - fall * (0.5 * (hi + lo));
                normal = faces;
                return true;
            }
        }
        before = on;
        aheadBefore = ahead;
        upBefore = up;
        up -= on ? clamp(abs(ahead) * 0.5, SCREEN_FINE, SCREEN_COARSE) : SCREEN_COARSE;
    }
    return false;
}

WeatherSurface FieldSurface(RainFrame F)
{
    WeatherSurface s;
    s.ShelterVP = F.ShelterVP;
    s.ShelterDepth = F.ShelterDepth;
    s.ShelterSlice = F.ShelterSlice;
    s.WaterSlice = F.WaterSlice;
    s.TerrainPages = F.TerrainPages;
    s.TerrainOrigin = F.TerrainOrigin;
    s.Ocean = F.Ocean;
    s.TerrainSize = F.TerrainSize;
    s.Eye = F.Eye.xz;
    s.SeaField = F.SeaField;
    s.SeaOrigin = F.SeaOrigin;
    s.SeaFarOrigin = F.SeaFarOrigin;
    return s;
}

// ────────────── CSBegin ──────────────
// Dispatch: 1. DrawInstanced(6 vertices a quad, 0 instances), twice

[numthreads(1, 1, 1)]
void CSBegin(uint3 id : SV_DispatchThreadID)
{
    RWStructuredBuffer<uint> args = ResourceDescriptorHeap[ArgsUAVIdx];
    for (uint k = 0; k < 8; k += 4)
    {
        args[k + 0] = 6;
        args[k + 1] = 0;
        args[k + 2] = 0;
        args[k + 3] = 0;
    }
    // The stamp of now with the strikes, for who reads them with nothing else in hand (the sea: rain_rings.hlsli)
    if (ImpactsUAVIdx != 0)
    {
        StructuredBuffer<RainFrame> frames = ResourceDescriptorHeap[FrameIdx];
        RWStructuredBuffer<uint> impacts = ResourceDescriptorHeap[ImpactsUAVIdx];
        impacts[3u * RAIN_IMPACT_SIZE * RAIN_IMPACT_SIZE] = frames[0].NowMs % RAIN_STAMP_WRAP + 1u;
    }
}

// ────────────── CSClearImpacts ──────────────
// Dispatch: (3 × RAIN_IMPACT_SIZE²) / 64

[numthreads(64, 1, 1)]
void CSClearImpacts(uint3 id : SV_DispatchThreadID)
{
    if (ImpactsUAVIdx == 0 || id.x >= 3u * RAIN_IMPACT_SIZE * RAIN_IMPACT_SIZE)
        return;
    RWStructuredBuffer<uint> impacts = ResourceDescriptorHeap[ImpactsUAVIdx];
    impacts[id.x] = 0u;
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
    FieldDrop d = FieldDropAt(F, cascade, index);
    if (d.fade <= 0.0 && d.flat <= 0.0)
        return;

    // Whether it throws up a splash where it strikes: every SplashStride-th drop of the first cascade, every drop of
    // the others (they hold as many drops in FIELD_STEP³ times the air: with every third of them the splashes ended a few
    // metres out, "the splashes only reach a few meters", user). Those are looked at wherever they are, as are all the
    // first cascade's: their strikes ring the water round the eye, in view or not
    bool makesSplash = F.SplashStride > 0u && d.flat > 0.0 && (cascade > 0u || index % F.SplashStride == 0u);
    // In the first cascade every drop is a streak of its own. Past it a drop is too small to draw: every
    // SHEET_EVERY-th one carries a sheet instead, a quad SHEET_WIDTH × SHEET_LENGTH (× FIELD_STEP a cascade further
    // out) on which rain_field.fx draws the many streaks of the drops round it; the others are there for their strikes
    bool sheet = cascade > 0u;
    bool drawn = !sheet || index % SHEET_EVERY == 0u;
    float sheetScale = pow(FIELD_STEP, (float)cascade - 1.0);
    float halfLength = sheet ? 0.5 * SHEET_LENGTH * sheetScale : 0.0;
    bool seen = drawn && d.fade > 0.0
        && InView(d.position, sheet ? 0.6 * (SHEET_LENGTH + SHEET_WIDTH) * sheetScale : F.StreakRadius);
    bool rings = cascade == 0u && ImpactsUAVIdx != 0;
    if (!seen && !makesSplash && !rings)
        return;

    // How much falls here: a single drop falls or not, a sheet's streaks thin out
    float keep = FieldShare(F, d);
    float falls = saturate((keep - FieldRand(d.id + 4u)) * 10.0 + 0.5);
    if (sheet ? keep <= 0.02 && falls <= 0.0 : falls <= 0.0)
        return;

    WeatherSurface surface = FieldSurface(F);
    float height;
    bool onSea;
    bool known = SurfaceUnderSky(surface, d.position.xz, height, onSea);

    // What the screen shows on the drop's way down to that surface is a surface too (ScreenContact): a ship's deck, a
    // character, a cart. The highest such place takes over as the surface the drop falls onto: it is not drawn under it
    // and strikes there
    // In a wind its way is a slant: the first mesh that way meets from above is its surface, a wall's side too, and a
    // drop past it is in its lee (WayStrike). The two nearer cascades only: past them a splash is a speck either way
    float3 fall = normalize(d.velocity);
    bool onWall = false;
    float3 wayPlace = 0.0, wallNormal = float3(0.0, 1.0, 0.0);
    bool onWay = known && cascade < 2u && WayStrike(surface, d.position, fall, height, wayPlace, onWall, wallNormal);
    if (onWay)
    {
        height = wayPlace.y;
        onSea = false;
    }

    bool onScreen = false;
    float3 screenPlace = 0.0, screenNormal = float3(0.0, 1.0, 0.0);
    if (DepthIdx != 0 && known)
    {
        // A wall's side found on the way is only as exact as the slice's texels (0.25 m): the screen is asked on a
        // little past it too, and puts the place on the wall as it is drawn
        float3 foot = d.position + fall * ((height - d.position.y) / fall.y) + fall * (onWall ? WALL_PAST : 0.0);
        // (For a wall only the stretch round it: walked from 24 m up, the steps ran out before they reached a wall high
        // on a tower, and only its foot took splashes)
        if (onWall)
            onScreen = InView(foot, 2.0) && ScreenContact(F, foot, fall, WALL_PAST + WALL_BEFORE, screenPlace, screenNormal);
        else if (InView(foot - fall * (0.5 * SCREEN_REACH), 0.5 * SCREEN_REACH + 1.0))
            onScreen = ScreenContact(F, foot, fall, SCREEN_REACH, screenPlace, screenNormal);
        if (onScreen)
            height = screenPlace.y;
    }

    // A sheet is drawn while any of it stands over the surface: its lower part ends on the ground or the water by depth
    if (seen && (sheet ? keep > 0.02 : falls > 0.0) && (!known || d.position.y + halfLength > height - SURFACE_BIAS))
    {
        RainDrop streak;
        streak.Position = d.position;
        // A single drop: how much of it shows. A sheet: that in the fraction, and how many of its streaks fall in 250ths
        // in the whole part
        streak.Fade = sheet ? floor(saturate(keep) * 250.0) + d.fade * 0.999 : d.fade * falls * 0.999;
        streak.Velocity = d.velocity;
        streak.Random = (float)cascade + min(FieldRand(d.id + 5u), 0.999);
        RWStructuredBuffer<uint> args = ResourceDescriptorHeap[ArgsUAVIdx];
        uint at;
        InterlockedAdd(args[1], 1u, at);
        RWStructuredBuffer<RainDrop> drops = ResourceDescriptorHeap[DropsUAVIdx];
        drops[at] = streak;
    }
    if (!known || falls <= 0.0)
        return;

    // When its column last struck the surface, and where (the wind has carried it on since). The field repeats with
    // height, so a drop passes the surface under it once every fall through its box, wherever the box hangs: taken from
    // the box alone (a strike only while the surface lay inside it), the splashes thinned out as the eye rose a few
    // metres over the water, a ship's deck
    float under = height - d.position.y;
    float since = (under - floor(under / d.height) * d.height) / d.speed;
    if (since >= max(F.SplashLife, F.DeltaTime))
        return;
    // Where: its way at that height (the drop in the box may be a whole box height further along it)
    float2 xz = (d.position + fall * ((height - d.position.y) / fall.y)).xz;
    float there;
    bool seaThere;
    if (onScreen)
        xz = screenPlace.xz;
    else if (onWay)
        xz = wayPlace.xz;
    else if (SurfaceUnderSky(surface, xz, there, seaThere) && abs(there - height) < 0.5)
    {
        since = max(since + (there - height) / d.speed, 0.0);
        height = there;
        onSea = seaThere;
    }
    else
        xz = d.position.xz;
    bool onWater = !onScreen && !onWall && (onSea || LakeOrRiverAt(surface, xz, height, 0.15));

    // Struck within this frame: the ring on the water starts
    if (rings && onWater && since < F.DeltaTime && all(abs(xz - F.Eye.xz) < STRIKE_REACH))
        RingWater(F, xz, d.id);

    // On what the screen shows, a splash only off the face the drop strikes, whichever way it stands: a wall the wind
    // drives the rain into splashes too ("rain that hits the walls gets not splashes", user; until then nothing steeper
    // than 0.3 up did). Not where the drop comes out through a face from behind (a tower's lee side, whose far side it
    // entered out of sight; a sail seen from below): it ends there, but it struck the other side
    if (!makesSplash || FieldRand(d.id + 8u) >= F.SplashShare || (onScreen && dot(screenNormal, fall) > -0.05))
        return;
    // A wall's side the screen does not show where the slice has it is turned away or hidden: no splash to see, and
    // by the slice alone it would stand up to a texel off the wall, in the air or inside it
    if (onWall && !onScreen)
        return;
    // On hard ground the splash is over in half the time
    float life = F.SplashLife * (onWater ? 1.0 : 0.5) * lerp(0.75, 1.0, FieldRand(d.id + 6u));
    if (since >= life)
        return;
    RainSplash splash;
    splash.Position = float3(xz.x, height, xz.y);
    splash.Age = since / life;
    // Farther off a splash stands for the many round it that are not drawn: a little larger with the distance
    splash.Size = F.SplashSize * lerp(0.65, 1.2, FieldRand(d.id + 7u))
                * (1.0 + SPLASH_GROW * max(distance(splash.Position, F.Eye) - 8.0, 0.0));
    splash.Random = FieldRand(d.id + 9u);
    splash.Water = onWater ? 1.0 : 0.0;
    splash.Fade = d.flat * falls;
    splash.Lean = 0.0;
    if (!InView(splash.Position + float3(0.0, 0.5 * splash.Size, 0.0), splash.Size))
        return;
    // It stands on the surface as the surface lies there: a wave's flank, a roof's pitch, a bank (the surface a step to
    // each side; a wall's edge within the step counts as no steeper than a 56° slope)
    // What the screen shows there has its normal in the G-buffer; a wall's side found on the way faces as the slice's
    // heights fall
    splash.Normal = onScreen ? screenNormal : wallNormal;
    float aside, ahead;
    bool seaAside, seaAhead;
    if (!onScreen && !onWall && SurfaceUnderSky(surface, xz + float2(SLOPE_STEP, 0.0), aside, seaAside)
        && SurfaceUnderSky(surface, xz + float2(0.0, SLOPE_STEP), ahead, seaAhead))
    {
        float2 slope = clamp(float2(aside - height, ahead - height) / SLOPE_STEP, -1.5, 1.5);
        splash.Normal = normalize(float3(-slope.x, 1.0, -slope.y));
    }
    // On hard ground the water goes on the way the drop came: how much of its way ran along the surface, and which
    // way (rain driven into a wall is thrown down it, not out of it in a ring)
    if (!onWater)
    {
        // Larger than on water, and twice the size on a wall: it has no jet to show it, only its spray, and a wall is
        // looked at from farther off and face on (at the water's size it was a pixel or two)
        splash.Size *= lerp(2.0, 1.4, saturate(splash.Normal.y));
        float3 along = fall - splash.Normal * dot(fall, splash.Normal);
        float3 axisX, axisZ;
        SplashAxes(splash.Normal, axisX, axisZ);
        float turn = atan2(dot(along, axisZ), dot(along, axisX)) / 6.283185;
        splash.Lean = floor(saturate(length(along)) * 15.0) + frac(turn + 1.0) * 0.999;
    }
    RWStructuredBuffer<uint> args = ResourceDescriptorHeap[ArgsUAVIdx];
    uint at;
    InterlockedAdd(args[5], 1u, at);
    RWStructuredBuffer<RainSplash> splashes = ResourceDescriptorHeap[SplashesUAVIdx];
    splashes[at] = splash;
}
