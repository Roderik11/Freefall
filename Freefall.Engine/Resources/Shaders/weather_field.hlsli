// What the weather's fields share (Graphics/RainField.cs, Graphics/SnowField.cs): a lattice of drops or flakes fixed in the
// world that the camera moves through, nothing simulated. A member's place is a function of its number and the clock,
// wrapped by its world position into boxes round the eye (cascades, each FIELD_STEP times the one inside it), so the boxes
// are always full wherever the camera is and nothing moves with it; and where it meets the surface the sky sees under it
// (weather_surface.hlsli), the slanted way it falls along (WayStrike) or what the screen shows (ScreenContact).
//
// The includer declares, before including this:
//   - the renderer's FrustumPlanes cbuffer (Plane0..Plane5: InView);
//   - the push constants DepthIdx and NormalsIdx (this frame's depth G-buffer and its normals; 0 = none: ScreenContact).
// Both fields fill a RainFrame (rain_field.hlsli; RainField.Frame in C#).
// Docs: .agent/knowledge/atmospheric_effects/weather.md §3.

#ifndef WEATHER_FIELD_HLSLI
#define WEATHER_FIELD_HLSLI

#include "weather_surface.hlsli"
#include "rain_field.hlsli"

#define FIELD_EDGE 0.3             // the outer share of a box over which its drops fade into the next cascade's
#define FIELD_RAISE 0.2             // the boxes stand this share of their height higher than centred on the eye
#define FIELD_LOOP 256.0            // seconds after which the fall repeats (RainField.LoopSeconds)
#define CURTAIN_CELL 9.0            // m: the denser and thinner sheets of a fall, carried by the wind
#define CURTAIN_BEAT 5.0            // s: and how long one lasts where it is
#define SURFACE_BIAS 0.03           // m a drop passes into the surface before it is gone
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

// A member's place in cascade `cascade`, as a share of its box (`at`, unwrapped: its hashed place, its fall and the wind's
// carry so far), wrapped into the box round the eye: where it is, and how much of it shows (fade: by its box's faces and
// the hand-over to the box inside it; flat: the same by the box's sides alone, whatever its height)
void FieldWrap(RainFrame F, uint cascade, float3 at, float3 period, out float3 position, out float fade, out float flat)
{
    float3 centre = F.Eye + float3(0.0, FIELD_RAISE * period.y, 0.0);
    float3 rel = frac(at - centre / period + 0.5) - 0.5;
    position = centre + rel * period;

    // Fading out toward its box's faces, and in from where the box inside it fades out: the density hands over smoothly
    float3 m = abs(rel) * 2.0;
    fade = 1.0 - smoothstep(1.0 - FIELD_EDGE, 1.0, max(m.x, max(m.y, m.z)));
    flat = 1.0 - smoothstep(1.0 - FIELD_EDGE, 1.0, max(m.x, m.z));
    if (cascade > 0u)
    {
        float3 inner = period / FIELD_STEP;
        float3 r = abs(position - (F.Eye + float3(0.0, FIELD_RAISE * inner.y, 0.0))) / inner * 2.0;
        fade *= smoothstep(1.0 - FIELD_EDGE, 1.0, max(r.x, max(r.y, r.z)));
        flat *= smoothstep(1.0 - FIELD_EDGE, 1.0, max(r.x, r.z));
    }
}

// ────────────── A slanted way ──────────────
// In a wind the rain falls at a slant, and the surface under the sky straight under a drop is not what it falls onto: it
// may meet a wall's side on the way, or have passed through a tower before and be in its lee, where no rain falls. Taken
// straight under the drop alone, a wall was struck only by drops that happened to sit past the tower, which showed from
// one side and not from another ("i can only see the wall splashes when viewed along the rain direction", user).

// Where a drop's way first meets a mesh of the top-down slice, coming from above: walked from `up` metres over the
// drop (or over the surface straight under it, `under`, if that is higher) down to the lower of the two, a place every
// WAY_STEP metres along the ground, then halved. wall: it went into the mesh's side (the mesh stands well over the
// way there), which faces `normal` (down the slice's heights round the place). False: it meets none on that stretch,
// or falls too straight for it to matter. Snow in a gale falls twenty times as far along the ground as down: it walks
// back up a few metres only (`up`), not the rain's WAY_UP
bool WayStrike(WeatherSurface s, float3 position, float3 fall, float under, out float3 strike, out bool wall, out float3 normal,
               float up = WAY_UP)
{
    strike = position;
    wall = false;
    normal = float3(0.0, 1.0, 0.0);
    float slant = length(fall.xz) / max(-fall.y, 1e-3);     // metres along the ground a metre of fall
    if (slant < 0.03)
        return false;
    float top = max(position.y, under) + up, bottom = min(position.y, under);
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

#endif
