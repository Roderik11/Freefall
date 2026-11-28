// A rain splash (rain_splash.fx, the rain field's): where a drop struck, the water it throws up, found per pixel along
// the ray through the splash's quad (a distance field marched a few steps) and lit as water.
//
// In the splash's own frame: its foot at the origin on the surface it struck, y out of that surface, its size 1 (as high
// as a jet's bead flies). On water a crown rises round the strike at once, a thin wall flaring out with fingers on its rim
// that each throw off a drop, and sinks back; out of the hollow it leaves the jet then stands up, lets go of a bead near
// its highest and sinks, the bead falling after it. On hard ground only a low wide crown that flies apart into drops.
// Every splash its own: how many fingers, how tall a jet, a bead or none.
//
// Until 2026-11-28 a flipbook of a crown drawn from the side on an upright card: the same drawing whichever way and from
// whatever height it was seen, white lines lit flat, upright on a wave's flank ("the flipbook crowns arent cutting it ...
// they all look the same ... they cant be viewed from above ... the crown billboards have to go", user).
//
// Included after common.fx and sky_common.fx (Projection, ViewportSize, SkyReflection).

#ifndef RAIN_SPLASH_HLSLI
#define RAIN_SPLASH_HLSLI

#define SPLASH_BOUND 0.92       // of its size: the sphere round a point half a size up that holds all of it
#define SPLASH_STEPS 28
#define SPLASH_ROUGHNESS 0.1    // of its faces, for the key light's glint (they curve within a pixel)
#define SPLASH_WHITE 0.4      // the share of the light on it that its torn water scatters back, as a white body would

struct SplashShape
{
    bool water;                     // it struck water (else hard ground)
    float tau, seed;                // the share of its life gone; its own number
    float lobes, phase;             // the fingers round the crown's rim, and their turn
    float crownR, crownH, rimR;     // the crown now: its rim's radius and height, its collar's thickness; crownR 0 = none
    float launchR, launchH;         // where the fingers' drops leave the rim
    bool drops;                     // some of them are still in the air
    float jetH, jetBase, jetTip;    // the jet now: its height, its radius at the foot and at the tip; jetH 0 = none
    float beadY, beadR, beadK;      // its bead: height, radius, how far it still runs into the jet; beadR 0 = none
    float2 leanDir;                 // hard ground: the way the drop went along the surface (unit, in the frame's xz) ...
    float lean;                     // ... and how much of its way that was (0 = square onto it): the spray goes that way
};

float SplashHash(float n) { return frac(sin(n * 127.1 + 311.7) * 43758.5453); }

// The nearer of two bodies, run into each other over k
float SplashJoin(float a, float b, float k)
{
    float h = saturate(0.5 + 0.5 * (b - a) / k);
    return lerp(b, a, h) - k * h * (1.0 - h);
}

// The splash at the share tau of its life: random is its own number (0..1); lean: on hard ground the way the drop went
// along the surface (xy, unit, in the frame's xz) and how much of its way that was (z)
SplashShape SplashAt(float tau, float random, bool water, float3 lean)
{
    SplashShape s = (SplashShape)0;
    float h1 = SplashHash(random * 91.7), h2 = SplashHash(random * 57.3 + 0.71), h3 = SplashHash(random * 23.9 + 0.37);
    s.water = water;
    s.tau = tau;
    s.seed = random * 61.0;
    s.lobes = floor(6.0 + 5.0 * h1) + (water ? 0.0 : 3.0);
    s.phase = h2 * 6.283185;
    s.leanDir = lean.xy;
    s.lean = water ? 0.0 : saturate(lean.z);

    // The crown: thrown up at once, widening as it sinks back. Off hard ground a low one, and the lower the more the drop
    // came along the surface: struck at a slant, the water is thrown on its way as drops, not up in a ring (a ring on
    // a wall, seen face on, was a rivet)
    float crownLife = water ? 0.36 : 0.6;
    float crownR = (water ? 0.24 : 0.3) * (0.8 + 0.4 * h1);
    float upright = saturate(1.0 - 1.4 * s.lean);           // none of a crown left from 0.7 of the way along the surface
    float crownH = (water ? 0.26 : 0.13) * (0.7 + 0.6 * h3) * upright;
    float tc = tau / crownLife;
    if (tc < 1.0 && upright > 0.0)
    {
        float u = pow(tc, 0.6);
        s.crownH = crownH * 4.0 * u * (1.0 - u);
        s.crownR = crownR * (0.4 + 0.8 * sqrt(tc));
        s.rimR = 0.024 * (1.0 - 0.5 * tc) * upright;
    }
    s.launchR = crownR * 0.75;
    s.launchH = crownH * 0.9;
    s.drops = tau < (water ? 0.56 : 0.98);

    if (water)
    {
        // The jet out of the hollow, and the bead it lets go of near its highest
        float tj = (tau - 0.2) / 0.75;
        if (tj > 0.0 && tj < 1.0)
        {
            float tall = 0.4 + 0.6 * h2;                    // some stand tall, some hardly rise
            float rise = sin(3.14159 * pow(tj, 0.7));
            s.jetH = 0.82 * tall * rise;
            s.jetTip = 0.026 + 0.012 * h3;
            s.jetBase = 0.06 + 0.05 * (1.0 - rise);         // its foot spreads as it sinks back
            if (h1 > 0.3)
            {
                const float pinch = 0.3;
                s.beadR = 0.05 + 0.02 * h3;
                if (tj < pinch)
                {
                    s.beadY = s.jetH;
                    s.beadR *= smoothstep(0.0, pinch, tj);
                    s.beadK = 0.05;
                }
                else
                {
                    float w = (tj - pinch) / (1.0 - pinch);
                    float left = 0.82 * tall * sin(3.14159 * pow(pinch, 0.7));
                    s.beadY = left * (1.0 - w * w) + 0.9 * tall * w * (1.0 - w);
                    s.beadK = 0.05 * (1.0 - smoothstep(0.0, 0.15, w));
                    s.beadR *= 1.0 - smoothstep(0.9, 1.0, w);
                }
            }
        }
    }
    return s;
}

// How far a place is from the splash's water (under 0 inside it). Not an exact distance where the rim's fingers slope:
// those terms are scaled down and the march takes shorter steps for it
float SplashMap(float3 p, SplashShape s)
{
    float r = length(p.xz);
    float d = 1e3;
    if (s.crownR > 0.0 || s.drops)
    {
        float turn = atan2(p.z, p.x) * s.lobes + s.phase;
        if (s.crownR > 0.0)
        {
            float finger = 0.5 + 0.5 * cos(turn);
            float rimH = s.crownH * (0.8 + 0.4 * finger * finger);
            float up = saturate(p.y / max(rimH, 1e-3));
            float wallR = s.crownR * (0.72 + 0.28 * up);                    // flaring out
            float sheet = max(abs(r - wallR) - lerp(0.028, 0.009, up), (p.y - rimH) * 0.5);
            float collar = (length(float2(r - s.crownR, p.y - rimH)) - s.rimR * (0.7 + 0.8 * finger)) * 0.6;
            d = SplashJoin(sheet, collar, 0.02);
        }
        if (s.drops)
        {
            // The drop a finger throws off: out and up from the rim and down again, each its own way
            float k = floor(turn / 6.283185 + 0.5);
            // Struck at a slant, the drops go the way the drop was going: far and low ahead of it, hardly any back
            float ahead = 0.0;
            if (s.lean > 0.0)
            {
                float way = (k * 6.283185 - s.phase) / s.lobes;
                ahead = s.lean * dot(float2(cos(way), sin(way)), s.leanDir);
            }
            float chordTurn = cos((turn - k * 6.283185) / s.lobes);
            // Off hard ground two to a finger: it has no crown to speak of, the drops are what shows
            [unroll]
            for (uint j = 0; j < 2; j++)
            {
                if (j == 1u && s.water)
                    break;
                float a = SplashHash(k * 7.31 + s.seed + j * 13.7), b = SplashHash(k * 3.17 + s.seed + 5.0 + j * 9.1);
                float q = (s.tau - (s.water ? 0.05 + 0.07 * a : 0.04 + 0.08 * a)) / (s.water ? 0.24 + 0.2 * b : 0.5 + 0.35 * b);
                if (q > 0.0 && q < 1.0 && a < 0.85 && ahead > -0.35)
                {
                    float away = min(s.launchR + (s.water ? 0.16 + 0.3 * b : (0.05 + 0.36 * b * b + 0.1 * j) * (1.0 + 1.6 * ahead)) * q, 0.86);
                    float high = s.launchH * (1.0 - q)
                               + 4.0 * (s.water ? 0.08 + 0.3 * a : (0.1 + 0.36 * a) * (1.0 - 0.6 * s.lean)) * q * (1.0 - q);
                    float radius = (s.water ? 0.014 + 0.018 * b : (0.014 + 0.04 * a * a) * (1.0 + 0.5 * s.lean)) * smoothstep(0.0, 0.1, q) * (1.0 - smoothstep(0.85, 1.0, q));
                    float chord = r * r + away * away - 2.0 * r * away * chordTurn;
                    d = min(d, sqrt(max(chord + (p.y - high) * (p.y - high), 0.0)) - radius);
                }
            }
        }
    }
    if (s.jetH > 0.0)
    {
        float up = saturate(p.y / s.jetH);
        float radius = s.jetTip + (s.jetBase - s.jetTip) * (1.0 - up) * (1.0 - up) + 0.05 * exp(-14.0 * max(p.y, 0.0));
        float jet = p.y < s.jetH ? r - radius : length(float2(r, p.y - s.jetH)) - s.jetTip;
        d = SplashJoin(d, jet, 0.03);
    }
    if (s.beadR > 0.0)
    {
        float bead = length(float3(p.x, p.y - s.beadY, p.z)) - s.beadR;
        d = s.beadK > 0.002 ? SplashJoin(d, bead, s.beadK) : min(d, bead);
    }
    return d;
}

// What a mirror at a splash shows in a direction (in the splash's frame): the sky; under the surface it stands on the
// water or the wet ground round it, itself a mirror of the sky that is dim seen steeply and brightens toward grazing.
// frame: the splash's axes in the world (its rows)
float3 SplashSurround(float3 dir, float3x3 frame, float blur)
{
    float3 sky = SkyReflection(mul(float3(dir.x, abs(dir.y), dir.z), frame), blur);
    if (dir.y >= 0.0)
        return sky;
    return sky * (0.04 + 0.96 * pow(1.0 - saturate(-dir.y), 5.0));
}

// The splash's light and how much of what is behind it it hides (premultiplied), along one pixel's ray.
//   eye, ray: the eye and the ray's way in the splash's frame (its foot at the origin, y out of the surface it stands
//   on, its size 1); frame: that frame's axes in the world (its rows); state: x the share of its life gone, y its own
//   number, z 1 = it struck water; keyLight, toKeyLight: the sun's or the moon's illuminance (pre-exposed) and the way to
//   it in the splash's frame; skyVisible: how much of the sky reaches it; lean: hard ground, the way the drop went
//   along the surface (SplashAt). False = the ray meets none of it. hit: where on the ray the water is, in the frame:
//   the pixel's own depth, which the quad's is not
bool SplashColor(float3 eye, float3 ray, float3x3 frame, float3 state, float3 lean, float3 keyLight, float3 toKeyLight,
    float skyVisible, out float4 color, out float3 hit)
{
    color = 0;
    hit = 0;
    if (eye.y <= 0.0)
        return false;                               // seen from under the surface it stands on

    // The ray's way through the sphere that holds the splash, down to the surface it stands on
    float3 fromCentre = eye - float3(0.0, 0.5, 0.0);
    float along = dot(fromCentre, ray);
    float reach = along * along - (dot(fromCentre, fromCentre) - SPLASH_BOUND * SPLASH_BOUND);
    if (reach <= 0.0)
        return false;
    reach = sqrt(reach);
    float t = max(-along - reach, 0.0), tEnd = -along + reach;
    if (ray.y < 0.0)
        tEnd = min(tEnd, -eye.y / ray.y);
    if (t >= tEnd)
        return false;

    SplashShape s = SplashAt(state.x, state.y, state.z > 0.5, lean);
    float pixel = 2.0 / (Projection._22 * ViewportSize.y);      // a pixel's width per unit of distance
    float nearest = 1e3, nearestT = t;                          // the nearest the ray comes to the water, in pixels
    for (uint i = 0; i < SPLASH_STEPS; i++)
    {
        float d = SplashMap(eye + ray * t, s);
        float px = max(pixel * t, 1e-5);
        if (d < nearest * px)
        {
            nearest = d / px;
            nearestT = t;
        }
        if (d < 0.25 * px)
            break;
        t += max(d * 0.7, 0.5 * px);
        if (t > tEnd)
            break;
    }
    // A ray that passes within a pixel of the water takes its share of it: the outline, and what is thinner than a pixel
    float cover = saturate(1.25 - nearest);
    if (cover <= 0.0)
        return false;
    float px = max(pixel * nearestT, 1e-5);
    // A jet under a pixel wide is drawn a pixel wide, and fainter for it, but by the root of the share only: it also
    // stands for the splashes round it too small to draw, and dimmed in full the far ones could not be seen at all
    cover *= sqrt(saturate(0.07 / px));

    float3 p = eye + ray * nearestT;
    hit = p;
    float e = max(0.6 * px, 0.004);
    const float2 k = float2(1.0, -1.0);
    float3 n = normalize(k.xyy * SplashMap(p + k.xyy * e, s) + k.yyx * SplashMap(p + k.yyx * e, s)
                       + k.yxy * SplashMap(p + k.yxy * e, s) + k.xxx * SplashMap(p + k.xxx * e, s));
    float3 v = -ray;
    n = normalize(n - min(dot(n, v), 0.0) * v);     // an outline's face, turned side on at most
    float nv = saturate(dot(n, v));

    // Clear water: it mirrors what is round it by Fresnel's share, most along its outline, and lets the rest through,
    // bent on the way in and as much again on the way out. Where that way leads up it shows the sky (the bright crescent
    // low in a drop); where it leads down, what is behind it as it is. (Darkened there too, for the deep water under
    // it, a splash was a dark mark on a sea whose own face was lighter than that: taken out)
    float fresnel = 0.02 + 0.98 * pow(1.0 - nv, 5.0);
    float3 inside = refract(ray, n, 0.75);
    float3 through = 2.0 * dot(inside, ray) * inside - ray;
    float sky = smoothstep(-0.05, 0.25, through.y);
    float3 light = fresnel * SplashSurround(reflect(ray, n), frame, 0.12)
                 + (1.0 - fresnel) * sky * SkyReflection(mul(through, frame), 0.3);
    float alpha = fresnel + (1.0 - fresnel) * sky;
    // Thrown water is not all clear: torn into films and beads it holds air and scatters the light round it, a little
    // white from every side. Without it a splash seen from steeply above, where water mirrors next to nothing, was a
    // faint dark smudge on dark water
    float3 nWorld = mul(n, frame);
    float white = (1.0 - fresnel) * SPLASH_WHITE * (s.water ? 1.0 : 0.9);   // a little less of it off hard ground
    light += white * (SkyAmbient(nWorld) + keyLight * (saturate(dot(n, toKeyLight)) / 3.14159));
    alpha = saturate(alpha + white);
    light *= skyVisible;

    // The sun's or the moon's glint
    float nl = dot(n, toKeyLight);
    if (nl > 0.0)
    {
        float3 h = normalize(v + toKeyLight);
        float nh = saturate(dot(n, h));
        float a2 = SPLASH_ROUGHNESS * SPLASH_ROUGHNESS;
        float lobe = nh * nh * (a2 - 1.0) + 1.0;
        float fh = 0.02 + 0.98 * pow(1.0 - saturate(dot(v, h)), 5.0);
        light += min(keyLight * (fh * a2 / (3.14159 * lobe * lobe) * 0.25 / max(nv, 0.25)), 40.0);
    }

    color = float4(light, alpha) * cover;
    return true;
}

#endif
