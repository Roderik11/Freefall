// What lies on the eye itself, bending the finished picture (Graphics/ScreenLens.cs): water running off it after coming up
// out of the water, and the air of a very fast flight stretching the picture's rim.
//
//   CSWater      how thick the water lies, half size: the sheet draining down, then drops and the runnels they leave
//   CSLens       each pixel taken from where the water and the wind turn its sight, into a scratch target
//   CSPut        the scratch target back into the picture
//
// At the display's size, after the temporal upscaler: what lies on the screen does not move with the world, so its history
// would smear it. The game's UI is drawn later and is not bent.

#pragma kernel CSWater
#pragma kernel CSLens
#pragma kernel CSPut

cbuffer PushConstants : register(b3)
{
    uint SourceIdx;         // the picture (CSLens), the scratch target (CSPut)
    uint OutputUAVIdx;      // what the kernel writes
    uint WaterSrvIdx;       // Texture2D<float2>: CSWater's, 0 = none
    uint Width;             // the display size
    uint Height;
    uint AgeBits;           // float: seconds since the eye came up
    uint AmountBits;        // float: how wet it came up, 0..1
    uint SeedBits;          // float: its own drops each time
    uint RushBits;          // float: the wind, 0..1
    uint ClockBits;         // float: seconds, wrapped
};

SamplerState LinearClampSampler : register(s2);

#define WATER_SECONDS 2.6       // = ScreenLens.WaterSeconds
#define MOST_OF_HEIGHT 0.045    // no pixel is moved by more than this share of the picture's height

float2 Hash2(float2 p)
{
    float3 q = frac(float3(p.xyx) * float3(0.1031, 0.1030, 0.0973));
    q += dot(q, q.yzx + 33.33);
    return frac((q.xx + q.yz) * q.zy);
}

float Hash3(float3 p)
{
    p = frac(p * 0.1031);
    p += dot(p, p.zyx + 31.32);
    return frac((p.x + p.y) * p.z);
}

float Noise3(float3 p)
{
    float3 i = floor(p), f = p - i;
    f = f * f * (3.0 - 2.0 * f);
    return lerp(lerp(lerp(Hash3(i), Hash3(i + float3(1, 0, 0)), f.x), lerp(Hash3(i + float3(0, 1, 0)), Hash3(i + float3(1, 1, 0)), f.x), f.y),
                lerp(lerp(Hash3(i + float3(0, 0, 1)), Hash3(i + float3(1, 0, 1)), f.x), lerp(Hash3(i + float3(0, 1, 1)), Hash3(i + float3(1, 1, 1)), f.x), f.y), f.z);
}

float Noise2(float2 p) { return Noise3(float3(p, 0.5)); }

// One size of drop running down, and the runnel each leaves. p: places in picture heights, y down; x the drops, y the runnels
float2 Runs(float2 p, float t, float columns, float seed, float share, float speed)
{
    float2 q = p * float2(columns, columns * 0.16);
    float column = floor(q.x);
    float2 c = Hash2(float2(column, seed));
    q.y += c.x * 7.0 - t * speed * (0.6 + 0.8 * c.y) * columns * 0.16;
    float row = floor(q.y);
    float3 n = float3(Hash2(float2(column, row) + seed * 1.7), Hash2(float2(row, column) + seed).x);
    if (n.z > share) return 0.0;
    float2 f = float2(frac(q.x) - 0.5, frac(q.y));
    // Its way is crooked: it goes round what it cannot wet
    float x = (n.x - 0.5) * 0.5 + 0.13 * sin(p.y * 23.0 + n.y * 40.0) * sin(p.y * 9.0 + n.x * 30.0);
    float aspect = 1.0 / 0.16;
    float size = 0.14 + 0.13 * n.y;
    float2 d = float2(f.x - x, (f.y - 0.82) * aspect);
    d.y *= d.y < 0.0 ? 0.36 : 0.85;                         // a tail behind, round in front
    d.x *= d.y < 0.0 ? 1.0 - 0.9 * d.y / size * 0.6 : 1.0;  // ... narrowing
    float drop = saturate(1.0 - dot(d, d) / (size * size));
    // The runnel above it, thinning and breaking into beads
    float up = saturate((0.82 - f.y) / 0.75);
    float wide = size * 0.62 * (1.0 - 0.6 * up);
    float bead = 0.45 + 0.55 * smoothstep(0.3, 0.7, Noise2(float2(column * 5.3 + seed, p.y * 60.0 * columns / 18.0)));
    float runnel = f.y < 0.82 ? saturate(1.0 - d.x * d.x / (wide * wide)) * (1.0 - up) * bead : 0.0;
    return float2(drop * (1.5 - 0.5 * drop), runnel * 0.75);
}

// Small drops that stay where they are: in patches, most of them tiny, none quite round (a field of like circles reads as
// a screen of rings, not as water)
float Beads(float2 p, float cells, float seed, float share)
{
    float2 q = p * cells, i = floor(q);
    float2 n = Hash2(i + seed * 3.1);
    float patch_ = smoothstep(0.35, 0.75, Noise2(i * 0.17 + seed));
    float pick = Hash2(i.yx + seed).x;
    if (pick > share * patch_ * 1.6) return 0.0;
    float2 d = q - i - 0.5 - (n - 0.5) * 0.6;
    float size = 0.07 + 0.30 * n.x * n.x * n.x;
    d += (float2(Noise2(q * 3.1 + seed), Noise2(q * 3.1 + seed + 9.0)) - 0.5) * size * 0.9;
    d.y *= d.y < 0.0 ? 0.62 + 0.3 * n.y : 1.0;             // hanging: heavier below
    float h = saturate(1.0 - dot(d, d) / (size * size));
    return h * (1.5 - 0.5 * h) * saturate(size * 5.0);
}

[numthreads(8, 8, 1)]
void CSWater(uint3 id : SV_DispatchThreadID)
{
    uint2 size = (uint2(Width, Height) + 1) / 2;
    if (any(id.xy >= size)) return;
    RWTexture2D<float2> output = ResourceDescriptorHeap[OutputUAVIdx];
    float t = asfloat(AgeBits), amount = asfloat(AmountBits), seed = asfloat(SeedBits);
    float2 uv = (float2(id.xy) + 0.5) / float2(size);
    float2 p = uv * float2(float(Width) / float(Height), 1.0);

    // The sheet: its upper edge comes down in fingers, the water in it streaming faster than it goes
    float finger = Noise2(float2(p.x * 3.1 + seed, 3.7)) * 0.65 + Noise2(float2(p.x * 9.7, seed)) * 0.35;
    float edge = (t / lerp(0.4, 0.75, amount)) * lerp(0.6, 1.7, finger) - 0.08;
    float sheet = smoothstep(edge - 0.02, edge + 0.10, uv.y) * smoothstep(1.35, 1.0, t);
    float waves = Noise3(float3(p.x * 7.0, p.y * 2.6 - t * 3.2, seed + t * 1.3)) * 0.7
                + Noise3(float3(p.x * 19.0, p.y * 6.0 - t * 6.5, seed)) * 0.3;
    float film = sheet * (0.55 + 0.9 * waves) * lerp(0.35, 1.0, amount);

    // What it leaves: drops that run, fewer and smaller as they go, and gone from the middle of the sight first
    float2 middle = (uv - 0.5) * 2.0;
    float clear = smoothstep(0.85, 0.25, length(middle)) * smoothstep(0.6, 1.1, t) * 0.45;
    float dry = smoothstep(0.7, WATER_SECONDS, t) * 1.05 + clear;
    float share = lerp(0.25, 0.75, amount);
    float slowing = 1.15 * (1.0 - exp(-t * 1.1));           // how far they have run: quick, then slower
    float2 large = Runs(p, slowing, 11.0, seed, share, 1.0);
    float2 small = Runs(p + 0.37, slowing, 21.0, seed + 5.0, share * 0.8, 0.7);
    float beads = max(Beads(p, 17.0, seed, share * 0.5), Beads(p + 3.3, 38.0, seed + 2.0, share * 0.6) * 0.5) * 0.8;
    float drops = max(max(large.x, small.x * 0.8), beads);
    float runnels = max(large.y, small.y) * (1.0 - smoothstep(0.5, 1.7, t));
    float h = max(max(0.0, drops - dry), max(0.0, runnels - dry * 0.6));
    output[id.xy] = float2(film * 11.0 + h * (1.0 - sheet), sheet);
}

[numthreads(8, 8, 1)]
void CSLens(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= Width || id.y >= Height) return;
    Texture2D<float4> picture = ResourceDescriptorHeap[SourceIdx];
    RWTexture2D<float4> output = ResourceDescriptorHeap[OutputUAVIdx];
    float2 size = float2(Width, Height), centre = float2(id.xy) + 0.5, uv = centre / size;
    float high = size.y;
    float2 o = 0.0, smear = 0.0;
    float dark = 0.0;

    // ── Water: thicker here than there turns the sight ──
    float sheet = 0.0;
    if (WaterSrvIdx != 0)
    {
        Texture2D<float2> water = ResourceDescriptorHeap[WaterSrvIdx];
        float2 step = 2.0 / size;
        float2 left = water.SampleLevel(LinearClampSampler, uv - float2(step.x, 0), 0);
        float2 right = water.SampleLevel(LinearClampSampler, uv + float2(step.x, 0), 0);
        float2 above = water.SampleLevel(LinearClampSampler, uv - float2(0, step.y), 0);
        float2 below = water.SampleLevel(LinearClampSampler, uv + float2(0, step.y), 0);
        float2 slope = float2(right.x - left.x, below.x - above.x) * 0.25;     // per pixel
        sheet = (left.y + right.y + above.y + below.y) * 0.25;
        o += slope * high * high * 2e-4;
        // A drop's rim turns the sight so far that little light comes through it
        dark = 0.22 * saturate(length(slope) * high * 0.014 - 0.15);
        smear.y += sheet * high * 0.004;
    }

    // ── The wind: the rim drawn out along the way flown, trembling as the air tears past; the middle stands still ──
    float rush = asfloat(RushBits);
    if (rush > 0.0)
    {
        float2 m = (uv - 0.5) * 2.0;
        float r = length(m) * 0.7071;                       // 1 in the corners, whatever the picture's shape
        float rim = smoothstep(0.40, 1.0, r);
        if (rim > 0.0)
        {
            float2 way = normalize((centre - 0.5 * size) + 1e-3);
            float clock = asfloat(ClockBits);
            float depth = log(max(r, 0.05)) * 3.2 - clock * 5.0;    // streams outward, as what is flown past does
            float a = Noise3(float3(way * 5.0 + 20.0, depth)) - 0.5;
            float b = Noise3(float3(way * 13.0 + 70.0, depth * 1.7)) - 0.5;
            float k = rush * high;
            o -= way * (k * (0.030 * rim * rim + 0.012 * rim * a));
            o += float2(-way.y, way.x) * (k * 0.007 * rim * b);
            smear += way * (k * 0.010 * rim * rim * (0.7 + 0.6 * a));
        }
    }

    float most = length(o), limit = high * MOST_OF_HEIGHT;
    if (most > limit) o *= limit / most;
    float2 at = centre + o;
    float4 c;
    if (dot(smear, smear) > 0.25)
    {
        c = 0.0;
        for (int i = 0; i < 5; i++)
            c += picture.SampleLevel(LinearClampSampler, clamp(at + smear * ((float(i) - 2.0) * 0.5), 0.5, size - 0.5) / size, 0);
        c *= 0.2;
    }
    else if (dot(o, o) > 0.0016)
        c = picture.SampleLevel(LinearClampSampler, clamp(at, 0.5, size - 0.5) / size, 0);
    else
        c = picture.Load(int3(id.xy, 0));
    output[id.xy] = float4(c.rgb * (1.0 - dark), c.a);
}

[numthreads(8, 8, 1)]
void CSPut(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= Width || id.y >= Height) return;
    Texture2D<float4> source = ResourceDescriptorHeap[SourceIdx];
    RWTexture2D<float4> output = ResourceDescriptorHeap[OutputUAVIdx];
    output[id.xy] = source.Load(int3(id.xy, 0));
}
