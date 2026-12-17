// What bends the picture behind it (Graphics/ScreenDistortion.cs): what every effect's Distortion pass writes, and the
// moving air it is made of. Include it after common.fx (SceneConstants).
//
// The pass draws into one RGBA16F target of half the render size, everything added up:
//   xy  how far the picture moves there, in pixels of the render size: the pixel shows what lies at its place + xy
//   zw  the log2 of the source's depth times its weight, and the weight: how far away what bends the pixel is, so
//       distortion_cs.hlsl lets nothing nearer than it be bent or smeared into what is behind it
// There is no depth buffer of that size: a source looks the scene's depth up itself (DistortBehind), and the half-size
// edges are put right at full size by distortion_cs.hlsl.
//
// Sizes are metres at the source: heat that shifts the picture 1 cm shifts it 1 cm on a brazier's scale whatever the
// distance, so a far fire bends nothing one could see and is not drawn (DISTORT_LEAST_PIXELS).

#ifndef DISTORTION_HLSLI
#define DISTORTION_HLSLI

#define DISTORT_LEAST_PIXELS 0.08     // a source that moves the picture by less than this is left out
#define DISTORT_DOWNSCALE    2.0      // the target is this much smaller than the render size, each way

// A hardware depth (reversed, 0 = the far plane) as view depth in metres
float DistortViewDepth(float hardware)
{
    return Projection._43 / max(hardware - Projection._33, 1e-7);
}

// Pixels of the render size a metre spans at a view depth
float DistortPixelsPerMetre(float depth)
{
    return min(0.5 * ViewportSize.y * Projection._22 / max(depth, 0.05), 4000.0);
}

// How far behind the source the scene is at this pixel of the target, 0 (in front, or touching it) to 1 (range metres
// behind or more). depthIdx: the hardware depth, water included.
float DistortBehind(uint depthIdx, float2 targetPixel, float depth, float range)
{
    Texture2D<float> scene = ResourceDescriptorHeap[depthIdx];
    int2 at = min(int2(targetPixel * DISTORT_DOWNSCALE), int2(ViewportSize) - 1);
    float behind = DistortViewDepth(scene.Load(int3(at, 0))) - depth;
    return saturate(behind / max(range, 0.01));
}

// What a Distortion pass returns. metres: the shift (x to the screen's right, y up), amount: the most the source shifts
// the picture here (metres, >= |metres|): its weight against other sources
float4 DistortOutput(float2 metres, float amount, float depth)
{
    float scale = DistortPixelsPerMetre(depth);
    float weight = amount * scale;
    if (weight < DISTORT_LEAST_PIXELS) discard;
    return float4(metres.x * scale, -metres.y * scale, weight * log2(max(depth, 0.05)), weight);
}

// ── Moving air ──

float DistortHash(uint x, uint y, uint z)
{
    uint h = x * 0x8da6b343u ^ y * 0xd8163841u ^ z * 0xcb1ab31fu;
    h = (h ^ (h >> 15)) * 0x2c1b3c6du;
    h = (h ^ (h >> 12)) * 0x297a2d39u;
    h ^= h >> 15;
    return float(h & 0xFFFFFFu) / 16777215.0;
}

// The slope of a value noise at p (cells): the way light is turned in air of uneven density. Repeats every 1024 cells
// along y, so a rise can be wrapped without a jump (DistortAir)
float3 DistortSlope(float3 p)
{
    float3 i = floor(p), f = p - i;
    float3 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float3 du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
    uint3 c = uint3(int3(i));
    uint x1 = c.x + 1u, z1 = c.z + 1u, y0 = c.y & 1023u, y1 = (c.y + 1u) & 1023u;
    float n000 = DistortHash(c.x, y0, c.z), n100 = DistortHash(x1, y0, c.z);
    float n010 = DistortHash(c.x, y1, c.z), n110 = DistortHash(x1, y1, c.z);
    float n001 = DistortHash(c.x, y0, z1), n101 = DistortHash(x1, y0, z1);
    float n011 = DistortHash(c.x, y1, z1), n111 = DistortHash(x1, y1, z1);
    float k1 = n100 - n000, k2 = n010 - n000, k3 = n001 - n000;
    float k4 = n000 - n100 - n010 + n110;
    float k5 = n000 - n010 - n001 + n011;
    float k6 = n000 - n100 - n001 + n101;
    float k7 = -n000 + n100 + n010 - n110 + n001 - n101 - n011 + n111;
    return du * float3(k1 + k4 * u.y + k6 * u.z + k7 * u.y * u.z,
                       k2 + k5 * u.z + k4 * u.x + k7 * u.z * u.x,
                       k3 + k6 * u.x + k5 * u.y + k7 * u.x * u.y);
}

// Air rising at a place: the way it turns the light on the screen (right, up), about -1 .. 1. cell: the size of its
// swirls (m); rise: how fast they climb (m/s). The same air for every source that looks at the place, so particles that
// overlap make one column and not a pile of cards. Two sizes at two speeds: the smaller passes through the larger and
// the pattern never only slides. Taller than wide, as a hot column's are.
float2 DistortAir(float3 world, float cell, float rise)
{
    float size = max(cell, 0.005);
    float3 p = world / size * float3(1.0, 0.6, 1.0);
    float climb = Time * rise / size * 0.6;
    float3 coarse = float3(p.x, p.y - fmod(climb, 1024.0), p.z);
    float3 q = p * 2.17 + 31.7;
    float3 fine = float3(q.x, q.y - fmod(climb * 3.3, 1024.0), q.z);
    float3 slope = DistortSlope(coarse) + 0.55 * DistortSlope(fine);
    float3 right = float3(View._11, View._21, View._31);
    float3 up = float3(View._12, View._22, View._32);
    return clamp(float2(dot(slope, right), dot(slope, up)) * 0.8, -1.0, 1.0);
}

#endif
