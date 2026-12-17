// The weather on bodies (Graphics/BodyWeather.cs): rain, soaking and snow on characters, mounts, animals and what they
// carry, laid in their rest pose (a carried thing's own axes), so it rides with them however they move. The skinned pieces
// take it where they are drawn (gbuffer_skinned.fx), what hangs rigidly on a body in the decal pass (decals_cs.hlsl).
// Needs common.fx (BodyWeatherIdx).
// Docs: .agent/knowledge/atmospheric_effects/weather.md "The weather on bodies".
#ifndef BODY_WEATHER_HLSLI
#define BODY_WEATHER_HLSLI

#define BODY_SNOW_ALBEDO float3(0.70, 0.72, 0.76)      // decals_cs.hlsl SNOW_ALBEDO

// The block of a skinned piece, from the stamp after its bones (Animator.Pose); 0 = none. The bone matrices are written
// transposed and the stamp is not, so C#'s M13 is _31 here
uint BodyWeatherBlock(uint bonesIdx)
{
    if (BodyWeatherIdx == 0u || bonesIdx == 0u)
        return 0u;
    StructuredBuffer<row_major float4x4> bones = ResourceDescriptorHeap[NonUniformResourceIndex(bonesIdx)];
    uint count, stride;
    bones.GetDimensions(count, stride);
    return asuint(bones[count - 1u]._31);
}

// One bone's share at a place of its rest pose (metres) with this rest normal: x how much it faces up (by the bone's
// averaged up), y how far it is under the line the water soaked it to
float2 BodyBoneShare(uint block, uint bone, float3 place, float3 n)
{
    StructuredBuffer<float4> pool = ResourceDescriptorHeap[BodyWeatherIdx];
    float4 up = pool[block + 2u + 2u * bone], water = pool[block + 3u + 2u * bone];
    return float2(dot(n, up.xyz), saturate((water.w - dot(place, water.xyz)) / 0.06 + 0.5));
}

// A skinned vertex: its place in the rest pose in metres (xyz) with how much it faces up (w), and how soaked it is (0..1)
void BodyWeatherVertex(uint block, float3 rest, float3 restNormal, float4 ids, float4 weights, out float4 place, out float soak)
{
    StructuredBuffer<float4> pool = ResourceDescriptorHeap[BodyWeatherIdx];
    place = float4(rest * pool[block + 1u].x, 0);
    float3 n = normalize(restNormal);
    float2 share = BodyBoneShare(block, (uint)ids.x, place.xyz, n) * weights.x;
    if (weights.y > 0.0) share += BodyBoneShare(block, (uint)ids.y, place.xyz, n) * weights.y;
    if (weights.z > 0.0) share += BodyBoneShare(block, (uint)ids.z, place.xyz, n) * weights.z;
    if (weights.w > 0.0) share += BodyBoneShare(block, (uint)ids.w, place.xyz, n) * weights.w;
    place.w = share.x;
    soak = share.y;
}

float BodyHash(int3 c)
{
    uint h = (uint)c.x * 0x9E3779B1u ^ (uint)c.y * 0x85EBCA77u ^ (uint)c.z * 0xC2B2AE3Du;
    h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12; h *= 0x297A2D39u; h ^= h >> 15;
    return (h & 0xFFFFFFu) / 16777215.0;
}

// A turn that leaves none of the axes along a side of the noise's cells: a horse's back, a shield and a shoulder lie along
// the rest pose's axes and cut the cells into squares
static const float3x3 BodyTilt = float3x3(0.00, 0.80, 0.60, -0.80, 0.36, -0.48, -0.60, -0.48, 0.64);

// Value noise in space, 0..1: a body has no flat plane to lay a pattern on
float BodyNoise(float3 p)
{
    int3 c = (int3)floor(p);
    float3 u = p - floor(p);
    u = u * u * (3.0 - 2.0 * u);
    float4 low = float4(BodyHash(c), BodyHash(c + int3(1, 0, 0)), BodyHash(c + int3(0, 1, 0)), BodyHash(c + int3(1, 1, 0)));
    float4 high = float4(BodyHash(c + int3(0, 0, 1)), BodyHash(c + int3(1, 0, 1)), BodyHash(c + int3(0, 1, 1)), BodyHash(c + int3(1, 1, 1)));
    float4 z = lerp(low, high, u.z);
    float2 y = lerp(z.xy, z.zw, u.y);
    return lerp(y.x, y.y, u.x);
}

// How much snow lies here (0..1). hold: how well the surface holds it (how it faces up); lift: the surface's high parts
// take it first; amount: the body's snow
float BodySnow(float3 place, float hold, float lift, float amount)
{
    float n = 0.55 * BodyNoise(place * 13.0) + 0.45 * BodyNoise(mul(BodyTilt, place) * 43.0);
    float t = 1.0 - amount;
    return smoothstep(t - 0.1, t + 0.1, hold * (0.2 + 0.2 * lift + 0.75 * n)) * saturate(hold * 3.0);
}

// Beads standing on the surface: a cap of height 0..1 in some of the cells, coming and going while water runs
float BodyBeads(float3 place, float density)
{
    float3 p = place / 0.009;
    int3 c = (int3)floor(p);
    float pick = BodyHash(c);
    float life = frac(Time * (0.05 + 0.1 * BodyHash(c + 71)) + pick * 7.0);
    float3 centre = 0.3 + 0.4 * float3(BodyHash(c + 11), BodyHash(c + 23), BodyHash(c + 37));
    float size = 0.16 + 0.2 * BodyHash(c + 53);
    float d = length(p - floor(p) - centre) / size;
    float on = step(pick, density) * smoothstep(0.0, 0.15, life) * (1.0 - smoothstep(0.85, 1.0, life));
    return sqrt(saturate(1.0 - d * d)) * on;
}

// A normal bent by a height (metres) that changes by dhx, dhy over the steps dx, dy along the surface (Mikkelsen)
float3 BodyBump(float3 n, float3 dx, float3 dy, float dhx, float dhy)
{
    float3 r1 = cross(dy, n), r2 = cross(n, dx);
    float det = dot(dx, r1);
    float3 bent = abs(det) * n - sign(det) * (dhx * r1 + dhy * r2);
    return dot(bent, bent) > 1e-20 ? normalize(bent) : n;
}

// The body's weather on a surface. state: BodyWeather's (rain, snow, soaking, fresh water); place, up, soak: as
// BodyWeatherVertex gives them; dx, dy: the surface's steps to the next pixel in the world and px, py the same in the rest
// pose; lift: its high parts (its occlusion, 1 = open)
void BodyWeatherSurface(float4 state, float seed, float3 place, float up, float soak, float3 dx, float3 dy, float3 px, float3 py,
                        float lift, inout float3 albedo, inout float rough, inout float metal, inout float ao, inout float3 n)
{
    if (all(state <= 0.0))
        return;
    place = mul(BodyTilt, place) + seed * 7.31;
    px = mul(BodyTilt, px);
    py = mul(BodyTilt, py);
    float footprint = max(length(dx), length(dy));      // metres a pixel spans

    // Snow: what faces up first, its patches growing together; and single flakes caught on everything that is not under
    // the body, which fade into their mean before they are smaller than a pixel
    float snow = 0.0, hold = 0.0;
    if (state.y > 0.0)
    {
        hold = smoothstep(0.3, 0.85, up);
        snow = hold > 0.0 ? BodySnow(place, hold, lift, state.y) : 0.0;
        float caught = saturate(up + 0.6) * saturate(state.y * 3.0);
        float flakes = 0.04;
        if (footprint < 0.005)
        {
            // In drifts, not everywhere alike
            float cut = 0.93 - 0.12 * state.y * smoothstep(0.3, 0.75, BodyNoise(place * 17.0)) - 0.06 * state.y;
            flakes = lerp(smoothstep(cut, cut + 0.06, BodyNoise(place * 210.0)), 0.04, smoothstep(0.0025, 0.005, footprint));
        }
        snow = max(snow, flakes * caught * 0.85);
    }

    // Wet: rain reaches what faces up first and the undersides last, spreading in blots; the soaking up to its line
    float wet = 0.0;
    if (state.x > 0.0 || state.z > 0.0)
    {
        float blot = 0.6 * BodyNoise(place * 9.0) + 0.4 * BodyNoise(place * 31.0);
        float turned = 1.0 - saturate(0.65 + 0.5 * up);
        wet = saturate((state.x * 1.5 - 0.55 * turned - 0.35 * blot) / 0.3);
        wet = max(wet, saturate(soak * 1.7 - 0.7 * blot) * saturate(state.z * 1.5 - 0.5 * blot));
        wet *= 1.0 - snow;
    }
    if (wet > 0.0)
    {
        // Cloth and leather drink it: darker and deeper in colour. Metal and smooth skins take a film
        float porous = saturate((rough - 0.15) / 0.25) * (1.0 - metal);
        float lum = dot(albedo, float3(0.3, 0.59, 0.11));
        albedo = max(lerp(lum.xxx, albedo, 1.0 + 0.2 * wet * porous), 0.0) * lerp(1.0, 0.45, porous * wet);
        float film = lerp(max(rough * 0.55, 0.16), rough * 0.35 + 0.3, porous);
        film *= lerp(1.0, 0.8, state.w);
        rough = lerp(rough, min(rough, film), wet);

        float near = 1.0 - smoothstep(0.0012, 0.003, footprint);
        float beads = near * state.w * wet;
        if (beads > 0.0)
        {
            float density = lerp(0.5, 0.16, porous);
            float h = BodyBeads(place, density);
            float hx = BodyBeads(place + px, density), hy = BodyBeads(place + py, density);
            n = BodyBump(n, dx, dy, (hx - h) * 0.0012 * beads, (hy - h) * 0.0012 * beads);
            rough = lerp(rough, 0.06, saturate(h * 3.0) * beads);
        }
    }

    if (snow > 0.0)
    {
        albedo = lerp(albedo, BODY_SNOW_ALBEDO, snow);
        rough = lerp(rough, 0.8, snow);
        metal *= 1.0 - snow;
        ao = lerp(ao, 1.0, 0.6 * snow);
        // It has a thickness: its edges and lumps catch the light
        float near = 1.0 - smoothstep(0.003, 0.008, footprint);
        if (near > 0.0 && hold > 0.0)
        {
            float h = BodySnow(place, hold, lift, state.y) * 0.006 + BodyNoise(place * 120.0) * 0.0012;
            float hx = BodySnow(place + px, hold, lift, state.y) * 0.006 + BodyNoise((place + px) * 120.0) * 0.0012;
            float hy = BodySnow(place + py, hold, lift, state.y) * 0.006 + BodyNoise((place + py) * 120.0) * 0.0012;
            n = BodyBump(n, dx, dy, (hx - h) * near * snow, (hy - h) * near * snow);
        }
    }
}

#endif
