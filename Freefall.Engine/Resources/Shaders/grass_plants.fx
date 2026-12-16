// ═══════════════════════════════════════════════════════════════════════════
// Flowers, spikes, ferns and grain — plant cards as procedural plants (Amplification → Mesh → Pixel)
//
// Every instance in a Flowers or Spikes distance band becomes a small plant of PLANT_STEMS stems, one in a Ferns
// band a crown of FERN_FRONDS fronds, one in a Grain band a tuft of GRAIN_STEMS culms (routing in
// grass_procedural.hlsli; grass blades are grass_blades.fx).
// Geometry gives the structure — stems, where blooms and leaves sit, how fronds arch, which way they face, wind — and
// small parts of the variant's parts atlas (DecoratorVariant.PlantParts, rendered by
// Tools/BlenderKits/build_flowers.py) give the detail: a bloom cap seen from above, a crossed pair of spike strips,
// leaves, a frond, an ear. Each part fills most of its quad, so the alpha test wastes few pixels (a whole flower card
// is ~15% opaque). Without an atlas the parts are flat colours from the card.
// ═══════════════════════════════════════════════════════════════════════════
#define PROCEDURAL_KINDS(mode) ((mode) >= MODE_FLOWERS && (mode) <= MODE_GRAIN)   // this effect's kinds (AS, AS_Shadow)
#include "grass_procedural.hlsli"

#define PLANT_STEMS 3
#define STEM_SEGMENTS 4
#define STEM_VERTS 9            // 2 x STEM_SEGMENTS + 1
#define STEM_TRIS 7             // 2 x STEM_SEGMENTS - 1
#define LEAF_VERTS 6            // three rows of two: base, middle (where it bends down), tip
#define LEAF_TRIS 4
#define FLOWER_LEAVES 4         // two opposite pairs
#define CAP_SPOKES 8            // bloom cap: centre, a ring halfway out, the rim
#define CAP_VERTS (1 + 2 * CAP_SPOKES)
#define CAP_TRIS (3 * CAP_SPOKES)
#define SPIKE_LEAVES 2
#define SPIKE_SEGMENTS 4        // per spike strip; two strips crossed at right angles
#define SPIKE_STRIP_VERTS (2 * (SPIKE_SEGMENTS + 1))
#define SPIKE_STRIP_TRIS (2 * SPIKE_SEGMENTS)
#define FLOWER_VERTS (STEM_VERTS + FLOWER_LEAVES * LEAF_VERTS + CAP_VERTS)                 // 50
#define FLOWER_TRIS (STEM_TRIS + FLOWER_LEAVES * LEAF_TRIS + CAP_TRIS)                     // 47
#define SPIKE_VERTS (STEM_VERTS + SPIKE_LEAVES * LEAF_VERTS + 2 * SPIKE_STRIP_VERTS)       // 41
#define SPIKE_TRIS (STEM_TRIS + SPIKE_LEAVES * LEAF_TRIS + 2 * SPIKE_STRIP_TRIS)           // 31
#define FERN_FRONDS 10
#define FROND_SEGMENTS 6
#define FROND_VERTS (3 * (FROND_SEGMENTS + 1))  // rows of three: left edge, rachis, right edge (cupped)
#define FROND_TRIS (4 * FROND_SEGMENTS)
#define FERN_VERTS (FERN_FRONDS * FROND_VERTS)  // 210
#define FERN_TRIS (FERN_FRONDS * FROND_TRIS)    // 240
#define GRAIN_STEMS 6           // culms per tuft
#define CULM_SEGMENTS 3
#define CULM_VERTS 7            // 2 x CULM_SEGMENTS + 1
#define CULM_TRIS 5             // 2 x CULM_SEGMENTS - 1
#define EAR_SEGMENTS 3          // per ear strip; two strips crossed at right angles
#define EAR_STRIP_VERTS (2 * (EAR_SEGMENTS + 1))
#define EAR_STRIP_TRIS (2 * EAR_SEGMENTS)
#define GRAIN_VERTS (CULM_VERTS + LEAF_VERTS + 2 * EAR_STRIP_VERTS)   // 29
#define GRAIN_TRIS (CULM_TRIS + LEAF_TRIS + 2 * EAR_STRIP_TRIS)       // 21
#define GRAIN_EAR 0.18          // the ear (awns included) is this share of the plant's height, above the culm

// Atlas layout (build_flowers.py; UV v down): bloom from above centred at (0.25, 0.25) with radius 0.24; the leaf
// in the top-right cell from its base at v 0.49 up to its tip at v 0.01 around u 0.75; the spike in the left half
// from its base at v 0.99 to its tip at v 0.01 around u 0.25, a quarter as wide as it is tall.
#define BLOOM_UV float2(0.25, 0.25)
#define BLOOM_UV_RADIUS 0.245
#define LEAF_U 0.75
#define LEAF_HALF_U 0.11
#define SPIKE_U 0.25
#define SPIKE_HALF_U 0.125
#define SPIKE_FROM 0.35         // the spike strips cover the stem from here to its tip
// Ferns: one frond filling the atlas, base at v 0.99, tip at v 0.01, |u - 0.5| < FROND_HALF_U
#define FROND_HALF_U 0.245
#define FROND_WIDTH 0.85        // the atlas frond is half as wide as long; a male fern's less: squeeze it a little
#define FROND_CUP 0.18          // the frond's edges stand this share of its half-width above the rachis

struct PlantVertexData
{
    float3 WorldPos;
    float3 Normal;
    uint   Part;            // PART_GREEN, PART_BLOOM or PART_SPIKE: how the pixel shader lights it (below)
    float3 Color;           // flat colour, or the tint the atlas texel is multiplied by
    float2 UV;
    uint   Textured;        // 1 = sample the parts atlas
    // The wind's part: the sway (BentSway of GrassSwayIn) of the stem, frond or culm the vertex is on, its phase, and
    // the metres the vertex moves for a sway of 1. The sway is only added to the place (StemPoint), so last frame's
    // place is this one moved by last frame's sway less this one's times SwayReach (the motion vectors, MS). An ear
    // turns with its culm's sway as well: moved as the culm's top. Until 2026-12-16 the mesh shader made every vertex
    // again in last frame's wind: 0.06 of the flowers' 0.32 ms over TestWorld's meadow.
    float3 SwayNow;
    float  SwayPhase;
    float  SwayReach;
};

// How a part is lit (PS). The green (stems, leaves, fronds, grain) as the blades: the ground's normal with
// GREEN_OWN_NORMAL of its own facing, in the plants' soft light, so a meadow's green is lit as one. A bloom on its own
// normal, and BLOOM_SURFACE_LIGHT of its light as a plain surface's: with the ground's normal every bloom was as bright
// as the next from any side, and in the plants' light alone (0.2 to 0.8 of the sun over a full turn away from it) its
// own normal changed nothing one could see. A cap's normal flips on its underside; a spike's is the half of a round
// spike that faces the eye, the same from both faces of its strips. The kind rides above the atlas index in
// MSOutput.TextureIdx (PLANT_PART_SHIFT), so the vertex grows by nothing.
#define PART_GREEN 0u
#define PART_BLOOM 1u
#define PART_SPIKE 2u
#define PLANT_PART_SHIFT 25
#define PLANT_PART_BITS 0x06000000u     // under PLANT_WINTER_BITS, over any bindless index
#define GREEN_OWN_NORMAL 0.35
#define BLOOM_SURFACE_LIGHT 0.5         // 0 = lit as the plants, 1 = as a plain surface (undersides went black)

#define PLANT_MAX_GROWTH 4.0    // a thinned plant stands in for at most this many (its blooms grow by the square root: twice, not four times)

struct Stem
{
    float3 Root;
    float3 Up;
    float3 Dir;             // the way the stem leans
    float  Height;
    float  Lean;
    float  Yaw;
    float  Phase;
    float  Width;
    float  Brightness;
    float  Grow;            // the thinning's growth, as a length (PlantGrowth)
    float3 Sway;            // the wind at the tip per metre of height (GrassSway, the push once per plant)
    uint   Hash;            // more randomness for the stem's parts
};

// A plant the spawn's distance thinning kept (di.Kept < 1) stands in for 1 / Kept plants: its stems spread wider and
// its blooms and spikes grow by the square root, so their area, the colour they give the meadow, by the whole. Stems
// and leaves keep their size: the grass carries the green. 1 for ferns (not thinned).
float PlantGrowth(DecoInstance di)
{
    return sqrt(min(1.0 / max(di.Kept, 1e-4), PLANT_MAX_GROWTH));
}

Stem MakeStem(DecoInstance di, DecoratorSlot slot, uint stem, float dist, float push, float2 bend, WindFrame wind)
{
    uint h = pcg(asuint(di.InstanceSeed) ^ (stem * 0x9E3779B9u) ^ 0x51ED270Bu);
    Stem s;
    s.Grow = PlantGrowth(di);
    float2 disc = float2(Rand(h), Rand(h));
    float rootAngle = disc.y * 6.2831853;
    s.Root = di.Position + float3(cos(rootAngle), 0, sin(rootAngle)) * 0.4 * di.Scale.x * s.Grow * sqrt(disc.x);
    s.Up = normalize(lerp(float3(0, 1, 0), di.TerrainNormal, abs(slot.SlopeBias)));
    s.Height = di.Scale.y * lerp(0.6, 1.0, Rand(h));
    s.Yaw = Rand(h) * 6.2831853;
    s.Dir = float3(cos(s.Yaw), 0, sin(s.Yaw));
    s.Lean = lerp(0.04, 0.22, Rand(h));
    s.Phase = Rand(h) * 6.2831853;
    s.Width = max(0.004, dist * 0.0009);
    s.Brightness = lerp(0.8, 1.1, Rand(h));
    s.Sway = BentSway(GrassSwayIn(push, s.Phase, wind), bend);
    s.Hash = h;
    return s;
}

float3 StemPoint(Stem s, float t)
{
    return s.Root + s.Up * s.Height * t * (1.0 - 0.3 * s.Lean * t) + s.Dir * s.Height * s.Lean * t * t
         + s.Sway * (t * t * s.Height);
}

float3 StemTangent(Stem s, float t)
{
    return normalize(s.Up * (1.0 - 0.6 * s.Lean * t) + s.Dir * 2.0 * s.Lean * t);
}

// Vertex 'v' of a leaf: rows at its base, middle and tip, each as wide as the atlas' leaf strip (the texture's
// alpha draws the outline); it leaves the stem along 'outDir' and droops towards the tip
void LeafVertex(inout PlantVertexData o, uint v, float3 base, float3 outDir, float3 up, float len, float3 tint)
{
    float3 side = normalize(cross(up, outDir));
    float t = float(v / 2) * 0.5;
    float sideSign = (v & 1) ? 1.0 : -1.0;
    float halfWidth = len * LEAF_HALF_U / 0.48;
    o.WorldPos = base + outDir * len * t - up * len * 0.35 * t * t + side * sideSign * halfWidth;
    o.Normal = normalize(cross(side, outDir));
    o.Color = tint;
    o.UV = float2(LEAF_U + sideSign * LEAF_HALF_U, 0.49 - 0.48 * t);
    o.Textured = 1;
}

// Vertex 'vi' of a fern: FERN_FRONDS fronds from a small crown, spread unevenly round it. Each rises at 32..75
// degrees (most low and long, a few young ones standing up in the middle) and arches over (its elevation falls
// linearly along it, so its tip points down), is rolled a little about its rachis and cupped (edges higher than the
// rachis). The crown leans with the slope and a little its own way. The first version rose at 52..80 degrees with
// every axis near vertical: every plant the same upright shuttlecock. The frond's length is the instance height;
// its width the atlas' squeezed by FROND_WIDTH.
PlantVertexData FernVertex(DecoInstance di, DecoratorSlot slot, uint vi, float push, float2 pressed, WindFrame wind)
{
    uint frond = vi / FROND_VERTS;
    uint v = vi % FROND_VERTS;
    uint row = v / 3;
    uint column = v % 3;                    // 0 left edge, 1 rachis, 2 right edge
    uint h = pcg(asuint(di.InstanceSeed) ^ (frond * 0x9E3779B9u) ^ 0x2F6B3A15u);

    // The crown's axis: between straight up and the slope (SlopeBias), leaning its own way by up to ~17 degrees (a
    // hash of the instance only, so all fronds of a plant share it)
    uint hp = pcg(asuint(di.InstanceSeed) ^ 0x7A3C51E9u);
    float leanAngle = Rand(hp) * 6.2831853;
    float3 up = normalize(lerp(float3(0, 1, 0), di.TerrainNormal, abs(slot.SlopeBias))
                          + float3(cos(leanAngle), 0, sin(leanAngle)) * 0.3 * Rand(hp));
    float azimuth = di.Rotation + (frond + 0.9 * Rand(h)) * (6.2831853 / FERN_FRONDS);
    float3 out0 = float3(cos(azimuth), 0, sin(azimuth));
    float3 outDir = normalize(out0 - up * dot(out0, up));
    float young = Rand(h);                             // 1 = a young frond: shorter, standing up in the middle
    float len = di.Scale.y * lerp(1.1, 0.55, young) * lerp(0.9, 1.1, Rand(h));
    float rise = lerp(0.55, 1.3, young * young);       // radians above the ground at the base: most fronds spread
    float bend = lerp(0.9, 1.7, Rand(h));              // how far the elevation falls to the tip
    float roll = lerp(-0.35, 0.35, Rand(h));
    float phase = Rand(h) * 6.2831853;
    float brightness = lerp(0.85, 1.1, Rand(h));
    float3 root = di.Position + outDir * 0.05 * di.Scale.y;

    // Walk the rachis to this row: segment k points at elevation rise - bend * (k + 0.5) / segments
    float3 p = root;
    float segLen = len / FROND_SEGMENTS;
    for (uint k = 0; k < row; k++)
    {
        float e = rise - bend * (k + 0.5) / FROND_SEGMENTS;
        p += (outDir * cos(e) + up * sin(e)) * segLen;
    }
    float t = float(row) / FROND_SEGMENTS;
    float eRow = rise - bend * t;
    float3 tangent = outDir * cos(eRow) + up * sin(eRow);
    float3 side = normalize(cross(up, outDir));
    float3 normal = normalize(cross(tangent, side));
    float3 across = side * cos(roll) + normal * sin(roll);
    normal = normalize(cross(tangent, across));

    float halfWidth = len * FROND_HALF_U / 0.98 * FROND_WIDTH;
    float sideSign = float(column) - 1.0;              // -1, 0, 1
    p += across * sideSign * halfWidth + normal * abs(sideSign) * halfWidth * FROND_CUP;
    float3 sway = BentSway(GrassSwayIn(push, phase, wind), pressed);
    p += sway * (t * t * len * 0.6);

    PlantVertexData o;
    o.Part = PART_GREEN;
    o.SwayNow = sway;
    o.SwayPhase = phase;
    o.SwayReach = t * t * len * 0.6;
    o.WorldPos = p;
    o.Normal = normalize(normal - across * sideSign * FROND_CUP * 2.0);
    // Darker in the crown; old (long, low) fronds a little yellower and duller than the young ones in the middle
    float3 age = lerp(float3(1.12, 1.0, 0.78), float3(0.95, 1.0, 1.0), young);
    o.Color = slot.HealthyColor * age * brightness * lerp(0.55, 1.0, saturate(t / 0.4));
    o.UV = float2(0.5 + sideSign * FROND_HALF_U, 0.99 - 0.98 * t);
    o.Textured = 1;
    if (slot.PlantPartsIdx == 0)
    {
        StructuredBuffer<float4> colors = ResourceDescriptorHeap[BladeColorsSRV];
        float4 foliage = colors[di.SlotIdx * COLORS_PER_VARIANT + COLOR_FOLIAGE];
        if (foliage.a <= 0) foliage = colors[di.SlotIdx * COLORS_PER_VARIANT];
        o.Color *= foliage.rgb;
        o.Textured = 0;
    }
    return o;
}

// Triangle 'ti' of a fern: per frond, per segment two quads (left edge to rachis, rachis to right edge)
uint3 FernTriangle(uint ti)
{
    uint vb = (ti / FROND_TRIS) * FROND_VERTS;
    uint t = ti % FROND_TRIS;
    uint row = t / 4;
    uint quad = (t % 4) / 2;                          // 0 left half, 1 right half
    uint a = vb + row * 3 + quad;                     // this row's vertex on the quad's left
    uint b = a + 3;                                   // the next row's
    return (t & 1) ? uint3(a + 1, b + 1, b) : uint3(a, a + 1, b);
}

// Vertex 'vi' of a grain tuft: GRAIN_STEMS culms, each a stalk, one narrow leaf low on it and an ear of two strips
// crossed at right angles (the parts atlas' spike cell: the ear with its awns, from the side). A sown field is even:
// the culms stand nearly straight and nearly as tall as each other. The ear carries on from the culm's top and bends
// over by a nod of its own, more towards its tip, the way a ripe ear hangs; the wind sways the culm and the ear with it.
PlantVertexData GrainVertex(DecoInstance di, DecoratorSlot slot, uint vi, float dist, float push, float2 bend, WindFrame wind)
{
    uint culm = vi / GRAIN_VERTS;
    uint v = vi % GRAIN_VERTS;
    uint h = pcg(asuint(di.InstanceSeed) ^ (culm * 0x9E3779B9u) ^ 0x3C6EF372u);
    float grow = PlantGrowth(di);
    float2 disc = float2(Rand(h), Rand(h));
    float rootAngle = disc.y * 6.2831853;
    float3 root = di.Position + float3(cos(rootAngle), 0, sin(rootAngle)) * 0.4 * di.Scale.x * grow * sqrt(disc.x);
    float3 up = normalize(lerp(float3(0, 1, 0), di.TerrainNormal, abs(slot.SlopeBias)));
    float height = di.Scale.y * lerp(0.86, 1.0, Rand(h));
    float yaw = Rand(h) * 6.2831853;
    float3 dir = float3(cos(yaw), 0, sin(yaw));
    float lean = lerp(0.0, 0.08, Rand(h));
    float nod = lerp(0.12, 0.8, Rand(h));           // radians the ear's tip bends over from the culm's top
    float phase = Rand(h) * 6.2831853;
    float3 tint = slot.HealthyColor * lerp(0.82, 1.08, Rand(h));
    float culmLen = height * (1.0 - GRAIN_EAR);
    float earLen = height * GRAIN_EAR;
    float3 sway = BentSway(GrassSwayIn(push, phase, wind), bend);
    float3 side = float3(-dir.z, 0, dir.x);

    StructuredBuffer<float4> colors = ResourceDescriptorHeap[BladeColorsSRV];
    float4 foliage = colors[di.SlotIdx * COLORS_PER_VARIANT + COLOR_FOLIAGE];
    float4 bloom = colors[di.SlotIdx * COLORS_PER_VARIANT + COLOR_BLOOM];
    if (foliage.a <= 0) foliage = colors[di.SlotIdx * COLORS_PER_VARIANT];     // no green texels: the root band
    bool atlas = slot.PlantPartsIdx != 0;

    PlantVertexData o;
    o.Part = PART_GREEN;
    o.UV = 0;
    o.Textured = 0;
    o.SwayNow = sway;
    o.SwayPhase = phase;
    o.SwayReach = height;           // the ear: as the culm's top
    if (v < CULM_VERTS)
    {
        bool tip = v == 2 * CULM_SEGMENTS;
        float t = tip ? 1.0 : float(v / 2) / CULM_SEGMENTS;
        float sideSign = tip ? 0.0 : ((v & 1) ? 1.0 : -1.0);
        float width = max(0.004, dist * 0.0009);
        o.SwayReach = t * t * height;
        o.WorldPos = root + up * culmLen * t + dir * culmLen * lean * t * t + sway * (t * t * height)
                   + side * sideSign * 0.5 * width * (1.0 - 0.3 * t);
        o.Normal = normalize(cross(side, normalize(up + dir * 2.0 * lean * t)) + side * sideSign * 0.6);
        o.Color = foliage.rgb * tint * lerp(0.6, 1.0, saturate(t / 0.3));
        return o;
    }
    v -= CULM_VERTS;

    if (v < LEAF_VERTS)
    {
        // One narrow leaf a third of the way up, leaving the culm at a low angle and drooping
        uint hl = h;
        float t = lerp(0.25, 0.45, Rand(hl));
        float azimuth = yaw + 1.2 + 2.5 * Rand(hl);
        float3 outDir = normalize(float3(cos(azimuth), 0, sin(azimuth)) * cos(0.6) + up * sin(0.6));
        float3 base = root + up * culmLen * t + dir * culmLen * lean * t * t + sway * (t * t * height);
        LeafVertex(o, v, base, outDir, up, height * 0.3, tint);
        o.SwayReach = t * t * height;
        if (!atlas)
        {
            o.Color = foliage.rgb * tint;
            o.Textured = 0;
        }
        return o;
    }
    v -= LEAF_VERTS;

    // The ear: from the culm's top along its tangent there, bending over towards 'dir' segment by segment
    float3 top = root + up * culmLen + dir * culmLen * lean + sway * height;
    float3 tangent = normalize(up * culmLen + dir * 2.0 * culmLen * lean + sway * 2.0 * height);
    float3 over = dir - tangent * dot(dir, tangent);
    over = dot(over, over) > 1e-6 ? normalize(over) : side;
    uint strip = v / EAR_STRIP_VERTS;
    uint ev = v % EAR_STRIP_VERTS;
    uint row = ev / 2;
    float3 p = top;
    float segLen = earLen / EAR_SEGMENTS;
    for (uint k = 0; k < row; k++)
    {
        float a = nod * (k + 0.5) / EAR_SEGMENTS;
        p += (tangent * cos(a) + over * sin(a)) * segLen;
    }
    float aRow = nod * float(row) / EAR_SEGMENTS;
    float3 axis = tangent * cos(aRow) + over * sin(aRow);
    float3 across = strip == 0 ? normalize(cross(axis, over)) : over * cos(aRow) - tangent * sin(aRow);
    float sideSign = (ev & 1) ? 1.0 : -1.0;
    float halfWidth = earLen * SPIKE_HALF_U / 0.98 * grow;
    o.WorldPos = p + across * sideSign * halfWidth;
    o.Normal = normalize(cross(across, axis));
    o.Color = atlas ? tint : bloom.rgb * tint;
    o.UV = float2(SPIKE_U + sideSign * SPIKE_HALF_U, 0.99 - 0.98 * float(row) / EAR_SEGMENTS);
    o.Textured = atlas ? 1 : 0;
    return o;
}

// Triangle 'ti' of a grain tuft: per culm the stalk, the leaf (two quads), then the two ear strips
uint3 GrainTriangle(uint ti)
{
    uint t = ti % GRAIN_TRIS;
    uint vb = (ti / GRAIN_TRIS) * GRAIN_VERTS;
    if (t < CULM_TRIS)
        return StripTriangle(vb, t, CULM_SEGMENTS);
    t -= CULM_TRIS;
    vb += CULM_VERTS;
    if (t < LEAF_TRIS)
    {
        uint l = vb + (t / 2) * 2;
        return (t & 1) ? uint3(l + 1, l + 3, l + 2) : uint3(l, l + 1, l + 2);
    }
    t -= LEAF_TRIS;
    vb += LEAF_VERTS;
    uint l = vb + (t / EAR_STRIP_TRIS) * EAR_STRIP_VERTS + ((t % EAR_STRIP_TRIS) / 2) * 2;
    return (t & 1) ? uint3(l + 1, l + 3, l + 2) : uint3(l, l + 1, l + 2);
}

// Vertex 'vi' of a flower or spike plant: per stem the stalk, the leaves, then the bloom cap or the spike strips
// 'bend': the plant pushed aside by a body there (common.fx GrassBendAt), at its root
PlantVertexData PlantVertex(DecoInstance di, DecoratorSlot slot, uint vi, float dist, float push, float2 bend, WindFrame wind)
{
    if (di.Mode == MODE_FERNS)
        return FernVertex(di, slot, vi, push, bend, wind);
    if (di.Mode == MODE_GRAIN)
        return GrainVertex(di, slot, vi, dist, push, bend, wind);

    bool spikes = di.Mode == MODE_SPIKES;
    uint vertsPerStem = spikes ? SPIKE_VERTS : FLOWER_VERTS;
    uint v = vi % vertsPerStem;
    Stem s = MakeStem(di, slot, vi / vertsPerStem, dist, push, bend, wind);

    StructuredBuffer<float4> colors = ResourceDescriptorHeap[BladeColorsSRV];
    float4 foliage = colors[di.SlotIdx * COLORS_PER_VARIANT + COLOR_FOLIAGE];
    float4 bloom = colors[di.SlotIdx * COLORS_PER_VARIANT + COLOR_BLOOM];
    if (foliage.a <= 0) foliage = colors[di.SlotIdx * COLORS_PER_VARIANT];     // no green texels: the root band
    float3 tint = slot.HealthyColor * s.Brightness;
    bool atlas = slot.PlantPartsIdx != 0;

    PlantVertexData o;
    o.Part = PART_GREEN;
    o.UV = 0;
    o.Textured = 0;
    o.SwayNow = s.Sway;
    o.SwayPhase = s.Phase;
    o.SwayReach = s.Height;         // the cap, at the stem's top
    if (v < STEM_VERTS)
    {
        bool tip = v == 2 * STEM_SEGMENTS;
        float t = tip ? 1.0 : float(v / 2) / STEM_SEGMENTS;
        o.SwayReach = t * t * s.Height;
        float sideSign = tip ? 0.0 : ((v & 1) ? 1.0 : -1.0);
        float3 side = float3(-s.Dir.z, 0, s.Dir.x);
        o.WorldPos = StemPoint(s, t) + side * sideSign * 0.5 * s.Width * (1.0 - 0.4 * t);
        o.Normal = normalize(cross(side, StemTangent(s, t)) + side * sideSign * 0.6);
        o.Color = foliage.rgb * tint * lerp(0.6, 1.0, saturate(t / 0.3));
        return o;
    }
    v -= STEM_VERTS;

    uint leaves = spikes ? SPIKE_LEAVES : FLOWER_LEAVES;
    if (v < leaves * LEAF_VERTS)
    {
        // Flowers: opposite pairs at 30% and 55% of the stem, the second pair turned 90°; spikes: two long leaves low
        uint leaf = v / LEAF_VERTS;
        float t = spikes ? (leaf == 0 ? 0.18 : 0.3) : (leaf < 2 ? 0.3 : 0.55);
        float azimuth = s.Yaw + (leaf & 1) * 3.14159265 + (leaf >> 1) * 1.5707963 + 0.6;
        float elevation = spikes ? 0.9 : 0.6;                                   // radians above horizontal
        float3 outDir = normalize(float3(cos(azimuth), 0, sin(azimuth)) * cos(elevation) + s.Up * sin(elevation));
        LeafVertex(o, v % LEAF_VERTS, StemPoint(s, t), outDir, s.Up, s.Height * (spikes ? 0.32 : 0.22), tint);
        o.SwayReach = t * t * s.Height;
        if (!atlas)
        {
            o.Color = foliage.rgb * tint;
            o.Textured = 0;
        }
        return o;
    }
    v -= leaves * LEAF_VERTS;

    if (spikes)
    {
        // Two strips crossed at right angles along the top of the stem, a quarter as wide as long, following its
        // bend and sway
        uint strip = v / SPIKE_STRIP_VERTS;
        uint sv = v % SPIKE_STRIP_VERTS;
        float k = float(sv / 2) / SPIKE_SEGMENTS;
        float sideSign = (sv & 1) ? 1.0 : -1.0;
        float t = lerp(SPIKE_FROM, 1.0, k);
        o.SwayReach = t * t * s.Height;
        float halfWidth = s.Height * (1.0 - SPIKE_FROM) * SPIKE_HALF_U / 0.98 * s.Grow;
        float3 across = strip == 0 ? float3(-s.Dir.z, 0, s.Dir.x) : s.Dir;
        o.WorldPos = StemPoint(s, t) + across * sideSign * halfWidth;
        // The half of a round spike that faces the eye: outward from the stem at the strip's edges, towards the eye
        // down its middle, whichever face of the strip is seen. By each strip's own face one strip stood bright and
        // the crossed one dim, and the cross showed
        float3 axis = StemTangent(s, t);
        float3 toEye = CamPos - o.WorldPos;
        toEye -= axis * dot(toEye, axis);
        o.Normal = normalize(across * sideSign + (dot(toEye, toEye) > 1e-6 ? normalize(toEye) : across) * 0.6);
        o.Part = PART_SPIKE;
        o.Color = atlas ? tint : bloom.rgb * tint;
        o.UV = float2(SPIKE_U + sideSign * SPIKE_HALF_U, 0.99 - 0.98 * k);
        o.Textured = atlas ? 1 : 0;
        return o;
    }

    // Flowers: the bloom cap at the tip, each turned its own way between straight up and well over to the side,
    // its petals cupped up towards the rim
    float3 top = StemPoint(s, 1.0);
    uint hb = s.Hash;
    float3 facing = normalize(s.Up + s.Dir * lerp(0.2, 1.1, Rand(hb)));
    float3 u = normalize(cross(facing, abs(facing.y) < 0.99 ? float3(0, 1, 0) : float3(1, 0, 0)));
    float3 w = cross(facing, u);
    float radius = clamp(s.Height * 0.1, 0.02, 0.045) * lerp(0.75, 1.15, Rand(hb)) * s.Grow;
    float spin = Rand(hb) * 6.2831853;
    float ring = v == 0 ? 0.0 : (v <= CAP_SPOKES ? 0.5 : 1.0);
    float a = spin + (v == 0 ? 0.0 : float((v - 1) % CAP_SPOKES)) * (6.2831853 / CAP_SPOKES);
    float2 dir2 = float2(cos(a), sin(a));
    o.WorldPos = top + (u * dir2.x + w * dir2.y) * radius * ring + facing * radius * (0.05 * ring + 0.12 * ring * ring);
    // The cap's own facing, its petals turned a little outward towards the rim: the head shades as a shallow dome
    o.Normal = normalize(facing + (u * dir2.x + w * dir2.y) * 0.5 * ring);
    o.Part = PART_BLOOM;
    o.Color = atlas ? tint : bloom.rgb * tint;
    o.UV = BLOOM_UV + float2(dir2.x, -dir2.y) * BLOOM_UV_RADIUS * ring;
    o.Textured = atlas ? 1 : 0;
    return o;
}

// Triangle 'ti' of a plant: per stem the stalk, the leaves (two quads each), then the cap or the spike strips
uint3 PlantTriangle(uint mode, uint ti)
{
    if (mode == MODE_FERNS)
        return FernTriangle(ti);
    if (mode == MODE_GRAIN)
        return GrainTriangle(ti);
    bool spikes = mode == MODE_SPIKES;
    uint trisPerStem = spikes ? SPIKE_TRIS : FLOWER_TRIS;
    uint t = ti % trisPerStem;
    uint vb = (ti / trisPerStem) * (spikes ? SPIKE_VERTS : FLOWER_VERTS);
    if (t < STEM_TRIS)
        return StripTriangle(vb, t, STEM_SEGMENTS);
    t -= STEM_TRIS;
    vb += STEM_VERTS;

    uint leaves = spikes ? SPIKE_LEAVES : FLOWER_LEAVES;
    if (t < leaves * LEAF_TRIS)
    {
        uint l = vb + (t / LEAF_TRIS) * LEAF_VERTS + ((t % LEAF_TRIS) / 2) * 2;
        return (t & 1) ? uint3(l + 1, l + 3, l + 2) : uint3(l, l + 1, l + 2);
    }
    t -= leaves * LEAF_TRIS;
    vb += leaves * LEAF_VERTS;

    if (spikes)
    {
        uint l = vb + (t / SPIKE_STRIP_TRIS) * SPIKE_STRIP_VERTS + ((t % SPIKE_STRIP_TRIS) / 2) * 2;
        return (t & 1) ? uint3(l + 1, l + 3, l + 2) : uint3(l, l + 1, l + 2);
    }

    // Cap: a fan from the centre to the inner ring, then quads from the inner ring to the rim
    if (t < CAP_SPOKES)
        return uint3(vb, vb + 1 + t, vb + 1 + (t + 1) % CAP_SPOKES);
    t -= CAP_SPOKES;
    uint spoke = t / 2;
    uint next = (spoke + 1) % CAP_SPOKES;
    uint i0 = vb + 1 + spoke, i1 = vb + 1 + next;
    uint o0 = vb + 1 + CAP_SPOKES + spoke, o1 = vb + 1 + CAP_SPOKES + next;
    return (t & 1) ? uint3(i1, o1, o0) : uint3(i0, i1, o0);
}

// Mesh groups are small, as the blades' (grass_procedural.hlsli says why): 64 threads and room for 64 vertices, a
// run of a kind's parts (a flower's or spike's stem with its leaves and bloom, a fern's frond). A plant was a group
// declaring room for 256 vertices.
#define PLANT_THREADS 64
#define PLANT_GROUP_VERTS 64
#define PLANT_GROUP_TRIS 96     // three fronds are 63 vertices but 72 triangles (more than the threads: written in a loop)
#define MAX_GROUP_PLANTS 2      // a run of parts spans at most this many plants (PackClass)

// A kind's part: its vertices and triangles, and how many a plant has
void PartShape(uint mode, out uint verts, out uint tris, out uint parts)
{
    if (mode == MODE_FERNS) { verts = FROND_VERTS; tris = FROND_TRIS; parts = FERN_FRONDS; }
    else if (mode == MODE_GRAIN) { verts = GRAIN_VERTS; tris = GRAIN_TRIS; parts = GRAIN_STEMS; }
    else if (mode == MODE_SPIKES) { verts = SPIKE_VERTS; tris = SPIKE_TRIS; parts = PLANT_STEMS; }
    else { verts = FLOWER_VERTS; tris = FLOWER_TRIS; parts = PLANT_STEMS; }
}

// A plant is its parts; the parts of plants of one kind run on into each other, as many to a group as fit its 64
// vertices (a flower's or a spike's stem, three fronds)
uint PackClass(DecoInstance di, out uint units, out uint perGroup)
{
    uint verts, tris;
    PartShape(di.Mode, verts, tris, units);
    perGroup = min(min(PLANT_GROUP_VERTS / verts, PLANT_GROUP_TRIS / tris), (MAX_GROUP_PLANTS - 1) * units);
    return di.Mode - MODE_FLOWERS;
}

// What a group's parts share with the rest of their plant, worked out once per plant of the group (a thread each)
struct PlantSetup
{
    DecoInstance Instance;
    uint   PartsIdx;        // the slot's parts atlas, 0 = none
    float  Dist;
    float  Push;            // the wind's push (WindPush: two gust noises)
    float2 Bend;            // pushed aside by a body (common.fx GrassBendAt), now and as last frame had it
    float2 BendBefore;
    float3 Variation;       // large-scale variation (common.fx) x the ground at the root (spawn)
};

groupshared PlantSetup gs_Plants[MAX_GROUP_PLANTS];

// The group's run of parts; every thread calls it (it ends in a barrier)
void SetupPlants(uint gtid, ProceduralPayload payload, uint cls, uint firstUnit, uint count, uint parts)
{
    uint firstPlant = firstUnit / parts;
    if (gtid <= (firstUnit + count - 1) / parts - firstPlant)
    {
        StructuredBuffer<DecoInstance> instances = ResourceDescriptorHeap[BladeInstanceSRV];
        StructuredBuffer<DecoratorSlot> slots = ResourceDescriptorHeap[DecoratorSlotsIdx];
        PlantSetup p;
        p.Instance = instances[PayloadInstance(payload, cls, firstPlant + gtid)];
        p.PartsIdx = slots[p.Instance.SlotIdx].PlantPartsIdx;
        p.Dist = distance(CamPos, p.Instance.Position);
        p.Push = WindPush(p.Instance.Position.xz);
        p.Bend = GrassBendAt(p.Instance.Position.xz);
        p.BendBefore = GrassBendBefore(p.Instance.Position.xz);
        p.Variation = GroundVariation(p.Instance.Position.xz) * UnpackGroundTint(p.Instance.GroundTint);
        gs_Plants[gtid] = p;
    }
    GroupMemoryBarrierWithGroupSync();
}

// Group vertex 'vi' (part after part): its plant in gs_Plants and its index within the plant
void GroupVertex(uint vi, uint firstUnit, uint parts, uint partVerts, out uint plant, out uint plantVertex)
{
    uint unit = firstUnit + vi / partVerts;
    plant = unit / parts - firstUnit / parts;
    plantVertex = (unit % parts) * partVerts + vi % partVerts;
}

// Group triangle 'ti': the plant's triangle, its vertices renumbered into the group's
uint3 GroupTriangle(uint ti, uint mode, uint firstUnit, uint parts, uint partVerts, uint partTris)
{
    uint unit = firstUnit + ti / partTris;
    uint part = unit % parts;
    return PlantTriangle(mode, part * partTris + ti % partTris) - part * partVerts + (ti / partTris) * partVerts;
}

// ─── Mesh Shader ───────────────────────────────────────────────────────────

struct MSOutput
{
    float4 Position    : SV_POSITION;
    float3 Color       : COLOR0;
    float3 PartNormal  : NORMAL;
    nointerpolation float3 TerrainNormal : TEXCOORD0;
    float  Depth       : TEXCOORD1;
    float2 UV          : TEXCOORD2;
    // Parts atlas in the low 27 bits, 0 = flat colour; above them the plant's winter as its ground tint packs it
    // (ground_shape.hlsli UnpackPlantWinter), here so the vertex grows by nothing (the pass costs by mesh group size)
    nointerpolation uint TextureIdx : TEXCOORD3;
    float2 Motion      : TEXCOORD4;     // last frame's UV minus this frame's (common.fx MotionOfVertex)
};

[outputtopology("triangle")]
[numthreads(PLANT_THREADS, 1, 1)]
void MS(
    uint gtid : SV_GroupThreadID,
    uint3 gid : SV_GroupID,
    in payload ProceduralPayload payload,
    out vertices MSOutput verts[PLANT_GROUP_VERTS],
    out indices uint3 tris[PLANT_GROUP_TRIS])
{
    uint cls, firstUnit, count;
    GroupRun(payload, gid.x, cls, firstUnit, count);
    uint mode = MODE_FLOWERS + cls;
    uint partVerts, partTris, parts;
    PartShape(mode, partVerts, partTris, parts);
    uint vertCount = count * partVerts;
    uint primCount = count * partTris;
    SetMeshOutputCounts(vertCount, primCount);
    SetupPlants(gtid, payload, cls, firstUnit, count, parts);

    if (gtid < vertCount)
    {
        uint plant, plantVertex;
        GroupVertex(gtid, firstUnit, parts, partVerts, plant, plantVertex);
        PlantSetup p = gs_Plants[plant];
        StructuredBuffer<DecoratorSlot> slots = ResourceDescriptorHeap[DecoratorSlotsIdx];
        PlantVertexData pv = PlantVertex(p.Instance, slots[p.Instance.SlotIdx], plantVertex, p.Dist, p.Push, p.Bend, WindNow());
        MSOutput o;
        o.Position = mul(float4(pv.WorldPos, 1.0), ViewProjection);
        o.Color = pv.Color * p.Variation;
        o.PartNormal = pv.Normal;
        o.TerrainNormal = p.Instance.TerrainNormal;
        o.Depth = o.Position.w;
        o.UV = pv.UV;
        o.TextureIdx = (pv.Textured ? p.PartsIdx : 0) | (pv.Part << PLANT_PART_SHIFT) | (p.Instance.GroundTint & PLANT_WINTER_BITS);
        // Last frame's place: the same vertex of the same plant in last frame's wind (this frame's push), moved by the
        // change of its sway (PlantVertexData.SwayReach)
        float3 swayBefore = BentSway(GrassSwayIn(p.Push, pv.SwayPhase, WindBefore()), p.BendBefore);
        o.Motion = MotionOfVertex(pv.WorldPos, pv.WorldPos + (swayBefore - pv.SwayNow) * pv.SwayReach);
        verts[gtid] = o;
    }

    for (uint ti = gtid; ti < primCount; ti += PLANT_THREADS)
        tris[ti] = GroupTriangle(ti, mode, firstUnit, parts, partVerts, partTris);
}

// ─── Pixel Shader ──────────────────────────────────────────────────────────

struct PSOutput
{
    float4 Albedo : SV_Target0;
    float4 Normal : SV_Target1;
    float4 Data   : SV_Target2;
    float  Depth  : SV_Target3;
    uint   EntityId : SV_Target4;
    float2 Displacement : SV_Target5;
    float2 Motion : SV_Target6;     // last frame's UV minus this frame's (MotionVectors=true)
};

PSOutput PS(MSOutput input, bool isFrontFace : SV_IsFrontFace)
{
    float3 color = input.Color;
    uint partsIdx = input.TextureIdx & ~(PLANT_WINTER_BITS | PLANT_PART_BITS);
    uint part = (input.TextureIdx & PLANT_PART_BITS) >> PLANT_PART_SHIFT;
    if (partsIdx != 0)
    {
        Texture2D parts = ResourceDescriptorHeap[NonUniformResourceIndex(partsIdx)];
        // Half a mip sharper and a fixed cutoff: a lower cutoff with distance (as the cards) filled the gaps between
        // a fern's pinnae, and the fronds read as broad smooth leaves
        float4 texel = parts.SampleBias(ClampSampler, input.UV, -0.5);
        clip(texel.a - 0.5);
        color *= texel.rgb;
    }
    // Winter after the atlas: a dead bloom or frond is straw whatever colour it was. Frost on all of it alike (the
    // parts are small and stand up in the fall)
    color = WinterColour(color, UnpackPlantWinter(input.TextureIdx), 0.6);

    // The green as the blades, a bloom on its own normal with a share of a plain surface's light (PART_GREEN above)
    float3 partN = normalize(input.PartNormal);
    if (part != PART_SPIKE && !isFrontFace) partN = -partN;
    bool bloom = part != PART_GREEN;
    float3 N = bloom ? partN : normalize(lerp(input.TerrainNormal, partN, GREEN_OWN_NORMAL));

    PSOutput output;
    output.Albedo = float4(color, 0);
    output.Normal = float4(N, 1.0);
    // matte, no metal, ao 1; lit as vegetation (0.5), a bloom part of the way to a plain surface (1). Under 0.75 the
    // weather pass still takes it for a plant (decals_cs.hlsl)
    output.Data = float4(0.9, 0.0, 1.0, bloom ? lerp(0.5, 0.98, BLOOM_SURFACE_LIGHT) : 0.5);
    output.Depth = input.Depth;
    output.EntityId = 2u << 30;   // class 2: vegetation (decals_cs.hlsl receivers)
    output.Displacement = float2(0, 0);
    output.Motion = input.Motion;
    return output;
}

// ─── Shadow ────────────────────────────────────────────────────────────────
// Cascade 0 only, like the cards and blades (AS_Shadow launches only the plants inside it); textured parts cut
// their outline into the shadow too.

struct ShadowMSOutput
{
    float4 Position : SV_POSITION;
    float2 UV       : TEXCOORD0;
    nointerpolation uint TextureIdx : TEXCOORD1;
};

struct ShadowPrimAttribs
{
    uint RTIndex : SV_RenderTargetArrayIndex;
};

[outputtopology("triangle")]
[numthreads(PLANT_THREADS, 1, 1)]
void MS_Shadow(
    uint gtid : SV_GroupThreadID,
    uint3 gid : SV_GroupID,
    in payload ProceduralPayload payload,
    out vertices ShadowMSOutput verts[PLANT_GROUP_VERTS],
    out indices uint3 tris[PLANT_GROUP_TRIS],
    out primitives ShadowPrimAttribs primAttribs[PLANT_GROUP_TRIS])
{
    uint cls, firstUnit, count;
    GroupRun(payload, gid.x, cls, firstUnit, count);
    uint mode = MODE_FLOWERS + cls;
    uint partVerts, partTris, parts;
    PartShape(mode, partVerts, partTris, parts);
    uint vertCount = count * partVerts;
    uint primCount = count * partTris;
    SetMeshOutputCounts(vertCount, primCount);
    SetupPlants(gtid, payload, cls, firstUnit, count, parts);

    if (gtid < vertCount)
    {
        uint plant, plantVertex;
        GroupVertex(gtid, firstUnit, parts, partVerts, plant, plantVertex);
        PlantSetup p = gs_Plants[plant];
        StructuredBuffer<DecoratorSlot> slots = ResourceDescriptorHeap[DecoratorSlotsIdx];
        StructuredBuffer<CascadeData> cascades = ResourceDescriptorHeap[CascadeBufferSRVIdx];
        PlantVertexData pv = PlantVertex(p.Instance, slots[p.Instance.SlotIdx], plantVertex, p.Dist, p.Push, p.Bend, WindNow());
        ShadowMSOutput o;
        o.Position = mul(float4(pv.WorldPos, 1.0), cascades[0].VP);
        o.UV = pv.UV;
        o.TextureIdx = pv.Textured ? p.PartsIdx : 0;
        verts[gtid] = o;
    }

    for (uint ti = gtid; ti < primCount; ti += PLANT_THREADS)
    {
        tris[ti] = GroupTriangle(ti, mode, firstUnit, parts, partVerts, partTris);
        primAttribs[ti].RTIndex = 0;
    }
}

void PS_Shadow(ShadowMSOutput input)
{
    if (input.TextureIdx != 0)
    {
        Texture2D parts = ResourceDescriptorHeap[NonUniformResourceIndex(input.TextureIdx)];
        clip(parts.SampleLevel(ClampSampler, input.UV, 0).a - 0.5);
    }
}

// ─── Technique ─────────────────────────────────────────────────────────────

// @RenderState(RenderTargets=4, CullMode=None, MotionVectors=true)
technique11 GrassPlants
{
    pass Opaque
    {
        SetAmplificationShader(CompileShader(as_6_5, AS()));
        SetMeshShader(CompileShader(ms_6_5, MS()));
        SetPixelShader(CompileShader(ps_6_6, PS()));
    }

    pass Shadow
    {
        SetAmplificationShader(CompileShader(as_6_6, AS_Shadow()));
        SetMeshShader(CompileShader(ms_6_6, MS_Shadow()));
        SetPixelShader(CompileShader(ps_6_6, PS_Shadow()));
    }
}
