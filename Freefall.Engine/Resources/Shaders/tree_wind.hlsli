// tree_wind.hlsli — trees moved by the wind their builder baked into them, without bones.
//
// A tree's mesh may carry (MeshData.Wind, MeshData.WindBranches, written by Tools/BlenderKits build_tree.py, read by
// ModelImporter "Baked wind") per vertex the point it turns about (a leaf card's stem; the wood's own vertices) and the
// branch it rides, and per mesh a table of branches: each one's base, its thickness there, the chord to its end and the
// branch it grows from. A vertex is turned outward in: its card about the card's stem, then about the base of its
// branch, then of that branch's parent, and so on to the trunk, each turn about the rest pose's pivot, as a bone chain
// would pose it but with no bones, no pose buffers and nothing per tree. The trunk's own bend (common.fx TreeSwayIn)
// comes last, in the world. A mesh without the data (MeshPartEntry.WindBufferIdx 0) keeps the trunk's bend alone.
//
// How a branch moves, as a beam fixed at its base: it sways at a rate going as its thickness over its length squared
// (big limbs slowly, thin branches quickly) and bends by a share going as length^1.5 over thickness squared (a
// softened r^-4 L^3), leaning with the wind's square and swinging about that, more in a gust (WindPush), and nods up
// and down. Every oscillation runs on WindPhase (never Time: see common.fx "Wind"), which turns at 0.8 + 0.12 x the
// wind's m/s radians a second: 1.4 at a moderate 5 m/s, where the rates below are in Hz.

#ifndef TREE_WIND_HLSLI
#define TREE_WIND_HLSLI

// MeshData.WindBranches (C# WindBranch, 32 bytes)
struct WindBranch
{
    float3 Pivot;      // where it leaves its parent (mesh space)
    float Radius;      // its thickness there (m)
    float3 Reach;      // the chord from the pivot to its end
    uint Parent;       // the branch it grows from, WIND_NO_BRANCH = the trunk
};

// 0 = the baked wind ignored, every tree on the wind by place as before (for timing one against the other)
#define TREE_WIND_BAKED 1

#define WIND_NO_BRANCH 0xFFFu          // WindBranch.None
#define WIND_MAX_LEVELS 4              // the builders keep three levels of branch under the trunk

// Sway rate (Hz at 5 m/s) = WIND_BRANCH_HZ x radius / length^2: a limb 0.2 m thick and 8 m long 0.4 Hz, a branch
// 6 cm and 3 m 0.8 Hz, a twig 3 cm and 1.5 m 1.7 Hz; no faster than 1.8 Hz (3 Hz shook a bush's twigs)
#define WIND_BRANCH_HZ 100.0
#define WIND_BRANCH_HZ_MIN 0.3
#define WIND_BRANCH_HZ_MAX 1.8
// Bend at full wind (radians) = WIND_BRANCH_FLEX x length^1.5 / radius^2: the limb above 0.007, the branch 0.016,
// the twig 0.021. A fifth of the first values: half of them still read as overtuned ("still a bit overtuned imho",
// the user, 2026-12-04), a third then "make the branches sway 30% less". Keep treegen.py _FLEX and _FLEX_MAX in step
// (the colliders are cut by the same bend).
#define WIND_BRANCH_FLEX 1.12e-5
#define WIND_BRANCH_FLEX_MAX 0.042
// A card about its stem: turned along its length (the spray flips, catching the light) and nodding across it, slowly
// (1.5-2.8 Hz read as rough). The turn fades with a vertex's distance from the stem past WIND_CARD_REACH, so a long
// card bends instead of swinging whole: a veil or a willow's curtain hangs several metres under the stem it shares
// with its chain, and turned whole its hem swung half a metre at the cards' rate ("they jiggle like crazy", the great
// elfwoods' veils). Its far end now moves no further than a card WIND_CARD_REACH long would; the chain's slow sway
// is its branch's.
#define WIND_CARD_HZ_MIN 0.8
#define WIND_CARD_HZ_MAX 1.6
#define WIND_CARD_TURN 0.078           // radians at full wind ("increase the leaf flutter by 30%", from 0.06)
#define WIND_CARD_CALM 0.013           // radians in a calm
#define WIND_CARD_REACH 0.6            // metres

// The phase per Hz: WindPhase turns 1.4 rad/s at 5 m/s
#define WIND_PHASE_PER_HZ (6.2831853 / 1.4)

float WindHash(float3 p)
{
    return frac(sin(dot(p, float3(12.9898, 78.233, 37.719))) * 43758.5453);
}

// ModelImporter.WindReader.Oct6
float3 WindOctDecode(uint code)
{
    float2 e = float2(code & 63u, (code >> 6) & 63u) / 63.0 * 2.0 - 1.0;
    float3 v = float3(e, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0)
        v.xy = (1.0 - abs(v.yx)) * select(v.xy >= 0.0, 1.0, -1.0);
    return normalize(v);
}

// v turned by 'turn' (axis times angle, radians), Rodrigues
float3 WindRotate(float3 v, float3 turn)
{
    float angle = length(turn);
    if (angle < 1e-6)
        return v;
    float3 k = turn / angle;
    float s, c;
    sincos(angle, s, c);
    return v * c + cross(k, v) * s + k * dot(k, v) * (1.0 - c);
}

// One frame's wind as a tree sees it, in its mesh's own space
struct TreeWindFrame
{
    float3 Wind;       // the way it blows (unit, horizontal in the world), zero in a calm
    float3 Up;
    float Strength;    // 0..1: calm .. 12 m/s
    float Push;        // the gust at the tree (common.fx WindPush)
    float Phase;
    float Seed;        // the tree's own, so no two trees swing together
};

TreeWindFrame TreeWindIn(row_major matrix World, float push, WindFrame w)
{
    TreeWindFrame f;
    float3x3 W3 = (float3x3)World;
    float3 wind = mul(W3, w.Direction);                       // world -> mesh (a turn and a scale: normalized)
    f.Wind = dot(wind, wind) > 1e-10 ? normalize(wind) : float3(0, 0, 0);
    f.Up = normalize(mul(W3, float3(0, 1, 0)));
    f.Strength = saturate(w.Strength / 12.0);
    f.Push = push;
    f.Phase = w.Phase;
    f.Seed = MacroHash(float2(World._41, World._43)) * 6.2831853;
    return f;
}

// A branch's turn about its pivot
float3 BranchTurn(WindBranch b, TreeWindFrame f)
{
    float L = max(length(b.Reach), 0.05);
    float3 a = b.Reach / L;
    float r = max(b.Radius, 0.004);
    float hz = clamp(WIND_BRANCH_HZ * r / (L * L), WIND_BRANCH_HZ_MIN, WIND_BRANCH_HZ_MAX);
    float flex = min(WIND_BRANCH_FLEX * L * sqrt(L) / (r * r), WIND_BRANCH_FLEX_MAX);
    float seed = WindHash(b.Pivot) * 6.2831853 + f.Seed;
    float t = f.Phase * hz * WIND_PHASE_PER_HZ;
    float swing = sin(t + seed) * 0.65 + sin(t * 1.73 + seed * 2.3) * 0.35;
    float bob = sin(t * 1.13 + seed * 1.7);
    float3 down = cross(a, f.Wind);                           // turns it toward where the wind blows, by how much it lies across it
    float3 nod = cross(a, f.Up);                              // up and down: about a level axis across it
    float nodLength = length(nod);
    nod = nodLength > 1e-3 ? nod / nodLength : float3(0, 0, 0);
    float s = f.Strength;
    float lean = s * s * (0.5 + 0.7 * saturate(f.Push));
    float sway = swing * s * (0.3 + 0.7 * s);
    return down * (flex * (lean + sway)) + nod * (flex * bob * (0.04 + 0.5 * s));
}

// A card's turn about its stem
float3 CardTurn(float3 stem, float3 along, TreeWindFrame f)
{
    float seed = WindHash(stem);
    float hz = lerp(WIND_CARD_HZ_MIN, WIND_CARD_HZ_MAX, seed);
    float t = f.Phase * hz * WIND_PHASE_PER_HZ + f.Seed;
    float flip = sin(t + seed * 40.0) * 0.6 + sin(t * 1.9 + seed * 23.0) * 0.4;
    float nod = sin(t * 1.31 + seed * 17.0);
    float amount = lerp(WIND_CARD_CALM, WIND_CARD_TURN, f.Strength) * (0.6 + 0.4 * saturate(f.Push));
    float3 across = cross(along, f.Up);
    float acrossLength = length(across);
    across = acrossLength > 1e-3 ? across / acrossLength : float3(0, 0, 0);
    return along * (flip * amount) + across * (nod * amount * 0.6);
}

// A vertex of a mesh with baked wind (part.WindBufferIdx != 0), moved in its mesh's space
float3 TreeWindLocal(MeshPartEntry part, uint vertexID, float3 pos, TreeWindFrame f)
{
    StructuredBuffer<float4> vertices = ResourceDescriptorHeap[part.WindBufferIdx];
    float4 data = vertices[vertexID];
    uint packed = (uint)data.w;                              // a whole number under 2^24, exact
    float3 stem = data.xyz;

    precise float3 p = pos;
    float3 o = pos - stem;
    float d2 = dot(o, o);
    if (d2 > 1e-8)
    {
        float fade = min(1.0, WIND_CARD_REACH * rsqrt(d2));      // a long card bends (WIND_CARD_REACH)
        p = stem + WindRotate(o, CardTurn(stem, WindOctDecode(packed >> 12), f) * fade);
    }

    uint b = packed & WIND_NO_BRANCH;
    if (b != WIND_NO_BRANCH)
    {
        StructuredBuffer<WindBranch> branches = ResourceDescriptorHeap[part.WindBranchBufferIdx];
        [loop]
        for (uint level = 0; level < WIND_MAX_LEVELS && b != WIND_NO_BRANCH; level++)
        {
            WindBranch branch = branches[b];
            p = branch.Pivot + WindRotate(p - branch.Pivot, BranchTurn(branch, f));
            b = branch.Parent;
        }
    }
    return p;
}

// A tree vertex's world position in a frame's wind 'w' (WindNow, or WindBefore for the motion vectors) with the gust
// 'push' at the tree: its branches and card where its mesh has baked wind, then the trunk's bend (TreeSwayIn)
float3 TreeWindWorld(MeshPartEntry part, uint vertexID, float3 pos, row_major matrix World, float push, WindFrame w)
{
    precise float3 rest = mul(float4(pos, 1.0f), World).xyz;
    float3 origin = float3(World._41, World._42, World._43);
    precise float3 sway = TreeSwayIn(rest, origin, push, w);
    if (!TREE_WIND_BAKED || part.WindBufferIdx == 0u)
        return rest + sway;
    precise float3 moved = TreeWindLocal(part, vertexID, pos, TreeWindIn(World, push, w));
    precise float3 world = mul(float4(moved, 1.0f), World).xyz + sway;
    return world;
}

#endif
