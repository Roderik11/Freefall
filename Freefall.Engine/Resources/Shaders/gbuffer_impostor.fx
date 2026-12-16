cbuffer PushConstants : register(b3)
{
    // Slots 0-1: Reserved for light/composition passes
    uint _reserved0;
    uint _reserved1;
    // Slots 2-3: PER-DRAW (command signature writes these)
    uint MeshPartId;                // 2: Index into MeshRegistry: the impostors' quad
    uint InstanceBaseOffset;        // 3: where the kind's list starts
    // Slots 4-8: PER-BATCH (FarForest.BindDraw)
    uint DescriptorBufIdx;          // 4: StructuredBuffer<FarTree>: the trees
    uint SortedIndicesIdx;          // 5: StructuredBuffer<uint>: the list drawn (the camera's, or the cascades')
    uint MeshRegistryIdx;           // 6: StructuredBuffer<MeshPartEntry>
    uint MaterialsIdx;              // 7: Index to materials buffer
    uint GlobalTransformBufferIdx;  // 8: StructuredBuffer<FarKind>: the kinds
    // Slots 9-15: Reserved
    uint _reserved9;
    uint _reserved10;
    uint _reserved11;
    uint _reserved12;
    uint _reserved13;
    uint _reserved14;
    uint _reserved15;
    // Slot 16: Debug
    uint DebugMode;             // 16: Debug visualization mode
    uint IndexedDraw;           // 17: 1 = an indexed draw, the vertex index is SV_VertexID (common.fx MeshVertexIndex)
    uint _reserved18;
    uint _reserved19;
    // Slots 20-21: Shadow pass
    uint ExpansionBufferIdx;    // 20
    uint CascadeBufferSRVIdx;   // 21: SRV: StructuredBuffer<CascadeData>
};

#include "common.fx"
#include "far_forest.hlsli"
#include "impostor.hlsli"
// @RenderState(RenderTargets=6, CullMode=None, LodFade=true, MotionVectors=true)

// Octahedral impostors in the far forest (Graphics/Impostors.cs, Graphics/FarForest.cs): a prefab past its hand-over as
// one quad that faces the viewer and shows what the prefab's own shaders wrote when it was captured from the three
// directions nearest the viewer's. Each pixel's view ray is followed to where it meets each of those views' pictures
// and on to the surface the picture shows there (its depth), so the three agree on what the pixel sees; their mean,
// by how near each view is, goes into the G-buffer with the surface's own depth. The cascades take the same from the
// light's direction.
//
// Everything is worked out in the prefab's own space, unscaled: the tree's matrix (scale, turn, place) takes it there
// and back.
//
// A kind that is turned freely (a rock, FAR_IMPOSTOR_BOXED) is drawn on the sides of its own box that face the viewer
// instead (the FarForestBox passes). Rocks lie half in the ground and half over one another, and the quad is as wide as
// the rock's bounding sphere: a dressed face was a dozen layers of quads and more, most of each beside its rock or
// under the ground, and every pixel of every layer walked the views (TestWorld's Dwarf massif, 2026-11-30: 3.9 ms for
// the camera and 2.8 ms for the cascades; with the pixels discarding at once 0.3 and 0.5). The box is what the rock
// fills, and its side is the nearest the surface can be, so those passes promise a depth no nearer than the
// triangle's (SV_DepthLessEqual, the cascades' SV_DepthGreaterEqual) and the depth test drops what lies behind the
// terrain or a nearer rock before it is shaded. A plant keeps the quad: its window is as wide as it reaches about its
// upright line already.

inline MaterialData GetMaterial(uint id)
{
    StructuredBuffer<MaterialData> materials = ResourceDescriptorHeap[MaterialsIdx];
    return materials[id];
}

SamplerState Sampler : register(s0);

// Coverage under this does not show (Impostors.CoverageCut: the atlas's mips keep the share over it)
#define IMPOSTOR_CUT 0.4

// Levels the atlas is read finer than a pixel's span asks for: the frame is drawn smaller than it is shown (a temporal
// upscaler takes its detail from finer texels than one a pixel, about -0.6 at Quality), and three views are mixed
#define IMPOSTOR_LOD_BIAS -0.75

// 1 paints every impostor: magenta on its quad, cyan in its box. Which of the things in a picture are impostors, and
// which way they are drawn (saved, it reloads at once). A comparison of 2026-11-28 showed "impostors" that were
// mostly other woods' crossmeshes; this is how it was found.
#define IMPOSTOR_SHOW 0

// Steps a ray takes through a freely turned kind's view to find its surface (ReadImpostor)
#define IMPOSTOR_SEARCH_STEPS 8

// Metres the cascades' depth is set back along the light: a picture's depth has steps of Depth / 128
#define IMPOSTOR_SHADOW_BIAS 0.35

// ── A tree's frame ──

struct ImpostorPlace
{
    row_major float4x4 World;
    float3 Scale2;              // its three axes' scales, squared
};

ImpostorPlace PlaceOf(FarTree tree, FarKind kind, float grow)
{
    ImpostorPlace p;
    p.World = FarGrow(FarTreeWorldOf(tree, kind), grow);
    p.Scale2 = float3(dot(p.World[0].xyz, p.World[0].xyz), dot(p.World[1].xyz, p.World[1].xyz), dot(p.World[2].xyz, p.World[2].xyz));
    return p;
}

float3 DirToModel(ImpostorPlace p, float3 dir)
{
    return float3(dot(dir, p.World[0].xyz), dot(dir, p.World[1].xyz), dot(dir, p.World[2].xyz)) / p.Scale2;
}

float3 PointToModel(ImpostorPlace p, float3 world)
{
    return DirToModel(p, world - p.World[3].xyz);
}

float3 PointToWorld(ImpostorPlace p, float3 model)
{
    return mul(float4(model, 1.0), p.World).xyz;
}

float3 NormalToWorld(ImpostorPlace p, float3 n)
{
    return normalize(p.World[0].xyz * (n.x / p.Scale2.x) + p.World[1].xyz * (n.y / p.Scale2.y) + p.World[2].xyz * (n.z / p.Scale2.z));
}

// ── The quad ──

// A corner of the quad (±1 both ways) for a viewer in the direction toViewer (model space, unit): in the picture plane
// through the centre, as wide and high as every view's window, and wider by what perspective adds to what stands in
// front of that plane (widen)
float3 QuadCorner(FarKind kind, float2 corner, float3 toViewer, float widen)
{
    float3 right, up;
    ImpostorFrameAxes(toViewer, right, up);
    return kind.ImpostorCentre + (right * (corner.x * kind.ImpostorHalfSize.x) + up * (corner.y * kind.ImpostorHalfSize.y)) * widen;
}

// How far before the plane through the centre the camera's quad stands: the window's depth, as near as nothing of the
// surface comes (ImpostorDepth is how far before or behind the views' planes it is), so the quad's pixel shader can
// promise a depth no nearer than the quad's and the depth test drops what the terrain or a nearer tree already hides
// before it is shaded. Never nearer than a quarter of the distance (as the widening was held before 2026-12-16).
float ImpostorFrontOf(FarKind kind, float distance)
{
    return min(kind.ImpostorDepth, 0.75 * distance);
}

// A corner of the box round a kind that is turned freely (FarKind.ImpostorBox, about ImpostorCentre), on the side
// across the axis corner.z (0, 1, 2: Impostors.Box) that faces the viewer; corner.xy = ±1 along the two other axes.
// towards: where the viewer is from the box's middle, or the way to the light; beyond: how far past that side's plane
// the viewer is, by axis. A side whose plane the viewer is not past would show its back: seen = false, it is not drawn.
float3 BoxCorner(FarKind kind, float3 corner, float3 towards, float3 beyond, out bool seen)
{
    float3 side = float3(towards.x >= 0.0 ? 1.0 : -1.0, towards.y >= 0.0 ? 1.0 : -1.0, towards.z >= 0.0 ? 1.0 : -1.0);
    float3 p;
    if (corner.z < 0.5)
    {
        p = float3(side.x, corner.x, corner.y);
        seen = beyond.x > 0.0;
    }
    else if (corner.z < 1.5)
    {
        p = float3(corner.y, side.y, corner.x);
        seen = beyond.y > 0.0;
    }
    else
    {
        p = float3(corner.x, corner.y, side.z);
        seen = beyond.z > 0.0;
    }
    return kind.ImpostorCentre + p * kind.ImpostorBox;
}

// ── Reading the three views ──

struct ImpostorSurface
{
    float Coverage;
    float3 Colour;
    float3 Normal;      // model space
    float Occlusion;
    float3 Point;       // model space: where the ray meets the surface
};

// origin, dir: the pixel's view ray in the model's space (dir unit, pointing away from the viewer); toViewer: the
// direction the views are chosen by, the same for the whole quad; lod: the atlas level; oneView: only the view nearest
// toViewer (a shadow: its silhouette and depth, at a cascade's texel of a metre; three reads a pixel for a plant
// instead of nine, eleven for a rock instead of thirty-three)
ImpostorSurface ReadImpostor(FarKind kind, MaterialData mat, float3 origin, float3 dir, float3 toViewer, float lod, bool oneView)
{
    Texture2D colourTex = ResourceDescriptorHeap[NonUniformResourceIndex(mat.AlbedoIdx)];
    Texture2D shapeTex = ResourceDescriptorHeap[NonUniformResourceIndex(mat.NormalIdx)];

    float frames = (float)(kind.Impostor & 0xFFu);
    bool hemi = (kind.Impostor & FAR_IMPOSTOR_HEMI) != 0u;
    float3 centre = kind.ImpostorCentre;
    float2 halfSize = kind.ImpostorHalfSize;
    float depthRange = kind.ImpostorDepth;
    float inset = 0.5 * exp2(ceil(lod)) / kind.ImpostorTile;

    float2 f[3];
    float3 weights;
    ImpostorTriangle(ImpostorEncode(toViewer, hemi), frames, f[0], f[1], f[2], weights);
    if (oneView)
    {
        float top = max(weights.x, max(weights.y, weights.z));
        weights = weights.x >= top ? float3(1, 0, 0) : (weights.y >= top ? float3(0, 1, 0) : float3(0, 0, 1));
    }

    ImpostorSurface s;
    s.Coverage = 0.0;
    s.Colour = 0.0;
    s.Normal = 0.0;
    s.Occlusion = 0.0;
    s.Point = 0.0;
    float3 fallback = origin;
    for (int k = 0; k < 3; k++)
    {
        float3 dk = ImpostorFrameDirection(f[k], frames, hemi);
        // Where the ray meets this view's picture plane, then where it meets the surface the picture shows there
        // A view the ray does not look into counts for nothing, and one it meets at a slant moves its depth by no more
        // than three times what it holds: the views of a whole sphere stand up to half a right angle apart, and a
        // depth divided by a cosine near nothing threw the surface tens of metres towards the viewer (a few rocks
        // cast shadows the size of their whole quad)
        float facing = -dot(dir, dk);
        float counts = smoothstep(0.15, 0.4, facing);
        if (oneView && weights[k] <= 0.0)   // not the one view: not read (the camera's pass reads all three: a
        {                                    // test here cost it 0.02 ms and saved nothing, measured)
            if (k == 0) fallback = origin;
            continue;
        }
        float3 hit;
        float2 t = ImpostorPlaneUV(origin, dir, centre, dk, halfSize, hit);
        float along = -max(facing, 0.33);
        float3 p;
        if (hemi)
        {
            // A plant stands free and its views are close together: the view's depth where the ray meets its plane says
            // how far before the plane the surface is, and the view is read again there
            float h = (shapeTex.SampleLevel(Sampler, ImpostorAtlasUV(f[k], t, frames, inset), lod).b * 2.0 - 1.0) * depthRange;
            p = hit + dir * (h / along);
        }
        else
        {
            // What is turned freely is a rock among rocks, sunk in them and in the ground, and its views stand further
            // apart: one step from the plane put buried rocks metres before the wall, whole, with shadows to match.
            // The ray is walked through the view's heights from where it enters the window's depth to where it leaves,
            // to the first place it is under the surface, and set between the last two steps.
            float reach = depthRange / -along;
            float before = 0.0, last = -reach;
            float found = reach;
            [loop] for (int i = 0; i <= IMPOSTOR_SEARCH_STEPS; i++)
            {
                float at = lerp(-reach, reach, (float)i / (float)IMPOSTOR_SEARCH_STEPS);
                float3 q = hit + dir * at;
                float2 tq = ImpostorPointUV(q, centre, dk, halfSize);
                float surface = ImpostorInside(tq) > 0.5
                    ? (shapeTex.SampleLevel(Sampler, ImpostorAtlasUV(f[k], tq, frames, inset), lod).b * 2.0 - 1.0) * depthRange
                    : -2.0 * depthRange;
                float above = dot(q - centre, dk) - surface;   // the ray over the surface here
                if (above <= 0.0)
                {
                    found = i == 0 ? at : lerp(last, at, before / max(before - above, 1e-4));
                    break;
                }
                before = above;
                last = at;
            }
            p = hit + dir * found;
        }
        float2 t2 = ImpostorPointUV(p, centre, dk, halfSize);
        float2 uv = ImpostorAtlasUV(f[k], t2, frames, inset);
        float4 shape = shapeTex.SampleLevel(Sampler, uv, lod);
        float4 colour = colourTex.SampleLevel(Sampler, uv, lod);
        float a = colour.a * ImpostorInside(t2) * weights[k] * counts;
        float h2 = (shape.b * 2.0 - 1.0) * depthRange;
        s.Coverage += a;
        s.Colour += colour.rgb * a;
        s.Normal += ImpostorNormalDecode(shape.rg, dk) * a;
        s.Occlusion += shape.a * a;
        s.Point += (hemi ? hit + dir * (h2 / along) : p) * a;
        if (k == 0) fallback = hit;
    }
    float inv = 1.0 / max(s.Coverage, 1e-4);
    s.Colour *= inv;
    s.Occlusion *= inv;
    s.Point = s.Coverage > 1e-4 ? s.Point * inv : fallback;
    s.Normal = dot(s.Normal, s.Normal) > 1e-8 ? normalize(s.Normal) : float3(0, 1, 0);
    return s;
}

// The atlas level for a pixel that spans `span` model units: a view's texel is HalfSize × 2 / Tile, wider than high or
// the other way round, so by the mean of the two
float ImpostorLod(FarKind kind, float span)
{
    float texel = 2.0 * sqrt(kind.ImpostorHalfSize.x * kind.ImpostorHalfSize.y) / kind.ImpostorTile;
    return clamp(log2(max(span / texel, 1e-6)) + IMPOSTOR_LOD_BIAS, 0.0, log2(kind.ImpostorTile) - 3.0);
}

// ── The G-buffer ──

struct VSOutput
{
    // Centroid: a pixel shader that promises its depth against the triangle's (PS_Box) must take its position so. With
    // one sample a pixel it is the pixel's middle all the same.
    linear noperspective centroid float4 Position : SV_POSITION;
    float3 ModelPos : TEXCOORD0;                    // the point on the quad or the box's side, in the model's space
    float3 ModelRay : TEXCOORD1;                    // from the camera to it (the camera is ModelPos - ModelRay everywhere)
    nointerpolation uint Entry : TEXCOORD2;         // the list's entry: tree | growth
    nointerpolation uint LodFade : TEXCOORD3;
    nointerpolation float3 Tint : TEXCOORD4;        // this tree's own colour (common.fx TreeTint); 1 for what is no plant
    float4 MotionNow : TEXCOORD5;
    float4 MotionBefore : TEXCOORD6;
};

// box: the kind's box in place of the quad (the FarForestBox pass: every kind of its run is boxed)
VSOutput FarForestVertex(uint primitiveVertexID, uint instanceID, bool box)
{
    StructuredBuffer<FarTree> trees = ResourceDescriptorHeap[DescriptorBufIdx];
    StructuredBuffer<uint> visible = ResourceDescriptorHeap[SortedIndicesIdx];
    StructuredBuffer<FarKind> kinds = ResourceDescriptorHeap[GlobalTransformBufferIdx];
    StructuredBuffer<MeshPartEntry> meshRegistry = ResourceDescriptorHeap[MeshRegistryIdx];
    MeshPartEntry part = meshRegistry[MeshPartId];
    uint vertexID = MeshVertexIndex(part, primitiveVertexID, primitiveVertexID, IndexedDraw);
    StructuredBuffer<float3> positions = ResourceDescriptorHeap[part.PosBufferIdx];
    float3 corner = positions[vertexID];                     // xy: the corner; z: a box's axis

    uint entry = visible[InstanceBaseOffset + instanceID];   // tree | growth (far_forest.hlsli thinning)
    FarTree tree = trees[entry & 0xFFFFFFu];
    FarKind kind = kinds[FarTreeKind(tree)];
    ImpostorPlace place = PlaceOf(tree, kind, FarEntryGrow(kind.HandTerm, entry >> 24, 255u));

    float3 eye = PointToModel(place, CamPos);
    float3 toEye = eye - kind.ImpostorCentre;
    bool seen = true;
    float3 model;           // the corner drawn
    float3 middle;          // where the quad's corner was in the plane through the centre: the sway and the motion
    float shrink = 1.0;     // what drawing it nearer did to sizes on it (the quad at the front: its distance / the middle's)
    if (box)
        model = middle = BoxCorner(kind, corner, toEye, abs(toEye) - kind.ImpostorBox, seen);
    else
    {
        // The quad stands at the front of the window (ImpostorFrontOf), as large as the window: the same rays as the
        // window through the centre widened by what perspective adds to what stands before it, so the same pixels
        float distance = max(length(toEye), 1e-3);
        float3 toViewer = toEye / distance;
        float front = ImpostorFrontOf(kind, distance);
        shrink = (distance - front) / distance;
        model = QuadCorner(kind, corner.xy, toViewer, 1.0) + toViewer * front;
        middle = QuadCorner(kind, corner.xy, toViewer, 1.0 / shrink);
    }
    float3 world = PointToWorld(place, model);
    float3 rest = PointToWorld(place, middle);

    VSOutput output;
    output.ModelPos = model;
    output.ModelRay = model - eye;
    output.Entry = entry;
    output.LodFade = 0;
    output.Tint = 1.0;

    // A plant bends about its foot in the scene wind as its cards did (common.fx TreeSway); the picture rides the quad.
    // The sway is the middle's, carried onto the front along the same rays (times shrink), so the quad shows as it did.
    float3 now = rest, before = rest;
    if ((kind.Impostor & FAR_IMPOSTOR_VEGETATION) != 0u)
    {
        float push = WindPush(tree.Position.xz);
        before = TreeSwayedBefore(rest, tree.Position, push);
        float3 sway = TreeSwayIn(rest, tree.Position, push, WindNow());
        now += sway;
        world += sway * shrink;
        output.Tint = TreeTint(tree.Position);
    }
    output.Position = mul(mul(float4(world, 1.0), View), Projection);
    output.MotionNow = MotionClip(now);
    output.MotionBefore = PrevMotionClip(before);

    uint fade = 0u;
    if (kind.HandTerm > 0.0)
    {
        // In place of its mesh's last LOD: its share came with the entry (far_forest_cull.hlsl), dithered in before
        // the mesh leaves
        uint share = (entry >> 24) >> 1;
        if (share < 127u) fade = max(share, 1u);
    }
    else if (!FarTierShows(FarTierCellOf(tree.Position), true, kind.Profile, fade))
        // The far side of the far tier: dithered in over its kind's band, cell by cell
        output.Position = float4(0.0, 0.0, 0.0, 1.0);
    if (fade != 0u)
        output.LodFade = fade;
    if (!seen)
        output.Position = float4(0.0, 0.0, 0.0, 1.0);
    return output;
}

VSOutput VS_FarForest(uint primitiveVertexID : SV_VertexID, uint instanceID : SV_InstanceID)
{
    return FarForestVertex(primitiveVertexID, instanceID, false);
}

VSOutput VS_FarForestBox(uint primitiveVertexID : SV_VertexID, uint instanceID : SV_InstanceID)
{
    return FarForestVertex(primitiveVertexID, instanceID, true);
}

struct PSOutput
{
    float4 Albedo : SV_Target0;
    float4 Normal : SV_Target1;
    float4 Data : SV_Target2;
    float  Depth : SV_Target3;
    uint   EntityId : SV_Target4;
    float2 Displacement : SV_Target5;
    float2 Motion : SV_Target6;     // last frame's UV minus this frame's (MotionVectors=true)
    float  SurfaceDepth : SV_Depth; // the captured surface's, not the quad's
};

// box: drawn on a side of the kind's box (the FarForestBox pass)
PSOutput Surface(VSOutput input, bool box)
{
    PSOutput output;
    LodFadeClip(input.Position.xy, input.LodFade);

    StructuredBuffer<FarTree> trees = ResourceDescriptorHeap[DescriptorBufIdx];
    StructuredBuffer<FarKind> kinds = ResourceDescriptorHeap[GlobalTransformBufferIdx];
    FarTree tree = trees[input.Entry & 0xFFFFFFu];
    FarKind kind = kinds[FarTreeKind(tree)];
    MaterialData mat = GetMaterial(kind.MaterialId);
    ImpostorPlace place = PlaceOf(tree, kind, FarEntryGrow(kind.HandTerm, input.Entry >> 24, 255u));

    // What a pixel spans in the model's space. The quad faces the viewer, so its own points' spacing is that; a box's
    // side is seen at a slant, so there it is the angle between neighbouring rays at the side's distance. The quad stands
    // at the front of the window: its spacing there, grown to the plane through the centre (ImpostorFrontOf).
    float3 ray = normalize(input.ModelRay);
    float3 eye = input.ModelPos - input.ModelRay;
    float span;
    if (box)
        span = length(input.ModelRay) * max(length(ddx(ray)), length(ddy(ray)));
    else
    {
        float distance = max(length(eye - kind.ImpostorCentre), 1e-3);
        span = max(length(ddx(input.ModelPos)), length(ddy(input.ModelPos)))
             * distance / (distance - ImpostorFrontOf(kind, distance));
    }
    ImpostorSurface s = ReadImpostor(kind, mat, input.ModelPos, ray,
                                     normalize(eye - kind.ImpostorCentre), ImpostorLod(kind, span), false);
    clip(s.Coverage - IMPOSTOR_CUT);

    float3 world = PointToWorld(place, s.Point);
    float4 clipPos = mul(mul(float4(world, 1.0), View), Projection);
    bool plant = (kind.Impostor & FAR_IMPOSTOR_VEGETATION) != 0u;

    output.Albedo = float4(s.Colour * mat.Tint * input.Tint, 0);
#if IMPOSTOR_SHOW
    output.Albedo.rgb = lerp(output.Albedo.rgb, box ? float3(0.0, 1.0, 1.0) : float3(1.0, 0.0, 1.0), 0.7);
#endif
    // A plant: its translucency beside the normal, the vegetation flag and class, as its leaves write them
    // (gbuffer_foliage.fx). Anything else: no shape normal (w 1), the plain flag.
    output.Normal = float4(NormalToWorld(place, s.Normal), plant ? kind.ImpostorSurface.y : 1.0);
    // The occlusion as the atlas holds it: what the prefab's own shaders wrote times its baked sky share, of which
    // a plant's atlas has only a part (Impostors.PlantSkyShare). A plant whose leaves carry shade levels brings its snow
    // as they do (common.fx SnowShadeFlag): with the vegetation flag's 0.5 the decal pass looked for its crown in the
    // cover map, which does not hold the far forest, and every impostor took the fall in full (2026-11-30)
    float flag = plant ? ((kind.Impostor & FAR_IMPOSTOR_SHADE_LEVELS) != 0u ? SnowShadeFlag(ImpostorSnowShade(s.Occlusion)) : 0.5)
                       : 1.0;
    output.Data = float4(kind.ImpostorSurface.x, plant ? 0.0 : kind.ImpostorSurface.y, s.Occlusion, flag);
    output.Depth = clipPos.w;
    output.SurfaceDepth = clipPos.z / clipPos.w;
    output.EntityId = plant ? (2u << 30) : 0u;      // class 2: vegetation (decals_cs.hlsl receivers)
    output.Displacement = float2(0, 0);
    output.Motion = MotionVector(input.MotionNow, input.MotionBefore);
    return output;
}

// The depth a pixel writes is promised never nearer than the triangle's (reversed: never greater), and with that the
// depth test runs before the shader for what the terrain, a nearer tree or a nearer rock already hides. A box's side is
// the nearest its surface can be; the quad stands at the front of its window (ImpostorFrontOf). Until 2026-12-16 the
// quad stood through the centre and wrote a plain SV_Depth: every layer of a far wood on the horizon was shaded.
struct PSOutputPromised
{
    float4 Albedo : SV_Target0;
    float4 Normal : SV_Target1;
    float4 Data : SV_Target2;
    float  Depth : SV_Target3;
    uint   EntityId : SV_Target4;
    float2 Displacement : SV_Target5;
    float2 Motion : SV_Target6;
    float  SurfaceDepth : SV_DepthLessEqual;
};

PSOutputPromised Promised(VSOutput input, bool box)
{
    PSOutput s = Surface(input, box);
    PSOutputPromised output;
    output.Albedo = s.Albedo;
    output.Normal = s.Normal;
    output.Data = s.Data;
    output.Depth = s.Depth;
    output.EntityId = s.EntityId;
    output.Displacement = s.Displacement;
    output.Motion = s.Motion;
    output.SurfaceDepth = s.SurfaceDepth;
    return output;
}

PSOutputPromised PS(VSOutput input)
{
    PSOutputPromised output = Promised(input, false);
    // The views' surfaces lie within the window's depth of their own planes, so a view at a slant to the ray can put a
    // point a little before the quad: held to the quad's depth, which keeps the promise
    output.SurfaceDepth = min(output.SurfaceDepth, input.Position.z);
    return output;
}

PSOutputPromised PS_Box(VSOutput input)
{
    return Promised(input, true);
}

// ── The sun's cascades ──

struct ShadowVSOutput
{
    linear noperspective centroid float4 Position : SV_POSITION;    // centroid: as VSOutput's, for PS_ShadowBox
    float3 ModelPos : TEXCOORD0;
    nointerpolation float3 ModelRay : TEXCOORD1;    // the way the light goes, in the model's space: the same all over
    nointerpolation uint Entry : TEXCOORD2;         // tree | growth | cascade
    nointerpolation uint RTIndex : SV_RenderTargetArrayIndex;
    float4 ClipDistance : SV_ClipDistance0;
};

// The way the light goes through a cascade: what its depth grows along
float3 CascadeForward(row_major float4x4 vp)
{
    return normalize(float3(vp._13, vp._23, vp._33));
}

// An entry of its kind's shadow list is (cascade, growth, tree; far_forest.hlsli), written by far_forest_cull.hlsl for
// the trees that cast. The quad faces the light and shows the views nearest the light's direction.
ShadowVSOutput FarForestShadowVertex(uint primitiveVertexID, uint instanceID, bool box)
{
    StructuredBuffer<FarTree> trees = ResourceDescriptorHeap[DescriptorBufIdx];
    StructuredBuffer<uint> entries = ResourceDescriptorHeap[SortedIndicesIdx];
    StructuredBuffer<FarKind> kinds = ResourceDescriptorHeap[GlobalTransformBufferIdx];
    StructuredBuffer<CascadeData> cascades = ResourceDescriptorHeap[CascadeBufferSRVIdx];
    StructuredBuffer<MeshPartEntry> meshRegistry = ResourceDescriptorHeap[MeshRegistryIdx];
    MeshPartEntry part = meshRegistry[MeshPartId];
    uint vertexID = MeshVertexIndex(part, primitiveVertexID, primitiveVertexID, IndexedDraw);
    StructuredBuffer<float3> positions = ResourceDescriptorHeap[part.PosBufferIdx];
    float3 corner = positions[vertexID];                     // xy: the corner; z: a box's axis

    uint entry = entries[InstanceBaseOffset + instanceID];   // tree | growth | cascade (far_forest.hlsli thinning)
    FarTree tree = trees[entry & 0x3FFFFFu];
    FarKind kind = kinds[FarTreeKind(tree)];
    ImpostorPlace place = PlaceOf(tree, kind, FarGrowOf((entry >> 22) & 0x7Fu, 127u));
    uint view = entry >> 29;

    float3 toLight = normalize(DirToModel(place, -CascadeForward(cascades[view].VP)));
    bool seen = true;
    float3 model;
    if (box)
        model = BoxCorner(kind, corner, toLight, abs(toLight) - 1e-4, seen);   // the light is far off: past every side it is not along
    else
        model = QuadCorner(kind, corner.xy, toLight, 1.0);
    float3 world = PointToWorld(place, model);
    if ((kind.Impostor & FAR_IMPOSTOR_VEGETATION) != 0u)
        world += TreeSway(world, tree.Position);

    ShadowVSOutput output;
    output.ModelPos = model;
    output.ModelRay = -toLight;
    output.Entry = entry;
    output.Position = ShadowClipPosition(float4(world, 1.0), view, false, CascadeBufferSRVIdx, output.RTIndex, output.ClipDistance);
    if (!seen)
        output.Position = float4(0.0, 0.0, 0.0, 1.0);
    return output;
}

ShadowVSOutput VS_FarForestShadow(uint primitiveVertexID : SV_VertexID, uint instanceID : SV_InstanceID)
{
    return FarForestShadowVertex(primitiveVertexID, instanceID, false);
}

ShadowVSOutput VS_FarForestShadowBox(uint primitiveVertexID : SV_VertexID, uint instanceID : SV_InstanceID)
{
    return FarForestShadowVertex(primitiveVertexID, instanceID, true);
}

float ShadowDepth(ShadowVSOutput input, bool box)
{
    StructuredBuffer<FarTree> trees = ResourceDescriptorHeap[DescriptorBufIdx];
    StructuredBuffer<FarKind> kinds = ResourceDescriptorHeap[GlobalTransformBufferIdx];
    StructuredBuffer<CascadeData> cascades = ResourceDescriptorHeap[CascadeBufferSRVIdx];
    FarTree tree = trees[input.Entry & 0x3FFFFFu];
    FarKind kind = kinds[FarTreeKind(tree)];
    MaterialData mat = GetMaterial(kind.MaterialId);
    ImpostorPlace place = PlaceOf(tree, kind, FarGrowOf((input.Entry >> 22) & 0x7Fu, 127u));
    row_major float4x4 vp = cascades[input.Entry >> 29].VP;

    float3 dir = normalize(input.ModelRay);
    float3 acrossX = ddx(input.ModelPos), acrossY = ddy(input.ModelPos);
    if (box)    // a box's side lies at a slant to the light: its points' spacing across the light's way
    {
        acrossX -= dir * dot(acrossX, dir);
        acrossY -= dir * dot(acrossY, dir);
    }
    float span = max(length(acrossX), length(acrossY));
    ImpostorSurface s = ReadImpostor(kind, mat, input.ModelPos, dir, -dir, ImpostorLod(kind, span), true);
    clip(s.Coverage - IMPOSTOR_CUT);

    float3 world = PointToWorld(place, s.Point) + CascadeForward(vp) * IMPOSTOR_SHADOW_BIAS;
    float4 clipPos = mul(float4(world, 1.0), vp);
    return clipPos.z / clipPos.w;
}

float PS_Shadow(ShadowVSOutput input) : SV_Depth
{
    return ShadowDepth(input, false);
}

// The side of the box towards the light is the nearest to it the surface can be (a cascade's depth grows away from
// the light), so what the terrain's shadow or a rock nearer the light already covers is not shaded. The pass takes
// no rasterizer bias (RasterBias=false): the early test goes by the triangle's depth, and the surface's own is set
// back above
float PS_ShadowBox(ShadowVSOutput input) : SV_DepthGreaterEqual
{
    return ShadowDepth(input, true);
}

technique11 GBuffer
{
    // The far forest (Graphics/FarForest.cs): drawn by name only, with the G-buffer's state and the cascades'
    pass FarForest
    {
        SetVertexShader(CompileShader(vs_6_6, VS_FarForest()));
        SetPixelShader(CompileShader(ps_6_6, PS()));
    }

    pass Shadow_FarForest
    {
        SetVertexShader(CompileShader(vs_6_6, VS_FarForestShadow()));
        SetPixelShader(CompileShader(ps_6_6, PS_Shadow()));
    }

    // The kinds that are turned freely, each on the sides of its box (FarForest's third run of draw commands)
    pass FarForestBox
    {
        SetVertexShader(CompileShader(vs_6_6, VS_FarForestBox()));
        SetPixelShader(CompileShader(ps_6_6, PS_Box()));
    }

    pass Shadow_FarForestBox
    {
        SetVertexShader(CompileShader(vs_6_6, VS_FarForestShadowBox()));
        SetPixelShader(CompileShader(ps_6_6, PS_ShadowBox()));
        SetRenderState(RasterBias=false)
    }
}
