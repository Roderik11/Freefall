cbuffer PushConstants : register(b3)
{
    // Slots 0-1: Reserved for light/composition passes
    uint _reserved0;
    uint _reserved1;
    // Slots 2-3: PER-DRAW (command signature writes these)
    uint MeshPartId;                // 2: Index into MeshRegistry
    uint InstanceBaseOffset;        // 3: Base offset for instance ID (per-command)
    // Slots 4-8: PER-BATCH (set before ExecuteIndirect)
    uint DescriptorBufIdx;          // 4: StructuredBuffer<InstanceDescriptor>
    uint SortedIndicesIdx;          // 5: StructuredBuffer<uint> - sorted draw order indices
    uint MeshRegistryIdx;           // 6: StructuredBuffer<MeshPartEntry>
    uint MaterialsIdx;              // 7: Index to materials buffer
    uint GlobalTransformBufferIdx;  // 8: Index to global TransformBuffer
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
    uint ExpansionBufferIdx;    // 20: SRV: expansion buffer (cascadeIdx<<30 | instanceIdx)
    uint CascadeBufferSRVIdx;   // 21: SRV: StructuredBuffer<CascadeData>
};

#include "common.fx"
#include "tree_wind.hlsli"
// @RenderState(RenderTargets=6, CullMode=None, LodFade=true, MotionVectors=true, Far=Foliage)

// 1 = trees take their crown's normal from the mesh, 0 = the old dome out of the tree's base (VS, DomeNormal)
#define FOLIAGE_MESH_NORMALS 1

// How hard the leaves' own normals (the atlas's normal map) bend the crown's normal: 0 = not at all (PS). And while
// trying it: 1 = only on the right half of the screen, so one frame holds both (2026-12-04, the user: "why arent we
// using normals maps on leaves?")
#define LEAF_NORMALS 0
#define LEAF_NORMALS_STRENGTH 1.0
#define LEAF_NORMALS_SPLIT 0

// A leaf card's shade level (common.fx CROWN_SHADE_*): its light here, and its snow (common.fx SnowShadeFlag, read by
// decals_cs.hlsl) where its part carries levels (MESH_SHADE_LEVELS)

// 1 = paint the cards whose part carries levels by their level: red shut in .. blue in the open (a check, never left
// on; the snow paints over it where it lies)
#define SNOW_LEVELS_SHOW 0

// Foliage GBuffer shader — based on gbuffer.fx with:
// - Two-sided rendering (CullMode=None)
// - Backface normal flip via SV_IsFrontFace
// - Subsurface scattering approximation
// - Vegetation flag (data.a = 0.5)
// - Wind flutter animation
// - Distance-based alpha threshold

inline MaterialData GetMaterial(uint id)
{
    StructuredBuffer<MaterialData> materials = ResourceDescriptorHeap[MaterialsIdx];
    return materials[id];
}
#define GET_MATERIAL(id) GetMaterial(id)



struct VSOutput
{
    float4 Position : SV_POSITION;
    float3 Normal : NORMAL;
    float2 TexCoord : TEXCOORD0;
    float4 WorldPos : TEXCOORD1;
    nointerpolation uint MaterialID : TEXCOORD2;
    float Depth : TEXCOORD3;
    nointerpolation uint TransformSlot : TEXCOORD4;
    nointerpolation uint MeshPartIdx : TEXCOORD5;
    float CanopyAO : TEXCOORD6;     // 0 = deep inside / under the canopy, 1 = outer sunlit shell
    float3 DomeNormal : TEXCOORD7;  // original look (mostly up) — used for materials that have a normal map
    nointerpolation float3 TreeTint : TEXCOORD8;   // this tree's colour (common.fx TreeTint)
    nointerpolation uint LodFade : TEXCOORD9;      // DrawEntryFade (0 = no LOD crossfade)
    float4 MotionNow : TEXCOORD10;                 // this frame's clip position without jitter (common.fx MotionClip)
    float4 MotionBefore : TEXCOORD11;              // last frame's: last frame's transform and wind (PrevMotionClip)
    float CrownShade : TEXCOORD12;                 // 1 = a card in the open ... 0 = shut in (CROWN_SHADE_LEVELS)
    nointerpolation uint ShadeLevels : TEXCOORD13; // 1 = the part's cards carry levels (MESH_SHADE_LEVELS): its snow too
};

// Wind (common.fx). The crown rides its trunk's bend (TreeSway, as gbuffer_trunk.fx), and the leaves flutter about
// where they hang: clumps of ~0.75 m (from the rest position 'localPos', so a clump keeps its rhythm while the crown
// moves) each on their own rate and direction, harder in the gusts at the tree. Without per-leaf pivots in the mesh
// this is the best a vertex shader can do; a smooth function of the world position here (the first version) made
// waves run through the crown — "wiggles like it's underwater".
// In a frame's wind 'w' with the push at the tree 'push' (WindPush at the origin): last frame's for the motion vectors.
float3 WindDisplacementIn(float3 worldPos, float3 localPos, float3 origin, float push, WindFrame w)
{
    float3 sway = TreeSwayIn(worldPos, origin, push, w);

    float3 cell = floor(localPos / 0.75);
    float seed = MacroHash(cell.xz + cell.y * 17.0 + origin.xz);
    float rate = 0.8 + 0.4 * seed;
    float s = saturate(w.Strength / 12.0);
    float wave = sin(w.Phase * 7.0 * rate + seed * 40.0) * 0.6 + sin(w.Phase * 11.3 * rate + seed * 23.0) * 0.4;
    float amount = (0.01 + 0.05 * s) * (0.4 + 0.6 * saturate(push));
    float angle = seed * 6.2831853;
    return sway + float3(cos(angle), 0.4 * (seed - 0.5), sin(angle)) * wave * amount;
}

float3 WindDisplacement(float3 worldPos, float3 localPos, float3 origin)
{
    return WindDisplacementIn(worldPos, localPos, origin, WindPush(origin.xz), WindNow());
}

// A leaf's world position in a frame's wind: its branches and card where the mesh has baked wind (tree_wind.hlsli),
// else the tree's bend and the clumps' flutter above
float3 FoliageWindIn(MeshPartEntry part, uint vertexID, float3 pos, row_major matrix World, float push, WindFrame w)
{
    if (TREE_WIND_BAKED && part.WindBufferIdx != 0u)
        return TreeWindWorld(part, vertexID, pos, World, push, w);
    precise float3 rest = mul(float4(pos, 1.0f), World).xyz;
    precise float3 world = rest + WindDisplacementIn(rest, pos, float3(World._41, World._42, World._43), push, w);
    return world;
}

// World position with the wind, and clip position. Shared by VS and VS_Depth: the depth pre-pass and the Shade pass
// (Equal depth test) must give bit-identical depth, so the arithmetic is precise.
void FoliagePosition(MeshPartEntry part, uint vertexID, float3 pos, row_major matrix World, out float4 worldPos, out float4 clipPos)
{
    float2 origin = float2(World._41, World._43);
    precise float4 wp = float4(FoliageWindIn(part, vertexID, pos, World, WindPush(origin), WindNow()), 1.0f);
    precise float4 cp = mul(mul(wp, View), Projection);
    worldPos = wp;
    clipPos = cp;
}

VSOutput VS(uint primitiveVertexID : SV_VertexID, uint instanceID : SV_InstanceID)
{
    VSOutput output;

    StructuredBuffer<InstanceDescriptor> descriptors = ResourceDescriptorHeap[DescriptorBufIdx];
    StructuredBuffer<row_major matrix> globalTransforms = ResourceDescriptorHeap[GlobalTransformBufferIdx];
    StructuredBuffer<uint> sortedIndices = ResourceDescriptorHeap[SortedIndicesIdx];
    
    // Look up mesh buffer indices from MeshRegistry
    StructuredBuffer<MeshPartEntry> meshRegistry = ResourceDescriptorHeap[MeshRegistryIdx];
    MeshPartEntry part = meshRegistry[MeshPartId];
    
    uint vertexID = MeshVertexIndex(part, primitiveVertexID, primitiveVertexID, IndexedDraw);
    StructuredBuffer<float3> positions = ResourceDescriptorHeap[part.PosBufferIdx];
    StructuredBuffer<float3> normals = ResourceDescriptorHeap[part.NormBufferIdx];
    StructuredBuffer<float2> uvs = ResourceDescriptorHeap[part.UVBufferIdx];

    uint dataPos = InstanceBaseOffset + instanceID;
    uint packedIdx = sortedIndices[dataPos];
    uint idx = DrawEntryIndex(packedIdx);   // and the LOD crossfade's tags (lod_fade.hlsli)

    InstanceDescriptor desc = descriptors[idx];
    row_major matrix World = globalTransforms[desc.TransformSlot];

    float3 pos = positions[vertexID];
    float3 norm = normals[vertexID];
    float2 uv = uvs[vertexID];

    // Wind: the tree's bend plus the leaves' flutter, or its baked branches (identical in VS_Depth and VS_Shadow)
    float4 worldPos;
    FoliagePosition(part, vertexID, pos, World, worldPos, output.Position);

    output.WorldPos = worldPos;

    // Where the leaf was last frame: last frame's transform and wind (this frame's push, common.fx GrassSwayIn)
    row_major matrix prevWorld = PrevWorldMatrix(desc.TransformSlot, World);
    float3 prevOrigin = float3(prevWorld._41, prevWorld._42, prevWorld._43);
    float3 prevPos = FoliageWindIn(part, vertexID, pos, prevWorld, WindPush(prevOrigin.xz), WindBefore());
    output.MotionNow = MotionClip(worldPos.xyz);
    output.MotionBefore = PrevMotionClip(prevPos);

    // The crown's normal for foliage whose material has a normal map (the trees): the mesh's own, which is the crown's
    // volume as its generator wrote it (out of the bough mass the leaf belongs to, and up), so a crown has a lit side
    // and a shaded one and its bough masses read as masses. Until 2026-11-27 this was a dome out of the tree's base,
    // 3/4 straight up: every leaf of a tall crown faced the sky, and the tree was lit flat wherever its own shadows
    // did not resolve ("mostly flat lit except when very up close"); the far cards have had the crown's volume since
    // 2026-11-14 (gbuffer_crossmesh.fx), so the tree also changed its light where they took over.
    float3 treeOrigin = float3(World._41, World._42, World._43);
#if FOLIAGE_MESH_NORMALS
    output.DomeNormal = normalize(mul(float4(norm, 0.0f), World).xyz + float3(0, 1e-5, 0));
#else
    output.DomeNormal = normalize(lerp(float3(0, 1, 0), normalize(worldPos.xyz - treeOrigin), 0.25));
#endif
    output.TreeTint = TreeTint(treeOrigin);

    // Fake-volume canopy for foliage WITHOUT a normal map (e.g. Aquarius shrubs): normals point out of the leaf
    // part's bounding sphere, biased up — the dome lit them like flat ground, so they read as flat, bright blobs.
    float3 canopyCenterLocal = part.LocalBounds.xyz;
    float canopyRadius = max(part.LocalBounds.w, 0.01);
    float3 canopyCenter = mul(float4(canopyCenterLocal, 1.0f), World).xyz;
    float3 outward = normalize(worldPos.xyz - canopyCenter + float3(0, 1e-4, 0));
    output.Normal = normalize(lerp(float3(0, 1, 0), outward, 0.6));

    // Fake canopy self-occlusion: leaves deep inside and on the underside get less light
    float3 rel = (pos - canopyCenterLocal) / canopyRadius;              // -1..1 inside the bounding sphere
    float shell = smoothstep(0.15, 0.9, length(rel));                   // 0 core → 1 outer shell
    float top = saturate(rel.y * 0.5 + 0.5);                            // 0 bottom → 1 top
    output.CanopyAO = shell * lerp(0.55, 1.0, top);
    // (less a hair: a cell on the atlas's last column ends at u = 1 exactly, which is level 0)
    output.CrownShade = 1.0 - clamp(floor(uv.x - 0.0005), 0.0, CROWN_SHADE_LEVELS) / CROWN_SHADE_LEVELS;
    output.ShadeLevels = (part.Flags & MESH_SHADE_LEVELS) != 0u ? 1u : 0u;
    output.TexCoord = uv;
    output.TexCoord.y = 1 - output.TexCoord.y;
    output.MaterialID = desc.MaterialId;
    output.Depth = output.Position.w;
    output.TransformSlot = desc.TransformSlot;
    output.MeshPartIdx = desc.MeshPartIdx;
    output.LodFade = DrawEntryFade(packedIdx);
    // The far tier's near side: it dithers out as its far form dithers in (common.fx FarTierInstance)
    if (!FarTierInstance(desc.MeshPartIdx, World, output.LodFade))
        output.Position = float4(0.0, 0.0, 0.0, 1.0);
    return output;
}

struct PSOutput
{
    float4 Albedo : SV_Target0;
    float4 Normal : SV_Target1;
    float4 Data : SV_Target2;
    float  Depth : SV_Target3;
    uint   EntityId : SV_Target4;
    float2 Displacement : SV_Target5;
    float2 Motion : SV_Target6;          // last frame's UV minus this frame's (MotionVectors=true)
};

SamplerState Sampler : register(s0);

PSOutput PS(VSOutput input, bool isFrontFace : SV_IsFrontFace)
{
    PSOutput output;
    LodFadeClip(input.Position.xy, input.LodFade);

    MaterialData mat = GET_MATERIAL(input.MaterialID);
    Texture2D albedoTex = ResourceDescriptorHeap[NonUniformResourceIndex(mat.AlbedoIdx)];

    float4 color = albedoTex.Sample(Sampler, input.TexCoord);
    color.rgb *= mat.Tint * input.TreeTint; // Material Tint (default white), this tree's own colour

    // Distance-based alpha threshold — preserve coverage at distance
    float dist = length(input.WorldPos.xyz);
   // float alphaThreshold = lerp(0.5, 0.15, saturate((dist - 30.0) / 50.0));
   // clip(color.a - alphaThreshold);
    clip(color.a - 0.2f);

    // Use interpolated dome normal from VS — provides directional response
    // while still being smoothed enough to avoid harsh self-shadowing
    // No backface flip: both sides of each leaf card should receive equal lighting
    // Fake canopy volume only when the material has no normal map; normal-mapped foliage keeps the original shading
    bool fakeVolume = mat.NormalIdx == 0;
    float3 N = normalize(fakeVolume ? input.Normal : input.DomeNormal);

#if LEAF_NORMALS
    // The leaves' own normals (the atlas's: each leaf and shoot of the spray as rendered from above, in the card's
    // tangent space, green up the spray) bend the crown's normal by how each leaf leans across its card, so every leaf
    // catches the light of its own tilt while the crown keeps its lit and shaded sides. The card's frame comes from the
    // screen derivatives (the mesh carries the crown's normal, not the card's): the gradients of u and of v over its
    // plane, which stay right through a mirrored cell (flip) and on either side of the card.
    if (!fakeVolume && (!LEAF_NORMALS_SPLIT || input.Position.x > ViewportSize.x * 0.5))
    {
        float3 dp1 = ddx(input.WorldPos.xyz), dp2 = ddy(input.WorldPos.xyz);
        float2 duv1 = ddx(input.TexCoord), duv2 = ddy(input.TexCoord);
        float3 plane = cross(dp1, dp2);
        if (dot(plane, plane) > 1e-20)
        {
            plane = normalize(plane);
            float3 dp2perp = cross(dp2, plane), dp1perp = cross(plane, dp1);
            float3 T = dp2perp * duv1.x + dp1perp * duv2.x;      // along u
            float3 B = dp2perp * duv1.y + dp1perp * duv2.y;      // along the texture's v: down the cell
            Texture2D leafNormals = ResourceDescriptorHeap[NonUniformResourceIndex(mat.NormalIdx)];
            float2 lean = leafNormals.Sample(Sampler, input.TexCoord).rg * 2.0 - 1.0;
            lean.y = -lean.y;                                    // green is up the cell, B down it
            float3 tilt = T * rsqrt(max(dot(T, T), 1e-20)) * lean.x + B * rsqrt(max(dot(B, B), 1e-20)) * lean.y;
            N = normalize(N + tilt * LEAF_NORMALS_STRENGTH);
        }
    }
#endif

    // Subsurface scattering hint: store translucency in albedo alpha
    // The directional light shader can use this for wrap lighting
    float translucency = 0.0;
    if (mat.AOIdx != 0)
    {
        // If a translucency map (_t.dds) is bound, use it
        Texture2D tTex = ResourceDescriptorHeap[NonUniformResourceIndex(mat.AOIdx)];
        translucency = tTex.Sample(Sampler, input.TexCoord).r;
    }

    // Canopy occlusion darkens interior leaves (direct light too, via albedo) and feeds the ambient AO channel
    float crownShade = saturate(input.CrownShade);
    float canopyAO = fakeVolume ? lerp(0.35, 1.0, saturate(input.CanopyAO)) : lerp(CROWN_SHADE_SKY, 1.0, crownShade);
    float sunKept = fakeVolume ? lerp(0.6, 1.0, canopyAO) : lerp(CROWN_SHADE_SUN, 1.0, crownShade);
    output.Albedo = float4(color.rgb * sunKept, 0);
    output.Normal = float4(N, translucency); // store translucency in normal.w
    // roughness=0.7, metal=0, ao=canopy occlusion, flag=vegetation: 0.5, or the snow's shade where the card knows its level
    float flag = input.ShadeLevels != 0u && !fakeVolume ? SnowShadeFlag(crownShade) : 0.5;
    output.Data = float4(0.7, 0.0, canopyAO, flag);
#if SNOW_LEVELS_SHOW
    if (input.ShadeLevels != 0u && !fakeVolume)
        output.Albedo.rgb = lerp(float3(0.8, 0.0, 0.0), float3(0.2, 0.4, 1.0), crownShade);
#endif
    // The sprig's height over its card (common.fx PLANT_RELIEF): the linear depth stands that much nearer, as gbuffer.fx's
    // height maps do, and the decal pass reads it as the leaf's relief: the snow settles on the twigs first. Without it
    // a card took one even dose of snow and turned flat white (user, 2026-11-30)
    float depth = input.Depth;
    if (input.ShadeLevels != 0u && !fakeVolume && mat.DetailMaskIdx != 0)
    {
        Texture2D heightMap = ResourceDescriptorHeap[NonUniformResourceIndex(mat.DetailMaskIdx)];
        depth -= heightMap.Sample(Sampler, input.TexCoord).r * PLANT_RELIEF;
    }
    output.Depth = depth;
    output.Displacement = float2(0,0);
    output.EntityId = (input.TransformSlot << 8u) | (input.MeshPartIdx & 0xFFu) | (2u << 30);   // class 2: vegetation (decals_cs.hlsl receivers)
    output.Motion = MotionVector(input.MotionNow, input.MotionBefore);
    return output;
}

// Depth pre-pass (EngineSettings.DepthPrepass): the leaves' depth with the alpha test and the LOD crossfade's dither,
// nothing else. The Shade pass then runs PS only where its fragment is the one that wrote the depth (Equal), so each
// pixel runs the G-buffer shader once instead of once per leaf layer in front of it.
struct DepthVSOutput
{
    float4 Position : SV_POSITION;
    float2 TexCoord : TEXCOORD0;
    nointerpolation uint MaterialID : TEXCOORD1;
    nointerpolation uint LodFade : TEXCOORD2;
};

DepthVSOutput VS_Depth(uint primitiveVertexID : SV_VertexID, uint instanceID : SV_InstanceID)
{
    DepthVSOutput output;

    StructuredBuffer<InstanceDescriptor> descriptors = ResourceDescriptorHeap[DescriptorBufIdx];
    StructuredBuffer<row_major matrix> globalTransforms = ResourceDescriptorHeap[GlobalTransformBufferIdx];
    StructuredBuffer<uint> sortedIndices = ResourceDescriptorHeap[SortedIndicesIdx];
    StructuredBuffer<MeshPartEntry> meshRegistry = ResourceDescriptorHeap[MeshRegistryIdx];
    MeshPartEntry part = meshRegistry[MeshPartId];

    uint vertexID = MeshVertexIndex(part, primitiveVertexID, primitiveVertexID, IndexedDraw);
    StructuredBuffer<float3> positions = ResourceDescriptorHeap[part.PosBufferIdx];
    StructuredBuffer<float2> uvs = ResourceDescriptorHeap[part.UVBufferIdx];

    uint packedIdx = sortedIndices[InstanceBaseOffset + instanceID];
    InstanceDescriptor desc = descriptors[DrawEntryIndex(packedIdx)];
    row_major matrix World = globalTransforms[desc.TransformSlot];

    float4 worldPos;
    FoliagePosition(part, vertexID, positions[vertexID], World, worldPos, output.Position);
    output.TexCoord = uvs[vertexID];
    output.TexCoord.y = 1 - output.TexCoord.y;
    output.MaterialID = desc.MaterialId;
    output.LodFade = DrawEntryFade(packedIdx);
    if (!FarTierInstance(desc.MeshPartIdx, World, output.LodFade))   // as VS
        output.Position = float4(0.0, 0.0, 0.0, 1.0);
    return output;
}

void PS_Depth(DepthVSOutput input)
{
    LodFadeClip(input.Position.xy, input.LodFade);
    MaterialData mat = GET_MATERIAL(input.MaterialID);
    Texture2D albedoTex = ResourceDescriptorHeap[NonUniformResourceIndex(mat.AlbedoIdx)];
    clip(albedoTex.Sample(Sampler, input.TexCoord).a - 0.2f);
}


// Shadow pass
struct ShadowVSOutput
{
    float4 Position : SV_POSITION;
    float2 TexCoord : TEXCOORD0;
    nointerpolation uint MaterialID : TEXCOORD1;
    nointerpolation uint RTIndex : SV_RenderTargetArrayIndex;
    float4 ClipDistance : SV_ClipDistance0;
};

// Sun cascades, or point light cube faces when local
ShadowVSOutput ShadowVertex(uint primitiveVertexID, uint instanceID, bool local)
{
    ShadowVSOutput output;
    output.Position = float4(0, 0, 0, 1);
    output.TexCoord = float2(0, 0);
    output.MaterialID = 0;
    output.RTIndex = 0;

    StructuredBuffer<uint> expansion = ResourceDescriptorHeap[ExpansionBufferIdx];
    uint view, idx;
    DecodeShadowEntry(expansion[InstanceBaseOffset + instanceID], local, view, idx);

    StructuredBuffer<row_major matrix> globalTransforms = ResourceDescriptorHeap[GlobalTransformBufferIdx];
    
    // Look up mesh buffer indices from MeshRegistry
    StructuredBuffer<MeshPartEntry> meshRegistry = ResourceDescriptorHeap[MeshRegistryIdx];
    MeshPartEntry part = meshRegistry[MeshPartId];
    
    uint vertexID = MeshVertexIndex(part, primitiveVertexID, primitiveVertexID, IndexedDraw);
    StructuredBuffer<float3> positions = ResourceDescriptorHeap[part.PosBufferIdx];
    StructuredBuffer<float2> uvs = ResourceDescriptorHeap[part.UVBufferIdx];

    StructuredBuffer<InstanceDescriptor> descriptors = ResourceDescriptorHeap[DescriptorBufIdx];
    InstanceDescriptor desc = descriptors[idx];
    row_major matrix World = globalTransforms[desc.TransformSlot];

    float3 pos = positions[vertexID];

    // Match wind displacement from VS (it used a different weight here once: shadows moved unlike the leaves)
    float4 worldPos = float4(FoliageWindIn(part, vertexID, pos, World, WindPush(float2(World._41, World._43)), WindNow()), 1.0f);

    output.Position = ShadowClipPosition(worldPos, view, local, CascadeBufferSRVIdx, output.RTIndex, output.ClipDistance);
    output.TexCoord = uvs[vertexID];
    output.TexCoord.y = 1 - output.TexCoord.y;
    output.MaterialID = desc.MaterialId;
    if (!FarTierInstanceCasts(desc.MeshPartIdx, World))   // its far form casts from half way through the band
        output.Position = float4(0.0, 0.0, 0.0, 1.0);
    return output;
}

ShadowVSOutput VS_Shadow(uint primitiveVertexID : SV_VertexID, uint instanceID : SV_InstanceID)
{
    return ShadowVertex(primitiveVertexID, instanceID, false);
}

ShadowVSOutput VS_LocalShadow(uint primitiveVertexID : SV_VertexID, uint instanceID : SV_InstanceID)
{
    return ShadowVertex(primitiveVertexID, instanceID, true);
}

void PS_Shadow(ShadowVSOutput input)
{
    MaterialData mat = GET_MATERIAL(input.MaterialID);
    Texture2D albedoTex = ResourceDescriptorHeap[NonUniformResourceIndex(mat.AlbedoIdx)];
    float alpha = albedoTex.Sample(Sampler, input.TexCoord).a;
    clip(alpha - 0.2f);
}

technique11 GBuffer
{
    pass Opaque
    {
        SetVertexShader(CompileShader(vs_6_6, VS()));
        SetPixelShader(CompileShader(ps_6_6, PS()));
    }
    // EngineSettings.DepthPrepass: CommandBuffer draws DepthPrepass before every opaque batch, then Shade in Opaque's
    // place. Shade keeps the PS's discards: with no depth write they do not stop the early depth test.
    pass DepthPrepass
    {
        SetVertexShader(CompileShader(vs_6_6, VS_Depth()));
        SetPixelShader(CompileShader(ps_6_6, PS_Depth()));
        SetRenderState(RenderTargets=6, Blend=NoColor)
    }
    pass Shade
    {
        SetVertexShader(CompileShader(vs_6_6, VS()));
        SetPixelShader(CompileShader(ps_6_6, PS()));
        SetRenderState(RenderTargets=6, DepthWrite=false, DepthFunc=Equal)
    }
    
    pass Shadow
    {
        SetVertexShader(CompileShader(vs_6_6, VS_Shadow()));
        SetPixelShader(CompileShader(ps_6_6, PS_Shadow()));
    }

    pass LocalShadow
    {
        SetVertexShader(CompileShader(vs_6_6, VS_LocalShadow()));
        SetPixelShader(CompileShader(ps_6_6, PS_Shadow()));
    }
}
