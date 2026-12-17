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
    uint ExpansionBufferIdx;    // 20
    uint CascadeBufferSRVIdx;   // 21
};

#include "common.fx"
#include "body_weather.hlsli"
// @RenderState(RenderTargets=6, LodFade=true, MotionVectors=true)

inline MaterialData GetMaterial(uint id)
{
    StructuredBuffer<MaterialData> materials = ResourceDescriptorHeap[MaterialsIdx];
    return materials[id];
}
#define GET_MATERIAL(id) GetMaterial(id)

// Per-vertex bone weights (matches BoneWeight struct in Mesh.cs)
struct BoneWeight
{
    float4 BoneIDs;
    float4 Weights;
};

// What one renderer gives the effect (PersistentRenderer, InstanceData): a piece that moves as cloth (Components/Cloth,
// cloth.hlsl) hands over where its vertices are this frame, written by the running game and never saved.
struct Instance
{
    uint ClothVertices;      //= 0               -- The cloth's places and normals this frame (bindless, 2 float4 a vertex); 0 = skinned. Set by ClothSystem while it is simulated.
    uint ClothFirst;         //= 0               -- The first vertex they hold
    uint ClothCount;         //= 0               -- How many vertices they hold
    uint ClothBase;          //= 0               -- Where they start in that buffer (float4s): every cloth shares one pool
};

Instance LoadInstance(uint slot)
{
    ByteAddressBuffer all = ResourceDescriptorHeap[InstanceDataIdx];
    return all.Load<Instance>(slot * 128u);
}

// A vertex of a piece that moves as cloth: its simulated place and normal in object space, in place of skinning. False
// for a renderer that is not cloth this frame, and for a vertex the cloth does not hold (another LOD: w = 0).
bool ClothVertex(uint slot, uint vertexID, out float3 pos, out float3 norm)
{
    pos = 0;
    norm = float3(0, 1, 0);
    Instance inst = LoadInstance(slot);
    uint local = vertexID - inst.ClothFirst;
    if (inst.ClothVertices == 0u || vertexID < inst.ClothFirst || local >= inst.ClothCount)
        return false;
    StructuredBuffer<float4> cloth = ResourceDescriptorHeap[NonUniformResourceIndex(inst.ClothVertices)];
    float4 place = cloth[inst.ClothBase + local * 2u];
    if (place.w <= 0.0)
        return false;
    pos = place.xyz;
    norm = cloth[inst.ClothBase + local * 2u + 1u].xyz;
    return true;
}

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
    nointerpolation uint PickThrough : TEXCOORD6;   // 1 = part of the character the pick sees through (see PS)
    nointerpolation uint LodFade : TEXCOORD7;       // DrawEntryFade (0 = no LOD crossfade)
    float4 MotionNow : TEXCOORD8;                   // this frame's clip position without jitter (common.fx MotionClip)
    float4 MotionBefore : TEXCOORD9;                // last frame's: last frame's pose and transform (PrevMotionClip)
    float4 BodyPlace : TEXCOORD10;                  // the place in the rest pose (m) and how much it faces up (body_weather.hlsli)
    float BodySoak : TEXCOORD11;                    // how far it is under the line water has soaked the body to
    nointerpolation uint Body : TEXCOORD12;         // the body's weather (BodyWeatherBlock), 0 = none
};



VSOutput VS(uint primitiveVertexID : SV_VertexID, uint instanceID : SV_InstanceID)
{
    VSOutput output;

    // Instance data buffers - descriptor contains TransformSlot + MaterialId + BoneBufferIdx
    StructuredBuffer<InstanceDescriptor> descriptors = ResourceDescriptorHeap[DescriptorBufIdx];
    StructuredBuffer<row_major matrix> globalTransforms = ResourceDescriptorHeap[GlobalTransformBufferIdx];
    StructuredBuffer<uint> sortedIndices = ResourceDescriptorHeap[SortedIndicesIdx];
    
    // Get instance data position using InstanceBaseOffset + local instance ID
    uint dataPos = InstanceBaseOffset + instanceID;
    
    // sortedIndices contains compacted original instanceIdx, and the LOD crossfade's tags (lod_fade.hlsli)
    uint packedIdx = sortedIndices[dataPos];
    uint idx = DrawEntryIndex(packedIdx);
    
    // Double-indirect: use original instance index to look up per-instance data from descriptor
    InstanceDescriptor desc = descriptors[idx];
    uint slot = desc.TransformSlot;
    uint materialID = desc.MaterialId;
    row_major matrix World = globalTransforms[slot];
    
    // Negative-scale winding fix (see gbuffer.fx)
    float3x3 W3 = (float3x3)World;
    float det = determinant(W3);
    
    uint fetchID = primitiveVertexID;
    if (det < 0.0f)
    {
        uint triLocal = primitiveVertexID % 3;
        uint triBase = primitiveVertexID - triLocal;
        fetchID = triBase + (triLocal == 1u ? 2u : (triLocal == 2u ? 1u : 0u));
    }
    
    // Look up mesh buffer indices from MeshRegistry
    StructuredBuffer<MeshPartEntry> meshRegistry = ResourceDescriptorHeap[MeshRegistryIdx];
    MeshPartEntry part = meshRegistry[MeshPartId];
    
    // The vertex: from the part's indices at fetchID, or handed over by an indexed draw (never mirrored here)
    uint vertexID = MeshVertexIndex(part, primitiveVertexID, fetchID, IndexedDraw);
    
    // Mesh data buffers - use resolved vertexID
    StructuredBuffer<float3> positions = ResourceDescriptorHeap[part.PosBufferIdx];
    StructuredBuffer<float3> normals = ResourceDescriptorHeap[part.NormBufferIdx];
    StructuredBuffer<float2> uvs = ResourceDescriptorHeap[part.UVBufferIdx];
    
    float3 pos = positions[vertexID];
    float3 norm = normals[vertexID];
    float2 uv = uvs[vertexID];

    // The weather on the body, laid in the rest pose (a cape's too: its simulated place is where it hangs now)
    output.BodyPlace = 0;
    output.BodySoak = 0;
    output.Body = part.BoneWeightsBufferIdx != 0u ? BodyWeatherBlock(desc.BoneBufferIdx) : 0u;
    if (output.Body != 0u)
    {
        StructuredBuffer<BoneWeight> restWeights = ResourceDescriptorHeap[part.BoneWeightsBufferIdx];
        BoneWeight rw = restWeights[vertexID];
        BodyWeatherVertex(output.Body, pos, norm, rw.BoneIDs, rw.Weights, output.BodyPlace, output.BodySoak);
    }

    // Per-Animator bone buffer — loaded from per-instance descriptor (shared across SMRs). 0 = no pose yet (an
    // Animator that has not posed, or none): the bind pose, as SkinnedMeshRenderer.BoneBufferIdx says; reading
    // descriptor 0 instead was an invalid resource to GPU-based validation. A piece that moves as cloth has its
    // vertices' places from the simulation instead.
    float3 clothPos, clothNorm;
    float3 prevPos;     // the vertex in last frame's pose, for the motion vectors
    if (ClothVertex(desc.CustomDataIdx, vertexID, clothPos, clothNorm))
    {
        pos = clothPos;
        norm = clothNorm;
        prevPos = pos;  // the cloth's own motion is not kept: only its object's and the camera's
    }
    else if (desc.BoneBufferIdx != 0u)
    {
        StructuredBuffer<BoneWeight> boneWeights = ResourceDescriptorHeap[part.BoneWeightsBufferIdx];
        StructuredBuffer<row_major matrix> bones = ResourceDescriptorHeap[NonUniformResourceIndex(desc.BoneBufferIdx)];
        BoneWeight bw = boneWeights[vertexID];

        // Bone matrices — direct index, no offset!
        // Each Animator owns its own buffer, bones start at index 0.
        matrix bone0 = bones[(uint)bw.BoneIDs.x];
        matrix bone1 = bones[(uint)bw.BoneIDs.y];
        matrix bone2 = bones[(uint)bw.BoneIDs.z];
        matrix bone3 = bones[(uint)bw.BoneIDs.w];

        // Skinning transformation
        float4 skinned = float4(0, 0, 0, 0);
        float3 skinnedNormal = float3(0, 0, 0);

        skinned += mul(float4(pos, 1), bone0) * bw.Weights.x;
        skinned += mul(float4(pos, 1), bone1) * bw.Weights.y;
        skinned += mul(float4(pos, 1), bone2) * bw.Weights.z;
        skinned += mul(float4(pos, 1), bone3) * bw.Weights.w;

        skinnedNormal += mul(norm, (float3x3)bone0) * bw.Weights.x;
        skinnedNormal += mul(norm, (float3x3)bone1) * bw.Weights.y;
        skinnedNormal += mul(norm, (float3x3)bone2) * bw.Weights.z;
        skinnedNormal += mul(norm, (float3x3)bone3) * bw.Weights.w;

        // Last frame's pose: skinned again only when the character was posed this frame (PreviousBones). A slot
        // nothing was written to yet (a bone buffer just grown) holds zeros: this frame's pose then.
        prevPos = skinned.xyz;
        uint prevBonesIdx = PreviousBones(desc.BoneBufferIdx);
        if (prevBonesIdx != desc.BoneBufferIdx)
        {
            StructuredBuffer<row_major matrix> before = ResourceDescriptorHeap[NonUniformResourceIndex(prevBonesIdx)];
            matrix p0 = before[(uint)bw.BoneIDs.x];
            matrix p1 = before[(uint)bw.BoneIDs.y];
            matrix p2 = before[(uint)bw.BoneIDs.z];
            matrix p3 = before[(uint)bw.BoneIDs.w];
            float4 was = mul(float4(pos, 1), p0) * bw.Weights.x + mul(float4(pos, 1), p1) * bw.Weights.y
                       + mul(float4(pos, 1), p2) * bw.Weights.z + mul(float4(pos, 1), p3) * bw.Weights.w;
            if (p0._44 != 0.0)
                prevPos = was.xyz;
        }

        pos = skinned.xyz;
        norm = normalize(skinnedNormal);
    }
    else
        prevPos = pos;

    // Apply world transform
    float4 worldPos = mul(float4(pos, 1.0f), World);

    output.WorldPos = worldPos;
    output.Position = mul(mul(worldPos, View), Projection);

    // Where this vertex is and was: last frame's pose through last frame's transform
    float4 prevWorldPos = mul(float4(prevPos, 1.0f), PrevWorldMatrix(slot, World));
    output.MotionNow = MotionClip(worldPos.xyz);
    output.MotionBefore = PrevMotionClip(prevWorldPos.xyz);

    output.Normal = mul(norm, W3);
    output.TexCoord = uv;
    output.TexCoord.y = 1 - output.TexCoord.y;
    output.MaterialID = materialID;
    output.Depth = output.Position.w; // View-space Z (linear)
    output.TransformSlot = slot;
    output.MeshPartIdx = desc.MeshPartIdx;

    // All parts of one character draw with its animator's bone buffer, which is what tells it apart
    output.PickThrough = desc.BoneBufferIdx != 0u && any(PickThroughBones == desc.BoneBufferIdx) ? 1u : 0u;
    output.LodFade = DrawEntryFade(packedIdx);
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
    float2 Motion : SV_Target6;     // last frame's UV minus this frame's (MotionVectors=true)
};


// Shadow pass
struct ShadowVSOutput
{
    float4 Position : SV_POSITION;
    float2 TexCoord : TEXCOORD0;
    nointerpolation uint MaterialID : TEXCOORD1;
    nointerpolation uint RTIndex : SV_RenderTargetArrayIndex;
    float4 ClipDistance : SV_ClipDistance0;
};

SamplerState Sampler : register(s0);
SamplerState TrilinearSampler : register(s4);  // displacement/height maps — no aniso

// Shadow vertex shader - skinned, single-pass multi-view via expansion buffer
// (sun cascades, or point light cube faces when local)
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
    
    // Per-Animator bone buffer from per-instance descriptor
    StructuredBuffer<InstanceDescriptor> descriptors = ResourceDescriptorHeap[DescriptorBufIdx];
    InstanceDescriptor desc = descriptors[idx];

    row_major matrix World = globalTransforms[desc.TransformSlot];

    uint vertexID = MeshVertexIndex(part, primitiveVertexID, primitiveVertexID, IndexedDraw);

    StructuredBuffer<float3> positions = ResourceDescriptorHeap[part.PosBufferIdx];
    StructuredBuffer<float2> uvs = ResourceDescriptorHeap[part.UVBufferIdx];

    float3 pos = positions[vertexID];

    // 0 = no pose yet: the bind pose (VS above); cloth: the simulated place
    float3 clothPos, clothNorm;
    if (ClothVertex(desc.CustomDataIdx, vertexID, clothPos, clothNorm))
        pos = clothPos;
    else if (desc.BoneBufferIdx != 0u)
    {
        StructuredBuffer<BoneWeight> boneWeights = ResourceDescriptorHeap[part.BoneWeightsBufferIdx];
        StructuredBuffer<row_major matrix> bones = ResourceDescriptorHeap[NonUniformResourceIndex(desc.BoneBufferIdx)];
        BoneWeight bw = boneWeights[vertexID];

        // Direct bone index — no offset
        matrix bone0 = bones[(uint)bw.BoneIDs.x];
        matrix bone1 = bones[(uint)bw.BoneIDs.y];
        matrix bone2 = bones[(uint)bw.BoneIDs.z];
        matrix bone3 = bones[(uint)bw.BoneIDs.w];

        float4 skinned = float4(0, 0, 0, 0);
        skinned += mul(float4(pos, 1), bone0) * bw.Weights.x;
        skinned += mul(float4(pos, 1), bone1) * bw.Weights.y;
        skinned += mul(float4(pos, 1), bone2) * bw.Weights.z;
        skinned += mul(float4(pos, 1), bone3) * bw.Weights.w;
        pos = skinned.xyz;
    }

    float4 worldPos = mul(float4(pos, 1.0f), World);
    output.Position = ShadowClipPosition(worldPos, view, local, CascadeBufferSRVIdx, output.RTIndex, output.ClipDistance);
    output.TexCoord = uvs[vertexID];
    output.TexCoord.y = 1 - output.TexCoord.y;
    output.MaterialID = desc.MaterialId;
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

// Shadow pixel shader - alpha test only, depth written by hardware
void PS_Shadow(ShadowVSOutput input)
{
    MaterialData mat = GET_MATERIAL(input.MaterialID);
    Texture2D albedoTex = ResourceDescriptorHeap[NonUniformResourceIndex(mat.AlbedoIdx)];
    float alpha = albedoTex.Sample(Sampler, input.TexCoord).a;
    clip(alpha - 0.25f);
}

PSOutput PS(VSOutput input)
{
    PSOutput output;
    LodFadeClip(input.Position.xy, input.LodFade);

    uint materialID = input.MaterialID;

    // Material lookup via MaterialID indirection
    MaterialData mat = GET_MATERIAL(materialID);
    Texture2D albedoTex = ResourceDescriptorHeap[NonUniformResourceIndex(mat.AlbedoIdx)];
    
    float4 color = albedoTex.Sample(Sampler, input.TexCoord);
    color.rgb *= mat.Tint;                  // Material Tint (default white)
    // Alpha test: hair, beard and eyebrow cards, torn cloth, visor slits. An albedo whose alpha channel holds
    // something else than opacity (a mask) must be imported with IgnoreAlpha, or it gets holes here.
    clip(color.a - 0.25f);

    // The pick hole: the one pixel a game reads its aim from (the crosshair) is left open by the
    // character the pick was asked to see through, the player's own. What is behind then shows in
    // all targets of that pixel, so the pick gets the entity, depth and normal of what the
    // crosshair is really on.
    if (input.PickThrough != 0u && all(abs(input.Position.xy - PickPixel) < 0.5f))
        discard;

    // PBR material properties — defaults for meshes without PBR textures
    float roughness = 0.65;
    float metal = 0.0;
    float ao = 1.0;
    
    // Sample PBR textures if bound (index 0 = not bound)
    // RoughnessIdx holds a specular map — invert to get roughness
    if (mat.RoughnessIdx != 0) { Texture2D rTex = ResourceDescriptorHeap[NonUniformResourceIndex(mat.RoughnessIdx)]; roughness = 1.0 - rTex.Sample(Sampler, input.TexCoord).r; }
    if (mat.MetallicIdx  != 0) { Texture2D mTex = ResourceDescriptorHeap[NonUniformResourceIndex(mat.MetallicIdx)];  metal     = mTex.Sample(Sampler, input.TexCoord).r; }
    if (mat.AOIdx        != 0) { Texture2D aTex = ResourceDescriptorHeap[NonUniformResourceIndex(mat.AOIdx)];        ao        = aTex.Sample(Sampler, input.TexCoord).r; }
    
    // Emissive: its luminance (texture × tint × EmissiveIntensity in nits), pre-exposed, takes the albedo's place
    // where it outshines a lit surface (gbuffer.fx)
    float emissiveMask = 0;
    if (mat.EmissiveIdx != 0)
    {
        Texture2D eTex = ResourceDescriptorHeap[NonUniformResourceIndex(mat.EmissiveIdx)];
        float3 emissive = eTex.Sample(Sampler, input.TexCoord).rgb * mat.EmissiveColor * (mat.EmissiveIntensity * EmissiveExposure);
        emissiveMask = saturate(max(emissive.r, max(emissive.g, emissive.b)));
        color.rgb = lerp(color.rgb, emissive, emissiveMask);
    }
    
    
    // Normal mapping via cotangent frame (no tangent buffer needed)
    float3 N = normalize(input.Normal);
    float3 faceNormal = N;
    
    // Cotangent frame from screen-space derivatives (shared by base + detail normals)
    float3 dp1 = ddx(input.WorldPos.xyz);
    float3 dp2 = ddy(input.WorldPos.xyz);
    float2 duv1 = ddx(input.TexCoord);
    float2 duv2 = ddy(input.TexCoord);
    
    float3 dp2perp = cross(dp2, N);
    float3 dp1perp = cross(N, dp1);
    float3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    float3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    
    // Fix TBN handedness for mirrored geometry (negative-scale transforms)
    // Without this, mirrored instances get inverted normal map lighting
    float handedness = dot(cross(T, B), N) < 0.0 ? -1.0 : 1.0;
    T *= handedness;
    
    float invmax = rsqrt(max(dot(T, T), dot(B, B)));
    float3x3 TBN = float3x3(T * invmax, B * invmax, N);
    
    if (mat.NormalIdx != 0)
    {
        Texture2D normalTex = ResourceDescriptorHeap[NonUniformResourceIndex(mat.NormalIdx)];
        //float3 texNormal = normalTex.Sample(Sampler, input.TexCoord).rgb * 2.0 - 1.0;
        
        float2 nXY = normalTex.Sample(Sampler, input.TexCoord).rg * 2.0 - 1.0;
        nXY.y = -nXY.y; // Flip Y: OpenGL (Unity) → DirectX convention
        float3 texNormal = float3(nXY, sqrt(max(0.001, 1.0 - dot(nXY, nXY))));
        
        // Cotangent frame from screen-space derivatives
        //float3 dp1 = ddx(input.WorldPos.xyz);
        //float3 dp2 = ddy(input.WorldPos.xyz);
        //float2 duv1 = ddx(input.TexCoord);
        //float2 duv2 = ddy(input.TexCoord);
        
        //float3 dp2perp = cross(dp2, N);
        //float3 dp1perp = cross(N, dp1);
        //float3 T = dp2perp * duv1.x + dp1perp * duv2.x;
        //float3 B = dp2perp * duv1.y + dp1perp * duv2.y;
        //float invmax = rsqrt(max(dot(T, T), dot(B, B)));
        //float3x3 TBN = float3x3(T * invmax, B * invmax, N);
        
        N = normalize(mul(texNormal, TBN));
    }
    
    // The weather on the body (body_weather.hlsli): the normal's w says it is done here, not in the decal pass
    if (input.Body != 0u && emissiveMask <= 0.01)
    {
        StructuredBuffer<float4> bodies = ResourceDescriptorHeap[BodyWeatherIdx];
        BodyWeatherSurface(bodies[input.Body], bodies[input.Body + 1u].y, input.BodyPlace.xyz, input.BodyPlace.w, input.BodySoak,
                           dp1, dp2, ddx(input.BodyPlace.xyz), ddy(input.BodyPlace.xyz), ao, color.rgb, roughness, metal, ao, N);
    }

    output.Albedo = float4(color.rgb, emissiveMask);
    output.Normal = float4(N, input.Body != 0u ? 0.0f : 1.0f);
    // Geometric specular anti-aliasing (Kaplanyan 2016 / Tokuyoshi 2019)
    float3 dNdx = ddx(N), dNdy = ddy(N);
    float normalVariance = max(dot(dNdx, dNdx), dot(dNdy, dNdy));
    roughness = sqrt(saturate(roughness * roughness + min(2.0 * normalVariance, 0.18)));

    output.Data = float4(saturate(roughness), saturate(metal), saturate(ao), 1.0);

    // Screen-space displacement as gbuffer.fx has it, from the material's DetailMask (height, 1.0 = 0.01 of the UV
    // span's world size): pushed along the interpolated vertex normal, since skinned meshes have no push normals
    // (a hard edge parts; the armour pieces are smooth). No DetailMask: nothing changes.
    float depth = input.Depth;
    float2 displacement = float2(0, 0);
    if (mat.DetailMaskIdx != 0)
    {
        Texture2D heightMap = ResourceDescriptorHeap[NonUniformResourceIndex(mat.DetailMaskIdx)];
        float height = heightMap.Sample(TrilinearSampler, input.TexCoord).r;

        float uvRate = length(ddy(input.TexCoord));
        float worldRate = length(ddy(input.WorldPos));
        float uvPerMeter = uvRate / max(worldRate, 0.001);
        float dispScale = 0.01 / uvPerMeter;

        depth = input.Depth - height * dispScale;

        float4 clipPos = mul(float4(input.WorldPos.xyz, 1), ViewProjection);
        float4 clipDisp = mul(float4(input.WorldPos.xyz + faceNormal * height * dispScale, 1), ViewProjection);
        float2 ndcPos = clipPos.xy / clipPos.w;
        float2 ndcDisp = clipDisp.xy / clipDisp.w;
        displacement = (ndcDisp - ndcPos) * float2(0.5, -0.5);

        // fade at the screen's edges so the inversion never needs off-screen sources
        float2 screenUV = ndcPos * float2(0.5, -0.5) + 0.5;
        float margin = length(displacement);
        float edgeFade = saturate(min(min(screenUV.x, 1.0 - screenUV.x), min(screenUV.y, 1.0 - screenUV.y)) / max(margin, 1e-5));
        displacement *= edgeFade;
    }
    output.Depth = depth;
    output.EntityId = (input.TransformSlot << 8u) | (input.MeshPartIdx & 0xFFu) | (3u << 30);   // class 3: characters (decals_cs.hlsl receivers)
    output.Displacement = displacement;
    output.Motion = MotionVector(input.MotionNow, input.MotionBefore);

    return output;
}

technique11 GBufferSkinned
{
    pass Opaque
    {
        SetVertexShader(CompileShader(vs_6_6, VS()));
        SetPixelShader(CompileShader(ps_6_6, PS()));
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

