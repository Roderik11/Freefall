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
    // Slots 9-15: the passes Particles and Shadow_Particles only (mesh particles, particle_mesh.hlsli)
    uint ParticleCoreIdx;           // 9: StructuredBuffer<ParticleCore>, the particle pool
    uint ParticleVisualIdx;         // 10: StructuredBuffer<ParticleVisual>
    uint ParticleEmittersIdx;       // 11: StructuredBuffer<ParticleEmitter>, the emitter rows
    uint ParticleChunkMapIdx;       // 12: StructuredBuffer<uint>, pool chunk -> emitter row
    uint ParticleMaterialId;        // 13: the material the emitter draws with
    uint _reserved14;               // 14: Material.Apply writes the materials buffer here
    uint ParticlePartVertices;      // 15: the part's own index count (the draw's may be longer)
    // Slot 16: Debug
    uint DebugMode;             // 16: Debug visualization mode
    uint IndexedDraw;           // 17: 1 = an indexed draw, the vertex index is SV_VertexID (common.fx MeshVertexIndex)
    uint ParticleDeltaTime;     // 18: float, the step since last frame (a mesh particle's motion vectors)
    uint ParticlePartPick;      // 19: MeshVariants: this part's number + 1 (bits 0-15) and the parts (16-31); 0 = whole meshes
    // Slots 20-21: Shadow pass
    uint ExpansionBufferIdx;    // 20: SRV: expansion buffer (cascadeIdx<<30 | instanceIdx)
    uint CascadeBufferSRVIdx;   // 21: SRV: StructuredBuffer<CascadeData>
};

#include "common.fx"
// @RenderState(RenderTargets=6, LodFade=true, MotionVectors=true)


// Helper to get material from instance's MaterialID (override common.fx version)
inline MaterialData GetMaterial(uint id)
{
    StructuredBuffer<MaterialData> materials = ResourceDescriptorHeap[MaterialsIdx];
    return materials[id];
}
#define GET_MATERIAL(id) GetMaterial(id)

SamplerState Sampler : register(s0);
SamplerState TrilinearSampler : register(s4);  // displacement/height maps — no aniso

struct VSOutput
{
    float4 Position : SV_POSITION;
    float3 Normal : NORMAL;
    float3 PushNormal : NORMAL1;    // what the displacement pushes along (Mesh.ComputePushNormals): one way across hard edges
    float2 TexCoord : TEXCOORD0;
    float4 WorldPos : TEXCOORD1;
    nointerpolation uint MaterialID : TEXCOORD2;
    float Depth : TEXCOORD3;
    nointerpolation uint TransformSlot : TEXCOORD4;
    nointerpolation uint MeshPartIdx : TEXCOORD5;
    nointerpolation uint LodFade : TEXCOORD6;   // DrawEntryFade (0 = no LOD crossfade)
    float4 MotionNow : TEXCOORD7;               // this frame's clip position without jitter (common.fx MotionClip)
    float4 MotionBefore : TEXCOORD8;            // last frame's, through last frame's transform (PrevMotionClip)
};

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

VSOutput VS(uint primitiveVertexID : SV_VertexID, uint instanceID : SV_InstanceID)
{
    VSOutput output;

    // Instance data buffers - descriptor contains TransformSlot + MaterialId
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
    
    // Negative-scale fix: detect mirrored transforms via 3x3 determinant.
    // Negative determinant means odd number of axis flips — triangle winding is reversed.
    // Swap vertices 1↔2 within each triangle to restore correct winding for the rasterizer.
    float3x3 W3 = (float3x3)World;
    float det = determinant(W3);
    
    uint fetchID = primitiveVertexID;
    if (det < 0.0f)
    {
        uint triLocal = primitiveVertexID % 3;
        uint triBase = primitiveVertexID - triLocal;
        // Remap {0,1,2} → {0,2,1} to flip winding
        fetchID = triBase + (triLocal == 1u ? 2u : (triLocal == 2u ? 1u : 0u));
    }
    
    // Look up mesh buffer indices from MeshRegistry
    StructuredBuffer<MeshPartEntry> meshRegistry = ResourceDescriptorHeap[MeshRegistryIdx];
    MeshPartEntry part = meshRegistry[MeshPartId];
    
    // The vertex: from the part's indices at fetchID, or handed over by an indexed draw (which never carries a
    // mirrored instance here: those parts are drawn pulled)
    uint vertexID = MeshVertexIndex(part, primitiveVertexID, fetchID, IndexedDraw);
    
    // Mesh data buffers - use resolved vertexID
    StructuredBuffer<float3> positions = ResourceDescriptorHeap[part.PosBufferIdx];
    StructuredBuffer<float3> normals = ResourceDescriptorHeap[part.NormBufferIdx];
    StructuredBuffer<float2> uvs = ResourceDescriptorHeap[part.UVBufferIdx];
    
    float3 pos = positions[vertexID];
    float3 norm = normals[vertexID];
    float2 uv = uvs[vertexID];
    
    // Apply world transform (no skinning for static meshes)
    float4 worldPos = mul(float4(pos, 1.0f), World);
    output.WorldPos = worldPos;
    output.Position = mul(mul(worldPos, View), Projection);

    // Where this vertex is and was, for the motion vectors: a moved entity's last frame's transform
    float4 prevWorldPos = mul(float4(pos, 1.0f), PrevWorldMatrix(slot, World));
    output.MotionNow = MotionClip(worldPos.xyz);
    output.MotionBefore = PrevMotionClip(prevWorldPos.xyz);

    output.Normal = mul(norm, W3);
    float3 push = norm;
    if (part.PushNormBufferIdx != 0)
    {
        StructuredBuffer<float3> pushNormals = ResourceDescriptorHeap[part.PushNormBufferIdx];
        push = pushNormals[vertexID];
    }
    output.PushNormal = mul(push, W3);
    output.TexCoord = uv;
    output.TexCoord.y = 1 - output.TexCoord.y;
    output.MaterialID = materialID;
    output.Depth = output.Position.w; // View-space Z (linear)
    output.TransformSlot = slot;
    output.MeshPartIdx = desc.MeshPartIdx;
    output.LodFade = DrawEntryFade(packedIdx);
    // The far tier's near side: it dithers out as its far form dithers in (common.fx FarTierInstance)
    if (!FarTierInstance(desc.MeshPartIdx, World, output.LodFade))
        output.Position = float4(0.0, 0.0, 0.0, 1.0);
    return output;
}

// Shadow pass - minimal output structure
struct ShadowVSOutput
{
    float4 Position : SV_POSITION;
    float2 TexCoord : TEXCOORD0;
    nointerpolation uint MaterialID : TEXCOORD1;
    nointerpolation uint RTIndex : SV_RenderTargetArrayIndex;
    float4 ClipDistance : SV_ClipDistance0;
};

// Shadow vertex shader - single-pass multi-view via expansion buffer
// Each instanceID maps to exactly one (instance, view) pair from the expansion buffer: a sun cascade
// (Shadow pass) or a point light's cube face (LocalShadow pass, local = true).
// No view mask check needed — expansion only contains visible pairs.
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
    float4 worldPos = mul(float4(pos, 1.0f), World);

    // Project with the view's VP (cascades: CascadeData, local: LocalShadowView, both at slot 21)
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

// Shadow pixel shader - alpha test only, depth written by hardware
void PS_Shadow(ShadowVSOutput input)
{
    //MaterialData mat = GET_MATERIAL(input.MaterialID);
    //Texture2D albedoTex = ResourceDescriptorHeap[mat.AlbedoIdx];
    //float alpha = albedoTex.Sample(Sampler, input.TexCoord).a;
    //clip(alpha - 0.25f);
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
    //clip(color.a - 0.25f);
    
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
    // where it outshines a lit surface (the composition shows it as it is there)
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
        // Decode normal map: handle BC5 (2-channel, Z reconstructed) and OpenGL Y convention
        float2 nXY = normalTex.Sample(Sampler, input.TexCoord).rg * 2.0 - 1.0;
        nXY.y = -nXY.y; // Flip Y: OpenGL (Unity) → DirectX convention
        float3 texNormal = float3(nXY, sqrt(max(0.001, 1.0 - dot(nXY, nXY))));
        // Blend detail normal if present (UDN blending in tangent space)
        //if (mat.DetailNormalIdx != 0)
        //{
        //    // Distance fade: full detail within 20m, gone by 60m
        //    float dist = length(input.WorldPos.xyz);
        //    float detailFade = 1.0 - saturate((dist - 20.0) / 40.0);
            
        //    if (detailFade > 0.01)
        //    {
        //        float detailTiling = asfloat(mat.DetailTilingPacked);
        //        if (detailTiling <= 0.0) detailTiling = 5.0;
                
        //        float2 detailUV = input.TexCoord * detailTiling;
        //        Texture2D detailTex = ResourceDescriptorHeap[mat.DetailNormalIdx];
        //        float2 dXY = detailTex.Sample(Sampler, detailUV).rg * 2.0 - 1.0;
        //        dXY.y = -dXY.y;
                
        //        // UDN blend: add XY with strength, recompute Z
        //        texNormal.xy += dXY * detailFade * 2.0;
        //        texNormal.z = sqrt(max(0.001, 1.0 - dot(texNormal.xy, texNormal.xy)));
        //    }
        //}
        
        N = normalize(mul(texNormal, TBN));
    }
    
    float depth = input.Depth;
    float2 displacement = float2(0, 0);
    
    // Blend explicit height using same visual weight
    if (mat.DetailMaskIdx != 0)
    {
        Texture2D heightMap = ResourceDescriptorHeap[NonUniformResourceIndex(mat.DetailMaskIdx)];
        float height = heightMap.Sample(TrilinearSampler, input.TexCoord).r;
        
        float uvRate = length(ddy(input.TexCoord));
        float worldRate = length(ddy(input.WorldPos));
        float uvPerMeter = uvRate / max(worldRate, 0.001);
        float dispScale = 0.01 / uvPerMeter;
        
        depth = input.Depth - height * dispScale;

        float4 clipPos = mul(float4(input.WorldPos), ViewProjection);
        // Pushed along the push normal, not the vertex normal: a hard edge splits its vertices, and the two faces pushed
        // each along its own normal parted at the edge, where the inversion drew a band of stretched texture (the keep's
        // stair nosings, a plinth's top edge, 2026-10-24)
        float3 push = normalize(input.PushNormal);
        float4 clipDisp = mul(float4(input.WorldPos.xyz + push * height * dispScale, 1), ViewProjection);
        float2 ndcPos = clipPos.xy / clipPos.w;
        float2 ndcDisp = clipDisp.xy / clipDisp.w;
        displacement = (ndcDisp - ndcPos) * float2(0.5, -0.5);
        
        // Fade displacement at screen edges so the inversion never needs off-screen sources.
        // Margin is proportional to displacement magnitude — large displacements fade earlier.
        float2 screenUV = ndcPos * float2(0.5, -0.5) + 0.5;
        float dispMag = length(displacement);
        float margin = dispMag * 1.0;
        float edgeFade = saturate(min(min(screenUV.x, 1.0 - screenUV.x),
                                  min(screenUV.y, 1.0 - screenUV.y)) / margin);
        displacement *= edgeFade;
        //depth *= edgeFade;
    }
    
    output.Albedo = float4(color.rgb, emissiveMask);
    // w: the shape without the normal map, for the snow (PackShapeNormal; faceNormal is the interpolated vertex normal)
    output.Normal = float4(N, PackShapeNormal(faceNormal));
    // Geometric specular anti-aliasing (Kaplanyan 2016 / Tokuyoshi 2019)
    float3 dNdx = ddx(N), dNdy = ddy(N);
    float normalVariance = max(dot(dNdx, dNdx), dot(dNdy, dNdy));
    roughness = sqrt(saturate(roughness * roughness + min(2.0 * normalVariance, 0.18)));

    output.Data = float4(saturate(roughness), saturate(metal), saturate(ao), 1.0);
    output.Depth = depth;
    output.Displacement = displacement;
    output.EntityId = (input.TransformSlot << 8u) | (input.MeshPartIdx & 0xFFu);
    output.Motion = MotionVector(input.MotionNow, input.MotionBefore);

    return output;
}

// Mesh particles: VS_Particles, VS_ParticlesShadow
#include "particle_mesh.hlsli"

technique11 GBuffer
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

    // Mesh particles (ParticleSystem, ParticleEmitter RenderMode Mesh): drawn by name only, with the G-buffer's state and
    // the cascades'. Not "Opaque_…": every pass of type Opaque gets each batched draw of the material
    pass Particles
    {
        SetVertexShader(CompileShader(vs_6_6, VS_Particles()));
        SetPixelShader(CompileShader(ps_6_6, PS()));
    }

    pass Shadow_Particles
    {
        SetVertexShader(CompileShader(vs_6_6, VS_ParticlesShadow()));
        SetPixelShader(CompileShader(ps_6_6, PS_Shadow()));
    }
}
