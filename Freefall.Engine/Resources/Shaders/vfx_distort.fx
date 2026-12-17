// A mesh that bends the picture behind it and shows nothing of itself: a shock shell racing out, the hot air round a
// burning ball, space drawn in round something void. Any mesh at any scale; what it bends by:
//   Lens   the picture pushed out along the mesh's normals (or drawn in, below 0): the rim of a sphere is a shell, a
//          tube a glass rod
//   Air    moving air inside it (distortion.hlsli DistortAir), in world space: it streams past a mesh that moves
// Drawn only in the Distortion pass (Graphics/ScreenDistortion.cs). A Glow on the entity drives its Intensity, so a
// Swell fades it as it fades a glowing mesh (the project's VfxParts.cs).
//
// @RenderState(RenderTargets=1, RenderTargetFormat=R16G16B16A16_Float, Blend=Additive, CullMode=Back, DepthTest=false, DepthWrite=false)

#include "mesh_common.fx"
#include "distortion.hlsli"

struct Settings
{
    float  Lens;             //= 0.1 [-2, 2]     -- How far the picture is pushed out along the mesh's surface (m); below 0 it is drawn in
    float  Rim;              //= 2 [-8, 8]       -- Where the lens works: 0 = over the whole shape, higher = only toward its outline, below 0 = only toward the middle, gently gone well inside the outline
    float  Air;              //= 0.02 [0, 1]     -- How far the moving air inside shifts the picture (m)
    float  AirSize;          //= 0.2 [0.02, 5]   -- The size of its swirls (m)
    float  AirRise;          //= 0.8 [-10, 10]   -- How fast they climb (m/s)
    float  AirBody;          //= 1 [0, 8]        -- Where the air works: 0 = out to the outline, higher = only toward the middle
    float  SoftRange;        //= 0.5 [0.01, 10]  -- It comes in over this distance in front of what is behind it (m)
    float2 FadeAlong;        //= 0, 0            -- Faded in and out over this share of V at either end (tubes, cones)
};

struct Instance
{
    float  Intensity;        //= 1 [0, 4]        -- Multiplies everything, for this object alone (fade it in and out)
};

struct VSOutput
{
    float4 Position : SV_Position;
    float3 World    : TEXCOORD0;
    float3 Normal   : TEXCOORD1;
    float2 UV       : TEXCOORD2;
    float  Depth    : TEXCOORD3;
    nointerpolation uint MaterialId   : TEXCOORD4;
    nointerpolation uint InstanceSlot : TEXCOORD5;
};

VSOutput VS(uint vertexId : SV_VertexID, uint instanceId : SV_InstanceID)
{
    MeshVertex v = FetchMeshVertex(vertexId, instanceId);
    VSOutput o;
    o.Position = WorldToClip(v.Position);
    o.World = v.Position;
    o.Normal = v.Normal;
    o.UV = v.UV;
    o.Depth = o.Position.w;
    o.MaterialId = v.MaterialId;
    o.InstanceSlot = v.InstanceSlot;
    return o;
}

float4 PS(VSOutput input) : SV_Target0
{
    Settings s = LoadMaterialSettings<Settings>(input.MaterialId);
    Instance i = LoadInstanceData<Instance>(input.InstanceSlot);

    float3 N = normalize(input.Normal);
    float3 V = normalize(CamPos - input.World);
    float facing = saturate(abs(dot(N, V)));

    float amount = i.Intensity;
    if (s.FadeAlong.x > 0.0) amount *= saturate(input.UV.y / s.FadeAlong.x);
    if (s.FadeAlong.y > 0.0) amount *= saturate((1.0 - input.UV.y) / s.FadeAlong.y);
    if (amount <= 0.0) discard;
    // In this pass SceneDepthIdx is the hardware depth (CommandBuffer.Pass.Execute)
    amount *= DistortBehind(SceneDepthIdx, input.Position.xy, input.Depth, s.SoftRange);

    // A large shell one stands at or walks through would move the whole picture: a shift in metres grows without end in
    // pixels as it comes near. It goes as the surface reaches the eye
    amount *= smoothstep(0.3, 2.5, input.Depth);

    // To nothing at the outline, whatever the profile: a step there would be an edge in the picture. Well inside it: the
    // vfx sphere has few faces, and the normals at the outline of one still face the eye by up to 0.2
    float outline = smoothstep(0.2, 0.5, facing);
    float lens = s.Lens * outline * (s.Rim > 0.0 ? pow(1.0 - facing, s.Rim) : pow(facing, -s.Rim)) * amount;
    float air = s.Air * outline * (s.AirBody > 0.0 ? pow(facing, s.AirBody) : 1.0) * amount;

    // Away from the middle is the way the normal goes over the screen; a picture pushed out is taken from further in
    float2 away = float2(dot(N, float3(View._11, View._21, View._31)), dot(N, float3(View._12, View._22, View._32)));
    float2 shift = -away * lens;
    if (air > 0.0) shift += DistortAir(input.World, s.AirSize, s.AirRise) * air;
    return DistortOutput(shift, abs(lens) + air, input.Depth);
}

technique11 Distort
{
    pass Distortion
    {
        SetVertexShader(CompileShader(vs_6_6, VS()));
        SetPixelShader(CompileShader(ps_6_6, PS()));
        SetRenderState(RenderTargets=1, RenderTargetFormat=R16G16B16A16_Float, Blend=OIT, DepthTest=false, DepthWrite=false);
    }
}
