// The rain field's splashes (Graphics/RainField.cs): where a drop struck, a small body of water found per pixel along the
// ray through a quad round it and lit as water (rain_splash.hlsli), from the list rain_field_cs.hlsl made for this view.
// The quad faces the camera and holds the sphere round the whole splash; the splash itself stands on the surface it
// struck, along that surface's normal (a wave's flank, a roof's pitch), and is the same body from every side and from
// above. Colours are premultiplied (One / InvSrcAlpha).
//
// Order-independent transparency (oit.hlsli): drawn in the OITMoments and OIT passes after the water, or sorted in the
// Forward pass when it is off.
//
// @RenderState(RenderTargets=1, DepthWrite=false, Blend=AlphaBlend, CullMode=None)

#include "common.fx"
#include "sky_common.fx"
#include "oit.hlsli"
#include "rain_field.hlsli"
#include "rain_splash.hlsli"

cbuffer PushConstants : register(b3)
{
    uint SplashesIdx;       // DWORD 0   StructuredBuffer<RainSplash>: this view's splashes
};

SamplerState SamplerLinearWrap : register(s0);
SamplerComparisonState RainShadowSampler : register(s3);    // less-equal: the sun's cascades

static const float2 QuadCorners[6] =
{
    float2(-0.5, -0.5), float2( 0.5, -0.5), float2(-0.5,  0.5),
    float2(-0.5,  0.5), float2( 0.5, -0.5), float2( 0.5,  0.5),
};

struct VSOutput
{
    float4 Position : SV_Position;
    float3 Ray : TEXCOORD0;                         // from the eye through the pixel, in the splash's frame (not normalized)
    float Depth : TEXCOORD1;                        // view depth
    nointerpolation float3 Eye : TEXCOORD2;         // the eye in the splash's frame: its foot at the origin, its size 1
    nointerpolation float4 State : TEXCOORD3;       // x: the share of its life gone; y: its own number; z: 1 = it struck
                                                    // water; w: how much of it shows (0..1)
    nointerpolation float3 AxisX : TEXCOORD4;       // the splash's frame in the world: y out of the surface it stands on
    nointerpolation float3 AxisY : TEXCOORD5;
    nointerpolation float3 AxisZ : TEXCOORD6;
    nointerpolation float3 KeyLight : TEXCOORD7;    // the sun's or the moon's light on it (illuminance, pre-exposed)
    nointerpolation float3 ToKeyLight : TEXCOORD8;  // the way to it, in the splash's frame
    nointerpolation float SkyVisible : TEXCOORD9;   // how much sky it sees past the terrain
    nointerpolation float4 Foot : TEXCOORD10;       // its foot in the world and its size (m): a pixel's depth is taken
                                                    // where its water is, not at the quad
    nointerpolation float3 Lean : TEXCOORD11;       // hard ground: the way the drop went along the surface (xy, in the
                                                    // frame's xz) and how much of its way that was (z)
};

// The stronger of the sun's and the moon's light at a place off the surfaces, through the air, the clouds and their
// shadows (as ParticleLight takes them): its illuminance, pre-exposed, and the way to it
void KeyLightAt(float3 relPos, out float3 E, out float3 toLight)
{
    E = 0;
    toLight = float3(0.0, 1.0, 0.0);
    if (AtmosphereIdx == 0)
        return;
    AtmosphereParams A = LoadAtmosphere();
    float3 P = float3(0, AtmosphereViewHeight(A, CamPos.y), 0);
    float2 shadows = ParticleBodyShadows(relPos, RainShadowSampler);
    float3 sun = A.SunIlluminance * AtmTransmittanceToLight(A, P, A.SunDirection)
               * (CloudBeam(SamplerLinearWrap, relPos, A.SunDirection) * shadows.x);
    float3 moon = A.MoonIlluminance * AtmTransmittanceToLight(A, P, A.MoonDirection)
                * (CloudBeam(SamplerLinearWrap, relPos, A.MoonDirection) * shadows.y);
    bool bySun = dot(sun, 1.0) >= dot(moon, 1.0);
    E = (bySun ? sun : moon) * Exposure;
    toLight = bySun ? A.SunDirection : A.MoonDirection;
}

VSOutput DrawVS(uint vertexID, uint instanceID, bool lit)
{
    VSOutput output = (VSOutput)0;
    StructuredBuffer<RainSplash> splashes = ResourceDescriptorHeap[SplashesIdx];
    RainSplash s = splashes[instanceID];
    float2 corner = QuadCorners[vertexID % 6];

    float3 axisY = normalize(s.Normal);
    float3 axisX, axisZ;
    SplashAxes(axisY, axisX, axisZ);
    float3x3 frame = float3x3(axisX, axisY, axisZ);

    // A quad facing the camera round the sphere that holds the whole splash, a pixel and a half wider for its outline
    float3 centre = s.Position + axisY * (0.5 * s.Size);
    float centreDepth = mul(float4(centre, 1.0), View).z;
    float halfSide = SPLASH_BOUND * s.Size + 3.0 * max(centreDepth, 0.0) / (Projection._22 * ViewportSize.y);
    float3 right = float3(View._11, View._21, View._31);
    float3 up    = float3(View._12, View._22, View._32);
    float3 worldPos = centre + (corner.x * right + corner.y * up) * (2.0 * halfSide);

    output.Position = mul(float4(worldPos, 1.0), ViewProjection);
    output.Depth = mul(float4(worldPos, 1.0), View).z;
    output.Eye = mul(frame, CamPos - s.Position) / max(s.Size, 1e-4);
    output.Ray = mul(frame, worldPos - CamPos);
    output.State = float4(s.Age, s.Random, s.Water, s.Fade);
    output.Foot = float4(s.Position, s.Size);
    float turn = frac(s.Lean) / 0.999 * 6.283185;
    output.Lean = float3(cos(turn), sin(turn), floor(s.Lean) / 15.0);
    output.AxisX = axisX;
    output.AxisY = axisY;
    output.AxisZ = axisZ;
    output.SkyVisible = SkyVisibility(s.Position, float3(0, 1, 0));
    if (lit)
    {
        float3 toLight;
        KeyLightAt(s.Position - CamPos, output.KeyLight, toLight);
        output.ToKeyLight = mul(frame, toLight);
    }
    return output;
}

VSOutput VS(uint vertexID : SV_VertexID, uint instanceID : SV_InstanceID) { return DrawVS(vertexID, instanceID, true); }
VSOutput VS_Coverage(uint vertexID : SV_VertexID, uint instanceID : SV_InstanceID) { return DrawVS(vertexID, instanceID, false); }

// The splash's colour at a pixel, and where its water lies there: the depth the pixel is tested with (SV_Depth) and its
// view depth. The quad's own depth is a flat card's through the middle of the splash: tested with that, a splash on a
// wall seen along the wall had half its card inside the wall and was cut away, and showed only seen face on ("i can
// only see the wall splashes when viewed along the rain direction", user). A centimetre toward the eye, so its foot
// does not fight the surface it stands on
float4 SplashPixel(VSOutput input, bool fogged, out float depth, out float viewDepth)
{
    float4 color;
    float3 hit;
    float3x3 frame = float3x3(input.AxisX, input.AxisY, input.AxisZ);
    if (!SplashColor(input.Eye, normalize(input.Ray), frame, input.State.xyz, input.Lean, input.KeyLight, input.ToKeyLight,
                     input.SkyVisible, color, hit))
        discard;
    color *= input.State.w;
    if (max(color.a, max(color.r, max(color.g, color.b))) < 0.004)
        discard;
    float3 world = input.Foot.xyz + mul(hit, frame) * input.Foot.w;
    world += normalize(CamPos - world) * 0.01;
    float4 clip = mul(float4(world, 1.0), ViewProjection);
    depth = clip.z / clip.w;
    viewDepth = clip.w;
    // The air in front dims the splash's own light and adds its haze over the part of the background it hides
    if (fogged && FogEnabled > 0.0 && AtmosphereIdx != 0)
    {
        float4 fog = AtmosphereFog(input.Position.xy, viewDepth, input.SkyVisible);
        color.rgb = color.rgb * fog.a + fog.rgb * color.a;
    }
    return color;
}

struct SplashTarget
{
    float4 Color : SV_Target0;
    float Depth : SV_Depth;
};

struct SplashMomentTargets
{
    OITMomentTargets Targets;
    float Depth : SV_Depth;
};

struct SplashOITTargets
{
    OITTargets Targets;
    float Depth : SV_Depth;
};

SplashTarget PS(VSOutput input)
{
    SplashTarget o;
    float viewDepth;
    o.Color = SplashPixel(input, true, o.Depth, viewDepth);
    return o;
}

SplashMomentTargets PS_OITMoments(VSOutput input)
{
    SplashMomentTargets o;
    float viewDepth;
    float alpha = SplashPixel(input, false, o.Depth, viewDepth).a;
    o.Targets = OITMoments(alpha, viewDepth);
    return o;
}

SplashOITTargets PS_OIT(VSOutput input)
{
    SplashOITTargets o;
    float viewDepth;
    float4 color = SplashPixel(input, true, o.Depth, viewDepth);
    o.Targets = OITAccumulate(color, viewDepth, input.Position.xy);
    return o;
}

technique11 RainSplash
{
    pass Transparent
    {
        SetVertexShader(CompileShader(vs_6_6, VS()));
        SetPixelShader(CompileShader(ps_6_6, PS()));
    }
    pass OITMoments
    {
        SetVertexShader(CompileShader(vs_6_6, VS_Coverage()));
        SetPixelShader(CompileShader(ps_6_6, PS_OITMoments()));
        SetRenderState(RenderTargets=2, RenderTargetFormat=OITMoments, Blend=OIT, DepthWrite=false);
    }
    pass OIT
    {
        SetVertexShader(CompileShader(vs_6_6, VS()));
        SetPixelShader(CompileShader(ps_6_6, PS_OIT()));
        SetRenderState(RenderTargets=2, RenderTargetFormat=OIT, Blend=OIT, DepthWrite=false);
    }
}
