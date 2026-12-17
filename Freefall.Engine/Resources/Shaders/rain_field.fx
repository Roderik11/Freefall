// The rain field's falling drops (Graphics/RainField.cs), from the list rain_field_cs.hlsl made for this view. One quad
// an entry, along the drop's way:
//   - in the first cascade a drop of its own, stretched by what it travels while the eye's shutter is open;
//   - past it a sheet (SHEET_WIDTH × SHEET_LENGTH, larger each cascade out): the drops there are too small and too many
//     to draw one by one, so the quad carries the streaks of the drops round it, drawn in the pixel shader in columns
//     of hashed places, lengths and strengths, each sheet its own pattern, as wide as a drop or a pixel, whichever is
//     more. The sheet falls with its drop, so its streaks fall as the near ones do and none stands still or moves
//     with the camera. ("you need to replace them with larger quads with rain streaks ... not large slowmotion drops",
//     user, 2026-11-28: the far drops drawn as single streaks were too faint to see, and made larger they were giant
//     slow drops.)
//
// A drop is a tiny lens: it shows the sky above and behind it through itself, so it takes the sky's light from above in
// full, the sun's and the moon's thrown on along their way (it glows with the light behind it), and the lamps' that
// reach it. It covers only a small part of its streak at any moment, so its light is premultiplied by that share
// (STREAK_COVER) and each drop takes its own part of it. Colours are premultiplied (One / InvSrcAlpha).
//
// Order-independent transparency (oit.hlsli): drawn in the OITMoments and OIT passes after the water, or sorted in the
// Forward pass when it is off.
//
// @RenderState(RenderTargets=1, DepthWrite=false, Blend=AlphaBlend, CullMode=None)

#include "common.fx"
#include "sky_common.fx"
#include "oit.hlsli"
#include "rain_field.hlsli"

cbuffer PushConstants : register(b3)
{
    uint DropsIdx;          // DWORD 0   StructuredBuffer<RainDrop>: this view's drops
    uint PerSecondBits;     // DWORD 1   1 / the frame's time (float): the camera's move a frame to its speed
};

#define STREAK_WIDTH 0.0026     // m: a drop
#define STREAK_SHUTTER 0.022    // s the eye's shutter is open: a drop at 8 m/s draws 18 cm
#define STREAK_COVER 0.32       // the share of its streak a drop covers, as it shows (its light scaled by it)
#define STREAK_LIGHT 1.0        // of the light a drop lets through to the eye
#define STREAK_DEFOCUS 2.5      // a drop right at the eye is out of focus: this much fainter a pixel (1 + it times) ...
#define STREAK_WIDEN 0.3        // ... and this much wider ...
#define STREAK_FOCUS 6.0        // ... in focus from this far (m)
#define STREAK_FORWARD 0.85     // how much of the sun's and the lamps' light a drop throws on along its way
#define PIXEL_FLOOR 1.5         // pixels: the narrowest a streak is drawn (thinner ones are widened and dimmed to match)

#define SHEET_COLUMN 0.055      // m between a sheet's columns of streaks in the second cascade (× FIELD_STEP each further)
#define SHEET_CELL 3.2          // a column's cells, in streak lengths: at most one streak a cell
#define SHEET_ROWS 64.0         // a column's cells repeat after this many
#define SHEET_HASTE 1.2         // how much faster than it falls a sheet's streaks run down it, in the second cascade
                                // (twice that in the third)
#define SHEET_FILL 0.85         // the share of the cells that hold a streak in the heaviest rain
#define SHEET_COVER 0.15        // what a sheet's streak covers, as it shows: faint and many, a grain no eye follows

SamplerState SamplerLinearWrap : register(s0);
SamplerComparisonState RainShadowSampler : register(s3);    // less-equal: the sun's cascades, point light shadows

static const float2 QuadCorners[6] =
{
    float2(-0.5, -0.5), float2( 0.5, -0.5), float2(-0.5,  0.5),
    float2(-0.5,  0.5), float2( 0.5, -0.5), float2( 0.5,  0.5),
};

// How a thing falling at `velocity` passes the camera: its own way on foot and on a horse; from a fast camera (the sky, a
// body at 50 m/s) the way between the two, which is what the eye sees as a streak
float3 PassingVelocity(float3 velocity)
{
    float3 camera = (CamPos - PrevCamPos) * asfloat(PerSecondBits);
    float speed = length(camera);
    return speed > 150.0 ? velocity : velocity - camera * smoothstep(15.0, 30.0, speed);    // (faster: a jump)
}

struct VSOutput
{
    float4 Position : SV_Position;
    float2 Across : TEXCOORD0;                      // -1..1 across the quad and along it
    float4 Color : COLOR0;                          // premultiplied
    float Depth : TEXCOORD1;                        // view depth
    nointerpolation float SkyVisible : TEXCOORD2;   // how much sky the drop sees past the terrain (scales the haze in front)
    float2 Sheet : TEXCOORD3;                       // a sheet: metres across it and along it from its middle
    nointerpolation float4 SheetLook : TEXCOORD4;   // x: its scale (1 in the second cascade), 0 = a single drop; y: its
                                                    // own number; z: how many of its streaks fall, 0..1; w: a streak's length (m)
};

float SheetHash(float2 p, float seed)
{
    return frac(sin(dot(p, float2(127.1, 311.7)) + seed * 91.3) * 43758.5453);
}

VSOutput DrawVS(uint vertexID, uint instanceID, bool lit)
{
    VSOutput output = (VSOutput)0;
    StructuredBuffer<RainDrop> drops = ResourceDescriptorHeap[DropsIdx];
    RainDrop d = drops[instanceID];
    float2 corner = QuadCorners[vertexID % 6];

    float cascade = floor(d.Random);
    float random = d.Random - cascade;
    float fade = frac(d.Fade) / 0.999;
    bool sheet = cascade >= 1.0;

    float3 relPos = d.Position - CamPos;
    float3 toEye = normalize(-relPos);
    float viewDepth = mul(float4(d.Position, 1.0), View).z;
    output.SkyVisible = SkyVisibility(d.Position, float3(0, 1, 0));

    float3 light = 0;
    if (lit)
    {
        light = ParticleLight(SamplerLinearWrap, relPos, toEye, STREAK_FORWARD, 0.0, ParticleBodyShadows(relPos, RainShadowSampler));
        // The sky from above in full, not the average with the ground's that a speck lit from every side takes
        light += (SkyAmbient(float3(0, 1, 0)) - SkyAmbient(float3(0, -1, 0))) * 0.5;
        light = light * output.SkyVisible
              + ParticlePointLight(relPos, toEye, STREAK_FORWARD, 0.0, sheet ? 0.5 : 0.5 * STREAK_WIDTH, RainShadowSampler);
    }

    // A single drop streaks the way it passes the camera, and the longer its streak the fainter it is
    float falling = length(d.Velocity);
    float3 velocity = sheet ? d.Velocity : PassingVelocity(d.Velocity);
    float speed = length(velocity);
    float3 along = speed > 1e-4 ? velocity / speed : float3(0, -1, 0);
    float3 right = cross(along, toEye);
    float rl = length(right);
    right = rl > 1e-4 ? right / rl : float3(View._11, View._21, View._31);

    float3 worldPos;
    if (sheet)
    {
        float scale = pow(FIELD_STEP, cascade - 1.0);
        float2 size = float2(SHEET_WIDTH, SHEET_LENGTH) * scale;
        output.Color = float4(light * STREAK_LIGHT, 1.0) * (SHEET_COVER * fade);
        output.Sheet = corner * size;
        output.SheetLook = float4(scale, random, floor(d.Fade) / 250.0, speed * STREAK_SHUTTER);
        worldPos = d.Position + right * (corner.x * size.x) + along * (corner.y * size.y);
    }
    else
    {
        // Out of focus right at the eye: a drop a hand's width away would be a white bar across the screen
        float4 color = float4(light * STREAK_LIGHT, 1.0) * (STREAK_COVER * lerp(0.3, 1.0, random) * fade * smoothstep(1.0, 3.5, viewDepth));
        color *= sqrt(min(falling / max(speed, 0.1), 1.0));

        // Drops of many sizes; and the near ones out of focus, wider and as much fainter: drawn sharp, the streaks within
        // a few metres were hard white needles over everything behind them
        // (Widened as much as they are dimmed, 3.5 times at the eye, they were bars 8 pixels wide under a lamp: "the
        // streaks are too thick", user. Now a little wider only, and as faint a pixel as before)
        float width = STREAK_WIDTH * lerp(0.7, 1.4, frac(random * 7.31));
        float near = saturate(1.0 - (viewDepth - 1.0) / STREAK_FOCUS);
        width *= 1.0 + STREAK_WIDEN * near;
        color /= 1.0 + STREAK_DEFOCUS * near;

        // Never narrower than PIXEL_FLOOR pixels: a thinner streak is drawn that wide and as much fainter
        float minWidth = viewDepth > 0.0 ? PIXEL_FLOOR * 2.0 * viewDepth / (Projection._22 * ViewportSize.y) : 0.0;
        if (width < minWidth)
        {
            color *= width / minWidth;
            width = minWidth;
        }
        output.Color = color;
        worldPos = d.Position + right * (corner.x * width) + along * (corner.y * (speed * STREAK_SHUTTER + width));
    }

    output.Position = mul(float4(worldPos, 1.0), ViewProjection);
    output.Across = corner * 2.0;
    output.Depth = mul(float4(worldPos, 1.0), View).z;
    return output;
}

VSOutput VS(uint vertexID : SV_VertexID, uint instanceID : SV_InstanceID) { return DrawVS(vertexID, instanceID, true); }
VSOutput VS_Coverage(uint vertexID : SV_VertexID, uint instanceID : SV_InstanceID) { return DrawVS(vertexID, instanceID, false); }

// How much of a pixel of a sheet its streaks cover, 0..1. at: metres across the sheet and along it; pixel: metres a
// pixel spans across it. Columns SHEET_COLUMN apart, each cut into cells along the fall, out of step with its
// neighbours; a cell holds one streak or none, at its own place across the column, of its own length and strength
float SheetStreaks(float2 at, float4 look, float pixel)
{
    float column = SHEET_COLUMN * look.x;
    float x = at.x / column;
    float c = floor(x);
    // The streaks run down the sheet while it falls, the more the farther out it is, and are as long as that speed
    // draws them. A far streak is drawn pixels wide where its drop would be a tenth of one: at the true speed it read
    // as a near drop falling slowly ("falling in slow motion still", user)
    float haste = SHEET_HASTE * pow(look.x, 0.63);
    float cell = look.w * (1.0 + haste) * SHEET_CELL;
    float rate = look.w / STREAK_SHUTTER * haste / cell;                    // cells a second
    float scroll = fmod(Time, SHEET_ROWS / rate) * rate;                    // wrapped where the rows' numbers wrap
    float y = at.y / cell - scroll + SheetHash(float2(c, 3.0), look.y) * 17.0;
    float r = floor(y);
    float2 id = float2(c, r - SHEET_ROWS * floor(r / SHEET_ROWS));
    if (SheetHash(id, look.y) > SHEET_FILL * look.z)
        return 0.0;
    // Across: a drop's width, or a pixel and a half where that is more; kept inside its column
    float halfWidth = min(max(0.5 * STREAK_WIDTH, 0.5 * PIXEL_FLOOR * pixel) / column, 0.45);
    float centre = lerp(halfWidth, 1.0 - halfWidth, SheetHash(id, look.y + 1.0));
    float across = saturate(1.0 - abs(x - c - centre) / halfWidth);
    // Along: its length in the middle of its cell, fading out toward both ends
    float reach = lerp(0.6, 1.3, SheetHash(id, look.y + 2.0)) / SHEET_CELL;
    float along = saturate(1.0 - abs(y - r - 0.5) / (0.5 * reach));
    return across * (2.0 - across) * along * (2.0 - along) * lerp(0.35, 1.0, SheetHash(id, look.y + 3.0));
}

float4 StreakColor(VSOutput input, bool fogged)
{
    float4 color;
    float pixel = max(abs(ddx(input.Sheet.x)), abs(ddy(input.Sheet.x)));    // metres a pixel spans across a sheet
    if (input.SheetLook.x > 0.0)
    {
        // A sheet: its streaks, fading out toward its edges so no quad shows
        float2 edge = saturate((1.0 - abs(input.Across)) * float2(1.6, 2.0));
        float cover = SheetStreaks(input.Sheet, input.SheetLook, pixel) * edge.x * (2.0 - edge.x) * edge.y * (2.0 - edge.y);
        color = input.Color * cover;
    }
    else
    {
        // A drop: soft across, and fading out toward both ends (it was only part of the shutter's time there)
        float across = saturate(1.0 - input.Across.x * input.Across.x);
        float y2 = input.Across.y * input.Across.y;
        color = input.Color * (across * saturate(1.0 - y2 * y2));
    }
    if (max(color.a, max(color.r, max(color.g, color.b))) < 0.004)
        discard;
    // The air in front dims the drop's own light and adds its haze over the part of the background it hides
    if (fogged && FogEnabled > 0.0 && AtmosphereIdx != 0)
    {
        float4 fog = AtmosphereFog(input.Position.xy, input.Depth, input.SkyVisible);
        color.rgb = color.rgb * fog.a + fog.rgb * color.a;
    }
    return color;
}

float4 PS(VSOutput input) : SV_Target0
{
    return StreakColor(input, true);
}

OITMomentTargets PS_OITMoments(VSOutput input)
{
    return OITMoments(StreakColor(input, false).a, input.Depth);
}

OITTargets PS_OIT(VSOutput input)
{
    return OITAccumulate(StreakColor(input, true), input.Depth, input.Position.xy);
}

technique11 RainField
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
