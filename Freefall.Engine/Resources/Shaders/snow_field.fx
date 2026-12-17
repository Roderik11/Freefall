// The snow field's flakes (Graphics/SnowField.cs), from the list snow_field_cs.hlsl made for this view. One quad an entry,
// along the flake's way:
//   - in the first cascade a flake of its own: a soft disc, stretched by what it travels while the eye's shutter is open
//     (round in still air, a streak in a gale), out of focus and fainter close to the eye;
//   - past it a sheet (SNOW_SHEET_WIDTH × SNOW_SHEET_LENGTH, larger each cascade out): the flakes there are too small and
//     too many to draw one by one, so the quad carries the flakes round it, drawn in the pixel shader in columns of hashed
//     places, sizes and strengths, each sheet its own pattern, each column swaying on its own. The sheet goes with its
//     flake, so its flakes fall and drift as the near ones do and none stands still or moves with the camera.
//
// A flake is white ice that scatters the light round it: lit as a speck lit from every side (ParticleLight: the sky above
// and the ground's light below, the sun's and the moon's through the cascades with a forward lobe), and the lamps' that
// reach it; it hides what is behind it as much as it covers. Colours are premultiplied (One / InvSrcAlpha).
//
// Order-independent transparency (oit.hlsli): drawn in the OITMoments and OIT passes after the water, or sorted in the
// Forward pass when it is off.
//
// @RenderState(RenderTargets=1, DepthWrite=false, Blend=AlphaBlend, CullMode=None)

#include "common.fx"
#include "sky_common.fx"
#include "oit.hlsli"
#include "rain_field.hlsli"
#include "snow_field.hlsli"

cbuffer PushConstants : register(b3)
{
    uint FlakesIdx;         // DWORD 0   StructuredBuffer<SnowFlake>: this view's flakes
    uint PerSecondBits;     // DWORD 1   1 / the frame's time (float): the camera's move a frame to its speed
};

#define FLAKE_SIZE 0.014        // m: a flake across, on average (each 55-160 % of it)
#define FLAKE_SHUTTER 0.009     // s the eye's shutter is open: a flake at 1.5 m/s draws 1.4 cm more (round), in a 20 m/s gale 18 cm
#define FLAKE_ALBEDO 0.9
#define FLAKE_COVER 0.85        // how much of what is behind a flake it hides, where it is whole
#define FLAKE_FORWARD 0.5       // how much of the sun's and the lamps' light a flake throws on along its way ...
#define FLAKE_EVEN 0.5          // ... and the share of it it scatters every way
#define FLAKE_DEFOCUS 2.0       // a flake right at the eye is out of focus: this much fainter a pixel (1 + it times) ...
#define FLAKE_WIDEN 1.2         // ... and this much wider ...
#define FLAKE_FOCUS 3.0         // ... in focus from this far (m)
#define PIXEL_FLOOR 1.5         // pixels: the narrowest a flake is drawn (smaller ones are widened and dimmed to match)

#define SHEET_COLUMN 0.11       // m between a sheet's columns of flakes in the second cascade (× FIELD_STEP each further)
#define SHEET_CELL 2.2          // a column's cells, in column widths along it: at most one flake a cell
#define SHEET_ROWS 64.0         // a column's cells repeat after this many
#define SHEET_HASTE 0.35        // how much faster than it goes its flakes run along a sheet (the eye reads a far flake as
                                // a near one moving slowly otherwise)
#define SHEET_SWAY 0.35         // of a column's width its flakes swing to either side
#define SHEET_FILL 0.8          // the share of the cells that hold a flake in the heaviest snow
#define SHEET_COVER 0.55        // what a sheet's flake hides where it is whole

SamplerState SamplerLinearWrap : register(s0);
SamplerComparisonState SnowShadowSampler : register(s3);    // less-equal: the sun's cascades, point light shadows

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
    nointerpolation float SkyVisible : TEXCOORD2;   // how much sky the flake sees past the terrain (scales the haze in front)
    float2 Sheet : TEXCOORD3;                       // a sheet: metres across it and along it from its middle
    nointerpolation float4 SheetLook : TEXCOORD4;   // x: its scale (1 in the second cascade), 0 = a single flake; y: its
                                                    // own number; z: how many of its flakes fall, 0..1; w: what a flake
                                                    // travels while the shutter is open (m)
    nointerpolation float2 Shape : TEXCOORD5;       // a single flake: its length over its width (≥ 1); its own number
};

float SheetHash(float2 p, float seed)
{
    return frac(sin(dot(p, float2(127.1, 311.7)) + seed * 91.3) * 43758.5453);
}

VSOutput DrawVS(uint vertexID, uint instanceID, bool lit)
{
    VSOutput output = (VSOutput)0;
    StructuredBuffer<SnowFlake> flakes = ResourceDescriptorHeap[FlakesIdx];
    SnowFlake d = flakes[instanceID];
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
        // The sky from above in full, as a raindrop takes it: a flake is a loose, thin tangle of ice that the light from
        // above goes through, and the ground under falling snow is white, not the dark ground the sky probe's lower half
        // knows of. Lit as a speck from every side (the up and down average) the flakes were grey dashes against the
        // white haze of the storm, darker than the snow they fell on
        light = (ParticleLight(SamplerLinearWrap, relPos, toEye, FLAKE_FORWARD, FLAKE_EVEN, ParticleBodyShadows(relPos, SnowShadowSampler))
                 + (SkyAmbient(float3(0, 1, 0)) - SkyAmbient(float3(0, -1, 0))) * 0.5) * output.SkyVisible
              + ParticlePointLight(relPos, toEye, FLAKE_FORWARD, FLAKE_EVEN, sheet ? 0.5 : 0.5 * FLAKE_SIZE, SnowShadowSampler);
        light *= FLAKE_ALBEDO;
    }

    // A single flake streaks the way it passes the camera
    float3 velocity = sheet ? d.Velocity : PassingVelocity(d.Velocity);
    float speed = length(velocity);
    float3 along = speed > 1e-4 ? velocity / speed : float3(0, -1, 0);
    float3 right = cross(along, toEye);
    float rl = length(right);
    right = rl > 1e-4 ? right / rl : float3(View._11, View._21, View._31);

    float3 worldPos;
    along = normalize(cross(toEye, right));         // square to the view: a flake coming at the eye is no thinner
    if (sheet)
    {
        float scale = pow(FIELD_STEP, cascade - 1.0);
        float2 size = float2(SNOW_SHEET_WIDTH, SNOW_SHEET_LENGTH) * scale;
        output.Color = float4(light, 1.0) * (SHEET_COVER * fade);
        output.Sheet = corner * size;
        // What a far flake travels while the shutter is open, across the view only (along it the eye sees no streak)
        float travel = length(d.Velocity - toEye * dot(d.Velocity, toEye)) * FLAKE_SHUTTER;
        output.SheetLook = float4(scale, random, floor(d.Fade) / 250.0, travel);
        worldPos = d.Position + right * (corner.x * size.x) + along * (corner.y * size.y);
    }
    else
    {
        // Close to the eye a flake is out of focus: wider and as much fainter; right at the lens nothing
        float4 color = float4(light, 1.0) * (FLAKE_COVER * lerp(0.6, 1.0, random) * fade * smoothstep(0.15, 0.5, viewDepth));
        float width = FLAKE_SIZE * lerp(0.55, 1.6, frac(random * 7.31));
        float near = saturate(1.0 - (viewDepth - 0.3) / FLAKE_FOCUS);
        float widen = 1.0 + FLAKE_WIDEN * near;
        color /= (1.0 + FLAKE_DEFOCUS * near) * widen;
        width *= widen;

        // Never narrower than PIXEL_FLOOR pixels: a smaller flake is drawn that wide and as much fainter
        float minWidth = viewDepth > 0.0 ? PIXEL_FLOOR * 2.0 * viewDepth / (Projection._22 * ViewportSize.y) : 0.0;
        if (width < minWidth)
        {
            color *= width / minWidth;
            width = minWidth;
        }
        // Stretched by what it travels across the view while the shutter is open
        float travel = length(velocity - toEye * dot(velocity, toEye)) * FLAKE_SHUTTER;
        float length_ = width + travel;
        // Passing faster than it falls, a longer streak is fainter
        color *= width / (width + max(travel - length(d.Velocity) * FLAKE_SHUTTER, 0.0) * 0.5);
        output.Color = color;
        output.Shape = float2(length_ / width, random);
        worldPos = d.Position + right * (corner.x * width) + along * (corner.y * length_);
    }

    output.Position = mul(float4(worldPos, 1.0), ViewProjection);
    output.Across = corner * 2.0;
    output.Depth = mul(float4(worldPos, 1.0), View).z;
    return output;
}

VSOutput VS(uint vertexID : SV_VertexID, uint instanceID : SV_InstanceID) { return DrawVS(vertexID, instanceID, true); }
VSOutput VS_Coverage(uint vertexID : SV_VertexID, uint instanceID : SV_InstanceID) { return DrawVS(vertexID, instanceID, false); }

// A disc stretched into a capsule `ratio` times as long as wide, soft at its edge: how much of a place on its quad it
// covers. across: -1..1 over its quad both ways
float Capsule(float2 across, float ratio)
{
    float half_ = max(ratio - 1.0, 0.0) / ratio;            // the straight middle, in the quad's half-lengths
    float y = max(abs(across.y) - half_, 0.0) * ratio;      // past it, in widths
    float r2 = across.x * across.x + y * y;
    float a = saturate(1.0 - r2);
    // A streak fades out toward both ends: the flake was there only part of the shutter's time
    float ends = ratio > 1.05 ? saturate(1.0 - abs(across.y) * abs(across.y)) : 1.0;
    return a * a * (3.0 - 2.0 * a) * lerp(1.0, ends, saturate(ratio - 1.0));
}

// How much of a pixel of a sheet its flakes cover, 0..1. at: metres across the sheet and along it; pixel: metres a pixel
// spans across it. Columns SHEET_COLUMN apart, each cut into cells along the sheet, out of step with its neighbours and
// swaying on its own; a cell holds one flake or none, at its own place, of its own size and strength
float SheetFlakes(float2 at, float4 look, float pixel)
{
    float column = SHEET_COLUMN * look.x;
    float c = floor(at.x / column);
    float cell = column * SHEET_CELL;
    // The flakes run along the sheet a little faster than it goes, and each column swings to and fro on its own
    float rate = max(look.w / FLAKE_SHUTTER, 0.5) * SHEET_HASTE / cell;      // cells a second
    float scroll = fmod(Time, SHEET_ROWS / rate) * rate;
    float y = at.y / cell - scroll + SheetHash(float2(c, 3.0), look.y) * 17.0;
    float r = floor(y);
    float2 id = float2(c, r - SHEET_ROWS * floor(r / SHEET_ROWS));
    if (SheetHash(id, look.y) > SHEET_FILL * look.z)
        return 0.0;
    float swing = SHEET_SWAY * sin(Time * lerp(1.5, 3.5, SheetHash(float2(c, 5.0), look.y)) + 6.283 * SheetHash(id, look.y + 4.0));
    float x = at.x / column - c - lerp(0.25, 0.75, SheetHash(id, look.y + 1.0)) - swing;
    // A flake: a flake's width or a pixel and a half, whichever is more; as long again as it travels with the shutter open
    float halfWidth = max(0.5 * FLAKE_SIZE * lerp(0.6, 1.5, SheetHash(id, look.y + 2.0)), 0.5 * PIXEL_FLOOR * pixel);
    float halfLength = halfWidth + 0.5 * look.w;
    float2 d = float2(x * column / halfWidth, (y - r - 0.5) * cell / halfLength);
    float cover = Capsule(d, halfLength / halfWidth);
    // As faint as it is smaller than the pixel it is drawn over
    float shown = saturate(FLAKE_SIZE / max(PIXEL_FLOOR * pixel, 1e-5));
    return cover * lerp(0.5, 1.0, SheetHash(id, look.y + 3.0)) * lerp(0.35, 1.0, shown);
}

float4 FlakeColor(VSOutput input, bool fogged)
{
    float4 color;
    // Metres a pixel spans across a sheet (taken before the branch: derivatives want every lane)
    float pixelAcross = max(abs(ddx(input.Sheet.x)), abs(ddy(input.Sheet.x)));
    if (input.SheetLook.x > 0.0)
    {
        // A sheet: its flakes, fading out toward its edges so no quad shows
        float2 edge = saturate((1.0 - abs(input.Across)) * float2(1.6, 2.0));
        float cover = SheetFlakes(input.Sheet, input.SheetLook, pixelAcross) * edge.x * (2.0 - edge.x) * edge.y * (2.0 - edge.y);
        color = input.Color * cover;
    }
    else
        color = input.Color * Capsule(input.Across, input.Shape.x);
    if (max(color.a, max(color.r, max(color.g, color.b))) < 0.004)
        discard;
    // The air in front dims the flake's own light and adds its haze over the part of the background it hides
    if (fogged && FogEnabled > 0.0 && AtmosphereIdx != 0)
    {
        float4 fog = AtmosphereFog(input.Position.xy, input.Depth, input.SkyVisible);
        color.rgb = color.rgb * fog.a + fog.rgb * color.a;
    }
    return color;
}

float4 PS(VSOutput input) : SV_Target0
{
    return FlakeColor(input, true);
}

OITMomentTargets PS_OITMoments(VSOutput input)
{
    return OITMoments(FlakeColor(input, false).a, input.Depth);
}

OITTargets PS_OIT(VSOutput input)
{
    return OITAccumulate(FlakeColor(input, true), input.Depth, input.Position.xy);
}

technique11 SnowField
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
