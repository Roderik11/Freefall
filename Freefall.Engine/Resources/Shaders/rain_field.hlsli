// The rain field's data, shared by its compute pass (rain_field_cs.hlsl) and its draws (rain_field.fx, rain_splash.fx).
// Graphics/RainField.cs fills RainFrame once a view.

#ifndef RAIN_FIELD_HLSLI
#define RAIN_FIELD_HLSLI

// RainField.Frame (C#), 224 bytes
struct RainFrame
{
    row_major float4x4 ShelterVP;   // world -> the sky captures' top-down slice (SkyCapture.Shelter)
    uint ShelterDepth;              // Texture2DArray<float>: the captures' depth; 0 = not drawn yet
    uint ShelterSlice;
    uint WaterSlice;                // its slice of the lakes' and rivers' surfaces alone; 0 = none
    uint TerrainPages;              // the terrain's heights (terrain_pages.hlsli); 0 = none
    float3 TerrainOrigin;
    uint Ocean;                     // StructuredBuffer<OceanData>, the ocean drawn this frame; 0 = none
    float2 TerrainSize;
    float2 SeaOrigin;               // the sea field's near grid: world xz of its first point (SeaField)
    float2 SeaFarOrigin;            // and its far grid's
    uint SeaField;                  // StructuredBuffer<float>: the sea's heights round the camera; 0 = none
    uint Cascades;                  // boxes round the camera, each FIELD_STEP times the one inside it
    float3 Extent;                  // the first box: half its width (x, z) and its whole height (y), metres
    uint DropsPerCascade;
    float2 Drift;                   // how far the wind has carried the field (xz, m), wrapped at the largest box's width
    float Loop;                     // the share of the fall's loop gone (FIELD_LOOP seconds), 0..1
    float Share;                    // the share of the drops that fall now: the rain at the camera, 0..1
    float2 Wind;                    // m/s (xz): what carries the drops sideways
    float SpeedMin;                 // m/s: the drops fall at speeds between these
    float SpeedMax;
    float3 Eye;                     // the camera
    float DeltaTime;                // s: a strike within it rings the water this frame
    uint SplashStride;              // every this-many-th drop throws up a splash where it strikes; 0 = none
    float SplashLife;               // s a splash on water lasts (on hard ground half)
    float SplashSize;               // m: as high as a splash's jet throws its bead, on average
    float SplashShare;              // the share of those drops that do throw one up
    uint NowMs;                     // RainImpacts.NowMs: the clock the strikes are stamped on
    uint Kind;                      // the snow field: what flies, 0 snow, 1 dust (SnowField); the rain's 0
    float StreakRadius;             // m: the sphere round a drop that holds its streak (culling)
    float DustScale;                // the snow field's dust: m over the surface in which it thins by e
    row_major float4x4 ViewProjection;  // world -> clip as the depth G-buffer was drawn: what the screen shows is a
                                        // surface for the rain too (rain_field_cs.hlsl ScreenContact)
};

#define FIELD_STEP 3.0      // each cascade's box is this many times the one inside it (RainField.Step)

// Past the first cascade the drops are too small to draw one by one: every SHEET_EVERY-th of them carries a sheet, a
// quad along its fall on which the streaks of the drops round it are drawn (rain_field.fx)
#define SHEET_EVERY 12
#define SHEET_WIDTH 1.3     // m across in the second cascade; FIELD_STEP times that each cascade further out
#define SHEET_LENGTH 2.6    // m along the fall

// A falling drop to draw (32 bytes): a streak of its own in the first cascade, a sheet of streaks past it
struct RainDrop
{
    float3 Position;
    float Fade;         // the fraction (/ 0.999): how much of it shows, 0..1; the whole part, a sheet's: how many of its
                        // streaks fall, in 250ths
    float3 Velocity;    // m/s
    float Random;       // its cascade (the whole part) and its own number, 0..1 (the fraction)
};

// A splash to draw (48 bytes): where a drop struck
struct RainSplash
{
    float3 Position;    // its foot, on the surface
    float Age;          // the share of its life gone
    float3 Normal;      // the surface's, where it stands
    float Size;         // m
    float Random;       // its own number, 0..1
    float Water;        // 1 = it struck water, 0 = hard ground
    float Fade;         // 0..1
    float Lean;         // hard ground: how it struck. The whole part: the share of the drop's way that ran along the
                        // surface, in 15ths (0 = square onto it); the fraction (/ 0.999): which way along it, as a
                        // share of a turn in the splash's frame (SplashAxes: from x toward z)
};

// The two axes of a splash's frame square to its normal (Duff et al.): x and z, with the normal as y. The compute pass
// and the draw must agree on them (RainSplash.Lean is an angle between them)
void SplashAxes(float3 n, out float3 x, out float3 z)
{
    float s = n.z >= 0.0 ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float c = n.x * n.y * a;
    x = float3(1.0 + s * n.x * n.x * a, s * c, -s * n.x);
    z = float3(c, s + n.y * n.y * a, -n.y);
}

#endif
