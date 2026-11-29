// The snow field's data, shared by its compute pass (snow_field_cs.hlsl) and its draw (snow_field.fx). Graphics/SnowField.cs
// fills a RainFrame (rain_field.hlsli: the two fields stand on one lattice, weather_field.hlsli) once a view.

#ifndef SNOW_FIELD_HLSLI
#define SNOW_FIELD_HLSLI

// Past the first cascade the flakes are too small to draw one by one: every SNOW_SHEET_EVERY-th of them carries a sheet, a
// quad along its way on which the flakes round it are drawn (snow_field.fx)
#define SNOW_SHEET_EVERY 12
#define SNOW_SHEET_WIDTH 1.6    // m across in the second cascade; FIELD_STEP times that each cascade further out
#define SNOW_SHEET_LENGTH 2.4   // m along its way

// A flake to draw (32 bytes): one of its own in the first cascade, a sheet of them past it
struct SnowFlake
{
    float3 Position;
    float Fade;         // the fraction (/ 0.999): how much of it shows, 0..1; the whole part, a sheet's: how many of its
                        // flakes fall, in 250ths
    float3 Velocity;    // m/s: its fall, the wind's carry and its own sway
    float Random;       // its cascade (the whole part) and its own number, 0..1 (the fraction)
};

#endif
