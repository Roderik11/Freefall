// The sea's surface with its waves at the points of two grids round the camera (Graphics/SeaField.cs): where the rain
// ends on the sea and its splashes stand (weather_surface.hlsli SeaFieldAt). The sea is in no capture and moves, and
// working its waves out for every drop would be three steps of the ocean's displacement each; here they are taken once a
// point. The near grid at SEA_FIELD_CELL metres holds the chop round the eye, the far one at SEA_FIELD_FAR_CELL the swell
// out to 128 m. SEA_NONE where there is no sea. Dispatch: (SEA_FIELD_CELLS / 8)² × 2, then the buffer is read.

#pragma kernel CSSeaField

#include "weather_surface.hlsli"

cbuffer PushConstants : register(b3)
{
    uint OceanDataIdx;      // 0  StructuredBuffer<OceanData>: the ocean drawn this frame
    uint FieldUAVIdx;       // 1  RWStructuredBuffer<float>: the near grid's points, then the far grid's
    float EyeX;             // 2  the camera (the waves take the detail the ocean draws at that distance)
    float EyeZ;             // 3
    float OriginX;          // 4  world xz of the near grid's first point
    float OriginZ;          // 5
    float FarOriginX;       // 6  and of the far grid's
    float FarOriginZ;       // 7
};

[numthreads(8, 8, 1)]
void CSSeaField(uint3 id : SV_DispatchThreadID)
{
    if (FieldUAVIdx == 0 || any(id.xy >= SEA_FIELD_CELLS) || id.z >= 2u)
        return;
    float2 xz = id.z == 0u ? float2(OriginX, OriginZ) + float2(id.xy) * SEA_FIELD_CELL
                           : float2(FarOriginX, FarOriginZ) + float2(id.xy) * SEA_FIELD_FAR_CELL;
    float height;
    RWStructuredBuffer<float> field = ResourceDescriptorHeap[FieldUAVIdx];
    field[(id.z * SEA_FIELD_CELLS + id.y) * SEA_FIELD_CELLS + id.x] =
        SeaHeightAt(OceanDataIdx, float2(EyeX, EyeZ), xz, height) ? height : SEA_NONE;
}
