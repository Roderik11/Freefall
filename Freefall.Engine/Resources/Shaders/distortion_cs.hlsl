// The picture bent by what the Distortion pass drew (Graphics/ScreenDistortion.cs, distortion.hlsli).
//
//   CSBegin      empties the list of tiles
//   CSTiles      lists the 16 x 16 pixel tiles something bends (a group per tile, over the half-size offsets)
//   CSBend       listed tiles: each pixel takes the picture from where its offset points, into a scratch target
//   CSPut        listed tiles: the scratch target back into the picture
//   CSMotion     listed tiles: the bent picture's motion vectors, into the scratch target (a temporal upscaler only)
//   CSPutMotion  listed tiles: back into the motion target
//   CSView       DebugVizMode.Distortion: the offsets over the finished picture
//
// A pixel nearer than what bends it stays as it is, and a pixel is never taken from something nearer: its offset is cut
// down until it points behind the source again. So a man in front of a fire is neither bent nor smeared into the hot air
// beside him. Toward the screen's edges the offsets fade, there is no picture past them.

#pragma kernel CSBegin
#pragma kernel CSTiles
#pragma kernel CSBend
#pragma kernel CSPut
#pragma kernel CSMotion
#pragma kernel CSPutMotion
#pragma kernel CSView

cbuffer PushConstants : register(b3)
{
    uint OffsetsIdx;        // Texture2D<float4>: this frame's offsets, half size
    uint PrevOffsetsIdx;    // last frame's, 0 = none
    uint DepthIdx;          // the hardware depth, render size, water included
    uint SourceIdx;         // the picture (CSBend), the motion (CSMotion), the scratch target (CSPut, CSPutMotion)
    uint OutputUAVIdx;      // what the kernel writes
    uint ArgsUAVIdx;        // RWByteAddressBuffer: (tiles, 1, 1)
    uint ListUAVIdx;        // RWByteAddressBuffer: the tiles, x | y << 16
    uint Width;             // the render size
    uint Height;
    uint OffsetsWidth;
    uint OffsetsHeight;
    uint DepthScaleBits;    // Projection._43 and ._33 (floats): hardware depth to view depth
    uint DepthShiftBits;
    uint MaxPixels;         // no pixel is moved by more than this
    uint DisplayWidth;      // CSView
    uint DisplayHeight;
};

SamplerState LinearClampSampler : register(s2);

#define TILE 16
#define LEAST_PIXELS 0.04

float ViewDepth(float hardware)
{
    return asfloat(DepthScaleBits) / max(hardware - asfloat(DepthShiftBits), 1e-7);
}

[numthreads(1, 1, 1)]
void CSBegin(uint3 id : SV_DispatchThreadID)
{
    RWByteAddressBuffer args = ResourceDescriptorHeap[ArgsUAVIdx];
    args.Store3(0, uint3(0, 1, 1));
}

groupshared uint gMost;     // the tile's largest offset, in 1/256 pixel

[numthreads(8, 8, 1)]
void CSTiles(uint3 id : SV_DispatchThreadID, uint3 tile : SV_GroupID, uint index : SV_GroupIndex)
{
    if (index == 0) gMost = 0;
    GroupMemoryBarrierWithGroupSync();
    if (id.x < OffsetsWidth && id.y < OffsetsHeight)
    {
        Texture2D<float4> offsets = ResourceDescriptorHeap[OffsetsIdx];
        float2 o = abs(offsets.Load(int3(id.xy, 0)).xy);
        InterlockedMax(gMost, uint(min(max(o.x, o.y), 4096.0) * 256.0));
    }
    GroupMemoryBarrierWithGroupSync();
    if (index == 0 && gMost > uint(LEAST_PIXELS * 256.0))
    {
        RWByteAddressBuffer args = ResourceDescriptorHeap[ArgsUAVIdx];
        RWByteAddressBuffer list = ResourceDescriptorHeap[ListUAVIdx];
        uint slot;
        args.InterlockedAdd(0, 1, slot);
        list.Store(slot * 4, tile.x | (tile.y << 16));
    }
}

bool TilePixel(uint entry, uint2 thread, out uint2 pixel)
{
    RWByteAddressBuffer list = ResourceDescriptorHeap[ListUAVIdx];
    uint tile = list.Load(entry * 4);
    pixel = uint2(tile & 0xFFFFu, tile >> 16) * TILE + thread;
    return pixel.x < Width && pixel.y < Height;
}

// The offset drawn at a place, no longer than MaxPixels and none where it would reach past the screen's edge
float2 OffsetOf(float4 drawn, float2 place)
{
    if (drawn.w <= 1e-4)
        return 0.0;
    float2 o = drawn.xy;
    float most = length(o);
    if (most > float(MaxPixels)) o *= float(MaxPixels) / most;
    float2 edge = min(place, float2(Width, Height) - place);
    return o * saturate(edge / (4.0 * abs(o) + 1.0));
}

// Where a pixel takes the picture from
float2 BentOffset(uint2 pixel)
{
    float2 centre = float2(pixel) + 0.5;
    Texture2D<float4> offsets = ResourceDescriptorHeap[OffsetsIdx];
    float4 drawn = offsets.SampleLevel(LinearClampSampler, centre / float2(Width, Height), 0);
    float2 o = OffsetOf(drawn, centre);
    if (dot(o, o) < LEAST_PIXELS * LEAST_PIXELS)
        return 0.0;

    // Nothing nearer than the source is bent, nor shows in what is (a twentieth to spare: the depth is an average)
    Texture2D<float> depth = ResourceDescriptorHeap[DepthIdx];
    float nearest = exp2(drawn.z / drawn.w) * 0.95;
    if (ViewDepth(depth.Load(int3(pixel, 0))) < nearest)
        return 0.0;
    for (int i = 0; i < 4; i++)
    {
        int2 from = clamp(int2(centre + o), int2(0, 0), int2(Width, Height) - 1);
        if (ViewDepth(depth.Load(int3(from, 0))) >= nearest)
            return o;
        o *= 0.5;
    }
    return 0.0;
}

[numthreads(TILE, TILE, 1)]
void CSBend(uint3 entry : SV_GroupID, uint3 thread : SV_GroupThreadID)
{
    uint2 pixel;
    if (!TilePixel(entry.x, thread.xy, pixel)) return;
    Texture2D<float4> picture = ResourceDescriptorHeap[SourceIdx];
    RWTexture2D<float4> output = ResourceDescriptorHeap[OutputUAVIdx];
    float2 o = BentOffset(pixel);
    float4 c;
    if (any(o != 0.0))
        c = picture.SampleLevel(LinearClampSampler, (float2(pixel) + 0.5 + o) / float2(Width, Height), 0);
    else
        c = picture.Load(int3(pixel, 0));
    output[pixel] = c;
}

[numthreads(TILE, TILE, 1)]
void CSPut(uint3 entry : SV_GroupID, uint3 thread : SV_GroupThreadID)
{
    uint2 pixel;
    if (!TilePixel(entry.x, thread.xy, pixel)) return;
    Texture2D<float4> scratch = ResourceDescriptorHeap[SourceIdx];
    RWTexture2D<float4> output = ResourceDescriptorHeap[OutputUAVIdx];
    output[pixel] = scratch.Load(int3(pixel, 0));
}

// The pixel p shows what lies at q = p + o. On last frame's screen that was at q + motion(q), and the picture there was
// bent by last frame's offsets o': it stood at the p' with p' + o'(p') = q + motion(q). So the history of p is at
// p' = p + motion(q) + o - o'(p'), with o' read at p + motion(q) (the air changes little within an offset)
[numthreads(TILE, TILE, 1)]
void CSMotion(uint3 entry : SV_GroupID, uint3 thread : SV_GroupThreadID)
{
    uint2 pixel;
    if (!TilePixel(entry.x, thread.xy, pixel)) return;
    Texture2D<float2> motion = ResourceDescriptorHeap[SourceIdx];
    RWTexture2D<float4> output = ResourceDescriptorHeap[OutputUAVIdx];
    float2 size = float2(Width, Height), centre = float2(pixel) + 0.5;
    float2 o = BentOffset(pixel);
    int2 from = clamp(int2(centre + o), int2(0, 0), int2(Width, Height) - 1);
    float2 m = motion.Load(int3(from, 0)) * size;
    float2 before = 0.0;
    if (PrevOffsetsIdx != 0 && any(o != 0.0))
    {
        Texture2D<float4> last = ResourceDescriptorHeap[PrevOffsetsIdx];
        float2 there = clamp(centre + m, 0.5, size - 0.5);
        before = OffsetOf(last.SampleLevel(LinearClampSampler, there / size, 0), there);
    }
    output[pixel] = float4((m + o - before) / size, 0.0, 0.0);
}

[numthreads(TILE, TILE, 1)]
void CSPutMotion(uint3 entry : SV_GroupID, uint3 thread : SV_GroupThreadID)
{
    uint2 pixel;
    if (!TilePixel(entry.x, thread.xy, pixel)) return;
    Texture2D<float4> scratch = ResourceDescriptorHeap[SourceIdx];
    RWTexture2D<float2> output = ResourceDescriptorHeap[OutputUAVIdx];
    output[pixel] = scratch.Load(int3(pixel, 0)).xy;
}

// The picture darkened; where it is bent the hue is the way it is taken from, full at 8 pixels
[numthreads(8, 8, 1)]
void CSView(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= DisplayWidth || id.y >= DisplayHeight) return;
    RWTexture2D<float4> output = ResourceDescriptorHeap[OutputUAVIdx];
    float3 colour = output[id.xy].rgb * 0.35;
    if (OffsetsIdx != 0)
    {
        float2 at = (float2(id.xy) + 0.5) * float2(Width, Height) / float2(DisplayWidth, DisplayHeight);
        float2 o = BentOffset(uint2(at));
        float amount = length(o);
        if (amount > 0.0)
        {
            float h = atan2(o.y, o.x) / 6.2831853 + 0.5;
            float3 hue = saturate(abs(frac(h + float3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0);
            colour = lerp(colour, hue, saturate(amount / 8.0) * 0.9 + 0.1);
        }
    }
    output[id.xy] = float4(colour, 1.0);
}
