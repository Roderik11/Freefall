// What passes the camera while its shutter is open (Graphics/MotionBlur.cs): every pixel of the finished picture smeared
// along its own motion vector, for as long as the game holds the shutter open. Flying low, the ground right under streams
// by and the horizon stands; a body the camera flies with stays sharp, since it does not move in the picture.
//
//   CSBegin      empties the list of tiles
//   CSTiles      the longest motion in each tile of TILE x TILE display pixels
//   CSSpread     ... and round it (a thing streaking across a tile's edge smears into the next): the tiles where that is
//                longer than half a pixel are listed
//   CSBlur       listed tiles: a gather along that motion, into a scratch target
//   CSPut        listed tiles: the scratch target back into the picture
//
// The gather weighs each sample by what could really have passed over the pixel while the shutter was open (McGuire et
// al. 2012, "A Reconstruction Filter for Plausible Motion Blur"): something nearer only if its own motion reaches here,
// something farther as far as this pixel's own motion uncovers it. So the sharp body in front is not pulled out into the
// streaming ground behind it, nor the ground over it.

#pragma kernel CSBegin
#pragma kernel CSTiles
#pragma kernel CSSpread
#pragma kernel CSBlur
#pragma kernel CSPut

cbuffer PushConstants : register(b3)
{
    uint MotionSrvIdx;      // Texture2D<float2>: last frame's UV minus this frame's, render size
    uint DepthIdx;          // the hardware depth, render size
    uint SourceIdx;         // the picture (CSBlur), the scratch target (CSPut)
    uint OutputUAVIdx;      // what the kernel writes
    uint TilesUAVIdx;       // RWTexture2D<float2>: CSTiles writes
    uint TilesSrvIdx;       // ... CSSpread reads
    uint SpreadUAVIdx;      // RWTexture2D<float2>: CSSpread writes
    uint SpreadSrvIdx;      // ... CSBlur reads
    uint ArgsUAVIdx;        // RWByteAddressBuffer: (groups, 1, 1)
    uint ListUAVIdx;        // RWByteAddressBuffer: the tiles, x | y << 16
    uint Width;             // the display size
    uint Height;
    uint RenderWidth;
    uint RenderHeight;
    uint TilesWidth;
    uint TilesHeight;
    uint ShareBits;         // float: the share of a frame's motion the shutter is open for
    uint DepthScaleBits;    // Projection._43 and ._33 (floats): hardware depth to view depth
    uint DepthShiftBits;
    uint Frame;
};

#define TILE 32                 // display pixels; also the farthest a pixel is smeared to either side
#define GROUPS_PER_TILE 16      // a tile is 4 x 4 groups of 8 x 8
#define LEAST 0.5               // pixels to either side: shorter is not worth a pass
#define MOTION_UNWRITTEN 32768.0

float ViewDepth(float hardware)
{
    return asfloat(DepthScaleBits) / max(hardware - asfloat(DepthShiftBits), 1e-7);
}

uint2 RenderPixel(float2 displayPixel)
{
    return min(uint2(displayPixel * float2(RenderWidth, RenderHeight) / float2(Width, Height)), uint2(RenderWidth, RenderHeight) - 1);
}

// Half the way a pixel goes while the shutter is open (display pixels), no longer than a tile
float2 HalfWay(Texture2D<float2> motion, uint2 renderPixel)
{
    float2 m = motion.Load(int3(renderPixel, 0));
    if (m.x >= MOTION_UNWRITTEN * 0.5)
        return 0;
    float2 v = m * float2(Width, Height) * (0.5 * asfloat(ShareBits));
    float len = length(v);
    return len > TILE ? v * (TILE / len) : v;
}

[numthreads(1, 1, 1)]
void CSBegin(uint3 id : SV_DispatchThreadID)
{
    RWByteAddressBuffer args = ResourceDescriptorHeap[ArgsUAVIdx];
    args.Store3(0, uint3(0, 1, 1));
}

[numthreads(8, 8, 1)]
void CSTiles(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= TilesWidth || id.y >= TilesHeight)
        return;
    Texture2D<float2> motion = ResourceDescriptorHeap[MotionSrvIdx];
    float2 longest = 0;
    float most = 0;
    // Every third pixel is enough: what is thinner than that does not lead a tile's motion
    for (uint y = 1; y < TILE; y += 3)
        for (uint x = 1; x < TILE; x += 3)
        {
            float2 at = float2(id.xy * TILE + uint2(x, y)) + 0.5;
            if (at.x >= Width || at.y >= Height)
                continue;
            float2 v = HalfWay(motion, RenderPixel(at));
            float len = dot(v, v);
            if (len > most)
            {
                most = len;
                longest = v;
            }
        }
    RWTexture2D<float2> tiles = ResourceDescriptorHeap[TilesUAVIdx];
    tiles[id.xy] = longest;
}

[numthreads(8, 8, 1)]
void CSSpread(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= TilesWidth || id.y >= TilesHeight)
        return;
    Texture2D<float2> tiles = ResourceDescriptorHeap[TilesSrvIdx];
    float2 longest = 0;
    float most = 0;
    for (int y = -1; y <= 1; y++)
        for (int x = -1; x <= 1; x++)
        {
            int2 at = int2(id.xy) + int2(x, y);
            if (any(at < 0) || at.x >= (int)TilesWidth || at.y >= (int)TilesHeight)
                continue;
            float2 v = tiles.Load(int3(at, 0));
            float len = dot(v, v);
            // A corner's motion matters only when it goes this way or back
            if (x != 0 && y != 0 && len > 0.0 && abs(dot(v / sqrt(len), float2(x, y) * 0.7071)) < 0.5)
                continue;
            if (len > most)
            {
                most = len;
                longest = v;
            }
        }
    RWTexture2D<float2> spread = ResourceDescriptorHeap[SpreadUAVIdx];
    spread[id.xy] = longest;
    if (most <= LEAST * LEAST)
        return;
    RWByteAddressBuffer args = ResourceDescriptorHeap[ArgsUAVIdx];
    RWByteAddressBuffer list = ResourceDescriptorHeap[ListUAVIdx];
    uint slot;
    args.InterlockedAdd(0, GROUPS_PER_TILE, slot);
    list.Store(slot / GROUPS_PER_TILE * 4, id.x | (id.y << 16));
}

// The display pixel a thread of a listed tile works on
bool TilePixel(uint3 group, uint3 thread, out uint2 pixel, out uint2 tile)
{
    RWByteAddressBuffer list = ResourceDescriptorHeap[ListUAVIdx];
    uint packed = list.Load(group.x / GROUPS_PER_TILE * 4);
    tile = uint2(packed & 0xFFFF, packed >> 16);
    uint part = group.x % GROUPS_PER_TILE;
    pixel = tile * TILE + uint2(part % 4, part / 4) * 8 + thread.xy;
    return pixel.x < Width && pixel.y < Height;
}

// How much of a point that far away a smear of this half length reaches
float Cone(float away, float halfLength) { return saturate(1.0 - away / halfLength); }
float Cylinder(float away, float halfLength) { return 1.0 - smoothstep(0.95 * halfLength, 1.05 * halfLength, away); }

// 1 where a is no farther than b, 0 from a tenth farther on
float Nearer(float a, float b) { return saturate(1.0 - (a - b) / (0.1 * min(a, b))); }

// Even noise over the screen (Jimenez's interleaved gradient noise), another pattern each frame
float Noise(uint2 pixel)
{
    return frac(52.9829189 * frac(dot(float2(pixel) + 5.588238 * float(Frame % 64), float2(0.06711056, 0.00583715))));
}

[numthreads(8, 8, 1)]
void CSBlur(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID)
{
    uint2 pixel, tile;
    if (!TilePixel(group, thread, pixel, tile))
        return;
    Texture2D<float4> source = ResourceDescriptorHeap[SourceIdx];
    Texture2D<float2> motion = ResourceDescriptorHeap[MotionSrvIdx];
    Texture2D<float> depths = ResourceDescriptorHeap[DepthIdx];
    Texture2D<float2> spread = ResourceDescriptorHeap[SpreadSrvIdx];
    RWTexture2D<float4> output = ResourceDescriptorHeap[OutputUAVIdx];
    float noise = Noise(pixel);

    // In a tile's outer quarter the neighbour's motion is taken as often as it is near, so no tile's edge shows
    float2 inTile = (float2(pixel % TILE) + 0.5) / TILE - 0.5;                  // -0.5..0.5
    float2 chance = saturate((abs(inTile) - 0.25) * 2.0);                       // 0.5 at the edge
    int2 lean = int2(frac(noise * float2(7.0, 13.0)) < chance) * int2(sign(inTile));
    float2 way = spread.Load(int3(clamp(int2(tile) + lean, 0, int2(TilesWidth, TilesHeight) - 1), 0));

    float4 here = source.Load(int3(pixel, 0));
    float longest = length(way);
    if (longest <= LEAST)
    {
        output[pixel] = here;
        return;
    }

    float2 centre = float2(pixel) + 0.5;
    uint2 own = RenderPixel(centre);
    float ownHalf = max(length(HalfWay(motion, own)), LEAST);
    float ownDepth = ViewDepth(depths.Load(int3(own, 0)));

    // A sample every three pixels or so. The pixel itself counts the more the less it moves
    int count = clamp(int(longest * 0.7) & ~1, 4, 16);
    float weight = max(count / (2.0 * ownHalf), 1.0);
    float3 sum = here.rgb * weight;
    for (int i = 0; i < count; i++)
    {
        float t = lerp(-1.0, 1.0, (i + noise) / count);
        float2 at = centre + way * t;
        if (any(at < 0.0) || at.x >= Width || at.y >= Height)
            continue;
        uint2 there = RenderPixel(at);
        float away = longest * abs(t);
        float itsHalf = max(length(HalfWay(motion, there)), LEAST);
        float itsDepth = ViewDepth(depths.Load(int3(there, 0)));
        float w = Nearer(itsDepth, ownDepth) * Cone(away, itsHalf)
                + Nearer(ownDepth, itsDepth) * Cone(away, ownHalf)
                + Cylinder(away, itsHalf) * Cylinder(away, ownHalf) * 2.0;
        sum += source.Load(int3(int2(at), 0)).rgb * w;
        weight += w;
    }
    output[pixel] = float4(sum / weight, here.a);
}

[numthreads(8, 8, 1)]
void CSPut(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID)
{
    uint2 pixel, tile;
    if (!TilePixel(group, thread, pixel, tile))
        return;
    Texture2D<float4> source = ResourceDescriptorHeap[SourceIdx];
    RWTexture2D<float4> output = ResourceDescriptorHeap[OutputUAVIdx];
    output[pixel] = source.Load(int3(pixel, 0));
}
