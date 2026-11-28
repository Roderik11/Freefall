// The rain's rings on water: on lakes and rivers (water.fx) and on the sea (ocean_sea.hlsli ShadeSea). Where drops
// strike open water, rings travel out from each. Near the eye they are born where the rain's drops struck
// (Graphics.RainImpacts, written by the rain field: RainImpactRingsAt; "the rings should be made where particles hit",
// user, 2026-11-28); past that, where no strike is kept, at hashed places in cells of RAIN_CELL metres, a drop a cell at
// a time, three layers out of step (as decals_cs.hlsl RippleTilt rings a puddle). Past a few centimetres a pixel they
// are gone; what is left of the rain is the roughness it makes: the water turns matte and its reflection blurs.
// Docs: .agent/knowledge/atmospheric_effects/weather.md §3.

#ifndef RAIN_RINGS_HLSLI
#define RAIN_RINGS_HLSLI

#define RAIN_CELL 0.3               // m: a cell, a drop at a time in it (and the impacts' cells, Graphics.RainImpacts)
#define RAIN_RING_SLOPE 0.4         // the rings' slope at their crest
#define RAIN_RING_REACH 0.135       // m a ring has travelled out when it is gone (under half a cell: the 2×2 cells nearest
                                    // a place hold every ring that reaches it)
#define RAIN_RING_WIDTH 0.018       // m across its crest
#define RAIN_RING_LIFE 0.9          // s a struck drop's ring lasts
#define RAIN_IMPACT_CELLS 160       // the impacts' cells a side, wrapped round the world (48 m)
#define RAIN_IMPACT_NEAR float2(11.0, 13.0)   // m from the eye (the larger of x and z): the struck rings, then the hashed
#define RAIN_IMPACT_NOW (3 * RAIN_IMPACT_CELLS * RAIN_IMPACT_CELLS)   // past the cells: the stamp of now (RainImpacts.NowAt)

// A ring travelling out and fading: the slope of a damped wave across it (xz tilt). d: metres from where the drop struck;
// age: the share of its life gone
float2 RainRingFrom(float2 d, float age)
{
    float r = length(d);
    float x = (r - age * RAIN_RING_REACH) / RAIN_RING_WIDTH;
    float slope = cos(x * 3.14159) * exp(-x * x) * (1.0 - age) * (1.0 - age);
    return d / max(r, 1e-3) * slope;
}

float RainHash(int2 cell, uint seed)
{
    uint h = ((uint)cell.x * 0x8DA6B343u) ^ ((uint)cell.y * 0xD8163841u) ^ (seed * 0x9E3779B9u);
    h = h * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    return (h & 0xFFFFFFu) / 16777216.0;
}

// The rings at hashed places: p the place (world xz), rain 0..1, t the time in seconds
float2 RainRingsAt(float2 p, float rain, float t)
{
    float2 tilt = 0;
    [unroll]
    for (uint layer = 0; layer < 3; layer++)
    {
        float2 q = p / RAIN_CELL + float2(layer * 0.37, layer * 0.71);
        int2 cell = (int2)floor(q);
        // Each cell strikes about once a second in heavy rain, less often in lighter
        float tt = t * (0.6 + 0.8 * rain) + RainHash(cell, 1u + layer) * 7.0;
        float dropTime = floor(tt);
        float age = tt - dropTime;
        uint drop = (uint)(int)dropTime * 4u + layer * 0x10000u;
        if (RainHash(cell, drop + 11u) > saturate(rain * 1.3))
            continue;
        float2 centre = 0.25 + 0.5 * float2(RainHash(cell, drop + 12u), RainHash(cell, drop + 13u));
        tilt += RainRingFrom((frac(q) - centre) * RAIN_CELL, age);
    }
    return tilt * RAIN_RING_SLOPE;
}

// The rings of the drops that struck near the eye (Graphics.RainImpacts: per layer and cell the last strike's time and
// place). The 2×2 cells nearest the place in each layer: a ring never reaches past half a cell, so a drop by a cell's
// edge is not cut off there. The rings stay where they struck (they last under a second). nowMs: the stamp of now
// (RainImpacts.NowMs % StampWrap + 1)
float2 RainImpactRingsAt(float2 p, uint impactsSrv, uint nowMs)
{
    StructuredBuffer<uint> impacts = ResourceDescriptorHeap[impactsSrv];
    float2 tilt = 0;
    [unroll]
    for (uint layer = 0; layer < 3; layer++)
    {
        float2 q = p / RAIN_CELL + float2(layer * 0.37, layer * 0.71);
        int2 base = (int2)floor(q - 0.5);
        [unroll]
        for (uint k = 0; k < 4; k++)
        {
            int2 cell = base + int2(k & 1u, k >> 1u);
            int2 w = ((cell % RAIN_IMPACT_CELLS) + RAIN_IMPACT_CELLS) % RAIN_IMPACT_CELLS;
            uint e = impacts[layer * RAIN_IMPACT_CELLS * RAIN_IMPACT_CELLS + (uint)w.y * RAIN_IMPACT_CELLS + (uint)w.x];
            if (e == 0u)
                continue;
            // bits 0-19: the strike's stamp (its time in ms % 1048575, + 1); 20-25 and 26-31: where in the cell (x, z in
            // 64ths)
            float age = (float)((nowMs + 1048575u - (e & 0xFFFFFu)) % 1048575u) / (RAIN_RING_LIFE * 1000.0);
            if (age >= 1.0)
                continue;
            float2 centre = float2(cell) + (float2((e >> 20u) & 63u, (e >> 26u) & 63u) + 0.5) / 64.0;
            tilt += RainRingFrom((q - centre) * RAIN_CELL, age);
        }
    }
    return tilt * RAIN_RING_SLOPE;
}

// The stamp of now the strikes were written with, kept past the cells by whoever wrote them (the rain field)
uint RainImpactsNow(uint impactsSrv)
{
    StructuredBuffer<uint> impacts = ResourceDescriptorHeap[impactsSrv];
    return impacts[RAIN_IMPACT_NOW];
}

#endif
