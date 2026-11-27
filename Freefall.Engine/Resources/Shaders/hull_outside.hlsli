// Whether a place is on the outside of a ship hull's planking, for what the water does to it there: its wet line
// (decals_cs.hlsl HullWetness) and the sunlight the sea throws up onto it (light_directional_cs.hlsl HullWaterLight).
// Needs water_hulls.hlsli. Docs: .agent/knowledge/engine_internals/ships.md "The water and the hulls".
//
// Within the hull shape's breadth there, taken as anywhere from the narrowest to the widest of the four corners of the
// shape's grid round it, and facing out from its middle. The grid is coarse (32 stations, 8 levels: 1.5 m apart on the
// great ship) and a hull's curves run between its corners: a band of a hand round the breadth interpolated between them
// cut the planking into wet and dry strips along curves wherever it strayed from that, and a place past the first or
// last station was left out, cut off square. The great ship's flat transom lies between a station of 0.04 m and one of
// 2.6 m ("some sinus pattern that leaves parts of the hull dry, with clear cut lines", user, 2026-11-28). The normal keeps
// its deck, the inside of its bulwarks and what stands inside them out.

#ifndef HULL_OUTSIDE_HLSLI
#define HULL_OUTSIDE_HLSLI

// How far past the ends of its shape's stations a hull's planking still counts (m): a stern's counter and transom, the
// stem's head, the rudder
#define HULL_END_REACH 2.0

// l: the place in hull i's frame; n: the surface's normal in the world, turned to the eye. ix, tx: the station at or
// before it and the share toward the next (the ends clamped), for the lines kept per station
bool HullOutside(StructuredBuffer<WaterHull> hulls, uint i, float3 l, float3 n, out uint ix, out float tx)
{
    ix = 0u;
    tx = 0.0;
    float x0 = hulls[i].X0, x1 = hulls[i].X1, y0 = hulls[i].Bottom, y1 = hulls[i].Top;
    if (l.x <= x0 - HULL_END_REACH || l.x >= x1 + HULL_END_REACH || l.y <= y0 || x1 <= x0 || y1 <= y0)
        return false;
    float fx = saturate((l.x - x0) / (x1 - x0)) * (HULL_STATIONS - 1);
    float fy = saturate((l.y - y0) / (y1 - y0)) * (HULL_LEVELS - 1);
    ix = min((uint)fx, HULL_STATIONS - 2);
    uint iy = min((uint)fy, HULL_LEVELS - 2);
    tx = fx - ix;
    uint at = iy * HULL_STATIONS + ix;
    float b00 = hulls[i].Breadth[at], b10 = hulls[i].Breadth[at + 1];
    float b01 = hulls[i].Breadth[at + HULL_STATIONS], b11 = hulls[i].Breadth[at + HULL_STATIONS + 1];
    float narrowest = min(min(b00, b10), min(b01, b11)), widest = max(max(b00, b10), max(b01, b11));
    float az = abs(l.z);
    if (widest <= 0.05 || az < narrowest - 0.3 || az > widest + 0.4)
        return false;
    // Out from its middle: from the nearest place on its centre line short of its ends by a tenth of its length, so along
    // it at the transom and the stem and across it along its sides. Not up (a deck, a wale's top), unless it faces down
    // enough to be what the water reaches from under (the counter)
    float3 nl = float3(dot(hulls[i].Row0.xyz, n), dot(hulls[i].Row1.xyz, n), dot(hulls[i].Row2.xyz, n));
    float inset = 0.1 * (x1 - x0);
    float2 outward = float2(l.x - clamp(l.x, x0 + inset, x1 - inset), l.z);
    float2 across = nl.xz;
    if (nl.y > 0.7 || (nl.y > -0.5 && dot(across, outward) <= 0.1 * length(across) * length(outward)))
        return false;
    return true;
}

#endif
