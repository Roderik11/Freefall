// Octahedral impostors (Graphics/Impostors.cs): a model drawn from Frames x Frames directions into the tiles of an
// atlas, and far away one quad that shows the three views nearest the camera's, each read where the view ray meets it.
// Shared by the capture (impostor_capture.fx) and the draw (gbuffer_impostor.fx): both must agree on which direction a
// tile holds and how its picture lies in the model's space.
//
// The model's space is the prefab's own, unscaled by the placement. A view's direction points from the model to the
// viewer. A tile's picture is the model seen along -direction, orthographic, in a window HalfSize.x across and
// HalfSize.y high about Centre, with `right` level and `up` at right angles to both: a camera of the engine's
// (left-handed), so the model's front faces stay front faces in the capture.

#ifndef IMPOSTOR_HLSLI
#define IMPOSTOR_HLSLI

// ── Directions and the unit square ──

// The whole sphere (octahedral, Y the axis): things that are turned freely, a rock
float2 ImpostorSphereEncode(float3 d)
{
    d /= abs(d.x) + abs(d.y) + abs(d.z);
    float2 e = d.xz;
    if (d.y < 0.0)
        e = (1.0 - abs(e.yx)) * float2(e.x >= 0.0 ? 1.0 : -1.0, e.y >= 0.0 ? 1.0 : -1.0);
    return e * 0.5 + 0.5;
}

float3 ImpostorSphereDecode(float2 uv)
{
    float2 e = uv * 2.0 - 1.0;
    float3 d = float3(e.x, 1.0 - abs(e.x) - abs(e.y), e.y);
    float t = saturate(-d.y);
    d.x += d.x >= 0.0 ? -t : t;
    d.z += d.z >= 0.0 ? -t : t;
    return normalize(d);
}

// The upper half (hemi-octahedral): things that stand upright and only turn about up, a tree. The square's edge is
// the horizon; a viewer below it sees the horizon's view.
float2 ImpostorHemiEncode(float3 d)
{
    d.y = max(d.y, 0.0);
    float2 p = d.xz / max(abs(d.x) + abs(d.y) + abs(d.z), 1e-6);
    return float2(p.x + p.y, p.x - p.y) * 0.5 + 0.5;
}

float3 ImpostorHemiDecode(float2 uv)
{
    float2 e = uv * 2.0 - 1.0;
    float2 p = float2(e.x + e.y, e.x - e.y) * 0.5;
    return normalize(float3(p.x, max(1.0 - abs(p.x) - abs(p.y), 0.0), p.y));
}

float2 ImpostorEncode(float3 d, bool hemi) { return hemi ? ImpostorHemiEncode(d) : ImpostorSphereEncode(d); }
float3 ImpostorDecode(float2 uv, bool hemi) { return hemi ? ImpostorHemiDecode(uv) : ImpostorSphereDecode(uv); }

// The direction a tile holds: the tiles stand on the square's grid points, the first and the last on its edges
float3 ImpostorFrameDirection(float2 frame, float frames, bool hemi)
{
    return ImpostorDecode(frame / max(frames - 1.0, 1.0), hemi);
}

// ── A view's picture plane ──

// The camera that looks along -d with `right` level; straight down or up, right is +X
void ImpostorFrameAxes(float3 d, out float3 right, out float3 up)
{
    float3 r = float3(-d.z, 0.0, d.x);
    float l2 = dot(r, r);
    right = l2 > 1e-8 ? r * rsqrt(l2) : float3(1.0, 0.0, 0.0);
    up = cross(-d, right);
}

// ── The three views round a direction ──

// The tiles at the corners of the grid triangle the direction's point lies in, and their shares (they sum to 1)
void ImpostorTriangle(float2 uv, float frames, out float2 f0, out float2 f1, out float2 f2, out float3 weights)
{
    float2 g = saturate(uv) * (frames - 1.0);
    float2 cell = min(floor(g), frames - 2.0);
    float2 f = g - cell;
    if (f.x + f.y < 1.0)
    {
        f0 = cell;
        f1 = cell + float2(1.0, 0.0);
        f2 = cell + float2(0.0, 1.0);
        weights = float3(1.0 - f.x - f.y, f.x, f.y);
    }
    else
    {
        f0 = cell + float2(1.0, 1.0);
        f1 = cell + float2(0.0, 1.0);
        f2 = cell + float2(1.0, 0.0);
        weights = float3(f.x + f.y - 1.0, 1.0 - f.x, 1.0 - f.y);
    }
}

// ── Reading a view ──

// Where a ray (model space) meets a view's picture plane through the centre, as the point's place in the tile (0..1,
// v down) and how far along the ray it is. A ray along the plane meets it nowhere near: the place lands outside 0..1.
float2 ImpostorPlaneUV(float3 origin, float3 dir, float3 centre, float3 d, float2 halfSize, out float3 hit)
{
    float3 right, up;
    ImpostorFrameAxes(d, right, up);
    float along = dot(dir, d);
    along = abs(along) > 1e-4 ? along : (along < 0.0 ? -1e-4 : 1e-4);
    float t = dot(centre - origin, d) / along;
    hit = origin + dir * t;
    float3 q = hit - centre;
    return float2(dot(q, right) / halfSize.x, -dot(q, up) / halfSize.y) * 0.5 + 0.5;
}

// The place in the tile of the model-space point p as the view d shows it
float2 ImpostorPointUV(float3 p, float3 centre, float3 d, float2 halfSize)
{
    float3 right, up;
    ImpostorFrameAxes(d, right, up);
    float3 q = p - centre;
    return float2(dot(q, right) / halfSize.x, -dot(q, up) / halfSize.y) * 0.5 + 0.5;
}

// A tile's place in the atlas; the tile's own border (half a texel of its coarsest mip in use) is kept clear of its
// neighbours by `inset`, in tile units
float2 ImpostorAtlasUV(float2 frame, float2 tileUV, float frames, float inset)
{
    return (frame + clamp(tileUV, inset, 1.0 - inset)) / frames;
}

// Inside the tile: 0 outside, so a view's picture never repeats beside itself
float ImpostorInside(float2 tileUV)
{
    return all(tileUV >= 0.0) && all(tileUV <= 1.0) ? 1.0 : 0.0;
}

// ── What a tile's texels hold ──
// Colour atlas: the surface's albedo (as the G-buffer's), a = covered.
// Shape atlas:  rg = the surface's normal in the view's own frame (right, up, towards the viewer), a half sphere folded
//                    onto the square: what a view shows faces its viewer, and no seam lies inside the half, so texels
//                    and mips average (Impostors.ViewNormalEncode);
//               b  = how far the surface stands off the picture plane towards the viewer, over ±Depth: 0.5 on it;
//               a  = the material's occlusion (a crown's: what the lighting takes as occlusion).

// The normal a view's texel holds, in the model's space; d = the view's direction
float3 ImpostorNormalDecode(float2 rg, float3 d)
{
    float3 right, up;
    ImpostorFrameAxes(d, right, up);
    float2 e = rg * 2.0 - 1.0;
    float2 p = float2(e.x + e.y, e.x - e.y) * 0.5;
    float3 n = normalize(float3(p, max(1.0 - abs(p.x) - abs(p.y), 0.0)));
    return right * n.x + up * n.y + d * n.z;
}

#endif
