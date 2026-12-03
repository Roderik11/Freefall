using System;
using System.Collections.Generic;
using System.Numerics;
using Freefall.Base;
using Freefall.Graphics;
using Vortice.Mathematics;
using DefaultValue = System.ComponentModel.DefaultValueAttribute;
using Category = System.ComponentModel.CategoryAttribute;
using Description = System.ComponentModel.DescriptionAttribute;

namespace Freefall.Components
{
    /// <summary>Where an open RuntimeMesh's drain channel runs.</summary>
    public enum RuntimeMeshGutter
    {
        None,
        /// <summary>Down the middle of the street.</summary>
        Middle,
        /// <summary>Beside the left kerb row (left of the spline's direction).</summary>
        Left,
        /// <summary>Beside the right kerb row.</summary>
        Right
    }

    public enum RuntimeMeshHeightMode
    {
        /// <summary>Use Y values from the spline control points.</summary>
        Spline,
        /// <summary>All vertices at Y=0 (entity-relative).</summary>
        Flat,
        /// <summary>Sample terrain height at each vertex.</summary>
        Surface
    }

    /// <summary>
    /// Generates a mesh from a sibling Spline and assigns it to a sibling MeshRenderer.
    /// Closed spline: triangulated polygon fill with planar UVs.
    /// Open spline: strip extruded along spline with UVs following the curve.
    /// Regenerates on wake and when the spline changes.
    /// </summary>
    [Icon("icon_runtime_mesh.png")]
    public class RuntimeMesh : Component
    {
        // ═══════════════════════════
        // ── Properties ──
        // ═══════════════════════════
        private Spline Spline;

        /// <summary>Half-width of the generated strip (open spline only).</summary>
        [Category("Shape")]
        [DefaultValue(2f)]
        [ValueRange(0.1f, 50f)]
        public float Width = 2f;

        /// <summary>Extrusion height. 0 = flat surface only.</summary>
        [DefaultValue(0f)]
        [ValueRange(0f, 50f)]
        public float Height = 0f;

        /// <summary>How vertex Y is determined.</summary>
        [DefaultValue(RuntimeMeshHeightMode.Spline)]
        public RuntimeMeshHeightMode HeightMode = RuntimeMeshHeightMode.Spline;

        /// <summary>
        /// Lifts the whole generated mesh above the spline (after HeightMode). A water surface over a
        /// riverbed whose spline carries the bed heights uses the water depth here.
        /// </summary>
        [DefaultValue(0f)]
        [ValueRange(-10f, 10f)]
        public float Offset = 0f;

        /// <summary>
        /// Closed spline only: grows the filled polygon outward by this many meters (negative shrinks),
        /// like a closed stamp's Radius. A lake's water reaches past the bed outline up the shore.
        /// </summary>
        [DefaultValue(0f)]
        [ValueRange(-20f, 50f)]
        public float Expand = 0f;

        /// <summary>Smoothness: segments per spline span.</summary>
        [DefaultValue(8)]
        [ValueRange(2, 32)]
        public int Smoothness = 8;

        /// <summary>UV tiling scale. Higher = more texture repeats.</summary>
        [DefaultValue(1f)]
        [ValueRange(0.01f, 3f)]
        public float UVScale = 1f;

        /// <summary>
        /// Open spline with Height: length (m) over which the slab tapers down to ground level at the start,
        /// so a road meets open ground flush instead of with a step. 0 = full height with a closed end face.
        /// </summary>
        [DefaultValue(0f)]
        [ValueRange(0f, 20f)]
        public float StartRamp = 0f;

        /// <summary>Same as StartRamp, for the end of the spline.</summary>
        [DefaultValue(0f)]
        [ValueRange(0f, 20f)]
        public float EndRamp = 0f;

        /// <summary>
        /// Open spline with Height, no curbs: an end that lies on another open slab (a side street meeting a main
        /// street) is cut at that slab's edge and its end seated on that slab's surface, corner by corner, so the
        /// other slab wins cleanly whatever its slope and curve. Its ramp and end face are left out there.
        /// </summary>
        [DefaultValue(true)]
        [Description("An end lying on another open slab (a side street meeting a main street) is cut at that slab's edge and seated on its surface corner by corner, so the other slab wins cleanly whatever its slope or curve; no ramp or end face there. Off = the end runs on into the other slab.")]
        public bool JoinSlabs = true;

        /// <summary>With JoinSlabs: the radius (m) the corners of a joined end are rounded to, the street flaring out to
        /// meet the other one's edge in a quarter circle each side. 0 = square corners.</summary>
        [DefaultValue(3f)]
        [ValueRange(0f, 12f)]
        [Description("With Join Slabs: the radius (m) the corners of a joined end are rounded to; the street flares out to meet the other street's edge in a quarter circle on each side. 0 = square corners.")]
        public float JoinRadius = 3f;

        /// <summary>Open spline: a row of larger stones this wide (m) along each edge, flush with the paving, in the
        /// curb material (slot 1). 0 = none.</summary>
        [Category("Edges")]
        [DefaultValue(0f)]
        [ValueRange(0f, 2f)]
        [Description("Open spline: a row of kerb stones this wide (m) along each edge, flush with the paving, in the curb material (slot 1). It follows a joined end's rounded corners. 0 = none.")]
        public float EdgeBand = 0f;

        /// <summary>Open spline: a drain channel along the street, in the curb material (slot 1).</summary>
        [DefaultValue(RuntimeMeshGutter.None)]
        [Description("Open spline: a shallow drain channel along the street (in the middle, or beside the left or right kerb row), in the curb material (slot 1).")]
        public RuntimeMeshGutter Gutter = RuntimeMeshGutter.None;

        /// <summary>Width of the drain channel (m).</summary>
        [DefaultValue(0.6f)]
        [ValueRange(0.1f, 2f)]
        [Description("Width of the drain channel (m).")]
        public float GutterWidth = 0.6f;

        /// <summary>Depth of the drain channel's middle below the paving (m).</summary>
        [DefaultValue(0.06f)]
        [ValueRange(0f, 0.3f)]
        [Description("Depth of the drain channel's middle below the paving (m).")]
        public float GutterDepth = 0.06f;

        /// <summary>Enable raised curbs along the sides (open spline only).</summary>
        [Category("Curbs")]
        [DefaultValue(false)]
        public bool EnableCurbs = false;

        /// <summary>Curb height above the surface.</summary>
        [DefaultValue(0.15f)]
        [ValueRange(0.01f, 1f)]
        public float CurbHeight = 0.15f;

        /// <summary>Curb width (horizontal extent outward from the strip edge).</summary>
        [DefaultValue(0.2f)]
        [ValueRange(0.05f, 2f)]
        public float CurbWidth = 0.2f;

        /// <summary>
        /// Closed spline: wherever the ground under the edge lies below the surface's base, a wall runs from the edge
        /// down into the ground (in the curb material, slot 1), so paving on falling ground stands on masonry instead
        /// of floating over it: an island beside a ramp, a terrace edge. Rebuilt when the terrain's heights change.
        /// </summary>
        [Category("Foundation")]
        [DefaultValue(false)]
        [Description("Closed spline: wherever the ground under the edge lies below the base, a wall in the curb material runs from the edge down into it, so paving on falling ground stands on masonry instead of floating. Rebuilt when the terrain's heights change.")]
        public bool Foundation = false;

        /// <summary>With Foundation and curbs: where the ground falls more than this below the base, the curb rises to a parapet (0 = never).</summary>
        [DefaultValue(1.0f)]
        [ValueRange(0f, 20f)]
        [Description("With Foundation and curbs: where the ground falls more than this below the base (m), the curb rises to a parapet. 0 = never.")]
        public float ParapetDrop = 1.0f;

        /// <summary>The parapet's top above the base, counted as CurbHeight is.</summary>
        [DefaultValue(1.15f)]
        [ValueRange(0f, 3f)]
        [Description("The parapet's top above the base (m), counted as Curb Height is.")]
        public float ParapetHeight = 1.15f;

        /// <summary>The parapet's thickness out from the edge.</summary>
        [DefaultValue(0.35f)]
        [ValueRange(0.05f, 2f)]
        [Description("The parapet's thickness out from the edge (m).")]
        public float ParapetWidth = 0.35f;

        /// <summary>How far a foundation reaches below the ground, so no slit shows at its foot.</summary>
        private const float FoundationDepth = 0.3f;


        // ═══════════════════════════
        // ── Internals ──
        // ═══════════════════════════

        private MeshRenderer _renderer;
        private Mesh _generatedMesh;

        private static readonly ProfilerMarker _generateMarker = ProfilerMarker.Get("RuntimeMesh generate");
        private static readonly ProfilerMarker _uploadMarker = ProfilerMarker.Get("RuntimeMesh upload");

        protected override void Early()
        {
            Spline = Spline ?? Entity.GetComponent<Spline>();
            _renderer = Entity.GetComponent<MeshRenderer>();
            Generate();
            MessageDispatcher.AddListener(EngineMsg.SplineChanged, OnSplineChanged);
            MessageDispatcher.AddListener(EngineMsg.TerrainHeightsChanged, OnTerrainHeightsChanged);
        }

        public override void Destroy()
        {
            MessageDispatcher.RemoveListener(EngineMsg.SplineChanged, OnSplineChanged);
            MessageDispatcher.RemoveListener(EngineMsg.TerrainHeightsChanged, OnTerrainHeightsChanged);
            if (_generatedMesh != null)
            {
                if (_renderer != null && _renderer.Mesh == _generatedMesh)
                    _renderer.Mesh = null;

                // Deferred: a draw enqueued earlier this frame (WaterBody.Draw) and frames still in flight
                // reference the mesh. Disposing it here crashed the editor when a lake was deleted.
                Engine.Device.DeferDispose(_generatedMesh);
                _generatedMesh = null;
            }
        }

        private void OnSplineChanged(Message msg)
        {
            if (msg.Data is not Spline spline) return;
            if (spline != Spline && !IsHoleSpline(spline) && !MayJoin(spline)) return;
            Generate();
        }

        // Another slab's spline changed: an end of this one may lie on it (JoinSlabs)
        private bool MayJoin(Spline other)
        {
            if (!JoinSlabs || Spline == null || Spline.Closed || Spline.Points.Count < 2 || Height <= 0.001f) return false;
            if (other.Closed || other.Entity?.GetComponent<RuntimeMesh>() is not { } mesh || mesh == this) return false;
            if (!other.TryGetWorldBoundsXZ(mesh.Width + 2f, out var min, out var max)) return false;
            var m = Transform?.WorldMatrix ?? Matrix4x4.Identity;
            foreach (var p in new[] { Spline.Points[0], Spline.Points[^1] })
            {
                var w = Vector3.Transform(p, m);
                if (w.X >= min.X && w.X <= max.X && w.Z >= min.Y && w.Z <= max.Y) return true;
            }
            return false;
        }

        /// <summary>Another open slab, sampled in world space, to seat an end on (JoinSlabs).</summary>
        private sealed class SlabSurface
        {
            public Vector3[] Centre, Right;
            public float[] Left, RightHalf, Top;

            public static SlabSurface Of(RuntimeMesh mesh)
            {
                var spline = mesh.Entity?.GetComponent<Spline>();
                if (spline == null || spline.Closed || spline.Points.Count < 2 || mesh.Height <= 0.001f) return null;
                var strip = SplineStrip.Sample(spline, mesh.Smoothness, mesh.Width);
                mesh.ApplyHeightMode(strip.Points);
                strip.RecomputeArcLengths();
                var m = mesh.Transform?.WorldMatrix ?? Matrix4x4.Identity;
                int n = strip.Count;
                var s = new SlabSurface { Centre = new Vector3[n], Right = new Vector3[n], Left = new float[n], RightHalf = new float[n], Top = new float[n] };
                float total = strip.ArcLengths[n - 1];
                for (int i = 0; i < n; i++)
                {
                    s.Centre[i] = Vector3.Transform(strip.Points[i], m);
                    var r = Vector3.TransformNormal(strip.Rights[i], m);
                    s.Right[i] = Vector3.Normalize(new Vector3(r.X, 0f, r.Z));
                    s.Left[i] = strip.LeftHalfWidths[i];
                    s.RightHalf[i] = strip.RightHalfWidths[i];
                    s.Top[i] = s.Centre[i].Y + mesh.SlabHeightAt(strip.ArcLengths[i], total);
                }
                return s;
            }

            /// <summary>Whether a world point lies on the slab, more than <paramref name="margin"/> inside its edges
            /// (negative: beyond them), and the slab's top there.</summary>
            public bool On(Vector3 p, float margin, out float top)
            {
                top = 0f;
                int best = -1; float bd = float.MaxValue;
                for (int i = 0; i < Centre.Length; i++)
                {
                    float dx = p.X - Centre[i].X, dz = p.Z - Centre[i].Z, d = dx * dx + dz * dz;
                    if (d < bd) { bd = d; best = i; }
                }
                if (best < 0) return false;
                var c = Centre[best]; var r = Right[best];
                float lateral = (p.X - c.X) * r.X + (p.Z - c.Z) * r.Z;
                float along = MathF.Abs((p.X - c.X) * r.Z - (p.Z - c.Z) * r.X);
                // beyond the slab's own ends
                float spacing = best + 1 < Centre.Length ? Vector2.Distance(new Vector2(c.X, c.Z), new Vector2(Centre[best + 1].X, Centre[best + 1].Z))
                                                         : Vector2.Distance(new Vector2(c.X, c.Z), new Vector2(Centre[best - 1].X, Centre[best - 1].Z));
                if (along > spacing * 0.75f + 0.05f) return false;
                if (lateral < -Left[best] + margin || lateral > RightHalf[best] - margin) return false;
                top = Top[best];
                return true;
            }
        }

        /// <summary>The other open slabs an end of this one may lie on.</summary>
        private List<SlabSurface> SlabsAt(Vector3 a, Vector3 b)
        {
            var list = new List<SlabSurface>();
            foreach (var other in ComponentCache<RuntimeMesh>.All)
            {
                if (other == this || other.Entity == null || !other.Enabled || other.Height <= 0.001f) continue;
                var spline = other.Entity.GetComponent<Spline>();
                if (spline == null || spline.Closed || spline.Points.Count < 2) continue;
                if (!spline.TryGetWorldBoundsXZ(other.Width + 1f, out var min, out var max)) continue;
                bool near = false;
                foreach (var p in new[] { a, b })
                    near |= p.X >= min.X && p.X <= max.X && p.Z >= min.Y && p.Z <= max.Y;
                if (near && SlabSurface.Of(other) is { } s) list.Add(s);
            }
            return list;
        }

        // A child's closed spline cut out of this closed mesh (RuntimeMeshHole)
        private bool IsHoleSpline(Spline spline)
            => Spline is { Closed: true } && spline.Entity?.Transform?.Parent?.Entity == Entity
               && spline.Entity.GetComponent<RuntimeMeshHole>() is { Gone: false };

        // The holes the last closed build cut, so a hole waking after it knows whether it is in
        private readonly HashSet<RuntimeMeshHole> _cut = new();

        internal bool Cuts(RuntimeMeshHole hole) => _cut.Contains(hole);

        // Surface mode samples the CPU HeightField once; it can be stale at load (cached bake that no longer
        // matches the scene's stamps) until the GPU bake is read back, so rebuild whenever it is replaced.
        private void OnTerrainHeightsChanged(Message msg)
        {
            // Surface mode reads the heights; a closed mesh's Foundation reaches down to them
            if (HeightMode != RuntimeMeshHeightMode.Surface && !(Foundation && Spline is { Closed: true })) return;

            // Heights changed somewhere else on the terrain: the mesh still fits
            if (msg.Data is TerrainHeightsChange { All: false } change && Spline != null
                && Spline.TryGetWorldBoundsXZ(Width, out var min, out var max) && !change.Overlaps(min, max))
                return;

            Generate();
        }

        public override void OnMemberChanged()
        {
            Generate();
        }


        /// <summary>
        /// Regenerate the mesh from the current spline state.
        /// The previous mesh is released through the device's deferred disposal, once the
        /// frames still in flight have finished with it.
        /// </summary>
        public void Generate()
        {
            // A MeshRenderer is optional: components that draw the mesh themselves (WaterBody) read GeneratedMesh
            if (Spline == null) return;
            if (Spline.Points.Count < 2) return;
            using var _ = _generateMarker.Auto();

            // Frames in flight (and draws enqueued earlier this frame, WaterBody.Draw) still reference the current
            // mesh. A spline drag regenerates every frame, so "two generations ago" is only two frames old — fewer
            // than the frames in flight; disposing it directly removed the device while dragging a river point.
            Engine.Device.DeferDispose(_generatedMesh);

            _generatedMesh = Spline.Closed
                ? GenerateClosed()
                : GenerateOpen();

            if (_generatedMesh != null && _renderer != null)
                _renderer.Mesh = _generatedMesh;
        }

        /// <summary>The current mesh (null until a spline with at least two points exists).</summary>
        [System.ComponentModel.Browsable(false)]
        public Mesh GeneratedMesh => _generatedMesh;

        // ═══════════════════════════════════════
        // ── Open Spline: Strip Along Curve ──
        // ═══════════════════════════════════════

        private Mesh GenerateOpen()
        {
            // Cross-sections along the spline (Smoothness per span), narrowed on the inside of tight bends
            var strip = SplineStrip.Sample(Spline, Smoothness, Width);
            int samples = strip.Count;
            var points = strip.Points;
            var tangents = strip.Tangents;
            var halfWidths = strip.HalfWidths;   // Width / 2, scaled by the spline's per-point width
            var rights = strip.Rights;

            // Apply height mode
            ApplyHeightMode(points);

            // Center-line arc length for UV mapping
            // Using center-line for both edges avoids shearing on curves.
            strip.RecomputeArcLengths();
            var arcLengths = strip.ArcLengths;

            // The other slabs an end may lie on (JoinSlabs), and the half-widths flared out to round a joined end's corners
            bool joining = JoinSlabs && Height > 0.001f && !EnableCurbs && samples > 3;
            var joinToWorld = Transform?.WorldMatrix ?? Matrix4x4.Identity;
            var slabs = joining ? SlabsAt(Vector3.Transform(points[0], joinToWorld), Vector3.Transform(points[samples - 1], joinToWorld))
                                : new List<SlabSurface>();
            var leftHW = (float[])strip.LeftHalfWidths.Clone();
            var rightHW = (float[])strip.RightHalfWidths.Clone();
            if (slabs.Count > 0 && JoinRadius > 0.05f)
            {
                Flare(0, +1);
                Flare(samples - 1, -1);

                // Each edge on its own: from where that edge leaves the other slab, its half-width grows towards the end in
                // a quarter circle of JoinRadius, so it sweeps round into the other street's edge. (Grown round where the
                // centre line leaves it, the edge on the slanted side of a fork ran on along the other street for metres
                // and the cut went in that far: Lower Street ended 10 m short of the main street, 2026-12-02)
                void Flare(int end, int step)
                {
                    var c0 = Vector3.Transform(points[end], joinToWorld);
                    SlabSurface on = null;
                    foreach (var s in slabs) if (s.On(c0, 0.05f, out _)) { on = s; break; }
                    if (on == null) return;
                    float r = JoinRadius;
                    Side(-1, strip.LeftHalfWidths, leftHW);
                    Side(+1, strip.RightHalfWidths, rightHW);

                    void Side(int sign, float[] hw0, float[] hw)
                    {
                        Vector3 Edge(int i) => Vector3.Transform(points[i] + rights[i] * (sign * hw0[i]), joinToWorld);
                        // the arc at which the unflared edge leaves the other slab; at the end itself when it never lies on
                        // it there (it meets the other street beyond the end)
                        float sEdge = arcLengths[end];
                        if (on.On(Edge(end), 0f, out _))
                        {
                            int k = end;
                            while (k + step >= 0 && k + step < samples && on.On(Edge(k + step), 0f, out _)) k += step;
                            int kOff = k + step;
                            if (kOff < 0 || kOff >= samples) return;
                            Vector3 a = Edge(k), b = Edge(kOff);
                            float fa = 0f, fb = 1f;
                            for (int it = 0; it < 14; it++)
                            {
                                float fm = (fa + fb) * 0.5f;
                                if (on.On(Vector3.Lerp(a, b, fm), 0f, out _)) fa = fm; else fb = fm;
                            }
                            sEdge = arcLengths[k] + (arcLengths[kOff] - arcLengths[k]) * fa;
                        }
                        for (int i = 0; i < samples; i++)
                        {
                            float d = step > 0 ? arcLengths[i] - sEdge : sEdge - arcLengths[i];
                            if (d >= r) continue;
                            float x = r - MathF.Max(d, 0f);
                            float grow = r - MathF.Sqrt(MathF.Max(0f, r * r - x * x));
                            hw[i] = MathF.Max(hw[i], hw0[i] + grow);
                        }
                    }
                }
            }

            // Compute per-edge positions
            var leftPositions = new Vector3[samples];
            var rightPositions = new Vector3[samples];

            for (int i = 0; i < samples; i++)
            {
                leftPositions[i] = points[i] - rights[i] * leftHW[i];
                rightPositions[i] = points[i] + rights[i] * rightHW[i];
            }

            // ── Per-sample slab height (Height, tapered by Start/EndRamp) ──
            bool extruded = Height > 0.001f;
            float totalArc = arcLengths[samples - 1];
            var heights = new float[samples];
            for (int i = 0; i < samples; i++)
                heights[i] = extruded ? SlabHeightAt(arcLengths[i], totalArc) : 0f;

            // ── Ends on another slab (JoinSlabs): cut at its edge, seated on its surface ──
            bool joinedStart = false, joinedEnd = false;
            SlabSurface onStart = null, onEnd = null;                // the slab each joined end is seated on
            var baseL = (float[])strip.LeftHalfWidths.Clone();       // the half-widths before the corners were rounded
            var baseR = (float[])strip.RightHalfWidths.Clone();
            if (joining)
            {
                int first = 0, last = samples - 1;
                var toWorld = joinToWorld;
                Matrix4x4.Invert(toWorld, out var toLocal);
                if (slabs.Count > 0)
                {
                    joinedStart = Join(0, +1, ref first, ref onStart);
                    joinedEnd = Join(samples - 1, -1, ref last, ref onEnd);
                }
                if (joinedStart || joinedEnd)
                {
                    // the samples beyond a cut go; a joined end keeps its full height (no ramp)
                    int n = last - first + 1;
                    leftPositions = leftPositions[first..(last + 1)];
                    rightPositions = rightPositions[first..(last + 1)];
                    tangents = tangents[first..(last + 1)];
                    rights = rights[first..(last + 1)];
                    halfWidths = halfWidths[first..(last + 1)];
                    leftHW = leftHW[first..(last + 1)];
                    rightHW = rightHW[first..(last + 1)];
                    baseL = baseL[first..(last + 1)];
                    baseR = baseR[first..(last + 1)];
                    var centre = new Vector3[n];
                    for (int i = 0; i < n; i++) centre[i] = (leftPositions[i] + rightPositions[i]) * 0.5f;
                    arcLengths = new float[n];
                    for (int i = 1; i < n; i++) arcLengths[i] = arcLengths[i - 1] + Vector3.Distance(centre[i], centre[i - 1]);
                    var cutHeights = heights[first..(last + 1)];
                    samples = n;
                    totalArc = arcLengths[n - 1];
                    for (int i = 0; i < n; i++)
                    {
                        float f = 1f, s = arcLengths[i];
                        if (StartRamp > 0.001f && !joinedStart) f = Math.Min(f, Smooth(s / StartRamp));
                        if (EndRamp > 0.001f && !joinedEnd) f = Math.Min(f, Smooth((totalArc - s) / EndRamp));
                        float h = RampTipHeight + (Height - RampTipHeight) * f;
                        // a seated end sample keeps the height its corners were seated with
                        if ((i == 0 && joinedStart) || (i == n - 1 && joinedEnd)) h = Height;
                        cutHeights[i] = h;
                    }
                    heights = cutHeights;
                }

                // Walks in from an end while an edge of the strip lies on another slab; the last sample with an edge on
                // it becomes the end, its corners moved onto that slab's edge and seated on its surface
                bool Join(int end, int step, ref int keep, ref SlabSurface seatedOn)
                {
                    var c0 = Vector3.Transform(points[end], toWorld);
                    SlabSurface on = null;
                    foreach (var s in slabs) if (s.On(c0, 0.05f, out _)) { on = s; break; }
                    if (on == null) return false;
                    seatedOn = on;
                    // For each corner the last sample in from the end where it lies on the other slab (-1: none there, a
                    // side street leaving at a slant: that corner's edge only meets the other slab beyond the end)
                    int LastOn(Vector3[] edge)
                    {
                        int last = -1;
                        for (int i = end; i >= 0 && i < samples; i += step)
                        {
                            if (on.On(Vector3.Transform(edge[i], toWorld), 0f, out _)) last = i;
                            else if (last >= 0 || Math.Abs(i - end) > samples / 2) break;
                        }
                        return last;
                    }
                    int lastL = LastOn(leftPositions), lastR = LastOn(rightPositions);
                    if (lastL < 0 && lastR < 0) return false;
                    // the new end: the innermost sample with a corner on the other slab
                    int k = step > 0 ? Math.Max(lastL, lastR) : Math.Min(lastL < 0 ? int.MaxValue : lastL, lastR < 0 ? int.MaxValue : lastR);
                    if (k + step < 0 || k + step >= samples || Math.Abs(k - (samples - 1 - end)) < 2) return false;   // all on it
                    // A corner where its own edge meets the other slab's edge: between its last sample on it and the next,
                    // or out beyond the end along the edge's own line when no sample of it is on it
                    Vector3 Corner(Vector3[] edge, int lastOn)
                    {
                        Vector3 a, b;                                // a on the slab, b off it
                        if (lastOn >= 0) { a = Vector3.Transform(edge[lastOn], toWorld); b = Vector3.Transform(edge[lastOn + step], toWorld); }
                        else
                        {
                            var e0 = Vector3.Transform(edge[end], toWorld);
                            var dir = e0 - Vector3.Transform(edge[end + step], toWorld);
                            dir.Y = 0f;
                            dir = dir.LengthSquared() > 1e-8f ? Vector3.Normalize(dir) : Vector3.UnitX;
                            b = e0; a = e0;
                            bool found = false;
                            for (float t = 0.25f; t <= 12f; t += 0.25f)
                            {
                                var p = e0 + dir * t;
                                if (on.On(p, 0f, out _)) { a = p; found = true; break; }
                                b = p;
                            }
                            if (!found) return edge[k];
                        }
                        for (int it = 0; it < 16; it++)
                        {
                            var mid = (a + b) * 0.5f;
                            if (on.On(mid, 0f, out _)) a = mid; else b = mid;
                        }
                        // seated: its top on the other slab's top there (read a hair beyond its edge, where it lies)
                        float top = a.Y + Height;
                        if (on.On(a, -0.25f, out float t2)) top = t2;
                        a.Y = top - Height;
                        return Vector3.Transform(a, toLocal);
                    }
                    var newL = Corner(leftPositions, lastL);
                    var newR = Corner(rightPositions, lastR);
                    leftPositions[k] = newL;
                    rightPositions[k] = newR;
                    keep = k;
                    return true;
                }
            }

            static float Smooth(float x)
            {
                x = Math.Clamp(x, 0f, 1f);
                return x * x * (3f - 2f * x);
            }

            // The texture along each edge: the centre line's arc, except at a seated end, whose corners moved along their
            // own edges onto the other slab: there each corner's own distance to the next sample, or the last strip's
            // paving is stretched on one side and squashed back over itself on the other (a smeared band, 2026-12-02)
            var uLeft = (float[])arcLengths.Clone();
            var uRight = (float[])arcLengths.Clone();
            if (joinedStart && samples > 1)
            {
                uLeft[0] = arcLengths[1] - Vector3.Distance(leftPositions[0], leftPositions[1]);
                uRight[0] = arcLengths[1] - Vector3.Distance(rightPositions[0], rightPositions[1]);
            }
            if (joinedEnd && samples > 1)
            {
                int e = samples - 1;
                uLeft[e] = arcLengths[e - 1] + Vector3.Distance(leftPositions[e], leftPositions[e - 1]);
                uRight[e] = arcLengths[e - 1] + Vector3.Distance(rightPositions[e], rightPositions[e - 1]);
            }

            var verts = new List<Vector3>();
            var norms = new List<Vector3>();
            var uvs = new List<Vector2>();
            var indices = new List<uint>();

            // ── Main surface (MeshPart 0), kerb rows and drain (slot 1) ──
            // Extruded: the slab top (the only visible upward face). Flat: the strip itself. Across the street it is cut
            // into lanes at stops measured from the left edge as a share of the width: kerb row, paving, drain, paving,
            // kerb row. Each lane is its own strip, so the drain's two halves shade as the slopes they are.
            var up = new Vector3[samples];
            for (int i = 0; i < samples; i++)
            {
                // Tilt the normal with the ramp slope so ramps shade correctly
                up[i] = Vector3.UnitY;
                if (extruded)
                {
                    int a = Math.Max(0, i - 1), b = Math.Min(samples - 1, i + 1);
                    float ds = arcLengths[b] - arcLengths[a];
                    if (ds > 1e-4f)
                    {
                        var fwd = Vector3.Normalize(new Vector3(tangents[i].X, 0, tangents[i].Z));
                        up[i] = Vector3.Normalize(Vector3.UnitY - fwd * ((heights[b] - heights[a]) / ds));
                    }
                }
            }

            // the lanes: each stop measured from the edge or the middle it belongs to (Anchor -1 left edge, 0 middle, +1 right
            // edge), so a kerb row keeps its width round a joined end's rounded corner while the paving between takes up
            // the flare
            float full = Width;
            float band = Math.Clamp(EdgeBand, 0f, full * 0.25f);
            float gw = Gutter == RuntimeMeshGutter.None ? 0f : Math.Clamp(GutterWidth, 0.05f, MathF.Max(0.05f, full - 2f * band - 0.5f));
            var stops = new List<(int Anchor, float Off, float Dip)>();
            var lane = new List<bool>();                             // lane i (between stop i and i + 1) in slot 1
            stops.Add((-1, 0f, 0f));
            if (band > 0.01f) { stops.Add((-1, band, 0f)); lane.Add(true); }
            if (gw > 0.01f)
            {
                var g = Gutter switch
                {
                    RuntimeMeshGutter.Left => new[] { (-1, band, 0f), (-1, band + gw * 0.5f, 1f), (-1, band + gw, 0f) },
                    RuntimeMeshGutter.Right => new[] { (1, band + gw, 0f), (1, band + gw * 0.5f, 1f), (1, band, 0f) },
                    _ => new[] { (0, -gw * 0.5f, 0f), (0, 0f, 1f), (0, gw * 0.5f, 0f) },
                };
                // the drain against a kerb row starts where the row ends: no paving lane between them
                bool against = Gutter == RuntimeMeshGutter.Left && band > 0.01f;
                if (!against) { stops.Add(g[0]); lane.Add(false); }
                stops.Add(g[1]); lane.Add(true);
                stops.Add(g[2]); lane.Add(true);
                if (Gutter == RuntimeMeshGutter.Right && band > 0.01f) { stops.Add((1, 0f, 0f)); lane.Add(true); }
            }
            if (!(Gutter == RuntimeMeshGutter.Right && band > 0.01f))
            {
                if (band > 0.01f) { stops.Add((1, band, 0f)); lane.Add(false); }
                stops.Add((1, 0f, 0f)); lane.Add(band > 0.01f);
            }
            // a stop's share of the way from the left edge to the right at a sample
            float At(int i, (int Anchor, float Off, float Dip) st)
            {
                float l = leftHW[i], r = rightHW[i], w = MathF.Max(l + r, 1e-3f);
                float x = st.Anchor < 0 ? -l + st.Off : st.Anchor > 0 ? r - st.Off : st.Off;
                return Math.Clamp((x + l) / w, 0f, 1f);
            }

            // A joined end follows the other street's edge stop by stop: each point of its last cross-section slides along the
            // street onto that edge and is seated on that street's top there. (Its corners alone were moved there; the
            // straight line between them left a dark slit where the other street's edge curved away from it and lay over
            // its kerb row where the edge curved in, 2026-12-02)
            Vector3 SeatOnEdge(Vector3 p, int i, SlabSurface on, float dir, float dipDepth)
            {
                var toW = joinToWorld;
                Matrix4x4.Invert(toW, out var toL);
                var t = Vector3.TransformNormal(new Vector3(tangents[i].X, 0f, tangents[i].Z), toW);
                t.Y = 0f;
                if (t.LengthSquared() < 1e-8f) return p;
                t = Vector3.Normalize(t) * dir;                          // outward: towards the other street
                var q = Vector3.Transform(p, toW);
                Vector3 a, b;                                            // a on the other slab, b off it
                if (on.On(q, 0f, out _))
                {
                    a = q; b = q;
                    for (float s = 0.1f; s <= 8f; s += 0.1f) { b = q - t * s; if (!on.On(b, 0f, out _)) break; a = b; }
                }
                else
                {
                    b = q; a = q;
                    bool found = false;
                    for (float s = 0.1f; s <= 8f; s += 0.1f) { a = q + t * s; if (on.On(a, 0f, out _)) { found = true; break; } b = a; }
                    if (!found) return p;
                }
                for (int it = 0; it < 14; it++)
                {
                    var mid = (a + b) * 0.5f;
                    if (on.On(mid, 0f, out _)) a = mid; else b = mid;
                }
                if (on.On(a, -0.25f, out float top)) a.Y = top - dipDepth;
                return Vector3.Transform(a, toL);
            }

            // Flat paving in a rounded corner: from the cross-section where the rounding begins, the paving is laid on as a
            // plane in the street's own direction there, so its rows run straight on into the flare instead of fanning
            // out along the swinging edges (the warped setts of 2026-12-02)
            int flareFromStart = -1, flareFromEnd = -1;
            if (joinedStart && JoinRadius > 0.05f)
                for (int i = 0; i < samples; i++)
                    if (leftHW[i] <= baseL[i] + 1e-3f && rightHW[i] <= baseR[i] + 1e-3f) { flareFromStart = i; break; }
            if (joinedEnd && JoinRadius > 0.05f)
                for (int i = samples - 1; i >= 0; i--)
                    if (leftHW[i] <= baseL[i] + 1e-3f && rightHW[i] <= baseR[i] + 1e-3f) { flareFromEnd = i; break; }
            bool Planar(int i, out int f) { f = flareFromStart >= 0 && i < flareFromStart ? flareFromStart : flareFromEnd >= 0 && i > flareFromEnd ? flareFromEnd : -1; return f >= 0; }
            Vector2 PlanarUV(Vector3 p, int f)
            {
                var o = (leftPositions[f] + rightPositions[f]) * 0.5f;
                var t = new Vector3(tangents[f].X, 0f, tangents[f].Z);
                t = t.LengthSquared() > 1e-8f ? Vector3.Normalize(t) : Vector3.UnitZ;
                var r = new Vector3(rights[f].X, 0f, rights[f].Z);
                var d = new Vector3(p.X - o.X, 0f, p.Z - o.Z);
                return new Vector2((arcLengths[f] + Vector3.Dot(d, t)) * UVScale, (Vector3.Dot(d, r) + leftHW[f]) * UVScale);
            }

            // Kerb rows and the drain: textured along their own length, in sections of 1.5 to 2.5 m that each take another
            // part of the texture, so a narrow lane does not repeat one thin slice of the paving texture every 2 m (the
            // regular rhythm along the kerbs and drains, 2026-12-02). The drain's two halves share their sections.
            uint seed = (uint)(Entity?.UID ?? 0UL) * 2654435761u;
            static float Hash01(uint h)
            {
                h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
                return (h & 0xFFFFFF) / 16777216f;
            }

            var edgeIdx = new List<uint>();                          // kerb rows and drain: appended as slot 1 below
            for (int l = 0; l + 1 < stops.Count; l++)
            {
                float dip0 = stops[l].Dip, dip1 = stops[l + 1].Dip;
                var P0 = new Vector3[samples]; var P1 = new Vector3[samples]; var N = new Vector3[samples];
                for (int i = 0; i < samples; i++)
                {
                    var lift = Vector3.UnitY * heights[i];
                    float depth = extruded ? GutterDepth * Math.Clamp(heights[i] / MathF.Max(Height, 1e-3f), 0f, 1f) : GutterDepth;
                    float t0 = At(i, stops[l]), t1 = MathF.Max(t0, At(i, stops[l + 1]));
                    var p0 = Vector3.Lerp(leftPositions[i], rightPositions[i], t0) + lift - Vector3.UnitY * depth * dip0;
                    var p1 = Vector3.Lerp(leftPositions[i], rightPositions[i], t1) + lift - Vector3.UnitY * depth * dip1;
                    if (i == 0 && joinedStart && onStart != null)
                    { p0 = SeatOnEdge(p0, i, onStart, -1f, depth * dip0); p1 = SeatOnEdge(p1, i, onStart, -1f, depth * dip1); }
                    if (i == samples - 1 && joinedEnd && onEnd != null)
                    { p0 = SeatOnEdge(p0, i, onEnd, 1f, depth * dip0); p1 = SeatOnEdge(p1, i, onEnd, 1f, depth * dip1); }
                    // a drain half's own slope across the street
                    var n = up[i];
                    if (dip0 != dip1)
                    {
                        float across = MathF.Max(Vector3.Distance(new Vector3(p0.X, 0, p0.Z), new Vector3(p1.X, 0, p1.Z)), 1e-3f);
                        n = Vector3.Normalize(n + rights[i] * ((dip1 - dip0) * depth / across));
                    }
                    P0[i] = p0; P1[i] = p1; N[i] = n;
                }

                if (!lane[l])
                {
                    // paving: 2 verts a sample; along each edge's own run, across metres from the left edge, so the paving
                    // runs on unbroken from lane to lane; flat in a rounded corner
                    uint baseVert = (uint)verts.Count;
                    for (int i = 0; i < samples; i++)
                    {
                        verts.Add(P0[i]); verts.Add(P1[i]);
                        norms.Add(N[i]); norms.Add(N[i]);
                        if (Planar(i, out int f)) { uvs.Add(PlanarUV(P0[i], f)); uvs.Add(PlanarUV(P1[i], f)); continue; }
                        float t0 = At(i, stops[l]), t1 = MathF.Max(t0, At(i, stops[l + 1]));
                        float u0 = uLeft[i] + (uRight[i] - uLeft[i]) * t0, u1 = uLeft[i] + (uRight[i] - uLeft[i]) * t1;
                        float wReal = Vector3.Distance(leftPositions[i], rightPositions[i]);
                        uvs.Add(new Vector2(u0 * UVScale, t0 * wReal * UVScale));
                        uvs.Add(new Vector2(u1 * UVScale, t1 * wReal * UVScale));
                    }
                    for (int i = 0; i < samples - 1; i++)
                    {
                        uint bl = baseVert + (uint)(i * 2), br = bl + 1, tl = baseVert + (uint)((i + 1) * 2), tr = tl + 1;
                        indices.Add(bl); indices.Add(br); indices.Add(tl);
                        indices.Add(br); indices.Add(tr); indices.Add(tl);
                    }
                    continue;
                }

                // a kerb row or a drain half: its own run along its middle, 4 verts a quad so each section keeps its own
                // offsets; which row it is (left kerb, right kerb, the drain) picks its sections' offsets
                bool drain = dip0 != dip1;
                uint group = drain ? 3u : (stops[l].Anchor < 0 ? 1u : 2u);
                float acrossBase = drain && dip0 > dip1 ? 0f : 0f;
                var run = new float[samples];
                for (int i = 1; i < samples; i++)
                {
                    var m0 = (P0[i - 1] + P1[i - 1]) * 0.5f; var m1 = (P0[i] + P1[i]) * 0.5f;
                    run[i] = run[i - 1] + Vector2.Distance(new Vector2(m0.X, m0.Z), new Vector2(m1.X, m1.Z));
                }
                // the drain's second half continues across from the first: its across coordinate starts at the first half's width
                for (int i = 0; i < samples - 1; i++)
                {
                    float mid = (run[i] + run[i + 1]) * 0.5f;
                    // sections of 1.5-2.5 m: the section a point falls in, from a walk of drawn lengths
                    int section = (int)MathF.Floor(mid / 2f);
                    float jitter = Hash01(seed ^ (group * 0x9E3779B9u) ^ (uint)section * 0x85EBCA6Bu);
                    if (mid - section * 2f < (jitter - 0.5f) * 1f) section--;   // shift each boundary by up to half a metre
                    uint h = seed ^ (group * 0x9E3779B9u) ^ ((uint)section * 0xC2B2AE35u);
                    float uOff = Hash01(h), vOff = Hash01(h ^ 0x27D4EB2Fu);
                    uint q = (uint)verts.Count;
                    for (int k = 0; k < 2; k++)
                    {
                        int j = i + k;
                        float w = Vector2.Distance(new Vector2(P0[j].X, P0[j].Z), new Vector2(P1[j].X, P1[j].Z));
                        float a0 = drain && dip0 > dip1 ? w : 0f;           // a drain's second half: across from its middle on
                        verts.Add(P0[j]); verts.Add(P1[j]);
                        norms.Add(N[j]); norms.Add(N[j]);
                        uvs.Add(new Vector2(run[j] * UVScale + uOff, vOff + (acrossBase + a0) * UVScale));
                        uvs.Add(new Vector2(run[j] * UVScale + uOff, vOff + (acrossBase + a0 + w) * UVScale));
                    }
                    edgeIdx.Add(q); edgeIdx.Add(q + 1); edgeIdx.Add(q + 2);
                    edgeIdx.Add(q + 1); edgeIdx.Add(q + 3); edgeIdx.Add(q + 2);
                }
            }

            int surfaceIndexCount = indices.Count;

            // ── Side walls + end caps (if Height > 0) ──
            if (extruded)
            {
                int wallBase = verts.Count;
                for (int i = 0; i < samples; i++)
                {
                    var right = rights[i];
                    var lift = Vector3.UnitY * heights[i];

                    // Left wall: faces outward (-right)
                    float wl = uLeft[i] * UVScale, wr = uRight[i] * UVScale;
                    verts.Add(leftPositions[i]); norms.Add(-right); uvs.Add(new Vector2(wl, 0));
                    verts.Add(leftPositions[i] + lift); norms.Add(-right); uvs.Add(new Vector2(wl, heights[i] * UVScale));

                    // Right wall: faces outward (+right)
                    verts.Add(rightPositions[i]); norms.Add(right); uvs.Add(new Vector2(wr, 0));
                    verts.Add(rightPositions[i] + lift); norms.Add(right); uvs.Add(new Vector2(wr, heights[i] * UVScale));
                }

                // Left wall tris
                for (int i = 0; i < samples - 1; i++)
                {
                    uint lt0 = (uint)(wallBase + i * 4 + 0);
                    uint lb0 = (uint)(wallBase + i * 4 + 1);
                    uint lt1 = (uint)(wallBase + (i + 1) * 4 + 0);
                    uint lb1 = (uint)(wallBase + (i + 1) * 4 + 1);
                    indices.Add(lt0); indices.Add(lb0); indices.Add(lt1);
                    indices.Add(lt1); indices.Add(lb0); indices.Add(lb1);
                }

                // Right wall tris
                for (int i = 0; i < samples - 1; i++)
                {
                    uint rt0 = (uint)(wallBase + i * 4 + 2);
                    uint rb0 = (uint)(wallBase + i * 4 + 3);
                    uint rt1 = (uint)(wallBase + (i + 1) * 4 + 2);
                    uint rb1 = (uint)(wallBase + (i + 1) * 4 + 3);
                    indices.Add(rt0); indices.Add(rt1); indices.Add(rb0);
                    indices.Add(rb0); indices.Add(rt1); indices.Add(rb1);
                }

                // End caps close the slab at both ends (with a ramp they shrink to a sliver); none where an end is seated
                // on another slab (JoinSlabs): it stands against that slab's side
                if (!joinedStart) AddEndCap(0, -1f);
                if (!joinedEnd) AddEndCap(samples - 1, 1f);

                void AddEndCap(int i, float dir)
                {
                    var fwd = Vector3.Normalize(new Vector3(tangents[i].X, 0, tangents[i].Z)) * dir;
                    var lift = Vector3.UnitY * heights[i];
                    uint c = (uint)verts.Count;
                    verts.Add(leftPositions[i]); verts.Add(rightPositions[i]);
                    verts.Add(leftPositions[i] + lift); verts.Add(rightPositions[i] + lift);
                    for (int k = 0; k < 4; k++) norms.Add(fwd);
                    uvs.Add(new Vector2(0, 0)); uvs.Add(new Vector2(Width * UVScale, 0));
                    uvs.Add(new Vector2(0, heights[i] * UVScale)); uvs.Add(new Vector2(Width * UVScale, heights[i] * UVScale));
                    // Front faces have cross(v1-v0, v2-v0) along the normal (same as the surface strip)
                    var n = Vector3.Cross(verts[(int)c + 1] - verts[(int)c], verts[(int)c + 2] - verts[(int)c]);
                    if (Vector3.Dot(n, fwd) > 0)
                    {
                        indices.Add(c); indices.Add(c + 1); indices.Add(c + 2);
                        indices.Add(c + 1); indices.Add(c + 3); indices.Add(c + 2);
                    }
                    else
                    {
                        indices.Add(c); indices.Add(c + 2); indices.Add(c + 1);
                        indices.Add(c + 1); indices.Add(c + 2); indices.Add(c + 3);
                    }
                }
            }

            // Build surface MeshPart (slot 0)
            var parts = new List<MeshPart>();
            parts.Add(new MeshPart
            {
                Name = "Surface",
                NumIndices = surfaceIndexCount,
                MaterialSlot = 0
            });

            if (indices.Count > surfaceIndexCount)
            {
                parts.Add(new MeshPart
                {
                    Name = "Walls",
                    BaseIndex = surfaceIndexCount,
                    NumIndices = indices.Count - surfaceIndexCount,
                    MaterialSlot = 0
                });
            }

            // ── Kerb rows and drain (slot 1, the curb material) ──
            if (edgeIdx.Count > 0)
            {
                int edgeStart = indices.Count;
                indices.AddRange(edgeIdx);
                parts.Add(new MeshPart
                {
                    Name = "Edges",
                    BaseIndex = edgeStart,
                    NumIndices = edgeIdx.Count,
                    MaterialSlot = 1
                });
            }

            // ── Curbs (separate MeshPart, slot 1) ──
            int curbStartIndex = indices.Count;
            if (EnableCurbs)
                GenerateCurbs(strip, verts, norms, uvs, indices);

            if (indices.Count > curbStartIndex)
            {
                parts.Add(new MeshPart
                {
                    Name = "Curbs",
                    BaseIndex = curbStartIndex,
                    NumIndices = indices.Count - curbStartIndex,
                    MaterialSlot = 1
                });
            }

            return BuildMesh(verts, norms, uvs, indices, parts);
        }

        /// <summary>
        /// Generate curb geometry along both sides of the strip.
        /// Each curb is an L-shaped profile: inner wall, top ledge, outer wall.
        /// Curbs sit at surface level and extend upward.
        /// </summary>
        private void GenerateCurbs(SplineStrip strip,
            List<Vector3> verts, List<Vector3> norms, List<Vector2> uvs, List<uint> indices)
        {
            int samples = strip.Count;
            var rights = strip.Rights;
            var arcLengths = strip.ArcLengths;

            // For each side (left=-1, right=+1)
            for (int side = -1; side <= 1; side += 2)
            {
                int curbBase = verts.Count;
                float s = side;
                var outward = Vector3.Zero; // will be set per-sample

                for (int i = 0; i < samples; i++)
                {
                    var right = rights[i];
                    outward = right * s; // direction away from road center

                    var innerBot = side > 0 ? strip.Right(i) : strip.Left(i);
                    var innerTop = innerBot + Vector3.UnitY * CurbHeight;
                    var outerTop = innerTop + right * (CurbWidth * s);
                    var outerBot = innerBot + right * (CurbWidth * s);

                    float u = arcLengths[i] * UVScale;
                    // the walls' v by their height times UVScale, as the closed outline's curbs and foundation
                    float vBot = innerBot.Y * UVScale, vTop = innerTop.Y * UVScale;

                    // 6 verts per sample — duplicated at hard edges for flat shading
                    // Inner wall (0, 1)
                    verts.Add(innerBot); norms.Add(-outward); uvs.Add(new Vector2(u, vBot));
                    verts.Add(innerTop); norms.Add(-outward); uvs.Add(new Vector2(u, vTop));
                    // Top ledge (2, 3) — duplicates innerTop and outerTop with +Y normal
                    verts.Add(innerTop); norms.Add(Vector3.UnitY); uvs.Add(new Vector2(u, 0));
                    verts.Add(outerTop); norms.Add(Vector3.UnitY); uvs.Add(new Vector2(u, CurbWidth * UVScale));
                    // Outer wall (4, 5)
                    verts.Add(outerTop); norms.Add(outward); uvs.Add(new Vector2(u, vTop));
                    verts.Add(outerBot); norms.Add(outward); uvs.Add(new Vector2(u, vBot));
                }

                // Triangulate — 6 verts per sample
                for (int i = 0; i < samples - 1; i++)
                {
                    uint c0 = (uint)(curbBase + i * 6);
                    uint c1 = (uint)(curbBase + (i + 1) * 6);

                    if (side > 0)
                    {
                        // Right curb — inner wall
                        indices.Add(c0 + 0); indices.Add(c0 + 1); indices.Add(c1 + 0);
                        indices.Add(c1 + 0); indices.Add(c0 + 1); indices.Add(c1 + 1);
                        // Top ledge
                        indices.Add(c0 + 2); indices.Add(c0 + 3); indices.Add(c1 + 2);
                        indices.Add(c1 + 2); indices.Add(c0 + 3); indices.Add(c1 + 3);
                        // Outer wall
                        indices.Add(c0 + 4); indices.Add(c0 + 5); indices.Add(c1 + 4);
                        indices.Add(c1 + 4); indices.Add(c0 + 5); indices.Add(c1 + 5);
                    }
                    else
                    {
                        // Left curb
                        indices.Add(c0 + 0); indices.Add(c1 + 0); indices.Add(c0 + 1);
                        indices.Add(c1 + 0); indices.Add(c1 + 1); indices.Add(c0 + 1);

                        indices.Add(c0 + 2); indices.Add(c1 + 2); indices.Add(c0 + 3);
                        indices.Add(c1 + 2); indices.Add(c1 + 3); indices.Add(c0 + 3);

                        indices.Add(c0 + 4); indices.Add(c1 + 4); indices.Add(c0 + 5);
                        indices.Add(c1 + 4); indices.Add(c1 + 5); indices.Add(c0 + 5);
                    }
                }
            }
        }

        /// <summary>Lowest slab height at a ramped end: just above the ground so the tip doesn't z-fight it.</summary>
        private const float RampTipHeight = 0.01f;

        /// <summary>Slab height at arc length s: Height, eased down to RampTipHeight within Start/EndRamp of the ends.</summary>
        private float SlabHeightAt(float s, float totalArc)
        {
            float f = 1f;
            if (StartRamp > 0.001f) f = Math.Min(f, SmoothStep(s / StartRamp));
            if (EndRamp > 0.001f) f = Math.Min(f, SmoothStep((totalArc - s) / EndRamp));
            return RampTipHeight + (Height - RampTipHeight) * f;

            static float SmoothStep(float x)
            {
                x = Math.Clamp(x, 0f, 1f);
                return x * x * (3f - 2f * x);
            }
        }

        // ═══════════════════════════════════════════
        // ── Closed Spline: Polygon Fill ──
        // ═══════════════════════════════════════════

        private Mesh GenerateClosed()
        {
            _cut.Clear();

            // Sample the closed spline into a polygon
            int samples = Spline.SpanCount * Smoothness;
            if (samples < 3) samples = 3;

            var polygon2D = new List<Vector2>();
            var heights = new List<float>(samples);

            for (int i = 0; i < samples; i++)
            {
                float t = (float)i / samples; // don't include endpoint (closed = wraps)
                var p = Spline.GetPoint(t);
                polygon2D.Add(new Vector2(p.X, p.Z));
                heights.Add(p.Y);
            }

            // Ensure CCW winding
            if (GetSignedArea(polygon2D) > 0)
            {
                polygon2D.Reverse();
                heights.Reverse();
            }

            // Grow / shrink the outline along the averaged outward normal of its two edges
            if (MathF.Abs(Expand) > 0.001f)
            {
                int count = polygon2D.Count;
                var grown = new List<Vector2>(count);
                for (int i = 0; i < count; i++)
                {
                    var e0 = polygon2D[i] - polygon2D[(i - 1 + count) % count];
                    var e1 = polygon2D[(i + 1) % count] - polygon2D[i];

                    // CCW polygon: outward = (dz, -dx), same as the curbs below
                    var normal = new Vector2(e0.Y, -e0.X) + new Vector2(e1.Y, -e1.X);
                    grown.Add(normal.LengthSquared() > 1e-10f
                        ? polygon2D[i] + Vector2.Normalize(normal) * Expand
                        : polygon2D[i]);
                }
                polygon2D = grown;
            }

            // Rings: the outline, then each hole cut by a child's RuntimeMeshHole. A hole winds the other way round, so
            // every ring has the surface on its left: the walls' and curbs' (dz, -dx) faces out of the surface on each.
            var rings = new List<(int Start, int Count)> { (0, polygon2D.Count) };
            foreach (var (points, ys, hole) in CollectHoles(polygon2D))
            {
                rings.Add((polygon2D.Count, points.Count));
                polygon2D.AddRange(points);
                heights.AddRange(ys);
                _cut.Add(hole);
            }

            // One polygon for the ear clipper: each hole joined to the outline by a bridge there and back
            List<int> triangles;
            if (rings.Count == 1)
                triangles = EarClipTriangulate(polygon2D);
            else
            {
                var merged = BridgeHoles(polygon2D, rings);
                triangles = EarClipTriangulate(merged.ConvertAll(i => polygon2D[i]), rotate: true);
                for (int i = 0; i < triangles.Count; i++) triangles[i] = merged[triangles[i]];
            }
            if (triangles == null || triangles.Count < 3) return null;

            int n = polygon2D.Count;
            var verts = new List<Vector3>();
            var norms = new List<Vector3>();
            var uvs = new List<Vector2>();
            var indices = new List<uint>();
            var parts = new List<MeshPart>();

            // Apply height mode to Y values
            var yValues = new float[n];
            if (HeightMode == RuntimeMeshHeightMode.Flat)
            {
                // all zero
            }
            else if (HeightMode == RuntimeMeshHeightMode.Surface)
            {
                var terrain = EntityManager.FindComponent<TerrainRenderer>() as IHeightProvider;
                var worldMatrix = Transform?.Matrix ?? Matrix4x4.Identity;
                for (int i = 0; i < n; i++)
                {
                    var worldPos = Vector3.Transform(
                        new Vector3(polygon2D[i].X, 0, polygon2D[i].Y), worldMatrix);
                    yValues[i] = terrain?.GetHeight(worldPos) ?? 0;
                    // Convert back to local Y
                    yValues[i] -= Transform?.Position.Y ?? 0;
                }
            }
            else // Spline
            {
                for (int i = 0; i < n; i++)
                    yValues[i] = heights[i];
            }

            if (Offset != 0f)
            {
                for (int i = 0; i < n; i++)
                    yValues[i] += Offset;
            }

            // ── Base surface ──
            // With extrusion this is the underside (faces -Y; the top face is emitted with the walls below).
            // Without extrusion it is the only face, so it must face +Y or the fill is invisible from above.
            bool flatOnly = Height <= 0.001f;
            for (int i = 0; i < n; i++)
            {
                verts.Add(new Vector3(polygon2D[i].X, yValues[i], polygon2D[i].Y));
                norms.Add(flatOnly ? Vector3.UnitY : -Vector3.UnitY);
                uvs.Add(polygon2D[i] * UVScale);
            }

            for (int i = 0; i < triangles.Count / 3; i++)
            {
                if (flatOnly)
                {
                    indices.Add((uint)triangles[i * 3 + 2]);
                    indices.Add((uint)triangles[i * 3 + 1]);
                    indices.Add((uint)triangles[i * 3 + 0]);
                }
                else
                {
                    indices.Add((uint)triangles[i * 3 + 0]);
                    indices.Add((uint)triangles[i * 3 + 1]);
                    indices.Add((uint)triangles[i * 3 + 2]);
                }
            }

            int surfaceIndexCount = indices.Count;

            // ── Walls (if Height > 0): round the outline and round every hole ──
            if (Height > 0.001f)
            {
                foreach (var (start, count) in rings)
                {
                    for (int k = 0; k < count; k++)
                    {
                        int i = start + k;
                        int next = start + (k + 1) % count;
                        var p0 = polygon2D[i];
                        var p1 = polygon2D[next];

                        var edge = new Vector2(p1.X - p0.X, p1.Y - p0.Y);
                        var normal = Vector3.Normalize(new Vector3(edge.Y, 0, -edge.X));

                        float edgeLen = edge.Length();
                        uint vi = (uint)verts.Count;

                        verts.Add(new Vector3(p0.X, yValues[i], p0.Y));
                        verts.Add(new Vector3(p1.X, yValues[next], p1.Y));
                        verts.Add(new Vector3(p0.X, yValues[i] + Height, p0.Y));
                        verts.Add(new Vector3(p1.X, yValues[next] + Height, p1.Y));

                        norms.Add(normal); norms.Add(normal); norms.Add(normal); norms.Add(normal);

                        float uLen = edgeLen * UVScale;
                        float vH = Height * UVScale;
                        uvs.Add(new Vector2(0, 0));
                        uvs.Add(new Vector2(uLen, 0));
                        uvs.Add(new Vector2(0, vH));
                        uvs.Add(new Vector2(uLen, vH));

                        indices.Add(vi + 0); indices.Add(vi + 2); indices.Add(vi + 1);
                        indices.Add(vi + 1); indices.Add(vi + 2); indices.Add(vi + 3);
                    }
                }

                // Top face
                int topBase = verts.Count;
                for (int i = 0; i < n; i++)
                {
                    verts.Add(new Vector3(polygon2D[i].X, yValues[i] + Height, polygon2D[i].Y));
                    norms.Add(Vector3.UnitY);
                    uvs.Add(polygon2D[i] * UVScale);
                }
                for (int i = 0; i < triangles.Count / 3; i++)
                {
                    indices.Add((uint)(topBase + triangles[i * 3 + 2]));
                    indices.Add((uint)(topBase + triangles[i * 3 + 1]));
                    indices.Add((uint)(topBase + triangles[i * 3 + 0]));
                }
            }

            parts.Add(new MeshPart
            {
                Name = "Surface",
                NumIndices = surfaceIndexCount,
                MaterialSlot = 0
            });

            if (indices.Count > surfaceIndexCount)
            {
                parts.Add(new MeshPart
                {
                    Name = "Walls",
                    BaseIndex = surfaceIndexCount,
                    NumIndices = indices.Count - surfaceIndexCount,
                    MaterialSlot = 0
                });
            }

            // Outward normals per vertex of every ring (average of the adjacent edge normals): out of the surface,
            // into the hole on a hole's ring
            var outwardAt = new Vector3[n];
            foreach (var (start, count) in rings)
                for (int k = 0; k < count; k++)
                {
                    int i = start + k;
                    var e0 = polygon2D[i] - polygon2D[start + (k - 1 + count) % count];
                    var e1 = polygon2D[start + (k + 1) % count] - polygon2D[i];
                    // Outward normal in XZ: for CCW polygon, outward = (dz, -dx)
                    var avg = new Vector2(e0.Y, -e0.X) + new Vector2(e1.Y, -e1.X);
                    avg = avg.LengthSquared() > 1e-12f ? Vector2.Normalize(avg) : Vector2.UnitX;
                    outwardAt[i] = new Vector3(avg.X, 0, avg.Y);
                }

            // Foundation: the ground under the edge (at the curb's outer face); where it falls further than ParapetDrop
            // below the base, the curb there is a parapet
            float[] ground = Foundation ? GroundUnderEdge(polygon2D, outwardAt, EnableCurbs ? CurbWidth : 0f) : null;
            var curbHeight = new float[n];
            var curbWidth = new float[n];
            for (int i = 0; i < n; i++)
            {
                bool parapet = ground != null && ParapetHeight > 0f && ParapetDrop > 0f && yValues[i] - ground[i] > ParapetDrop;
                curbHeight[i] = parapet ? ParapetHeight : CurbHeight;
                curbWidth[i] = parapet ? ParapetWidth : CurbWidth;
            }

            // ── Perimeter curbs: round the outline and round every hole (into it) ──
            int curbStartIndex = indices.Count;
            if (EnableCurbs)
            {
                foreach (var (start, count) in rings)
                {
                    int curbBase = verts.Count;
                    var outwards = new Vector3[count];
                    for (int k = 0; k < count; k++) outwards[k] = outwardAt[start + k];

                    // Perimeter arc lengths
                    var perimArc = new float[count + 1]; // +1 for wrap
                    perimArc[0] = 0;
                    for (int k = 1; k <= count; k++)
                    {
                        int curr = start + k % count;
                        int prev = start + (k - 1) % count;
                        perimArc[k] = perimArc[k - 1] + Vector2.Distance(polygon2D[curr], polygon2D[prev]);
                    }

                    // Emit 6 verts per perimeter vertex (same L-profile)
                    for (int k = 0; k < count; k++)
                    {
                        int i = start + k;
                        var pos = new Vector3(polygon2D[i].X, yValues[i], polygon2D[i].Y);
                        var outward = outwards[k];

                        float height = curbHeight[i], width = curbWidth[i];
                        var innerBot = pos;
                        var innerTop = innerBot + Vector3.UnitY * height;
                        var outerTop = innerTop + outward * width;
                        var outerBot = innerBot + outward * width;

                        float u = perimArc[k] * UVScale;
                        // the walls' v as the Foundation's: their height (this entity's Y) times UVScale, so the courses
                        // run on from the foundation under the curb at its size; in metres unscaled and from 0 at the
                        // curb's foot, a curb's stones were UVScale times as short as the foundation's with a seam
                        // between ("fix the texture mapping on curbs to match the foundation", user, 2026-12-02)
                        float vBot = innerBot.Y * UVScale, vTop = innerTop.Y * UVScale;

                        // 6 verts per sample — duplicated at hard edges for flat shading
                        // Inner wall (0, 1)
                        verts.Add(innerBot); norms.Add(-outward); uvs.Add(new Vector2(u, vBot));
                        verts.Add(innerTop); norms.Add(-outward); uvs.Add(new Vector2(u, vTop));
                        // Top ledge (2, 3)
                        verts.Add(innerTop); norms.Add(Vector3.UnitY); uvs.Add(new Vector2(u, 0));
                        verts.Add(outerTop); norms.Add(Vector3.UnitY); uvs.Add(new Vector2(u, width * UVScale));
                        // Outer wall (4, 5)
                        verts.Add(outerTop); norms.Add(outward); uvs.Add(new Vector2(u, vTop));
                        verts.Add(outerBot); norms.Add(outward); uvs.Add(new Vector2(u, vBot));
                    }

                    // Triangulate — wraps around, 6 verts per sample
                    for (int k = 0; k < count; k++)
                    {
                        uint c0 = (uint)(curbBase + k * 6);
                        uint c1 = (uint)(curbBase + ((k + 1) % count) * 6);

                        indices.Add(c0 + 0); indices.Add(c1 + 0); indices.Add(c0 + 1);
                        indices.Add(c1 + 0); indices.Add(c1 + 1); indices.Add(c0 + 1);

                        indices.Add(c0 + 2); indices.Add(c1 + 2); indices.Add(c0 + 3);
                        indices.Add(c1 + 2); indices.Add(c1 + 3); indices.Add(c0 + 3);

                        indices.Add(c0 + 4); indices.Add(c1 + 4); indices.Add(c0 + 5);
                        indices.Add(c1 + 4); indices.Add(c1 + 5); indices.Add(c0 + 5);
                    }
                }
            }

            if (indices.Count > curbStartIndex)
            {
                parts.Add(new MeshPart
                {
                    Name = "Curbs",
                    BaseIndex = curbStartIndex,
                    NumIndices = indices.Count - curbStartIndex,
                    MaterialSlot = 1
                });
            }

            // ── Foundation: the curb's outer face (the slab's edge without curbs) carried down into the ground ──
            int foundationStart = indices.Count;
            if (ground != null)
            {
                foreach (var (start, count) in rings)
                {
                    float arc = 0;
                    for (int k = 0; k < count; k++)
                    {
                        int i = start + k, j = start + (k + 1) % count;
                        float len = Vector2.Distance(polygon2D[i], polygon2D[j]);
                        float footI = MathF.Min(yValues[i], ground[i] - FoundationDepth);
                        float footJ = MathF.Min(yValues[j], ground[j] - FoundationDepth);
                        if (yValues[i] - footI < 0.01f && yValues[j] - footJ < 0.01f) { arc += len; continue; }

                        float wi = EnableCurbs ? curbWidth[i] : 0f, wj = EnableCurbs ? curbWidth[j] : 0f;
                        var topI = new Vector3(polygon2D[i].X, yValues[i], polygon2D[i].Y) + outwardAt[i] * wi;
                        var topJ = new Vector3(polygon2D[j].X, yValues[j], polygon2D[j].Y) + outwardAt[j] * wj;
                        var edge = polygon2D[j] - polygon2D[i];
                        var normal = Vector3.Normalize(new Vector3(edge.Y, 0, -edge.X));

                        uint v0 = (uint)verts.Count;
                        verts.Add(new Vector3(topI.X, footI, topI.Z));
                        verts.Add(new Vector3(topJ.X, footJ, topJ.Z));
                        verts.Add(topI);
                        verts.Add(topJ);
                        norms.Add(normal); norms.Add(normal); norms.Add(normal); norms.Add(normal);
                        uvs.Add(new Vector2(arc * UVScale, footI * UVScale));
                        uvs.Add(new Vector2((arc + len) * UVScale, footJ * UVScale));
                        uvs.Add(new Vector2(arc * UVScale, yValues[i] * UVScale));
                        uvs.Add(new Vector2((arc + len) * UVScale, yValues[j] * UVScale));
                        indices.Add(v0 + 0); indices.Add(v0 + 2); indices.Add(v0 + 1);
                        indices.Add(v0 + 1); indices.Add(v0 + 2); indices.Add(v0 + 3);
                        arc += len;
                    }
                }
            }

            if (indices.Count > foundationStart)
            {
                parts.Add(new MeshPart
                {
                    Name = "Foundation",
                    BaseIndex = foundationStart,
                    NumIndices = indices.Count - foundationStart,
                    MaterialSlot = 1
                });
            }

            return BuildMesh(verts, norms, uvs, indices, parts);
        }

        /// <summary>
        /// The ground's height, in this entity's space, under each outline vertex moved out by <paramref name="offset"/>;
        /// null until the terrain's heights are in (the mesh is rebuilt when they arrive).
        /// </summary>
        private float[] GroundUnderEdge(List<Vector2> polygon, Vector3[] outward, float offset)
        {
            var terrain = EntityManager.FindComponent<TerrainRenderer>();
            if (terrain?.Terrain?.Pages is not { HasHeights: true } || Transform == null) return null;
            var toWorld = Transform.Matrix;
            if (!Matrix4x4.Invert(toWorld, out var toLocal)) return null;
            var result = new float[polygon.Count];
            for (int i = 0; i < polygon.Count; i++)
            {
                var world = Vector3.Transform(new Vector3(polygon[i].X, 0f, polygon[i].Y) + outward[i] * offset, toWorld);
                float height = terrain.GetHeight(world);
                result[i] = Vector3.Transform(new Vector3(world.X, height, world.Z), toLocal).Y;
            }
            return result;
        }

        // ═══════════════════════════
        // ── Holes ──
        // ═══════════════════════════

        /// <summary>
        /// The closed splines of the direct children that carry a RuntimeMeshHole, sampled like the outline into this
        /// entity's space and wound clockwise. A hole that is not wholly inside the outline, or that overlaps a hole
        /// taken before it, is left out with a warning.
        /// </summary>
        private List<(List<Vector2> Points, List<float> Heights, RuntimeMeshHole Hole)> CollectHoles(List<Vector2> outline)
        {
            var holes = new List<(List<Vector2> Points, List<float> Heights, RuntimeMeshHole Hole)>();
            var self = Transform;
            if (self == null || self.Count == 0) return holes;
            if (!Matrix4x4.Invert(self.Matrix, out var toLocal)) return holes;

            foreach (Transform child in self)
            {
                var hole = child.Entity?.GetComponent<RuntimeMeshHole>();
                if (hole == null || hole.Gone || !hole.Enabled) continue;
                var spline = child.Entity.GetComponent<Spline>();
                if (spline == null || !spline.Closed || spline.Points.Count < 3) continue;

                var toThis = child.Matrix * toLocal;
                int count = Math.Max(3, spline.SpanCount * Smoothness);
                var points = new List<Vector2>(count);
                var ys = new List<float>(count);
                for (int i = 0; i < count; i++)
                {
                    var p = Vector3.Transform(spline.GetPoint((float)i / count), toThis);
                    points.Add(new Vector2(p.X, p.Z));
                    ys.Add(p.Y);
                }
                if (GetSignedArea(points) < 0)       // the outline's opposite (see GenerateClosed)
                {
                    points.Reverse();
                    ys.Reverse();
                }

                bool fits = points.TrueForAll(p => Inside(p, outline));
                foreach (var other in holes)
                    if (points.Exists(p => Inside(p, other.Points)) || other.Points.Exists(p => Inside(p, points)))
                        fits = false;
                if (!fits)
                {
                    Debug.LogWarning("RuntimeMesh", $"{Entity?.Name}: the hole '{child.Entity.Name}' is not wholly inside the outline or overlaps another hole; it is left out");
                    continue;
                }
                holes.Add((points, ys, hole));
            }
            return holes;
        }

        private static bool Inside(Vector2 p, List<Vector2> polygon)
        {
            bool inside = false;
            for (int i = 0, j = polygon.Count - 1; i < polygon.Count; j = i++)
            {
                var a = polygon[i]; var b = polygon[j];
                if ((a.Y > p.Y) != (b.Y > p.Y) && p.X < (b.X - a.X) * (p.Y - a.Y) / (b.Y - a.Y) + a.X)
                    inside = !inside;
            }
            return inside;
        }

        /// <summary>
        /// The outline (ring 0) with every hole joined into it by a bridge there and back, as one list of indices into
        /// <paramref name="points"/> for the ear clipper (Eberly, "Triangulation by Ear Clipping", §3). Holes go in from
        /// the rightmost, each bridged from its rightmost vertex to a vertex of the polygon so far that it sees along +X.
        /// </summary>
        private static List<int> BridgeHoles(List<Vector2> points, List<(int Start, int Count)> rings)
        {
            var polygon = new List<int>(points.Count + 2 * rings.Count);
            for (int i = 0; i < rings[0].Count; i++) polygon.Add(rings[0].Start + i);

            int Rightmost(int r)
            {
                var (s, c) = rings[r];
                int m = s;
                for (int i = s + 1; i < s + c; i++) if (points[i].X > points[m].X) m = i;
                return m;
            }
            var order = new List<int>();
            for (int r = 1; r < rings.Count; r++) order.Add(r);
            order.Sort((a, b) => points[Rightmost(b)].X.CompareTo(points[Rightmost(a)].X));

            foreach (int r in order)
            {
                var (s, c) = rings[r];
                int mi = Rightmost(r);
                var M = points[mi];

                // The nearest edge straight to the right of M
                int edge = -1;
                float nearest = float.MaxValue;
                for (int k = 0; k < polygon.Count; k++)
                {
                    var a = points[polygon[k]];
                    var b = points[polygon[(k + 1) % polygon.Count]];
                    if ((a.Y > M.Y) == (b.Y > M.Y)) continue;
                    float x = a.X + (M.Y - a.Y) * (b.X - a.X) / (b.Y - a.Y);
                    if (x < M.X || x >= nearest) continue;
                    nearest = x;
                    edge = k;
                }
                if (edge < 0) continue;      // not inside after all: CollectHoles keeps such holes out

                var I = new Vector2(nearest, M.Y);
                int ka = edge, kb = (edge + 1) % polygon.Count;
                int pick = points[polygon[ka]].X > points[polygon[kb]].X ? ka : kb;
                var P = points[polygon[pick]];

                // A reflex vertex inside the triangle M, I, P hides P from M: bridge to the one closest to the ray instead
                float bestAngle = float.MaxValue, bestDist = float.MaxValue;
                int choice = pick;
                for (int k = 0; k < polygon.Count; k++)
                {
                    if (k == pick) continue;
                    var R = points[polygon[k]];
                    if (R.X < M.X || R == P) continue;
                    var prev = points[polygon[(k - 1 + polygon.Count) % polygon.Count]];
                    var next = points[polygon[(k + 1) % polygon.Count]];
                    if (Cross2D(R - prev, next - R) >= 0) continue;          // convex or straight
                    if (!PointInTriangle(R, M, I, P)) continue;
                    var d = R - M;
                    float angle = MathF.Abs(MathF.Atan2(d.Y, d.X)), dist = d.LengthSquared();
                    if (angle < bestAngle || (angle == bestAngle && dist < bestDist))
                    {
                        bestAngle = angle;
                        bestDist = dist;
                        choice = k;
                    }
                }

                // ..., V, M, round the hole back to M, V, ...
                var splice = new List<int>(c + 2);
                for (int i = 0; i < c; i++) splice.Add(s + (mi - s + i) % c);
                splice.Add(mi);
                splice.Add(polygon[choice]);
                polygon.InsertRange(choice + 1, splice);
            }
            return polygon;
        }

        // ═══════════════════════════
        // ── Height Mode ──
        // ═══════════════════════════

        private void ApplyHeightMode(Vector3[] points)
        {
            switch (HeightMode)
            {
                case RuntimeMeshHeightMode.Flat:
                    for (int i = 0; i < points.Length; i++)
                        points[i] = new Vector3(points[i].X, 0, points[i].Z);
                    break;

                case RuntimeMeshHeightMode.Surface:
                    var terrain = EntityManager.FindComponent<TerrainRenderer>() as IHeightProvider;
                    if (terrain == null) break;
                    // The world transform, not the local one: under a parent that stands somewhere (a place's group)
                    // the local matrix sampled the terrain at the entity's coordinates in its parent's space, and
                    // the local Y left the mesh the parent's height too high (TestWorld's Spurwatch walls stood at
                    // y 225 over ground at 125).
                    var worldMatrix = Transform?.WorldMatrix ?? Matrix4x4.Identity;
                    float localY = Transform?.WorldPosition.Y ?? 0;
                    for (int i = 0; i < points.Length; i++)
                    {
                        var worldPos = Vector3.Transform(points[i], worldMatrix);
                        float h = terrain.GetHeight(worldPos) - localY;
                        points[i] = new Vector3(points[i].X, h, points[i].Z);
                    }
                    break;

                // Spline: keep Y as-is
            }

            if (Offset != 0f)
            {
                for (int i = 0; i < points.Length; i++)
                    points[i].Y += Offset;
            }
        }

        // ═══════════════════════════════════════
        // ── Mesh Construction ──
        // ═══════════════════════════════════════

        /// <param name="boundsPerPart">Bound each part by the vertices its indices reach (WaterBody's chunks: the culling
        /// and the shadow receivers test each part's sphere); false = every part gets the whole mesh's bounds.</param>
        internal static Mesh BuildMesh(List<Vector3> verts, List<Vector3> norms,
            List<Vector2> uvs, List<uint> indices, List<MeshPart> parts, string namePrefix = "RuntimeMesh_",
            bool boundsPerPart = false, bool pushNormals = true)
        {
            if (verts.Count == 0 || indices.Count == 0) return null;

            Mesh mesh;
            using (_uploadMarker.Auto())
                mesh = new Mesh(Engine.Device, verts.ToArray(), norms.ToArray(), uvs.ToArray(), indices.ToArray(), pushNormals);

            mesh.BoundingBox = ComputeBounds(verts);
            mesh.Guid = Guid.NewGuid().ToString("N");
            mesh.Name = namePrefix + mesh.Guid;
            mesh.IsDynamic = true;

            foreach (var part in parts)
            {
                if (boundsPerPart)
                    SetPartBounds(part, verts, indices);
                else
                {
                    part.BoundingBox = mesh.BoundingBox;
                    part.BoundingSphere = mesh.LocalBoundingSphere;
                }
                mesh.MeshParts.Add(part);
            }

            return mesh;
        }

        // The part's box over the vertices its indices reach, and the sphere about the box's centre that holds them
        private static void SetPartBounds(MeshPart part, List<Vector3> verts, List<uint> indices)
        {
            var min = new Vector3(float.MaxValue);
            var max = new Vector3(float.MinValue);
            int end = Math.Min(indices.Count, part.BaseIndex + part.NumIndices);
            for (int i = part.BaseIndex; i < end; i++)
            {
                var v = verts[(int)indices[i] + part.BaseVertex];
                min = Vector3.Min(min, v);
                max = Vector3.Max(max, v);
            }
            if (end <= part.BaseIndex) min = max = Vector3.Zero;

            var center = (min + max) * 0.5f;
            float radiusSq = 0f;
            for (int i = part.BaseIndex; i < end; i++)
                radiusSq = MathF.Max(radiusSq, Vector3.DistanceSquared(verts[(int)indices[i] + part.BaseVertex], center));
            part.BoundingBox = new BoundingBox(min, max);
            part.BoundingSphere = new Vector4(center, MathF.Sqrt(radiusSq));
        }

        // ═══════════════════════════════════════
        // ── Ear-Clipping Triangulation ──
        // ═══════════════════════════════════════

        /// <param name="rotate">Look for the next ear where the last one was cut instead of from the start: needed for
        /// the long bridged polygons of a mesh with holes; off otherwise, so meshes without holes keep their triangles.</param>
        internal static List<int> EarClipTriangulate(List<Vector2> polygon, bool rotate = false)
        {
            var result = new List<int>();
            if (polygon.Count < 3) return result;

            var idx = new List<int>();
            for (int i = 0; i < polygon.Count; i++)
                idx.Add(i);

            int safety = polygon.Count * 3;
            int from = 0;
            while (idx.Count > 2 && safety-- > 0)
            {
                bool earFound = false;
                for (int step = 0; step < idx.Count; step++)
                {
                    int i = rotate ? (from + step) % idx.Count : step;
                    int prev = idx[(i - 1 + idx.Count) % idx.Count];
                    int curr = idx[i];
                    int next = idx[(i + 1) % idx.Count];

                    var a = polygon[prev];
                    var b = polygon[curr];
                    var c = polygon[next];

                    float cross = Cross2D(b - a, c - b);
                    if (cross <= 0) continue;

                    bool isEar = true;
                    for (int j = 0; j < idx.Count; j++)
                    {
                        int vi = idx[j];
                        if (vi == prev || vi == curr || vi == next) continue;
                        var p = polygon[vi];
                        // A hole's bridge visits two vertices twice: their copies are the triangle's own corners
                        if (p == a || p == b || p == c) continue;
                        if (PointInTriangle(p, a, b, c))
                        {
                            isEar = false;
                            break;
                        }
                    }

                    if (isEar)
                    {
                        result.Add(prev);
                        result.Add(curr);
                        result.Add(next);
                        idx.RemoveAt(i);
                        from = idx.Count > 0 ? Math.Max(0, i - 1) % idx.Count : 0;
                        earFound = true;
                        break;
                    }
                }
                if (!earFound) break;
            }

            return result;
        }


        // ═══════════════════════════
        // ── Math Helpers ──
        // ═══════════════════════════

        private static float Cross2D(Vector2 a, Vector2 b) => a.X * b.Y - a.Y * b.X;

        internal static float GetSignedArea(List<Vector2> poly)
        {
            float area = 0;
            for (int i = 0; i < poly.Count; i++)
            {
                var a = poly[i];
                var b = poly[(i + 1) % poly.Count];
                area += (b.X - a.X) * (b.Y + a.Y);
            }
            return area * 0.5f;
        }

        private static bool PointInTriangle(Vector2 p, Vector2 a, Vector2 b, Vector2 c)
        {
            float d1 = Cross2D(b - a, p - a);
            float d2 = Cross2D(c - b, p - b);
            float d3 = Cross2D(a - c, p - c);
            bool hasNeg = (d1 < 0) || (d2 < 0) || (d3 < 0);
            bool hasPos = (d1 > 0) || (d2 > 0) || (d3 > 0);
            return !(hasNeg && hasPos);
        }

        private static BoundingBox ComputeBounds(List<Vector3> verts)
        {
            var min = new Vector3(float.MaxValue);
            var max = new Vector3(float.MinValue);
            foreach (var v in verts)
            {
                min = Vector3.Min(min, v);
                max = Vector3.Max(max, v);
            }
            return new BoundingBox(min, max);
        }
    }
}
