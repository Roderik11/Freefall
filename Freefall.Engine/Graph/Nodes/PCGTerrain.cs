using System;
using System.Collections.Generic;
using System.ComponentModel;
using Freefall.Assets;
using System.Numerics;
using Freefall.Graph;
using Freefall.Base;
using Freefall.Components;

namespace Freefall.PCG
{
    /// <summary>
    /// Nodes that compare sample points (local to the PCG entity) against world-space data — terrain heights, stamps,
    /// scene geometry. PCGComponent injects the entity's local-to-world matrix before execution, so a PCG entity
    /// works at any position/rotation instead of only at the origin.
    /// </summary>
    public interface IWorldSpaceNode
    {
        Matrix4x4 WorldMatrix { get; set; }
    }

    /// <summary>
    /// A node whose result depends on what the generators of the first stage put out, and on nothing else of the scene:
    /// a wood that grows no tree under the rock a rock generator laid there. Its component runs after every component
    /// that reads nothing and before those that read the scene at large (ExcludeObstacles: shore growth keeping clear
    /// of trees), and is sent to regenerate when a first-stage component near it changes
    /// (<see cref="Freefall.Components.PCGComponent.ReadStage"/>). The node counts another generator's output only
    /// where <c>Owner.Sees(generator)</c> says so.
    /// </summary>
    public interface IReadsFirstStage
    {
        /// <summary>The executing PCGComponent. Injected before execution.</summary>
        Freefall.Components.PCGComponent Owner { get; set; }
    }

    /// <summary>
    /// A node that takes part of its context from the generator that runs it, beyond the spline and the transform: a
    /// component on the generator's entity that says what the run is for. A graph is shared by every generator that uses
    /// it, so a node has no other way to tell them apart. (2026-12-01: the project's rock dresser runs one graph over the
    /// terrain in tiles, each tile a generator with a component that holds its area; RockCover reads it from there.)
    /// Reading the generator's own entity does not change the generator's <see cref="Freefall.Components.PCGComponent.ReadStage"/>.
    /// </summary>
    public interface IGeneratorNode
    {
        /// <summary>The executing PCGComponent. Injected before execution.</summary>
        Freefall.Components.PCGComponent Generator { get; set; }
    }

    /// <summary>
    /// A node whose run for a generator can be worked out before that generator's turn, on a worker, side by side with
    /// the runs of the next generators (<see cref="PCGAhead"/>): for a node whose output hangs on its settings, its seed
    /// and its generator alone, not on its inputs' points. One generator runs at a time, so a node that is most of every
    /// run (the rock dresser's RockCover, a tile at a time: 43 s of a TestWorld load in 1,343 tiles) kept one core busy.
    /// </summary>
    public interface IWorksAhead
    {
        /// <summary>Main thread, before the generators run: what this node's run for <paramref name="generator"/> will
        /// read, captured, with whatever must happen on the main thread done; null where the run is not worked out
        /// ahead. <paramref name="seed"/> is the seed the node runs with for that generator.</summary>
        object AheadState(Freefall.Components.PCGComponent generator, int seed);

        /// <summary>On a worker, beside the same node's runs for other generators: the run worked out from what
        /// <see cref="AheadState"/> captured. It changes nothing of the node (generators sharing a graph share its
        /// nodes) and nothing else shared.</summary>
        object WorkAhead(object state);

        /// <summary>Set before the node runs for a generator: what was worked out ahead for that run, or null (the
        /// node then works it out itself).</summary>
        object Ahead { get; set; }
    }

    [Category("Terrain")]
    public class TerrainProjection : Node, IWorldSpaceNode, IParallelNode
    {
        [Input]
        public SamplePointSet Input;

        /// <summary>
        /// Local-to-world matrix. Injected by PCGComponent before execution.
        /// </summary>
        [Browsable(false)] [Freefall.Reflection.DontSerialize]
        public Matrix4x4 WorldMatrix { get; set; } = Matrix4x4.Identity;

        [Output]
        public SamplePointSet Output;

        public override void Process()
        {
            var points = GetInputValue<SamplePointSet>("Input");
            if (points == null || points.Count == 0)
            {
                SetOutput("Output", SamplePointSet.Empty());
                return;
            }

            var terrains = ComponentCache<TerrainRenderer>.All;
            if (terrains.Count == 0)
            {
                SetOutput("Output", points.Clone());
                return;
            }

            var terrain = terrains[0] as IHeightProvider;

            // No ground where a HoleStamp opens the terrain: points there would float over the hole
            if (terrains[0].Terrain is { HasHoles: true })
            {
                var renderer = terrains[0];
                var matrix = WorldMatrix;
                points = points.Filter(i => !renderer.IsHole(Vector3.Transform(points.position[i], matrix)));
                if (points.Count == 0)
                {
                    SetOutput("Output", SamplePointSet.Empty());
                    return;
                }
            }

            var result = points.Clone();
            result.normal = new Vector3[result.Count];
            const float delta = 0.5f;
            float localY = WorldMatrix.Translation.Y;

            for (int i = 0; i < result.Count; i++)
            {
                var localPos = result.position[i];
                var worldPos = Vector3.Transform(localPos, WorldMatrix);

                float h = terrain.GetHeight(worldPos);
                result.position[i] = new Vector3(localPos.X, h - localY, localPos.Z);

                float hL = terrain.GetHeight(new Vector3(worldPos.X - delta, 0, worldPos.Z));
                float hR = terrain.GetHeight(new Vector3(worldPos.X + delta, 0, worldPos.Z));
                float hD = terrain.GetHeight(new Vector3(worldPos.X, 0, worldPos.Z - delta));
                float hU = terrain.GetHeight(new Vector3(worldPos.X, 0, worldPos.Z + delta));

                var tangentX = new Vector3(delta * 2f, hR - hL, 0);
                var tangentZ = new Vector3(0, hU - hD, delta * 2f);
                result.normal[i] = Vector3.Normalize(Vector3.Cross(tangentZ, tangentX));
            }

            SetOutput("Output", result);
        }
    }

    [Category("Filter")]
    public class SlopeFilter : Node, IParallelNode
    {
        [Input]
        public SamplePointSet Input;

        /// <summary>Keep points at least this steep (degrees). 0 = no lower bound; e.g. 22 for rocks on hillsides.</summary>
        public float MinSlopeAngle = 0f;

        public float MaxSlopeAngle = 45f;

        [Output]
        public SamplePointSet Output;

        public override void Process()
        {
            var points = GetInputValue<SamplePointSet>("Input");
            if (points == null || points.Count == 0)
            {
                SetOutput("Output", SamplePointSet.Empty());
                return;
            }

            if (points.normal == null || points.normal.Length == 0)
            {
                SetOutput("Output", points);
                return;
            }

            float maxCos = MathF.Cos(MaxSlopeAngle * MathF.PI / 180f);
            float minCos = MathF.Cos(MinSlopeAngle * MathF.PI / 180f);
            SetOutput("Output", points.Filter(i =>
            {
                float c = Vector3.Dot(points.normal[i], Vector3.UnitY);
                return c >= maxCos && (MinSlopeAngle <= 0f || c <= minCos);
            }));
        }
    }

    /// <summary>
    /// Keeps points whose world Y lies in [MinHeight, MaxHeight] — after TerrainProjection this is the terrain
    /// height, e.g. keep vegetation off beaches or below a tree line.
    /// </summary>
    [Category("Filter")]
    public class HeightFilter : Node, IWorldSpaceNode, IParallelNode
    {
        [Input]
        public SamplePointSet Input;

        public float MinHeight = float.MinValue;
        public float MaxHeight = float.MaxValue;

        /// <summary>Local-to-world matrix of the PCG entity. Injected by PCGComponent.</summary>
        [Browsable(false)] [Freefall.Reflection.DontSerialize]
        public Matrix4x4 WorldMatrix { get; set; } = Matrix4x4.Identity;

        [Output]
        public SamplePointSet Output;

        public override void Process()
        {
            var points = GetInputValue<SamplePointSet>("Input");
            if (points == null || points.Count == 0)
            {
                SetOutput("Output", SamplePointSet.Empty());
                return;
            }
            var m = WorldMatrix;
            SetOutput("Output", points.Filter(i =>
            {
                float y = Vector3.Transform(points.position[i], m).Y;
                return y >= MinHeight && y <= MaxHeight;
            }));
        }
    }

    /// <summary>
    /// Removes points covered by any SplatStamp in the scene (roads, fields, town ground, camps): the painted
    /// ground stays clear of scattered vegetation/rocks. Closed-spline stamps count as filled areas.
    /// Points are tested at their world position.
    /// </summary>
    [Category("Filter")]
    public class ExcludeStamps : Node, IWorldSpaceNode
    {
        /// <summary>Local-to-world matrix of the PCG entity. Injected by PCGComponent.</summary>
        [Browsable(false)] [Freefall.Reflection.DontSerialize]
        public Matrix4x4 WorldMatrix { get; set; } = Matrix4x4.Identity;

        [Input]
        public SamplePointSet Input;

        /// <summary>Extra clearance beyond each stamp's Radius, in meters (falloff zone is not excluded by default).</summary>
        [ValueRange(0f, 50f)]
        public float Margin = 1f;

        /// <summary>
        /// Also test the executing entity's own SplatStamp. For props offset beside a line (road lanterns, fences):
        /// they are dropped wherever they land inside the road itself, e.g. on the inside of a hairpin or at a junction.
        /// </summary>
        public bool IncludeOwnStamps = false;

        /// <summary>
        /// Stamps carrying any of these tags do not exclude anything here (e.g. "Forest Floor" for roadside props,
        /// which belong along a road through a forest although the forest paints its own ground).
        /// </summary>
        public List<Tag> IgnoreTags = new List<Tag>();

        [Output]
        public SamplePointSet Output;

        /// <summary>
        /// The executing PCG entity. Injected by PCGComponent: an area's own SplatStamp (e.g. a farmyard painted as
        /// trampled dirt) keeps other scatter out but must not exclude the area's own points (unless IncludeOwnStamps).
        /// </summary>
        [Browsable(false)]
        public Entity IgnoreEntity;

        public override void Process()
        {
            var points = GetInputValue<SamplePointSet>("Input");
            if (points == null || points.Count == 0)
            {
                SetOutput("Output", SamplePointSet.Empty());
                return;
            }

            // World positions once, and the area they cover
            var m = WorldMatrix;
            var world = new Vector3[points.Count];
            float minX = float.MaxValue, minZ = float.MaxValue, maxX = float.MinValue, maxZ = float.MinValue;
            for (int i = 0; i < world.Length; i++)
            {
                var p = world[i] = Vector3.Transform(points.position[i], m);
                if (p.X < minX) minX = p.X;
                if (p.X > maxX) maxX = p.X;
                if (p.Z < minZ) minZ = p.Z;
                if (p.Z > maxZ) maxZ = p.Z;
            }

            // The stamps that reach into that area. Their bounds and outlines are worked out once per batch of runs
            // (StampCache): TestWorld's 763 splat stamps, bounds sampled along each spline, again for each of the ~6 of
            // these nodes in each of its 934 graph runs, were 64 of the load's 97 s of PCG (2026-11-27)
            float margin = Margin;
            var near = new List<StampCache.Entry>();
            using (_gatherMarker.Auto())
            {
                var cache = ObstacleCache.Current.Stamps;
                foreach (var s in ComponentCache<SplatStamp>.All)
                {
                    // Global stamps are terrain-wide rules (grass on flats, rock on cliffs), not painted ground to keep clear of
                    if (s is not SplatStamp { Enabled: true, IsGlobal: false } splat || (!IncludeOwnStamps && splat.Entity == IgnoreEntity))
                        continue;
                    if (IgnoreTags is { Count: > 0 } && splat.Tags is { Count: > 0 } && HasIgnoredTag(splat))
                        continue;
                    var e = cache.Of(splat);
                    var b = e.Bounds;
                    // None of the points comes within its bounds: the test below would pass it over for every one of them
                    if (maxX < b.Min.X - margin || minX > b.Max.X + margin || maxZ < b.Min.Z - margin || minZ > b.Max.Z + margin)
                        continue;
                    near.Add(e);
                }
            }

            using var filterScope = _filterMarker.Auto();
            if (near.Count == 0)
            {
                // Every point stays; a copy made by Filter as before (it fills in normals and tags a set may lack)
                SetOutput("Output", points.Filter(static _ => true));
                return;
            }

            // Many stamps near a large area (a land's open ground): a grid of them over the area, so a point looks only at
            // those whose bounds reach its cell. A point within a stamp's bounds lies in a cell the stamp was put in (the
            // cell index only grows with the coordinate), so the answer is the same as looking at every stamp.
            var grid = near.Count > 16 ? new StampGrid(near, minX, minZ, maxX, maxZ, margin) : null;
            SetOutput("Output", points.Filter(i =>
            {
                var p = world[i];
                if (grid != null && !float.IsNaN(p.X) && !float.IsNaN(p.Z))
                {
                    int cell = grid.CellOf(p);
                    for (int k = grid.Start[cell]; k < grid.Start[cell + 1]; k++)
                        if (Covers(near[grid.Items[k]], p, margin)) return false;
                    return true;
                }
                foreach (var e in near)
                    if (Covers(e, p, margin)) return false;
                return true;
            }));
        }

        // Within the stamp's bounds and no further than the margin from its full-strength core
        private static bool Covers(StampCache.Entry e, Vector3 p, float margin)
        {
            var b = e.Bounds;
            if (p.X < b.Min.X - margin || p.X > b.Max.X + margin || p.Z < b.Min.Z - margin || p.Z > b.Max.Z + margin)
                return false;
            return e.Stamp.GetEdgeDistance(p, e.Outline) <= margin;
        }

        private bool HasIgnoredTag(SplatStamp splat)
        {
            foreach (var t in splat.Tags)
                if (t != null && IgnoreTags.Contains(t)) return true;
            return false;
        }

        private static readonly ProfilerMarker _gatherMarker = ProfilerMarker.Get("ExcludeStamps gather");
        private static readonly ProfilerMarker _filterMarker = ProfilerMarker.Get("ExcludeStamps filter");

        /// <summary>The stamps near a point set in cells over its area (compressed rows: a cell's stamps are Items[Start[c]..Start[c+1]]).</summary>
        private sealed class StampGrid
        {
            public readonly int[] Start, Items;
            private readonly int _w, _h;
            private readonly float _minX, _minZ, _inv;

            public StampGrid(List<StampCache.Entry> stamps, float minX, float minZ, float maxX, float maxZ, float margin)
            {
                _minX = minX; _minZ = minZ;
                float size = MathF.Max(32f, MathF.Max(maxX - minX, maxZ - minZ) / 64f);
                _inv = 1f / size;
                _w = Math.Max(1, (int)((maxX - minX) * _inv) + 1);
                _h = Math.Max(1, (int)((maxZ - minZ) * _inv) + 1);

                var count = new int[_w * _h + 1];
                ForEachCell(stamps, margin, (cell, _) => count[cell]++);
                Start = new int[_w * _h + 1];
                for (int c = 0; c < _w * _h; c++) Start[c + 1] = Start[c] + count[c];
                Items = new int[Start[_w * _h]];
                var fill = (int[])Start.Clone();
                ForEachCell(stamps, margin, (cell, k) => Items[fill[cell]++] = k);
            }

            private void ForEachCell(List<StampCache.Entry> stamps, float margin, Action<int, int> add)
            {
                for (int k = 0; k < stamps.Count; k++)
                {
                    var b = stamps[k].Bounds;
                    int x0 = Column(b.Min.X - margin), x1 = Column(b.Max.X + margin);
                    int z0 = Row(b.Min.Z - margin), z1 = Row(b.Max.Z + margin);
                    for (int z = z0; z <= z1; z++)
                        for (int x = x0; x <= x1; x++)
                            add(z * _w + x, k);
                }
            }

            // Truncation and clamping only grow with the coordinate (monotone), as CellOf below takes them
            private int Column(float x) => (int)Math.Clamp((x - _minX) * _inv, 0f, _w - 1);
            private int Row(float z) => (int)Math.Clamp((z - _minZ) * _inv, 0f, _h - 1);

            public int CellOf(Vector3 p) => Row(p.Z) * _w + Column(p.X);
        }
    }

    /// <summary>
    /// The splat stamps' world bounds and outline samples for ExcludeStamps, worked out once per batch of PCG runs (it
    /// lives in the batch's <see cref="ObstacleCache"/>) instead of again in every node of every run. Within a batch a stamp
    /// stays where it is; one that moves or is edited meanwhile says so (StampChanged, SplineChanged) and is worked out
    /// again. A stamp a run spawns is worked out when first seen, already placed. Outside a batch each node gets a fresh one.
    /// </summary>
    internal sealed class StampCache
    {
        internal sealed class Entry
        {
            public readonly SplatStamp Stamp;
            public readonly Vortice.Mathematics.BoundingBox Bounds;
            private Vector3[]? _outline;
            private bool _hasOutline;

            public Entry(SplatStamp stamp)
            {
                Stamp = stamp;
                Bounds = stamp.GetWorldBounds();
            }

            /// <summary>The stamp's <see cref="TerrainStamp.OutlineSamples"/>, taken the first time a point comes within its bounds.</summary>
            public Vector3[]? Outline
            {
                get
                {
                    if (!_hasOutline) { _outline = Stamp.OutlineSamples(); _hasOutline = true; }
                    return _outline;
                }
            }
        }

        private readonly Dictionary<SplatStamp, Entry> _entries = new();

        public Entry Of(SplatStamp stamp)
        {
            if (!_entries.TryGetValue(stamp, out var entry))
                _entries[stamp] = entry = new Entry(stamp);
            return entry;
        }

        /// <summary>A stamp, or a spline under stamps, changed: what was kept of them is worked out again when next asked for.</summary>
        public void Forget(object? changed)
        {
            if (_entries.Count == 0) return;
            if (changed is SplatStamp stamp) { _entries.Remove(stamp); return; }
            if (changed is TerrainStamp) return;   // a height, deco or biome stamp: no splat stamp's shape
            if (changed is Spline spline)
            {
                List<SplatStamp>? gone = null;
                foreach (var s in _entries.Keys)
                    if (s.Entity == spline.Entity) (gone ??= new()).Add(s);
                if (gone != null) foreach (var s in gone) _entries.Remove(s);
                return;
            }
            _entries.Clear();   // something else said it changed: start over
        }
    }

    [Category("Transform")]
    public class AlignToTerrain : Node, IParallelNode
    {
        [Input]
        public SamplePointSet Input;

        [ValueRange(0f, 1f)]
        public float Blend = 1.0f;

        [Output]
        public SamplePointSet Output;

        public override void Process()
        {
            var points = GetInputValue<SamplePointSet>("Input");
            if (points == null || points.Count == 0)
            {
                SetOutput("Output", SamplePointSet.Empty());
                return;
            }

            if (points.normal == null || points.normal.Length == 0 || Blend <= 0f)
            {
                SetOutput("Output", points.Clone());
                return;
            }

            var result = points.Clone();

            for (int i = 0; i < result.Count; i++)
            {
                var normal = result.normal[i];
                var tilt = RotationFromTo(Vector3.UnitY, normal);
                tilt = Quaternion.Slerp(Quaternion.Identity, tilt, Blend);
                result.rotation[i] = Quaternion.Normalize(tilt * result.rotation[i]);
            }

            SetOutput("Output", result);
        }

        private static Quaternion RotationFromTo(Vector3 from, Vector3 to)
        {
            float dot = Vector3.Dot(from, to);
            if (dot >= 0.999999f) return Quaternion.Identity;
            if (dot <= -0.999999f)
            {
                // 180-degree rotation around any perpendicular axis
                var perp = MathF.Abs(from.X) < 0.9f
                    ? Vector3.Cross(from, Vector3.UnitX)
                    : Vector3.Cross(from, Vector3.UnitZ);
                perp = Vector3.Normalize(perp);
                return new Quaternion(perp, 0);
            }

            var axis = Vector3.Cross(from, to);
            var q = new Quaternion(axis, 1f + dot);
            return Quaternion.Normalize(q);
        }
    }
}
