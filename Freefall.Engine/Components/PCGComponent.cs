using System;
using System.Collections.Generic;
using System.Numerics;
using Freefall.Base;
using Freefall.PCG;

namespace Freefall.Components
{
    /// <summary>
    /// PCG (Procedural Content Generation) component.
    /// References a PCGGraph asset and executes it, spawning entities as children.
    ///
    /// On Execute: destroys previous output, injects context (Spline, etc.) into source nodes,
    /// then runs the graph. SpawnPrefab nodes parent their output under this entity.
    ///
    /// Live editing: SplineChanged, GraphChanged, TerrainHeightsChanged and (for graphs that keep clear of painted
    /// ground) TerrainPaintChanged messages Invalidate() the component; PCGScheduler then regenerates it once, after
    /// the edit (gizmo drag, inspector drag, build) has finished.
    ///
    /// The output is a function of the scene alone, whatever ran when: all components run in one order
    /// (CompareOrder), a graph only takes the output of components before it in that order into account (Sees),
    /// and a component that regenerates sends the later ones around it to regenerate as well.
    /// </summary>
    [Icon("icon_pcg.png")]
    public class PCGComponent : Component
    {
        /// <summary>PCGGraph asset to execute.</summary>
        public PCGGraph Graph;

        /// <summary>
        /// Auto-execute when the component wakes up. On by default: spawned output is DontSave, so a component that
        /// doesn't run on awake comes back empty after every scene load.
        /// </summary>
        [System.ComponentModel.DefaultValue(true)]
        public bool ExecuteOnAwake = true;

        /// <summary>
        /// Varies this entity's output from others using the same graph (0 = the graph's own seed): two banks
        /// dressed by one graph get different rocks.
        /// </summary>
        [System.ComponentModel.Description("Varies this entity's output from others using the same graph; 0 = the graph's own")]
        public int Seed;

        /// <summary>
        /// What the graph places goes into the world's cells as records (<see cref="Freefall.World.WorldCells"/>) instead of
        /// being instantiated: entities only within <see cref="EngineSettings.WorldCellsNear"/> of a viewer, instances round
        /// the camera out to the far tier, and <see cref="Far"/> beyond. The navmesh bake and graphs that keep clear of
        /// this one's output (ExcludeObstacles, MeshProjection onto generated geometry) read the records, exactly as they
        /// would read the entities (WORLD_CELLS_PLAN.md stage 2). Only prefabs a record can stand for go in: those whose
        /// components are all drawn, solid, a static body, a navmesh blocker or marked <see cref="World.CellRecordAttribute"/>;
        /// a live prefab (a light, a sound, an NPC place, a script that acts) is an entity at once, as without cells
        /// (stage 3). On by default since stage 3.
        /// </summary>
        [System.ComponentModel.Description("Keep what the graph places as records in the world's cells: entities only near a viewer, instances round the camera out to the far tier, the Far form beyond. Prefabs with lights, sounds, NPC places or scripts that act are entities as before. The navmesh bake and graphs that avoid this output read the records. Off: every placement an entity.")]
        [System.ComponentModel.DefaultValue(true)]
        public bool Cells = true;

        /// <summary>What stands in for the placements past the far tier when <see cref="Cells"/> is on.</summary>
        [System.ComponentModel.Description("With Cells on, what stands in for the placements far away. Auto: an impostor of each tree and rock (a picture of it from every side, taken from the prefab itself, drawn as one quad a placement), nothing for the rest, which is drawn until it is too small to see. Impostor: an impostor of every prefab, whatever it is made of. Cards: a tree's own cards as before the impostors. None: nothing.")]
        public Freefall.World.FarForm Far = Freefall.World.FarForm.Auto;

        /// <summary>
        /// With <see cref="Cells"/>: metres from the camera where the placements' instances give way to <see cref="Far"/>
        /// (a far tier profile, <see cref="Graphics.FarTier.ProfileFor"/>). 0 = by itself: a kind whose coarsest LOD is
        /// all tree cards gives way where that LOD starts (the far forest draws the same cards), everything else at the
        /// far tier's own distance (<see cref="Graphics.FarTier.From"/>, 800 m); small things leave sooner anyway, where
        /// the GPU stops drawing them. A SpawnPrefab output may set its own.
        /// </summary>
        [System.ComponentModel.Description("With Cells on: metres from the camera where the placements' instances give way to the Far form. 0 = by itself: a tree whose coarsest LOD is all cards gives way where that LOD starts, since the far forest draws the same cards; everything else at the far tier's 800 m. Small things leave sooner anyway, where they are too small to draw. A Spawn Prefab node can set its own.")]
        public float Ring;

        private Freefall.World.WorldCells.Sink? _cellSink;

        /// <summary>
        /// Child entity that holds all spawned output.
        /// Destroyed and recreated on each Execute() call.
        /// </summary>
        private Entity? OutputEntity;

        // Output container -> the component it belongs to
        private static readonly Dictionary<Entity, PCGComponent> _generators = new();

        /// <summary>
        /// Meters around the spline that still count as this component's area when deciding whether a change
        /// elsewhere (terrain heights, another component's output) concerns it: points can be offset from the
        /// curve by the graph, and obstacles are tested with a margin.
        /// </summary>
        private const float RegionPadding = 15f;

        /// <summary>Diagnostics: total Execute() calls across all PCG components (editor debug stats).</summary>
        public static int ExecuteCount;

        private static readonly ProfilerMarker _destroyMarker = ProfilerMarker.Get("PCG destroy output");
        private static readonly ProfilerMarker _graphMarker = ProfilerMarker.Get("PCG graph");
        private static readonly ProfilerMarker _placementsEndMarker = ProfilerMarker.Get("PCG placements end");
        private static readonly ProfilerMarker _outputChangedMarker = ProfilerMarker.Get("PCG output changed");

        /// <summary>
        /// Execute the PCG graph now: destroy previous output, inject context, run graph.
        /// While terrain heights are still on their way (scene load) the run is queued instead and happens
        /// as soon as they are there: until then the terrain reads as flat ground at height 0.
        /// </summary>
        public void Execute()
        {
            PCGScheduler.Cancel(this);

            if (Graph == null || Graph.Nodes.Count == 0)
            {
                Debug.Log("[PCG] No graph to execute.");
                return;
            }

            // While terrain heights are on their way, and while a scene loads (its Generating step runs the queue in
            // order: a script asking for a run while the scene wakes, TimberKit.RerunPcg, gets it there)
            // and while PCG is paused for a bulk edit (it runs once on the resume)
            if (PCGScheduler.TerrainHeightsPending || PCGScheduler.DeferringForLoad || PCGScheduler.DeferringForPause)
            {
                Invalidate();
                return;
            }

            ExecuteCount++;

            // 1. Destroy previous output (where it reached is kept: whoever read it there reads this run's instead)
            var reachedBefore = _reached;
            using (_destroyMarker.Auto())
                DestroyOutput();

            // 2. Create output container
            OutputEntity = new Entity("PCG_Output");
            OutputEntity.Transform.Parent = Transform;
            OutputEntity.Flags |= EntityFlags.DontSave;
            _generators[OutputEntity] = this;

            // One static actor for the whole output: the colliders its prefabs carry become shapes of it (a body gathers
            // the colliders below it when it wakes, after this run) instead of an actor each. A prefab with a body of its
            // own keeps it. Nothing in the editor, and no actor at all when nothing spawned has a collider.
            OutputEntity.AddComponent<RigidBody>();

            // 3. Inject context into nodes that need it (in a scene load, the placements are taken down for the next load)
            var sink = PlacementSink();
            bool intoCells = sink is Freefall.World.WorldCells.Sink;
            var recorder = PCGCache.Record(this, sink);
            if (recorder != null) sink = recorder;
            InjectContext(sink);

            // 4. Execute graph (a placement sink takes the prefabs it places instead of instances)
            int failures = Freefall.Graph.NodeGraph.Failures;
            sink?.PlacementsBegin(OutputEntity);
            using (_graphMarker.Auto())
                Graph.Execute(Seed);
            using (_placementsEndMarker.Auto())
                sink?.PlacementsEnd();
            if (recorder != null)
                PCGCache.Ran(this, recorder, Freefall.Graph.NodeGraph.Failures != failures, OutputEntity);

            int childCount = OutputEntity.Transform.GetChildCount();
            Debug.Log($"[PCG] '{Entity?.Name}' ran '{Graph.Name}' (tick {Engine.TickCount}): {Graph.Nodes.Count} nodes, {childCount} children spawned." +
                      (intoCells ? $" {Freefall.World.WorldCells.RecordsOf(this)} records in the world cells." : "") +
                      (TraceNodes ? " Points per node: " + DescribeNodeOutputs() : ""));

            // What the nodes put out was taken during the run: the graph (an asset all its users share) holds none of it
            // until the next one. Kept, the forest outline of 1 M sampled points was ~250 MiB of heap (vram.md).
            foreach (var node in Graph.Nodes)
                node.ReleaseOutputs();

            // 5. Whoever takes this output into account, where it reached before or now, is out of date now
            using (_outputChangedMarker.Auto())
            {
                _reached = Reached();
                PCGScheduler.SetReader(this, ReadsScene);
                PCGScheduler.OutputChanged(this, reachedBefore.Union(_reached));
            }

            MessageDispatcher.Send(EngineMsg.PCGExecuted, this);
        }

        // Where the output last put out reaches (None: nothing out there)
        private OutputArea _reached = OutputArea.None;
        private OutputArea _reachedBeforeRestore = OutputArea.None;

        /// <summary>
        /// Where this generator's output reaches now: its area (the spline and 15 m) and what its output stands on, a placed
        /// rock's far side included (<see cref="Freefall.World.WorldCells.TryGetExtentXZ"/>; for output that is not in the
        /// cells, the renderers under it). Everywhere without a spline.
        /// </summary>
        private OutputArea Reached()
        {
            if (!TryGetRegion(out var min, out var max)) return OutputArea.All;
            if (Freefall.World.WorldCells.TryGetExtentXZ(this, out var cmin, out var cmax))
            {
                min = Vector2.Min(min, cmin);
                max = Vector2.Max(max, cmax);
            }
            else if (OutputEntity != null)
                AddRenderers(OutputEntity.Transform, ref min, ref max);
            return new OutputArea(min, max, false);
        }

        private static void AddRenderers(Transform t, ref Vector2 min, ref Vector2 max)
        {
            if (t.Entity != null)
                foreach (var component in t.Entity.Components)
                    if (component is PersistentRenderer r && r.BoundingSphere.Radius > 0f)
                    {
                        var c = r.BoundingSphere.Center;
                        float rad = r.BoundingSphere.Radius;
                        min = Vector2.Min(min, new Vector2(c.X - rad, c.Z - rad));
                        max = Vector2.Max(max, new Vector2(c.X + rad, c.Z + rad));
                    }
            for (int i = 0; i < t.Count; i++)
                if (t.GetChild(i) is { } child) AddRenderers(child, ref min, ref max);
        }

        /// <summary>
        /// A scene load's turn of this generator, with the placements a run in an earlier load put out (PCGCache), part one:
        /// its output made again as <see cref="Execute"/> makes it and its world cells' placing begun. The cache then places
        /// into the cells in bulk (<see cref="Freefall.World.WorldCells.PlaceMany"/>), ends them, together with others restored
        /// beside it (<see cref="Freefall.World.WorldCells.EndAll"/>), and calls <see cref="RestoreEnd"/>. False when its
        /// placements no longer go into the world cells (it runs then). Main thread.
        /// </summary>
        internal bool RestoreBegin()
        {
            PCGScheduler.Cancel(this);
            if (PlacementSink() is not Freefall.World.WorldCells.Sink sink) return false;

            _reachedBeforeRestore = _reached;
            using (_destroyMarker.Auto())
                DestroyOutput();
            OutputEntity = new Entity("PCG_Output");
            OutputEntity.Transform.Parent = Transform;
            OutputEntity.Flags |= EntityFlags.DontSave;
            _generators[OutputEntity] = this;
            OutputEntity.AddComponent<RigidBody>();
            sink.PlacementsBegin(OutputEntity);
            return true;
        }

        /// <summary>A restored turn, part two, once its cells are ended: what a run says when it is done. Main thread.</summary>
        internal void RestoreEnd()
        {
            Debug.Log($"[PCG] '{Entity?.Name}' restored '{Graph?.Name}' (tick {Engine.TickCount}): {Freefall.World.WorldCells.RecordsOf(this)} records in the world cells.");
            using (_outputChangedMarker.Auto())
            {
                _reached = Reached();
                PCGScheduler.SetReader(this, ReadsScene);
                PCGScheduler.OutputChanged(this, _reachedBeforeRestore.Union(_reached));
                _reachedBeforeRestore = OutputArea.None;
            }
            MessageDispatcher.Send(EngineMsg.PCGExecuted, this);
        }

        /// <summary>Whether the entity is a PCG component's output container.</summary>
        internal static bool IsOutput(Entity? entity) => entity != null && _generators.ContainsKey(entity);

        /// <summary>
        /// Diagnostics: add the number of points each node put out to the execution log line, to see which
        /// node behaves differently between two runs. Set FREEFALL_PCG_TRACE=1 before starting the editor.
        /// </summary>
        public static bool TraceNodes = Environment.GetEnvironmentVariable("FREEFALL_PCG_TRACE") == "1";

        private string DescribeNodeOutputs()
        {
            var text = new System.Text.StringBuilder();
            foreach (var node in Graph.Nodes)
            {
                foreach (var port in node.Outputs)
                {
                    if (port.Field.GetValue(node) is not SamplePointSet points) continue;
                    if (text.Length > 0) text.Append(", ");
                    text.Append(node.ID).Append(':').Append(node.GetType().Name).Append('=').Append(points.Count);
                }
            }
            return text.ToString();
        }

        /// <summary>
        /// Request a regeneration. Runs once via PCGScheduler, however many changes arrive before it does.
        /// </summary>
        public void Invalidate() => PCGScheduler.Request(this);

        /// <summary>
        /// Destroy all previously spawned output entities.
        /// </summary>
        public void DestroyOutput()
        {
            Freefall.World.WorldCells.Clear(this);
            PCGScheduler.SetReader(this, false);
            _reached = OutputArea.None;
            if (OutputEntity == null) return;

            _generators.Remove(OutputEntity);
            OutputEntity.Destroy();
            OutputEntity = null;
        }

        /// <summary>True once the graph has run and its output (possibly empty) is in the scene.</summary>
        [System.ComponentModel.Browsable(false)]
        public bool HasOutput => OutputEntity != null;

        /// <summary>The container of the last run's output (a new one per run), or null.</summary>
        internal Entity? Output => OutputEntity;

        // ── Order and visibility between components ──

        /// <summary>The PCG component an entity was spawned by, or null (authored, or built by something else).</summary>
        public static PCGComponent? GeneratorOf(Entity? entity)
        {
            if (_generators.Count == 0) return null;

            for (var t = entity?.Transform; t != null; t = t.Parent)
                if (t.Entity != null && _generators.TryGetValue(t.Entity, out var generator))
                    return generator;
            return null;
        }

        /// <summary>
        /// What of other generators' output the graph reads, which is when it runs. 0: nothing (a rock dress, a forest).
        /// 1: only what stage 0 put out (a node that is <see cref="IReadsFirstStage"/>: a wood that keeps off the rock).
        /// 2: the scene at large (ExcludeObstacles, MeshProjection onto generated geometry: roadside shrubs keeping
        /// clear of trees). Two stages were not enough: a wood that reads rock had to run after the rock and still
        /// before everything that keeps clear of its trees (2026-11-30).
        /// </summary>
        public int ReadStage
        {
            get
            {
                // Asked for every obstacle a graph looks at: remembered per graph and node count
                if (Graph != _readsSceneGraph || (Graph?.Nodes.Count ?? 0) != _readsSceneNodes)
                {
                    _readsSceneGraph = Graph;
                    _readsSceneNodes = Graph?.Nodes.Count ?? 0;
                    _readStage = 0;
                    if (Graph != null)
                        foreach (var node in Graph.Nodes)
                        {
                            if (node is ExcludeObstacles or MeshProjection { IgnoreGenerated: false })
                            {
                                _readStage = 2;
                                break;
                            }
                            if (node is IReadsFirstStage) _readStage = 1;
                        }
                }
                return _readStage;
            }
        }

        /// <summary>
        /// The graph tests its points against other content of the scene, so what it puts out depends on what other
        /// components put out.
        /// </summary>
        internal bool ReadsScene => ReadStage > 0;

        private PCGGraph? _readsSceneGraph;
        private int _readsSceneNodes = -1;
        private int _readStage;

        /// <summary>
        /// The one order all PCG components run in: by <see cref="ReadStage"/> (those that read nothing, then those
        /// that read only these, then those that read the scene at large), each stage by entity UID — fixed, and the
        /// same in every session. Negative if <paramref name="a"/> runs before <paramref name="b"/>.
        /// </summary>
        public static int CompareOrder(PCGComponent a, PCGComponent b)
        {
            int byKind = a.ReadStage.CompareTo(b.ReadStage);
            if (byKind != 0) return byKind;

            ulong ua = a.Entity?.UID ?? 0, ub = b.Entity?.UID ?? 0;
            return ua != ub ? ua.CompareTo(ub) : a.UID.CompareTo(b.UID);
        }

        /// <summary>
        /// Whether this component's graph takes a scene entity into account. Output of PCG components that run
        /// after this one never counts, even while it happens to be in the scene (left over from an earlier
        /// run): otherwise the result would depend on which component last ran when.
        /// </summary>
        public bool Sees(Entity? entity)
        {
            var generator = GeneratorOf(entity);
            return generator == null || Sees(generator);
        }

        /// <summary>Whether another generator's output (its entities or its world cells' records) counts for this one: it
        /// runs before, and for a component of the second stage it is of the first (a wood reads the rock, never another
        /// wood: otherwise one wood's change would send every wood after it to regenerate).</summary>
        public bool Sees(PCGComponent generator) => generator != this && CompareOrder(generator, this) < 0
                                                    && (ReadStage != 1 || generator.ReadStage == 0);

        /// <summary>World XZ area this component works in. False if it has no spline: then it may be anywhere.</summary>
        internal bool TryGetRegion(out Vector2 min, out Vector2 max)
        {
            var spline = Entity?.GetComponentInChildren<Spline>();
            if (spline != null && spline.TryGetWorldBoundsXZ(RegionPadding, out min, out max))
                return true;

            min = max = default;
            return false;
        }

        // ── Lifecycle ──

        public override void Destroy()
        {
            MessageDispatcher.RemoveListener(EngineMsg.SplineChanged, OnSplineChanged);
            MessageDispatcher.RemoveListener(EngineMsg.GraphChanged, OnGraphChanged);
            MessageDispatcher.RemoveListener(EngineMsg.TerrainHeightsChanged, OnTerrainHeightsChanged);
            MessageDispatcher.RemoveListener(EngineMsg.TerrainPaintChanged, OnTerrainPaintChanged);
            PCGScheduler.Cancel(this);
            RemoveOutput();
            base.Destroy();
        }

        // The output goes away for good: later components that kept clear of it regenerate
        private void RemoveOutput()
        {
            if (OutputEntity == null) return;

            PCGScheduler.OutputChanged(this, _reached.Union(Reached()));
            DestroyOutput();
        }

        protected override void Awake()
        {
            MessageDispatcher.AddListener(EngineMsg.SplineChanged, OnSplineChanged);
            MessageDispatcher.AddListener(EngineMsg.GraphChanged, OnGraphChanged);
            MessageDispatcher.AddListener(EngineMsg.TerrainHeightsChanged, OnTerrainHeightsChanged);
            MessageDispatcher.AddListener(EngineMsg.TerrainPaintChanged, OnTerrainPaintChanged);

            // Queued, not run here: components wake in no particular order, and at load before the terrain
            // heights are there. PCGScheduler runs them at the end of the frame, in order.
            if (ExecuteOnAwake && Graph != null)
                Invalidate();
        }

        /// <summary>Inspector / command-server edits (Graph, ExecuteOnAwake) re-run the graph.</summary>
        public override void OnMemberChanged()
        {
            if (Graph != null) Invalidate();
            else
            {
                PCGScheduler.Cancel(this);
                RemoveOutput();
            }
        }

        // TerrainProjection samples the CPU HeightField, which can be stale at load until the GPU bake is read
        // back (see RuntimeMesh). Re-run so projected output lands on the real surface.
        private void OnTerrainHeightsChanged(Message msg)
        {
            if (Graph == null || OutputEntity == null) return;

            // Heights changed somewhere else on the terrain: this component's output is still right
            if (msg.Data is TerrainHeightsChange { All: false } change
                && TryGetRegion(out var min, out var max) && !change.Overlaps(min, max))
                return;

            foreach (var node in Graph.Nodes)
                if (node is TerrainProjection or BankFrame or SeatOnGround or MeshProjection { IncludeTerrain: true }) { Invalidate(); return; }
        }

        // A splat stamp moved, changed or went: graphs that keep clear of painted ground (ExcludeStamps) around it
        // regenerate. Its own stamp's edits come as SplineChanged / member changes of this entity anyway.
        private void OnTerrainPaintChanged(Message msg)
        {
            if (Graph == null || OutputEntity == null) return;
            if (msg.Data is TerrainHeightsChange { All: false } change
                && TryGetRegion(out var min, out var max) && !change.Overlaps(min, max))
                return;

            if (ReadsPaint) Invalidate();
        }

        /// <summary>The graph keeps clear of painted ground (an <see cref="ExcludeStamps"/> node): what it puts out hangs on the
        /// splat stamps round it.</summary>
        internal bool ReadsPaint
        {
            get
            {
                if (Graph == null) return false;
                foreach (var node in Graph.Nodes)
                    if (node is ExcludeStamps) return true;
                return false;
            }
        }

        private void OnSplineChanged(Message msg)
        {
            if (msg.Data is not Spline spline) return;
            if (!IsDescendant(spline.Entity)) return;
            Invalidate();
        }

        private bool IsDescendant(Entity other)
        {
            var t = other?.Transform;
            while (t != null)
            {
                if (t.Entity == Entity) return true;
                t = t.Parent;
            }
            return false;
        }

        private void OnGraphChanged(Message msg)
        {
            if (msg.Data != Graph) return; // not our graph
            _readsSceneNodes = -1;         // a node setting may have changed what the graph reads
            PCGScheduler.OrderChanged();   // and so where it stands in the order
            Invalidate();
        }

        /// <summary>
        /// What takes the placed prefabs instead of instances: an enabled component on this entity that is a sink of its
        /// own, else the world cells when <see cref="Cells"/> is on, else nothing (they are instantiated).
        /// </summary>
        private IPlacementSink? PlacementSink()
        {
            foreach (var component in Entity.Components)
                if (component is IPlacementSink sink && component.Enabled)
                    return sink;
            if (Cells) return _cellSink ??= new Freefall.World.WorldCells.Sink(this, () => Far, () => Ring);
            return null;
        }

        /// <summary>
        /// Inject this entity's components as context for graph nodes.
        /// </summary>
        private void InjectContext(IPlacementSink? sink)
        {
            Spline spline = Entity.GetComponentInChildren<Spline>();

            foreach (var node in Graph.Nodes)
            {
                if (node is SplineSampler sampler && spline != null)
                {
                    sampler.Spline = spline;
                    // Its points, if they were sampled ahead with the generators about to run (PCGAhead)
                    sampler.Ahead = sampler.WorksAhead ? Freefall.PCG.PCGAhead.Take(this, sampler, spline, Graph.SeedFor(node, Seed)) : null;
                }

                if (node is SpawnPrefab spawner)
                {
                    spawner.SpawnParent = OutputEntity;
                    spawner.Sink = sink;
                    spawner.Spline = spline;
                }

                if (node is ExcludeObstacles exclude)
                {
                    exclude.IgnoreRoot = OutputEntity;
                    exclude.Owner = this;
                }

                if (node is ExcludeStamps excludeStamps)
                    excludeStamps.IgnoreEntity = Entity;

                if (node is IReadsFirstStage firstStageReader)
                    firstStageReader.Owner = this;

                if (node is IGeneratorNode generatorNode)
                    generatorNode.Generator = this;

                // Its run, if it was worked out ahead with the generators about to run (PCGAhead)
                if (node is IWorksAhead worksAhead)
                    worksAhead.Ahead = Freefall.PCG.PCGAhead.TakeNode(this, node);

                if (node is MeshProjection meshProjection)
                {
                    meshProjection.IgnoreRoot = OutputEntity;
                    meshProjection.Owner = this;
                }

                // Points are local to this entity; nodes testing them against world data need the transform.
                if (node is IWorldSpaceNode worldNode)
                    worldNode.WorldMatrix = Transform?.Matrix ?? System.Numerics.Matrix4x4.Identity;
            }
        }
    }
}
