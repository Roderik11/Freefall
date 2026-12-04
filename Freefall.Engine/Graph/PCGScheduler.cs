using System;
using System.Collections.Generic;
using System.Threading;
using Freefall.Base;
using Freefall.Components;

namespace Freefall.PCG
{
    /// <summary>
    /// Runs PCG regeneration. Everything that wants a component to regenerate (waking up, spline, graph, terrain
    /// heights, member edits, another component's new output) calls PCGComponent.Invalidate(), which queues it
    /// here; each queued component runs at most once per frame, and not at all while an edit is in progress
    /// (gizmo drag, inspector drag, a multi-step build) or while terrain heights are still on their way.
    ///
    /// Queued components always run in PCGComponent.CompareOrder, whatever order they were queued in, and a
    /// component that has run queues the later ones around it that read the scene. So a component is always
    /// run again after everything it depends on, and the scene ends up the same whichever change came first.
    ///
    /// PCGComponent.Execute() stays immediate and takes the component out of the queue.
    /// Main thread only, except BeginHold / EndHold.
    /// </summary>
    public static class PCGScheduler
    {
        // The queue, and the same in CompareOrder: sorted again only when something was added or a queued component's
        // stage may have changed, never per pick (a load queues ~3,600 generators: picking each by a scan of all was
        // quadratic). The sorted list may hold components no longer queued; the cursor passes over those at its front.
        private static readonly HashSet<PCGComponent> _dirty = new();
        private static readonly List<PCGComponent> _sorted = new();
        private static int _sortedFrom;
        private static bool _sortStale;
        private static readonly HashSet<PCGComponent> _ranThisFlush = new();

        // Components that read other generators' output and have output of their own: what OutputChanged looks through
        private static readonly HashSet<PCGComponent> _readers = new();
        private static readonly List<Func<bool>> _holdConditions = new();
        private static int _holds;

        // Frames the queue has been waiting for terrain heights. Past the limit it stops waiting, until heights
        // do arrive: a terrain that is never drawn, or has nothing to bake, never reads any back.
        private static int _terrainWaitFrames;
        private static bool _terrainGaveUp;
        private const int MaxTerrainWaitFrames = 300;

        // Debounce: queued components run only once no request has come from outside a run for this long. Edits
        // that arrive as separate calls a few frames apart (MCP / REST property sets, inspector field edits) would
        // otherwise each regenerate everything they touch, a whole town's or forest's PCG per call.
        private const double QuietSeconds = 0.4;
        private static long _lastRequest;
        private static bool _flushing;

        private static readonly ProfilerMarker _flushMarker = ProfilerMarker.Get("PCG");

        /// <summary>The components queued (a load's PCGCache works out their keys).</summary>
        internal static IReadOnlyCollection<PCGComponent> Pending => _dirty;

        /// <summary>Components waiting to regenerate.</summary>
        public static int PendingCount => _dirty.Count;

        private static bool _paused;
        private static int _explicitRuns;

        /// <summary>
        /// PCG regeneration paused editor-wide (MCP <c>pcg_pause</c>), for bulk edits such as placing hundreds of terrain
        /// stamps: every change still queues the components it touches, but nothing runs, not even a direct
        /// <see cref="PCGComponent.Execute"/>, until it is set back to false. Then the queue runs once, in order, as after
        /// any edit. A scene load (a new scene, play and stop included) resumes it, and its own Generating step ignores it.
        /// </summary>
        public static bool Paused
        {
            get => _paused;
            set
            {
                if (_paused == value) return;
                _paused = value;
                if (value)
                    Debug.LogAlways("[PCG] Regeneration paused: changes queue the components they touch until it is resumed.");
                else
                {
                    Debug.LogAlways($"[PCG] Regeneration resumed: {_dirty.Count} queued component(s) regenerate.");
                    _lastRequest = 0;   // no quiet time to wait: the edits are over
                }
            }
        }

        /// <summary>A run asked for now is queued instead: paused, outside a load's own Generating step and an explicit run.</summary>
        internal static bool DeferringForPause => _paused && _explicitRuns == 0 && !_loadRunning;

        /// <summary>
        /// Run <paramref name="run"/> with the pause lifted for its own direct <see cref="PCGComponent.Execute"/> calls (the
        /// <c>pcg_execute</c> command: a run asked for by name). What those runs queue still waits for the resume.
        /// </summary>
        public static void RunExplicitly(Action run)
        {
            _explicitRuns++;
            try { run(); }
            finally { _explicitRuns--; }
        }

        static PCGScheduler()
        {
            // A pause belongs to the edits in one scene: the next scene (or play mode, or Stop) generates as usual
            SceneManager.LoadStarted += _ =>
            {
                // The old scene's components are not held on to by the sorted queue or the readers
                _sorted.Clear();
                _sortedFrom = 0;
                _sortStale = true;
                _readers.Clear();
                Freefall.Components.TerrainRenderer.ReleaseBakeHolds();     // a load's bakes are never held either
                if (_paused)
                {
                    Debug.LogAlways("[PCG] Scene load: regeneration resumed.");
                    _paused = false;
                }
            };
        }

        public static void Request(PCGComponent component)
        {
            if (_dirty.Add(component)) _sortStale = true;
            // A run queueing the components after it is part of the same change: it does not restart the wait
            if (!_flushing)
                _lastRequest = System.Diagnostics.Stopwatch.GetTimestamp();
        }

        public static void Cancel(PCGComponent component) => _dirty.Remove(component);

        /// <summary>A component's <see cref="PCGComponent.ReadStage"/> may have changed (its graph did): the queue is sorted again.</summary>
        internal static void OrderChanged() => _sortStale = true;

        // The queue in CompareOrder, from the first component still queued
        private static List<PCGComponent> Sorted()
        {
            if (_dirty.Count == 0)
            {
                // Nothing queued: what was sorted is let go (a load's ~3,600 generators until the next request)
                _sorted.Clear();
                _sortedFrom = 0;
                _sortStale = false;
                return _sorted;
            }
            if (_sortStale)
            {
                _sorted.Clear();
                _sorted.AddRange(_dirty);
                _sorted.Sort(PCGComponent.CompareOrder);
                _sortedFrom = 0;
                _sortStale = false;
            }
            while (_sortedFrom < _sorted.Count && !_dirty.Contains(_sorted[_sortedFrom])) _sortedFrom++;
            if (_sortedFrom > 1024 && _sortedFrom > _sorted.Count / 2)
            {
                _sorted.RemoveRange(0, _sortedFrom);
                _sortedFrom = 0;
            }
            return _sorted;
        }

        // The first queued component in the order that `skip` does not hold (it ran already this flush or round), or null
        private static PCGComponent? NextQueued(HashSet<PCGComponent> skip)
        {
            var sorted = Sorted();
            for (int i = _sortedFrom; i < sorted.Count; i++)
            {
                var c = sorted[i];
                if (_dirty.Contains(c) && !skip.Contains(c)) return c;
            }
            return null;
        }

        /// <summary>
        /// Keep queued components waiting for as long as the condition returns true (e.g. "a gizmo handle is
        /// being dragged"). The condition is dropped the first time it returns false.
        /// </summary>
        public static void HoldWhile(Func<bool> condition)
        {
            if (!_holdConditions.Contains(condition))
                _holdConditions.Add(condition);
        }

        /// <summary>Keep queued components waiting until the matching EndHold. Callable from any thread.</summary>
        public static void BeginHold() => Interlocked.Increment(ref _holds);

        public static void EndHold() => Interlocked.Decrement(ref _holds);

        /// <summary>
        /// A terrain of the scene has no CPU heights yet, or new ones coming (bake or readback outstanding).
        /// A graph run now would project onto flat ground or onto heights about to be replaced, so runs wait.
        /// </summary>
        public static bool TerrainHeightsPending => !_terrainGaveUp && AnyTerrainPending();

        private static bool AnyTerrainPending()
        {
            foreach (var terrain in ComponentCache<TerrainRenderer>.All)
                if (terrain.HeightsPending) return true;
            return false;
        }

        /// <summary>Once per frame: run what is queued unless an edit is still in progress.</summary>
        public static void Update()
        {
            for (int i = _holdConditions.Count - 1; i >= 0; i--)
                if (!_holdConditions[i]())
                    _holdConditions.RemoveAt(i);

            bool terrainPending = AnyTerrainPending();
            if (!terrainPending)
            {
                _terrainWaitFrames = 0;
                _terrainGaveUp = false;
            }

            if (_dirty.Count == 0 || _paused) return;
            if (_holdConditions.Count > 0 || Volatile.Read(ref _holds) > 0) return;
            if (System.Diagnostics.Stopwatch.GetElapsedTime(_lastRequest).TotalSeconds < QuietSeconds) return;

            if (terrainPending && !_terrainGaveUp)
            {
                if (++_terrainWaitFrames <= MaxTerrainWaitFrames) return;

                _terrainGaveUp = true;
                Debug.LogWarning("PCG", "Terrain heights did not arrive; running PCG graphs without them.");
            }

            Flush();
        }

        /// <summary>
        /// Run everything queued now, ignoring edit holds (e.g. before showing a freshly loaded level).
        /// Components still waiting for terrain heights stay queued.
        /// </summary>
        public static void Flush()
        {
            if (_dirty.Count == 0 || DeferringForPause) return;
            using var _ = _flushMarker.Auto(_dirty.Count);

            // A run queues the later components around it; those are picked up below, in order. A component
            // queued again after it ran here (a message sent by a run, missing terrain heights) waits for the
            // next frame, so this always ends.
            _ranThisFlush.Clear();
            ObstacleCache.BeginBatch();
            try
            {
                while (true)
                {
                    var next = NextQueued(_ranThisFlush);
                    if (next == null) break;

                    _ranThisFlush.Add(next);
                    _dirty.Remove(next);
                    if (!next.IsDestroyed)
                    {
                        if (!PCGAhead.Covers(next)) PCGAhead.Prepare(Upcoming(next, _ranThisFlush), Queued(next, _ranThisFlush));
                        next.Execute();
                    }
                }
            }
            finally
            {
                ObstacleCache.EndBatch();
                PCGAhead.Clear();
            }
            _ranThisFlush.Clear();
        }

        private static readonly List<PCGComponent> _upcoming = new();
        private static readonly List<PCGComponent> _queued = new();

        // Every generator still to run in this flush or load, `first` among them, in no order: the nodes that work ahead
        // are worked out for all of them at once (PCGAhead)
        private static List<PCGComponent> Queued(PCGComponent first, HashSet<PCGComponent> ran)
        {
            _queued.Clear();
            _queued.Add(first);
            foreach (var component in _dirty)
                if (!component.IsDestroyed && !ran.Contains(component) && component != first && !PCGCache.WillRestore(component))
                    _queued.Add(component);
            return _queued;
        }

        // The generators about to run: `first`, whose turn it is, and those queued behind it in the order, a PCGAhead
        // chunk in all. Their area samplers are worked out side by side before the first of them runs.
        private static List<PCGComponent> Upcoming(PCGComponent first, HashSet<PCGComponent> ran)
        {
            _upcoming.Clear();
            _upcoming.Add(first);
            var sorted = Sorted();
            for (int i = _sortedFrom; i < sorted.Count && _upcoming.Count < PCGAhead.Chunk; i++)
            {
                var component = sorted[i];
                if (_dirty.Contains(component) && !component.IsDestroyed && !ran.Contains(component) && component != first
                    && !PCGCache.WillRestore(component))
                    _upcoming.Add(component);
            }
            return _upcoming;
        }

        /// <summary>
        /// A scene load's PCG slice: what is queued, in order, until <paramref name="deadline"/> (a Stopwatch timestamp);
        /// true once the queue is empty. Like <see cref="Flush"/> (edit holds and the quiet time do not apply), but it can
        /// stop between components: <paramref name="ran"/> carries over between slices, and a component queued again after
        /// it ran waits for the next round, as it would wait for the next frame's flush. Returns at once while terrain
        /// heights are on their way. Run it inside an ObstacleCache batch.
        /// </summary>
        internal static bool RunQueued(long deadline, HashSet<PCGComponent> ran, Action<PCGComponent, double>? executed = null)
        {
            if (_dirty.Count == 0) return true;
            using var _ = _flushMarker.Auto(_dirty.Count);
            _loadRunning = true;
            try
            {
                while (_dirty.Count > 0)
                {
                    if (TerrainHeightsPending) return false;

                    var next = NextQueued(ran);
                    if (next == null)
                    {
                        ran.Clear();   // all that is left ran already: a new round
                        continue;
                    }

                    ran.Add(next);
                    _dirty.Remove(next);
                    LastRun = next;
                    if (!next.IsDestroyed && PCGCache.IsHit(next))
                    {
                        // Its placements from an earlier load (nothing it reads changed), with those of the generators right
                        // after it in the order that are put back as well, together: their cells worked out on the workers
                        var batch = HitsFrom(next, ran);
                        foreach (var c in batch)
                        {
                            ran.Add(c);
                            _dirty.Remove(c);
                        }
                        LastRun = batch[^1];
                        foreach (var c in PCGCache.RestoreBatch(batch))
                        {
                            // What could not be put back runs, in the order
                            if (!PCGAhead.Covers(c)) PCGAhead.Prepare(Upcoming(c, ran), Queued(c, ran));
                            long start = System.Diagnostics.Stopwatch.GetTimestamp();
                            c.Execute();
                            executed?.Invoke(c, System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalMilliseconds);
                        }
                    }
                    else if (!next.IsDestroyed && !PCGCache.TryRestore(next))   // a reader's reads checked in its turn
                    {
                        // What is sampled ahead waits over the slices of a load: each result is checked against its
                        // outline when it is taken
                        if (!PCGAhead.Covers(next)) PCGAhead.Prepare(Upcoming(next, ran), Queued(next, ran));
                        long start = System.Diagnostics.Stopwatch.GetTimestamp();
                        next.Execute();
                        executed?.Invoke(next, System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalMilliseconds);
                    }
                    if (System.Diagnostics.Stopwatch.GetTimestamp() >= deadline) break;
                }
            }
            finally
            {
                _loadRunning = false;
            }
            if (_dirty.Count == 0) PCGAhead.Clear();
            return _dirty.Count == 0;
        }

        private static bool _loadRunning;

        // `first` (put back from the cache) and the queued generators right after it in the order that are put back too, up
        // to PCGCache.BatchMax: none of them reads another's output (a first-stage reader reads only the stage before)
        private static List<PCGComponent> HitsFrom(PCGComponent first, HashSet<PCGComponent> ran)
        {
            var batch = new List<PCGComponent> { first };
            var sorted = Sorted();
            for (int i = _sortedFrom; i < sorted.Count && batch.Count < PCGCache.BatchMax; i++)
            {
                var c = sorted[i];
                if (!_dirty.Contains(c) || c.IsDestroyed || ran.Contains(c) || c == first) continue;
                if (c.ReadStage != first.ReadStage || !PCGCache.IsHit(c)) break;
                batch.Add(c);
            }
            return batch;
        }

        /// <summary>
        /// A scene load is in progress and this is not its Generating step: PCGComponent.Execute() queues instead of
        /// running, so that PCG runs once, in order, inside the load's obstacle batch.
        /// </summary>
        internal static bool DeferringForLoad => !_loadRunning && SceneManager.IsLoading;

        /// <summary>The component <see cref="RunQueued"/> ran last (for a progress line).</summary>
        internal static PCGComponent? LastRun { get; private set; }

        /// <summary>Stop waiting for terrain heights that do not come (a terrain nothing draws), as Update does after a while.</summary>
        internal static void StopWaitingForTerrain()
        {
            if (_terrainGaveUp) return;
            _terrainGaveUp = true;
            Debug.LogWarning("PCG", "Terrain heights did not arrive; running PCG graphs without them.");
        }

        /// <summary>
        /// Run every PCG component of the scene now, in order. <paramref name="executed"/> is called after each
        /// run with the time it took in milliseconds.
        /// </summary>
        public static void ExecuteAll(Action<PCGComponent, double>? executed = null)
        {
            var components = new List<PCGComponent>();
            foreach (var component in ComponentCache<PCGComponent>.All)
                if (!component.IsDestroyed && component.Graph != null)
                    components.Add(component);
            components.Sort(PCGComponent.CompareOrder);

            var sw = System.Diagnostics.Stopwatch.StartNew();
            ObstacleCache.BeginBatch();
            try
            {
                for (int i = 0; i < components.Count; i++)
                {
                    var component = components[i];
                    if (!PCGAhead.Covers(component))
                    {
                        _upcoming.Clear();
                        for (int j = i; j < components.Count && j < i + PCGAhead.Chunk; j++) _upcoming.Add(components[j]);
                        _queued.Clear();
                        for (int j = i; j < components.Count; j++) _queued.Add(components[j]);
                        PCGAhead.Prepare(_upcoming, _queued);
                    }
                    double start = sw.Elapsed.TotalMilliseconds;
                    component.Execute();
                    executed?.Invoke(component, sw.Elapsed.TotalMilliseconds - start);
                }
            }
            finally
            {
                ObstacleCache.EndBatch();
                PCGAhead.Clear();
            }
        }

        /// <summary>
        /// A component's output changed (it ran, or went away). Components that run after it, read the scene and work
        /// where its output reached, before or now (<paramref name="reached"/>: its area and everything its output stands
        /// on, a rock mass's far side included), took the old output into account: queue them.
        /// </summary>
        internal static void OutputChanged(PCGComponent source, in OutputArea reached)
        {
            foreach (var other in _readers)   // Request touches only the queue
            {
                // A component that has not run yet depends on nothing; it runs when it is asked to
                if (other == source || other.IsDestroyed || !other.HasOutput || !other.ReadsScene) continue;
                if (PCGComponent.CompareOrder(source, other) >= 0) continue;
                // A component of the second stage reads the first stage only (PCGComponent.Sees)
                if (other.ReadStage == 1 && source.ReadStage != 0) continue;

                if (!reached.Everywhere && other.TryGetRegion(out var otherMin, out var otherMax) && !reached.Overlaps(otherMin, otherMax))
                    continue;

                Request(other);
            }
        }

        /// <summary>Whether the component reads other generators' output and has output of its own now (after a run or a
        /// restore, and when its output goes): OutputChanged looks only through those.</summary>
        internal static void SetReader(PCGComponent component, bool reader)
        {
            if (reader) _readers.Add(component);
            else _readers.Remove(component);
        }
    }

    /// <summary>The world XZ a generator's output reached, or everywhere (a generator without a spline).</summary>
    internal readonly struct OutputArea
    {
        public readonly System.Numerics.Vector2 Min, Max;
        public readonly bool Everywhere;

        public OutputArea(System.Numerics.Vector2 min, System.Numerics.Vector2 max, bool everywhere)
        {
            Min = min;
            Max = max;
            Everywhere = everywhere;
        }

        public static OutputArea None => new(new System.Numerics.Vector2(float.MaxValue), new System.Numerics.Vector2(float.MinValue), false);
        public static OutputArea All => new(default, default, true);

        public OutputArea Union(in OutputArea other) =>
            Everywhere || other.Everywhere ? All
            : new OutputArea(System.Numerics.Vector2.Min(Min, other.Min), System.Numerics.Vector2.Max(Max, other.Max), false);

        public bool Overlaps(System.Numerics.Vector2 min, System.Numerics.Vector2 max) =>
            Everywhere || !(max.X < Min.X || min.X > Max.X || max.Y < Min.Y || min.Y > Max.Y);
    }
}
