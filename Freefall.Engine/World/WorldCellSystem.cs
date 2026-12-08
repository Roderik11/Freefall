using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.Numerics;
using Freefall.Base;
using Freefall.Components;
using Freefall.Graphics;
using static Freefall.World.WorldCells;

namespace Freefall.World
{
    /// <summary>
    /// Keeps the world cells' tiers by the viewers' and the camera's distance, within
    /// <see cref="EngineSettings.WorldCellsBudgetMs"/> a frame. By true distance since 2026-11-28: a viewer or a camera
    /// high over a cell is not near it.
    /// Every 0.25 s it looks at the active slices and the grid squares within reach of the viewers
    /// (<see cref="Vicinity.Viewers"/>, else the camera) and of the camera, never at the whole map:
    /// <list type="bullet">
    /// <item>a viewer within <see cref="EngineSettings.WorldCellsNear"/> (left 15 % further out): a slice's entities, nearest first;</item>
    /// <item>the camera within a group's ring (its kind's far tier distance and band, or where the GPU stops drawing it if
    /// nearer, <see cref="WorldCells.RingOf"/>) and a margin: the group's instances;</item>
    /// <item>beyond: the far form alone.</item>
    /// </list>
    /// A slice whose entities are made keeps its groups' instances two more frames, until the entities draw: they draw
    /// the same meshes, so the swap shows nothing.
    ///
    /// <para><b>A look costs by what changed</b> (2026-11-28; it took 6 ms four times a second with the camera standing
    /// still in TestWorld, 1.86 M records: every slice within the longest rings, 4 km, had its nine or so groups'
    /// rings worked out again). It is not made while no viewer moved <see cref="MovedEnough"/> metres, no slices came
    /// or went and the rings are what they were, at most <see cref="LookAtLeastEvery"/> seconds long. A slice's
    /// groups are not walked while the camera's distance stays between the rings the last walk found
    /// (<c>Slice.StableFrom</c>/<c>StableTo</c>). The slices wanted from far (rocks, logs, bushes) are found through
    /// squares of cells (<c>WorldCells.LongSquares</c>), a square out of reach passed by.</para>
    /// </summary>
    [UpdateInEditor]
    [UpdateAfter(typeof(ScriptGroup))]
    public sealed class WorldCellSystem : EntitySystem
    {
        /// <summary>Groups whose instances go in a frame or two.</summary>
        internal static readonly List<Group> Dropping = new();

        private const float LookEvery = 0.25f;
        // Metres a viewer or the camera moves before the next look is worth making: little beside the 128 m a ring's margin
        // allows between two looks and the 30 m between a near cell's coming and going. On foot that is a look every
        // second or two, in flight every LookEvery.
        private const float MovedEnough = 8f;
        private const float LookAtLeastEvery = 2f;     // seconds: a look whatever moved, should anything not have said it changed
        private const float RingMargin = 128f;   // the camera may move this far between two looks before a cell it fades in lacks instances
        private const float Leave = 1.15f;       // what is made goes again this much further out
        private const float CopiesPerMsAwake = 200f;   // copies whose colliders a cell's body makes in a millisecond when it wakes (play)

        /// <summary>
        /// Cells still to spawn or to make instances of after the last update: 0 when what
        /// the last look wanted is all there (the world map's bake waits for it). The look itself comes every 0.25 s.
        /// </summary>
        public static int Queued { get; private set; }

        /// <summary>Looks made so far. The world map's bake waits for one made after it moved the camera.</summary>
        public static int Looks { get; private set; }

        /// <summary>Looks not made because nothing had moved or changed, and what the last one made took and visited.</summary>
        public static int LooksSkipped { get; private set; }
        public static double LastLookMs { get; private set; }
        public static double WorstLookMs { get; private set; }
        public static int LastLookSlices { get; private set; }
        public static int LastLookWalked { get; private set; }
        public static int LastLookSquaresPassed { get; private set; }

        private static bool s_lookNow;

        /// <summary>
        /// The next update looks round the camera at once instead of at the next 0.25 s: after the camera jumps (the world
        /// map's bake moves it from chunk to chunk), so <see cref="Queued"/> speaks of the new place a frame later.
        /// </summary>
        public static void LookNow() => s_lookNow = true;

        private float _sinceLook = LookEvery;
        private bool _farTierOn;
        private int _stamp;
        private readonly List<(Slice Slice, float Distance)> _toSpawn = new();
        private readonly List<Slice> _toDespawn = new();
        private readonly List<(Group Group, float Distance)> _toInstance = new();
        private readonly List<Group> _toDrop = new();
        private readonly List<Vector3> _viewers = new();
        private readonly List<Vector3> _lookedFrom = new();   // the viewers and the camera of the last look made
        private int _lookedKey;                                // and the rings' key it was made with
        private float _sinceMadeLook;
        private readonly List<Slice> _candidates = new();

        // Where its frame goes, in the profiler
        private static readonly ProfilerMarker s_lookMarker = ProfilerMarker.Get("Cells look");
        private static readonly ProfilerMarker s_despawnMarker = ProfilerMarker.Get("Cells despawn");
        private static readonly ProfilerMarker s_dropMarker = ProfilerMarker.Get("Cells instances drop");
        private static readonly ProfilerMarker s_instanceMarker = ProfilerMarker.Get("Cells instances add");
        private static readonly ProfilerMarker s_spawnMarker = ProfilerMarker.Get("Cells spawn");

        public override void Update()
        {
            long start = Stopwatch.GetTimestamp();

            // A server draws nothing: no far tier, no impostors, no far forest (WorldCells has no far forms there)
            if (Engine.IsClient)
            {
                // The shaders' far tier is on while any owner keeps records, or a tree outside the cells has an impostor
                if (OwnerCount > 0 || LooseTrees.Count > 0)
                {
                    if (FarTier.HeldOffWithin > 0f) FarTier.Band = 0f;
                    else if (!_farTierOn || FarTier.Band <= 0) FarTier.Band = FarTier.DefaultBand;
                    _farTierOn = true;
                }
                else if (_farTierOn)
                {
                    FarTier.Band = 0;
                    _farTierOn = false;
                }

                Impostors.Pump();   // compressed atlases the workers finished, in place of the captures' own
            }
            ApplyMoves();   // spawners whose output moved: their records' cells where it stands now
            if (Engine.IsClient)
                LooseTrees.Update();   // trees that are no records: their far forest trees, if any came, went or moved

            // Instances of slices spawned two frames ago go: their entities draw by now
            for (int i = Dropping.Count - 1; i >= 0; i--)
            {
                var g = Dropping[i];
                if (!g.Slice.Gone && g.DropInstancesIn > 0 && --g.DropInstancesIn == 0) RemoveInstances(g);
                if (g.Slice.Gone || g.DropInstancesIn <= 0)
                {
                    Dropping[i] = Dropping[^1];
                    Dropping.RemoveAt(Dropping.Count - 1);
                }
            }

            if (OwnerCount == 0) return;

            // Real time: the camera moves while the game clock stands still (a pause, slow motion, a stopped clock)
            _sinceLook += Time.RealDelta;
            _sinceMadeLook += Time.RealDelta;
            if (_sinceLook >= LookEvery || s_lookNow)
            {
                _sinceLook = 0;
                if (s_lookNow || LookWanted())
                {
                    s_lookNow = false;
                    long t0 = Stopwatch.GetTimestamp();
                    using (s_lookMarker.Auto()) Look();
                    LastLookMs = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
                    if (Looks > 4) WorstLookMs = Math.Max(WorstLookMs, LastLookMs);   // not the first ones after a load
                    Looks++;
                }
                else LooksSkipped++;
            }

            // Within the budget: what left first, then instances for the nearest, then entities for the nearest. At least
            // one thing a frame; a slice holds at most WorldCells.MaxSliceRecords, so one is never far past the budget.
            double budget = Engine.Settings.WorldCellsBudgetMs;
            int done = 0;
            long work = Stopwatch.GetTimestamp();

            using (s_despawnMarker.Auto())
                while (_toDespawn.Count > 0 && (done == 0 || Stopwatch.GetElapsedTime(work).TotalMilliseconds < budget))
                {
                    var slice = _toDespawn[^1];
                    _toDespawn.RemoveAt(_toDespawn.Count - 1);
                    if (slice.Gone || slice.Near || slice.Spawned == null) continue;
                    int draws = Despawn(slice);
                    if (draws > 0) { Stats.InstanceGroupsMade++; Stats.InstanceDrawsMade += draws; }
                    Stats.Despawned++;
                    done++;
                }
            using (s_dropMarker.Auto())
                while (_toDrop.Count > 0)
                {
                    var g = _toDrop[^1];
                    _toDrop.RemoveAt(_toDrop.Count - 1);
                    if (g.Slice.Gone || g.InRing || g.Draws == null) continue;
                    RemoveInstances(g);
                    Stats.InstanceGroupsDropped++;
                }
            int next = 0;
            using (s_instanceMarker.Auto())
                while (next < _toInstance.Count && (done == 0 || Stopwatch.GetElapsedTime(work).TotalMilliseconds < budget))
                {
                    var g = _toInstance[next++].Group;
                    if (g.Slice.Gone || !g.InRing || g.Draws != null || g.Slice.Spawned != null) continue;
                    long t0 = Stopwatch.GetTimestamp();
                    int draws = AddInstances(g);
                    Stats.InstanceMs += Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
                    Stats.InstanceGroupsMade++;
                    Stats.InstanceDrawsMade += draws;
                    done++;
                }
            _toInstance.RemoveRange(0, next);
            next = 0;
            // In play a copy's collider is made when its cell's body wakes, the frame after (RigidBody.CreateActor, ~5 µs
            // a copy): copies taken from the parked ones cost next to nothing here, so dozens of cells fitted the budget
            // and their bodies woke together (62 ms, TestWorld's capital). So the copies are counted too.
            int copiesLeft = Engine.IsEditor ? int.MaxValue : (int)(budget * CopiesPerMsAwake);
            using (s_spawnMarker.Auto())
                while (next < _toSpawn.Count && (done == 0 || (copiesLeft > 0 && Stopwatch.GetElapsedTime(work).TotalMilliseconds < budget)))
                {
                    var slice = _toSpawn[next++].Slice;
                    if (slice.Gone || !slice.Near || slice.Spawned != null) continue;
                    copiesLeft -= slice.Records.Count;
                    if (SpawnNear(slice)) done++;
                }
            _toSpawn.RemoveRange(0, next);

            Stats.MaxFrameMs = Math.Max(Stats.MaxFrameMs, Stopwatch.GetElapsedTime(start).TotalMilliseconds);
            Queued = _toSpawn.Count + _toInstance.Count;
        }

        // A near slice's entities made; its groups' instances go two frames later, once the entities draw. Whether they were
        private static bool SpawnNear(Slice slice)
        {
            if (slice.Gone || !slice.Near || slice.Spawned != null) return false;
            long t0 = Stopwatch.GetTimestamp();
            Spawn(slice);
            Stats.SpawnMs += Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
            if (slice.Spawned == null) return false;
            Stats.SpawnedEntities += slice.Records.Count;
            Stats.Spawned++;
            foreach (var g in slice.Groups)
                if (g.Draws != null)
                {
                    g.DropInstancesIn = 2;
                    Dropping.Add(g);
                }
            return true;
        }

        protected internal override void Initialize() => SceneManager.LoadStarted += OnLoadStarted;

        protected internal override void Destroy() => SceneManager.LoadStarted -= OnLoadStarted;

        private bool _loadLooked;

        // Every scene load waits for the slices near the viewers as ground work (SceneLoad.WaitForGround)
        private void OnLoadStarted(SceneLoad load)
        {
            _loadLooked = false;
            load.WaitForGround(SpawnNearForLoad, "World cells round the viewers");
        }

        /// <summary>
        /// A scene load's ground work, in its waiting step once everything generated is placed: a look round the viewers,
        /// then their near slices spawned nearest first within the slice's deadline. The containers' bodies wake in the
        /// load's waking step (the load goes back to it for what this made), so their colliders are in before the player is
        /// stood on the ground (2026-12-08: a player saved on a rock or a kit house's floor fell into it in the first
        /// frames, before its cell came). Instances and the far tier still come in the first frames. Main thread.
        /// </summary>
        private bool SpawnNearForLoad(long deadline)
        {
            if (OwnerCount == 0) return true;
            if (!_loadLooked)
            {
                _loadLooked = true;
                using (s_lookMarker.Auto()) Look();
                Looks++;
            }
            int next = 0;
            using (s_spawnMarker.Auto())
                while (next < _toSpawn.Count && (next == 0 || Stopwatch.GetTimestamp() < deadline))
                    SpawnNear(_toSpawn[next++].Slice);
            _toSpawn.RemoveRange(0, next);
            Queued = _toSpawn.Count + _toInstance.Count;
            return _toSpawn.Count == 0;
        }

        // The viewers, with the camera last (it alone when there are no viewers): who a look is made for. A server has no
        // camera: its viewers (the players) alone, and none while nobody is connected
        private bool GatherViewers(out Vector3 eye, out float cullFactor)
        {
            _viewers.Clear();
            foreach (var v in Vicinity.Viewers) if (v != null) _viewers.Add(v.WorldPosition);
            var cam = Engine.IsClient ? Camera.Main : null;
            var camera = cam?.Transform?.WorldPosition;
            if (_viewers.Count == 0 && camera != null) _viewers.Add(camera.Value);
            eye = camera ?? (_viewers.Count > 0 ? _viewers[0] : default);
            // Where the GPU stops drawing a mesh: its radius over the cull size × LODScale × √FoVFactor (cull_instances.hlsl)
            cullFactor = cam != null ? Engine.Settings.LODScale * MathF.Sqrt(MathF.Max(cam.FoVFactor, 0f)) : 0f;
            return _viewers.Count > 0;
        }

        // What the rings a look works with depend on, beside the kinds themselves: a walk's findings hold under one key
        private static int RingsKey(float cullFactor)
        {
            int key = HashCode.Combine(cullFactor, FarTier.HeldOffWithin, FarTier.From, FarTier.Band, FarTier.ProfileCount, RingsVersion);
            return key == 0 ? 1 : key;
        }

        // Whether a look would find anything new: slices came or went, the rings changed, a viewer or the camera moved,
        // or it has been a while
        private bool LookWanted()
        {
            if (LookDue || _sinceMadeLook >= LookAtLeastEvery) return true;
            if (!GatherViewers(out var eye, out float cullFactor)) return false;
            if (RingsKey(cullFactor) != _lookedKey) return true;
            if (_lookedFrom.Count != _viewers.Count + 1) return true;
            float moved = MovedEnough * MovedEnough;
            for (int i = 0; i < _viewers.Count; i++)
                if (Vector3.DistanceSquared(_viewers[i], _lookedFrom[i]) > moved) return true;
            return Vector3.DistanceSquared(eye, _lookedFrom[^1]) > moved;
        }

        // Which slices want entities (a viewer within A) and which groups instances (the camera within their ring and a margin)
        private void Look()
        {
            // A server draws nothing: only which slices have entities, near its viewers, and also when it has none (the
            // last player left: what was near goes)
            bool pictured = Engine.IsClient;
            if (!GatherViewers(out var eye, out float cullFactor) && pictured) return;
            int key = RingsKey(cullFactor);
            _lookedFrom.Clear();
            _lookedFrom.AddRange(_viewers);
            _lookedFrom.Add(eye);
            _lookedKey = key;
            _sinceMadeLook = 0f;
            LookDue = false;
            int walked = 0, passed = 0;

            float a = Engine.Settings.WorldCellsNear;
            float enter = a * a, leave = enter * Leave * Leave;
            // The grid round the camera as far as the far tier's ring; slices wanted from further away (drawn until the
            // GPU drops them: rocks, logs, a town) come from their owners' lists below, by distance
            float reach = MathF.Max(MathF.Max(FarTier.From + FarTier.Band, FarTier.From + FarTier.DefaultBand), FarTier.HeldOffWithin) + RingMargin;

            _toSpawn.Clear(); _toDespawn.Clear(); _toInstance.Clear(); _toDrop.Clear();
            _stamp++;
            _candidates.Clear();
            foreach (var slice in Active) { slice.Stamp = _stamp; _candidates.Add(slice); }
            int nearReach = (int)MathF.Ceiling(a * Leave / CellSize) + 1;
            foreach (var p in _viewers) Gather(p.X, p.Z, nearReach);
            if (pictured) Gather(eye.X, eye.Z, (int)MathF.Ceiling(reach * Leave / CellSize) + 1);
            // The slices wanted from further away than that grid reaches: by squares of cells, those within the longest ring
            if (pictured && LongSquares.Count > 0)
            {
                float side = CellSize * LongSquareCells;
                var (ex, ez) = LongKeyOf(KeyOf(eye.X, eye.Z));
                int around = (int)MathF.Min(MathF.Ceiling((LongestRing + RingMargin) * Leave / side), 1 << 20) + 1;
                // Only the squares the grid has: a ring made under the world map bake's LODScale of 1000 (a town piece's
                // cull distance times 1000) reached thousands of kilometres, and every look walked millions of empty
                // squares for 19 s (2026-11-28)
                var (sx0, sz0) = LongKeyOf(KeyMin);
                var (sx1, sz1) = LongKeyOf(KeyMax);
                int qx0 = Math.Max(ex - around, sx0), qx1 = Math.Min(ex + around, sx1);
                int qz0 = Math.Max(ez - around, sz0), qz1 = Math.Min(ez + around, sz1);
                for (int qz = qz0; qz <= qz1; qz++)
                    for (int qx = qx0; qx <= qx1; qx++)
                    {
                        if (!LongSquares.TryGetValue((qx, qz), out var square)) continue;
                        // Its cells' centres, and its slices' heights: all of it out of reach, none of it looked at
                        float x0 = (qx * LongSquareCells + 0.5f) * CellSize, z0 = (qz * LongSquareCells + 0.5f) * CellSize;
                        float span = (LongSquareCells - 1) * CellSize;
                        float ox = MathF.Max(MathF.Max(x0 - eye.X, 0f), eye.X - (x0 + span));
                        float oz = MathF.Max(MathF.Max(z0 - eye.Z, 0f), eye.Z - (z0 + span));
                        float oy = MathF.Max(MathF.Max(square.MinY - eye.Y, 0f), eye.Y - square.MaxY);
                        float oFar = (square.MaxRing + RingMargin) * Leave;
                        if (ox * ox + oy * oy + oz * oz > oFar * oFar) { passed++; continue; }
                        foreach (var slice in square.Slices)
                        {
                            if (slice.Stamp == _stamp) continue;
                            float dx = slice.Centre.X - eye.X, dz = slice.Centre.Y - eye.Z;
                            float dy = MathF.Max(MathF.Max(slice.MinY - eye.Y, 0f), eye.Y - slice.MaxY);
                            float far = (slice.MaxRing + RingMargin) * Leave;
                            if (dx * dx + dy * dy + dz * dz > far * far) continue;
                            slice.Stamp = _stamp;
                            _candidates.Add(slice);
                        }
                    }
            }

            foreach (var slice in _candidates)
            {
                if (slice.Gone)
                {
                    Active.Remove(slice);
                    slice.InActive = false;
                    continue;
                }
                float d = float.MaxValue;
                foreach (var p in _viewers)
                {
                    float dx = MathF.Max(MathF.Max(slice.Min.X - p.X, 0f), p.X - slice.Max.X);
                    float dz = MathF.Max(MathF.Max(slice.Min.Y - p.Z, 0f), p.Z - slice.Max.Y);
                    // By true distance: a viewer high over a cell is not near it. Along the ground until 2026-11-28, a
                    // flight over the map made the entities and instances of everything underneath ("chugging for no
                    // reason", the user).
                    float dy = MathF.Max(MathF.Max(slice.MinY - p.Y, 0f), p.Y - slice.MaxY);
                    d = MathF.Min(d, dx * dx + dy * dy + dz * dz);
                }
                bool near = slice.Near ? d < leave : d < enter;
                if (near && slice.Spawned == null) _toSpawn.Add((slice, d));
                else if (!near && slice.Spawned != null) _toDespawn.Add(slice);
                slice.Near = near;

                // A server only keeps what is near: it draws no instances
                bool wanted = near || slice.Spawned != null;
                if (pictured) wanted |= WantsInstances(slice, eye, key, cullFactor, ref walked);

                if (wanted != slice.InActive)
                {
                    if (wanted) Active.Add(slice);
                    else Active.Remove(slice);
                    slice.InActive = wanted;
                }
            }
            LastLookSlices = _candidates.Count;
            LastLookWalked = walked;
            LastLookSquaresPassed = passed;
            _toSpawn.Sort((x, y) => x.Distance.CompareTo(y.Distance));
            _toInstance.Sort((x, y) => x.Distance.CompareTo(y.Distance));
        }

        // Which of a slice's groups want instances (the camera within their ring and a margin), queued to be made or
        // dropped; whether any is wanted or still has them
        private bool WantsInstances(Slice slice, Vector3 eye, int key, float cullFactor, ref int walked)
        {
            // By the cell's centre at the height of its placement nearest the camera's (the shaders fade each by the
            // centre at its own height, common.fx FarTierCellOf: never nearer than this); each group by its own ring
            float cx = slice.Centre.X - eye.X, cz = slice.Centre.Y - eye.Z;
            float cy = MathF.Max(MathF.Max(slice.MinY - eye.Y, 0f), eye.Y - slice.MaxY);
            float c = cx * cx + cy * cy + cz * cz;
            if (slice.LookedWith == key && c >= slice.StableFrom && c < slice.StableTo)
                // Between the rings the last walk found, and nothing made or dropped since: as it was
                return slice.GroupsWanted;

            walked++;
            float from = 0f, to = float.MaxValue;
            bool groupsWanted = false, owed = false;
            foreach (var g in slice.Groups)
            {
                float ring = RingOf(g, cullFactor) + RingMargin;
                float ringEnter = ring * ring, ringLeave = ringEnter * Leave * Leave;
                bool inRing = g.InRing ? c < ringLeave : c < ringEnter;
                g.InRing = inRing;
                if (inRing) to = MathF.Min(to, ringLeave);
                else from = MathF.Max(from, ringEnter);
                if (inRing && g.Draws == null && slice.Spawned == null) { _toInstance.Add((g, c)); owed = true; }
                else if (!inRing && g.Draws != null) { _toDrop.Add(g); owed = true; }
                groupsWanted |= inRing || g.Draws != null;
            }
            slice.StableFrom = from;
            slice.StableTo = to;
            slice.GroupsWanted = groupsWanted;
            // With instances owed it is walked again next time: the lists are made anew by every look
            slice.LookedWith = owed ? 0 : key;
            return groupsWanted;
        }

        // The slices in the grid squares within reach squares of (x, z), each once per look
        private void Gather(float x, float z, int reach)
        {
            var (cx, cz) = KeyOf(x, z);
            int x0 = Math.Max(cx - reach, KeyMin.X), x1 = Math.Min(cx + reach, KeyMax.X);
            int z0 = Math.Max(cz - reach, KeyMin.Z), z1 = Math.Min(cz + reach, KeyMax.Z);
            var cells = WorldCells.Cells;
            for (int kz = z0; kz <= z1; kz++)
                for (int kx = x0; kx <= x1; kx++)
                {
                    if (!cells.TryGetValue((kx, kz), out var cell)) continue;
                    foreach (var slice in cell.Slices)
                    {
                        if (slice.Stamp == _stamp) continue;
                        slice.Stamp = _stamp;
                        _candidates.Add(slice);
                    }
                }
        }
    }

    /// <summary>
    /// The world cells' drawing, once per view as the render group runs: the one far forest of every owner's trees, one
    /// cull and one draw for all of them (instances and near entities draw through the engine's batches).
    /// </summary>
    [UpdateInEditor]
    [ClientOnly]
    [UpdateInGroup(typeof(RenderGroup))]
    public sealed class WorldCellDrawSystem : EntitySystem
    {
        public override void Update() => Forest.Draw();
    }
}
