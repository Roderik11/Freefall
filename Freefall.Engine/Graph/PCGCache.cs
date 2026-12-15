using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Numerics;
using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using Freefall.Assets;
using Freefall.Base;
using Freefall.Components;
using Freefall.Graph;
using Freefall.Graphics;
using Freefall.Serialization;
using Freefall.World;

namespace Freefall.PCG
{
    /// <summary>
    /// PCG output kept from one scene load to the next. A load used to run every generator of the scene (TestWorld,
    /// 2026-12-03: ~3,600 generators, Generating about half of a minute-long load); now each generator's placements are
    /// written to the project's <c>Cache/PCG/&lt;scene guid&gt;.pcg</c> after the load, under the generator's UID and a
    /// <b>key</b>, and the next load puts them back through the world cells, in the generator's turn, instead of running
    /// its graph, whenever the key is the same.
    /// <para>The key is a hash of everything the run reads, worked out at the start of the load's Generating step once the
    /// terrain's heights are in (a hill town's pads and streets bake again there), and for a reader in its turn:</para>
    /// <list type="bullet">
    /// <item>the generator itself: its UID, every component of its entity and of its spline's entity as the scene would
    /// save them (the graph, the seed, the spline's points, a rock dress tile's settings) and their world matrices;</item>
    /// <item>the assets those reference, each by its meta (import time, size, settings) and, for a text asset (a graph, a
    /// prefab, a material), every asset it references in turn;</item>
    /// <item>the code: each node type of the graph and each component type on the generator and above it. Engine types by
    /// their IL with every token read as the member it names (so a change elsewhere in the assembly changes nothing), with
    /// every type of the engine's PCG and Graph namespaces; a project script by <see cref="ScriptVersion"/> (its source and
    /// what it uses, as a script reload decides what to run again); and <see cref="Version"/>, raised by hand when engine
    /// code outside those namespaces changes what a graph puts out;</item>
    /// <item>what lies round its area (its spline's bounds and 15 m, as <see cref="PCGScheduler.OutputChanged"/> reaches,
    /// and <see cref="EnvPadding"/> more): the terrain's height and hole pages there, and every entity of the scene file
    /// whose reach (its renderers, splines, stamps, the records it placed, and everything below it) touches that area, as
    /// the file has it, with the assets it references. An entity with no reach at all (the sun, the sky, managers) counts
    /// for nothing; a global stamp counts everywhere;</item>
    /// <item>for a generator that reads others (<see cref="PCGComponent.ReadStage"/> above 0): what the generators it sees put
    /// out round its area (<see cref="ReadsPadding"/>), each placement's prefab, place, turn and scale, worked out in its
    /// turn when they have all run or been restored (<see cref="ReadsOf"/>); a generator whose output is not all in the
    /// world cells counts by its whole key. So a change in one corner of a land does not send every wood of it to run
    /// because the land's open ground ran again.</item>
    /// </list>
    /// <para>Only a run that went entirely through the world cells is kept (<see cref="PCGComponent.Cells"/> on, no sink of
    /// its own, nothing under its output but the live placements, no node that threw); the rest run in every load. The
    /// cache is read and written by loads (a file load, Play and Stop alike): edits in the editor regenerate as before, and
    /// the next load finds by the keys what they changed. A save in the editor keys the file again for the scene as saved
    /// (<see cref="SceneSaved"/>), so a publish after it still packs the file. What a key cannot see would be put back stale: engine
    /// code outside the PCG and Graph namespaces (raise <see cref="Version"/>), or a project node reading an entity with no
    /// reach or farther away than the paddings. Ground that bakes differently from load to load (Brook Crag's heights,
    /// 2026-12-03) only costs the gain: its generators run every time. <see cref="EngineSettings.PcgCache"/> switches it off;
    /// <c>FREEFALL_PCGCACHE_TRACE=1</c> writes what went into every key next to the file (<see cref="Trace"/>).</para>
    /// <para><b>In a published game</b> the file is an artifact of the build (its own GUID, <see cref="CacheGuidOf"/>), read
    /// through the packs and never written. The publish scan packs it only while its <see cref="Stamp"/> matches what is
    /// published (<see cref="CheckForBuild"/>: the scene's YAML, every asset and code version the keys used), since the
    /// game can work out none of that (no source files or import times, scripts built otherwise). So the game takes each
    /// entry's own, code and surroundings parts as they are, and checks only what it can: the ground under each generator
    /// from its own saved heights, and in a reader's turn what the generators before it put out round it.</para>
    /// </summary>
    public static class PCGCache
    {
        /// <summary>Raised by hand when engine code that is not in the PCG or Graph namespaces (the terrain's reads, splines,
        /// prefab bounds) changes what a graph puts out: every kept run is then made again.</summary>
        public const int Version = 1;

        /// <summary>Metres round a generator's area (beyond its spline's 15 m) whose heights and entities count for its key.</summary>
        public const float EnvPadding = 48f;

        /// <summary>A project script type's version (its source and that of the types it uses), set by the editor's script
        /// compiler; null for a type it does not know. Without it a script type is taken by its IL alone.</summary>
        public static Func<Type, string?>? ScriptVersion;

        private const uint Magic = 0x47435046;   // "FPCG"
        private const int FileFormat = 3;
        private const float CellSize = 256f;

        // ── One load's state ──

        private sealed class Entry
        {
            public ulong Uid;
            public Key Key;
            public Parts Parts;
            public byte[] Data = Array.Empty<byte>();
            public int Offset, Length;
            public int Placements;
        }

        /// <summary>
        /// What a file's entries were keyed from, beyond the scene's entities and the ground: the scene's YAML, every asset
        /// version and every code version the keys used. A published game cannot work those out (no source files, no
        /// import times, scripts built otherwise), so the editor packs a scene's file with a build only while its stamp still
        /// matches what is published (<see cref="CheckForBuild"/>), and the game takes those parts of the keys as they are.
        /// </summary>
        public sealed class Stamp
        {
            public ulong Scene;
            public readonly List<(string Guid, ulong Version)> Assets = new();
            public readonly List<(string Type, string Version)> Code = new();
        }

        private static bool s_active;
        private static bool s_player;      // a published game's load: read only, its own ground and reads checked
        private static bool s_keep;        // this load writes the file (the editor, the scene as saved)
        private static string? s_path;
        private static Task<(Stamp? Stamp, Dictionary<ulong, Entry>? Entries, Dictionary<ulong, Entry>? Aside, double Ms)>? s_reading;
        private static Task? s_writing;
        private static Dictionary<ulong, Entry>? s_old;
        private static Stamp? s_oldStamp;   // what the file read was keyed from
        private static Dictionary<string, ulong>? s_oldVersions;   // its asset versions by GUID (a published game's prefabs in the reads)
        // A load that keeps nothing (Play or Stop from the scene in memory) sets its runs aside in a file of their own, which
        // the next save or load takes from where a run's key matches. Until 2026-12-12 such runs went nowhere: with the seabed
        // lowered under the whole map, every Play and Stop of the Kraken session (from memory) ran all 2,107 generators, and
        // the user's saves after them could only drop the entries the new ground spoiled, down to an empty file
        private static Dictionary<ulong, Entry>? s_oldAside;              // the runs set aside, read with the file
        private static readonly Dictionary<ulong, Entry> s_aside = new();   // this load's runs, when it keeps nothing
        private static int s_fromAside;                                    // generators decided from a run set aside
        private static ulong s_sceneHash;
        private static readonly Dictionary<Type, string> s_codeUsed = new();
        private static readonly Dictionary<PCGComponent, Key?> s_keys = new();
        private static readonly Dictionary<PCGComponent, (Vector2 Min, Vector2 Max, bool Bounded)> s_regions = new();
        private static readonly List<PCGComponent> s_order = new();          // every generator of this load that a reader may read
        private static readonly HashSet<PCGComponent> s_registered = new();  // and as a set
        private static readonly Dictionary<PCGComponent, Entry> s_hits = new();
        private static readonly HashSet<PCGComponent> s_maybe = new();     // readers expected back, decided in their turn
        private static readonly HashSet<PCGComponent> s_turned = new();    // generators that ran or were put back in this load
        private static readonly Dictionary<ulong, Entry> s_next = new();
        private static readonly HashSet<ulong> s_clean = new();   // generators whose output in this load is all in the world cells (restored, or a run that could be replayed)
        private static readonly List<TerrainHeightsChange?> s_paintChanges = new();   // paint changed during the load (null: all of it)
        private static Env? s_env;
        private static byte[]? s_yaml;
        private static bool s_listening;
        // The last editor load's saved entities, their items and reach, by its file: a save of the scene keys from them
        // (SceneSaved). Kept past the load's end
        private static (string Path, Dictionary<ulong, Reached> Items)? s_reachAtLoad;

        /// <summary>A saved entity as a load's surroundings found it: its item's hash and where it reaches.</summary>
        private readonly record struct Reached(ulong Item, Reach.Box Box);

        // The saved entities whose item or reach differs from the scene's last load, in words (null: no load to compare with)
        private static string? s_envChanges;

        private static string? EnvChanges(Dictionary<ulong, Reached> before, Dictionary<ulong, Reached> now, IReadOnlyList<Entity> entities)
        {
            var names = new Dictionary<ulong, string>();
            foreach (var e in entities)
                if (e != null) names.TryAdd(e.UID, e.Name);
            var changed = new List<string>();
            int gone = 0;
            foreach (var (uid, was) in before)
            {
                bool reached = was.Box.Any;
                if (!now.TryGetValue(uid, out var is_))
                {
                    if (reached) gone++;
                    continue;
                }
                if (!reached && !is_.Box.Any) continue;
                string? why = was.Item != is_.Item ? "changed"
                            : !SameBox(was.Box, is_.Box) ? "moved" : null;
                if (why != null) changed.Add($"{names.GetValueOrDefault(uid, uid.ToString())} ({why})");
            }
            foreach (var (uid, is_) in now)
                if (is_.Box.Any && !before.ContainsKey(uid)) changed.Add($"{names.GetValueOrDefault(uid, uid.ToString())} (new)");
            if (changed.Count == 0 && gone == 0) return "no saved entity differs from the last load";
            changed.Sort(StringComparer.Ordinal);
            return $"{changed.Count + gone} saved entities differ from the last load: " + string.Join(", ", changed.Take(10)) +
                   (changed.Count > 10 ? $" (+{changed.Count - 10})" : "") + (gone > 0 ? $", {gone} gone" : "");
        }

        private static bool SameBox(in Reach.Box a, in Reach.Box b) =>
            a.Global == b.Global && a.HasBox == b.HasBox && (!a.HasBox || (a.Min == b.Min && a.Max == b.Max));

        // ── Runs between loads (the editor's) ──
        // A generator that runs while the scene is edited (its spline moved, its graph or a script it uses changed) put out
        // what a load would, and a save keeps it (SceneSaved) instead of dropping the entry and leaving the run to the next
        // load. Until 2026-12-11 a save only dropped: every generator a session's script or graph edit reran ran once more at
        // the next load (293 of TestWorld's after a day of town work, 98 s). What a run read is not worked out while it runs
        // (the surroundings come from the saved YAML), so a run is kept only where that cannot have changed under it: its
        // own and code parts as they were when it ran, its surroundings and ground as at the load or the save before (any
        // change there and its run is let go, since the editor reruns no generator when a house beside it moves), and a
        // reader's run after the last run of every generator it reads.

        /// <summary>A run in the editor between loads: its placements as a load's run would keep them.</summary>
        private sealed class EditRun
        {
            public byte[] Data = Array.Empty<byte>();
            public int Placements;
            public long Seq;
            public ulong Own, Code;
        }

        private static readonly Dictionary<ulong, EditRun> s_edited = new();
        private static readonly Dictionary<ulong, long> s_lastRun = new();   // by UID: when it last ran or was put back
        private static readonly HashSet<ulong> s_cleanNow = new();           // whose output now is all in the world cells
        private static readonly Dictionary<ulong, (ulong Env, ulong Ground)> s_settled = new();   // as at the load or the last save
        private static long s_runSeq;
        // One asset-version pass and one hash per entity above generators for every run of a frame (the dresser's tiles rerun
        // by the hundred), never kept past it
        private static int s_editTick = -1;
        private static Env? s_editEnv;
        private static readonly Dictionary<Entity, ulong> s_editAbove = new();

        /// <summary>The editor, editing: no load running, not in play.</summary>
        private static bool Editing => Enabled && Engine.HostedByEditor && Engine.IsEditor && !s_active && !SceneManager.IsLoading;

        // For the load's summary
        private static int s_restored, s_ran, s_kept, s_missed, s_dropped;
        private static long s_restoredPlacements;
        private static double s_readMs, s_keysMs, s_restoreMs, s_readsMs;
        private static double s_lastWriteMs;   // the last file write (on a worker, after its load's summary)
        private static readonly Dictionary<string, int> s_notKept = new();

        /// <summary>Whether this load restores PCG output (the setting, a project or a game, a saved scene). The editor also
        /// keeps what runs; a published game only reads what its packs hold.</summary>
        private static bool Enabled => (Engine.Settings?.PcgCache ?? true) && Engine.Project != null;

        /// <summary>The GUID a scene's cache file goes by: in the Cache folder and as an artifact in a build's packs, where the
        /// scene's own GUID is the scene's (packs know an artifact by its GUID alone).</summary>
        public static string CacheGuidOf(string sceneGuid)
        {
            var md5 = System.Security.Cryptography.MD5.HashData(Encoding.UTF8.GetBytes("PCG cache of " + sceneGuid.ToLowerInvariant()));
            return Convert.ToHexString(md5).ToLowerInvariant();
        }

        /// <summary>Where a scene's cache file is: <c>Cache/PCG/&lt;its own GUID&gt;.pcg</c> (read through
        /// <see cref="Artifacts"/>, so a published game finds it in its packs).</summary>
        public static string PathOf(string sceneGuid) => Path.Combine(Engine.Project!.CacheDirectory, "PCG", CacheGuidOf(sceneGuid) + ".pcg");

        // Beside it, the runs of loads that kept nothing (never packed: a build reads only PathOf)
        private static string AsidePath(string path) => Path.ChangeExtension(path, ".aside.pcg");

        // Beside it, how many of the scene's generators the file holds no entry for since its last write, in words; gone
        // when it holds them all. A save drops the entries whose keys no longer hold and runs nothing in their place, so
        // the file has gaps until the next load of the scene as saved. Never packed: a build reads only PathOf
        private static string GapsPath(string path) => Path.ChangeExtension(path, ".gaps.txt");

        // Worker side of a write (inside s_writing's chain): the gaps file follows the file just written
        private static void WriteGaps(string path, int missing, int generators, string? why)
        {
            var file = GapsPath(path);
            try
            {
                if (missing <= 0) { if (File.Exists(file)) File.Delete(file); }
                else File.WriteAllText(file, $"{missing:N0} of {generators:N0} generators have no entry since {DateTime.Now:yyyy-MM-dd HH:mm}" +
                                             (why != null ? $" ({why})" : ""));
            }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
        }

        /// <summary>
        /// For a publish: how many of the scene's generators its cache file holds no entry for, in words, or null when it
        /// holds them all. The file is packed all the same (what it holds is put back) and the game runs the rest at its
        /// load. A save in the editor drops the entries whose keys no longer hold; the next load of the scene as saved fills
        /// them. On 2026-12-13 a save dropped 210 of TestWorld's 2,107 and a publish a few minutes later called the file
        /// packed: the game ran the 210 at every load.
        /// </summary>
        public static string? GapsOf(string sceneGuid)
        {
            WaitForWrite();
            var file = GapsPath(PathOf(sceneGuid));
            try { return File.Exists(file) ? File.ReadAllText(file).Trim() : null; }
            catch (IOException) { return null; }
        }

        // The runs set aside are in the file now, or matched nothing the scene is now: gone, after the writes before
        private static void DropAside(string path)
        {
            var aside = AsidePath(path);
            var before = s_writing;
            s_writing = Task.Run(() =>
            {
                before?.Wait();
                try { if (File.Exists(aside)) File.Delete(aside); }
                catch (IOException) { }
            });
        }

        /// <summary>A scene load starts reading: the cache file is read on a worker meanwhile.</summary>
        internal static void BeginLoad(SceneLoad load, byte[] yaml)
        {
            Reset();
            // The runs of the scene before are no part of this one
            s_edited.Clear();
            s_lastRun.Clear();
            s_cleanNow.Clear();
            s_settled.Clear();
            if (!Enabled || load.Scene == null || string.IsNullOrEmpty(load.Scene.Guid)) return;
            s_player = !Engine.HostedByEditor;
            // Only a load of the scene as saved writes the file: its stamp must describe the scene a build packs. Play and
            // Stop load the scene serialized from memory, which never equals the file byte for byte (the sky turns, bodies
            // move), so after any Play the next publish would leave the file out. They read it all the same.
            s_keep = !s_player && ReferenceEquals(yaml, load.Scene.Yaml);
            s_path = PathOf(load.Scene.Guid);
            s_yaml = yaml;
            if (!s_player)
            {
                // Named by the scene's own GUID before 2026-12-03
                var old = Path.Combine(Engine.Project!.CacheDirectory, "PCG", load.Scene.Guid + ".pcg");
                try { if (File.Exists(old)) File.Delete(old); } catch (IOException) { }
            }

            var path = s_path;
            var writing = s_writing;
            bool editor = !s_player;
            s_reading = Task.Run(() =>
            {
                writing?.Wait();   // the last load's file first
                var sw = Stopwatch.StartNew();
                var (stamp, entries) = Read(path);
                Dictionary<ulong, Entry>? aside = null;
                if (editor)
                {
                    try { aside = Read(AsidePath(path)).Entries; }
                    catch (Exception ex) { Debug.LogWarning("PCGCache", $"Reading the runs set aside beside '{path}' failed: {ex.Message}"); }
                }
                return (stamp, entries, aside, sw.Elapsed.TotalMilliseconds);
            });
            if (!s_listening)
            {
                s_listening = true;
                MessageDispatcher.AddListener(EngineMsg.TerrainHeightsChanged, OnHeightsChanged);
                MessageDispatcher.AddListener(EngineMsg.TerrainPaintChanged, OnPaintChanged);
            }
        }

        /// <summary>The last load's file write, if it is still going: waited for (a scene load compacts the heap after it, and
        /// the write holds the file it read).</summary>
        internal static void WaitForWrite()
        {
            try { s_writing?.Wait(); }
            catch (Exception) { }   // its own warning says why
        }

        /// <summary>
        /// The load's Generating step begins: the keys of every generator queued, in the order they run, and which of them
        /// the cache holds. Main thread.
        /// </summary>
        internal static void Prepare(IReadOnlyCollection<PCGComponent> queued, List<Entity> entities)
        {
            if (s_reading == null) return;
            var sw = Stopwatch.StartNew();
            try
            {
                var read = s_reading.Result;
                s_old = read.Entries;
                s_oldStamp = read.Stamp;
                s_oldAside = read.Aside;
                s_readMs = read.Ms;
            }
            catch (Exception ex)
            {
                Debug.LogWarning("PCGCache", $"Reading '{s_path}' failed: {ex.GetBaseException().Message}");
                s_old = null;
                s_oldStamp = null;
            }
            s_reading = null;
            // The file's placements are read as WorldCells.BulkPlacement without a copy
            if (Unsafe.SizeOf<WorldCells.BulkPlacement>() != PlacementBytes)
            {
                Debug.LogWarning("PCGCache", $"WorldCells.BulkPlacement is {Unsafe.SizeOf<WorldCells.BulkPlacement>()} bytes, the file's placements {PlacementBytes}: nothing is restored or kept");
                return;
            }
            s_active = true;
            s_trace = Trace ? new StringBuilder() : null;
            if (s_player)
            {
                PreparePlayer(queued);
                s_keysMs = sw.Elapsed.TotalMilliseconds;
                return;
            }

            try
            {
                var scene = Hasher.Start();
                scene.Add(s_yaml!);
                s_sceneHash = scene.Finish64();
                s_env = Env.Build(s_yaml!, entities);
                // What of the saved entities differs from the scene's last load, said in the summary when surroundings
                // send generators to run (2026-12-06: every Play and every Stop ran some fifty of them)
                s_envChanges = s_reachAtLoad is { } last && string.Equals(last.Path, s_path, StringComparison.OrdinalIgnoreCase)
                    ? EnvChanges(last.Items, s_env.Items, entities) : null;
                s_reachAtLoad = (s_path!, s_env.Items);
            }
            catch (Exception ex)
            {
                Debug.LogWarning("PCGCache", $"The scene's surroundings could not be worked out, nothing is restored or kept: {ex.Message}");
                s_active = false;
                return;
            }
            s_yaml = null;

            // A generator that reads nothing is decided here. One that reads others is decided in its turn, from what they
            // put out round it by then; here it is only expected back if nothing of its own changed (the work ahead is not
            // done for it), and runs after all if what it reads did
            var order = new List<PCGComponent>(queued);
            order.Sort(PCGComponent.CompareOrder);
            foreach (var c in order)
            {
                if (PartsOf(c) is not { } parts) continue;
                // A run set aside by a load that kept nothing, where the file's own entry does not match: taken in its place
                if (s_oldAside != null && s_oldAside.TryGetValue(c.UID, out var aside) && Changed(aside.Parts, parts) == null &&
                    (s_old == null || !s_old.TryGetValue(c.UID, out var main) || Changed(main.Parts, parts) != null))
                {
                    (s_old ??= new())[c.UID] = aside;
                    s_fromAside++;
                }
                if (s_old == null || !s_old.TryGetValue(c.UID, out var entry)) continue;
                if (c.ReadStage > 0)
                {
                    if (parts.Own == entry.Parts.Own && parts.Code == entry.Parts.Code && parts.Env == entry.Parts.Env && parts.Ground == entry.Parts.Ground) s_maybe.Add(c);
                    else NoteChange(entry.Parts, parts with { Reads = entry.Parts.Reads });
                    continue;
                }
                if (KeyOf(c) is { } k && entry.Key.Equals(k)) s_hits[c] = entry;
                else NoteChange(entry.Parts, parts);
            }
            s_missed = order.Count;
            s_keysMs = sw.Elapsed.TotalMilliseconds;
        }

        // A published game's load: the file came with the build because its stamp matched what was published, so each
        // entry's own, code and surroundings parts stand; the ground is the game's own (its saved heights, which may not be
        // the heights the editor last baked), and a reader's reads are worked out in its turn as in the editor
        private static void PreparePlayer(IReadOnlyCollection<PCGComponent> queued)
        {
            s_yaml = null;
            if (s_old == null) return;
            try { s_env = Env.GroundOnly(); }
            catch (Exception ex)
            {
                Debug.LogWarning("PCGCache", $"The ground could not be read, nothing is restored: {ex.Message}");
                s_active = false;
                return;
            }
            var order = new List<PCGComponent>(queued);
            order.Sort(PCGComponent.CompareOrder);
            foreach (var c in order)
            {
                if (c.Entity == null || c.Graph == null) continue;
                Register(c);
                var (min, max, bounded) = s_regions[c];
                if (!s_old.TryGetValue(c.UID, out var entry)) continue;
                var parts = entry.Parts;
                parts.Ground = s_env.Ground(bounded, min - new Vector2(EnvPadding), max + new Vector2(EnvPadding));
                s_parts[c] = parts;
                if (parts.Ground != entry.Parts.Ground) { NoteChange(entry.Parts, parts); continue; }
                if (c.ReadStage > 0) s_maybe.Add(c);
                else s_hits[c] = entry;
            }
            s_missed = order.Count;
        }

        /// <summary>Whether the generator's turn will put back its kept placements instead of running its graph.</summary>
        internal static bool WillRestore(PCGComponent c) => s_active && (s_hits.ContainsKey(c) || s_maybe.Contains(c));

        /// <summary>
        /// Whether the generator's kept placements are put back for sure (decided at the start, or a reader's reads checked),
        /// so that it can go in a batch with those after it (<see cref="RestoreBatch"/>). The first time a reader of the first
        /// stage asks, every reader of that stage is decided: they read only what the first stage put out, and all of that is
        /// there by then. A reader of the scene at large is decided in its own turn (<see cref="TryRestore"/>).
        /// </summary>
        internal static bool IsHit(PCGComponent c)
        {
            if (!s_active) return false;
            if (c.ReadStage == 1 && !s_firstStageSettled) SettleFirstStage();
            return s_hits.ContainsKey(c);
        }

        private static bool s_firstStageSettled;

        private static void SettleFirstStage()
        {
            s_firstStageSettled = true;
            var readers = new List<PCGComponent>();
            foreach (var m in s_maybe)
                if (m.ReadStage == 1) readers.Add(m);
            readers.Sort(PCGComponent.CompareOrder);
            foreach (var m in readers)
            {
                s_maybe.Remove(m);
                if (CheckReads(m) is { } entry) s_hits[m] = entry;
            }
        }

        // A reader's reads now against what its entry was kept with: the entry when they are the same, else noted and null
        private static Entry? CheckReads(PCGComponent c)
        {
            if (s_old == null || !s_old.TryGetValue(c.UID, out var entry)) return null;
            var sw = Stopwatch.StartNew();
            bool same;
            if (s_player)
            {
                var reads = ReadsOf(c);
                same = reads == entry.Parts.Reads;
                if (!same && s_parts.TryGetValue(c, out var p)) NoteChange(entry.Parts, p with { Reads = reads ?? 0 });
            }
            else
            {
                var key = KeyOf(c);
                same = key is { } k && k.Equals(entry.Key);
                if (!same && s_parts.TryGetValue(c, out var now)) NoteChange(entry.Parts, now);
            }
            s_readsMs += sw.Elapsed.TotalMilliseconds;
            return same ? entry : null;
        }

        /// <summary>
        /// The generator's turn in a load: its kept placements put back (true), or false and its graph runs. Main thread.
        /// </summary>
        internal static bool TryRestore(PCGComponent c)
        {
            if (!s_active) return false;
            if (!s_hits.ContainsKey(c))
            {
                // A reader: what the generators before it put out round it, now that they have
                if (!s_maybe.Remove(c) || CheckReads(c) is not { } entry) return false;
                s_hits[c] = entry;
            }
            s_one[0] = c;
            try { return RestoreBatch(s_one).Count == 0; }
            finally { s_one[0] = null!; }
        }

        private static readonly PCGComponent[] s_one = new PCGComponent[1];

        /// <summary>Generators restored together at most: a batch is one slice of the load.</summary>
        internal const int BatchMax = 256;

        /// <summary>
        /// Puts back the kept placements of these generators (each of them <see cref="IsHit"/>), in their order, as their
        /// turns one after another would: each one's output made again and its placements handed to the world cells in bulk
        /// (<see cref="WorldCells.PlaceMany"/>, straight from the file's bytes), then the cells of all of them worked out side
        /// by side on the workers (<see cref="WorldCells.EndAll"/>), then each one's run announced. Returns those that could
        /// not be put back (a prefab gone): they run. Main thread.
        /// </summary>
        internal static List<PCGComponent> RestoreBatch(IReadOnlyList<PCGComponent> batch)
        {
            var failed = new List<PCGComponent>();
            var done = new List<(PCGComponent C, Entry E)>(batch.Count);
            var sw = Stopwatch.StartNew();
            using (s_restoreMarker.Auto())
            {
                foreach (var c in batch)
                {
                    if (!s_hits.Remove(c, out var entry)) { failed.Add(c); continue; }
                    try
                    {
                        bool decoded;
                        Prefab?[] prefabs;
                        MaterialSwap?[] swaps;
                        int at;
                        using (s_assetsMarker.Auto())
                            decoded = Decode(entry, out prefabs, out swaps, out at);
                        bool begun;
                        using (s_beginMarker.Auto()) begun = decoded && c.RestoreBegin();
                        if (!begun) { failed.Add(c); continue; }
                        int count = BitConverter.ToInt32(entry.Data, at);
                        // The placements end where the entry ends: the span is over the whole file
                        if (count < 0 || at + 4 + (long)count * PlacementBytes > (long)entry.Offset + entry.Length)
                            throw new InvalidDataException($"{count} placements do not fit its entry of {entry.Length} bytes");
                        var placements = MemoryMarshal.Cast<byte, WorldCells.BulkPlacement>(
                            new ReadOnlySpan<byte>(entry.Data, at + 4, count * PlacementBytes));
                        using (s_placeMarker.Auto())
                            WorldCells.PlaceMany(c, placements, prefabs, swaps);
                        done.Add((c, entry));
                    }
                    catch (Exception ex)
                    {
                        Debug.LogWarning("PCGCache", $"'{c.Entity?.Name}': its kept placements could not be put back ({ex.Message}); it runs");
                        failed.Add(c);
                    }
                }

                var owners = new List<Component>(done.Count);
                foreach (var (c, _) in done) owners.Add(c);
                using (s_endMarker.Auto())
                    WorldCells.EndAll(owners);

                foreach (var (c, entry) in done)
                {
                    c.RestoreEnd();
                    s_lastRun[c.UID] = ++s_runSeq;
                    s_turned.Add(c);   // a run after this in the same load works its key out again (Record)
                    s_next[c.UID] = entry;
                    s_clean.Add(c.UID);
                    s_restored++;
                    s_restoredPlacements += entry.Placements;
                }
            }
            s_restoreMs += sw.Elapsed.TotalMilliseconds;
            return failed;
        }

        // A placement as the file keeps it (and WorldCells.BulkPlacement lays it out)
        private const int PlacementBytes = 56;

        /// <summary>
        /// A recorder of the run's placements in place of <paramref name="sink"/>, when this run may be kept (a load's run of
        /// a generator with a key whose placements go into the world cells); else null.
        /// </summary>
        internal static Recorder? Record(PCGComponent c, IPlacementSink? sink)
        {
            s_lastRun[c.UID] = ++s_runSeq;
            if (!s_active) return RecordEdit(c, sink);
            s_ran++;
            // Readers after it read what it puts out, whatever kind of load this is (a generator that woke late too)
            Register(c);
            // A key says what the run it is kept with read (and a reader reads a generator kept outside the cells by its
            // key). One that ran or was put back before in this load runs again because something it reads changed since
            // (a generator before it, the ground under it): worked out anew
            if (!s_turned.Add(c)) Forget(c);
            if (sink is not WorldCells.Sink)
            {
                s_clean.Remove(c.UID);
                if (s_keep) NotKept(sink == null ? "Cells off" : "a sink of its own");
                return null;
            }
            // A load that writes nothing (a published game, Play, Stop) still notes whether the run went all into the
            // world cells: the readers after it then read its placements round them, not its whole key. In the editor
            // the run is set aside for the next save or load (s_aside)
            if (!s_keep) return new Recorder(sink, writes: !s_player);
            if (KeyOf(c) == null) NotKept("no key");
            return new Recorder(sink, writes: true);
        }

        // A generator a reader may read: in the list ReadsOf walks, with its area
        private static void Register(PCGComponent c)
        {
            if (!s_registered.Add(c)) return;
            s_order.Add(c);
            if (!s_regions.ContainsKey(c))
            {
                bool bounded = c.TryGetRegion(out var min, out var max);
                s_regions[c] = (min, max, bounded);
            }
        }

        // Its key and parts are worked out again when next asked for
        private static void Forget(PCGComponent c)
        {
            s_keys.Remove(c);
            s_parts.Remove(c);
        }

        /// <summary>The recorded run is done: kept for the next load if nothing else came of it.</summary>
        internal static void Ran(PCGComponent c, Recorder recorder, bool failed, Entity? output)
        {
            string? why = failed ? "a node threw"
                        : recorder.Spoiled ? "a prefab or material without a GUID"
                        : output != null && output.Transform.Count != WorldCells.LiveOf(c) ? "entities beside its placements"
                        : null;
            if (!s_active)
            {
                RanEdit(c, recorder, why);
                return;
            }
            if (why != null)
            {
                s_clean.Remove(c.UID);
                if (s_keep) NotKept(why);
                s_next.Remove(c.UID);
                s_aside.Remove(c.UID);
                return;
            }
            s_clean.Add(c.UID);
            // Paint that changed during the load (a stamp made in it) is in no key: a run that read it is not kept
            if (PaintChangedRound(c))
            {
                if (s_keep) NotKept("paint changed round it during the load");
                s_next.Remove(c.UID);
                s_aside.Remove(c.UID);
                return;
            }
            if (!recorder.Writes || KeyOf(c) is not { } key) return;
            var data = recorder.ToArray();
            var entry = new Entry { Uid = c.UID, Key = key, Parts = s_parts[c], Data = data, Offset = 0, Length = data.Length, Placements = recorder.Count };
            if (!s_keep)
            {
                s_aside[c.UID] = entry;
                return;
            }
            s_next[c.UID] = entry;
            s_kept++;
        }

        private static void NotKept(string why) => s_notKept[why] = s_notKept.GetValueOrDefault(why) + 1;

        // A run while the scene is edited: taken down for the next save when its output goes all into the world cells
        private static Recorder? RecordEdit(PCGComponent c, IPlacementSink? sink)
        {
            if (!Editing) return null;
            if (sink is not WorldCells.Sink)
            {
                s_cleanNow.Remove(c.UID);
                s_edited.Remove(c.UID);
                return null;
            }
            return new Recorder(sink, writes: true);
        }

        private static void RanEdit(PCGComponent c, Recorder recorder, string? why)
        {
            if (why != null || !Editing || EditParts(c) is not { } parts)
            {
                if (why != null) s_cleanNow.Remove(c.UID);
                s_edited.Remove(c.UID);
                return;
            }
            s_cleanNow.Add(c.UID);
            var data = recorder.ToArray();
            s_edited[c.UID] = new EditRun
            {
                Data = data, Placements = recorder.Count, Seq = s_lastRun.GetValueOrDefault(c.UID),
                Own = parts.Own, Code = parts.Code,
            };
        }

        // Its own and code parts as they are now, as Compute works them out (the surroundings are not: SceneSaved)
        private static (ulong Own, ulong Code)? EditParts(PCGComponent c)
        {
            if (c.Entity == null || c.Graph == null) return null;
            if (s_editTick != Engine.TickCount || s_editEnv == null)
            {
                s_editTick = Engine.TickCount;
                s_editEnv = new Env();
                s_editAbove.Clear();
            }
            var env = s_editEnv;
            try
            {
                var types = new HashSet<Type>();
                ulong own = OwnPart(c, env, types, e =>
                {
                    if (s_editAbove.TryGetValue(e, out var known)) return known;
                    var h = Hasher.Start();
                    AddEntity(ref h, e, new HashSet<Type>(), env, uid: false);
                    return s_editAbove[e] = h.Finish64();
                });
                return (own, CodePart(c, types, noteUsed: false));
            }
            catch (Exception) { return null; }   // kept by the next load's run instead
        }

        // A load in the editor is over: what it put out and its surroundings are where the runs after it start from
        private static void SettleLoad()
        {
            if (s_player || !Engine.HostedByEditor) return;
            s_cleanNow.UnionWith(s_clean);
            foreach (var (c, p) in s_parts)
                s_settled[c.UID] = (p.Env, p.Ground);
        }

        /// <summary>The load is over: the file is written again on a worker (when it finished), and the state let go.</summary>
        internal static string EndLoad(bool write)
        {
            string summary = "";
            if (s_active)
            {
                string file = "";
                if (write && s_keep && s_path != null)
                {
                    var stamp = StampOfLoad();
                    // What ran and was not kept has no entry: the gaps beside the file say so for a publish
                    int missing = Math.Max(0, s_missed - s_next.Count), generators = s_missed;
                    string gapsPath = s_path;
                    // Nothing new kept, every entry of the file put back, and keyed from the same scene, assets and code: the
                    // file stays as it is (a stamp that differs, the scene saved with a change no generator reads, must be
                    // written, or the next publish leaves the file out)
                    if (s_kept == 0 && s_fromAside == 0 && s_old != null && s_next.Count == s_old.Count && s_oldStamp != null && SameStamp(stamp, s_oldStamp))
                    {
                        file = ", file unchanged";
                        var before = s_writing;
                        s_writing = Task.Run(() => { before?.Wait(); WriteGaps(gapsPath, missing, generators, "runs of the load not kept"); });
                    }
                    else
                    {
                        var entries = new List<Entry>(s_next.Values);
                        var path = s_path;
                        var before = s_writing;
                        file = ", file written";
                        s_writing = Task.Run(() =>
                        {
                            before?.Wait();
                            var sw = Stopwatch.StartNew();
                            try { Write(path, stamp, entries); WriteGaps(path, missing, generators, "runs of the load not kept"); }
                            catch (Exception ex) { Debug.LogWarning("PCGCache", $"Writing '{path}' failed: {ex.Message}"); }
                            finally { entries.Clear(); }   // the entries put back hold the whole file read
                            s_lastWriteMs = sw.Elapsed.TotalMilliseconds;
                        });
                    }
                    // What was set aside is in the file now, or matched nothing of the scene as saved
                    if (s_oldAside != null) DropAside(s_path);
                }
                else if (write && !s_keep && !s_player && s_path != null && s_aside.Count > 0)
                {
                    // The scene as it was in memory: its runs go beside the file, with those set aside before that this load
                    // did not run again, for the next save (SceneSaved) or load to take where their keys match
                    var all = s_oldAside != null ? new Dictionary<ulong, Entry>(s_oldAside) : new Dictionary<ulong, Entry>();
                    foreach (var (uid, e) in s_aside) all[uid] = e;
                    var entries = new List<Entry>(all.Values);
                    var path = AsidePath(s_path);
                    var stamp = new Stamp { Scene = s_sceneHash };
                    var before = s_writing;
                    file = $", {s_aside.Count} runs set aside for the next save or load";
                    s_writing = Task.Run(() =>
                    {
                        before?.Wait();
                        try { Write(path, stamp, entries); }
                        catch (Exception ex) { Debug.LogWarning("PCGCache", $"Setting runs aside in '{path}' failed: {ex.Message}"); }
                        finally { entries.Clear(); }
                    });
                }
                summary = $"; PCG cache: {s_restored} of {s_missed} generators restored ({s_restoredPlacements:N0} placements, {s_restoreMs:F0} ms), {s_ran} ran" +
                          $" ({s_kept} kept), keys {s_keysMs:F0} ms and {s_readsMs:F0} ms in readers' turns (env {s_env?.BuildMs ?? 0:F0}: reach {s_env?.ReachMs ?? 0:F0}, entities and assets {s_env?.ItemsMs ?? 0:F0}, pages {s_env?.PagesMs ?? 0:F0}), file read {s_readMs:F0} ms" +
                          (s_lastWriteMs > 0 ? $" (the last write {s_lastWriteMs:F0} ms)" : "") + file +
                          (s_fromAside > 0 ? $", {s_fromAside} keyed from runs set aside by a load from memory" : "") +
                          (s_dropped > 0 ? $", {s_dropped} dropped by a ground change" : "") +
                          (s_changed.Count > 0 ? "; ran for a change of " + string.Join(", ", ToList(s_changed)) : "") +
                          (s_envChanges != null && s_changed.Keys.Any(k => k.Contains("surroundings")) ? "; surroundings: " + s_envChanges : "") +
                          (s_oldStamp != null && s_changed.Keys.Any(k => k.Contains("code") || k.Contains("surroundings"))
                           && CodeChanges(s_oldStamp, StampOfLoad()) is { } scripts ? "; scripts changed since the file's keys: " + scripts : "") +
                          (!s_keep && !s_player ? "; the scene as it was in memory (Play, Stop), not as saved: the file is left as it is" : "") +
                          (s_notKept.Count > 0 && s_keep ? "; not kept: " + string.Join(", ", ToList(s_notKept)) : "");
                if (s_trace != null && !s_player && s_path != null)
                {
                    try { File.WriteAllText(Path.ChangeExtension(s_path, ".trace.txt"), s_trace.ToString()); }
                    catch (IOException) { }
                }
                SettleLoad();
            }
            Reset();
            return summary;
        }

        private static bool SameStamp(Stamp a, Stamp b)
        {
            if (a.Scene != b.Scene || a.Assets.Count != b.Assets.Count || a.Code.Count != b.Code.Count) return false;
            for (int i = 0; i < a.Assets.Count; i++)
                if (a.Assets[i].Version != b.Assets[i].Version || !string.Equals(a.Assets[i].Guid, b.Assets[i].Guid, StringComparison.OrdinalIgnoreCase)) return false;
            for (int i = 0; i < a.Code.Count; i++)
                if (a.Code[i] != b.Code[i]) return false;
            return true;
        }

        // The project scripts whose version differs between two stamps (or that one of them lacks), by short name, the first
        // eight; null when none. What a save names when it drops entries for a change of code or surroundings: on 2026-12-13
        // the 210 dropped took a day to trace to the kraken's sea system, through the town plans' versions
        private static string? CodeChanges(Stamp before, Stamp now)
        {
            var was = new Dictionary<string, string>(StringComparer.Ordinal);
            foreach (var (type, version) in before.Code) was[type] = version;
            var changed = new List<string>();
            foreach (var (type, version) in now.Code)
            {
                if (was.TryGetValue(type, out var old) && old == version) { was.Remove(type); continue; }
                was.Remove(type);
                changed.Add(type[(type.LastIndexOf('.') + 1)..]);
            }
            foreach (var type in was.Keys) changed.Add(type[(type.LastIndexOf('.') + 1)..] + " (gone)");
            if (changed.Count == 0) return null;
            changed.Sort(StringComparer.Ordinal);
            return string.Join(", ", changed.Take(8)) + (changed.Count > 8 ? $" (+{changed.Count - 8})" : "");
        }

        private static IEnumerable<string> ToList(Dictionary<string, int> counts)
        {
            foreach (var (why, n) in counts) yield return $"{n} {why}";
        }

        private static void Reset()
        {
            s_active = false;
            s_player = false;
            s_keep = false;
            s_sceneHash = 0;
            s_codeUsed.Clear();
            s_path = null;
            s_reading = null;
            s_old = null;
            s_oldStamp = null;
            s_oldVersions = null;
            s_oldAside = null;
            s_aside.Clear();
            s_fromAside = 0;
            s_keys.Clear();
            s_parts.Clear();
            s_changed.Clear();
            s_envChanges = null;
            s_trace = null;
            s_regions.Clear();
            s_order.Clear();
            s_registered.Clear();
            s_paintChanges.Clear();
            s_hits.Clear();
            s_maybe.Clear();
            s_firstStageSettled = false;
            s_prefabHashes.Clear();
            lock (s_aboveHashes) s_aboveHashes.Clear();
            s_turned.Clear();
            s_next.Clear();
            s_clean.Clear();
            s_env = null;
            s_yaml = null;
            s_restored = s_ran = s_kept = s_missed = s_dropped = 0;
            s_restoredPlacements = 0;
            s_readMs = s_keysMs = s_restoreMs = s_readsMs = 0;
            s_notKept.Clear();
        }

        private static void OnHeightsChanged(Message msg) => GroundChanged(msg.Data as TerrainHeightsChange, paint: false);
        private static void OnPaintChanged(Message msg) => GroundChanged(msg.Data as TerrainHeightsChange, paint: true);

        // Heights or paint changed during the load (a stamp made in it). Every generator still to come round it was keyed
        // from the ground before: those that would have been put back run, and their keys are worked out anew, now that
        // the pages that changed are hashed again. Paint is in no key (it comes from the stamps), so a run round a paint
        // change is not kept (Ran), and only generators that read paint (ExcludeStamps) are dropped for it. A generator
        // that already ran or was put back is sent to run again by its own listener if the change concerns it (Record then
        // forgets its key).
        private static void GroundChanged(TerrainHeightsChange? change, bool paint)
        {
            if (!s_active) return;
            bool all = change == null || change.All;
            if (paint) s_paintChanges.Add(all ? null : change);
            else s_env?.PagesChanged();

            var pad = new Vector2(EnvPadding);
            List<PCGComponent>? drop = null;
            foreach (var c in s_parts.Keys)
            {
                if (s_turned.Contains(c) || (paint && !c.ReadsPaint)) continue;
                if (all || !s_regions.TryGetValue(c, out var r) || !r.Bounded || change!.Overlaps(r.Min - pad, r.Max + pad))
                    (drop ??= new()).Add(c);
            }
            if (drop == null) return;
            foreach (var c in drop)
            {
                if (s_hits.Remove(c) | s_maybe.Remove(c)) s_dropped++;
                Forget(c);
            }
        }

        // A paint change of this load reaches the generator's surroundings, and it reads paint
        private static bool PaintChangedRound(PCGComponent c)
        {
            if (s_paintChanges.Count == 0 || !c.ReadsPaint) return false;
            if (!s_regions.TryGetValue(c, out var r) || !r.Bounded) return true;
            var pad = new Vector2(EnvPadding);
            foreach (var change in s_paintChanges)
                if (change == null || change.Overlaps(r.Min - pad, r.Max + pad)) return true;
            return false;
        }

        // ── Keys ──

        /// <summary>A 128-bit hash in two lanes.</summary>
        internal struct Key : IEquatable<Key>
        {
            public ulong A, B;
            public bool Equals(Key other) => A == other.A && B == other.B;
            public override bool Equals(object? obj) => obj is Key k && Equals(k);
            public override int GetHashCode() => (int)(A ^ (A >> 32) ^ B);
        }

        /// <summary>A hash of a stream of words in two lanes.</summary>
        internal struct Hasher
        {
            private ulong _a, _b;
            private long _n;

            public static Hasher Start() => new() { _a = 0x9E3779B97F4A7C15UL, _b = 0xC2B2AE3D27D4EB4FUL };

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public void Add(ulong v)
            {
                _a = BitOperations.RotateLeft((_a ^ v) * 0x100000001B3UL, 29) + 0x165667B19E3779F9UL;
                _b = BitOperations.RotateLeft(_b + v * 0xC2B2AE3D27D4EB4FUL, 31) * 0x9E3779B185EBCA87UL;
                _n++;
            }

            public void Add(int v) => Add((ulong)(uint)v);
            public void Add(float v) => Add((ulong)BitConverter.SingleToUInt32Bits(v == 0f ? 0f : v));   // -0 as 0
            public void Add(Key k) { Add(k.A); Add(k.B); }

            public void Add(ReadOnlySpan<byte> bytes)
            {
                var words = MemoryMarshal.Cast<byte, ulong>(bytes);
                foreach (var w in words) Add(w);
                ulong tail = 0;
                for (int i = words.Length * 8; i < bytes.Length; i++) tail = (tail << 8) | bytes[i];
                Add(tail);
                Add((ulong)bytes.Length);
            }

            public void Add(string? s)
            {
                if (s == null) { Add(0xFFFFFFFFUL); return; }
                Add(MemoryMarshal.AsBytes(s.AsSpan()));
            }

            public void Add(in Matrix4x4 m)
            {
                Add(m.M11); Add(m.M12); Add(m.M13); Add(m.M14);
                Add(m.M21); Add(m.M22); Add(m.M23); Add(m.M24);
                Add(m.M31); Add(m.M32); Add(m.M33); Add(m.M34);
                Add(m.M41); Add(m.M42); Add(m.M43); Add(m.M44);
            }

            public Key Finish()
            {
                ulong a = Mix(_a ^ (ulong)_n), b = Mix(_b + (ulong)_n);
                return new Key { A = a, B = b ^ a };
            }

            public ulong Finish64() => Finish().A;

            private static ulong Mix(ulong x)
            {
                x ^= x >> 33; x *= 0xFF51AFD7ED558CCDUL;
                x ^= x >> 33; x *= 0xC4CEB9FE1A85EC53UL;
                x ^= x >> 33;
                return x;
            }
        }

        private static readonly ProfilerMarker s_restoreMarker = ProfilerMarker.Get("PCG restore");
        private static readonly ProfilerMarker s_assetsMarker = ProfilerMarker.Get("PCG restore assets");
        private static readonly ProfilerMarker s_endMarker = ProfilerMarker.Get("PCG restore cells");
        private static readonly ProfilerMarker s_beginMarker = ProfilerMarker.Get("PCG restore begin");
        private static readonly ProfilerMarker s_placeMarker = ProfilerMarker.Get("PCG restore place");

        private static readonly YAMLSerializer s_serializer = new();

        /// <summary>
        /// The generator's key for this load, or null when it has none. A reader's (<see cref="PCGComponent.ReadStage"/>
        /// above 0) reads what the generators before it put out round it, so it is asked for in its turn.
        /// </summary>
        private static Key? KeyOf(PCGComponent c)
        {
            if (s_keys.TryGetValue(c, out var known)) return known;
            Key? key = null;
            if (PartsOf(c) is { } parts)
            {
                try
                {
                    if (c.ReadStage > 0)
                    {
                        if (ReadsOf(c) is { } reads) parts.Reads = reads;
                        else parts.Reads = 0;
                        s_parts[c] = parts;
                        s_trace?.Append($"{c.UID} '{c.Entity?.Name}' reads {parts.Reads:x16}\n");
                        if (parts.Reads != 0) key = KeyOf(parts);
                    }
                    else key = KeyOf(parts);
                }
                catch (Exception ex) { Debug.LogWarning("PCGCache", $"'{c.Entity?.Name}': no key ({ex.Message})"); }
            }
            s_keys[c] = key;
            return key;
        }

        /// <summary>The parts of a generator's key known before the run (itself, its code, its surroundings), once a load.</summary>
        private static Parts? PartsOf(PCGComponent c)
        {
            if (s_parts.TryGetValue(c, out var known)) return known;
            Parts? parts = null;
            try { parts = Compute(c); }
            catch (Exception ex) { Debug.LogWarning("PCGCache", $"'{c.Entity?.Name}': no key ({ex.Message})"); }
            if (parts is { } p) s_parts[c] = p;
            Register(c);
            return parts;
        }

        /// <summary>Metres round a reader's area within which the placements of the generators it reads count for its key:
        /// a placement outside can still reach in (a rock mass is up to ~110 m across).</summary>
        public const float ReadsPadding = 128f;

        /// <summary>
        /// What the generators a reader sees put out round its area: each one's records and live placements there (prefab,
        /// place, turn, scale), or its whole key where its output is not all in the world cells. Null when one of those
        /// has no key. Worked out in the reader's turn, when they have all run or been restored.
        /// </summary>
        private static ulong? ReadsOf(PCGComponent c)
        {
            var (min, max, bounded) = s_regions.TryGetValue(c, out var r) ? r : (default, default, false);
            var lo = min - new Vector2(ReadsPadding);
            var hi = max + new Vector2(ReadsPadding);
            // Each generator read is hashed on its own and the hashes summed: the same whatever order they ran or were
            // registered in (one that woke late is last in the list)
            ulong sum = 0, count = 0;
            foreach (var u in s_order)
            {
                if (u == c || u.IsDestroyed || !c.Sees(u)) continue;
                var (umin, umax, ubounded) = s_regions.TryGetValue(u, out var ur) ? ur : (default, default, false);
                if (bounded && ubounded && (umax.X < lo.X || umin.X > hi.X || umax.Y < lo.Y || umin.Y > hi.Y)) continue;
                var one = Hasher.Start();
                one.Add(u.UID);
                if (!u.HasOutput) one.Add(1UL);   // nothing put out
                else if (s_clean.Contains(u.UID))
                {
                    // Its output is all in the world cells (kept or restored in this load): what of it lies round the reader
                    if (WorldCells.OwnerOf(u) is { } o) one.Add(PlacedIn(o, bounded, lo, hi));
                    else one.Add(2UL);
                }
                // Not all in the cells: by its whole key (the editor's; a published game has none and runs the reader)
                else if (!s_player && KeyOf(u) is { } k) one.Add(k);
                else return null;
                sum += one.Finish64();
                count++;
            }
            var reads = Hasher.Start();
            reads.Add(sum);
            reads.Add(count);
            return reads.Finish64() | 1UL;   // never 0, which stands for none
        }

        private static readonly Dictionary<Prefab, ulong> s_prefabHashes = new();

        // An owner's records and live placements within a box, in no order (a sum of each one's hash)
        private static ulong PlacedIn(WorldCells.Owner o, bool bounded, Vector2 lo, Vector2 hi)
        {
            ulong sum = 0, count = 0;
            foreach (var slice in o.Slices)
            {
                if (slice.Gone) continue;
                if (bounded && (slice.Max.X < lo.X || slice.Min.X > hi.X || slice.Max.Y < lo.Y || slice.Min.Y > hi.Y)) continue;
                foreach (int i in slice.Records)
                {
                    var rec = o.Records[i];
                    var w = Vector3.Transform(rec.Position, o.ToWorld);
                    if (bounded && (w.X < lo.X || w.X > hi.X || w.Z < lo.Y || w.Z > hi.Y)) continue;
                    var h = Hasher.Start();
                    h.Add(PrefabHash(o.Kinds[rec.Kind].Prefab));
                    h.Add(w.X); h.Add(w.Y); h.Add(w.Z);
                    h.Add(rec.Rotation.X); h.Add(rec.Rotation.Y); h.Add(rec.Rotation.Z); h.Add(rec.Rotation.W);
                    h.Add(rec.Scale.X); h.Add(rec.Scale.Y); h.Add(rec.Scale.Z);
                    sum += h.Finish64();
                    count++;
                }
            }
            foreach (var e in o.Live)
            {
                if (e == null || e.IsBeingDestroyed || e.Transform == null) continue;
                var p = e.Transform.WorldPosition;
                if (bounded && (p.X < lo.X || p.X > hi.X || p.Z < lo.Y || p.Z > hi.Y)) continue;
                var h = Hasher.Start();
                if (e.Prefab != null) h.Add(PrefabHash(e.Prefab));
                else h.Add(e.Name);
                h.Add(e.Transform.Matrix);
                sum += h.Finish64();
                count++;
            }
            var t = Hasher.Start();
            t.Add(o.ToWorld);
            t.Add(sum);
            t.Add(count);
            return t.Finish64();
        }

        // A prefab as a reader reads it: its GUID and its version, since what a reader keeps clear of is its shape. Placed
        // the same by a generator that ran again over a changed mesh, its readers still run again. A published game takes
        // the version from the stamp its file came with (the build holds what was published); a prefab not in it counts
        // as 0, which no editor version is, so the reader runs.
        private static ulong PrefabHash(Prefab prefab)
        {
            if (s_prefabHashes.TryGetValue(prefab, out var known)) return known;
            var h = Hasher.Start();
            h.Add(prefab.Guid);
            h.Add(VersionInReads(prefab.Guid));
            return s_prefabHashes[prefab] = h.Finish64();
        }

        private static ulong VersionInReads(string? guid)
        {
            if (string.IsNullOrEmpty(guid)) return 0;
            if (!s_player) return s_env?.Assets.VersionOf(guid) ?? 0;
            if (s_oldVersions == null)
            {
                s_oldVersions = new Dictionary<string, ulong>(StringComparer.OrdinalIgnoreCase);
                if (s_oldStamp != null)
                    foreach (var (g, v) in s_oldStamp.Assets) s_oldVersions[g] = v;
            }
            return s_oldVersions.GetValueOrDefault(guid);
        }

        /// <summary>What a key is made of, kept with each entry so a load can say which part changed for a generator it ran.</summary>
        internal struct Parts
        {
            public ulong Own, Code, Env, Ground, Reads;
        }

        private static readonly Dictionary<PCGComponent, Parts> s_parts = new();

        /// <summary>Which part of the key changed for the generators that ran with an entry of an earlier load.</summary>
        private static readonly Dictionary<string, int> s_changed = new();

        /// <summary>
        /// Off by default: when on, each load writes every generator's parts and what went into its own part next to the
        /// cache file (<c>&lt;scene&gt;.trace.txt</c>), so two loads' files can be compared line by line.
        /// </summary>
        public static bool Trace = Environment.GetEnvironmentVariable("FREEFALL_PCGCACHE_TRACE") == "1";
        private static StringBuilder? s_trace;

        private static Parts? Compute(PCGComponent c)
        {
            var env = s_env;
            if (env == null || c.Entity == null || c.Graph == null) return null;
            var parts = new Parts();
            var types = new HashSet<Type>();
            parts.Own = OwnPart(c, env, types, e => AboveHash(e, env));
            parts.Code = CodePart(c, types, noteUsed: true);

            // What lies round it
            bool bounded = c.TryGetRegion(out var min, out var max);
            s_regions[c] = (min, max, bounded);
            parts.Env = env.Around(bounded, min - new Vector2(EnvPadding), max + new Vector2(EnvPadding)).A;
            parts.Ground = env.Ground(bounded, min - new Vector2(EnvPadding), max + new Vector2(EnvPadding));

            // What it reads of other generators comes in its turn (ReadsOf); a generator that reads nothing has this
            parts.Reads = 0x5EAD5EAD5EAD5EADUL;
            s_trace?.Append($"{c.UID} '{c.Entity.Name}' own {parts.Own:x16} code {parts.Code:x16} env {parts.Env:x16}\n");
            return parts;
        }

        // Itself: its components and its spline's as the scene would save them, with their world matrices, and what is above
        // it (its types go into types for the code part)
        private static ulong OwnPart(PCGComponent c, Env env, HashSet<Type> types, Func<Entity, ulong> above)
        {
            var own = Hasher.Start();
            own.Add(Version);
            own.Add(c.UID);
            AddEntity(ref own, c.Entity!, types, env);
            var spline = c.Entity!.GetComponentInChildren<Spline>();
            if (spline?.Entity != null && spline.Entity != c.Entity) AddEntity(ref own, spline.Entity, types, env);
            // and what is above it, as the scene saves it: a run may read it (the rock dresser's table and reaches under
            // its tiles), as the code part has its types. Until 2026-12-06 that counted only as surroundings, through a
            // parent reaching as far as the generators below it (Reach.IsGenerator)
            for (var t = c.Entity.Transform?.Parent; t != null; t = t.Parent)
                if (t.Entity != null) own.Add(above(t.Entity));
            return own.Finish64();
        }

        // Its graph's nodes, its own components' types and whatever is above it (the rock dresser over its tiles)
        private static ulong CodePart(PCGComponent c, HashSet<Type> types, bool noteUsed)
        {
            foreach (var node in c.Graph!.Nodes) types.Add(node.GetType());
            for (var t = c.Entity!.Transform?.Parent; t != null; t = t.Parent)
                if (t.Entity != null)
                    foreach (var component in t.Entity.Components) types.Add(component.GetType());
            var sorted = new List<string>();
            foreach (var type in types)
            {
                // A town's plan over its gardens, a camp over its wood: nothing the load makes comes from their code
                if (MakesNothingAtLoad(type)) continue;
                var version = Code.VersionOf(type);
                if (noteUsed) s_codeUsed[type] = version;
                sorted.Add(type.FullName + "=" + version);
            }
            sorted.Sort(StringComparer.Ordinal);
            var code = Hasher.Start();
            foreach (var s in sorted) code.Add(s);
            return code.Finish64();
        }

        /// <summary>
        /// A script whose code makes nothing a load makes: one that builds only in the editor into what the scene file keeps
        /// (<see cref="BuildsInEditorAttribute"/>: a town's plan) or the game's machinery (<see cref="GameLogicAttribute"/>:
        /// a settlement, a herd, a camp). No generator's key holds its code, whether it stands round the generator or above
        /// it. Until 2026-12-13 the town plans' versions took in 373 script types, the kraken's sea system among them, and
        /// an edit of it made the next save drop the 210 generators round TestWorld's towns and camps.
        /// </summary>
        internal static bool MakesNothingAtLoad(Type type) =>
            type.IsDefined(typeof(BuildsInEditorAttribute), true) || type.IsDefined(typeof(GameLogicAttribute), true);

        private static Key KeyOf(in Parts parts)
        {
            var h = Hasher.Start();
            h.Add(parts.Own);
            h.Add(parts.Code);
            h.Add(parts.Env);
            h.Add(parts.Ground);
            h.Add(parts.Reads);
            return h.Finish();
        }

        private static void AddEntity(ref Hasher h, Entity e, HashSet<Type> types, Env env, bool uid = true)
        {
            if (uid) h.Add(e.UID);
            h.Add(e.Transform.Matrix);
            s_trace?.Append($"  entity {e.UID} '{e.Name}' {e.Transform.Matrix}\n");
            foreach (var component in e.Components)
            {
                if (component is Transform) continue;
                types.Add(component.GetType());
                // Without its own UID: a component made at the load (a rock dress tile's) gets a new one every time
                string yaml = WithoutUids(s_serializer.Serialize(component) ?? "");
                h.Add(yaml);
                s_trace?.Append(yaml).Append('\n');
                foreach (var guid in Guids.In(yaml))
                {
                    ulong v = env.Assets.VersionOf(guid);
                    h.Add(v);
                    s_trace?.Append($"  asset {guid} {v:x16}\n");
                }
            }
        }

        // An entity above generators, hashed as AddEntity hashes the generator's own but for its UID (once a load: the dresser
        // is above 1,343). What it is and where, not which: the dresser's tiles hang under a container it makes at every
        // load with a new UID, and with the UID every tile ran in every load
        private static readonly Dictionary<Entity, ulong> s_aboveHashes = new();

        private static ulong AboveHash(Entity e, Env env)
        {
            lock (s_aboveHashes)
                if (s_aboveHashes.TryGetValue(e, out var known)) return known;
            var h = Hasher.Start();
            s_trace?.Append($"  above {e.UID} '{e.Name}'\n");
            AddEntity(ref h, e, new HashSet<Type>(), env, uid: false);
            ulong hash = h.Finish64();
            lock (s_aboveHashes) s_aboveHashes[e] = hash;
            return hash;
        }

        private static string WithoutUids(string yaml)
        {
            if (!yaml.Contains("UID:", StringComparison.Ordinal)) return yaml;
            var text = new StringBuilder(yaml.Length);
            foreach (var line in yaml.Split('\n'))
                if (!line.TrimStart().StartsWith("UID:", StringComparison.Ordinal)) text.Append(line).Append('\n');
            return text.ToString();
        }

        // Why a generator with an entry of an earlier load ran: which parts of its key changed
        private static void NoteChange(in Parts was, in Parts now)
        {
            string? before = Changed(was, now);
            string key = was.Reads == now.Reads ? before ?? "nothing (?)"
                       : before == null ? "what it reads" : before + "+what it reads";
            s_changed[key] = s_changed.GetValueOrDefault(key) + 1;
        }

        // ── What lies round a generator ──

        /// <summary>
        /// The scene file's entities by where they reach, in a grid of 256 m cells, and the terrains' pages: what a key reads
        /// round a generator. Built once per load from the file the load read and the entities it made.
        /// </summary>
        private sealed class Env
        {
            public readonly AssetVersions Assets = new(AssetVersions.DirtyNow());
            public double BuildMs, ReachMs, ItemsMs, PagesMs;
            // Each item's hash summed, per cell and for the global ones: the same whatever order the file has them in
            private (ulong Sum, ulong Count) _global;
            private readonly Dictionary<(int, int), (ulong Sum, ulong Count)> _cells = new();
            private readonly List<(Vector2 Origin, Vector2 Size, int Resolution, TerrainPages Pages, ulong[] PageHashes)> _terrains = new();
            private bool _pagesStale;

            /// <summary>Each saved entity's item and reach as this Env found them (by UID): a load's, for its scene's saves.</summary>
            public readonly Dictionary<ulong, Reached> Items = new();

            /// <param name="atLoad">At a save: the items and reach the scene's last load found (<see cref="Items"/>). An
            /// entity whose item is the same keeps the load's reach, since what stands below it may be built after a load
            /// works out its keys (Brook Crag's pads and streets build their meshes once the heights are in) and a save
            /// must key as the next load will; one that changed reaches both where it did and where it does now.</param>
            public static Env Build(byte[] yaml, IReadOnlyList<Entity> entities, Dictionary<ulong, Reached>? atLoad = null)
            {
                var sw = Stopwatch.StartNew();
                var env = new Env();
                var byUid = new Dictionary<ulong, Entity>(entities.Count);
                foreach (var e in entities)
                    if (e != null) byUid.TryAdd(e.UID, e);

                var reach = new Reach();
                var groups = new List<(ulong Uid, int Start, int Length)>(Groups(yaml));
                var saved = new HashSet<ulong>(groups.Count);   // entities the file holds: each an item of its own
                foreach (var group in groups) saved.Add(group.Uid);
                foreach (var (uid, start, length) in groups)
                {
                    if (!byUid.TryGetValue(uid, out var entity) || entity.Transform == null || entity.IsBeingDestroyed) continue;
                    // What moves by itself, or rides on what does, is nobody's surroundings: a moored ship's bob, a turning
                    // wheel's angle and the Player's walk were written by every save, and play makes other things under
                    // them than editing does; four ships, a wheel and the Player ran 45 generators at every Play and Stop
                    if (entity.MovesWithParents) continue;
                    long r0 = Stopwatch.GetTimestamp();
                    var box = reach.Of(entity.Transform);
                    env.ReachMs += Stopwatch.GetElapsedTime(r0).TotalMilliseconds;
                    // The sun, the sky, managers: nothing of theirs stands anywhere. A load notes one by its documents alone
                    // (their code and assets are in no key and must not be in the stamp), for a save that finds it reaching
                    // somewhere: unchanged, it reaches nowhere for the next load either
                    Reached before = default;
                    bool known = false;
                    if (atLoad == null)
                    {
                        if (!box.Any)
                        {
                            env.Items[uid] = new Reached(DocumentsHash(yaml, start, length), box);
                            continue;
                        }
                    }
                    else
                    {
                        known = atLoad.TryGetValue(uid, out before);
                        if (known && !before.Box.Any)
                        {
                            if (DocumentsHash(yaml, start, length) == before.Item) continue;
                            known = false;   // changed since: where it reaches now
                        }
                        if (!box.Any && !known) continue;
                    }

                    // Its documents but a generator's own (a neighbour reads what a generator puts out through ReadsOf, and
                    // only if it sees it: a wood's seed changes nothing round it). Its spline and stamps stay: a neighbour
                    // that keeps off painted ground reads a wood's forest floor
                    var h = Hasher.Start();
                    long a0 = Stopwatch.GetTimestamp();
                    foreach (var (docStart, docLength) in DocumentsOf(yaml, start, length))
                    {
                        var doc = new ReadOnlySpan<byte>(yaml, docStart, docLength);
                        h.Add(doc);
                        foreach (var guid in Guids.In(doc)) h.Add(env.Assets.VersionOf(guid));
                    }
                    // and the code of the scripts that make what stands below it at the load (a house's walls, a street's
                    // stamps): on it and on what below it the file does not hold
                    ulong code = reach.CodeOf(entity.Transform, saved);
                    h.Add(code);
                    env.ItemsMs += Stopwatch.GetElapsedTime(a0).TotalMilliseconds;
                    ulong item = h.Finish64();
                    if (known)
                    {
                        if (before.Item == item) box = before.Box;
                        else box.Add(before.Box);
                    }
                    env.Items[uid] = new Reached(item, box);
                    if (!box.Any) continue;
                    s_trace?.Append($"item {uid} '{entity.Name}' {item:x16} code {code:x16} {(box.Global ? "global" : $"{box.Min} {box.Max}")}" +
                                    (known ? before.Item == item ? " (the load's reach)" : " (changed: the load's reach and its own)" : "") + "\n");

                    if (box.Global) { env._global = (env._global.Sum + item, env._global.Count + 1); continue; }
                    var (x0, z0) = CellOf(box.Min);
                    var (x1, z1) = CellOf(box.Max);
                    if ((long)(x1 - x0 + 1) * (z1 - z0 + 1) > 16384) { env._global = (env._global.Sum + item, env._global.Count + 1); continue; }
                    for (int z = z0; z <= z1; z++)
                        for (int x = x0; x <= x1; x++)
                        {
                            var cell = env._cells.GetValueOrDefault((x, z));
                            env._cells[(x, z)] = (cell.Sum + item, cell.Count + 1);
                        }
                }

                env.AddGround();
                env.BuildMs = sw.Elapsed.TotalMilliseconds;
                return env;
            }

            /// <summary>Only the terrains' pages: a published game checks the ground under each generator, nothing else.</summary>
            public static Env GroundOnly()
            {
                var sw = Stopwatch.StartNew();
                var env = new Env();
                env.AddGround();
                env.BuildMs = sw.Elapsed.TotalMilliseconds;
                return env;
            }

            /// <summary>Heights changed during the load: the pages are hashed again when a key next reads them.</summary>
            public void PagesChanged() => _pagesStale = true;

            private void AddGround()
            {
                var env = this;
                _terrains.Clear();
                _pagesStale = false;
                long p0 = Stopwatch.GetTimestamp();
                foreach (var renderer in ComponentCache<TerrainRenderer>.All)
                {
                    if (renderer.IsDestroyed || renderer.Terrain?.Pages is not { } pages || renderer.Transform == null) continue;
                    var p = renderer.Transform.WorldPosition;
                    var hashes = new ulong[pages.PagesAcross * pages.PagesAcross];
                    ParallelWork.For(hashes.Length, i =>
                    {
                        int px = i % pages.PagesAcross, pz = i / pages.PagesAcross;
                        var h = Hasher.Start();
                        var heights = pages.HeightPage(px, pz);
                        if (heights.IsEmpty) h.Add(1UL); else h.Add(MemoryMarshal.AsBytes(heights));
                        var holes = pages.HolePage(px, pz);
                        if (holes.IsEmpty) h.Add(2UL); else h.Add(holes);
                        hashes[i] = h.Finish64();
                    });
                    if (s_trace != null) for (int i = 0; i < hashes.Length; i++) s_trace.Append($"page {i % pages.PagesAcross},{i / pages.PagesAcross} {hashes[i]:x16}\n");
                    env._terrains.Add((new Vector2(p.X, p.Z), renderer.Terrain.TerrainSize, pages.Resolution, pages, hashes));
                }
                env.PagesMs += Stopwatch.GetElapsedTime(p0).TotalMilliseconds;
            }

            private static (int, int) CellOf(Vector2 p) => ((int)MathF.Floor(p.X / CellSize), (int)MathF.Floor(p.Y / CellSize));

            // An entity's documents as the file has them, nothing they reference (for one that reaches nowhere)
            private static ulong DocumentsHash(byte[] yaml, int start, int length)
            {
                var h = Hasher.Start();
                h.Add(new ReadOnlySpan<byte>(yaml, start, length));
                return h.Finish64();
            }

            /// <summary>The scene file's entities that reach an area (or all of them when it has none): one key.</summary>
            public Key Around(bool bounded, Vector2 min, Vector2 max)
            {
                var h = Hasher.Start();
                h.Add(_global.Sum);
                h.Add(_global.Count);
                if (!bounded)
                {
                    var keys = new List<(int, int)>(_cells.Keys);
                    keys.Sort();
                    foreach (var k in keys) { h.Add(k.Item1); h.Add(k.Item2); h.Add(_cells[k].Sum); h.Add(_cells[k].Count); }
                }
                else
                {
                    var (x0, z0) = CellOf(min);
                    var (x1, z1) = CellOf(max);
                    for (int z = z0; z <= z1; z++)
                        for (int x = x0; x <= x1; x++)
                            if (_cells.TryGetValue((x, z), out var cell)) { h.Add(x); h.Add(z); h.Add(cell.Sum); h.Add(cell.Count); }
                }
                return h.Finish();
            }

            /// <summary>The terrains' height and hole pages under an area (or all of them when it has none).</summary>
            public ulong Ground(bool bounded, Vector2 min, Vector2 max)
            {
                if (_pagesStale) AddGround();
                var h = Hasher.Start();
                foreach (var (origin, size, resolution, pages, hashes) in _terrains)
                {
                    int across = pages.PagesAcross;
                    int px0 = 0, pz0 = 0, px1 = across, pz1 = across;   // px1, pz1 exclusive
                    if (bounded)
                    {
                        float toSampleX = (resolution - 1) / MathF.Max(size.X, 1f), toSampleZ = (resolution - 1) / MathF.Max(size.Y, 1f);
                        int sx0 = (int)MathF.Floor((min.X - origin.X) * toSampleX), sz0 = (int)MathF.Floor((min.Y - origin.Y) * toSampleZ);
                        int sx1 = (int)MathF.Ceiling((max.X - origin.X) * toSampleX) + 1, sz1 = (int)MathF.Ceiling((max.Y - origin.Y) * toSampleZ) + 1;
                        if (sx1 <= 0 || sz1 <= 0 || sx0 > resolution - 1 || sz0 > resolution - 1) continue;
                        (px0, pz0, px1, pz1) = pages.PagesOf(Math.Max(0, sx0), Math.Max(0, sz0), Math.Min(resolution, sx1), Math.Min(resolution, sz1));
                    }
                    for (int pz = pz0; pz < pz1; pz++)
                        for (int px = px0; px < px1; px++)
                        {
                            h.Add(px); h.Add(pz);
                            h.Add(hashes[pz * across + px]);
                        }
                }
                return h.Finish64();
            }

            /// <summary>The documents of a group (from a "---" line to the next), a generator's own left out.</summary>
            private static IEnumerable<(int Start, int Length)> DocumentsOf(byte[] yaml, int start, int length)
            {
                int end = start + length;
                int docStart = start;
                bool skip = false;
                int i = start;
                while (i < end)
                {
                    int lineEnd = Array.IndexOf(yaml, (byte)'\n', i, end - i);
                    if (lineEnd < 0) lineEnd = end;
                    bool separator = lineEnd - i >= 3 && yaml[i] == '-' && yaml[i + 1] == '-' && yaml[i + 2] == '-'
                                     && (lineEnd - i == 3 || yaml[i + 3] == '\r');
                    if (separator && i > docStart)
                    {
                        if (!skip) yield return (docStart, i - docStart);
                        docStart = i;
                    }
                    if (separator) skip = StartsWith(yaml, lineEnd + 1, "PCGComponent:");
                    i = lineEnd + 1;
                }
                if (end > docStart && !skip) yield return (docStart, end - docStart);
            }

            /// <summary>Each entity's document group in the file: its Entity document and the component documents after it.</summary>
            private static IEnumerable<(ulong Uid, int Start, int Length)> Groups(byte[] yaml)
            {
                int n = yaml.Length;
                int groupStart = -1;
                ulong groupUid = 0;
                int i = n >= 3 && yaml[0] == 0xEF && yaml[1] == 0xBB && yaml[2] == 0xBF ? 3 : 0;   // the file's BOM
                while (i < n)
                {
                    // Documents begin with a line "---"
                    int lineEnd = Array.IndexOf(yaml, (byte)'\n', i);
                    if (lineEnd < 0) lineEnd = n;
                    bool separator = lineEnd - i >= 3 && yaml[i] == '-' && yaml[i + 1] == '-' && yaml[i + 2] == '-'
                                     && (lineEnd - i == 3 || yaml[i + 3] == '\r');
                    if (separator && StartsWith(yaml, lineEnd + 1, "Entity:"))
                    {
                        if (groupStart >= 0) yield return (groupUid, groupStart, i - groupStart);
                        groupStart = i;
                        groupUid = UidAfter(yaml, lineEnd + 1);
                    }
                    i = lineEnd + 1;
                }
                if (groupStart >= 0) yield return (groupUid, groupStart, n - groupStart);
            }

            private static bool StartsWith(byte[] b, int at, string s)
            {
                if (at + s.Length > b.Length) return false;
                for (int k = 0; k < s.Length; k++)
                    if (b[at + k] != s[k]) return false;
                return true;
            }

            // The "UID: n" line of the document beginning at `at`
            private static ulong UidAfter(byte[] b, int at)
            {
                int end = Math.Min(b.Length, at + 512);
                for (int k = at; k + 5 < end; k++)
                {
                    if (b[k] != 'U' || b[k + 1] != 'I' || b[k + 2] != 'D' || b[k + 3] != ':') continue;
                    int j = k + 4;
                    while (j < end && b[j] == ' ') j++;
                    ulong v = 0;
                    while (j < end && b[j] >= '0' && b[j] <= '9') v = v * 10 + (ulong)(b[j++] - '0');
                    return v;
                }
                return 0;
            }
        }

        /// <summary>Where an entity and everything below it stand on the ground (XZ), worked out once per transform.</summary>
        private sealed class Reach
        {
            public struct Box
            {
                public Vector2 Min, Max;
                public bool HasBox, Global;
                public bool Any => HasBox || Global;

                public void Add(Vector2 min, Vector2 max)
                {
                    if (!(min.X <= max.X && min.Y <= max.Y) || !float.IsFinite(min.X) || !float.IsFinite(max.X)
                        || !float.IsFinite(min.Y) || !float.IsFinite(max.Y)) return;
                    if (!HasBox) { Min = min; Max = max; HasBox = true; return; }
                    Min = Vector2.Min(Min, min);
                    Max = Vector2.Max(Max, max);
                }

                public void Add(in Box other)
                {
                    if (other.Global) Global = true;
                    if (other.HasBox) Add(other.Min, other.Max);
                }
            }

            private readonly Dictionary<Transform, Box> _known = new();
            private readonly Dictionary<Component, WorldCells.Owner> _owners = new();
            private readonly Dictionary<Type, ulong> _scripts = new();
            private readonly HashSet<Type> _types = new();

            /// <summary>
            /// The project scripts that make what stands below an entity at the load (a block's houses, a street's stamps,
            /// which its saved settings do not show): each distinct script type on it and on its descendants the file does
            /// not hold, hashed with its version and summed once. A saved descendant is an item of its own, so a folder over
            /// the whole map carries none of its towns' code; types, not components, so how many pieces a builder made
            /// changes nothing. Only these types go into the stamp. Bodies made at the load and PCG outputs are left out.
            /// </summary>
            public ulong CodeOf(Transform t, HashSet<ulong> saved)
            {
                _types.Clear();
                CollectTypes(t, saved);
                ulong sum = 0;
                foreach (var type in _types) sum += ScriptCode(type);
                return sum;
            }

            private void CollectTypes(Transform t, HashSet<ulong> saved)
            {
                var e = t.Entity;
                if (e == null || e.MovesItself) return;
                foreach (var component in e.Components) _types.Add(component.GetType());
                for (int i = 0; i < t.Count; i++)
                {
                    var child = t.GetChild(i);
                    if (child?.Entity == null || PCGComponent.IsOutput(child.Entity) || saved.Contains(child.Entity.UID)
                        || IsGenerator(child.Entity)) continue;
                    CollectTypes(child, saved);
                }
            }

            // A generator below an entity (the rock dresser's tiles, made at the load): neither its reach nor its code is
            // the entity's. Its code is in its own key, and what it puts out reaches its neighbours through what they read
            // of it (ReadsOf), as a saved generator's does. Counted here until 2026-12-06, the dresser's tiles made it
            // reach the whole map with their code, so an edit of RockDresser.cs changed every generator's surroundings
            private static bool IsGenerator(Entity? e) => e?.GetComponent<PCGComponent>() != null;

            // A project script's type and version, hashed (0 for an engine or editor type), and noted for the stamp. Engine
            // code outside the PCG namespaces is Version's, as for the generators themselves. A script that makes nothing at
            // the load (MakesNothingAtLoad: a town's plan, a settlement) is 0, and not in the stamp
            private ulong ScriptCode(Type type)
            {
                if (_scripts.TryGetValue(type, out var known)) return known;
                ulong v = 0;
                if (type.Assembly != typeof(PCGCache).Assembly && type.FullName is { } name && ScriptType?.Invoke(name) == type
                    && !MakesNothingAtLoad(type))
                {
                    var version = Code.VersionOf(type);
                    s_codeUsed[type] = version;
                    var h = Hasher.Start();
                    h.Add(name);
                    h.Add(version);
                    v = h.Finish64();
                }
                return _scripts[type] = v;
            }

            public Reach()
            {
                foreach (var o in WorldCells.Owners)
                    if (o.Component != null && o.Component is not PCGComponent) _owners[o.Component] = o;
            }

            public Box Of(Transform t)
            {
                if (_known.TryGetValue(t, out var known)) return known;
                var box = new Box();
                var e = t.Entity;
                // What moves by itself (a body made at the load, a ship afloat, a turning wheel: Entity.MovesItself) stands
                // wherever it is this time: where the entity above it reaches must be the same in every load
                if (e != null && e.MovesItself)
                {
                    _known[t] = box;
                    return box;
                }
                if (e != null)
                {
                    foreach (var component in e.Components)
                    {
                        switch (component)
                        {
                            case SkinnedMeshRenderer: break;
                            case PersistentRenderer r when r.BoundingSphere.Radius > 0f:
                                var c = r.BoundingSphere.Center;
                                float rad = r.BoundingSphere.Radius;
                                box.Add(new Vector2(c.X - rad, c.Z - rad), new Vector2(c.X + rad, c.Z + rad));
                                break;
                            case Spline s when s.TryGetWorldBoundsXZ(0f, out var smin, out var smax):
                                box.Add(smin, smax);
                                break;
                            case TerrainStamp stamp:
                                if (stamp.IsGlobal) box.Global = true;
                                else
                                {
                                    try
                                    {
                                        var b = stamp.GetWorldBounds();
                                        box.Add(new Vector2(b.Min.X, b.Min.Z), new Vector2(b.Max.X, b.Max.Z));
                                    }
                                    catch (Exception) { box.Global = true; }
                                }
                                break;
                            case TerrainRenderer tr when tr.Terrain != null:
                                var p = t.WorldPosition;
                                box.Add(new Vector2(p.X, p.Z), new Vector2(p.X + tr.Terrain.TerrainSize.X, p.Z + tr.Terrain.TerrainSize.Y));
                                break;
                        }
                        if (_owners.TryGetValue(component, out var owner) && WorldCells.TryGetBoundsXZ(owner, out var omin, out var omax))
                            box.Add(omin, omax);
                    }
                }
                for (int i = 0; i < t.Count; i++)
                {
                    var child = t.GetChild(i);
                    if (child == null || PCGComponent.IsOutput(child.Entity) || IsGenerator(child.Entity)) continue;
                    var cb = Of(child);
                    box.Add(cb);
                }
                _known[t] = box;
                return box;
            }
        }

        /// <summary>The 32-hex-digit GUIDs in a text (asset references as the scene and the serializer write them).</summary>
        private static class Guids
        {
            public static List<string> In(string text) => In(Encoding.UTF8.GetBytes(text));

            public static List<string> In(ReadOnlySpan<byte> text)
            {
                var found = new List<string>();
                int run = 0;
                for (int i = 0; i <= text.Length; i++)
                {
                    bool hex = i < text.Length && IsHex(text[i]);
                    if (hex) { run++; continue; }
                    bool word = i < text.Length && IsWord(text[i]);
                    if (run == 32 && !word && (i - 33 < 0 || !IsWord(text[i - 33])))
                        found.Add(Encoding.ASCII.GetString(text.Slice(i - 32, 32)).ToLowerInvariant());
                    run = 0;
                }
                return found;
            }

            private static bool IsHex(byte b) => b is >= (byte)'0' and <= (byte)'9' or >= (byte)'a' and <= (byte)'f' or >= (byte)'A' and <= (byte)'F';
            private static bool IsWord(byte b) => IsHex(b) || b is >= (byte)'g' and <= (byte)'z' or >= (byte)'G' and <= (byte)'Z' or (byte)'_';
        }

        /// <summary>
        /// An asset's version: its meta (import time, file size, import settings) and, for a text file (a graph, a prefab, a
        /// material), the versions of the assets it references. One load's worth, remembered.
        /// </summary>
        private sealed class AssetVersions
        {
            private readonly Dictionary<string, ulong> _known = new(StringComparer.OrdinalIgnoreCase);
            private readonly HashSet<string> _dirty;
            private readonly ulong _nonce;
            private static long s_nonces = Random.Shared.NextInt64();

            /// <param name="dirty">The GUIDs of assets edited in memory and not saved (<see cref="DirtyNow"/>).</param>
            public AssetVersions(HashSet<string> dirty)
            {
                _dirty = dirty;
                _nonce = (ulong)Interlocked.Increment(ref s_nonces) * 0x9E3779B97F4A7C15UL;
            }

            /// <summary>Every version worked out (an asset, and what it references), for the stamp.</summary>
            public IEnumerable<KeyValuePair<string, ulong>> Known => _known;

            /// <summary>Whether the asset is edited in memory and not saved.</summary>
            public bool IsDirty(string guid) => _dirty.Contains(guid);

            /// <summary>Whether its version carries this instance's own number (<see cref="Own"/>): it, or the asset its meta
            /// is of, is edited and not saved. Never a terrain, which counts by its pages.</summary>
            public bool IsUnsaved(string guid) =>
                References(guid, out var meta) is not null && meta != null && (_dirty.Contains(guid) || _dirty.Contains(meta.Guid));

            /// <summary>The GUIDs of the loaded assets edited in memory and not saved: their files are not what a run reads.</summary>
            public static HashSet<string> DirtyNow() => Engine.Assets?.DirtyGuids() ?? new HashSet<string>(StringComparer.OrdinalIgnoreCase);

            public ulong VersionOf(string guid)
            {
                if (_known.TryGetValue(guid, out var known)) return known;
                Connect(guid);
                return _known[guid];
            }

            // The asset itself: its meta, and for one edited in memory and not saved a number of this load's own, which no
            // other load's version has (its file is not what a run reads: Play after an unsaved graph edit ran with it)
            private ulong Own(string guid)
            {
                var h = Hasher.Start();
                h.Add(guid.ToLowerInvariant());
                if (References(guid, out var meta) is not null && meta != null)
                {
                    h.Add(meta.Guid);
                    h.Add((ulong)meta.LastImported.Ticks);
                    h.Add((ulong)meta.FileSize);
                    h.Add(meta.ImporterSettings);
                    if (_dirty.Contains(guid) || _dirty.Contains(meta.Guid)) h.Add(_nonce);
                }
                return h.Finish64();
            }

            // What it references: every GUID in its text (a graph, a prefab, a material), never itself. Empty for a binary
            // file or a missing asset; null for none at all (no meta, or a terrain, whose heights are read from its pages
            // and whose asset is saved whenever they are)
            private readonly Dictionary<string, (List<string>? Refs, MetaFile? Meta)> _refs = new(StringComparer.OrdinalIgnoreCase);

            private List<string>? References(string guid, out MetaFile? meta)
            {
                if (_refs.TryGetValue(guid, out var known)) { meta = known.Meta; return known.Refs; }
                meta = AssetDatabase.GetMeta(guid);
                List<string>? refs = null;
                if (meta != null && AssetDatabase.GetAssetTypeName(guid) != "Terrain")
                {
                    refs = new List<string>();
                    if (ReadText(meta) is { } text)
                        foreach (var reference in Guids.In(text))
                            if (!string.Equals(reference, guid, StringComparison.OrdinalIgnoreCase)
                                && !string.Equals(reference, meta.Guid, StringComparison.OrdinalIgnoreCase))
                                refs.Add(reference);
                }
                _refs[guid] = (refs, meta);
                return refs;
            }

            // Tarjan's strongly connected components over the references. Assets that reference each other in a ring get one
            // version together, from all their own and everything the ring references outside it: the same whichever of
            // them is asked for first (a load asks in the scene's order, the publish check in the GUIDs' order). An asset in
            // no ring gets its own and the versions of what it references, in no order.
            private readonly Dictionary<string, (int Index, int Low)> _visit = new(StringComparer.OrdinalIgnoreCase);
            private readonly Stack<string> _stack = new();
            private readonly HashSet<string> _onStack = new(StringComparer.OrdinalIgnoreCase);
            private int _index;

            private void Connect(string guid)
            {
                int index = _index++;
                _visit[guid] = (index, index);
                _stack.Push(guid);
                _onStack.Add(guid);
                if (References(guid, out _) is { } refs)
                    foreach (var r in refs)
                    {
                        if (_known.ContainsKey(r)) continue;
                        if (!_visit.TryGetValue(r, out var rv))
                        {
                            Connect(r);
                            Lower(guid, _visit[r].Low);
                        }
                        else if (_onStack.Contains(r)) Lower(guid, rv.Index);
                    }
                var (own, low) = _visit[guid];
                if (low != own) return;   // in a ring whose root is further up

                var ring = new List<string>();
                string member;
                do
                {
                    member = _stack.Pop();
                    _onStack.Remove(member);
                    ring.Add(member);
                } while (!string.Equals(member, guid, StringComparison.OrdinalIgnoreCase));
                var inRing = new HashSet<string>(ring, StringComparer.OrdinalIgnoreCase);
                ulong owns = 0, outside = 0, outsideCount = 0;
                foreach (var m in ring)
                {
                    owns += Own(m);
                    if (References(m, out _) is { } mrefs)
                        foreach (var r in mrefs)
                            if (!inRing.Contains(r)) { outside += _known[r]; outsideCount++; }
                }
                var h = Hasher.Start();
                h.Add(owns);
                h.Add((ulong)ring.Count);
                h.Add(outside);
                h.Add(outsideCount);
                ulong version = h.Finish64();
                foreach (var m in ring)
                {
                    var mh = Hasher.Start();
                    mh.Add(version);
                    mh.Add(m.ToLowerInvariant());
                    _known[m] = mh.Finish64();
                }
            }

            private void Lower(string guid, int to)
            {
                var v = _visit[guid];
                if (to < v.Low) _visit[guid] = (v.Index, to);
            }

            private readonly Dictionary<string, byte[]?> _texts = new(StringComparer.OrdinalIgnoreCase);

            // Files never read for references: models, pictures, sounds, fonts
            private static readonly HashSet<string> Binary = new(StringComparer.OrdinalIgnoreCase)
            {
                ".fbx", ".obj", ".gltf", ".glb", ".blend", ".png", ".jpg", ".jpeg", ".tga", ".dds", ".exr", ".hdr", ".psd",
                ".tif", ".tiff", ".bmp", ".wav", ".ogg", ".mp3", ".flac", ".ttf", ".otf", ".bin", ".raw", ".r16",
            };

            // A text source file's bytes (no NUL in its first KiB, under 8 MiB); null for a binary one
            private byte[]? ReadText(MetaFile meta)
            {
                if (_texts.TryGetValue(meta.Guid, out var known)) return known;
                byte[]? text = null;
                try
                {
                    // Only the start of a file is read to tell text from binary (a texture or a model is read no further)
                    var path = AssetDatabase.GuidToFullPath(meta.Guid);
                    if (path != null && !Binary.Contains(Path.GetExtension(path)) && File.Exists(path))
                    {
                        using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite, 4096);
                        long length = stream.Length;
                        if (length < 8 << 20)
                        {
                            var head = new byte[(int)Math.Min(length, 1024)];
                            int got = stream.ReadAtLeast(head, head.Length, throwOnEndOfStream: false);
                            if (Array.IndexOf(head, (byte)0, 0, got) < 0)
                            {
                                var bytes = new byte[length];
                                Array.Copy(head, bytes, got);
                                stream.ReadAtLeast(bytes.AsSpan(got), (int)length - got, throwOnEndOfStream: false);
                                text = bytes;
                            }
                        }
                    }
                }
                catch (IOException) { }
                catch (UnauthorizedAccessException) { }
                return _texts[meta.Guid] = text;
            }
        }

        /// <summary>
        /// Code versions. An engine type: its IL with every token read as the member it names, and that of every type of the
        /// engine's PCG and Graph namespaces. A script type: <see cref="ScriptVersion"/>, else its IL the same way.
        /// </summary>
        private static class Code
        {
            // By module and name, never the Type: a script type held here would keep its assembly from unloading after a reload
            private static readonly Dictionary<(Guid, string), string> s_known = new();
            private static (Guid, string) KeyOf(Type type) => (type.Module.ModuleVersionId, type.FullName ?? type.Name);
            private static string? s_engine;
            private static Dictionary<short, OpCode>? s_opcodes;

            public static string VersionOf(Type type)
            {
                lock (s_known)
                {
                    if (s_known.TryGetValue(KeyOf(type), out var known)) return known;
                    string version;
                    if (type.Assembly == typeof(PCGCache).Assembly)
                        version = EngineCode() + ":" + IlOf(type).ToString("x16");
                    else
                        version = ScriptVersion?.Invoke(type) ?? IlOf(type).ToString("x16");
                    return s_known[KeyOf(type)] = version;
                }
            }

            private static string EngineCode()
            {
                if (s_engine != null) return s_engine;
                var names = new List<Type>();
                foreach (var t in typeof(PCGCache).Assembly.GetTypes())
                    // Not the cache itself: how it keys and keeps changes nothing a graph puts out (its file says its format).
                    // The namespaces whole: "Freefall.Graph" as a prefix took in Freefall.Graphics, the renderer's 145 types,
                    // so an edit of GraphicsDevice made every generator of TestWorld run at the next load (2026-12-11)
                    if (t.DeclaringType == null && t != typeof(PCGCache) && t.Namespace is { } ns && (InNamespace(ns, "Freefall.PCG") || InNamespace(ns, "Freefall.Graph")))
                        names.Add(t);
                names.Sort((a, b) => string.CompareOrdinal(a.FullName, b.FullName));
                var h = Hasher.Start();
                foreach (var t in names) { h.Add(t.FullName); h.Add(IlOf(t)); }
                return s_engine = h.Finish64().ToString("x16");
            }

            // A namespace or one inside it ("Freefall.Graph", "Freefall.Graph.Nodes"), never one that only starts alike
            private static bool InNamespace(string ns, string root)
                => ns.Length == root.Length ? ns == root : ns.StartsWith(root, StringComparison.Ordinal) && ns[root.Length] == '.';

            private const BindingFlags All = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly;

            // A type's fields, methods and nested types, its IL read by member
            public static ulong IlOf(Type type)
            {
                var h = Hasher.Start();
                AddType(ref h, type);
                return h.Finish64();
            }

            private static void AddType(ref Hasher h, Type type)
            {
                h.Add(type.FullName);
                h.Add(type.BaseType?.FullName);
                var fields = new List<string>();
                foreach (var f in type.GetFields(All)) fields.Add(f.FieldType.FullName + " " + f.Name);
                fields.Sort(StringComparer.Ordinal);
                foreach (var f in fields) h.Add(f);

                var methods = new List<MethodBase>();
                methods.AddRange(type.GetMethods(All));
                methods.AddRange(type.GetConstructors(All));
                methods.Sort((a, b) => string.CompareOrdinal(a.ToString(), b.ToString()));
                foreach (var m in methods)
                {
                    h.Add(m.ToString());
                    AddIl(ref h, m);
                }

                var nested = new List<Type>(type.GetNestedTypes(BindingFlags.Public | BindingFlags.NonPublic));
                nested.Sort((a, b) => string.CompareOrdinal(a.FullName, b.FullName));
                foreach (var n in nested) AddType(ref h, n);
            }

            private static void AddIl(ref Hasher h, MethodBase method)
            {
                byte[]? il;
                try { il = method.GetMethodBody()?.GetILAsByteArray(); }
                catch (Exception) { il = null; }
                if (il == null) { h.Add(0UL); return; }

                var opcodes = Opcodes();
                var module = method.Module;
                Type[]? typeArgs = method.DeclaringType is { IsGenericType: true } dt ? dt.GetGenericArguments() : null;
                Type[]? methodArgs = method.IsGenericMethod ? method.GetGenericArguments() : null;
                int i = 0;
                while (i < il.Length)
                {
                    short value = il[i++];
                    if (value == 0xFE && i < il.Length) value = (short)(0xFE00 | il[i++]);
                    if (!opcodes.TryGetValue(value, out var op))
                    {
                        // Not an opcode we know: the rest as bytes
                        h.Add(new ReadOnlySpan<byte>(il, i - 1, il.Length - i + 1));
                        return;
                    }
                    h.Add((ulong)(ushort)value);
                    switch (op.OperandType)
                    {
                        case OperandType.InlineNone: break;
                        case OperandType.ShortInlineBrTarget:
                        case OperandType.ShortInlineI:
                        case OperandType.ShortInlineVar:
                            h.Add((ulong)il[i]); i += 1; break;
                        case OperandType.InlineVar:
                            h.Add((ulong)BitConverter.ToUInt16(il, i)); i += 2; break;
                        case OperandType.InlineI:
                        case OperandType.InlineBrTarget:
                        case OperandType.ShortInlineR:
                            h.Add((ulong)BitConverter.ToUInt32(il, i)); i += 4; break;
                        case OperandType.InlineI8:
                        case OperandType.InlineR:
                            h.Add(BitConverter.ToUInt64(il, i)); i += 8; break;
                        case OperandType.InlineSwitch:
                        {
                            int n = BitConverter.ToInt32(il, i);
                            h.Add(n);
                            i += 4;
                            for (int k = 0; k < n; k++, i += 4) h.Add((ulong)BitConverter.ToUInt32(il, i));
                            break;
                        }
                        case OperandType.InlineString:
                        {
                            int token = BitConverter.ToInt32(il, i);
                            i += 4;
                            try { h.Add(module.ResolveString(token)); }
                            catch (Exception) { h.Add((ulong)(uint)token); }
                            break;
                        }
                        case OperandType.InlineField:
                        case OperandType.InlineMethod:
                        case OperandType.InlineTok:
                        case OperandType.InlineType:
                        {
                            int token = BitConverter.ToInt32(il, i);
                            i += 4;
                            try
                            {
                                var member = module.ResolveMember(token, typeArgs, methodArgs);
                                h.Add(member?.DeclaringType?.FullName);
                                h.Add(member?.ToString());
                            }
                            catch (Exception) { h.Add((ulong)(uint)token); }
                            break;
                        }
                        case OperandType.InlineSig:
                            i += 4; break;   // calli: rare, and its signature token says nothing stable
                        default:
                            i += 4; break;
                    }
                }
            }

            private static Dictionary<short, OpCode> Opcodes()
            {
                if (s_opcodes != null) return s_opcodes;
                var map = new Dictionary<short, OpCode>();
                foreach (var f in typeof(OpCodes).GetFields(BindingFlags.Public | BindingFlags.Static))
                    if (f.GetValue(null) is OpCode op) map[op.Value] = op;
                return s_opcodes = map;
            }
        }

        // ── Recording and the file ──

        /// <summary>Takes a run's placements down while handing them on to the world cells.</summary>
        internal sealed class Recorder : IPlacementSink
        {
            private readonly IPlacementSink _inner;
            private readonly List<string> _prefabs = new();
            private readonly Dictionary<Prefab, int> _prefabIndex = new();
            private readonly List<MaterialSwap> _swaps = new();
            private readonly Dictionary<MaterialSwap, int> _swapIndex = new();
            private readonly MemoryStream _body = new();
            private readonly BinaryWriter _writer;

            public int Count { get; private set; }
            public bool Spoiled { get; private set; }
            /// <summary>False: only whether the run can be replayed is noted, no placement is written down.</summary>
            public bool Writes { get; }

            public Recorder(IPlacementSink inner, bool writes)
            {
                _inner = inner;
                _writer = new BinaryWriter(_body);
                Writes = writes;
            }

            public void PlacementsBegin(Entity container) => _inner.PlacementsBegin(container);
            public void PlacementsEnd() => _inner.PlacementsEnd();

            public void Place(Prefab prefab, Vector3 position, Quaternion rotation, Vector3 scale)
            {
                Note(prefab, position, rotation, scale, 0f, SpawnFar.Generator, null);
                _inner.Place(prefab, position, rotation, scale);
            }

            public void Place(Prefab prefab, Vector3 position, Quaternion rotation, Vector3 scale, float ring, SpawnFar far)
            {
                Note(prefab, position, rotation, scale, ring, far, null);
                _inner.Place(prefab, position, rotation, scale, ring, far);
            }

            public void Place(Prefab prefab, Vector3 position, Quaternion rotation, Vector3 scale, float ring, SpawnFar far, MaterialSwap? swap)
            {
                Note(prefab, position, rotation, scale, ring, far, swap);
                _inner.Place(prefab, position, rotation, scale, ring, far, swap);
            }

            private void Note(Prefab prefab, Vector3 position, Quaternion rotation, Vector3 scale, float ring, SpawnFar far, MaterialSwap? swap)
            {
                if (prefab == null) return;   // the world cells skip it too
                if (!_prefabIndex.TryGetValue(prefab, out int p))
                {
                    if (string.IsNullOrEmpty(prefab.Guid)) Spoiled = true;
                    _prefabIndex[prefab] = p = _prefabs.Count;
                    _prefabs.Add(prefab.Guid ?? "");
                }
                int s = -1;
                if (swap != null && !_swapIndex.TryGetValue(swap, out s))
                {
                    foreach (var (from, to) in swap.Pairs)
                        if (string.IsNullOrEmpty(from?.Guid) || string.IsNullOrEmpty(to?.Guid)) Spoiled = true;
                    _swapIndex[swap] = s = _swaps.Count;
                    _swaps.Add(swap);
                }
                if (!Writes) { Count++; return; }
                _writer.Write(p);
                _writer.Write(s);
                _writer.Write(ring);
                _writer.Write((int)far);
                _writer.Write(position.X); _writer.Write(position.Y); _writer.Write(position.Z);
                _writer.Write(rotation.X); _writer.Write(rotation.Y); _writer.Write(rotation.Z); _writer.Write(rotation.W);
                _writer.Write(scale.X); _writer.Write(scale.Y); _writer.Write(scale.Z);
                Count++;
            }

            /// <summary>The prefabs' GUIDs, the swaps' pairs, then the placements in the order they came.</summary>
            public byte[] ToArray()
            {
                using var head = new MemoryStream();
                using var w = new BinaryWriter(head);
                w.Write(_prefabs.Count);
                foreach (var guid in _prefabs) w.Write(guid);
                w.Write(_swaps.Count);
                foreach (var swap in _swaps)
                {
                    var pairs = new List<KeyValuePair<Material, Material>>(swap.Pairs);
                    w.Write(pairs.Count);
                    foreach (var (from, to) in pairs) { w.Write(from.Guid ?? ""); w.Write(to.Guid ?? ""); }
                }
                w.Write(Count);
                _writer.Flush();
                w.Write(_body.GetBuffer(), 0, (int)_body.Length);
                w.Flush();
                return head.ToArray();
            }
        }

        // An entry's prefabs and swaps loaded, and where its placements' count is in its bytes; false when one is missing
        private static bool Decode(Entry entry, out Prefab?[] prefabs, out MaterialSwap?[] swaps, out int at)
        {
            at = 0;
            using var reader = new BinaryReader(new MemoryStream(entry.Data, entry.Offset, entry.Length, writable: false));
            prefabs = new Prefab?[reader.ReadInt32()];
            for (int i = 0; i < prefabs.Length; i++)
            {
                var guid = reader.ReadString();
                prefabs[i] = Engine.Assets.LoadByGuid<Prefab>(guid);
                if (prefabs[i] == null) { swaps = Array.Empty<MaterialSwap?>(); return false; }
            }
            swaps = new MaterialSwap?[reader.ReadInt32()];
            for (int i = 0; i < swaps.Length; i++)
            {
                int n = reader.ReadInt32();
                var pairs = new List<(Material?, Material?)>(n);
                for (int k = 0; k < n; k++)
                {
                    var from = Engine.Assets.LoadByGuid<Material>(reader.ReadString());
                    var to = Engine.Assets.LoadByGuid<Material>(reader.ReadString());
                    if (from == null || to == null) return false;
                    pairs.Add((from, to));
                }
                swaps[i] = MaterialSwap.Of(pairs);
            }
            at = entry.Offset + (int)reader.BaseStream.Position;
            return true;
        }

        // ── The file: magic, format, the stamp, then the entries ──

        // What this load's keys were made from (written with its entries)
        private static Stamp StampOfLoad()
        {
            var stamp = new Stamp { Scene = s_sceneHash };
            if (s_env != null)
                foreach (var (guid, version) in s_env.Assets.Known)
                    stamp.Assets.Add((guid.ToLowerInvariant(), version));
            foreach (var (type, version) in s_codeUsed)
                stamp.Code.Add((type.FullName ?? type.Name, version));
            stamp.Assets.Sort((a, b) => string.CompareOrdinal(a.Guid, b.Guid));
            stamp.Code.Sort((a, b) => string.CompareOrdinal(a.Type, b.Type));
            return stamp;
        }

        private static Stamp ReadStamp(BinaryReader r)
        {
            var stamp = new Stamp { Scene = r.ReadUInt64() };
            int assets = r.ReadInt32();
            for (int i = 0; i < assets; i++) stamp.Assets.Add((r.ReadString(), r.ReadUInt64()));
            int code = r.ReadInt32();
            for (int i = 0; i < code; i++) stamp.Code.Add((r.ReadString(), r.ReadString()));
            return stamp;
        }

        /// <summary>A cache file's stamp alone (its head), or null when there is none or it is of another format.</summary>
        public static Stamp? ReadStamp(string path)
        {
            if (!Artifacts.Exists(path)) return null;
            using var stream = Artifacts.Open(path);
            using var r = new BinaryReader(stream);
            if (stream.Length < 12 || r.ReadUInt32() != Magic || r.ReadInt32() != FileFormat) return null;
            return ReadStamp(r);
        }

        private static (Stamp? Stamp, Dictionary<ulong, Entry>? Entries) Read(string path)
        {
            if (!Artifacts.Exists(path)) return (null, null);
            byte[] data;
            using (var stream = Artifacts.Open(path))
            {
                data = new byte[stream.Length];
                stream.ReadExactly(data);
            }
            if (data.Length < 12 || BitConverter.ToUInt32(data, 0) != Magic || BitConverter.ToInt32(data, 4) != FileFormat) return (null, null);

            int at;
            Stamp stamp;
            using (var r = new BinaryReader(new MemoryStream(data, writable: false)))
            {
                r.BaseStream.Position = 8;
                stamp = ReadStamp(r);
                at = (int)r.BaseStream.Position;
            }
            int count = BitConverter.ToInt32(data, at);
            at += 4;
            const int head = 72;
            var entries = new Dictionary<ulong, Entry>(count);
            for (int i = 0; i < count; i++)
            {
                if (at + head > data.Length) return (stamp, null);
                var e = new Entry
                {
                    Uid = BitConverter.ToUInt64(data, at),
                    Key = new Key { A = BitConverter.ToUInt64(data, at + 8), B = BitConverter.ToUInt64(data, at + 16) },
                    Parts = new Parts
                    {
                        Own = BitConverter.ToUInt64(data, at + 24), Code = BitConverter.ToUInt64(data, at + 32),
                        Env = BitConverter.ToUInt64(data, at + 40), Ground = BitConverter.ToUInt64(data, at + 48),
                        Reads = BitConverter.ToUInt64(data, at + 56),
                    },
                    Placements = BitConverter.ToInt32(data, at + 64),
                    Length = BitConverter.ToInt32(data, at + 68),
                    Offset = at + head,
                    Data = data,
                };
                if (e.Length < 0 || e.Offset + e.Length > data.Length) return (stamp, null);
                entries[e.Uid] = e;
                at = e.Offset + e.Length;
            }
            return (stamp, entries);
        }

        private static void Write(string path, Stamp stamp, List<Entry> entries)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            entries.Sort((a, b) => a.Uid.CompareTo(b.Uid));
            var temp = path + ".tmp";
            using (var stream = new FileStream(temp, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20))
            using (var w = new BinaryWriter(stream))
            {
                w.Write(Magic);
                w.Write(FileFormat);
                w.Write(stamp.Scene);
                w.Write(stamp.Assets.Count);
                foreach (var (guid, version) in stamp.Assets) { w.Write(guid); w.Write(version); }
                w.Write(stamp.Code.Count);
                foreach (var (type, version) in stamp.Code) { w.Write(type); w.Write(version); }
                w.Write(entries.Count);
                foreach (var e in entries)
                {
                    w.Write(e.Uid);
                    w.Write(e.Key.A);
                    w.Write(e.Key.B);
                    w.Write(e.Parts.Own); w.Write(e.Parts.Code); w.Write(e.Parts.Env); w.Write(e.Parts.Ground); w.Write(e.Parts.Reads);
                    w.Write(e.Placements);
                    w.Write(e.Length);
                    w.Write(e.Data, e.Offset, e.Length);
                }
            }
            File.Move(temp, path, overwrite: true);
        }

        // ── Publishing ──

        /// <summary>Finds a project script type by its full name, for <see cref="CheckForBuild"/> (set by the editor).</summary>
        public static Func<string, Type?>? ScriptType;

        /// <summary>
        /// Whether a scene's cache file may go into a build: its stamp against the scene's YAML as it will be packed, and every
        /// asset and code version its keys used, worked out again now. Null when it may; else why not, in words. For the
        /// editor's publish scan (any thread: it reads metas, text files and types, nothing of the scene that is open).
        /// </summary>
        public static string? CheckForBuild(string sceneGuid, byte[] sceneYaml)
        {
            WaitForWrite();   // a load that just ended may still be writing the file
            var path = PathOf(sceneGuid);
            Stamp? stamp;
            try { stamp = ReadStamp(path); }
            catch (Exception ex) { return $"its file could not be read ({ex.Message})"; }
            if (stamp == null) return "it has not been loaded in the editor since the cache came (no file)";

            var scene = Hasher.Start();
            scene.Add(sceneYaml);
            if (scene.Finish64() != stamp.Scene) return "the scene file changed after its last load or save in the editor (outside the editor, or saved during a load or in play)";

            var assets = new AssetVersions(AssetVersions.DirtyNow());
            foreach (var (guid, version) in stamp.Assets)
                if (assets.VersionOf(guid) != version)
                    // An unsaved one never matches (a terrain counts by its pages, never its file, so it may be unsaved)
                    return $"{AssetDatabase.ResolveFriendlyName(guid) ?? guid} " +
                           (assets.IsDirty(guid) ? "has changes that are not saved" : "changed after its last load");

            foreach (var (name, version) in stamp.Code)
            {
                var type = typeof(PCGCache).Assembly.GetType(name) ?? ScriptType?.Invoke(name);
                if (type == null) return $"the type {name} is gone";
                if (Code.VersionOf(type) != version) return $"the code of {name} changed after its last load";
            }
            return null;
        }

        // ── The scene saved ──

        /// <summary>
        /// The editor saved the open scene in edit mode: its cache file follows the file. A publish packs the cache only
        /// while its stamp is the scene as saved, and the stamp was the last load's, so any save after a load left the whole
        /// file out of the next build (2026-12-04: TestWorld saved a minute before a publish, and the game ran all 2,124
        /// generators). Here every generator's parts are worked out again from the saved YAML and the entities as they
        /// stand, as a load works them out before its runs; an entity whose item the scene's last load found the same
        /// reaches where it reached then (Brook Crag's pads build their meshes after a load's keys, and their bigger reach
        /// at a save dropped 27 entries on every save). An entry whose own, code, surroundings and ground parts still
        /// match stays (what a reader reads, the next load or the game works out in its turn), the rest go, and the stamp
        /// becomes the saved file's. The next load runs what went, as it would have anyway, and a build only that. Main
        /// thread, no load running; the file is read and written again on a worker (<see cref="WaitForWrite"/>).
        /// </summary>
        public static void SceneSaved(SceneAsset? scene, IReadOnlyList<Entity> entities)
        {
            // In play the entities are the game's; during a load its own keys come at its end
            if (!Enabled || !Engine.HostedByEditor || !Engine.IsEditor) return;
            if (scene?.Yaml == null || string.IsNullOrEmpty(scene.Guid)) return;
            if (s_active || s_reading != null || SceneManager.Loading is { IsDone: false }) return;
            var path = PathOf(scene.Guid);
            WaitForWrite();
            Stamp? old;
            try { old = ReadStamp(path); }
            catch (Exception ex) { Debug.LogWarning("PCGCache", $"Reading '{path}' failed: {ex.Message}"); return; }
            if (old == null) return;   // never loaded in the editor: its first load keys it

            var sw = Stopwatch.StartNew();
            var parts = new Dictionary<ulong, Parts>();
            Dictionary<ulong, Entry> fresh;
            Dictionary<string, int> let;
            Stamp stamp;
            string? trace = null;
            // The reach the last load found, if it was of this scene: what is built after a load's keys must not count
            var atLoad = s_reachAtLoad is { } last && string.Equals(last.Path, path, StringComparison.OrdinalIgnoreCase) ? last.Items : null;
            try
            {
                s_trace = Trace ? new StringBuilder() : null;
                s_env = Env.Build(scene.Yaml, entities, atLoad);
                foreach (var c in ComponentCache<PCGComponent>.All)
                    if (!c.IsDestroyed && c.Entity is { IsBeingDestroyed: false } && Compute(c) is { } p)
                    {
                        parts[c.UID] = p;
                        s_parts[c] = p;
                        Register(c);
                    }
                fresh = KeepEditRuns(parts, out let);
                stamp = StampOfSave(scene.Yaml);
                trace = s_trace?.ToString();
            }
            catch (Exception ex)
            {
                Debug.LogWarning("PCGCache", $"'{scene.Name}' saved: its keys could not be worked out, the cache file stays as it was ({ex.Message})");
                return;
            }
            finally { Reset(); }
            double keysMs = sw.Elapsed.TotalMilliseconds;
            if (trace != null)
            {
                try { File.WriteAllText(Path.ChangeExtension(path, ".save.trace.txt"), trace); }
                catch (IOException) { }
            }

            string name = scene.Name;
            var before = s_writing;
            s_writing = Task.Run(() =>
            {
                before?.Wait();
                try
                {
                    var (fileStamp, entries) = Read(path);
                    if (fileStamp == null || entries == null) return;
                    // The runs a load from memory set aside (Play or Stop without a save): an entry whose own one no longer
                    // matches takes the run set aside for it where that matches the scene as saved, all four parts
                    var asidePath = AsidePath(path);
                    Dictionary<ulong, Entry>? aside = null;
                    try { aside = Read(asidePath).Entries; }
                    catch (Exception ex) { Debug.LogWarning("PCGCache", $"Reading the runs set aside in '{asidePath}' failed: {ex.Message}"); }
                    var kept = new List<Entry>(entries.Count);
                    var changes = new Dictionary<string, int>();
                    int renewed = 0, fromAside = 0;
                    foreach (var e in entries.Values)
                    {
                        // Ran again since and kept from that run: this entry's placements are what it put out before
                        if (fresh.ContainsKey(e.Uid)) { renewed++; continue; }
                        string? change = parts.TryGetValue(e.Uid, out var now) ? Changed(e.Parts, now) : "gone";
                        if (change == null) kept.Add(e);
                        else if (change != "gone" && aside != null && aside.TryGetValue(e.Uid, out var set) && Changed(set.Parts, now) == null)
                        {
                            kept.Add(set);
                            fromAside++;
                        }
                        else changes[change] = changes.GetValueOrDefault(change) + 1;
                    }
                    // and the runs set aside of generators the file had no entry for
                    if (aside != null)
                        foreach (var set in aside.Values)
                            if (!entries.ContainsKey(set.Uid) && !fresh.ContainsKey(set.Uid) && parts.TryGetValue(set.Uid, out var now) && Changed(set.Parts, now) == null)
                            {
                                kept.Add(set);
                                fromAside++;
                            }
                    kept.AddRange(fresh.Values);
                    // The scene's generators the file holds no entry for now: a publish before the next load says so
                    var held = new HashSet<ulong>(kept.Count);
                    foreach (var e in kept) held.Add(e.Uid);
                    int missing = 0;
                    foreach (var uid in parts.Keys) if (!held.Contains(uid)) missing++;
                    WriteGaps(path, missing, parts.Count, changes.Count > 0 ? "dropped at a save for a change of " + string.Join(", ", ToList(changes)) : null);
                    if (fresh.Count == 0 && fromAside == 0 && kept.Count == entries.Count && SameStamp(stamp, fileStamp))
                    {
                        if (aside != null) try { File.Delete(asidePath); } catch (IOException) { }
                        Debug.LogAlways($"[PCGCache] '{name}' saved: all {kept.Count:N0} entries hold, file unchanged (keys {keysMs:F0} ms)");
                        return;
                    }
                    var w = Stopwatch.StartNew();
                    Write(path, stamp, kept);
                    s_lastWriteMs = w.Elapsed.TotalMilliseconds;
                    // What was set aside and matched is in the file now; the rest was of a scene that is not this one
                    if (aside != null) try { File.Delete(asidePath); } catch (IOException) { }
                    Debug.LogAlways($"[PCGCache] '{name}' saved: {kept.Count - fresh.Count - fromAside:N0} of {entries.Count:N0} entries hold" +
                                    (changes.Count > 0 ? " (dropped for a change of " + string.Join(", ", ToList(changes)) + ")" : "") +
                                    (changes.Count > 0 && CodeChanges(fileStamp, stamp) is { } scripts ? "; scripts changed since its keys: " + scripts : "") +
                                    (fromAside > 0 ? $"; {fromAside:N0} taken from runs a load from memory set aside" : "") +
                                    (fresh.Count > 0 ? $"; {fresh.Count:N0} kept from runs since the load ({renewed:N0} of them in place of an entry)" : "") +
                                    (let.Count > 0 ? "; runs since the load let go: " + string.Join(", ", ToList(let)) : "") +
                                    $", stamped with the saved scene (keys {keysMs:F0} ms, file written in {s_lastWriteMs:F0} ms)");
                }
                catch (Exception ex) { Debug.LogWarning("PCGCache", $"Writing '{path}' after the save failed: {ex.Message}"); }
            });
        }

        /// <summary>
        /// At a save: the entries of the generators that ran since the load or the save before, from those runs, where the
        /// runs are what a load would put out now (see <see cref="EditRun"/>). Every generator's surroundings and ground
        /// become where its next runs start from. <paramref name="let"/> says why runs were not kept. Main thread, inside
        /// the save's keys (s_env, s_parts, s_order).
        /// </summary>
        private static Dictionary<ulong, Entry> KeepEditRuns(Dictionary<ulong, Parts> parts, out Dictionary<string, int> let)
        {
            var fresh = new Dictionary<ulong, Entry>();
            let = new Dictionary<string, int>();
            // What is all in the world cells now, for the readers' reads (ReadsOf)
            s_clean.UnionWith(s_cleanNow);
            var order = new List<PCGComponent>(s_order);
            order.Sort(PCGComponent.CompareOrder);
            foreach (var c in order)
            {
                if (!parts.TryGetValue(c.UID, out var p)) continue;
                bool settled = s_settled.TryGetValue(c.UID, out var was) && was.Env == p.Env && was.Ground == p.Ground;
                s_settled[c.UID] = (p.Env, p.Ground);
                if (!s_edited.TryGetValue(c.UID, out var run)) continue;
                string? why = !settled ? "surroundings or ground changed"
                            : run.Own != p.Own ? "itself changed since"
                            : run.Code != p.Code ? "code changed since"
                            : c.ReadStage > 0 && !ReadAfter(c, run.Seq) ? "what it reads ran after it"
                            : null;
                if (why == null && c.ReadStage > 0)
                {
                    if (ReadsOf(c) is { } reads) p.Reads = reads;
                    else why = "what it reads has no key";
                }
                if (why != null)
                {
                    let[why] = let.GetValueOrDefault(why) + 1;
                    s_edited.Remove(c.UID);   // nothing that changes back can make it right again
                    continue;
                }
                fresh[c.UID] = new Entry
                {
                    Uid = c.UID, Key = KeyOf(p), Parts = p, Data = run.Data, Offset = 0, Length = run.Data.Length,
                    Placements = run.Placements,
                };
            }
            foreach (var uid in fresh.Keys) s_edited.Remove(uid);   // the file has them; a run after this one replaces it
            return fresh;
        }

        // Every generator a reader reads round its area last ran or was put back before the reader's run: the editor reruns a
        // reader after what it reads (PCGScheduler.OutputChanged), and this is that order seen
        private static bool ReadAfter(PCGComponent c, long seq)
        {
            var (min, max, bounded) = s_regions.TryGetValue(c, out var r) ? r : (default, default, false);
            var lo = min - new Vector2(ReadsPadding);
            var hi = max + new Vector2(ReadsPadding);
            foreach (var u in s_order)
            {
                if (u == c || u.IsDestroyed || !c.Sees(u)) continue;
                var (umin, umax, ubounded) = s_regions.TryGetValue(u, out var ur) ? ur : (default, default, false);
                if (bounded && ubounded && (umax.X < lo.X || umin.X > hi.X || umax.Y < lo.Y || umin.Y > hi.Y)) continue;
                if (s_lastRun.TryGetValue(u.UID, out var at)) { if (at > seq) return false; }
                else if (u.HasOutput) return false;
            }
            return true;
        }

        // Which of the parts known before a run differ ("itself+surroundings"), or null when none does
        private static string? Changed(in Parts was, in Parts now)
        {
            var why = new List<string>(4);
            if (was.Own != now.Own) why.Add("itself");
            if (was.Code != now.Code) why.Add("code");
            if (was.Env != now.Env) why.Add("surroundings");
            if (was.Ground != now.Ground) why.Add("ground");
            return why.Count == 0 ? null : string.Join("+", why);
        }

        // The stamp of a file keyed again at a save, as a load's (StampOfLoad) but for the readers' turns, which a save
        // does not go through: the saved YAML, the asset and code versions the keys used as they are now, and the prefabs
        // the generators placed (what a reader reads, PrefabHash; a published game takes their versions from here, and a
        // reader whose prefab is missing runs). None edited and not saved: no publish could match it, and the entries
        // that used one went with it. Nothing carried over from the file's old stamp, which would keep what no key uses
        // any more checked at every publish until the next load
        private static Stamp StampOfSave(byte[] yaml)
        {
            var scene = Hasher.Start();
            scene.Add(yaml);
            var stamp = new Stamp { Scene = scene.Finish64() };
            var assets = s_env!.Assets;
            foreach (var o in WorldCells.Owners)
            {
                if (o.Component is not PCGComponent) continue;
                foreach (var kind in o.Kinds)
                    if (kind.Prefab?.Guid is { Length: > 0 } guid) assets.VersionOf(guid);
                foreach (var e in o.Live)
                    if (e?.Prefab?.Guid is { Length: > 0 } guid) assets.VersionOf(guid);
            }
            foreach (var (guid, version) in assets.Known)
                if (!assets.IsUnsaved(guid)) stamp.Assets.Add((guid.ToLowerInvariant(), version));
            foreach (var (type, version) in s_codeUsed)
                stamp.Code.Add((type.FullName ?? type.Name, version));
            stamp.Assets.Sort((a, b) => string.CompareOrdinal(a.Guid, b.Guid));
            stamp.Code.Sort((a, b) => string.CompareOrdinal(a.Type, b.Type));
            return stamp;
        }
    }
}
