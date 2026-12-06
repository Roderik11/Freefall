using System.Numerics;
using System.Text;
using Freefall.Base;
using Freefall.Components;
using Freefall.Graphics;

namespace Freefall.World
{
    /// <summary>
    /// The scene as hashes: what two loads of it, or a client's world and its server's, are compared by.
    /// <list type="bullet">
    /// <item><see cref="ByEntity"/>: per entity (the top-level ones, or the children of one), a sum over the static meshes
    /// under it (which mesh, where), with the world cells' records counted under their generator as the entities they
    /// would be, in place of the near cells' copies. The editor's scene_fingerprint lists it, to find a generator whose
    /// output is not reproducible. 'Exact' covers every bit of the world matrices, 'coarse' only positions to the centimetre,
    /// so a difference in 'exact' alone is float noise.</item>
    /// <item><see cref="OfWorld"/>: the world fingerprint a client of a server reports when it has loaded the server's scene
    /// (Freefall.Net): the same sums over what both a client and a server hold (a server skips [ClientOnly] components, has
    /// no instances or far forms, and its viewers stand elsewhere), the scene's colliders, and the terrain's height pages.</item>
    /// </list>
    /// Sums, so the order things are enumerated in does not matter; hashes deterministic across processes (no
    /// string.GetHashCode).
    /// </summary>
    public static class SceneFingerprint
    {
        /// <summary>Meshes under one entity: how many, and the exact and coarse sums of their hashes.</summary>
        public sealed class Sum
        {
            public int Count;
            public ulong Exact, Coarse;
            public int Colliders;
            public ulong ColliderSum;
        }

        /// <summary>
        /// Per entity, its meshes' sums: the top-level entities, or the children of <paramref name="under"/>. Records of the
        /// world cells count under the entity their generator is under. <paramref name="include"/> leaves entities out (the
        /// network's fingerprint: what only one side has).
        /// </summary>
        public static Dictionary<Entity, Sum> ByEntity(Entity? under = null, Func<Entity, bool>? include = null, bool colliders = false)
        {
            var sums = new Dictionary<Entity, Sum>();
            if (under == null)
            {
                foreach (var entity in EntityManager.Entities)
                {
                    if (entity.Transform?.Parent != null) continue;
                    if (include != null && !include(entity)) continue;
                    var sum = new Sum();
                    Visit(entity.Transform, sum, include, colliders);
                    sums[entity] = sum;
                }
            }
            else
            {
                for (int i = 0; i < under.Transform.Count; i++)
                {
                    if (under.Transform.GetChild(i)?.Entity is not { } child) continue;
                    if (include != null && !include(child)) continue;
                    var sum = new Sum();
                    Visit(child.Transform, sum, include, colliders);
                    sums[child] = sum;
                }
            }

            // The world cells' records count under their generator's top-level entity, each with the matrix its entity
            // would have, in place of the near cells' copies (skipped above): the scene as with every placement an entity,
            // wherever the viewers stand
            WorldCells.VisitRecords((owner, mesh, world) =>
            {
                var top = owner?.Entity?.Transform;
                while (top?.Parent != null && top.Parent.Entity != under) top = top.Parent;
                if (top?.Entity == null || !sums.TryGetValue(top.Entity, out var sum)) return;
                Add(sum, mesh, world);
            });

            // The live placements (doors, lights, hearths: entities wherever they stand) are never saved: left out by an
            // include that keeps to what is saved, they are the world all the same, and count under their generator
            if (include != null)
            {
                WorldCells.VisitLive((owner, entity) =>
                {
                    if (!entity.DontSave) return;   // counted already, under its parents
                    var top = owner?.Entity?.Transform;
                    while (top?.Parent != null && top.Parent.Entity != under) top = top.Parent;
                    if (top?.Entity == null || !sums.TryGetValue(top.Entity, out var sum)) return;
                    Visit(entity.Transform, sum, null, colliders);
                });
            }
            return sums;
        }

        private static void Visit(Transform transform, Sum sum, Func<Entity, bool>? include, bool colliders)
        {
            if (transform == null) return;

            // A near world cell's copies: their records are counted instead
            if (WorldCells.IsCellCopy(transform.Entity)) return;
            if (include != null && !include(transform.Entity)) return;

            foreach (var component in transform.Entity.Components)
            {
                if (component is MeshRenderer { Enabled: true, Mesh: { } mesh })
                    Add(sum, mesh, transform.Matrix);
                else if (colliders && component is Collider { Enabled: true } collider and not TerrainCollider)
                    AddCollider(sum, collider, transform.Matrix);
            }

            for (int i = 0; i < transform.Count; i++)
                Visit(transform.GetChild(i), sum, include, colliders);
        }

        private static void Add(Sum sum, Mesh mesh, Matrix4x4 m)
        {
            // Generated meshes (RuntimeMesh) get a new GUID-based name on every build: hash what they contain
            ulong meshHash = mesh.IsDynamic ? Content(mesh) : Mix(Text(mesh.Name), (ulong)(mesh.Positions?.Length ?? 0));

            ulong e = meshHash;
            e = Mix(e, m.M11); e = Mix(e, m.M12); e = Mix(e, m.M13);
            e = Mix(e, m.M21); e = Mix(e, m.M22); e = Mix(e, m.M23);
            e = Mix(e, m.M31); e = Mix(e, m.M32); e = Mix(e, m.M33);
            e = Mix(e, m.M41); e = Mix(e, m.M42); e = Mix(e, m.M43);

            ulong c = meshHash;
            c = Mix(c, (ulong)(long)MathF.Round(m.M41 * 100f));
            c = Mix(c, (ulong)(long)MathF.Round(m.M42 * 100f));
            c = Mix(c, (ulong)(long)MathF.Round(m.M43 * 100f));

            sum.Count++;
            sum.Exact += e;
            sum.Coarse += c;
        }

        // A collider by its kind, its shape's numbers and where it is (to the centimetre)
        private static void AddCollider(Sum sum, Collider collider, Matrix4x4 m)
        {
            ulong h = Text(collider.GetType().Name);
            h = Mix(h, (ulong)(long)MathF.Round(collider.Offset.X * 100f));
            h = Mix(h, (ulong)(long)MathF.Round(collider.Offset.Y * 100f));
            h = Mix(h, (ulong)(long)MathF.Round(collider.Offset.Z * 100f));
            switch (collider)
            {
                case BoxCollider box:
                    h = Mix(h, box.Size.X); h = Mix(h, box.Size.Y); h = Mix(h, box.Size.Z);
                    break;
                case SphereCollider sphere:
                    h = Mix(h, sphere.Radius);
                    break;
                case CapsuleCollider capsule:
                    h = Mix(h, capsule.Radius); h = Mix(h, capsule.Height);
                    break;
                case MeshCollider { Mesh: { } mesh }:
                    // A generated mesh (a street's RuntimeMesh) is named by a new GUID in every process: by what it holds
                    h = Mix(h, mesh.IsDynamic ? Content(mesh) : Text(mesh.Name));
                    break;
            }
            h = Mix(h, (ulong)(long)MathF.Round(m.M41 * 100f));
            h = Mix(h, (ulong)(long)MathF.Round(m.M42 * 100f));
            h = Mix(h, (ulong)(long)MathF.Round(m.M43 * 100f));
            sum.Colliders++;
            sum.ColliderSum += h;
        }

        private static ulong Content(Mesh mesh)
        {
            ulong h = 1;
            if (mesh.Positions != null)
                foreach (var p in mesh.Positions)
                {
                    h = Mix(h, p.X); h = Mix(h, p.Y); h = Mix(h, p.Z);
                }
            return Mix(h, (ulong)(mesh.CpuIndices?.Length ?? 0));
        }

        // ── The world fingerprint (the network's) ──

        /// <summary>
        /// A world in a few numbers: the meshes of the scene's entities and the world cells' records (exact and coarse sums),
        /// the scene's colliders, the terrain's height pages, and one total over them. A client of a server sends it when it
        /// has loaded the server's scene; the server compares it with its own.
        /// </summary>
        public struct World
        {
            public ulong Total;
            public int Meshes;
            public ulong MeshesExact, MeshesCoarse;
            public int Colliders;
            public ulong ColliderSum;
            public int TerrainPages;
            public ulong Terrain;

            public override readonly string ToString() =>
                $"{Total:x16} ({Meshes:N0} meshes {MeshesCoarse:x16}, exact {MeshesExact:x16}; {Colliders:N0} colliders {ColliderSum:x16}; " +
                $"{TerrainPages} terrain pages {Terrain:x16})";

            /// <summary>What differs from <paramref name="other"/>, in words for the log and the refusal.</summary>
            public readonly string Differences(in World other)
            {
                var parts = new List<string>();
                if (Meshes != other.Meshes || MeshesCoarse != other.MeshesCoarse)
                    parts.Add($"meshes {Meshes:N0} {MeshesCoarse:x16} here, {other.Meshes:N0} {other.MeshesCoarse:x16} there");
                else if (MeshesExact != other.MeshesExact)
                    parts.Add("meshes the same to the centimetre but not to the bit");
                if (Colliders != other.Colliders || ColliderSum != other.ColliderSum)
                    parts.Add($"colliders {Colliders:N0} here, {other.Colliders:N0} there");
                if (TerrainPages != other.TerrainPages || Terrain != other.Terrain)
                    parts.Add($"terrain heights ({TerrainPages} pages here, {other.TerrainPages} there)");
                if (parts.Count == 0 && Total != other.Total) parts.Add("the totals");
                return parts.Count == 0 ? "nothing" : string.Join("; ", parts);
            }

            public readonly void Write(Net.NetWriter w)
            {
                w.Put(Total);
                w.Put(Meshes);
                w.Put(MeshesExact);
                w.Put(MeshesCoarse);
                w.Put(Colliders);
                w.Put(ColliderSum);
                w.Put(TerrainPages);
                w.Put(Terrain);
            }

            public static World Read(Net.NetReader r) => new()
            {
                Total = r.GetULong(),
                Meshes = r.GetInt(),
                MeshesExact = r.GetULong(),
                MeshesCoarse = r.GetULong(),
                Colliders = r.GetInt(),
                ColliderSum = r.GetULong(),
                TerrainPages = r.GetInt(),
                Terrain = r.GetULong(),
            };
        }

        /// <summary>
        /// The world fingerprint of the scene loaded now: what a server and its client hold alike. Main thread, when a load
        /// is done (a few hundred ms on TestWorld: the records' matrices and the terrain's pages, the pages on workers).
        /// With FREEFALL_FINGERPRINT_DUMP set to a file, each top-level entity's sums are written there, to compare two
        /// processes line by line.
        /// </summary>
        public static World OfWorld()
        {
            var sums = ByEntity(include: SharedByServerAndClient, colliders: true);
            var world = new World();
            foreach (var sum in sums.Values)
            {
                world.Meshes += sum.Count;
                world.MeshesExact += sum.Exact;
                world.MeshesCoarse += sum.Coarse;
                world.Colliders += sum.Colliders;
                world.ColliderSum += sum.ColliderSum;
            }
            (world.TerrainPages, world.Terrain) = TerrainHash();

            // The total by the coarse sums: bit-exact matrices are not promised between processes (a client and a
            // server take different paths to some of them), positions to the centimetre are
            ulong total = Mix(Mix(1, (ulong)world.Meshes), world.MeshesCoarse);
            total = Mix(Mix(total, (ulong)world.Colliders), world.ColliderSum);
            world.Total = Mix(Mix(total, (ulong)world.TerrainPages), world.Terrain);

            if (Environment.GetEnvironmentVariable("FREEFALL_FINGERPRINT_DUMP") is { Length: > 0 } dump)
                Dump(dump, sums, world);
            return world;
        }

        /// <summary>
        /// What the network's fingerprint takes: entities from the scene, not those made at run time for one process alone
        /// (DontSave: a server's viewers, bodies of the population, a camera's helpers).
        /// </summary>
        private static bool SharedByServerAndClient(Entity entity) => !entity.DontSave && !entity.DontDestroy;

        // Every terrain's height pages, each page hashed on a worker, the pages' hashes combined in order
        private static (int Pages, ulong Hash) TerrainHash()
        {
            int pagesTotal = 0;
            ulong hash = 1;
            foreach (var renderer in ComponentCache<TerrainRenderer>.All)
            {
                var pages = renderer.Terrain?.Pages;
                if (pages == null || !pages.HasHeights) continue;
                int across = pages.PagesAcross;
                var each = new ulong[across * across];
                System.Threading.Tasks.Parallel.For(0, each.Length, i =>
                {
                    var heights = pages.HeightPage(i % across, i / across);
                    ulong h = (ulong)i + 1;
                    if (!heights.IsEmpty)
                    {
                        var words = System.Runtime.InteropServices.MemoryMarshal.Cast<ushort, ulong>(heights);
                        foreach (ulong w in words) h = Mix(h, w);
                        for (int k = words.Length * 4; k < heights.Length; k++) h = Mix(h, heights[k]);
                    }
                    var holes = pages.HolePage(i % across, i / across);
                    if (!holes.IsEmpty)
                    {
                        var words = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, ulong>(holes);
                        foreach (ulong w in words) h = Mix(h, w);
                        for (int k = words.Length * 8; k < holes.Length; k++) h = Mix(h, holes[k]);
                    }
                    each[i] = h;
                });
                hash = Mix(hash, (ulong)pages.Resolution);
                foreach (ulong h in each) hash = Mix(hash, h);
                pagesTotal += each.Length;
            }
            return (pagesTotal, hash);
        }

        private static void Dump(string path, Dictionary<Entity, Sum> sums, World world)
        {
            try
            {
                var text = new StringBuilder();
                text.AppendLine($"# {Engine.IsClient}/{Engine.IsServer} {SceneManager.Current?.Name} {world}");
                foreach (var (entity, sum) in sums.OrderBy(p => p.Key.UID))
                {
                    if (sum.Count == 0 && sum.Colliders == 0) continue;
                    text.AppendLine($"{entity.UID} {sum.Count} {sum.Coarse:x16} {sum.Exact:x16} {sum.Colliders} {sum.ColliderSum:x16} {entity.Name}");
                }
                // FREEFALL_FINGERPRINT_DEEP=<uid>,<uid>: every renderer and collider under those top-level entities, one a line
                if (Environment.GetEnvironmentVariable("FREEFALL_FINGERPRINT_DEEP") is { Length: > 0 } deep)
                {
                    var uids = deep.Split(',').Select(s => ulong.TryParse(s.Trim(), out var u) ? u : 0).ToHashSet();
                    foreach (var entity in sums.Keys.Where(e => uids.Contains(e.UID)))
                        DeepDump(text, entity.Transform, entity.Name);
                    DumpRecords(text, uids);
                }
                File.WriteAllText(path, text.ToString());
                Debug.LogAlways($"[SceneFingerprint] Written to {path}");
            }
            catch (Exception e) { Debug.LogWarning("[SceneFingerprint]", $"Could not write {path}: {e.Message}"); }
        }

        // The world cells' records under the top-level entities with those UIDs, by the generator that placed them: a count and
        // a sum each ("G"), to find whose output differs between two processes (the rock dresser's 1,343 tiles are records,
        // not entities, so DeepDump never sees them). FREEFALL_FINGERPRINT_RECORDS=<generator entity uid>,... lists every
        // record of those generators ("r": mesh and place).
        private static void DumpRecords(StringBuilder text, HashSet<ulong> under)
        {
            var listed = (Environment.GetEnvironmentVariable("FREEFALL_FINGERPRINT_RECORDS") ?? "")
                .Split(',').Select(s => ulong.TryParse(s.Trim(), out var u) ? u : 0).Where(u => u != 0).ToHashSet();
            var byOwner = new Dictionary<Entity, Sum>();
            var records = new List<string>();
            WorldCells.VisitRecords((owner, mesh, world) =>
            {
                var e = owner?.Entity;
                var top = e?.Transform;
                while (top?.Parent != null) top = top.Parent;
                if (e == null || top?.Entity == null || !under.Contains(top.Entity.UID)) return;
                if (!byOwner.TryGetValue(e, out var sum)) byOwner[e] = sum = new Sum();
                Add(sum, mesh, world);
                if (listed.Contains(e.UID))
                    records.Add($"  r {e.UID} | {mesh.Name} | {world.M41:0.00} {world.M42:0.00} {world.M43:0.00}");
            });
            foreach (var (e, sum) in byOwner.OrderBy(p => p.Key.UID))
                text.AppendLine($"G {e.UID} {sum.Count} {sum.Coarse:x16} {e.Name}");
            records.Sort(StringComparer.Ordinal);
            foreach (var line in records) text.AppendLine(line);
        }

        private static void DeepDump(StringBuilder text, Transform transform, string path)
        {
            if (transform == null) return;
            var e = transform.Entity;
            var p = transform.WorldPosition;
            string where = $"{p.X:0.00} {p.Y:0.00} {p.Z:0.00}";
            string flags = (WorldCells.IsCellCopy(e) ? "copy " : "") + (e.DontSave ? "dontsave " : "") + (e.IsPrefabInstance ? "prefab " : "");
            foreach (var c in e.Components)
            {
                if (c is MeshRenderer r)
                    text.AppendLine($"  R {path} | {r.Mesh?.Name} {r.Mesh?.Positions?.Length} | {(r.Enabled ? "on" : "off")} | {where} | {flags}");
                else if (c is Collider col and not TerrainCollider)
                    text.AppendLine($"  C {path} | {col.GetType().Name} {(col as MeshCollider)?.Mesh?.Name} | {(col.Enabled ? "on" : "off")} | {where} | {flags}");
            }
            for (int i = 0; i < transform.Count; i++)
                if (transform.GetChild(i) is { } child)
                    DeepDump(text, child, path + "/" + child.Entity?.Name);
        }

        // Deterministic across runs (string.GetHashCode is not)
        private static ulong Text(string text)
        {
            ulong h = 14695981039346656037UL;
            foreach (char ch in text ?? "")
                h = (h ^ ch) * 1099511628211UL;
            return h;
        }

        private static ulong Mix(ulong h, ulong v)
        {
            ulong x = h * 0x9E3779B97F4A7C15UL + v;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9UL;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBUL;
            return x ^ (x >> 31);
        }

        private static ulong Mix(ulong h, float v) => Mix(h, (ulong)BitConverter.SingleToUInt32Bits(v));
    }
}
