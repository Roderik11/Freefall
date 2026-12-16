using System.Diagnostics;
using System.Text;
using Freefall.Assets;
using Freefall.Assets.Packers;

namespace Freefall.Editor.Publishing
{
    /// <summary>One artifact a build packs (one Cache file), and how the scan reached it.</summary>
    public sealed class BuildArtifact
    {
        /// <summary>The artifact's own GUID: its Cache file's name (a compound source's sub-asset, not the source).</summary>
        public string Guid = "";
        /// <summary>The packer's type name (SceneData, PrefabData, MeshData, DdsTextureData, ...).</summary>
        public string DataType = "";
        public string CachePath = "";
        public long Size;
        public string Name = "";
        /// <summary>The source file, relative to Assets; empty for a cache file no meta lists (a terrain's baked maps).</summary>
        public string SourcePath = "";
        /// <summary>The artifact that reached this one first; null for a root.</summary>
        public BuildArtifact? From;
        /// <summary>Why a root is one ("scene 1", "AlwaysPublish"); null for the others.</summary>
        public string? Root;

        /// <summary>The root this one was reached from, through <see cref="From"/>.</summary>
        public BuildArtifact Origin
        {
            get
            {
                var a = this;
                while (a.From != null) a = a.From;
                return a;
            }
        }

        /// <summary>Names from the root down to this artifact: "Eldermoor › BeechForest › Beech_A".</summary>
        public string Chain
        {
            get
            {
                var names = new List<string>();
                for (var a = this; a != null; a = a.From) names.Add(a.Name);
                names.Reverse();
                return string.Join(" › ", names);
            }
        }
    }

    /// <summary>What a scan found: the artifacts a build would pack, in the order they were reached, and the warnings.</summary>
    public sealed class BuildScan
    {
        public BuildProfile Profile = null!;
        /// <summary>What the scan was for: a server's leaves out what a server never reads (DependencyScanner).</summary>
        public BuildTarget Target;
        /// <summary>
        /// A server scan's comparison: the client build of the same scenes, scanned with it. The report shows what the
        /// server leaves out against it, by type and by why. Null for a client scan.
        /// </summary>
        public BuildScan? Client;
        /// <summary>A server scan's [ClientOnly] documents in the scenes and prefabs it read, by type: their references were not followed.</summary>
        public Dictionary<string, int> ClientOnlyDocuments = new(StringComparer.Ordinal);
        public List<BuildArtifact> Artifacts = new();
        public List<string> Warnings = new();
        /// <summary>
        /// What only members marked [NotInBuild] named (a height stamp's brush, a builder's recipes), so the build leaves
        /// it out: nothing else reached it. <see cref="BuildArtifact.From"/> is null.
        /// </summary>
        public List<BuildArtifact> LeftOut = new();
        /// <summary>Set by the compareLoaded check (DependencyScanner.LoadedNotReached): written into the report.</summary>
        public List<(string Guid, string Name, string Type, string SourcePath)>? LoadedNotReached;
        /// <summary>The textures against the profile's size budget (TextureBudgetScan), when measured: a section of the report.</summary>
        public TextureBudgetResult? Textures;
        /// <summary>The project's engine settings the build takes along (ProjectSettings.Saved; a publish writes the file first), for the report.</summary>
        public IReadOnlyDictionary<string, string>? EngineSettings;
        public TimeSpan Elapsed;
        public DateTime Time = DateTime.Now;

        public long TotalBytes => Artifacts.Sum(a => a.Size);

        /// <summary>The roots that are scenes, in the profile's order, then the scenes reached by reference.</summary>
        public IEnumerable<BuildArtifact> Scenes => Artifacts.Where(a => a.DataType == nameof(SceneData));

        public static string Size(long bytes) =>
            bytes >= 1L << 30 ? FormattableString.Invariant($"{bytes / (double)(1L << 30):0.00} GB")
            : bytes >= 1L << 20 ? FormattableString.Invariant($"{bytes / (double)(1L << 20):0.0} MB")
            : FormattableString.Invariant($"{bytes / 1024.0:0.0} KB");

        /// <summary>Totals per data type, largest first.</summary>
        public List<(string Type, int Count, long Bytes)> ByType() => Artifacts
            .GroupBy(a => a.DataType)
            .Select(g => (g.Key, g.Count(), g.Sum(a => a.Size)))
            .OrderByDescending(t => t.Item3).ToList();

        /// <summary>Totals per folder (the first two levels under Assets), largest first.</summary>
        public List<(string Folder, int Count, long Bytes)> ByFolder() => Artifacts
            .GroupBy(a => FolderOf(a.SourcePath))
            .Select(g => (g.Key, g.Count(), g.Sum(a => a.Size)))
            .OrderByDescending(t => t.Item3).ToList();

        /// <summary>
        /// Totals per root, in root order: what each scene adds that an earlier one did not reach, and what the
        /// AlwaysPublish folders add, together.
        /// </summary>
        public List<(string Root, int Count, long Bytes)> ByRoot() => Artifacts
            .GroupBy(a => a.Origin.Root == DependencyScanner.AlwaysPublishFolder
                ? DependencyScanner.AlwaysPublishFolder + " folders" : $"{a.Origin.Name} ({a.Origin.Root})")
            .Select(g => (g.Key, g.Count(), g.Sum(a => a.Size))).ToList();

        /// <summary>
        /// A server scan against its <see cref="Client"/>: what the client build packs and the server's does not, by why
        /// (textures, audio, impostors, or reached only through client-only components), largest first. Empty without one.
        /// </summary>
        public List<(string Why, int Count, long Bytes, List<(string Type, int Count, long Bytes)> Types)> LeftOutForServer()
        {
            if (Client == null) return new();
            var kept = new HashSet<string>(Artifacts.Select(a => a.Guid), StringComparer.OrdinalIgnoreCase);
            return Client.Artifacts.Where(a => !kept.Contains(a.Guid))
                .GroupBy(a => DependencyScanner.NeverOnServer(a.DataType) is { } why ? why : "reached only through client-only components")
                .Select(g => (g.Key, g.Count(), g.Sum(a => a.Size),
                              g.GroupBy(a => a.DataType).Select(t => (t.Key, t.Count(), t.Sum(a => a.Size))).OrderByDescending(t => t.Item3).ToList()))
                .OrderByDescending(g => g.Item3).ToList();
        }

        public static string FolderOf(string sourcePath)
        {
            if (string.IsNullOrEmpty(sourcePath)) return "(Cache only)";
            var parts = sourcePath.Split('\\', '/');
            return parts.Length <= 2 ? string.Join("\\", parts.Take(parts.Length - 1).DefaultIfEmpty("(Assets)"))
                : parts[0] + "\\" + parts[1];
        }

        /// <summary>
        /// Write the build report: totals first, then every artifact with the chain that reached it. A publish appends
        /// its own summary at the end (<paramref name="published"/>).
        /// </summary>
        public void WriteReport(string path, bool published = false)
        {
            var sb = new StringBuilder();
            bool server = Target == BuildTarget.Server;
            sb.AppendLine($"Build report: {Profile.ResolvedProductName} (profile {Profile.Name}, target {Target}), {Time:yyyy-MM-dd HH:mm:ss}");
            sb.AppendLine(published ? "Published: the summary of the publish is at the end." : "Scan only: nothing was published.");
            if (server)
                sb.AppendLine("A dedicated server's build: no textures, audio or impostors, and nothing that only [ClientOnly] components name.");
            sb.AppendLine();

            sb.AppendLine(server ? "Scenes (the server loads the last unless its --scene names another):" : "Scenes (the game starts in the first):");
            int n = 1;
            foreach (var scene in Scenes)
                sb.AppendLine(scene.Root != null
                    ? $"  {n++}. {scene.Name}  ({scene.SourcePath}, {scene.Guid})"
                    : $"  +  {scene.Name}  ({scene.SourcePath}): not in the list, reached by {scene.Chain}");
            sb.AppendLine();

            if (EngineSettings != null)
            {
                // What the build runs with that the engine's code does not say: a switch left off in the editor shows here
                var differ = ProjectSettings.DifferFromDefaults(EngineSettings);
                sb.AppendLine($"Engine settings: the project's {EngineSettings.Count} ({ProjectSettings.FileName}) go into the build; {differ.Count} are unlike the engine's defaults" + (differ.Count > 0 ? ":" : "."));
                foreach (var line in differ) sb.AppendLine("  " + line);
                sb.AppendLine();
            }

            sb.AppendLine($"Total: {Artifacts.Count:N0} assets, {Size(TotalBytes)} (scan {Elapsed.TotalSeconds:0.0} s)");
            if (Client != null)
            {
                var left = LeftOutForServer();
                sb.AppendLine($"The client build of the same scenes: {Client.Artifacts.Count:N0} assets, {Size(Client.TotalBytes)}. " +
                              $"The server leaves out {left.Sum(l => l.Count):N0} assets, {Size(left.Sum(l => l.Bytes))}:");
                foreach (var (why, count, bytes, types) in left)
                    sb.AppendLine($"  {Size(bytes),10}  {count,7:N0}  {why}" +
                                  (types.Count > 1 ? $" ({string.Join(", ", types.Take(8).Select(t => $"{t.Type} {Size(t.Bytes)}"))})" : ""));
                if (left.Count == 0) sb.AppendLine("  nothing");
            }
            sb.AppendLine();

            if (server)
            {
                sb.AppendLine($"[ClientOnly] documents in the scenes and prefabs read ({ClientOnlyDocuments.Values.Sum():N0}; what they alone name is not followed):");
                foreach (var (type, count) in ClientOnlyDocuments.OrderByDescending(d => d.Value).ThenBy(d => d.Key, StringComparer.Ordinal))
                    sb.AppendLine($"  {count,7:N0}  {type}");
                if (ClientOnlyDocuments.Count == 0) sb.AppendLine("  none: no type the scenes use is marked [ClientOnly] yet");
                sb.AppendLine();
            }

            sb.AppendLine("By root (what each adds that an earlier one did not reach):");
            foreach (var (root, count, bytes) in ByRoot())
                sb.AppendLine($"  {Size(bytes),10}  {count,7:N0}  {root}");
            sb.AppendLine();

            if (Client != null)
            {
                // The server's types beside the client build's, so the difference shows type by type
                var client = Client.ByType().ToDictionary(t => t.Type, t => (t.Count, t.Bytes));
                var own = ByType().ToDictionary(t => t.Type, t => (t.Count, t.Bytes));
                sb.AppendLine("By type (the server, then the client build of the same scenes):");
                sb.AppendLine($"  {"server",10}  {"",7}  {"client",10}  {"",7}");
                foreach (var type in own.Keys.Union(client.Keys).OrderByDescending(t => client.TryGetValue(t, out var c) ? c.Bytes : own[t].Bytes))
                {
                    var (serverCount, serverBytes) = own.TryGetValue(type, out var s) ? s : (0, 0L);
                    var (clientCount, clientBytes) = client.TryGetValue(type, out var c) ? c : (0, 0L);
                    sb.AppendLine($"  {(serverCount > 0 ? Size(serverBytes) : "-"),10}  {serverCount,7:N0}  {Size(clientBytes),10}  {clientCount,7:N0}  {type}");
                }
            }
            else
            {
                sb.AppendLine("By type:");
                foreach (var (type, count, bytes) in ByType())
                    sb.AppendLine($"  {Size(bytes),10}  {count,7:N0}  {type}");
            }
            sb.AppendLine();

            sb.AppendLine("Largest folders:");
            foreach (var (folder, count, bytes) in ByFolder().Take(25))
                sb.AppendLine($"  {Size(bytes),10}  {count,7:N0}  {folder}");
            sb.AppendLine();

            if (LeftOut.Count > 0)
            {
                sb.AppendLine($"Left out: {LeftOut.Count:N0} assets, {Size(LeftOut.Sum(a => a.Size))}, named only by members marked [NotInBuild] (a height stamp's brush, a builder's recipes):");
                foreach (var (folder, count, bytes) in LeftOut.GroupBy(a => FolderOf(a.SourcePath))
                             .Select(g => (g.Key, g.Count(), g.Sum(a => a.Size))).OrderByDescending(t => t.Item3))
                    sb.AppendLine($"  {Size(bytes),10}  {count,7:N0}  {folder}");
                sb.AppendLine();
            }

            sb.AppendLine($"Warnings ({Warnings.Count}):");
            foreach (var w in Warnings)
                sb.AppendLine("  " + w);
            if (Warnings.Count == 0) sb.AppendLine("  none");
            sb.AppendLine();

            if (LoadedNotReached != null)
            {
                sb.AppendLine($"Loaded in this editor but not reached by the scan ({LoadedNotReached.Count}): code that loads by name or by a GUID written in it, or the editor's own use:");
                foreach (var (folder, count) in LoadedNotReached.GroupBy(m => FolderOf(m.SourcePath)).Select(g => (g.Key, g.Count())))
                    sb.AppendLine($"  {count,7:N0}  {folder}");
                foreach (var m in LoadedNotReached)
                    sb.AppendLine($"  {m.Type,-14}  {m.Guid}  {m.SourcePath}  ({m.Name})");
                sb.AppendLine();
            }

            Textures?.WriteTo(sb);

            sb.AppendLine("Largest assets:");
            foreach (var a in Artifacts.OrderByDescending(a => a.Size).Take(40))
                sb.AppendLine($"  {Size(a.Size),10}  {a.DataType,-20}  {a.Chain}");
            sb.AppendLine();

            sb.AppendLine("All assets, in the order the scan reached them (size, type, GUID, source, chain from the root):");
            foreach (var a in Artifacts)
                sb.AppendLine($"  {Size(a.Size),10}  {a.DataType,-20}  {a.Guid}  {(a.SourcePath.Length > 0 ? a.SourcePath : a.CachePath)}  ({a.Chain})");

            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            File.WriteAllText(path, sb.ToString(), new UTF8Encoding(false));
        }
    }

    /// <summary>
    /// Finds what a build packs: everything the profile's scenes reach by reference, all the way down, plus every
    /// asset under a folder named <see cref="AlwaysPublishFolder"/>. The engine loads assets only through
    /// references, so what this does not reach is not needed. The unit is the artifact (a Cache file): one clip of a
    /// model does not bring the model's mesh. Edges:
    /// <list type="bullet">
    /// <item>An artifact whose data names assets (scene, prefab, .asset: AssetPackerAttribute.HoldsReferences) is
    /// read as text; every 32-digit hex token the asset database knows is a reference. Its Cache artifact is read,
    /// not the source: a model's prefabs and materials exist only there. A text scan, not the deserializer: that
    /// would create entities, needs the scripts loaded, and drops references held in abstract fields.</item>
    /// <item>What the artifact's loader reads besides it (IAssetLoader.GetImplicitDependencies): a skeleton, a
    /// navmesh's tiles, a terrain's baked maps.</item>
    /// </list>
    /// A server's scan (<see cref="BuildTarget.Server"/>) keeps to what a dedicated server reads (SERVER_PLAN.md "What the
    /// server loads and ignores"): it reaches no texture (nothing draws, so a material's textures are never read) and no
    /// audio (no audio device), packs no impostors, and does not follow what only [ClientOnly] documents of a scene or
    /// prefab name (<see cref="ClientOnlyBlocks"/>), since the server skips those documents unread. The PCG cache, the
    /// terrain's pages and the navmesh go in as for the game.
    /// </summary>
    public static class DependencyScanner
    {
        /// <summary>Assets under a folder of this name (any depth, any case) are always packed.</summary>
        public const string AlwaysPublishFolder = "AlwaysPublish";

        const int MaxWarningsPerKind = 100;

        /// <summary>
        /// Why a server build never holds artifacts of this data type ("textures", "audio", "impostors"), or null when it
        /// may: a server reads no texture (nothing draws; a material's textures load only when drawn), plays no sound and
        /// draws no impostor.
        /// </summary>
        public static string? NeverOnServer(string dataType) => dataType switch
        {
            nameof(DdsTextureData) => "textures",
            nameof(AudioClipData) => "audio (clips and streamed music)",
            "Impostor" => "impostors",
            _ => null,
        };

        /// <summary>The scan for the profile's own <see cref="BuildProfile.Target"/>.</summary>
        public static BuildScan Scan(BuildProfile profile) => Scan(profile, profile.Target);

        /// <summary>
        /// The scan for <paramref name="target"/>. A server's scans the client build of the same scenes as well, as the
        /// report's comparison (<see cref="BuildScan.Client"/>), unless <paramref name="compare"/> is false.
        /// <paramref name="clientOnly"/> stands in for the [ClientOnly] attribute (<see cref="ClientOnlyBlocks"/>), to
        /// measure a server build before the types are marked; null asks the attribute.
        /// </summary>
        public static BuildScan Scan(BuildProfile profile, BuildTarget target, bool compare = true, Func<Type, bool>? clientOnly = null)
        {
            var watch = Stopwatch.StartNew();
            bool server = target == BuildTarget.Server;
            var scan = new BuildScan { Profile = profile, Target = target };
            var clientBlocks = server ? new ClientOnlyBlocks(clientOnly) : null;
            var reached = new Dictionary<string, BuildArtifact>(StringComparer.OrdinalIgnoreCase);
            var queue = new Queue<BuildArtifact>();
            var unknown = new Dictionary<string, (BuildArtifact First, int Count)>(StringComparer.OrdinalIgnoreCase);
            var engineAssets = new Dictionary<string, bool>(StringComparer.OrdinalIgnoreCase);   // FindByGuid walks every loaded asset
            int notImported = 0;
            var notInBuild = new NotInBuildMembers();
            var left = new HashSet<string>(StringComparer.OrdinalIgnoreCase);   // named only under [NotInBuild] members

            void Reach(string guid, BuildArtifact? from, string? root, string? cachePath = null, string? dataType = null)
            {
                BuildArtifact artifact;
                if (cachePath != null)
                {
                    // A cache file no meta lists (a loader named it with its path)
                    if (reached.ContainsKey(guid)) return;
                    artifact = new BuildArtifact { Guid = guid, CachePath = cachePath, DataType = dataType ?? "", Name = from?.Name + " " + Path.GetFileName(cachePath) };
                }
                else
                {
                    if (AssetDatabase.ResolveArtifact(guid) is not { } resolved) return;
                    if (reached.ContainsKey(resolved.Guid)) return;
                    artifact = new BuildArtifact
                    {
                        Guid = resolved.Guid,
                        DataType = resolved.DataType,
                        CachePath = resolved.CachePath,
                        Name = AssetDatabase.ResolveFriendlyName(resolved.Guid),
                        SourcePath = AssetDatabase.GetMeta(resolved.Guid)?.SourcePath ?? "",
                    };
                }
                // Neither drawn nor heard on a server: not packed, and nothing of it followed (it names nothing anyway)
                if (server && NeverOnServer(artifact.DataType) != null) return;

                artifact.From = from;
                artifact.Root = root;
                var file = new FileInfo(artifact.CachePath);
                if (file.Exists)
                    artifact.Size = file.Length;
                else if (notImported++ < MaxWarningsPerKind)
                    scan.Warnings.Add($"Not imported (no Cache file): {artifact.Name} ({artifact.SourcePath}), reached by {artifact.Chain}");

                reached.Add(artifact.Guid, artifact);
                scan.Artifacts.Add(artifact);
                queue.Enqueue(artifact);
            }

            // Roots: the scenes in order, then what lies under an AlwaysPublish folder
            for (int i = 0; i < profile.Scenes.Count; i++)
            {
                var scene = profile.Scenes[i];
                if (scene == null || string.IsNullOrEmpty(scene.Guid) || AssetDatabase.ResolveArtifact(scene.Guid) == null)
                    scan.Warnings.Add($"Scene {i + 1} of the profile is empty or not an asset");
                else
                    Reach(scene.Guid, null, $"scene {i + 1}");
            }
            if (profile.Scenes.Count == 0)
                scan.Warnings.Add("The profile has no scenes");

            foreach (var meta in AssetDatabase.GetAllMeta().Where(m => IsAlwaysPublished(m.SourcePath)).OrderBy(m => m.SourcePath, StringComparer.OrdinalIgnoreCase))
            {
                if (meta.MainAssetType != null)
                    Reach(meta.Guid, null, AlwaysPublishFolder);
                else
                    foreach (var sub in meta.SubAssets.Where(s => !s.Hidden))
                        Reach(sub.Guid, null, AlwaysPublishFolder);
            }

            // Walk: references in the data, then what the loader reads besides it
            while (queue.Count > 0)
            {
                var artifact = queue.Dequeue();
                var claimed = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

                var assetType = artifact.SourcePath.Length > 0 ? AssetDatabase.GetAssetType(artifact.Guid) : null;
                var loader = assetType != null ? AssetManager.FindLoader(assetType) : null;
                if (loader != null)
                {
                    foreach (var dep in loader.GetImplicitDependencies(artifact.Guid))
                    {
                        claimed.Add(dep.Guid);
                        Reach(dep.Guid, artifact, null, dep.CachePath, dep.DataType);
                    }
                }

                if (!AssetDatabase.HoldsReferences(artifact.DataType) || artifact.Size == 0) continue;

                var sourceGuid = AssetDatabase.GetMeta(artifact.Guid)?.Guid;
                var bytes = File.ReadAllBytes(artifact.CachePath);
                var editorOnly = notInBuild.Under(bytes);
                var clientOnlyNamed = clientBlocks?.Under(bytes, artifact.DataType);
                foreach (var token in GuidTokens(bytes))
                {
                    // Named only under members marked [NotInBuild] (a height stamp's brush, a builder's recipes)
                    if (editorOnly.Contains(token))
                    {
                        if (AssetDatabase.GetMeta(token) != null) left.Add(token);
                        continue;
                    }
                    // A server build: named only in documents a server skips unread (a particle emitter's material)
                    if (clientOnlyNamed != null && clientOnlyNamed.Contains(token)) continue;

                    if (token.Equals(artifact.Guid, StringComparison.OrdinalIgnoreCase) ||
                        token.Equals(sourceGuid, StringComparison.OrdinalIgnoreCase) || claimed.Contains(token))
                        continue;

                    if (AssetDatabase.GetMeta(token) != null)
                        Reach(token, artifact, null);
                    else if (!IsEngineAsset(token))
                        unknown[token] = unknown.TryGetValue(token, out var u) ? (u.First, u.Count + 1) : (artifact, 1);
                }
            }

            if (notImported > MaxWarningsPerKind)
                scan.Warnings.Add($"... and {notImported - MaxWarningsPerKind} more not imported");

            // Impostors (Graphics.Impostors): what the build's trees and rocks are drawn as far away. No asset names
            // one, the world cells ask for it by what a placement is made of, so a cache file goes in when the prefab or
            // mesh it was captured from and every material it was drawn with are in the build. One captured before any
            // of that was imported again stays out: the game would show the old picture.
            // What was reached is keyed by the artifact a GUID resolves to, and a capture keeps its inputs as they were
            // named: a prefab whose MeshRenderer names its model file (Bush_Holly_A) was captured under the model's
            // GUID, which resolves to the mesh inside it. Looked up as named, its bush never went in and the game
            // captured it at its start.
            BuildArtifact? Reached(string guid) =>
                reached.TryGetValue(AssetDatabase.ResolveArtifact(guid)?.Guid ?? guid, out var found) ? found : null;
            var packedImpostors = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            var staleImpostors = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            var apartImpostors = new HashSet<string>(StringComparer.OrdinalIgnoreCase);   // cached, from what the build does not hold
            // A server draws nothing: no impostors, and no warning about the ones its scenes drew with
            var impostors = server ? Enumerable.Empty<Freefall.Graphics.Impostors.CachedImpostor>() : Freefall.Graphics.Impostors.Cached();
            foreach (var cached in impostors.OrderBy(c => c.Name, StringComparer.OrdinalIgnoreCase).ThenBy(c => c.Key, StringComparer.Ordinal))
            {
                if (Reached(cached.Source) is not { } source || !cached.Materials.All(m => Reached(m) != null))
                {
                    apartImpostors.Add(cached.Key);
                    continue;
                }
                if (!cached.Current) { staleImpostors.Add(cached.Key); continue; }
                Reach(cached.Key, source, null, cached.Path, "Impostor");
                if (reached.TryGetValue(cached.Key, out var packed)) packed.Name = cached.Name + " impostor";
                packedImpostors.Add(cached.Key);
            }
            queue.Clear();   // nothing to follow from them
            // What each scene drew with when the editor last loaded it, against what goes in
            foreach (var scene in server ? new List<BuildArtifact>() : scan.Scenes.ToList())
            {
                var used = Freefall.Graphics.Impostors.UsedBy(scene.Guid);
                if (used == null) continue;
                var lacking = used.Where(u => !packedImpostors.Contains(u.Key)).ToList();
                if (lacking.Count == 0) continue;
                int stale = lacking.Count(u => staleImpostors.Contains(u.Key));
                int apart = lacking.Count(u => apartImpostors.Contains(u.Key));
                scan.Warnings.Add($"Impostors: {scene.Name} drew with {used.Count} when it was last loaded; not in the build: {lacking.Count} " +
                                  $"({stale} out of date, {apart} in the Cache but captured from a prefab, mesh or material the build does not hold, " +
                                  $"{lacking.Count - stale - apart} not in the Cache, a material swap made in code among them perhaps): " +
                                  string.Join(", ", lacking.Select(u => u.Name).Distinct().Take(12)) + (lacking.Count > 12 ? ", ..." : "") +
                                  $". Load {scene.Name} in the editor and wait for its atlases to be compressed; the game captures what is missing at its start, uncompressed.");
            }

            // PCG output kept by the editor's loads (PCG.PCGCache): a scene's file goes in while everything its keys were
            // made from (the scene's YAML as packed, each asset and code version they used) is still what the build holds,
            // and the game then puts its generators' placements back instead of running them. Else the game generates the
            // scene at its load, as it would without one.
            foreach (var scene in scan.Scenes.ToList())
            {
                byte[] yaml;
                try
                {
                    using var stream = File.OpenRead(scene.CachePath);
                    yaml = new Freefall.Assets.Packers.ScenePacker().Read(stream).Yaml;
                }
                catch (Exception ex)
                {
                    scan.Warnings.Add($"PCG cache: {scene.Name} could not be read to check its cache ({ex.Message})");
                    continue;
                }
                string? why;
                try { why = Freefall.PCG.PCGCache.CheckForBuild(scene.Guid, yaml); }
                catch (Exception ex) { why = $"checking it failed ({ex.Message})"; }
                if (why != null)
                {
                    scan.Warnings.Add($"PCG cache: {scene.Name}'s is not packed: {why}. The game generates the scene at its load " +
                                      $"(slower); load {scene.Name} in the editor once and publish again to pack it.");
                    continue;
                }
                // Packed, but with generators it holds nothing for: the game runs those at every load
                if (Freefall.PCG.PCGCache.GapsOf(scene.Guid) is { } gaps)
                    scan.Warnings.Add($"PCG cache: {scene.Name}'s is packed with gaps: {gaps}. The game generates those at its load " +
                                      $"(slower); load {scene.Name} in the editor once and publish again to fill them.");
                var cacheGuid = Freefall.PCG.PCGCache.CacheGuidOf(scene.Guid);
                Reach(cacheGuid, scene, null, Freefall.PCG.PCGCache.PathOf(scene.Guid), "PCGCache");
                if (reached.TryGetValue(cacheGuid, out var packedCache)) packedCache.Name = scene.Name + " PCG cache";
            }
            queue.Clear();   // nothing to follow from them

            // What [NotInBuild] members alone named: unless something else reached it, it stays out
            foreach (var token in left)
            {
                if (AssetDatabase.ResolveArtifact(token) is not { } resolved || reached.ContainsKey(resolved.Guid)) continue;
                var file = new FileInfo(resolved.CachePath);
                scan.LeftOut.Add(new BuildArtifact
                {
                    Guid = resolved.Guid,
                    DataType = resolved.DataType,
                    CachePath = resolved.CachePath,
                    Name = AssetDatabase.ResolveFriendlyName(resolved.Guid),
                    SourcePath = AssetDatabase.GetMeta(resolved.Guid)?.SourcePath ?? "",
                    Size = file.Exists ? file.Length : 0,
                });
            }
            scan.LeftOut.Sort((a, b) => string.Compare(a.SourcePath, b.SourcePath, StringComparison.OrdinalIgnoreCase));

            foreach (var (token, (first, count)) in unknown.Take(MaxWarningsPerKind))
                scan.Warnings.Add($"Unknown GUID {token} (a deleted asset?) named by {first.Chain} ({first.SourcePath})" +
                                  (count > 1 ? $" and {count - 1} more" : ""));
            if (unknown.Count > MaxWarningsPerKind)
                scan.Warnings.Add($"... and {unknown.Count - MaxWarningsPerKind} more unknown GUIDs");

            if (clientBlocks != null)
                foreach (var (type, count) in clientBlocks.Skipped)
                    scan.ClientOnlyDocuments[type] = count;
            scan.Elapsed = watch.Elapsed;
            // The game's own build of the same scenes, for the report to show what the server does without
            if (server && compare)
                scan.Client = Scan(profile, BuildTarget.Client);
            return scan;

            // An engine asset (InternalAssets: built-in effects, materials, meshes) is registered with the manager, not the database
            bool IsEngineAsset(string token)
            {
                if (!engineAssets.TryGetValue(token, out var known))
                    engineAssets[token] = known = Engine.Assets?.FindByGuid(token) != null;
                return known;
            }
        }

        /// <summary>
        /// Assets the editor has loaded that the scan did not reach (<see cref="AssetManager.LoadedGuids"/>): with the
        /// profile's scenes open and played, what code loads by name or by a GUID written in it. The editor loads
        /// some things for itself too (a selected asset, an open graph), so read the list, don't fail on it.
        /// </summary>
        public static List<(string Guid, string Name, string Type, string SourcePath)> LoadedNotReached(BuildScan scan)
        {
            var reached = new HashSet<string>(scan.Artifacts.Select(a => a.Guid), StringComparer.OrdinalIgnoreCase);
            var missed = new List<(string, string, string, string)>();
            foreach (var guid in Engine.Assets.LoadedGuids().Distinct(StringComparer.OrdinalIgnoreCase))
            {
                if (AssetDatabase.ResolveArtifact(guid) is not { } artifact || reached.Contains(artifact.Guid)) continue;
                var type = AssetDatabase.GetAssetType(guid);
                if (type == typeof(BuildProfile)) continue;
                missed.Add((artifact.Guid, AssetDatabase.ResolveFriendlyName(artifact.Guid), type?.Name ?? artifact.DataType,
                            AssetDatabase.GetMeta(artifact.Guid)?.SourcePath ?? ""));
            }
            missed.Sort((a, b) => string.Compare(a.Item4, b.Item4, StringComparison.OrdinalIgnoreCase));
            return missed;
        }

        /// <summary>Whether a source path (relative to Assets) lies under a folder named AlwaysPublish.</summary>
        public static bool IsAlwaysPublished(string sourcePath)
        {
            if (string.IsNullOrEmpty(sourcePath)) return false;
            var parts = sourcePath.Split('\\', '/');
            for (int i = 0; i < parts.Length - 1; i++)
                if (parts[i].Equals(AlwaysPublishFolder, StringComparison.OrdinalIgnoreCase))
                    return true;
            return false;
        }

        /// <summary>Every run of exactly 32 hex digits in the bytes (quoted or not), lower-cased, each once.</summary>
        static IEnumerable<string> GuidTokens(byte[] bytes)
        {
            var seen = new HashSet<string>();
            int start = -1;
            for (int i = 0; i <= bytes.Length; i++)
            {
                bool hex = i < bytes.Length && IsHex(bytes[i]);
                if (hex)
                {
                    if (start < 0) start = i;
                    continue;
                }
                if (start >= 0 && i - start == 32)
                {
                    var token = Encoding.ASCII.GetString(bytes, start, 32).ToLowerInvariant();
                    if (seen.Add(token)) yield return token;
                }
                start = -1;
            }
        }

        static bool IsHex(byte b) => (b >= '0' && b <= '9') || (b >= 'a' && b <= 'f') || (b >= 'A' && b <= 'F');
    }
}
