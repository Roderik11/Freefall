using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using Freefall.Assets;
using Freefall.Assets.Packs;
using Vortice.DXGI;

namespace Freefall.Graphics
{
    // The impostors' atlases on disk: compressed (BC7, a quarter of RGBA8), one file a prefab in the project's Cache
    // folder, read instead of capturing when nothing the capture depends on has changed.
    //
    //   Cache/<key[..2]>/<key>.impostor
    //     key    what is captured and how: the prefab, the materials it is drawn with (so a swap is another key), the
    //            views, the tile, the samples, CacheVersion. 32 hex digits, so a pack can carry the file as it carries
    //            any artifact (Artifacts opens by that name).
    //     stamp  when what it was captured from was last imported: the newest of the cache files of the prefab, its
    //            meshes, its materials and their textures. Another stamp: captured again.
    //
    // A capture gives RGBA8 atlases at once (the world goes on with them). Where texconv.exe stands beside the
    // executable (the editor), a worker then writes them as DDS with their own mips, has texconv make them BC7
    // (without -m it keeps the mips it is given: they are filtered view by view and keep their coverage), writes the
    // cache file, and the main thread swaps the compressed textures in (Pump). A published game has no texconv: it
    // reads what its packs hold and captures the rest uncompressed.
    public static partial class Impostors
    {
        /// <summary>Bump when the capture or the atlases' contents change: every cached impostor is captured again.</summary>
        // 2: named by the mesh where a prefab is one mesh; 3 held strips of each view (taken out again: measured slower);
        // 4: as 2; 5: a file says what it was captured from (CacheInputs), for a build's scan; 6: a plant's occlusion is
        // its own in full times a part of its sky share (PlantSkyShare), where the draw took half of the product; 7: all
        // captured again after StreamingManager.Flush waited for the batch before the last (a version 6 atlas could
        // hold a material's pending texture in place of its own: Beech_A had no leaves); 8: all captured again after the
        // trees' reimport with a collision part in front of their parts captured them from a stale PrefabShapes (every
        // part a neighbour's material: whole forests stood bare past their impostors' hand-over, 2026-12-04)
        private const int CacheVersion = 8;

        private const int CacheMagic = 0x31504D49;   // "IMP1"

        private static readonly ConcurrentQueue<(Impostor Impostor, byte[] Colour, byte[] Shape)> s_compressed = new();
        private static readonly SemaphoreSlim s_texconv = new(2);   // texconv processes at a time
        private static int s_compressing;

        /// <summary>Impostors read from the cache, captures whose compression is still running, and what the reads took.</summary>
        public static int LoadedFromCache { get; private set; }
        public static int Compressing => Volatile.Read(ref s_compressing);
        public static double LoadMsTotal { get; private set; }

        /// <summary>Impostors whose atlases are compressed.</summary>
        public static int CompressedCount { get { int n = 0; foreach (var i in All()) if (i.Compressed) n++; return n; } }

        static Impostors()
        {
            // A mesh built again while the editor runs (a tree's generator): what was captured from it is stale
            Mesh.DrawPartsChanged += OnMeshChanged;
            // What a scene draws with, noted when its load is done (Ready: generated too; Loaded comes before the
            // generators run, and the list written then was empty): a build's scan checks the cache against it
            Freefall.Base.SceneManager.Ready += load => NoteUse(load.Scene);
            // A scene's owners all make their rings as it loads: for the view as it is then
            Freefall.Base.SceneManager.LoadStarted += _ => SetReference();
        }

        // ── For a build (Freefall.Editor Publishing/DependencyScanner) ──
        //
        // No asset names an impostor: the world cells ask for one by what a placement is made of. So a cache file says
        // what it was captured from, and a build packs every file whose prefab or mesh and materials it holds. A pack
        // finds an artifact by its file's name, which is the key the game works out for itself (CacheKeyOf), and a
        // published game takes what its packs hold without the stamp (it has no Cache folder to compare with).

        /// <summary>What a cache file was captured from: the prefab or mesh (<see cref="Source"/>), the materials it
        /// was drawn with, and everything its stamp is taken from (those, its meshes and its textures).</summary>
        private readonly record struct CacheInputs(string Source, string[] Materials, string[] StampGuids);

        /// <summary>A cache file's account of itself. <see cref="Current"/>: of this version, captured with the
        /// settings of now, and nothing it was captured from imported since.</summary>
        public readonly record struct CachedImpostor(string Key, string Path, string Name, string Source, string[] Materials, bool Current, long Bytes);

        /// <summary>Every impostor in the project's Cache folder. Reads each file's head; any thread.</summary>
        public static List<CachedImpostor> Cached()
        {
            var found = new List<CachedImpostor>();
            string? root = AssetDatabase.Project?.CacheDirectory;
            if (root == null || !Directory.Exists(root)) return found;
            foreach (string path in Directory.EnumerateFiles(root, "*.impostor", SearchOption.AllDirectories))
            {
                try
                {
                    using var reader = new BinaryReader(File.OpenRead(path));
                    if (reader.ReadInt32() != CacheMagic || reader.ReadInt32() != CacheVersion) continue;   // of another version: nobody reads it
                    long stamp = reader.ReadInt64();
                    int frames = reader.ReadInt32(), tile = reader.ReadInt32();
                    reader.ReadSingle(); reader.ReadSingle();
                    var head = ReadInputs(reader, out string name, out bool hemi, out int samples, out int dilate);
                    int baseTile = hemi ? UprightTile : FreeTile;
                    bool current = samples == Math.Clamp(Supersample, 1, 6) && dilate == Dilate
                        && frames == Math.Clamp(hemi ? Frames : FreeFrames, 2, 32)
                        && (tile == baseTile || tile == baseTile / 2 || tile == baseTile / 4)
                        && StampOf(head.StampGuids) == stamp;
                    found.Add(new CachedImpostor(System.IO.Path.GetFileNameWithoutExtension(path), path, name, head.Source, head.Materials,
                        current, new FileInfo(path).Length));
                }
                catch (Exception) { }   // half written, or not one of ours
            }
            return found;
        }

        // A file's account of what it was captured from, after its surface values
        private static void WriteInputs(BinaryWriter writer, string name, bool hemi, CacheInputs inputs)
        {
            writer.Write(name);
            writer.Write(hemi);
            writer.Write(Math.Clamp(Supersample, 1, 6));
            writer.Write(Dilate);
            writer.Write(inputs.Source);
            writer.Write(inputs.Materials.Length);
            foreach (string m in inputs.Materials) writer.Write(m ?? "");
            writer.Write(inputs.StampGuids.Length);
            foreach (string g in inputs.StampGuids) writer.Write(g ?? "");
        }

        private static CacheInputs ReadInputs(BinaryReader reader, out string name, out bool hemi, out int samples, out int dilate)
        {
            name = reader.ReadString();
            hemi = reader.ReadBoolean();
            samples = reader.ReadInt32();
            dilate = reader.ReadInt32();
            string source = reader.ReadString();
            var materials = new string[Math.Clamp(reader.ReadInt32(), 0, 4096)];
            for (int i = 0; i < materials.Length; i++) materials[i] = reader.ReadString();
            var stampGuids = new string[Math.Clamp(reader.ReadInt32(), 0, 65536)];
            for (int i = 0; i < stampGuids.Length; i++) stampGuids[i] = reader.ReadString();
            return new CacheInputs(source, materials, stampGuids);
        }

        // The impostors a scene draws with once it has loaded (the editor): Library/Impostors/<scene>.txt, a line a key
        // with its name. Captures still being compressed have no file yet; the list has their keys all the same.
        private static void NoteUse(SceneAsset? scene)
        {
            if (!Engine.HostedByEditor)
            {
                // A game's log says where a scene's impostors came from (player.log)
                int held = All().Count;
                if (held > 0)
                    Debug.LogAlways($"[Impostors] {scene?.Name}: {held} in use, {LoadedFromCache} read from the packs in {LoadMsTotal:0} ms so far, " +
                                    $"{CaptureMsTotal:0} ms of captures at run time so far");
                return;
            }
            if (scene == null || string.IsNullOrEmpty(scene.Guid) || AssetDatabase.Project == null) return;
            try
            {
                var lines = new SortedSet<string>(StringComparer.Ordinal);
                foreach (var i in All())
                    if (i.Holds > 0 && i.CacheKey != null) lines.Add(i.CacheKey + "\t" + i.Name);
                string folder = Path.Combine(AssetDatabase.Project.LibraryDirectory, "Impostors");
                Directory.CreateDirectory(folder);
                File.WriteAllLines(Path.Combine(folder, scene.Guid + ".txt"), lines);
            }
            catch (Exception ex)
            {
                Debug.LogWarning("Impostors", $"The list of '{scene.Name}'s impostors was not written: {ex.Message}");
            }
        }

        /// <summary>The impostors a scene drew with when the editor last loaded it (key, name); null when it never
        /// noted any.</summary>
        public static List<(string Key, string Name)>? UsedBy(string sceneGuid)
        {
            string? library = AssetDatabase.Project?.LibraryDirectory;
            if (library == null || string.IsNullOrEmpty(sceneGuid)) return null;
            string path = Path.Combine(library, "Impostors", sceneGuid + ".txt");
            if (!File.Exists(path)) return null;
            var used = new List<(string, string)>();
            foreach (string line in File.ReadAllLines(path))
            {
                int tab = line.IndexOf('\t');
                if (tab > 0) used.Add((line[..tab], line[(tab + 1)..]));
            }
            return used;
        }

        private static void OnMeshChanged(Mesh mesh)
        {
            var stale = new HashSet<Impostor>();
            foreach (var i in s_made.Values) if (i != null && i.Meshes.ContainsKey(mesh)) stale.Add(i);
            foreach (var i in s_byKey.Values) if (i.Meshes.ContainsKey(mesh)) stale.Add(i);
            foreach (var i in s_ofMesh.Values) if (i != null && i.Meshes.ContainsKey(mesh)) stale.Add(i);
            foreach (var impostor in stale)
            {
                Unlist(impostor);
                if (impostor.Holds <= 0) Drop(impostor);   // else when the far forest lets go of it
            }
            // Whoever draws with them asks again when its far forms are made again (a tree outside the cells when its
            // renderer registers its draws again, which the same event makes it do)
            if (stale.Count > 0) World.WorldCells.FarFormsChanged();
        }

        private static bool s_pruned;

        // The cache files of other versions go, once a session, on a worker: nothing reads them (a version is in the
        // key, so a new one never overwrites an old one's file), and two versions in one evening left 740 MB of them
        // in TestWorld's Cache. The editor only: a game has no Cache folder of its own.
        private static void PruneOldVersions()
        {
            if (!Engine.HostedByEditor) { s_pruned = true; return; }
            string? root = AssetDatabase.Project?.CacheDirectory;
            if (root == null || !Directory.Exists(root)) return;   // no project open yet: asked again next frame
            s_pruned = true;
            System.Threading.Tasks.Task.Run(() =>
            {
                int removed = 0; long bytes = 0;
                try
                {
                    foreach (string path in Directory.EnumerateFiles(root, "*.impostor", SearchOption.AllDirectories))
                    {
                        try
                        {
                            int magic, version;
                            using (var reader = new BinaryReader(File.OpenRead(path)))
                            {
                                magic = reader.ReadInt32();
                                version = reader.ReadInt32();
                            }
                            if (magic != CacheMagic || version == CacheVersion) continue;
                            long size = new FileInfo(path).Length;
                            File.Delete(path);
                            removed++; bytes += size;
                        }
                        catch (IOException) { }
                        catch (UnauthorizedAccessException) { }
                    }
                }
                catch (Exception ex) { Debug.LogWarning("Impostors", $"Cache files of older versions could not be removed: {ex.Message}"); }
                if (removed > 0)
                    Debug.LogAlways($"[Impostors] {removed} cache files of older versions removed ({bytes / 1048576.0:0} MB)");
            });
        }

        private static string? TexconvPath()
        {
            string path = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "texconv.exe");
            return File.Exists(path) ? path : null;
        }

        // What is captured and how, as 32 hex digits; null when it cannot be named (a material made in code)
        private static string? CacheKeyOf(string sourceGuid, Impostor imp, List<Material> materials)
        {
            if (string.IsNullOrEmpty(sourceGuid)) return null;
            var text = new StringBuilder();
            text.Append("v").Append(CacheVersion).Append('|').Append(sourceGuid)
                .Append('|').Append(imp.Frames).Append('|').Append(imp.Tile).Append('|').Append(Math.Clamp(Supersample, 1, 6))
                .Append('|').Append(Dilate).Append('|').Append(imp.Hemi ? 'h' : 's');
            // A plant with shade levels bakes no sky share into its occlusion (Atlases.BakeOcclusion): its own key, so only
            // those are captured again
            if (imp.Vegetation && imp.ShadeLevels) text.Append("|levels");
            foreach (var m in materials)
            {
                if (string.IsNullOrEmpty(m.Guid)) return null;
                text.Append('|').Append(m.Guid);
            }
            return Convert.ToHexString(MD5.HashData(Encoding.UTF8.GetBytes(text.ToString()))).ToLowerInvariant();
        }

        private static string CachePathOf(string key)
        {
            string root = AssetDatabase.Project?.CacheDirectory ?? "Cache";
            return Path.Combine(root, key[..2], key + ".impostor");
        }

        // What its stamp is taken from: the prefab or mesh, its meshes, its materials and their textures
        private static List<string> StampGuidsOf(string sourceGuid, List<Piece> draws, List<Material> materials)
        {
            var guids = new SortedSet<string>(StringComparer.Ordinal) { sourceGuid };
            foreach (var d in draws) if (!string.IsNullOrEmpty(d.Mesh.Guid)) guids.Add(d.Mesh.Guid);
            foreach (var m in materials)
            {
                if (!string.IsNullOrEmpty(m.Guid)) guids.Add(m.Guid);
                foreach (var texture in m.Textures.Values)
                    if (texture != null && !string.IsNullOrEmpty(texture.Guid)) guids.Add(texture.Guid);
            }
            return guids.ToList();
        }

        // When what it is captured from was last imported: the newest cache file among them. 0 without a project.
        private static long StampOf(IEnumerable<string> guids)
        {
            if (AssetDatabase.Project == null) return 0;
            long stamp = 0;
            foreach (string guid in guids)
            {
                try
                {
                    string? path = AssetDatabase.ResolveCachePathByGuid(guid);
                    if (path != null && File.Exists(path)) stamp = Math.Max(stamp, File.GetLastWriteTimeUtc(path).Ticks);
                }
                catch { }
            }
            return stamp;
        }

        // The cached atlases for this key, if their stamp is the one asked for: the textures made, the material set
        private static bool TryLoadCached(string key, long stamp, Impostor imp)
        {
            string path = CachePathOf(key);
            try
            {
                if (!Artifacts.Exists(path)) return false;
                byte[] colour, shape;
                using (var stream = Artifacts.Open(path))
                using (var reader = new BinaryReader(stream))
                {
                    if (reader.ReadInt32() != CacheMagic || reader.ReadInt32() != CacheVersion) return false;
                    // A published game takes what its packs hold: it has no Cache folder to take a stamp from
                    if (reader.ReadInt64() != stamp && Engine.HostedByEditor) return false;
                    if (reader.ReadInt32() != imp.Frames || reader.ReadInt32() != imp.Tile) return false;
                    imp.Surface = new Vector2(reader.ReadSingle(), reader.ReadSingle());
                    ReadInputs(reader, out _, out _, out _, out _);
                    int colourBytes = reader.ReadInt32(), shapeBytes = reader.ReadInt32();
                    if (colourBytes <= 0 || shapeBytes <= 0) return false;
                    colour = reader.ReadBytes(colourBytes);
                    shape = reader.ReadBytes(shapeBytes);
                    if (colour.Length != colourBytes || shape.Length != shapeBytes) return false;
                }
                SetCompressed(imp, colour, shape);
                imp.Material = new Material(new Effect("gbuffer_impostor"));
                imp.Material.SetTexture("Albedo", imp.Colour);
                imp.Material.SetTexture("Normal", imp.Shape);
                return true;
            }
            catch (Exception ex)
            {
                Debug.LogWarning("Impostors", $"'{imp.Name}': its cached atlases could not be read ({ex.Message}); captured again");
                return false;
            }
        }

        // Its textures from two DDS files' bytes
        private static void SetCompressed(Impostor imp, byte[] colour, byte[] shape)
        {
            var device = Engine.Device;
            var colourData = Texture.ParseDDSFromBytes(colour);
            colourData.Path = $"impostor:{imp.Name}:colour";
            var shapeData = Texture.ParseDDSFromBytes(shape);
            shapeData.Path = $"impostor:{imp.Name}:shape";
            imp.Colour = Texture.CreateAsync(device, colourData);
            imp.Shape = Texture.CreateAsync(device, shapeData);
            imp.VramBytes = colour.Length + (long)shape.Length;
            imp.Compressed = true;
        }

        // After a capture: the atlases compressed on a worker and written to the cache; the main thread takes them (Pump)
        private static void QueueCompression(Impostor imp, string key, long stamp, List<byte[]> colour, List<byte[]> shape, int size, CacheInputs inputs)
        {
            string? texconv = TexconvPath();
            if (texconv == null || AssetDatabase.Project == null) return;
            string path = CachePathOf(key);
            var surface = imp.Surface;
            int frames = imp.Frames, tile = imp.Tile;
            string name = imp.Name;
            bool hemi = imp.Hemi;
            Interlocked.Increment(ref s_compressing);
            Task.Run(() =>
            {
                s_texconv.Wait();
                try
                {
                    byte[] colourDds = Compress(texconv, colour, size, "BC7_UNORM_SRGB");
                    byte[] shapeDds = Compress(texconv, shape, size, "BC7_UNORM");
                    Directory.CreateDirectory(Path.GetDirectoryName(path)!);
                    string temp = path + ".tmp";
                    using (var writer = new BinaryWriter(File.Create(temp)))
                    {
                        writer.Write(CacheMagic);
                        writer.Write(CacheVersion);
                        writer.Write(stamp);
                        writer.Write(frames);
                        writer.Write(tile);
                        writer.Write(surface.X);
                        writer.Write(surface.Y);
                        WriteInputs(writer, name, hemi, inputs);
                        writer.Write(colourDds.Length);
                        writer.Write(shapeDds.Length);
                        writer.Write(colourDds);
                        writer.Write(shapeDds);
                    }
                    File.Move(temp, path, true);
                    s_compressed.Enqueue((imp, colourDds, shapeDds));
                }
                catch (Exception ex)
                {
                    Debug.LogWarning("Impostors", $"'{name}': its atlases were not compressed: {ex.Message}");
                }
                finally
                {
                    s_texconv.Release();
                    Interlocked.Decrement(ref s_compressing);
                }
            });
        }

        // RGBA8 levels as a DDS, made BC7 by texconv; the levels stay the ones given
        private static byte[] Compress(string texconv, List<byte[]> levels, int size, string format)
        {
            string dir = Path.Combine(Path.GetTempPath(), "freefall_impostor_" + Guid.NewGuid().ToString("N")[..10]);
            string outDir = Path.Combine(dir, "out");
            Directory.CreateDirectory(outDir);
            try
            {
                string source = Path.Combine(dir, "atlas.dds");
                File.WriteAllBytes(source, RawDds(levels, size));
                // "sRGB in, sRGB out": the pair cancels, texconv converts no colours (as the texture importer has it)
                var start = new ProcessStartInfo(texconv)
                {
                    Arguments = $"-y -gpu 0 -f {format} -srgbi -srgbo -o \"{outDir}\" \"{source}\"",
                    CreateNoWindow = true, UseShellExecute = false, RedirectStandardOutput = true, RedirectStandardError = true,
                };
                using var process = Process.Start(start)!;
                string output = process.StandardOutput.ReadToEnd();
                string errors = process.StandardError.ReadToEnd();
                process.WaitForExit();
                string result = Path.Combine(outDir, "atlas.dds");
                if (process.ExitCode != 0 || !File.Exists(result))
                    throw new InvalidOperationException($"texconv failed ({process.ExitCode}): {errors} {output}");
                byte[] bytes = File.ReadAllBytes(result);
                var parsed = Texture.ParseDDSFromBytes(bytes);
                if (parsed.MipLevels != levels.Count)
                    throw new InvalidOperationException($"texconv gave {parsed.MipLevels} levels for {levels.Count}");
                return bytes;
            }
            finally
            {
                try { Directory.Delete(dir, true); } catch { }
            }
        }

        // An uncompressed DDS (DX10 header, R8G8B8A8_UNORM) of the levels, each half the one before
        private static byte[] RawDds(List<byte[]> levels, int size)
        {
            using var stream = new MemoryStream();
            using var writer = new BinaryWriter(stream);
            writer.Write(0x20534444);                 // "DDS "
            writer.Write(124);                        // header size
            writer.Write(0x1 | 0x2 | 0x4 | 0x8 | 0x1000 | 0x20000);   // caps, height, width, pitch, pixel format, mip count
            writer.Write(size);                       // height
            writer.Write(size);                       // width
            writer.Write(size * 4);                   // pitch
            writer.Write(0);                          // depth
            writer.Write(levels.Count);               // mip count
            for (int i = 0; i < 11; i++) writer.Write(0);
            writer.Write(32);                         // pixel format size
            writer.Write(0x4);                        // FourCC
            writer.Write(0x30315844);                 // "DX10"
            for (int i = 0; i < 5; i++) writer.Write(0);
            writer.Write(0x1000 | 0x8 | 0x400000);    // texture, complex, mipmap
            for (int i = 0; i < 4; i++) writer.Write(0);
            writer.Write((int)Format.R8G8B8A8_UNorm); // DX10: format
            writer.Write(3);                          // a 2D texture
            writer.Write(0);
            writer.Write(1);                          // one of them
            writer.Write(0);
            foreach (var level in levels) writer.Write(level);
            writer.Flush();
            return stream.ToArray();
        }

        /// <summary>The compressed atlases the workers finished since the last call, in place of the captures' RGBA8
        /// ones. Main thread, once a frame (WorldCellSystem).</summary>
        public static void Pump()
        {
            if (!Engine.IsClient) return;   // a server draws nothing: it never captures (Of), so nothing comes back
            if (!s_pruned) PruneOldVersions();
            TrackView();
            while (s_compressed.TryDequeue(out var done))
            {
                var imp = done.Impostor;
                // Forgotten meanwhile (its mesh was built again): the file is written, the next capture's stamp decides
                if (imp.Gone || imp.Material == null) continue;
                var device = Engine.Device;
                var oldColour = imp.Colour; var oldShape = imp.Shape;
                try
                {
                    SetCompressed(imp, done.Colour, done.Shape);
                    imp.Material.SetTexture("Albedo", imp.Colour);
                    imp.Material.SetTexture("Normal", imp.Shape);
                    device?.DeferDispose(oldColour);
                    device?.DeferDispose(oldShape);
                }
                catch (Exception ex)
                {
                    imp.Colour = oldColour; imp.Shape = oldShape; imp.Compressed = false;
                    Debug.LogWarning("Impostors", $"'{imp.Name}': its compressed atlases could not be used: {ex.Message}");
                }
            }
        }
    }
}
