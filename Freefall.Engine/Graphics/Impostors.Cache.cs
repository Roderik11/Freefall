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
        private const int CacheVersion = 4;   // 2: named by the mesh where a prefab is one mesh; 3 held strips of each view (taken out again: measured slower); 4: as 2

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
        }

        private static void OnMeshChanged(Mesh mesh)
        {
            var stale = new HashSet<Impostor>();
            foreach (var i in s_made.Values) if (i != null && i.Meshes.Contains(mesh)) stale.Add(i);
            foreach (var i in s_byKey.Values) if (i.Meshes.Contains(mesh)) stale.Add(i);
            foreach (var i in s_ofMesh.Values) if (i != null && i.Meshes.Contains(mesh)) stale.Add(i);
            foreach (var impostor in stale)
            {
                Unlist(impostor);
                if (impostor.Holds <= 0) Drop(impostor);   // else when the far forest lets go of it
            }
            // Whoever draws with them asks again when its far forms are made again (a tree outside the cells when its
            // renderer registers its draws again, which the same event makes it do)
            if (stale.Count > 0) World.WorldCells.FarFormsChanged();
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

        // When what it is captured from was last imported: the newest cache file among them. 0 without a project (a
        // published game takes what its packs hold).
        private static long StampOf(string sourceGuid, List<Piece> draws, List<Material> materials)
        {
            if (AssetDatabase.Project == null) return 0;
            var guids = new HashSet<string> { sourceGuid };
            foreach (var d in draws) if (!string.IsNullOrEmpty(d.Mesh.Guid)) guids.Add(d.Mesh.Guid);
            foreach (var m in materials)
            {
                guids.Add(m.Guid);
                foreach (var texture in m.Textures.Values)
                    if (texture != null && !string.IsNullOrEmpty(texture.Guid)) guids.Add(texture.Guid);
            }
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
                    if (reader.ReadInt64() != stamp) return false;
                    if (reader.ReadInt32() != imp.Frames || reader.ReadInt32() != imp.Tile) return false;
                    imp.Surface = new Vector2(reader.ReadSingle(), reader.ReadSingle());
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
        private static void QueueCompression(Impostor imp, string key, long stamp, List<byte[]> colour, List<byte[]> shape, int size)
        {
            string? texconv = TexconvPath();
            if (texconv == null || AssetDatabase.Project == null) return;
            string path = CachePathOf(key);
            var surface = imp.Surface;
            int frames = imp.Frames, tile = imp.Tile;
            string name = imp.Name;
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
