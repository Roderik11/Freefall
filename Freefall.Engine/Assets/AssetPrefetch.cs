using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using Freefall.Base;

namespace Freefall.Assets
{
    /// <summary>
    /// Assets a scene load is about to ask for, read and unpacked on the workers ahead of it. A load's Reading step loads
    /// every asset its scene names one after another on the main thread (TestWorld cold, 2026-12-03: 10.5 s of loads, 4.8 s
    /// of them 1,076 meshes and 2.2 s 1,115 animation clips), and most of a load is reading its file and unpacking it, which
    /// touches nothing shared. So when a load starts, a worker walks what the scene references as the publish scan does
    /// (every 32-hex-digit GUID in the scene, then in each artifact whose packer holds references: prefabs, materials,
    /// graphs, .asset files), and the meshes and clips it reaches are unpacked on all cores while the main thread parses the
    /// scene. A loader takes the unpacked data (<see cref="Take{T}"/>) instead of reading the file: done already, or
    /// waited for when a worker is on it, or unpacked by the loader itself when none has started. What the load did not
    /// take is let go of when it ends (<see cref="Stop"/>). GPU buffers, registries and everything else a loader does stay
    /// on the main thread. <see cref="EngineSettings.AssetPrefetch"/> switches it off.
    /// </summary>
    public static class AssetPrefetch
    {
        // Unpacked data by cache path: started on a worker, or by whoever takes it first
        private static readonly ConcurrentDictionary<string, Lazy<object?>> s_ready = new(StringComparer.OrdinalIgnoreCase);
        private static CancellationTokenSource? s_cancel;
        private static int s_found, s_taken;

        /// <summary>What is unpacked ahead, by the artifact's data type: a function of the cache path alone (any thread).</summary>
        private static readonly Dictionary<string, Func<string, object?>> s_unpackers = new(StringComparer.Ordinal)
        {
            ["MeshData"] = Loaders.MeshLoader.ReadMeshData,
            ["AnimationClip"] = Loaders.AnimationClipLoader.ReadClip,
        };

        /// <summary>A scene load starts: its references are walked and what they reach unpacked, on workers.</summary>
        public static void Start(byte[] sceneYaml)
        {
            Stop();
            if (!(Engine.Settings?.AssetPrefetch ?? true) || sceneYaml == null) return;
            var cancel = s_cancel = new CancellationTokenSource();
            Task.Run(() =>
            {
                try { Walk(sceneYaml, cancel.Token); }
                catch (Exception ex) { Debug.LogWarning("AssetPrefetch", $"Walking the scene's references failed: {ex.Message}"); }
            });
        }

        /// <summary>The load is over: what it did not take is let go of. Returns a line for its report.</summary>
        public static string Stop()
        {
            string line = s_found > 0 ? $"; assets unpacked ahead: {s_taken} of {s_found} taken" : "";
            s_cancel?.Cancel();
            s_cancel = null;
            s_ready.Clear();
            s_found = s_taken = 0;
            return line;
        }

        /// <summary>
        /// The data unpacked ahead for this cache path, or null (nothing was: the loader reads the file itself). Waits when a
        /// worker is unpacking it; unpacks it here when none has started. Each is handed out once.
        /// </summary>
        public static T? Take<T>(string cachePath) where T : class
        {
            if (s_ready.IsEmpty || !s_ready.TryRemove(cachePath, out var ready)) return null;
            var value = ready.Value as T;
            if (value != null) Interlocked.Increment(ref s_taken);
            return value;
        }

        // Breadth first from the scene's GUIDs; what can be unpacked goes to the workers as soon as it is found
        private static void Walk(byte[] sceneYaml, CancellationToken cancel)
        {
            var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            var queue = new Queue<string>();
            foreach (var guid in Guids(sceneYaml)) queue.Enqueue(guid);

            var work = new BlockingCollection<Lazy<object?>>();
            int workers = Math.Max(1, Environment.ProcessorCount - 2);
            var unpacking = new Task[workers];
            for (int i = 0; i < workers; i++)
                unpacking[i] = Task.Factory.StartNew(() =>
                {
                    foreach (var lazy in work.GetConsumingEnumerable())
                        if (!cancel.IsCancellationRequested) _ = lazy.Value;
                }, TaskCreationOptions.LongRunning);

            try
            {
                while (queue.Count > 0 && !cancel.IsCancellationRequested)
                {
                    var guid = queue.Dequeue();
                    if (!seen.Add(guid)) continue;
                    if (AssetDatabase.ResolveArtifact(guid) is not { } artifact) continue;
                    if (!seen.Add(artifact.Guid) && !string.Equals(artifact.Guid, guid, StringComparison.OrdinalIgnoreCase)) continue;

                    if (s_unpackers.TryGetValue(artifact.DataType, out var unpack))
                    {
                        var path = artifact.CachePath;
                        var lazy = new Lazy<object?>(() =>
                        {
                            try { return unpack(path); }
                            catch (Exception) { return null; }   // the loader reads it itself, and reports what is wrong
                        }, LazyThreadSafetyMode.ExecutionAndPublication);
                        if (s_ready.TryAdd(path, lazy))
                        {
                            Interlocked.Increment(ref s_found);
                            work.Add(lazy);
                        }
                    }
                    if (AssetDatabase.HoldsReferences(artifact.DataType) && Artifacts.Exists(artifact.CachePath))
                    {
                        byte[] bytes;
                        using (var stream = Artifacts.Open(artifact.CachePath))
                        {
                            bytes = new byte[stream.Length];
                            stream.ReadExactly(bytes);
                        }
                        foreach (var next in Guids(bytes)) queue.Enqueue(next);
                    }
                }
            }
            finally
            {
                work.CompleteAdding();
            }
            Task.WaitAll(unpacking);
        }

        // Every run of exactly 32 hex digits (asset references as the scene and the packed YAML write them)
        private static List<string> Guids(ReadOnlySpan<byte> text)
        {
            var found = new List<string>();
            int run = 0;
            for (int i = 0; i <= text.Length; i++)
            {
                bool hex = i < text.Length && IsHex(text[i]);
                if (hex) { run++; continue; }
                if (run == 32 && (i == text.Length || !IsWord(text[i])) && (i - 33 < 0 || !IsWord(text[i - 33])))
                    found.Add(Encoding.ASCII.GetString(text.Slice(i - 32, 32)).ToLowerInvariant());
                run = 0;
            }
            return found;
        }

        private static bool IsHex(byte b) => b is >= (byte)'0' and <= (byte)'9' or >= (byte)'a' and <= (byte)'f' or >= (byte)'A' and <= (byte)'F';
        private static bool IsWord(byte b) => IsHex(b) || b is >= (byte)'g' and <= (byte)'z' or >= (byte)'G' and <= (byte)'Z' or (byte)'_';
    }
}
