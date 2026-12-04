using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using System.Threading;
using System.Threading.Tasks;
using Freefall.Graphics;

namespace Freefall.Assets
{
    /// <summary>
    /// Manages loading and caching of assets with generic Load&lt;T&gt; support.
    /// 
    /// Runtime path: discovers IAssetLoader implementations via [AssetLoader] attribute,
    /// resolves cache paths through AssetDatabase, and delegates loading to the appropriate loader.
    /// 
    /// Fallback path: if no loader is found, falls back to legacy AssetImporter&lt;T&gt; for
    /// direct source file loading (will be removed once all types have loaders).
    /// </summary>
    public class AssetManager : IDisposable
    {
        private readonly GraphicsDevice _device;
        private readonly ConcurrentDictionary<string, Asset> _assets = new();
        private readonly ConcurrentDictionary<string, Lock> _loadLocks = new();

        // Asset type → loader instance (discovered from [AssetLoader] attribute)
        private static readonly Dictionary<Type, IAssetLoader> Loaders = [];
        private static readonly Dictionary<Type, string> FileExtensions = [];

        // Legacy: Asset type → (extension → importer type) for fallback
        private static readonly Dictionary<Type, Dictionary<string, Type>> Importers = [];

        public string BaseDirectory { get; set; }
        public Texture White { get; private set; }

        static AssetManager()
        {
            DiscoverLoaders();
            DiscoverImporters();
        }

        public AssetManager(GraphicsDevice device)
        {
            _device = device;
            
            // Create default white texture
            byte[] data = new byte[4 * 4 * 4];
            for (int i = 0; i < data.Length; i++) data[i] = 255;
            White = Texture.CreateFromData(device, 4, 4, data, Vortice.DXGI.Format.R8G8B8A8_UNorm);
        }

        /// <summary>
        /// Register a pre-built asset (e.g. InternalAssets) with a stable GUID.
        /// Makes it discoverable via LoadByGuid&lt;T&gt;().
        /// </summary>
        public void RegisterAsset<T>(string guid, T asset) where T : Asset
        {
            asset.Guid = guid;
            string cacheKey = $"{typeof(T).Name}:guid:{guid}";
            _assets[cacheKey] = asset;
        }

        /// <summary>
        /// Non-generic register for dynamic asset type creation.
        /// </summary>
        public void RegisterAsset(Type assetType, string guid, Asset asset)
        {
            asset.Guid = guid;
            string cacheKey = $"{assetType.Name}:guid:{guid}";
            _assets[cacheKey] = asset;
        }

        /// <summary>
        /// Find a cached asset by GUID, searching across all type prefixes.
        /// Returns null if not found in the in-memory cache.
        /// </summary>
        /// <summary>
        /// The GUIDs of everything loaded by GUID so far, engine assets included: what the publish scan's
        /// compareLoaded check holds against what it reached, to find assets code loads without a reference.
        /// </summary>
        public List<string> LoadedGuids()
        {
            const string guidMarker = ":guid:";
            var guids = new List<string>();
            foreach (var key in _assets.Keys)
            {
                int i = key.IndexOf(guidMarker, StringComparison.Ordinal);
                if (i >= 0) guids.Add(key[(i + guidMarker.Length)..]);
            }
            return guids;
        }

        /// <summary>The GUIDs of the loaded assets edited in memory and not saved (<see cref="Asset.IsDirty"/>), in one pass
        /// over the cache: what the PCG cache must not take by their files (any thread).</summary>
        public HashSet<string> DirtyGuids()
        {
            var dirty = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            foreach (var asset in _assets.Values)
                if (asset != null && asset.IsDirty && !string.IsNullOrEmpty(asset.Guid))
                    dirty.Add(asset.Guid);
            return dirty;
        }

        public Asset FindByGuid(string guid)
        {
            if (string.IsNullOrEmpty(guid)) return null;
            string suffix = $":guid:{guid}";
            foreach (var kvp in _assets)
            {
                if (kvp.Key.EndsWith(suffix) && kvp.Value is Asset a)
                    return a;
            }
            return null;
        }

        /// <summary>
        /// Evict a cached asset by its GUID so the next load picks up fresh data
        /// from the updated cache file. Call after saving/reimporting an asset.
        /// </summary>
        public void EvictByGuid(string guid)
        {
            if (string.IsNullOrEmpty(guid)) return;
            string suffix = $":guid:{guid}";
            var keysToRemove = _assets.Keys.Where(k => k.EndsWith(suffix)).ToList();
            foreach (var key in keysToRemove)
            {
                if (_assets.TryRemove(key, out var asset) && asset is IDisposable disposable)
                    disposable.Dispose();
            }
        }

        /// <summary>Every loaded asset of class T (each instance once, whatever keys it is cached under).</summary>
        public List<T> Loaded<T>() where T : Asset
        {
            var seen = new HashSet<Asset>(ReferenceEqualityComparer.Instance);
            var list = new List<T>();
            foreach (var asset in _assets.Values)
                if (asset is T t && seen.Add(asset))
                    list.Add(t);
            return list;
        }

        /// <summary>
        /// Evict every cached asset whose class the predicate selects. Script hot reload calls this for the
        /// asset classes defined in the script assemblies it unloads: a cached instance keeps its whole
        /// assembly loaded, and LoadByGuid only replaces the ones somebody asks for again.
        /// Returns the number of cache entries removed.
        /// </summary>
        public int EvictTypes(Func<Type, bool> match)
        {
            int evicted = 0;
            foreach (var (key, asset) in _assets)
            {
                if (!match(asset.GetType()) || !_assets.TryRemove(key, out _))
                    continue;

                evicted++;
                if (asset is IDisposable disposable)
                    disposable.Dispose();
            }
            return evicted;
        }

        /// <summary>
        /// Hot-reload every loaded asset whose source was reimported since the last call
        /// (see AssetDatabase.TakeReimportedGuids). Main thread only, between frames.
        /// Returns the number of assets reloaded in place.
        /// </summary>
        public int ReloadReimported()
        {
            var reimported = AssetDatabase.TakeReimportedGuids();
            if (reimported.Count == 0) return 0;

            const string guidMarker = ":guid:";

            // One pass over the cache (not FindByGuid per GUID: an initial project import queues thousands).
            // Instances loaded after the import already hold the new data.
            var targets = new List<(string guid, Asset asset)>();
            var seen = new HashSet<Asset>(ReferenceEqualityComparer.Instance);
            foreach (var (key, asset) in _assets)
            {
                int i = key.IndexOf(guidMarker, StringComparison.Ordinal);
                if (i < 0) continue;
                var guid = key[(i + guidMarker.Length)..];
                if (reimported.TryGetValue(guid, out long stamp) && asset.LoadedAtImportStamp < stamp && seen.Add(asset))
                    targets.Add((guid, asset));
            }
            return Reload(targets);
        }

        /// <summary>
        /// Reload loaded instances in place via IAssetLoader.Reload, keeping object identity so scene
        /// references stay valid. Types whose loader can't reload keep their stale instance.
        /// </summary>
        private int Reload(List<(string guid, Asset asset)> targets)
        {
            int reloaded = 0;
            foreach (var (guid, asset) in targets)
            {
                var loader = FindLoader(asset.GetType());
                var cachePath = AssetDatabase.ResolveCachePathByGuid(guid);
                if (loader == null || cachePath == null || !Artifacts.Exists(cachePath))
                    continue;

                try
                {
                    var name = AssetDatabase.ResolveFriendlyName(guid) ?? asset.Name;
                    long importStamp = AssetDatabase.ImportStamp;
                    if (loader.Reload(asset, cachePath, name, this, guid))
                    {
                        asset.LoadedAtImportStamp = importStamp;
                        reloaded++;
                        Debug.Log("AssetManager", $"Hot-reloaded {asset.GetType().Name} '{name}'");
                    }
                }
                catch (Exception ex)
                {
                    Debug.LogWarning("AssetManager", $"Hot reload failed for {asset.GetType().Name} '{asset.Name}' ({guid}): {ex.Message}");
                }
            }
            return reloaded;
        }

        /// <summary>
        /// Snapshot all current cache keys. Used to diff before/after a batch operation.
        /// </summary>
        public HashSet<string> GetCachedKeys() => new(_assets.Keys);

        /// <summary>
        /// Peek at a cached asset without loading it. Returns null if not cached.
        /// </summary>
        public object TryGet(string key) => _assets.TryGetValue(key, out var val) ? val : null;

        /// <summary>
        /// Evict all cache entries whose keys are NOT in the provided set.
        /// Disposes IDisposable assets. When leakBindlessIndices is true,
        /// GPU buffers are freed but bindless descriptor indices are intentionally
        /// leaked to prevent descriptor reuse conflicts during batch operations.
        /// </summary>
        public void EvictAllExcept(HashSet<string> keysToKeep, bool leakBindlessIndices = false)
        {
            if (leakBindlessIndices)
                Graphics.GraphicsDevice.SuppressBindlessRelease = true;

            try
            {
                foreach (var key in _assets.Keys)
                {
                    if (keysToKeep.Contains(key)) continue;
                    if (_assets.TryRemove(key, out var asset) && asset is IDisposable disposable)
                        disposable.Dispose();
                }
            }
            finally
            {
                Graphics.GraphicsDevice.SuppressBindlessRelease = false;
            }
        }

        /// <summary>
        /// Discover all IAssetLoader implementations marked with [AssetLoader].
        /// </summary>
        private static void DiscoverLoaders()
        {
            Loaders.Clear();
            var assemblies = new[] { Assembly.GetExecutingAssembly(), Assembly.GetEntryAssembly() };

            foreach (var assembly in assemblies)
            {
                if (assembly == null) continue;

                Type[] types;
                try { types = assembly.GetTypes(); }
                catch (ReflectionTypeLoadException ex)
                {
                    types = ex.Types.Where(t => t != null).ToArray()!;
                }

                foreach (var type in types)
                {
                    var attr = type.GetCustomAttribute<AssetLoaderAttribute>();
                    if (attr == null) continue;

                    if (!typeof(IAssetLoader).IsAssignableFrom(type)) continue;

                    if (!Loaders.ContainsKey(attr.AssetType))
                    {
                        Loaders[attr.AssetType] = (IAssetLoader)Activator.CreateInstance(type);
                        FileExtensions[attr.AssetType] = attr.FileExtension;
                    }
                }
            }
            Debug.Log($"[AssetManager] Discovered {Loaders.Count} asset loaders");
        }

        /// <summary>
        /// Find a loader for the given type, walking up the inheritance chain.
        /// </summary>
        public static IAssetLoader FindLoader(Type assetType)
        {
            var type = assetType;
            while (type != null && type != typeof(object))
            {
                if (Loaders.TryGetValue(type, out var loader))
                    return loader;
                type = type.BaseType;
            }
            return null;
        }

        /// <summary>
        /// Get the native file extension for an asset type (from AssetLoaderAttribute).
        /// Returns ".asset" if no loader is registered.
        /// </summary>
        public static string GetFileExtension(Type assetType)
        {
            return FileExtensions.TryGetValue(assetType, out var ext) ? ext : ".asset";
        }

        /// <summary>
        /// Legacy: Discover AssetImporter&lt;T&gt; implementations for fallback loading.
        /// </summary>
        private static void DiscoverImporters()
        {
            Importers.Clear();
            var assemblies = new[] { Assembly.GetExecutingAssembly(), Assembly.GetEntryAssembly() };

            foreach (var assembly in assemblies)
            {
                if (assembly == null) continue;

                Type[] types;
                try { types = assembly.GetTypes(); }
                catch (ReflectionTypeLoadException ex)
                {
                    types = ex.Types.Where(t => t != null).ToArray()!;
                    Debug.LogWarning("AssetManager", $"Partial type load for {assembly.GetName().Name}: {ex.LoaderExceptions.Length} failures");
                }

                foreach (var type in types)
                {
                    var attr = type.GetCustomAttribute<AssetImporterAttribute>();
                    if (attr == null) continue;

                    var baseType = type.BaseType;
                    if (baseType == null || !baseType.IsGenericType) continue;
                    
                    var assetType = baseType.GetGenericArguments()[0];

                    if (!Importers.TryGetValue(assetType, out var extensionMap))
                    {
                        extensionMap = new Dictionary<string, Type>(StringComparer.OrdinalIgnoreCase);
                        Importers[assetType] = extensionMap;
                    }

                    foreach (var ext in attr.Extensions)
                    {
                        var normalizedExt = ext.StartsWith(".") ? ext : "." + ext;
                        if (!extensionMap.ContainsKey(normalizedExt))
                            extensionMap[normalizedExt] = type;
                    }
                }
            }
            Debug.Log($"[AssetManager] Discovered {Importers.Count} legacy asset importers");
        }

        // ── Load timing (2026-11-07): what a cold scene load spends its "Loading assets" step on ──
        // Each asset type's loads are a profiler section ("Load Material", nested as the loads nest), and a single load
        // that takes SlowLoadMs or more of its own time (without the assets it loads in turn) is logged once.
        private const double SlowLoadMs = 250;
        private static readonly ConcurrentDictionary<Type, ProfilerMarker> _loadMarkers = new();
        [ThreadStatic] private static long t_nestedTicks;   // time the loads nested in the current one took

        private readonly struct LoadTiming
        {
            public readonly long Start, OuterNested;
            public readonly ProfilerScope Scope;
            public LoadTiming(long start, long outerNested, ProfilerScope scope) { Start = start; OuterNested = outerNested; Scope = scope; }
        }

        private static readonly ConcurrentDictionary<string, (int Count, long Ticks)> _ownTotals = new();

        /// <summary>Every load since the process started, by asset type: how many and their own time (what they load in turn
        /// left out), in Stopwatch ticks, on whatever thread they ran. A scene load's report takes the difference.</summary>
        public static Dictionary<string, (int Count, long Ticks)> LoadTotals() => new(_ownTotals);

        private static LoadTiming BeginTimed(Type assetType)
        {
            var marker = _loadMarkers.GetOrAdd(assetType, t => ProfilerMarker.Get("Load " + t.Name));
            var timing = new LoadTiming(System.Diagnostics.Stopwatch.GetTimestamp(), t_nestedTicks, marker.Auto());
            t_nestedTicks = 0;
            return timing;
        }

        private static void EndTimed(in LoadTiming timing, Type assetType, string name)
        {
            timing.Scope.Dispose();
            long total = System.Diagnostics.Stopwatch.GetTimestamp() - timing.Start;
            long own = total - t_nestedTicks;
            t_nestedTicks = timing.OuterNested + total;
            double ownMs = own * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
            _ownTotals.AddOrUpdate(assetType.Name, (1, own), (_, t) => (t.Count + 1, t.Ticks + own));
            if (ownMs >= SlowLoadMs)
                Debug.LogAlways($"[Assets] slow load: {assetType.Name} '{name}' {ownMs:0} ms of its own " +
                                $"({total * 1000.0 / System.Diagnostics.Stopwatch.Frequency:0} ms with what it loads)");
        }

        /// <summary>
        /// Load an asset by name or path. Tries cache-based loaders first,
        /// falls back to legacy source-file importers.
        /// </summary>
        public T Load<T>(string path) where T : Asset
        {
            string fullPath = path;
            if (!Path.IsPathRooted(path) && !string.IsNullOrEmpty(BaseDirectory))
            {
                fullPath = Path.Combine(BaseDirectory, path);
            }
            string cacheKey = $"{typeof(T).Name}:{fullPath}";

            // Fast path: already cached
            if (_assets.TryGetValue(cacheKey, out var cached))
                return (T)PinIfCold(cached);

            var assetType = typeof(T);

            // Per-key lock prevents duplicate loads of the same asset
            var loadLock = _loadLocks.GetOrAdd(cacheKey, _ => new());
            lock (loadLock)
            {
                // Double-check after acquiring lock
                if (_assets.TryGetValue(cacheKey, out var cached2))
                    return (T)PinIfCold(cached2);

                T asset = null;

                // ── Primary path: cache-based loader ──
                var loader = FindLoader(assetType);
                if (loader != null)
                {
                    var timing = BeginTimed(assetType);
                    try
                    {
                        asset = (T)loader.Load(path, this);
                    }
                    catch (FileNotFoundException)
                    {
                        // Cache miss — fall through to legacy importer
                        Debug.Log("AssetManager", $"Cache miss for {assetType.Name} '{path}', trying legacy importer");
                    }
                    finally
                    {
                        EndTimed(timing, assetType, path);
                    }
                }

                // ── Fallback: legacy source-file importer ──
                if (asset == null)
                {
                    try
                    {
                        asset = LoadLegacy<T>(fullPath, assetType);
                    }
                    catch (Exception ex)
                    {
                        Debug.LogWarning("AssetManager", $"Asset not found: {assetType.Name} '{path}' — {ex.Message}");
                    }
                }

                if (asset != null)
                {
                    asset.Name ??= Path.GetFileNameWithoutExtension(path);
                    asset.AssetPath = path;
                    _assets[cacheKey] = asset;
                }

                return asset;
            }
        }

        /// <summary>
        /// A material texture loaded cold (Texture.MaterialCold) that something other than a material's loader asks for (the
        /// UI, a terrain layer, a decal's own texture, a script): resident for good from now on, read at once if it is not
        /// there yet, since such users read its bindless index or resource right away. Material loads keep it cold.
        /// </summary>
        private static Asset PinIfCold(Asset asset)
        {
            if (asset is Texture { MaterialCold: true } texture && !Freefall.Assets.Loaders.TextureLoader.ForMaterial)
                texture.Pin();
            return asset;
        }

        /// <summary>The key <see cref="LoadByGuid{T}"/> keeps an asset under, asked for as <paramref name="assetType"/>.</summary>
        internal static string CacheKey(Type assetType, string guid) => $"{assetType.Name}:guid:{guid}";

        /// <summary>
        /// What <see cref="LoadByGuid{T}"/> would return for <paramref name="cacheKey"/> (from <see cref="CacheKey"/>)
        /// when the asset is loaded already, pinned the same way; null when it is not, without loading it. A prefab
        /// copy's replay takes its assets with this and makes no stubs to resolve afterwards.
        /// </summary>
        internal Asset? Loaded(string cacheKey, Type assetType)
        {
            if (!_assets.TryGetValue(cacheKey, out var cached) || !assetType.IsInstanceOfType(cached))
                return null;
            return PinIfCold(cached);
        }

        /// <summary>
        /// Load an asset by GUID. Used by loaders to resolve cross-asset references.
        /// </summary>
        public T LoadByGuid<T>(string guid) where T : Asset
        {
            if (string.IsNullOrEmpty(guid))
                return null;

            string cacheKey = CacheKey(typeof(T), guid);

            if (_assets.TryGetValue(cacheKey, out var cached))
            {
                if (cached is T hit)
                    return (T)PinIfCold(hit);
                // Same type NAME, different type: an asset class defined in project scripts, loaded before a
                // script hot reload. The old instance belongs to the unloaded assembly — load it again.
                _assets.TryRemove(cacheKey, out _);
            }

            // A type this process never loads ([ClientOnly] on a dedicated server: textures, sounds): null, quietly, even
            // when the packs hold it (a server build does not, and every reference would warn). What was registered
            // above (the engine's own textures) still resolves.
            if (!Engine.RunsHere(typeof(T)))
                return null;

            // Resolve GUID → cache file path
            var cachePath = AssetDatabase.ResolveCachePathByGuid(guid);
            if (cachePath == null || !Artifacts.Exists(cachePath))
            {
                Debug.LogWarning("AssetManager", $"Cannot resolve GUID '{guid}' for type {typeof(T).Name}");
                return null;
            }

            var assetType = typeof(T);
            T asset = null;

            // The cache path resolves by GUID alone, so a caller probing the wrong type (e.g. LoadByGuid<Mesh>
            // on a prefab GUID) would hand another type's cache file to this loader, which then reads garbage
            // or runs past the end of the stream. Reject unrelated types up front using the type in the meta.
            var recordedType = AssetDatabase.GetAssetType(guid);
            if (recordedType != null && !assetType.IsAssignableFrom(recordedType) && !recordedType.IsAssignableFrom(assetType))
                return null;
            if (recordedType != null && !Engine.RunsHere(recordedType))
                return null;   // asked for as a base type (Asset) of one this process never loads

            // Read before the cache file: an import finishing mid-load gets a newer stamp and triggers a reload.
            long importStamp = AssetDatabase.ImportStamp;

            // Load via cache-based loader if available
            var loader = FindLoader(assetType);
            if (loader != null)
            {
                try
                {
                    // Use the friendly name from AssetDatabase for display
                    var name = AssetDatabase.ResolveFriendlyName(guid);

                    var timing = BeginTimed(assetType);
                    try
                    {
                        asset = (T)loader.LoadFromCache(cachePath, name, this, guid);
                    }
                    finally
                    {
                        EndTimed(timing, assetType, name);
                    }
                }
                catch (Exception ex)
                {

                    Debug.LogWarning("AssetManager", $"Failed to load GUID '{guid}': {ex.Message}");
                }
            }


            if (asset != null)
            {
                asset.Guid = guid;
                asset.LoadedAtImportStamp = importStamp;
                _assets[cacheKey] = asset;
            }

            return asset;
        }

        /// <summary>
        /// Non-generic LoadByGuid for runtime type resolution.
        /// Calls LoadByGuid&lt;T&gt; via reflection with the provided assetType.
        /// </summary>
        private static MethodInfo _loadByGuidGeneric;

        // One open delegate per asset type instead of MakeGenericMethod + Invoke per call (scene and prefab loads
        // resolve every asset field through here). Project asset types are among the keys: the map is dropped when a
        // script assembly comes or goes (Reflector.Generation), so it never keeps an unloaded one alive.
        private static ConcurrentDictionary<Type, Func<AssetManager, string, Asset>> _loadByGuidByType = new();
        private static int _loadByGuidGeneration = -1;

        public Asset LoadByGuid(string guid, Type assetType)
        {
            var map = _loadByGuidByType;
            int generation = Freefall.Reflection.Reflector.Generation;
            if (Volatile.Read(ref _loadByGuidGeneration) != generation)
            {
                map = new ConcurrentDictionary<Type, Func<AssetManager, string, Asset>>();
                _loadByGuidByType = map;
                Volatile.Write(ref _loadByGuidGeneration, generation);
            }

            if (!map.TryGetValue(assetType, out var load))
            {
                _loadByGuidGeneric ??= typeof(AssetManager).GetMethod(nameof(LoadByGuid), new[] { typeof(string) });
                load = _loadByGuidGeneric!.MakeGenericMethod(assetType).CreateDelegate<Func<AssetManager, string, Asset>>();
                map[assetType] = load;
            }
            return load(this, guid);
        }

        /// <summary>
        /// Legacy loading path: creates importer instance and calls Load(filepath).
        /// Will be removed once all asset types have cache-based loaders.
        /// </summary>
        private T LoadLegacy<T>(string fullPath, Type assetType) where T : Asset
        {
            var extension = Path.GetExtension(fullPath);

            if (!Importers.TryGetValue(assetType, out var extensionMap))
                throw new InvalidOperationException($"No loader or importer registered for asset type {assetType.Name}");

            if (!extensionMap.TryGetValue(extension, out var importerType))
                throw new InvalidOperationException($"No importer for extension {extension} for asset type {assetType.Name}");

            var importer = Activator.CreateInstance(importerType);
            var importMethod = importerType.GetMethod("Load");
            return (T)importMethod.Invoke(importer, [fullPath]);
        }

        /// <summary>
        /// Save an asset via the type-specific IAssetLoader.Save() method.
        /// Falls back to NativeImporter.Save() for types without a dedicated saver.
        /// A file the asset database tracks is imported right after, so the cached artifact never lags behind
        /// the saved file (AssetDatabase.ImportSavedFile). Callers don't import it again; a new file is
        /// registered and imported by the caller's AssetDatabase.Refresh.
        /// </summary>
        public void SaveAsset(Asset asset, string savePath)
        {
            if (asset == null || string.IsNullOrEmpty(savePath)) return;

            var assetType = asset.GetType();
            var loader = FindLoader(assetType);
            if (loader != null)
            {
                loader.Save(asset, savePath);
            }
            else
            {
                // Fallback: YAML-only save
                Freefall.Serialization.NativeImporter.Save(savePath, asset);
            }

            asset.ClearDirty();
            AssetDatabase.ImportSavedFile(savePath);
        }

        public Task<T> LoadAsync<T>(string path) where T : Asset
        {
             // For now, wrap synchronous load.
             // Ideally we'd use an async loader interface.
             return Task.Run(() => Load<T>(path));
        }

        /// <summary>
        /// Legacy method - use Load&lt;Texture&gt; instead.
        /// </summary>
        public Texture LoadTexture(string path) => Load<Texture>(path);

        /// <summary>
        /// Legacy method - use Load&lt;Mesh&gt; instead.
        /// </summary>
        public Mesh LoadMesh(string path) => Load<Mesh>(path);

        public void Dispose()
        {
            foreach (var asset in _assets.Values)
            {
                if (asset is IDisposable disposable)
                    disposable.Dispose();
            }
            _assets.Clear();
            Debug.Log("[AssetManager] Disposed all assets.");
        }
    }
}
