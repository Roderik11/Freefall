using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Threading.Tasks;
using System.IO;
using System.Numerics;
using System.Runtime.InteropServices;
using Category = System.ComponentModel.CategoryAttribute;
using Freefall.Assets;
using Freefall.Graphics;
using Freefall.Base;
using Freefall.Components;
using Vortice.XAudio2;
using Vortice.Multimedia;

namespace Freefall
{
    public static class Engine
    {
        private static bool _isRunning;

        public static AssetManager Assets { get; private set; }
        public static GraphicsDevice Device { get; private set; }

        /// <summary>
        /// Whether this process has a graphics device. Every client has one; a dedicated server has none unless it was asked
        /// for one (<see cref="InitializeServer"/>): its <see cref="Device"/> is then a headless one
        /// (<see cref="GraphicsDevice.CreateHeadless"/>), never null: nothing on a server draws or computes on a GPU since its sea moved to the
        /// CPU (2026-12-12), so it runs where there is no GPU and no Direct3D at all (WARP's absence on Linux under Wine).
        /// Code a server runs that would make a GPU resource checks this (or <see cref="IsClient"/>) and keeps to its CPU data.
        /// </summary>
        public static bool HasDevice => Device is { IsHeadless: false };
        public static EngineSettings Settings { get; private set; }
        public static string RootDirectory { get; private set; }
        public static FreefallProject Project { get; private set; }

        public static IXAudio2 AudioDevice { get; private set; }
        public static X3DAudio Audio3D { get; private set; }
        private static IXAudio2MasteringVoice _masteringVoice;

        /// <summary>
        /// How loud everything the game plays is, as a gain 0..1: the mastering voice's volume. A game's options slider
        /// maps onto it by loudness, not linearly (the project's PlayerOptions.Gain).
        /// </summary>
        public static float MasterVolume
        {
            get => _masterVolume;
            set
            {
                _masterVolume = Math.Clamp(value, 0f, 1f);
                _masteringVoice?.SetVolume(_masterVolume);
            }
        }
        private static float _masterVolume = 1f;

        /// <summary>
        /// The submix every sound of the world plays through (AudioSourceSystem's voices), so that it can be heard as from
        /// under water (<see cref="Muffled"/>); music (AudioStream) goes to the speakers straight. Null without audio.
        /// </summary>
        public static IXAudio2Voice? WorldVoice => _worldVoice;
        private static IXAudio2SubmixVoice? _worldVoice;
        private static uint _worldSampleRate = 48000;

        /// <summary>
        /// How far the world's sounds are heard as through water, 0..1 (Graphics.Underwater, with the camera's eye under
        /// the surface): a low-pass on the world's submix closing to <see cref="MuffledCutoff"/> Hz and the level down to
        /// <see cref="MuffledLevel"/>. Set it every frame: it eases itself only through what it is set to.
        /// </summary>
        public static float Muffled
        {
            get => _muffled;
            set
            {
                value = Math.Clamp(value, 0f, 1f);
                if (value == _muffled || _worldVoice == null) { _muffled = value; return; }
                _muffled = value;
                float open = XAudio2.MaximumFilterFrequency;
                float closed = MathF.Min(open, 2f * MathF.Sin(MathF.PI * MuffledCutoff / _worldSampleRate));
                // Even in the filter's own measure (radians), so the change sounds steady
                _worldVoice.SetFilterParameters(new FilterParameters
                {
                    Type = FilterType.LowPassFilter,
                    Frequency = open + (closed - open) * value,
                    OneOverQ = 1f,
                }, 0u);
                _worldVoice.SetVolume(1f + (MuffledLevel - 1f) * value);
            }
        }
        private static float _muffled;

        /// <summary>The low-pass's cutoff fully under water (Hz): what water lets through of the air's sounds.</summary>
        public const float MuffledCutoff = 450f;

        /// <summary>The world's level fully under water: muffled and quieter.</summary>
        public const float MuffledLevel = 0.6f;

        // The world's submix, made with the mastering voice: its sample rate, two channels (AudioSourceSystem pans to two),
        // and a filter of its own
        private static void CreateWorldVoice()
        {
            _worldVoice?.DestroyVoice();
            _worldVoice?.Dispose();
            _worldVoice = null;
            if (AudioDevice == null || _masteringVoice == null) return;
            _worldSampleRate = _masteringVoice.VoiceDetails.InputSampleRate;
            _worldVoice = AudioDevice.CreateSubmixVoice(2, _worldSampleRate, SubmixVoiceFlags.UseFilter);
            _muffled = -1f;
            Muffled = 0f;
        }

        /// <summary>
        /// Where the game keeps what belongs to the player on this computer (its options, later saved games). The player
        /// sets it: %LOCALAPPDATA%\&lt;Product&gt;, beside player.log. Null in the editor, whose play sessions keep nothing.
        /// </summary>
        public static string? UserFolder { get; set; }

        /// <summary>
        /// The published build's version ("0.1.3"), from its manifest (the BuildProfile's Version when it was published;
        /// a push to itch.io counts it up). Null in the editor, and in builds made before it was written.
        /// </summary>
        public static string? BuildVersion { get; private set; }

        /// <summary>
        /// The game's own window, which the player gives (full screen or a window). Null in the editor: the game is drawn
        /// in the editor's viewport and has no window to change.
        /// </summary>
        public static IGameWindow? Window { get; set; }

        public static int TickCount { get; private set; }

        // Snapshot list to avoid modification during iteration (Apex pattern)
        private static readonly List<RenderView> _renderViews = new List<RenderView>();
        
        /// <summary>
        /// The current frame buffer index (0, 1, or 2). Uses swapchain's index for proper GPU synchronization.
        /// Falls back to TickCount % 3 before RenderView is initialized.
        /// </summary>
        public static int FrameIndex => RenderView.Primary?.FrameIndex ?? (TickCount % 3);
        
        public static bool Running => _isRunning;

        /// <summary>
        /// True when running inside the editor, false for standalone game.
        /// Controls whether terrain loads editable layer data or just the pre-baked result.
        /// </summary>
        public static bool IsEditor { get; private set; }

        /// <summary>
        /// The editor runs this engine (in edit or play mode alike); false in a published game. For what only the
        /// editor shows (gizmos, debug meshes), where <see cref="IsEditor"/> would also be false during play.
        /// </summary>
        public static bool HostedByEditor { get; private set; }

        public static void SetPlaymode(bool playmode)
        {
            IsEditor = !playmode;
            Time.Scale = 1f;    // a tool's pause or slow motion (Time.Scale) ends with the mode it was set in
        }

        /// <summary>
        /// Game code asks to end the game (a menu's Quit). The host does it: the player closes its window, the editor
        /// stops play mode. It happens after the current frame.
        /// </summary>
        public static void RequestQuit() => RunOnMainThreadAsync(() => QuitRequested?.Invoke());

        /// <summary>The host's answer to <see cref="RequestQuit"/>.</summary>
        public static event Action? QuitRequested;

        /// <summary>
        /// The game is about to end: the player's window is closing (a menu's Quit, the close box, Alt+F4) or the editor
        /// stops play mode. The world is still there, so game code can keep what must outlast the game (the player's
        /// save). The player's shutdown runs no component's Destroy: this is the last word game code gets.
        /// </summary>
        public static event Action? GameEnding;

        /// <summary>
        /// The host's, right before the game ends: raises <see cref="GameEnding"/>. What one handler throws is logged and
        /// the others still run, so a broken script never keeps the window from closing.
        /// </summary>
        public static void NotifyGameEnding()
        {
            var handlers = GameEnding;
            if (handlers == null) return;
            foreach (Action handler in handlers.GetInvocationList())
            {
                try { handler(); }
                catch (Exception e) { Debug.LogError("Engine", $"GameEnding: {handler.Method.DeclaringType?.Name}.{handler.Method.Name} threw: {e}"); }
            }
        }

        // Main-thread work queue for marshaling from background threads
        private sealed class WorkItem
        {
            public Action Action;
            public TaskCompletionSource<bool> Tcs;
        }

        private static readonly ConcurrentQueue<WorkItem> _mainThreadQueue = new ConcurrentQueue<WorkItem>();

        /// <summary>
        /// Run an action on the main thread at the end of a tick (after Present; see Tick). The caller's continuation
        /// runs on the thread pool, never inline inside the tick.
        /// </summary>
        public static Task RunOnMainThreadAsync(Action action)
        {
            if (action == null) return Task.CompletedTask;
            var tcs = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            _mainThreadQueue.Enqueue(new WorkItem { Action = action, Tcs = tcs });
            return tcs.Task;
        }

        static Engine()
        {
            Settings = new EngineSettings();
        }

        /// <summary>
        /// Initialize core engine systems (Device, Assets, Audio, Physics).
        /// The caller is responsible for creating the Window, RenderView, and Input.
        /// </summary>
        public static void Initialize()
        {
            MainThreadId = Environment.CurrentManagedThreadId;

            // Set high-resolution timer for smooth high-FPS gameplay
            Kernel32.timeBeginPeriod(1);
            
            RootDirectory = AppContext.BaseDirectory;

            LoadPixGpuCapturer();
            Device = new GraphicsDevice();
            
            // Initialize persistent transform buffer for GPU-driven rendering
            TransformBuffer.Initialize(Device);
            PointLightBuffer.Initialize(Device); // GPU light registry: slots follow ComponentCache<PointLight>
            DecalBuffer.Initialize(Device);     // GPU decal registry: slots follow ComponentCache<Decal>
            
            // Initialize streaming manager before assets (AssetManager creates default textures that need it)
            var streaming = new StreamingManager(Device);
            
            // Centralized Asset Manager Init
            Assets = new AssetManager(Device);

            // Engine-internal default textures & materials
            Freefall.Assets.InternalAssets.Initialize(Device);
            Freefall.Assets.InternalAssets.Register(Assets);
            
            // Initialize Audio
            AudioDevice = XAudio2.XAudio2Create(ProcessorSpecifier.DefaultProcessor, true);
            _masteringVoice = AudioDevice.CreateMasteringVoice();
            _masteringVoice.SetVolume(_masterVolume);
            CreateWorldVoice();
            Audio3D = new X3DAudio(Speakers.FrontLeft | Speakers.FrontRight);
            Debug.Log("[Engine] XAudio2 + X3DAudio initialized");
            
            // Initialize Physics
            PhysicsWorld.Initialize();
        }

        /// <summary>
        /// The F5–F10 debug keys (adaptive splits, debug views, Hi-Z, wireframe, VSync, frozen frustum). On in the
        /// editor, off in a published game.
        /// </summary>
        public static bool DebugKeys { get; set; } = true;

        /// <summary>
        /// This process draws and sounds: the editor and the player. False only in a dedicated server
        /// (<see cref="InitializeServer"/>), which skips every <see cref="ClientOnlyAttribute"/> type.
        /// </summary>
        public static bool IsClient { get; private set; } = true;

        /// <summary>
        /// This process decides the world: true in a dedicated server and, until there is a network, in the editor and the
        /// player, which are their own server. False only in a client connected to a server.
        /// </summary>
        public static bool IsServer { get; private set; } = true;

        private static readonly ConcurrentDictionary<Type, bool> _runsHere = new();

        /// <summary>
        /// Set what this process is: a client of a dedicated server is <c>client: true, server: false</c>
        /// (<see cref="Freefall.Net.Net.Connect"/> sets it), so its <see cref="ServerOnlyAttribute"/> types are skipped as a
        /// server skips client-only ones. Before the first scene is read: what was read or created under the old roles keeps
        /// them (components already skipped, systems already made). <see cref="RunsHere"/>'s answers are worked out anew.
        /// </summary>
        public static void SetRoles(bool client, bool server)
        {
            if (!client && !server) throw new ArgumentException("A process is a client, a server or both");
            if (IsClient == client && IsServer == server) return;
            // Set between loads (a join from the main menu) the next scene is read with them; the one up now keeps what it was
            // read with, which a menu does not mind. Set while one is read, it would be half one and half the other
            if (SceneManager.IsLoading)
                Debug.LogWarning("[Engine]", $"Roles set while a scene is read (client {client}, server {server}): it holds both kinds");
            IsClient = client;
            IsServer = server;
            _runsHere.Clear();
            Debug.LogAlways($"[Engine] Roles: {(client && server ? "client and server" : client ? "client of a server" : "dedicated server")}");
        }

        /// <summary>
        /// Whether this process has a component or system of <paramref name="type"/>: false for a
        /// <see cref="ClientOnlyAttribute"/> type on a server, and a <see cref="ServerOnlyAttribute"/> one on a client.
        /// </summary>
        public static bool RunsHere(Type type)
        {
            if (IsClient && IsServer) return true;
            return _runsHere.GetOrAdd(type, static t =>
                !(!IsClient && t.IsDefined(typeof(ClientOnlyAttribute), true)) &&
                !(!IsServer && t.IsDefined(typeof(ServerOnlyAttribute), true)));
        }

        /// <summary>
        /// A dedicated server: assets, physics, no window, no view, no input, no audio. Nothing draws, so material textures
        /// are never read (<see cref="Graphics.OnDemandTextures"/>), and with <paramref name="device"/> false (the default
        /// since 2026-12-12) there is no graphics device at all (<see cref="HasDevice"/>): meshes and textures are their CPU
        /// data, and the GPU registries, the streaming manager and <see cref="Graphics.ComputeFrame"/> are not made. With a
        /// device, GPU work recorded for the tick still runs in the compute frame.
        /// </summary>
        public static void InitializeServer(bool device = false)
        {
            MainThreadId = Environment.CurrentManagedThreadId;
            IsClient = false;
            IsServer = true;
            IsEditor = false;
            HostedByEditor = false;
            Graphics.ShaderHotReload.Enabled = false;
            DebugKeys = false;

            Kernel32.timeBeginPeriod(1);
            RootDirectory = AppContext.BaseDirectory;

            // Each step's time in the log line: a server's start is waited for by whoever runs it
            long step = System.Diagnostics.Stopwatch.GetTimestamp();
            double Took()
            {
                long now = System.Diagnostics.Stopwatch.GetTimestamp();
                double ms = System.Diagnostics.Stopwatch.GetElapsedTime(step, now).TotalMilliseconds;
                step = now;
                return ms;
            }

            Device = device ? new GraphicsDevice() : GraphicsDevice.CreateHeadless();
            if (device) _ = new StreamingManager(Device);
            double deviceMs = Took();
            // With no device these are their CPU arrays (StreamingBuffer): slots, the entity by slot, transforms read back
            TransformBuffer.Initialize(Device);
            PointLightBuffer.Initialize(Device);
            DecalBuffer.Initialize(Device);
            Assets = new AssetManager(Device);
            double assetsMs = Took();

            Freefall.Assets.InternalAssets.Initialize(Device);
            Freefall.Assets.InternalAssets.Register(Assets);
            double internalMs = Took();

            PhysicsWorld.Initialize();
            double physicsMs = Took();
            var shaders = Graphics.Shader.CacheStats;
            Debug.LogAlways($"[Engine] Initialized (dedicated server): " + (device ? $"device {deviceMs:0} ms" : "no graphics device") +
                $", assets {assetsMs:0} ms, " +
                $"internal assets {internalMs:0} ms, physics {physicsMs:0} ms; shaders: {shaders.DiskHits} from the disk cache, " +
                $"{shaders.Misses} compiled ({shaders.CompileMs / 1000.0:0.0} s)");
        }

        /// <summary>
        /// Initialize the engine with an external window handle. The caller owns the window and is responsible for
        /// resize events. <paramref name="editor"/> false is a published game (the player): game code runs
        /// (<see cref="IsEditor"/> false), no debug keys, shaders only from the build output with nothing watched.
        /// </summary>
        public static void Initialize(IntPtr handle, int width, int height, bool editor = true)
        {
            // Before the first shader: a game reads its shaders from its own Resources folder only
            MainThreadId = Environment.CurrentManagedThreadId;
            Graphics.ShaderHotReload.Enabled = editor;
            DebugKeys = editor;

            Kernel32.timeBeginPeriod(1);

            RootDirectory = AppContext.BaseDirectory;

            LoadPixGpuCapturer();
            Device = new GraphicsDevice();
            TransformBuffer.Initialize(Device);
            PointLightBuffer.Initialize(Device); // GPU light registry: slots follow ComponentCache<PointLight>
            DecalBuffer.Initialize(Device);     // GPU decal registry: slots follow ComponentCache<Decal>

            var streaming = new StreamingManager(Device);
            Assets = new AssetManager(Device);

            Freefall.Assets.InternalAssets.Initialize(Device);
            Freefall.Assets.InternalAssets.Register(Assets);

            // Initialize Rendering Foundation — view auto-registers in RenderView.All
            var view = new RenderView(handle, width, height, Device);

            // A game draws its scene through the window's view. The editor draws only its UI there (Program.RenderGui),
            // the scene viewport having a renderer of its own (ViewportControl): a renderer here would be the G-buffer,
            // post targets, cascades, point-light atlas and Hi-Z at the window's size, 475 MiB at 3440×1369, allocated
            // and never drawn with (performance/vram.md)
            if (!editor)
            {
                var renderer = new DeferredRenderer();
                renderer.Initialize(width, height);
                view.Pipeline = renderer;
            }

            Input.Init(handle);

            AudioDevice = XAudio2.XAudio2Create(ProcessorSpecifier.DefaultProcessor, true);
            _masteringVoice = AudioDevice.CreateMasteringVoice();
            _masteringVoice.SetVolume(_masterVolume);
            CreateWorldVoice();
            Audio3D = new X3DAudio(Speakers.FrontLeft | Speakers.FrontRight);
            Debug.Log(editor ? "[Engine] Initialized (editor mode)" : "[Engine] Initialized (game)");
            IsEditor = editor;
            HostedByEditor = editor;

            PhysicsWorld.Initialize();
        }

        /// <summary>
        /// Open a published game: the manifest in <paramref name="dataFolder"/> (Data/game.manifest), its packs mounted
        /// (<see cref="Artifacts"/>), the asset database filled from the manifest's metas (no project folders, no scan).
        /// The game's project is <paramref name="dataFolder"/>'s parent, by name only: nothing is read from it. Main
        /// thread, after <see cref="Initialize(IntPtr, int, int, bool)"/>. Returns the manifest (its Scenes: the first is
        /// the one to start in).
        /// </summary>
        public static Freefall.Assets.Packs.PackManifest OpenGame(string dataFolder, Freefall.Assets.Packs.PackManifest manifest = null)
        {
            manifest ??= Freefall.Assets.Packs.PackManifest.Load(Path.Combine(dataFolder, Freefall.Assets.Packs.PackManifest.FileName));
            Artifacts.Mount(Freefall.Assets.Packs.PackSet.Open(manifest.Packs.Select(p => Path.Combine(dataFolder, p))));

            Project = new FreefallProject
            {
                Name = manifest.Product,
                RootDirectory = Path.GetFullPath(Path.Combine(dataFolder, "..")),
            };
            AssetDatabase.InitializeFromManifest(Project, manifest);
            Assets.BaseDirectory = Project.AssetsDirectory;
            BuildVersion = string.IsNullOrWhiteSpace(manifest.BuildVersion) ? null : manifest.BuildVersion.Trim();
            // The project's settings as published, before game code and the player's options: the look the editor showed
            ProjectSettings.OpenGame(manifest.EngineSettings);
            Debug.LogAlways($"[Engine] Game opened: {manifest.Product}{(BuildVersion != null ? " " + BuildVersion : "")}, {manifest.Packs.Count} packs, " +
                            $"{Artifacts.Packs?.Count ?? 0} artifacts, {manifest.Scenes.Count} scenes");
            return manifest;
        }

        /// <summary>
        /// Open a project at runtime. Initializes AssetDatabase and sets asset base directory.
        /// Can be called after Initialize() — enables the landing-page-first workflow. Any thread: it reads the
        /// project's files and fills the asset database, nothing that needs the main thread (the editor runs it on a
        /// worker while the landing page shows progress). Progress: what it is doing, fraction 0..1.
        /// </summary>
        public static void OpenProject(string path, Action<string, float> progress = null)
        {
            Project = FreefallProject.Open(path);
            AssetDatabase.Initialize(Project, progress);
            Assets.BaseDirectory = Project.AssetsDirectory;
            Debug.Log($"[Engine] Project opened: {Project.Name}");
        }

        /// <summary>
        /// Mark the engine as running and initialize timing.
        /// The caller owns the message loop (Apex pattern).
        /// </summary>
        public static void Run()
        {
            _isRunning = true;
            Time.Initialize();
        }

        private static readonly ProfilerMarker _disposalsMarker = ProfilerMarker.Get("Deferred disposals");
        private static readonly ProfilerMarker _assetReimportMarker = ProfilerMarker.Get("Asset reimport");
        private static readonly ProfilerMarker _assetReloadMarker = ProfilerMarker.Get("Asset reload");
        private static readonly ProfilerMarker _shaderReloadMarker = ProfilerMarker.Get("Shader reload");
        private static readonly ProfilerMarker _sceneLoadMarker = ProfilerMarker.Get("Scene load");
        private static readonly ProfilerMarker _physicsMarker = ProfilerMarker.Get("Physics");
        private static readonly ProfilerMarker _navigationMarker = ProfilerMarker.Get("Navigation");
        private static readonly ProfilerMarker _updateMarker = ProfilerMarker.Get("Update");
        private static readonly ProfilerMarker _resizeMarker = ProfilerMarker.Get("Resize");
        private static readonly ProfilerMarker _renderMarker = ProfilerMarker.Get("Render");
        private static readonly ProfilerMarker _cameraMarker = ProfilerMarker.Get("Camera");
        private static readonly ProfilerMarker _queueMarker = ProfilerMarker.Get("Main thread queue");
        private static readonly ProfilerMarker _onDemandMarker = ProfilerMarker.Get("On-demand textures");

        /// <summary>The thread that runs the engine's frame (the one that first called <see cref="Tick"/>).</summary>
        public static int MainThreadId { get; private set; } = -1;

        /// <summary>Whether the calling thread is the one that runs the frame.</summary>
        public static bool OnMainThread => Environment.CurrentManagedThreadId == MainThreadId;

        public static void Tick()
        {
            if (MainThreadId < 0) MainThreadId = Environment.CurrentManagedThreadId;
            TickCount++;

            Time.Update();

            // What arrived from the network, first: its handlers run before the update, also while a scene loads (a
            // client's load of the server's scene takes about 35 s, and the server goes on talking to it meanwhile)
            Freefall.Net.Net.Poll();

            if (!SceneManager.IsLoading)
            {
                GameClock.Advance(Time.Delta);
                // Whether or not the clock runs: a held hour still has its weather, and the clouds move on. Stepped
                // only while the clock ran (2026-11-02 to 11-25), the open ground's lamps and the lamp glass froze
                // with a stopped clock (TestWorld's), lit or out, whatever the sky did after.
                Graphics.Daylight.Update(Time.Delta);
            }
            Graphics.Wind.Advance(Time.Delta);
            Input.Update();

            // Release GPU buffers from previous batch resizes (deferred N frames for safety)
            using (_disposalsMarker.Auto())
            {
                Graphics.InstanceBatch.FlushDeferredDisposals();
                Device?.FlushFrameDeferredDisposals();
            }

            // A forced reimport (folder Reimport, MCP asset_reimport) imports a few files per frame
            using (_assetReimportMarker.Auto())
                AssetDatabase.TickReimports();

            // Hot-reload loaded assets whose source was reimported (auto-import, asset_refresh, inspector
            // reimport). Before Update/Draw so the whole frame sees the new data.
            using (_assetReloadMarker.Auto())
                Assets?.ReloadReimported();

            // Recompile shaders whose .fx/.hlsl file changed on disk (same point: nothing is recording yet)
            using (_shaderReloadMarker.Auto())
                Graphics.ShaderHotReload.Update();

            // A scene change game code asked for last frame (SceneManager.Load), and the slice of the load in
            // progress: before physics and Update, so the whole frame runs on the new scene
            using (_sceneLoadMarker.Auto())
                SceneManager.Update();

            // While a scene loads, the world is paused: the load wakes and generates it, nothing else runs it
            bool loading = SceneManager.IsLoading;

            // Physics (fixed-timestep)
            if (!loading)
            {
                using (_physicsMarker.Auto())
                    PhysicsWorld.Update((float)Time.Delta);
                using (_navigationMarker.Auto())
                    NavMeshWorld.Update((float)Time.Delta);
            }

            // Update Logic
            using (_updateMarker.Auto())
            {
                Graphics.Overlay.Clear();   // what game code draws over the picture lasts one frame
                try
                {
                    if (!loading) Update();
                    Transform.FireChangesFromWorkers();   // what parallel work moved and its systems did not fire yet
                }
                catch when (HasDevice && !Device.IsDeviceLost && Device.NativeDevice.DeviceRemovedReason.Failure)
                {
                    // A component creating GPU resources in Update is often the first to notice a removed
                    // device. Write the reason (+ DRED) before the exception takes the process down.
                    Device.LogDeviceRemoved("Engine.Update");
                    throw;
                }
            }

            // On-demand textures: reads done go up, arrived copies are bound by their materials, idle ones trimmed
            using (_onDemandMarker.Auto())
                Graphics.OnDemandTextures.Update();

            // --- Process all deferred resizes before rendering ---
            // Must sync GPU first — previous frames may still be using resources
            bool anyResizePending = false;
            foreach (var v in RenderView.All)
            {
                if (v.IsResizePending) { anyResizePending = true; break; }
            }

            if (anyResizePending)
            {
                using var _ = _resizeMarker.Auto();
                RenderView.Primary?.WaitForGpu();
                foreach (var v in RenderView.All)
                    v.ProcessPendingResize();
            }

            // A removed device makes every later Map fail (null pointer): report the reason (+ DRED) once, up front,
            // instead of dying with an NRE somewhere in the renderer.
            if (HasDevice && !Device.IsDeviceLost && Device.NativeDevice.DeviceRemovedReason.Failure)
                Device.LogDeviceRemoved("Engine.Tick");

            // --- Apex multi-viewport render loop ---
            Device.ResetTemporaryDescriptors();

            _renderViews.Clear();
            _renderViews.AddRange(RenderView.All);

            using (_renderMarker.Auto())
            {
                foreach (var view in _renderViews)
                {
                    if (!view.Enabled) continue;
                    if (!view.HasSwapChain) continue; // Headless views rendered inside primary view's OnRender

                    if (view.OnRender != null)
                    {
                        view.OnRender(view);
                    }
                    else
                    {
                        view.Prepare();

                        using (_cameraMarker.Auto())
                        {
                            // A loading screen covers a half-made world: the game draws it only when the load needs it
                            var cam = Camera.Main;
                            if (cam != null && cam.Target == view && SceneManager.DrawsWorld)
                                cam.Render(view.CommandList.Native);

                            view.OnAfterRender?.Invoke(view);
                        }

                        view.Present();
                    }
                }
            }

            // No view drew this tick (a dedicated server): the GPU work recorded for it runs on a list of its own
            if (!IsClient && HasDevice)
                Graphics.ComputeFrame.Run(Device);

            CommandBuffer.Clear();

            // Drain main-thread queue AFTER Present (GPU fence ensures no commands in flight,
            // so creating GPU resources like upload buffers and SRV descriptors is safe here).
            // Time-budgeted: process items until 4ms spent to avoid frame hitches.
            if (!_mainThreadQueue.IsEmpty)
            {
                using var _ = _queueMarker.Auto();
                var budgetStart = System.Diagnostics.Stopwatch.GetTimestamp();
                long budgetTicks = System.Diagnostics.Stopwatch.Frequency * 4 / 1000; // 4ms
                while (_mainThreadQueue.TryDequeue(out var work))
                {
                    try
                    {
                        work.Action?.Invoke();
                        work.Tcs?.SetResult(true);
                    }
                    catch (Exception ex)
                    {
                        work.Tcs?.SetException(ex);
                    }
                    if (System.Diagnostics.Stopwatch.GetTimestamp() - budgetStart >= budgetTicks)
                        break;
                }
            }

            Input.ClearFrameCallbacks();

            // What this tick sent goes out now, not at LiteNetLib's next update
            Freefall.Net.Net.Flush();

            Profiler.EndFrame();
        }

        private static void Update()
        {
            if (DebugKeys)
                UpdateDebugKeys();

            // Entity logic (includes component Updates like Camera, CharacterController, etc.)
            EntityManager.Update();

            // Regenerate PCG components invalidated by edits, once the edit has finished
            Freefall.PCG.PCGScheduler.Update();
        }

        private static void UpdateDebugKeys()
        {
            // F5: Toggle adaptive shadow cascade splits (SDSM)
            if (Input.IsKeyPressed(Keys.F5))
            {
                Settings.UseAdaptiveSplits = !Settings.UseAdaptiveSplits;
                Debug.Log($"[Engine] Adaptive Splits {(Settings.UseAdaptiveSplits ? "Enabled" : "Disabled")}");
            }
            
            // F6: Cycle debug visualization mode
            if (Input.IsKeyPressed(Keys.F6))
            {
                Settings.DebugVisualizationMode = (DebugVizMode)(((int)Settings.DebugVisualizationMode + 1) % 11);
                Debug.Log($"[Engine] Debug Viz: {Settings.DebugVisualizationMode}");
            }
            
            // F7: Toggle Hi-Z occlusion culling
            if (Input.IsKeyPressed(Keys.F7))
            {
                Settings.DisableHiZ = !Settings.DisableHiZ;
                Debug.Log($"[Engine] Hi-Z Occlusion {(Settings.DisableHiZ ? "DISABLED" : "ENABLED")}");
            }

            // F8: Toggle wireframe mode
            if (Input.IsKeyPressed(Keys.F8))
            {
                Settings.Wireframe = !Settings.Wireframe;
                Debug.Log($"[Engine] Wireframe {(Settings.Wireframe ? "Enabled" : "Disabled")}");
            }

            // F9: Toggle VSync
            if (Input.IsKeyPressed(Keys.F9))
            {
                Settings.VSync = !Settings.VSync;
                Debug.Log($"[Engine] VSync {(Settings.VSync ? "Enabled" : "Disabled")}");
            }
            
            // F10: Toggle Frustum Freeze - freezes culling frustum for debug visualization
            if (Input.IsKeyPressed(Keys.F10))
            {
                Settings.FreezeFrustum = !Settings.FreezeFrustum;
                if (Settings.FreezeFrustum && Camera.Main != null)
                {
                    Settings.FrozenViewProjection = Camera.Main.ViewProjection;
                    Debug.Log("[Engine] Frustum FROZEN - walk around to see culled objects");
                }
                else
                {
                    Debug.Log("[Engine] Frustum UNFROZEN - culling follows camera");
                }
            }
        }

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern IntPtr LoadLibraryW([MarshalAs(UnmanagedType.LPWStr)] string lpFileName);

        /// <summary>
        /// Load WinPixGpuCapturer.dll so PIX can attach to the running process.
        /// Must be called before any D3D12 API calls.
        /// </summary>
        private static void LoadPixGpuCapturer()
        {
            return;

#if DEBUG
            // Find latest PIX install
            var pixDir = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles),
                "Microsoft PIX");
            
            if (!Directory.Exists(pixDir)) return;
            
            // PIX installs into versioned subdirectories (e.g. "2401.08.002")
            var latest = Directory.GetDirectories(pixDir)
                .OrderByDescending(d => d)
                .FirstOrDefault();
            
            if (latest == null) return;
            
            var dllPath = Path.Combine(latest, "WinPixGpuCapturer.dll");
            if (!File.Exists(dllPath)) return;
            
            var handle = LoadLibraryW(dllPath);
            if (handle != IntPtr.Zero)
                Debug.Log("[Engine]", $"PIX GPU Capturer loaded from {dllPath}");
            else
                Debug.LogWarning("[Engine]", $"Failed to load PIX GPU Capturer: {Marshal.GetLastWin32Error()}");
#endif
        }

        /// <summary>The end of the process: what must be closed (audio, GPU, streaming), not every object released.</summary>
        public static void Shutdown()
        {
            _isRunning = false;

            // A client says goodbye (the server sees it leave at once, not after a timeout); a server tells its players
            Freefall.Net.Net.Stop();

            // Silent at once: the window is gone by now, and the teardown below takes seconds (music played on through it)
            AudioDevice?.StopEngine();
            // The streams' threads read their voices until disposed: closed before anything they play on is released
            Audio.AudioStream.CloseAll();

            var watch = System.Diagnostics.Stopwatch.StartNew();
            var parts = new List<string>();
            void Done(string part)
            {
                parts.Add($"{part} {watch.Elapsed.TotalMilliseconds:0} ms");
                watch.Restart();
            }

            // PhysX is not released: the process ends right after Shutdown (editor and player), and PhysX.Net releases
            // a scene object by object, 26 s for Eldermoor's colliders (2026-10-21), while the game's window was gone
            NavMeshWorld.Shutdown();
            Done("navmesh");

            // Restore timer resolution
            Kernel32.timeEndPeriod(1);

            TransformBuffer.Instance?.Dispose();

            StreamingManager.Instance?.Dispose();
            Done("streaming");

            // Dispose all registered render views
            for (int i = RenderView.All.Count - 1; i >= 0; i--)
                RenderView.All[i].Dispose();
            Done("views");

            Assets?.Dispose();
            Done("assets");
            _worldVoice?.Dispose();
            _masteringVoice?.Dispose();
            AudioDevice?.Dispose();
            Done("audio");
            Device?.Dispose();
            Done("device");
            Debug.LogAlways($"[Engine] Shut down: {string.Join(", ", parts)}");
        }
    }

    public enum DebugVizMode
    {
        Off = 0,
        CascadeColors = 1,
        ShadowFactor = 2,
        ContactShadow = 3,
        LinearDepth = 4,
        DecoControlMap = 5,
        HeightMap = 6,
        RCDebug = 7,
        SkyVisibility = 8,          // light_directional_cs: the sky's share a surface sees past terrain and meshes
        MeshSkyVisibility = 9,      // the meshes' part of it alone (SkyCapture)
        Motion = 10,                // motion_cs CSMotionView: where each pixel came from (hue = direction, brightness = up to 16 px)
        Reactive = 11,              // oit_reactive_cs CSReactiveView: how far the temporal upscaler distrusts its history (red)
        MeshBlend = 12,             // mesh_blend_cs: the mesh blending's weight painted red into the albedo (full red at a seam)
        Distortion = 13             // distortion_cs CSView: where the picture is bent (hue = direction, full at 8 px)
    }

    /// <summary>EngineSettings.Upscaler: the temporal upscaler (UPSCALING_PLAN.md)</summary>
    public enum UpscalerKind
    {
        Off = 0,        // RenderScale and the plain spatial upscale
        FSR = 1,        // AMD FSR through the FidelityFX API (Graphics/Upscaling/Fsr.cs), any DX12 GPU
        DLSS = 2,       // NVIDIA DLSS through NGX and the engine's shim (Graphics/Upscaling/Dlss.cs), GeForce RTX
        Auto = 3,       // DLSS where it runs, else FSR
    }

    /// <summary>EngineSettings.UpscaleMode: the temporal upscaler's render size, as FSR and DLSS name them</summary>
    public enum UpscaleQuality
    {
        NativeAA = 0,           // 1:1, anti-aliasing only
        Quality = 1,            // 1 / 1.5 each way
        Balanced = 2,           // 1 / 1.7
        Performance = 3,        // 1 / 2
        UltraPerformance = 4,   // 1 / 3
    }

    /// <summary>EngineSettings.ShadowReceiverCulling</summary>
    public enum ShadowReceiverCulling
    {
        Off = 0,
        Count = 1,      // receiver pass + counts only
        On = 2,         // entries that shade no receiver are left out of the cascades
    }

    /// <summary>EngineSettings.Transparency: how glass, particles, trails and vfx are put together (OrderIndependentTransparency)</summary>
    public enum TransparencyMode
    {
        Sorted = 0,             // each kind drawn in its pass, sorted within its own batch only (the default until 2026-10-28)
        WeightedBlended = 1,    // one accumulation after the water, weighed by depth (McGuire & Bavoil 2013)
        Moments = 2,            // the same, weighed by the transmittance in front from a moments pass (Münstermann et al. 2018)
    }

    /// <summary>The game's window as the player gives it to game code (Engine.Window): its options' window mode.</summary>
    public interface IGameWindow
    {
        /// <summary>True: borderless over the whole screen the window is on. False: a window.</summary>
        bool Fullscreen { get; set; }
    }

    public class EngineSettings
    {
        /// <summary>A copy of every setting: the editor keeps one while a game plays, since its options change them.</summary>
        public EngineSettings Copy() => (EngineSettings)MemberwiseClone();

        /// <summary>Every setting back as in <paramref name="from"/>.</summary>
        public void Set(EngineSettings from)
        {
            foreach (var property in typeof(EngineSettings).GetProperties(System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.Instance))
                if (property.CanRead && property.CanWrite) property.SetValue(this, property.GetValue(from));
        }

        /// <summary>
        /// The settings as they are, for code that changes them for its own work and puts them back with
        /// <see cref="Restore"/> (a game played in the editor, whose options set them; a map bake that draws without
        /// shadows and fog). Until then they are held (<see cref="ProjectSettings.Held"/>), and nothing writes them
        /// into the project's file or the editor's preferences as if they were the user's.
        /// </summary>
        public EngineSettings Borrow()
        {
            _borrowed++;
            return Copy();
        }

        /// <summary>Every setting back as <see cref="Borrow"/> gave it.</summary>
        public void Restore(EngineSettings before)
        {
            if (before != null) Set(before);
            if (_borrowed > 0) _borrowed--;
        }

        // Whether code holds the settings changed for its own work (Borrow): ProjectSettings.Held for everyone else
        internal bool Borrowed => _borrowed > 0;
        private int _borrowed;

        // The engine's own settings (Engine.Settings), not a copy: only its changes remake render targets and far forms
        private bool Live => ReferenceEquals(this, Engine.Settings);

        // Whose a setting is: the project's unless it is marked [LocalSetting]. The project's are kept in its
        // ProjectSettings.json and go into every build (ProjectSettings), so a new setting that shapes the picture or
        // the world needs no mark. [LocalSetting] is for debug switches and overrides, and for what a game's options
        // set per player (sync, upscaler, the quality level's switches): the editor keeps those in its preferences
        // and a build starts them at the defaults written here.
        //
        // The Settings panel lists these in the order they are declared here, and [Category] works as a header: it opens a
        // group that runs on until the next [Category]. So a new setting goes inside its group, never after the last one
        // (2026-12-01: water, rain and snow settings added at the end of a group had landed under Ambient Occlusion), and
        // every setting carries a Description, which is the panel's tooltip.

        [Category("Display")]
        [System.ComponentModel.Description("Waits for the screen's refresh before showing each frame: no tearing, and the frame rate is held to the refresh rate. Debug key F9.")]
        [LocalSetting]
        public bool VSync { get; set; } = true;

        /// <summary>
        /// The share of the view's width and height the scene is drawn at (UPSCALING_PLAN.md): the G-buffer, the
        /// lights, the composition and the forward passes run at that size, and the picture is scaled up to the view
        /// before the bloom and the tonemapper. 1 = the view's own size, as before. A change remakes every view's
        /// targets at the next resize point (RenderView.ResizePipelines).
        /// </summary>
        [ValueRange(0.25f, 1.0f)]
        [System.ComponentModel.Description("Share of the view's width and height the scene is drawn at before it is scaled up to the view (1 = full size; 0.5 = a quarter of the pixels). Used while Upscaler is Off.")]
        [LocalSetting]
        public float RenderScale
        {
            get => _renderScale;
            set
            {
                float scale = float.IsFinite(value) ? Math.Clamp(value, 0.25f, 1f) : 1f;
                if (scale == _renderScale) return;
                _renderScale = scale;
                if (Live) Graphics.RenderView.ResizePipelines();
            }
        }
        private float _renderScale = 1f;

        [Category("Anti-Aliasing & Upscaling")]
        [System.ComponentModel.Description("Smooths jagged edges in the finished picture (SMAA 1x). Not used while a temporal upscaler runs: FSR and DLSS anti-alias by themselves.")]
        [LocalSetting]
        public bool EnableSMAA { get; set; } = false;

        /// <summary>
        /// The temporal upscaler (UPSCALING_PLAN.md): Off = RenderScale and the plain upscale, SMAA as set; FSR = AMD's
        /// FSR (FSR 4 on Radeon RX 9000, FSR 3.1 on any other GPU); DLSS = NVIDIA's (GeForce RTX); Auto = DLSS where it
        /// runs, else FSR. Each draws at <see cref="UpscaleMode"/>'s size with the camera jittered, its own
        /// anti-aliasing in SMAA's place. One whose DLLs or GPU are missing falls back to the other (DLSS to FSR), or Off.
        /// </summary>
        [System.ComponentModel.Description("Temporal upscaler: Off uses Render Scale and a plain upscale; FSR (AMD, any GPU) and DLSS (NVIDIA RTX) draw at the Upscale Mode's size and rebuild the picture over frames, anti-aliasing included; Auto takes DLSS where it runs, else FSR.")]
        [LocalSetting]
        public UpscalerKind Upscaler
        {
            get => _upscaler;
            set
            {
                if (value == _upscaler) return;
                _upscaler = value;
                if (Live) Graphics.RenderView.ResizePipelines();
            }
        }
        private UpscalerKind _upscaler = UpscalerKind.Off;

        /// <summary>
        /// The temporal upscaler's render size: Native AA draws at the view's size (anti-aliasing only), Quality at
        /// 1/1.5 of it each way, Balanced 1/1.7, Performance 1/2, Ultra Performance 1/3.
        /// </summary>
        [System.ComponentModel.Description("Size the temporal upscaler draws at: Native AA = the view's size (anti-aliasing only), Quality 67 %, Balanced 59 %, Performance 50 %, Ultra Performance 33 % each way.")]
        [LocalSetting]
        public UpscaleQuality UpscaleMode
        {
            get => _upscaleMode;
            set
            {
                if (value == _upscaleMode) return;
                _upscaleMode = value;
                if (Live) Graphics.RenderView.ResizePipelines();
            }
        }
        private UpscaleQuality _upscaleMode = UpscaleQuality.Quality;

        /// <summary>FSR's own sharpening of its picture, 0 none to 1 the most. DLSS has none (NVIDIA took it out in 2.5.1).</summary>
        [ValueRange(0f, 1f)]
        [System.ComponentModel.Description("Sharpening FSR adds to its picture: 0 = none, 1 = the most. DLSS has no sharpening.")]
        [LocalSetting]
        public float UpscaleSharpness { get; set; } = 0f;

        /// <summary>
        /// Gives the temporal upscaler the reactive mask the OIT pass writes (OrderIndependentTransparency.ReactiveMask):
        /// FSR's reactive mask, DLSS's bias-current-colour mask. Off only to compare.
        /// </summary>
        [System.ComponentModel.Description("Tells FSR and DLSS where particles, trails and vfx are, so they trust this frame there instead of smearing them from the last. Needs Transparency Moments or Weighted Blended. Off only to compare.")]
        public bool UpscaleReactiveMask { get; set; } = true;

        /// <summary>
        /// The camera moved by a sub-pixel amount each frame (DeferredRenderer.JitterPixels) without a temporal upscaler,
        /// for checking that the motion vectors leave it out (DebugVizMode.Motion stays grey with a still camera): on its
        /// own the picture shakes. The temporal upscaler (<see cref="Upscaler"/>) jitters whatever this says.
        /// </summary>
        [System.ComponentModel.Description("Moves the camera by under a pixel each frame without an upscaler, for testing the motion vectors (the picture shakes). The temporal upscaler (Upscaler) jitters by itself.")]
        [LocalSetting]
        public bool CameraJitter { get; set; } = false;

        /// <summary>
        /// Global LOD distance scale. Default 1.0. Linear: 2.0 doubles every LOD and cull distance.
        /// Higher = LODs stay high-detail longer (quality). Lower = transition sooner (performance).
        /// Multiplied with per-mesh Mesh.LODBias.
        /// </summary>
        [Category("LOD & Impostors")]
        [ValueRange(0.1f, 20.0f)]
        [System.ComponentModel.Description("Scales every mesh's LOD and cull distances: 2 keeps each LOD out to twice the distance (more detail, more triangles), 0.5 switches at half of it. Multiplied with each mesh's own LOD Bias.")]
        [LocalSetting]
        public float LODScale { get; set; } = 1.0f;

        /// <summary>
        /// Seconds an instance takes to crossfade from one LOD to the next (dithered, for effects that declare LodFade:
        /// InstanceBatch, lod_fade.hlsli). 0 = switch at once.
        /// </summary>
        [ValueRange(0f, 2f)]
        [System.ComponentModel.Description("Seconds a mesh takes to crossfade (dithered) from one LOD to the next. 0 = switch at once.")]
        public float LodFadeTime { get; set; } = 0.4f;

        /// <summary>
        /// Where an impostor takes its mesh's place (Graphics.Impostors, Impostor.SharpTerm): from the distance at which
        /// a texel of its picture covers this many pixels of the view. The mesh's LODs that would start further out are
        /// never drawn. Lower = the mesh stays longer (more of its LODs in use, more triangles); higher = the impostor
        /// takes over nearer and shows softer there. A change makes every world cell owner's rings and far forms again.
        /// </summary>
        [ValueRange(0.25f, 6.0f)]
        [System.ComponentModel.Description("Pixels a texel of an impostor's picture may cover: from the distance where it does, the impostor is drawn in place of the mesh and the mesh's coarser LODs are never used. Lower keeps the mesh longer; higher hands over nearer and softer.")]
        public float ImpostorTexelPixels
        {
            get => _impostorTexelPixels;
            set
            {
                float pixels = float.IsFinite(value) ? Math.Clamp(value, 0.25f, 6f) : 1.5f;
                if (pixels == _impostorTexelPixels) return;
                _impostorTexelPixels = pixels;
                if (Live) Graphics.Impostors.TermsChanged(rings: true);
            }
        }
        private float _impostorTexelPixels = 1.5f;

        /// <summary>
        /// An impostor that is turned freely (a rock) is drawn on the sides of its own bounding box that face the
        /// viewer, with the box's depth as the nearest its surface can be: the GPU drops the pixels behind the terrain
        /// and nearer rock before they are shaded, and the rest are far fewer than a quad as wide as its bounding
        /// sphere has (Graphics.FarForest, gbuffer_impostor.fx FarForestBox). Off: on that quad, every pixel of it
        /// shaded, as before 2026-11-30; the same picture, kept for comparing the two.
        /// </summary>
        [System.ComponentModel.Description("Rock impostors are drawn on the viewer's side of their bounding box, so pixels behind the terrain or beside the rock are never shaded. Off draws each on one quad round its bounding sphere: the same picture at several times the GPU time on a dressed mountain.")]
        public bool ImpostorBoxes
        {
            get => _impostorBoxes;
            set
            {
                if (value == _impostorBoxes) return;
                _impostorBoxes = value;
                if (Live) World.WorldCells.Forest.DescribeAgain();
            }
        }
        private bool _impostorBoxes = true;

        /// <summary>
        /// Batches whose effect has DepthPrepass and Shade passes (gbuffer_foliage) write their depth before every
        /// opaque batch, alpha test only, and then shade with an Equal depth test: one G-buffer shader run per pixel
        /// instead of one per leaf layer.
        /// </summary>
        [Category("Culling & Draws")]
        [System.ComponentModel.Description("Foliage writes its depth before the opaque pass and is then shaded only where it is in front, so each pixel is shaded once instead of once per overlapping leaf layer.")]
        public bool DepthPrepass { get; set; } = true;

        /// <summary>
        /// Mesh batches of effects whose vertex shaders read IndexedDraw (Effect.DrawsIndexed) draw through the input
        /// assembler with the mesh's index buffer (GraphicsDevice.IndexedCommandSignature): a vertex shared by several
        /// triangles is shaded once instead of once per corner. Camera, sun cascades, point light faces, sky captures and
        /// the cover map; in the camera's draws a part with a mirrored instance in view stays pulled. Off = every draw
        /// pulls its indices in the vertex shader (the bindless DrawInstanced path). Since 2026-10-23.
        /// </summary>
        [System.ComponentModel.Description("Meshes draw through their index buffer, so a vertex shared by several triangles is shaded once instead of once per corner. Off fetches every corner's vertex in the shader, for comparing.")]
        public bool IndexedDraws { get; set; } = true;

        /// <summary>GPU doesn't order instances within a draw call, so the depth sort has no visual effect: off by default.</summary>
        [System.ComponentModel.Description("Skips sorting each batch's instances by depth. The GPU does not keep that order within a draw call anyway, so the sort only costs time.")]
        public bool DisableDepthSort { get; set; } = true;

        [System.ComponentModel.Description("Turns off occlusion culling against the depth pyramid (Hi-Z): everything in the view is drawn, even what is hidden behind something nearer. For comparing. Debug key F7.")]
        [LocalSetting]
        public bool DisableHiZ { get; set; } = false;

        /// <summary>
        /// Culling stays at the camera's view of the moment it was frozen (FrozenViewProjection), so flying round shows
        /// what was culled. Turned on from the Settings panel it takes the view then, as debug key F10 does.
        /// </summary>
        [System.ComponentModel.Description("Freezes culling at the camera's current view: fly round to see what was culled and what was drawn. Debug key F10.")]
        [LocalSetting]
        public bool FreezeFrustum
        {
            get => _freezeFrustum;
            set
            {
                if (Live && value && !_freezeFrustum && Camera.Main != null) FrozenViewProjection = Camera.Main.ViewProjection;
                _freezeFrustum = value;
            }
        }
        private bool _freezeFrustum;

        [Category("Shadows")]
        [System.ComponentModel.Description("Shadow maps: the sun's and moon's cascades and the point lights' shadows. Off: none of them (screen-space contact shadows aside).")]
        public bool EnableShadows { get; set; } = true;

        /// <summary>
        /// The sun's cascades (at most DirectionalLight.MaxCascades, the slices of the shadow array). Six since
        /// 2026-10-18: with SDSM reaching the farthest shadowed receiver, four left the trees 100-500 m out in a
        /// cascade with 1.5 m texels; the receiver culling keeps the extra cascades cheap.
        /// </summary>
        [ValueRange(1, 6)]
        [System.ComponentModel.Description("Cascades the sun's shadow is split into (1-6): more keep distant shadows sharper, each one drawing its casters again.")]
        [LocalSetting]
        public int ShadowCascadeCount { get; set; } = 6;

        /// <summary>
        /// The farthest the sun's cascades ever reach. SDSM analyses the depth only up to the farthest receiver a
        /// visible caster can shade (its shadow's length at this sun height), at least 128 m; this only caps that
        /// (and with it what the last cascade draws). It was a 300 m cut until 2026-10-18, because pixels past the
        /// shadows pushed the percentile splits out.
        /// </summary>
        [ValueRange(100f, 4000f)]
        [System.ComponentModel.Description("The farthest the sun's shadows ever reach, in metres. The cascades reach only as far as a visible caster's shadow can fall on screen; this caps it.")]
        public float MaxShadowDistance { get; set; } = 2000f;

        [System.ComponentModel.Description("Places the cascades' splits by the depths actually on screen (SDSM), so the near cascades hold only what is near; off spreads them evenly. Debug key F5.")]
        public bool UseAdaptiveSplits { get; set; } = true;

        /// <summary>
        /// Cascades after the first leave out casters whose bounding sphere spans fewer of that cascade's
        /// shadow-map texels than this (diameter): far out a small thing darkens a texel or two, which
        /// screen-space shadows already give it. 0 = every caster in every cascade.
        /// </summary>
        [ValueRange(0f, 16f)]
        [System.ComponentModel.Description("Cascades after the first leave out casters fewer than this many of their texels across: far out a small thing would darken a texel or two, which the contact shadows already give it. 0 = every caster in every cascade.")]
        public float ShadowMinCasterTexels { get; set; } = 4f;

        /// <summary>
        /// Each sun cascade draws a caster at the detail the camera would draw it at from the distance where one screen
        /// pixel spans one of the cascade's texels, never finer than the camera's LOD and never culled
        /// (cull_instances.hlsl CascadeLodSteps). Off = every cascade draws the camera's LOD. Since 2026-10-23.
        /// </summary>
        [System.ComponentModel.Description("Each cascade draws its casters at the LOD the camera would use where a screen pixel is as large as the cascade's texel (never finer than the camera's): coarser meshes in the far cascades. Off = every cascade draws the camera's LOD.")]
        public bool ShadowLodPerCascade { get; set; } = false;

        /// <summary>
        /// Receiver-mask caster culling (ShadowReceivers): a cascade entry whose caster lies deeper than every
        /// visible receiver under its footprint darkens nothing on screen. On = such entries are left out of the
        /// cascades; Count = the receiver pass only counts them (engine_stats: sunShadowReceivers).
        /// </summary>
        [System.ComponentModel.Description("Leaves out of each cascade the casters whose shadow falls on nothing visible (they lie deeper than everything on screen under them). Count only counts them for engine_stats; Off draws them all.")]
        public ShadowReceiverCulling ShadowReceiverCulling { get; set; } = ShadowReceiverCulling.On;

        /// <summary>
        /// Per batch, how many sun cascades each caster is drawn into and the triangles per cascade (engine_stats:
        /// sunShadowReceivers.casters). Needs ShadowReceiverCulling Count or On; counting costs a little, so off by default.
        /// </summary>
        [System.ComponentModel.Description("Counts per batch how many cascades each caster is drawn into and the triangles per cascade, for engine_stats (sunShadowReceivers.casters). Needs Shadow Receiver Culling Count or On; costs a little.")]
        [LocalSetting]
        public bool ShadowCasterStats { get; set; } = false;

        /// <summary>
        /// Point lights that get a shadow each frame, at night: every point light in view whose sphere is at least
        /// 32 px in radius on screen competes, ranked on the GPU by brightness times the screen share of its sphere,
        /// lower when its centre is hidden (LocalShadows). Fewer when the atlas is full. 0 = none.
        /// </summary>
        [Category("Point Light Shadows")]
        [ValueRange(0, 32)]
        [System.ComponentModel.Description("Point lights that cast a shadow at once. Each frame the brightest and largest on screen are picked on the GPU (lights under 32 px in radius never compete); fewer when the shadow atlas is full. 0 = none.")]
        [LocalSetting]
        public int MaxShadowedPointLights { get; set; } = 12;

        /// <summary>Contact shadows traced through the depth buffer toward the light (Bend Studio's technique).</summary>
        [Category("Screen-Space Shadows")]
        [System.ComponentModel.Description("Fine contact shadows traced along the screen's depth toward the sun: grass, stones and creases that the shadow maps are too coarse for.")]
        public bool EnableScreenSpaceShadows { get; set; } = true;

        /// <summary>
        /// Point lights that also get screen-space shadows: the highest ranked of the shadowed ones, each traced
        /// within its sphere's rectangle on screen. They carry what the atlas cannot resolve, grass blades and
        /// flowers. 0 = only the sun has them.
        /// </summary>
        [ValueRange(0, 4)]
        [System.ComponentModel.Description("Point lights that also get contact shadows: the highest ranked of the shadowed ones. They give grass blades and flowers the shadows the atlas cannot resolve. 0 = only the sun.")]
        public int ScreenShadowedPointLights { get; set; } = 4;

        [ValueRange(0.001f, 0.2f)]
        [System.ComponentModel.Description("How thick every pixel's surface is taken to be, as a share of its depth: thicker makes thin things cast fuller contact shadows, and more false ones behind edges.")]
        public float SSSSurfaceThickness { get; set; } = 0.005f;

        [ValueRange(0.005f, 0.1f)]
        [System.ComponentModel.Description("Depth step (share of depth) beyond which the trace stops blending neighbouring depths and reads the nearest one, so shadows do not smear across the edge between a near and a far surface.")]
        public float SSSBilinearThreshold { get; set; } = 0.02f;

        [ValueRange(1f, 8f)]
        [System.ComponentModel.Description("Hardens the contact shadows: 1 = as traced, higher = darker with sharper edges.")]
        public float SSSShadowContrast { get; set; } = 2.0f;

        /// <summary>Ground-truth ambient occlusion (GTAO), spatial only (no TAA).</summary>
        [Category("Ambient Occlusion")]
        [System.ComponentModel.Description("Ambient occlusion (GTAO): darkens creases, corners and the ground under things in the ambient light.")]
        [LocalSetting]
        public bool EnableGTAO { get; set; } = true;

        [ValueRange(0.1f, 4f)]
        [System.ComponentModel.Description("How far round each pixel occluders are searched for, in metres.")]
        public float GTAORadius { get; set; } = 1.0f;

        [ValueRange(0f, 1f)]
        [System.ComponentModel.Description("How much of the computed occlusion is applied: 0 = none, 1 = all.")]
        public float GTAOIntensity { get; set; } = 1.0f;

        [ValueRange(0.5f, 4f)]
        [System.ComponentModel.Description("Exponent on the visibility: higher makes occluded places darker.")]
        public float GTAOPower { get; set; } = 1.5f;

        [ValueRange(1, 8)]
        [System.ComponentModel.Description("Directions searched round each pixel: more is smoother and costs more.")]
        public int GTAOSlices { get; set; } = 4;

        /// <summary>
        /// Trace and denoise AO at half resolution, then upsample it depth-aware to the screen. At 3 slices it shimmered
        /// in motion; at 8 slices the user found it looks great and stays cheap, so on by default (2026-10-16).
        /// </summary>
        [System.ComponentModel.Description("Traces and denoises the occlusion at half resolution and scales it up by depth: much cheaper; with few slices it can shimmer in motion.")]
        public bool GTAOHalfResolution { get; set; } = true;

        [ValueRange(0f, 1f)]
        [System.ComponentModel.Description("How much the occlusion also darkens direct sun and lamp light: 0 = ambient light only (physically right), 1 = fully.")]
        public float GTAODirectStrength { get; set; } = 0.5f;

        // The sky's ambient light reaches only as much of a surface as sees the sky past the terrain (a cave under a
        // hill gets none: sky_common.fx SkyVisibility). Off: every surface gets the whole sky (before stage 4).
        [Category("Sky Light & Reflections")]
        [System.ComponentModel.Description("The sky's ambient light reaches a surface only as far as it sees the sky past the terrain: a cave under a hill gets none. Off: every surface gets the whole sky.")]
        public bool SkyVisibility { get; set; } = true;

        // With SkyVisibility: the meshes round the camera shade the sky too (walls, roofs, tree crowns; a room is lit
        // only through its door and windows), from depth maps drawn from 16 directions of the sky (SkyCapture).
        // Off: only the terrain shades it.
        [System.ComponentModel.Description("With Sky Visibility: walls, roofs and tree crowns round the camera shade the sky too, from depth maps drawn from 16 directions of the sky, so a room is lit only through its door and windows. Off: only the terrain shades it.")]
        public bool SkyCaptures { get; set; } = true;

        // With SkyCaptures: the least share of the sky's ambient light a place the meshes cover keeps, a stand-in for
        // daylight bouncing in through doors and windows (a room without a lamp was black at noon). Caves under the
        // terrain do not get it.
        [ValueRange(0f, 1f)]
        [System.ComponentModel.Description("With Sky Captures: the least share of the sky's light a covered place keeps, standing in for daylight bounced in through doors and windows (0 = a room without a lamp is black at noon). Caves under the terrain do not get it.")]
        public float SkyCaptureBounce { get; set; } = 0.04f;

        // The ambient light and glass's sky reflections from the sky probe: a cubemap of the sky, the clouds and the lit
        // ground round the camera every frame, its SH9 for the ambient (SkyProbe). Off: the sky above, the ground below,
        // lerped by the normal (stages 1-3).
        [System.ComponentModel.Description("Ambient light and glass reflections from a cubemap of the sky, the clouds and the lit ground, made round the camera every frame. Off: a plain blend of the sky above and the ground below by which way a surface faces.")]
        public bool SkyProbe { get; set; } = true;

        /// <summary>
        /// The sky's light reflected by opaque surfaces (composition_cs.hlsl): the sky probe in the mirror direction at the
        /// surface's roughness, the environment BRDF, the sky visibility and AO. Wet stone and puddles show the sky with it.
        /// </summary>
        [System.ComponentModel.Description("Opaque surfaces reflect the sky by their roughness: wet stone and puddles show the sky. Screen-space reflections need it.")]
        public bool AmbientSpecular { get; set; } = true;

        /// <summary>
        /// Screen-space reflections on surfaces smoother than roughness 0.45 (ssr_cs.hlsl, half resolution): puddles and
        /// soaked flat ground mirror the houses and the lanterns; where a ray finds nothing the sky probe stays. Needs
        /// AmbientSpecular. Lakes and rivers too (water.fx, through WaterReflections' depth pyramid): the banks, the
        /// mountains and the clouds in the water, broken by its ripples.
        /// </summary>
        [System.ComponentModel.Description("Smooth surfaces mirror what is on screen: puddles and soaked ground show the houses and lanterns, lakes and rivers the banks, mountains and clouds; where a ray finds nothing the sky shows. Needs Ambient Specular.")]
        public bool ScreenSpaceReflections { get; set; } = true;

        /// <summary>Sparse 3D radiance cascades for bounced light (RadianceCascades): experimental, off by default.</summary>
        [Category("Global Illumination")]
        [System.ComponentModel.Description("Experimental bounced light from sparse 3D radiance cascades. Its buffers (about 200 MiB a view) are made only while it is on.")]
        public bool EnableRadianceCascades { get; set; } = false;

        [ValueRange(0f, 5f)]
        [System.ComponentModel.Description("Strength of the radiance cascades' bounced light.")]
        public float RCIntensity { get; set; } = 1.0f;

        /// <summary>Screen-space displacement mapping (SSDM, Lobel 2008): materials' height maps displace their surface on screen.</summary>
        [Category("Displacement")]
        [System.ComponentModel.Description("Screen-space displacement: materials with a height map raise their surface on screen (cobbles, bark, rock, puddle hollows) without extra geometry.")]
        public bool EnableSSDM { get; set; } = true;

        [System.ComponentModel.Description("Finds each pixel's displaced source through a mip pyramid, which holds up where offsets are large. Off: one cheaper pass that is less accurate there.")]
        public bool UseSSDMPyramid { get; set; } = true;

        [ValueRange(0f, 30f)]
        [System.ComponentModel.Description("Multiplies every material's displacement height: 0 = flat, 1 = as authored.")]
        public float SSDMHeightScale { get; set; } = 1f;

        /// <summary>
        /// Where a mesh cuts into the ground or another mesh, it takes on the look of what it meets near the seam, by its
        /// material's BlendRadius (Graphics.MeshBlendPass). Materials without one keep their hard cuts.
        /// </summary>
        [Category("Mesh Blending")]
        [System.ComponentModel.Description("Softens where meshes cut into the ground and into each other: near the seam a mesh takes on the look of what it meets, as far as its material's Blend Radius (materials without one keep a hard cut).")]
        public bool MeshBlending { get; set; } = true;

        /// <summary>
        /// A blend's reach from its seam on screen at most (pixels of the render size); up close it narrows past this. At 96
        /// the band was capped on screen from a few metres in, so it grew with the distance until it reached its radius;
        /// at 256 a 0.2-0.3 m radius keeps its width in metres to about a metre from the camera (user, 2026-11-25).
        /// </summary>
        [ValueRange(8, 256)]
        [System.ComponentModel.Description("How far from its seam a blend reaches on screen at most, in pixels: closer than where the radius fills this much of the screen, the band narrows to it.")]
        public int MeshBlendMaxPixels { get; set; } = 256;

        /// <summary>
        /// How glass, particles, trails and vfx are put together (OrderIndependentTransparency, oit.hlsli). Sorted: each
        /// kind in its own pass and order, so the ocean and the glass cover what is in front of them. The other two: all
        /// of them in one accumulation after the water, in any order. Moments by default since 2026-10-28.
        /// </summary>
        [Category("Transparency")]
        [System.ComponentModel.Description("How glass, particles, trails and vfx are combined. Sorted: each kind in its own pass, sorted only within its batch, so one kind can cover another wrongly. Weighted Blended and Moments: all together after the water in any order; Moments weighs each by what lies in front of it and comes closest to true sorting.")]
        public TransparencyMode Transparency { get; set; } = TransparencyMode.Moments;

        /// <summary>A/B: the left half of the screen drawn with TransparencySplitLeft, the right half with Transparency.</summary>
        [System.ComponentModel.Description("Splits the screen to compare: the left half drawn with Transparency Split Left, the right half with Transparency.")]
        [LocalSetting]
        public bool TransparencySplit { get; set; } = false;

        [System.ComponentModel.Description("The transparency mode of the left half of the screen while Transparency Split is on.")]
        [LocalSetting]
        public TransparencyMode TransparencySplitLeft { get; set; } = TransparencyMode.Sorted;

        /// <summary>
        /// What particles, trails and meshes with a Distortion pass bend behind them (ScreenDistortion, distortion.hlsli):
        /// hot air over fires, shock waves. Nothing is spent while no such thing is in view.
        /// </summary>
        [System.ComponentModel.Description("Hot air over fires, shock waves and other things that bend the picture behind them. Costs nothing while none is in view.")]
        public bool ScreenDistortion { get; set; } = true;

        /// <summary>
        /// The picture smeared along what passes the camera while the game holds its shutter open (Graphics.MotionBlur):
        /// speed in the sky. Nothing is spent while it is shut.
        /// </summary>
        [System.ComponentModel.Description("Motion blur where the game asks for it (flying fast close to the ground). Off, speed is never blurred.")]
        public bool MotionBlur { get; set; } = true;

        /// <summary>
        /// What the game lays on the eye itself (Graphics.ScreenLens): water running off it after coming up out of the
        /// water, the picture's rim drawn out by the wind of a very fast flight. Costs nothing while there is neither.
        /// </summary>
        [System.ComponentModel.Description("Water running off the view after coming up out of the water, and the wind of a very fast flight at its rim.")]
        public bool ScreenLens { get; set; } = true;

        /// <summary>Aerial perspective: the atmosphere and its ground fog between camera and scene (Graphics.Atmosphere).</summary>
        [Category("Fog")]
        [System.ComponentModel.Description("Aerial perspective: the atmosphere and its ground fog between the camera and the scene.")]
        public bool Fog { get; set; } = true;

        // With Fog: the air near the camera as a froxel volume lit with the sun's and the moon's shadows (cascades,
        // clouds, terrain) and the sky's light only where the sky is seen: shafts of light through trees and windows,
        // dark air in rooms and caves (Graphics.VolumetricFog). Off: the aerial perspective volume all the way, unshadowed.
        [System.ComponentModel.Description("With Fog: the air near the camera lit through the sun's and moon's shadows, so light falls in shafts through trees and windows and rooms and caves have dark air. Off: the plain aerial perspective all the way, unshadowed.")]
        [LocalSetting]
        public bool VolumetricFog { get; set; } = true;

        // Metres of view depth the volume covers; the aerial perspective volume goes on past it. Longer reaches further
        // with the shafts but makes each of its 64 slices deeper.
        [ValueRange(32f, 512f)]
        [System.ComponentModel.Description("Metres of view depth the lit fog volume covers before the plain aerial perspective takes over: longer carries the shafts further but makes each of its 64 slices deeper and coarser.")]
        public float VolumetricFogRange { get; set; } = 128f;

        // Volumetric clouds (Graphics.Clouds, VOLUMETRIC_CLOUDS_PLAN.md): the cloud field baked round the camera and
        // marched per view; the sky, the probe, the cloud shadows and the air take them. Off: the 2D cloud layer.
        [Category("Clouds")]
        [System.ComponentModel.Description("Volumetric clouds marched per view, which the sky, the sky probe, the cloud shadows and the air all take in. Off: the flat 2D cloud layer.")]
        [LocalSetting]
        public bool VolumetricClouds { get; set; } = true;

        // March every texel of the clouds every frame (captures, A/B) instead of one of each 2×2 block and the history
        [System.ComponentModel.Description("Marches every pixel of the clouds every frame instead of one of each 2x2 block plus last frame's: for captures and comparing, at several times the cost.")]
        [LocalSetting]
        public bool VolumetricCloudsFullRate { get; set; } = false;

        // Camera exposure as EV100: light in physical units (lux, cd/m²) times 1 / (1.2 · 2^EV) is what the
        // tonemapper sees; higher = darker image. Auto: metered from the scene each frame (Graphics.AutoExposure).
        // Off: ExposureEV, which the captures lock (13.36 = Atmosphere.ReferenceEV shows light sources in the
        // engine's older units exactly as before).
        [Category("Exposure")]
        [System.ComponentModel.Description("Meters the exposure each frame from the light where the camera is, nudged by the picture itself. Off: the fixed Exposure EV.")]
        public bool AutoExposure { get; set; } = true;

        [ValueRange(-6f, 20f)]
        [System.ComponentModel.Description("The fixed exposure as EV100 while Auto Exposure is off: higher = darker. 13.36 shows a sunny noon as the engine's look was tuned.")]
        public float ExposureEV { get; set; } = Graphics.Atmosphere.ReferenceEV;

        // EV added to the metering, + = brighter. The metering puts the scene's average at the standard 12.5 % grey
        // (K = 12.5), darker than this engine's look was tuned at: the default brings a sunny noon back to ~EV 13.4.
        [ValueRange(-4f, 6f)]
        [System.ComponentModel.Description("EV added to the auto exposure's metering: + brighter, - darker. The default brings a sunny noon to the engine's tuned look.")]
        public float ExposureCompensation { get; set; } = 1.35f;

        // The exposure follows the light where the camera is (an incident meter there: the sun past the terrain,
        // the meshes and the clouds, the sky the place sees, the lamps near it), so turning round in the same shade
        // keeps the shade as bright. The screen's own metering may move it this many EV either way (softly): a
        // sunlit mountain seen from the shade still darkens the image a little. 8 or more = the screen alone, as
        // before 2026-10-18 (the shade looked dark facing the sunlit slope and like a sunny meadow turned away).
        [ValueRange(0f, 8f)]
        [System.ComponentModel.Description("How many EV the picture's own metering may move the exposure (softly) from what the light at the camera says, so turning round in the same shade keeps it as bright. 8 or more = metered from the screen alone.")]
        public float ExposureScreenRange { get; set; } = 1f;

        // The same toward a darker image, when the frame is brighter than the light at the camera (sunlit land seen from
        // the shade of a tree or a cloud): by ExposureScreenRange alone the sunlit part burnt out, exposed for the shade.
        // The eye adapts to a bright view fast. Never less than ExposureScreenRange. 3 = the user's pick (2026-10-22, from
        // 1/2/3/4 in a tree's deep shade facing a sunny meadow: at 2 the meadow was still bleached).
        [ValueRange(0f, 8f)]
        [System.ComponentModel.Description("The same toward a darker picture, when the view is brighter than the light at the camera (a sunlit meadow seen from shade), so the bright part does not burn out. Never less than Exposure Screen Range.")]
        public float ExposureScreenRangeDarken { get; set; } = 3f;

        // Dim light: below ExposureDimLightEV (the metered EV100 before compensation; a clear noon meters ~14.8, an
        // overcast one ~14) the exposure follows the scene only partly. Of each EV the scene loses there, this share
        // still darkens the image, so dusk reads darker than day and a moonlit night darker than dusk; 0 = the eye
        // adapts fully (dusk as bright as noon until ExposureMinEV, then a sudden fall to black).
        [ValueRange(0f, 1f)]
        [System.ComponentModel.Description("Below Exposure Dim Light EV, the share of each EV of lost light that still darkens the picture, so dusk reads darker than day and night darker than dusk. 0 = the eye adapts fully.")]
        public float ExposureDimLightDarkening { get; set; } = 0.3f;

        [ValueRange(0f, 16f)]
        [System.ComponentModel.Description("Metered EV100 below which the exposure follows the light only partly (Exposure Dim Light Darkening). A clear noon meters about 14.8, an overcast one about 14.")]
        public float ExposureDimLightEV { get; set; } = 12f;

        // A passing cloud's shade: the exposure adapts to the clouds round the camera (their mean over 16 km), and of
        // each EV the camera's own spot is darker than that this share stays in the image (a spot brighter than the
        // mean, in the sun under broken cumulus, adapts fully). 0 = it adapts to every cloud's shadow (the shade as
        // bright as the sun, flat and grey); an even overcast is its own mean and adapts fully whatever this is.
        [ValueRange(0f, 1f)]
        [System.ComponentModel.Description("Under broken cloud, the share of a passing cloud's shade that stays in the picture: the exposure adapts to the clouds' mean round the camera, not to each shadow. 0 = it adapts to every shadow (flat and grey).")]
        public float ExposureCloudShadeKeep { get; set; } = 0.5f;

        // The darkest and brightest the auto exposure goes: how bright a moonless night may get (MinEV) is a choice
        [ValueRange(-8f, 20f)]
        [System.ComponentModel.Description("The lowest EV100 the auto exposure goes to: how far it brightens the picture in the dark. Lower = a moonless night shown brighter.")]
        public float ExposureMinEV { get; set; } = -1f;

        [ValueRange(-8f, 20f)]
        [System.ComponentModel.Description("The highest EV100 the auto exposure goes to: how far it darkens the picture in the brightest light.")]
        public float ExposureMaxEV { get; set; } = 16f;

        // Adaptation rates (1/s, of the remaining EV difference): up = toward a darker image (into the light, fast),
        // down = toward a brighter one (into the dark, slow, as the eye)
        [ValueRange(0.05f, 20f)]
        [System.ComponentModel.Description("How fast the exposure adapts when going into brighter light (darkening the picture), as the share of the remaining difference per second: fast, as the eye.")]
        public float ExposureSpeedUp { get; set; } = 3f;

        [ValueRange(0.05f, 20f)]
        [System.ComponentModel.Description("How fast the exposure adapts when going into the dark (brightening the picture), as the share of the remaining difference per second: slow, as the eye.")]
        public float ExposureSpeedDown { get; set; } = 1f;

        // How far the eye adapts to light sources (emissive materials, flames, embers, VFX glow) in the dark: below
        // EV 13.36 (Atmosphere.ReferenceEV, a sunny noon) their pre-exposure follows the camera's only by 1 - this.
        // 0 = physically (a 40000-nit flame blows out white at night), 1 = they look at night as at noon. 0.8 is the
        // user's pick (2026-10-18): flames and lantern glass a little hotter than with 1. Graphics.Atmosphere.EmissiveExposure.
        [ValueRange(0f, 1f)]
        [System.ComponentModel.Description("How far the eye adapts to light sources (glowing materials, flames, embers, vfx) in the dark: 0 = physically (a flame blows out white at night), 1 = they look at night as at noon.")]
        public float EmissiveAdaptation { get; set; } = 0.8f;

        [Category("Bloom")]
        [System.ComponentModel.Description("A glow spreading round bright light.")]
        [LocalSetting]
        public bool EnableBloom { get; set; } = true;

        [ValueRange(0f, 5f)]
        [System.ComponentModel.Description("Brightness (1 = white in the exposed picture) above which a pixel's light feeds the bloom. 0 = all light.")]
        public float BloomThreshold { get; set; } = 0f;

        [ValueRange(0f, 1f)]
        [System.ComponentModel.Description("How softly the bloom sets in round its threshold: 0 = a hard cut, 1 = a wide ramp.")]
        public float BloomSoftKnee { get; set; } = 0.3f;

        [ValueRange(0f, 2f)]
        [System.ComponentModel.Description("Strength of the bloom: with Bloom Spreads Light the share of each pixel's light spread round it (0-1), otherwise how much glow is added on top.")]
        public float BloomIntensity { get; set; } = 0.3f;

        // true: BloomIntensity (0-1) is the share of each pixel's light above the threshold that is spread
        // out; the image keeps its total brightness. false: the bloom is added on top (mip 0 holds the sum of
        // all mips, so a flat area gains about MipCount × BloomIntensity of its own light).
        [System.ComponentModel.Description("The bloom spreads a share of each pixel's light round it, so the picture keeps its total brightness. Off: the glow is added on top and brightens the picture.")]
        public bool BloomSpreadsLight { get; set; } = true;

        [ValueRange(0.5f, 3f)]
        [System.ComponentModel.Description("How wide the glow spreads: scales the blur at each step of the bloom's mip chain.")]
        public float BloomRadius { get; set; } = 1.0f;

        // The most light one pixel gives the bloom, in the exposed image's units (1 ≈ white): softly capped, L / (1 + L / this).
        // Daylight seen from a dark cave is thousands of times white, and any share of it spread out was a blinding blob
        // round the mouth; capped, a bright opening glows like a lamp. 0 = no cap.
        [ValueRange(0f, 64f)]
        [System.ComponentModel.Description("The most light one pixel gives the bloom (1 = white), softly capped, so daylight seen from a cave glows like a lamp instead of a blinding blob. 0 = no cap.")]
        public float BloomMaxBrightness { get; set; } = 4f;

        /// <summary>
        /// The terrain's quadtree (terrain_quadtree.hlsl): a node splits into four while its height range, projected to
        /// the screen at its nearest point, spans more pixels than this.
        /// </summary>
        [Category("Terrain")]
        [ValueRange(1f, 128f)]
        [System.ComponentModel.Description("Terrain mesh detail: a patch splits into finer ones while its rise and fall spans more than this many pixels on screen. Lower = finer ground near and far, more triangles.")]
        public float PixelErrorThreshold { get; set; } = 128.0f;

        /// <summary>
        /// Metres round the camera in which a terrain's heights are at full detail (level 0 pages); twice and four times
        /// that the next two levels, coarser beyond (TerrainHeightResidency, TERRAIN_PAGES_PLAN.md 5a). 0 = every level 0
        /// page stays in the height pool. 4096 by default since 5c (2026-11-08), when the paint, the decoration control and
        /// the decorations' normals came to pages or the heights round the camera: until then they were baked whole-map
        /// from the pool and would have read coarse heights away from the camera.
        /// </summary>
        [ValueRange(0f, 16384f)]
        [System.ComponentModel.Description("Metres round the camera where the terrain's heights are at full detail; twice and four times that the next two levels, coarser beyond. 0 = every height page stays loaded.")]
        public float TerrainDetailRadius { get; set; } = 4096f;

        /// <summary>Height pages uploaded into the pool in a frame while a terrain streams (TerrainDetailRadius above 0).</summary>
        [ValueRange(1, 256)]
        [System.ComponentModel.Description("Height pages uploaded to the GPU per frame while the heights stream round the camera (Terrain Detail Radius above 0).")]
        public int TerrainPageUploadsPerFrame { get; set; } = 16;

        /// <summary>
        /// Paint pages (the layers' blend weights, 256 texels a side) a side of the window round the camera at every level,
        /// each level's pages twice the last's size (TerrainMapResidency, TERRAIN_PAGES_PLAN.md 5b): the paint is baked
        /// from the stamps as pages arrive. 0 = every level 0 page in the pool, the whole map at full paint as before 5b.
        /// 3 by default since 2026-11-08 (5 before): full paint at least a page past the camera every way (256 m at 1 texel
        /// a metre), which the user found looks the same as 5 on TestWorld (193 → ~105 MB there). Odd numbers: an even one
        /// reaches as far as the odd one below it with more slots, and 1 is only the camera's own page.
        /// </summary>
        [ValueRange(0, 32)]
        [System.ComponentModel.Description("Paint pages (the layers' blend weights, 256 texels each) a side round the camera at every level, coarser further out; use an odd number (3: full detail at least a page past the camera every way). 0 = every page of the whole map at full detail.")]
        public int TerrainPaintPages { get; set; } = 3;

        /// <summary>Paint baked in a frame as pages arrive or change away from the camera's own window, in level 0 pages'
        /// worth: a coarser page samples each texel 16 times, so it costs 16 and is baked over several frames, shown once
        /// whole (TerrainMapResidency). The level 0 pages an edit touches near the camera bake at once. Whole pages a frame
        /// (until 2026-11-08) stalled a flight over TestWorld: four coarse pages were 16-25 ms of GPU in one frame.</summary>
        [ValueRange(1, 64)]
        [System.ComponentModel.Description("Paint baked per frame as pages come into range or after an edit away from the camera, in full-detail pages' worth: a coarser page costs 16 and is spread over several frames. Near pages an edit touches bake at once.")]
        public int TerrainPaintBakesPerFrame { get; set; } = 4;

        /// <summary>GPU milliseconds a frame's paint page bakes may take, by what the slices of the same page and level took
        /// lately (timestamps, TerrainMapResidency.Report); TerrainPaintBakesPerFrame stays the cap in rows. 0 = rows only.
        /// Since 2026-12-04: by rows alone a slice of a coarse page over a river took 13-77 ms in one frame on a TestWorld
        /// flight, as a row's cost depends on what the page holds. It works since the coarse pages' samples have a thread each
        /// (CS_SplatBakePageCoarse): before, a coarse slice lasted as long as one thread's 16 samples whatever its rows
        /// (terrain_system/implementation/paint_pool.md "A time budget does not cut a coarse slice").</summary>
        [ValueRange(0f, 50f)]
        [System.ComponentModel.Description("GPU milliseconds a frame may spend baking paint pages as they come into range, judged by what the last slices took: lower is smoother while flying, higher brings the detail in sooner. 0 = no time limit, only Terrain Paint Bakes Per Frame.")]
        public float TerrainPaintBakeMs { get; set; } = 2f;

        /// <summary>
        /// Decoration control pages (the top 8 decorators per metre, 256 a side) a side of the window round the camera at every
        /// level (TerrainMapResidency, TERRAIN_PAGES_PLAN.md 5c): full detail where plants are spawned, coarser beyond for the
        /// sward's colour on the far ground. 0 = every level 0 page, the whole map as before 5c. 3 by default since
        /// 2026-11-09 (5 before): full detail at least a page past the camera every way (256 m), past the 120-140 m the
        /// plants are drawn to; the far sward and the fields from 500 m looked the same as at 5 (TestWorld 213 -> ~110 MiB).
        /// Odd numbers, as <see cref="TerrainPaintPages"/>.
        /// </summary>
        [ValueRange(0, 32)]
        [System.ComponentModel.Description("Decoration pages (which plants grow where, one texel a metre, 256 each) a side round the camera at every level, coarser further out; use an odd number (3: full detail at least a page past the camera every way, beyond where plants are drawn). 0 = every page of the whole map at full detail.")]
        public int TerrainDecoPages { get; set; } = 3;

        /// <summary>Decoration control baked in a frame as pages arrive or change away from the camera's own window, in level
        /// 0 pages' worth, as <see cref="TerrainPaintBakesPerFrame"/>: a coarser page costs 16 and is spread over frames.</summary>
        [ValueRange(1, 64)]
        [System.ComponentModel.Description("Decoration pages baked per frame as they come into range or after an edit away from the camera, in full-detail pages' worth: a coarser page costs 16 and is spread over several frames.")]
        public int TerrainDecoBakesPerFrame { get; set; } = 4;

        /// <summary>GPU milliseconds a frame's decoration page bakes may take, as <see cref="TerrainPaintBakeMs"/>.</summary>
        [ValueRange(0f, 50f)]
        [System.ComponentModel.Description("GPU milliseconds a frame may spend baking decoration pages as they come into range, judged by what the last slices took: lower is smoother while flying, higher brings plants in sooner. 0 = no time limit, only Terrain Deco Bakes Per Frame.")]
        public float TerrainDecoBakeMs { get; set; } = 1f;

        /// <summary>
        /// Metres round each viewer (Vicinity.Viewers, else the main camera) within which the terrain has collision: a height
        /// field per page, cooked on workers as pages come in range, dropped a quarter further out (TERRAIN_PAGES_PLAN.md 5c).
        /// 0 = every page, as before 5c.
        /// </summary>
        [ValueRange(0f, 16384f)]
        [System.ComponentModel.Description("Metres round each viewer (the player, else the camera) within which the terrain has collision; pages are cooked as they come in range and dropped a quarter further out. 0 = collision everywhere.")]
        public float TerrainCollisionRadius { get; set; } = 1024f;

        /// <summary>
        /// Blades per clump where a terrain decorator variant's distance band draws Blades (grass_blades.fx):
        /// one clump stands in for one card.
        /// </summary>
        [Category("Grass")]
        [ValueRange(1, 28)]
        [System.ComponentModel.Description("Blades per clump where a decorator's distance band draws blades instead of cards: one clump stands in for one card.")]
        public int GrassBladesPerClump { get; set; } = 24;

        /// <summary>
        /// Grass and plants round the camera pushed aside by the bodies that go through them (Graphics.GrassBending): a
        /// character's or an animal's capsule lays them over the way it moves and out from its sides, and they spring
        /// back behind it. Off, the plants take no notice of what walks through them.
        /// </summary>
        [System.ComponentModel.Description("Grass and plants round the camera are pushed aside by characters and animals walking through them and spring back behind.")]
        public bool GrassBending { get; set; } = true;

        /// <summary>
        /// World cells (<see cref="Freefall.World.WorldCells"/>): a generator's cells are entities within this many
        /// metres of a viewer, the "A" of WORLD_CELLS_PLAN.md.
        /// </summary>
        [Category("World Cells")]
        [ValueRange(16f, 2048f)]
        [System.ComponentModel.Description("Metres from a viewer (the player, else the camera) within which the cells of a generator with Cells on are entities, with their colliders and scripts; they go again 15 % further out. Past it they are drawn as instances, without entities.")]
        public float WorldCellsNear { get; set; } = 200f;

        /// <summary>Time a frame for making and dropping cells' entities and instances (at least one a frame).</summary>
        [ValueRange(0.1f, 50f)]
        [System.ComponentModel.Description("Milliseconds a frame for making and dropping the world cells' entities and instances; at least one cell is done each frame whatever it takes.")]
        public float WorldCellsBudgetMs { get; set; } = 2f;

        /// <summary>
        /// Near cells' copies kept for reuse when their cell goes (WorldCells, "Parked copies"): a cell coming near takes
        /// them instead of making new ones, so moving about makes no garbage. ~1 KB each while parked.
        /// </summary>
        [ValueRange(0f, 1000000f)]
        [System.ComponentModel.Description("How many of the world cells' copies are kept, hidden and not drawn, for the next cells that come near, instead of being made again (about 1 KB each). Past it they are destroyed when their cell goes. 0 = none kept.")]
        public int WorldCellsParkedMax { get; set; } = 100000;

        /// <summary>
        /// The area samplers of the PCG generators about to run are worked out side by side on the workers before
        /// their graphs run (PCG.PCGAhead), 64 generators at a time, and the runs of nodes that work ahead
        /// (IWorksAhead: the rock dresser's RockCover) for every generator queued, all at once. Off: each graph does
        /// its own in its run, one generator after another, as before 2026-12-01; the same scene, kept for comparing.
        /// </summary>
        [Category("PCG")]
        [System.ComponentModel.Description("PCG work ahead: the area samplers of the next 64 generators, and the runs of nodes that can work ahead (the rock dresser's tiles) for every generator queued, are worked out together on all cores before their graphs run. Off does each in its own generator's run, one after another, as before; the scene is the same either way.")]
        public bool PcgSamplersAhead { get; set; } = true;

        /// <summary>
        /// A scene load takes each PCG generator's placements from the project's Cache/PCG file when nothing its graph
        /// reads has changed since the load that wrote them (PCG.PCGCache: a key from its own settings and spline, the
        /// assets they reference, its node types' code, the terrain heights and the saved entities round its area, and
        /// the keys of the generators it reads), and writes the file again after every load. Off: every generator runs,
        /// nothing is read or written.
        /// </summary>
        [Category("PCG")]
        [System.ComponentModel.Description("Scene loads take each PCG generator's placements from the project's cache when nothing its graph reads has changed since (its settings, spline, graph and assets, its nodes' code, the terrain heights and saved entities round it, the generators it reads), and run only the rest. Off runs every generator and leaves the cache alone.")]
        [LocalSetting]
        public bool PcgCache { get; set; } = true;

        /// <summary>
        /// A scene load walks what its scene references on a worker, as the publish scan does, and the meshes and animation
        /// clips it reaches are read and unpacked on all cores while the main thread reads the scene (Assets.AssetPrefetch);
        /// their loads then only make their GPU buffers. Off: each load reads its own file on the main thread, as before.
        /// </summary>
        [Category("Loading")]
        [System.ComponentModel.Description("Scene loads read and unpack the meshes and animation clips their scene references on all cores ahead of the main thread, which then only makes their GPU buffers. Off reads each one on the main thread when it is loaded, as before.")]
        public bool AssetPrefetch { get; set; } = true;

        /// <summary>
        /// Characters are posed less often the smaller they are on screen and when out of view, and not at all
        /// once too small to be drawn (AnimatorSystem). Off = every character every frame.
        /// </summary>
        [Category("Animation")]
        [System.ComponentModel.Description("Characters are posed less often the smaller they are on screen and when out of view, and not at all once too small to be drawn. Off = every character every frame.")]
        public bool PoseBySize { get; set; } = true;

        // How coarse the cloths' particles are (ClothSystem, ClothMesh.Level): 0 = every cloth all its particles;
        // 1 and 2 = every cloth forced to about a quarter and a sixteenth of them, to judge that level up close;
        // 3 = by its size on screen. 0 until levels 1 and 2 hold up close (they mangled the flags, 2026-11-19).
        [Category("Cloth")]
        [ValueRange(0, 3)]
        [System.ComponentModel.Description("How coarse the cloth simulation is: 0 = every cloth with all its particles; 1 and 2 = every cloth forced to about a quarter and a sixteenth of them, to judge that level up close; 3 = each by its size on screen.")]
        public int ClothParticleLevel { get; set; } = 0;

        /// <summary>
        /// Ripples round the camera on lakes, rivers and the sea (Graphics.WaterRipples): what moves in the water stirs them
        /// (swimmers, waders), into rings and wakes. Off, the water takes no notice of what goes through it.
        /// </summary>
        [Category("Water")]
        [System.ComponentModel.Description("Ripples on lakes, rivers and the sea round the camera: swimmers and waders leave rings and wakes.")]
        public bool WaterRipples { get; set; } = true;

        /// <summary>
        /// The camera in the water (Graphics.Underwater, underwater_cs.hlsl): what it sees fades into the water's own
        /// light with the distance, things down there take less light the deeper they lie, and a waterline runs across the
        /// picture where the eye is half in. Off, the water is only seen from above.
        /// </summary>
        [System.ComponentModel.Description("The camera under water: the view fades into the water's colour with distance, light dims with depth and a waterline shows when the eye is half in. Off: the water is only seen from above.")]
        public bool Underwater { get; set; } = true;

        /// <summary>The sunlight's play on what lies under the water, seen from in it: 0 = none, 1 = as bright as the sun's share there.</summary>
        [ValueRange(0f, 2f)]
        [System.ComponentModel.Description("Caustics under water: how strongly the sunlight focused by the waves plays over things below the surface (0 = none).")]
        public float UnderwaterCaustics { get; set; } = 0.8f;

        /// <summary>Under water, the sunlight's shafts from the surface down through the water (underwater_cs.hlsl): 0 = none.</summary>
        [ValueRange(0f, 2f)]
        [System.ComponentModel.Description("Light shafts under water: how strongly the sunlight shows in the water itself, in shafts from the rippled surface (0 = none).")]
        public float UnderwaterShafts { get; set; } = 1f;

        /// <summary>
        /// Under water, the specks that float in it (underwater_cs.hlsl CSMotes): drawn by the underwater pass from a grid of
        /// cells fixed in the world round the camera, carried by the waves and lit by the light under them. 0 = none.
        /// </summary>
        [ValueRange(0f, 3f)]
        [System.ComponentModel.Description("Specks floating in the water round the eye under water: how many (0 = none). They sway with the waves and glint in the light shafts.")]
        public float UnderwaterMotes { get; set; } = 1f;

        [Category("Ocean")]
        [System.ComponentModel.Description("How long the sea's triangles are on screen, in pixels of a 1024-pixel-high screen (about 0.8 of a render pixel at 1249 high): smaller is finer waves near the eye and costs more. The cost is the sea's pixel shading, which runs more often on small triangles (2 x 2 pixel quads shared by their edges): at TestWorld's ship bench 10 px cost 3.0 ms, 20 px 2.4, 40 px 2.0.")]
        [ValueRange(4f, 64f)]
        public float OceanPixelsPerEdge { get; set; } = 20f;

        [System.ComponentModel.Description("Within this distance of the eye (m) the sea's triangles keep Ocean Pixels Per Edge; beyond it they grow with the distance (twice as long on screen at twice the distance), where the waves' height is a pixel or two and the normal maps carry them. 0 keeps the same size everywhere. Saves little: behind a ship 1.94 ms -> 1.78 at 100 m, 1.68 at 50 (crests softer 60-150 m out); nothing from near the water.")]
        [ValueRange(0f, 2000f)]
        public float OceanFineDistance { get; set; } = 100f;

        [System.ComponentModel.Description("Draws the sea as its old fixed grid, 128 cells a side over the whole ocean (512 m cells in a 65 km sea), instead of the quadtree round the camera: to compare the detail near the eye and the cost.")]
        [LocalSetting]
        public bool OceanUniformGrid { get; set; } = false;

        /// <summary>The ocean draws over all ground below sea level again (A/B of the sea mask).</summary>
        [System.ComponentModel.Description("The sea draws over all ground below sea level, lake beds and caves included, instead of only where the open sea can flow in: for comparing.")]
        [LocalSetting]
        public bool DisableSeaMask { get; set; } = false;

        [System.ComponentModel.Description("The sea ignores the rivers that meet it: it is not cut at their mouths, keeps its waves and its own look there, and (from the next flood of the sea mask) runs up their beds again. For comparing.")]
        [LocalSetting]
        public bool DisableRiverMouths { get; set; } = false;

        /// <summary>The ocean's bands are sampled unwarped at the coast again (A/B of ShoreWarp).</summary>
        [System.ComponentModel.Description("The sea's waves are no longer bent to follow the coast: they run on unwarped into the shore. For comparing.")]
        [LocalSetting]
        public bool DisableShoreWarp { get; set; } = false;

        [System.ComponentModel.Description("The surf reads only the whole terrain's coarse warp (16 m cells on a 16 km terrain), not the pages round the camera at the terrain's own detail: for comparing the two.")]
        [LocalSetting]
        public bool DisableSurfPages { get; set; } = false;

        /// <summary>No breaking lips (ocean_lip.fx, OceanRenderer): A/B and cost.</summary>
        [System.ComponentModel.Description("No breaking lips on the surf: for comparing the look and the cost.")]
        [LocalSetting]
        public bool DisableSurfLip { get; set; } = false;

        [Category("Ships")]
        [System.ComponentModel.Description("Ships raise no waves in the sea round the camera (the wake simulation): to compare with and without, or to save its cost.")]
        [LocalSetting]
        public bool DisableShipWaves { get; set; } = false;

        [System.ComponentModel.Description("How hard a hull presses the sea in the ships' wave simulation: the dent it would sink under itself at rest, per metre of its depth. The wake's height goes with it.")]
        public float ShipWavePush { get; set; } = 0.4f;

        [System.ComponentModel.Description("Damping of the ships' waves by their wave number squared (m²/s): higher, the short waves die sooner and the wake is smoother.")]
        public float ShipWaveViscosity { get; set; } = 0.02f;

        [System.ComponentModel.Description("Paints the ships' simulated waves over the sea, crests red and troughs blue (full at ±0.3 m), to see the simulation through the sea's own chop.")]
        [LocalSetting]
        public bool ShowShipWaves { get; set; } = false;

        [System.ComponentModel.Description("The sea keeps its full chop in a ship's track: no calm is left behind a moving hull's stern (the sea's short waves turned down there, the ships' white water fading within a second). To compare with and without.")]
        [LocalSetting]
        public bool DisableWakeCalm { get; set; } = false;

        /// <summary>
        /// Ignore the environment's wind and sway vegetation in OverrideWindStrength / OverrideWindDirection
        /// instead (Graphics.Wind), for tuning the wind animation without switching presets.
        /// </summary>
        [Category("Wind")]
        [System.ComponentModel.Description("Ignores the weather's wind and blows at Override Wind Strength and Direction instead, for tuning the wind's look without changing the weather.")]
        [LocalSetting]
        public bool OverrideWind { get; set; } = false;

        /// <summary>Wind speed (m/s) while OverrideWind is on.</summary>
        [ValueRange(0f, 25f)]
        [System.ComponentModel.Description("Wind speed in m/s while Override Wind is on.")]
        [LocalSetting]
        public float OverrideWindStrength { get; set; } = 6f;

        /// <summary>Direction the wind blows towards (degrees, as EnvironmentPreset) while OverrideWind is on.</summary>
        [ValueRange(0f, 360f)]
        [System.ComponentModel.Description("Direction the wind blows towards, in degrees, while Override Wind is on.")]
        [LocalSetting]
        public float OverrideWindDirection { get; set; } = 45f;

        /// <summary>
        /// The falling rain and snow past the near particles (precipitation_layers_cs.hlsl): layers of streaks and flakes
        /// from 10 to 70 m, cut by the scene's depth and kept off covered places, so the fall has depth, not specks round
        /// the camera alone.
        /// </summary>
        [Category("Rain & Snow")]
        [System.ComponentModel.Description("Rain and snow further out, 10 to 70 m from the camera, as layers of streaks and flakes cut by the scene and kept off covered places, so the fall has depth.")]
        public bool PrecipitationLayers { get; set; } = true;

        /// <summary>
        /// The rain as a field (Graphics.RainField): a lattice of drops fixed in the world that the camera moves through,
        /// in boxes round it, with the splashes and the rings on the water where those drops strike. Off: the rain
        /// emitters an EnvironmentController drives and the far layers' rain, as before 2026-11-28.
        /// </summary>
        [System.ComponentModel.Description("Rain as a field of drops fixed in the world round the camera, with splashes and rings where they strike. Off: the scene's rain emitters and the far layers.")]
        public bool RainField { get; set; } = true;

        /// <summary>The rain field's boxes round the camera, each three times the one inside it (1-4).</summary>
        [ValueRange(1, 4)]
        [System.ComponentModel.Description("Rain field: boxes of drops round the camera, each three times the size of the one inside it and holding as many drops (1-4).")]
        public int RainFieldCascades { get; set; } = 3;

        /// <summary>Drops in each of the rain field's boxes in the heaviest rain.</summary>
        [System.ComponentModel.Description("Rain field: drops in each box in the heaviest rain.")]
        public int RainFieldDrops { get; set; } = 49152;

        /// <summary>Half the width of the rain field's first box, metres.</summary>
        [System.ComponentModel.Description("Rain field: half the width of the box nearest the camera, in metres.")]
        public float RainFieldExtent { get; set; } = 10f;

        /// <summary>The height of the rain field's first box, metres.</summary>
        [System.ComponentModel.Description("Rain field: the height of the box nearest the camera, in metres.")]
        public float RainFieldHeight { get; set; } = 16f;

        /// <summary>Every this-many-th drop of the rain field throws up a splash where it strikes (0 = no splashes).</summary>
        [System.ComponentModel.Description("Rain field: every this-many-th drop throws up a splash where it strikes (0 = none).")]
        public int RainSplashEvery { get; set; } = 3;

        /// <summary>How high a rain splash's jet throws its bead, metres (each splash 65-120 % of it).</summary>
        [System.ComponentModel.Description("Rain field: how high a splash's jet throws its bead, in metres.")]
        public float RainSplashSize { get; set; } = 0.07f;

        /// <summary>Seconds a rain splash on water lasts (on hard ground half).</summary>
        [System.ComponentModel.Description("Rain field: seconds a splash on water lasts (half as long on hard ground).")]
        public float RainSplashLife { get; set; } = 0.34f;

        /// <summary>
        /// The snow as a field (Graphics.SnowField): a lattice of flakes fixed in the world that the camera moves through,
        /// in boxes round it, swaying and carried by the whole wind, ending on what they fall onto. Off: the snow emitter an
        /// EnvironmentController drives and the far layers' snow, as before 2026-11-29.
        /// </summary>
        [System.ComponentModel.Description("Snow as a field of flakes fixed in the world round the camera, carried by the whole wind (a blizzard flies nearly level). Off: the scene's snow emitter and the far layers.")]
        public bool SnowField { get; set; } = true;

        /// <summary>The snow field's boxes round the camera, each three times the one inside it (1-4).</summary>
        [ValueRange(1, 4)]
        [System.ComponentModel.Description("Snow field: boxes of flakes round the camera, each three times the size of the one inside it and holding as many flakes (1-4).")]
        public int SnowFieldCascades { get; set; } = 3;

        /// <summary>Flakes in each of the snow field's boxes in the heaviest snow.</summary>
        [System.ComponentModel.Description("Snow field: flakes in each box in the heaviest snow.")]
        public int SnowFieldFlakes { get; set; } = 65536;

        /// <summary>Half the width of the snow field's first box, metres.</summary>
        [System.ComponentModel.Description("Snow field: half the width of the box nearest the camera, in metres.")]
        public float SnowFieldExtent { get; set; } = 8f;

        /// <summary>The height of the snow field's first box, metres.</summary>
        [System.ComponentModel.Description("Snow field: the height of the box nearest the camera, in metres.")]
        public float SnowFieldHeight { get; set; } = 12f;

        /// <summary>
        /// Characters, mounts, animals and what they carry get wet and snowy on their own (Graphics.BodyWeather): by what
        /// falls on them, the water they go through, their shelter and their movement. Off: the ground's wetness at half
        /// strength and no snow on bodies, and the ground's weather on what they carry.
        /// </summary>
        [Category("Weather Surfaces")]
        [System.ComponentModel.Description("Characters, mounts, animals and what they carry get wet and snowy on their own: from rain and snow in the open, from water they go through; they dry under roofs and by fires and shake snow off as they move. Off: bodies take half the ground's wetness and no snow.")]
        public bool WeatherOnBodies { get; set; } = true;

        /// <summary>
        /// Set how wet the open surfaces are, how full the rain-filled puddles and how much snow lies, instead of the
        /// rain and snow building them up and the weather drying and melting them over minutes (Graphics.Weather), for
        /// tuning the wet and snowy look without waiting.
        /// </summary>
        [System.ComponentModel.Description("Sets the wetness, the puddles, the snow cover and the ice below by hand instead of the weather building them up and drying or melting them over minutes: for tuning the wet and snowy look without waiting.")]
        [LocalSetting]
        public bool OverrideWeatherSurfaces { get; set; } = false;

        /// <summary>How wet the open surfaces are (0..1) while OverrideWeatherSurfaces is on.</summary>
        [ValueRange(0f, 1f)]
        [System.ComponentModel.Description("How wet the open surfaces are (0-1) while Override Weather Surfaces is on.")]
        [LocalSetting]
        public float OverrideWetness { get; set; } = 1f;

        /// <summary>How full the rain-filled puddles are (0..1) while OverrideWeatherSurfaces is on.</summary>
        [ValueRange(0f, 1f)]
        [System.ComponentModel.Description("How full the rain-filled puddles are (0-1) while Override Weather Surfaces is on.")]
        [LocalSetting]
        public float OverridePuddleFill { get; set; } = 1f;

        /// <summary>How much snow lies on the open ground (0..1) while OverrideWeatherSurfaces is on.</summary>
        [ValueRange(0f, 1f)]
        [System.ComponentModel.Description("How much snow lies on the open ground (0-1) while Override Weather Surfaces is on.")]
        [LocalSetting]
        public float OverrideSnowCover { get; set; } = 0f;

        /// <summary>How frozen the lakes and rivers are (0..1, every WaterBody.Ice) while OverrideWeatherSurfaces is on.</summary>
        [ValueRange(0f, 1f)]
        [System.ComponentModel.Description("How frozen the lakes and rivers are (0-1) while Override Weather Surfaces is on.")]
        [LocalSetting]
        public float OverrideIce { get; set; } = 0f;

        [Category("Editor")]
        [System.ComponentModel.Description("Shows the editor's grid in the scene view.")]
        [LocalSetting]
        public bool ShowGrid { get; set; } = true;

        /// <summary>Markers systems draw in the scene view whatever is selected (Systems.Gizmos).</summary>
        [System.ComponentModel.Description("Shows the markers systems draw in the scene view whatever is selected (NPC places, ways and the like).")]
        [LocalSetting]
        public bool ShowSystemGizmos { get; set; } = true;

        [Category("Debug")]
        [System.ComponentModel.Description("Replaces the picture with a debug view: shadow cascades, shadow factor, contact shadows, depth, decoration control, heights, radiance cascades, sky visibility, motion vectors, the upscaler's reactive mask or mesh blending's weight. Debug key F6 steps through them.")]
        [LocalSetting]
        public DebugVizMode DebugVisualizationMode { get; set; } = DebugVizMode.Off;

        [ValueRange(0, 4)]
        [System.ComponentModel.Description("With Debug Visualization Mode RCDebug: 0 = off, 1 = tile lookup, 2 = radiance per level, 3 = constant bypass, 4 = raw pool readback.")]
        [LocalSetting]
        public int RCDebugSubMode { get; set; } = 1;

        [System.ComponentModel.Description("Draws every mesh as wireframe. Debug key F8.")]
        [LocalSetting]
        public bool Wireframe { get; set; } = false;

        /// <summary>The view-projection culling keeps while FreezeFrustum is on: state, not a setting, so not in the panel.</summary>
        [System.ComponentModel.Browsable(false)]
        public System.Numerics.Matrix4x4 FrozenViewProjection { get; set; }
    }
}
