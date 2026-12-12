using System.Diagnostics;
using System.Globalization;
using System.Numerics;
using System.Reflection;
using Freefall;
using Freefall.Assets;
using Freefall.Assets.Packs;
using Freefall.Base;
using Freefall.Graphics;
using Freefall.Hosting;
using Freefall.Server.Admin;
using Freefall.Server.Storage;

namespace Freefall.Server
{
    /// <summary>
    /// The dedicated server of a published Freefall game (SERVER_PLAN.md). Next to it (or in the folder <c>--game</c>
    /// names): Data/ with game.manifest and the packs, and FreefallScripts.dll. It starts the engine with a GPU device and no
    /// window (<see cref="Engine.InitializeServer"/>), opens the packs, loads the scripts, loads one scene of the build and
    /// ticks at a fixed rate. Every player will be a viewer of the world; until clients connect, <c>--viewer x,z</c> stands one
    /// in. Writes server.log into %LOCALAPPDATA%\&lt;Product&gt; Server. Answers REST, MCP and its admin page on localhost
    /// (<see cref="AdminHost"/>).
    /// Switches: <c>--game &lt;folder&gt;</c>, <c>--scene &lt;name&gt;</c> (default: the build's last scene),
    /// <c>--viewer x,z</c> or <c>x,y,z</c>, <c>--tick &lt;hz&gt;</c> (60), <c>--quit &lt;seconds&gt;</c> (after the scene is ready),
    /// <c>--status &lt;seconds&gt;</c> (a status line that often, 10), <c>--log &lt;file&gt;</c> (instead of server.log),
    /// <c>--admin-port &lt;n&gt;</c> (21730; 0 = no admin host), <c>--port &lt;n&gt;</c> (the players' UDP port, 21740; 0 = none),
    /// <c>--allow-wrong-world</c> (a client whose world fingerprint differs is let in with a warning instead of refused),
    /// <c>--net-test fingerprint</c> (takes every client's world for another: tests the refusal), <c>--device</c> (makes a graphics device, which nothing on a server uses since 2026-12-12: by default it has none), <c>--warp</c> (a device on WARP, Windows' software adapter), <c>--no-tray</c> (no icon in
    /// the notification area: <see cref="ServerTray"/>), <c>--bind &lt;address&gt;</c> (the players' UDP port on that IPv4
    /// address only; 127.0.0.1: players on this PC, no firewall question), <c>--db &lt;file&gt;</c> (the store, instead of
    /// world.db in the user folder; <c>none</c>: no store, any name plays as account 0), <c>--user &lt;folder&gt;</c> (a user
    /// folder of its own for the log, the audit, the shader cache and world.db: a second server on one PC),
    /// <c>--net-test store[:chars]</c> (<see cref="StoreTest"/>: a stand-in character per account, saved at each join, its
    /// welcome padded to that many chars), <c>--no-pcg-cache</c> (every generator runs at the load, as in a build whose PCG
    /// cache was not packed: for comparing a server's and a client's generated worlds).
    /// </summary>
    static class Program
    {
        static string gameFolder = AppContext.BaseDirectory;
        static string? sceneName;
        static Vector3? viewerAt;
        static double tickHz = 60, quitAfter = -1, statusEvery = 10;
        static int adminPort = AdminHost.DefaultPort;
        static int gamePort = Freefall.Net.Net.DefaultPort;
        static bool allowWrongWorld;
        static bool makeDevice;
        static bool noPcgCache;
        static bool tray = true;
        static string? logPath;
        static string? bindAddress;
        static string? dbPath;          // --db: the store's file; "none" = no store
        static string? userArg;         // --user: a user folder of its own
        static volatile bool stopping;

        static readonly Stopwatch started = Stopwatch.StartNew();
        static readonly Stopwatch sinceReady = new();
        static readonly ProfilerMarker adminMarker = ProfilerMarker.Get("Admin commands");
        static readonly ProfilerMarker idleMarker = ProfilerMarker.Get("Idle (to the next tick)");

        public static string UserFolder { get; private set; } = "";

        /// <summary>The admin host, or null when it is off or could not listen.</summary>
        public static CommandHost? Host { get; private set; }

        /// <summary>The store (world.db): accounts, characters, items. Null with <c>--db none</c>.</summary>
        public static WorldStore? Store { get; private set; }

        static int Main(string[] args)
        {
            Thread.CurrentThread.CurrentCulture = CultureInfo.InvariantCulture;
            ParseArgs(args);
            var dataFolder = Path.Combine(gameFolder, "Data");
            PackManifest manifest;
            try { manifest = PackManifest.Load(Path.Combine(dataFolder, PackManifest.FileName)); }
            catch (Exception ex)
            {
                Console.Error.WriteLine($"No game at {gameFolder}: {ex.Message}");
                return 2;
            }

            var product = string.IsNullOrWhiteSpace(manifest.Product) ? "Freefall" : manifest.Product;
            UserFolder = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), product + " Server");
            // --user: a folder of its own under the product's (or the path given), so a second server on this PC writes
            // neither the first one's log nor its store
            if (userArg != null) UserFolder = Path.GetFullPath(Path.Combine(UserFolder, "Users", userArg));
            StartLog();
            Console.CancelKeyPress += (s, e) => { e.Cancel = true; stopping = true; Log("[Server] Stopping (Ctrl+C)"); };

            ServerState.Product = product;
            ServerState.BuildVersion = manifest.BuildVersion;
            ServerState.GameFolder = gameFolder;
            ServerState.TickHz = tickHz;
            ServerState.AdminPort = adminPort;

            try
            {
                Run(dataFolder, manifest);
                return 0;
            }
            catch (Exception ex)
            {
                Log($"[Server] Stopped by an error: {ex}");
                return 1;
            }
            finally
            {
                Host?.Dispose();
                // Stopped by an error: what was queued is still written
                Store?.Dispose();
                ServerLog.Close();
            }
        }

        static void Run(string dataFolder, PackManifest manifest)
        {
            if (manifest.Scenes.Count == 0)
                throw new InvalidDataException("The game has no scenes (its manifest lists none)");

            // The store first: a server that cannot keep its players' characters does not start (--db none runs without one)
            OpenStore();

            // Its own shader cache (compute shaders only), and the engine's files from their pack: before the first shader
            ShaderCache.SetRoot(Path.Combine(UserFolder, "ShaderCache"));
            if (!string.IsNullOrEmpty(manifest.EnginePack))
                EngineFiles.Mount(PackSet.Open(new[] { Path.Combine(dataFolder, manifest.EnginePack) }));

            var engineUp = Stopwatch.StartNew();
            Engine.InitializeServer(device: makeDevice);
            Engine.UserFolder = UserFolder;
            Time.Initialize();
            Log($"[Server] Engine up in {engineUp.Elapsed.TotalSeconds:0.0} s");

            Engine.OpenGame(dataFolder, manifest);
            if (noPcgCache)
            {
                Engine.Settings.PcgCache = false;
                Log("[Server] --no-pcg-cache: every generator runs at the load");
            }
            LoadScripts();
            // Created now: a server never draws, and nothing updates while it loads (Systems.CreatePending)
            Systems.CreatePending();

            ServerState.Scenes = manifest.Scenes.Select(guid => Engine.Assets.LoadByGuid<SceneAsset>(guid)).Where(s => s != null).ToList()!;
            var scene = FindScene();

            // The admin host's commands are this assembly's (the scripts' come with LoadScripts): registered before the
            // host looks for them
            Freefall.Reflection.Reflector.RegisterAssemblies(typeof(Program).Assembly);
            if (adminPort > 0)
                Host = AdminHost.Start(adminPort);

            // Its icon in the notification area, where somebody is logged on to see it
            if (tray) ServerTray.Start();

            // The stand-in viewer: the world cells, the terrain's collision and the NPCs' rings follow viewers
            if (viewerAt is { } at)
                TestViewers.Add("--viewer", at.X, at.Z, at.Y == 0f ? null : at.Y);

            // The game's traffic: players may connect from now on; they are welcomed once the scene is ready
            Freefall.Net.Net.TickRate = (float)tickHz;
            Freefall.Net.Net.RefuseWrongFingerprint = !allowWrongWorld;
            if (StoreTest.Enabled) StoreTest.Start();
            if (gamePort > 0 && Freefall.Net.Net.Listen(gamePort, bindAddress))
                ServerPlayers.Watch();
            else if (gamePort > 0)
                Log($"[Server] Players cannot connect: UDP port {gamePort} is taken (--port picks another)");

            SceneLoad.LogSteps = true;
            Log($"[Server] Loading {scene.Name}");
            StartLoad(scene);

            // The loop: a tick, the admin commands, then sleep to the next one
            var clock = Stopwatch.StartNew();
            double period = 1.0 / tickHz, next = 0, lastStatus = 0;
            int ticks = 0;
            double tickSum = 0, tickMax = 0;
            ServerState.Begin();
            while (!stopping)
            {
                double t0 = clock.Elapsed.TotalSeconds;
                Engine.Tick();
                double ms = (clock.Elapsed.TotalSeconds - t0) * 1000.0;
                ticks++;
                tickSum += ms;
                tickMax = Math.Max(tickMax, ms);
                ServerState.Ticked(ms);

                // Between ticks, never inside one: what an admin or Claude asked for runs on the main thread here
                if (Host != null)
                {
                    using (adminMarker.Auto())
                        Host.ProcessCommands();
                }

                double now = clock.Elapsed.TotalSeconds;
                if (statusEvery > 0 && now - lastStatus >= statusEvery)
                {
                    Status(ticks, tickSum, tickMax, now - lastStatus);
                    lastStatus = now;
                    ticks = 0;
                    tickSum = tickMax = 0;
                }
                if (quitAfter >= 0 && sinceReady.IsRunning && sinceReady.Elapsed.TotalSeconds >= quitAfter)
                {
                    Log($"[Server] --quit {quitAfter:0.#}: stopping");
                    break;
                }
                // Shut down from the icon: the page's countdown, a few seconds for whoever is on to hear of it
                if (ServerTray.TakeShutdown())
                    ServerState.ScheduleShutdown(Freefall.Net.Net.Players.Count > 0 ? 10 : 0.5, "shut down from the notification area");
                if (ServerState.ShutdownDue())
                {
                    Log($"[Server] Shutting down{(ServerState.ShutdownAt?.Reason is { } reason ? $": {reason}" : "")}");
                    break;
                }

                next = Math.Max(next + period, now - period);   // never more than one tick behind: no catch-up bursts
                // The profiler's frame runs from one tick's end to the next, so the wait shows as a section of its own
                using (idleMarker.Auto())
                {
                    double wait = next - clock.Elapsed.TotalSeconds;
                    if (wait > 0.002) Thread.Sleep((int)((wait - 0.001) * 1000));
                    while (clock.Elapsed.TotalSeconds < next) Thread.SpinWait(50);
                }
            }

            // The host first: its requests wait for a main thread that is about to stop ticking
            Host?.Dispose();
            Host = null;
            ServerTray.Stop();
            Engine.NotifyGameEnding();
            // The players leave (game code saves each at its leave), then the store writes what is queued and closes
            Freefall.Net.Net.Stop();
            CloseStore();
            Log($"[Server] Closed after {started.Elapsed.TotalSeconds:0.0} s");
            Engine.Shutdown();
        }

        /// <summary>
        /// The store (<see cref="WorldStore"/>): world.db in the user folder or the file --db names. Game code reaches it as
        /// <see cref="Freefall.Net.GameStore.Current"/>, the engine checks every player's account key with it.
        /// </summary>
        static void OpenStore()
        {
            if (string.Equals(dbPath, "none", StringComparison.OrdinalIgnoreCase))
            {
                Log("[Server] --db none: no store; any name may play, as account 0, and nothing of a character is kept");
                return;
            }
            var path = dbPath ?? Path.Combine(UserFolder, "world.db");
            try { Store = WorldStore.Open(path); }
            catch (Exception e)
            {
                throw new InvalidOperationException($"The store {path} could not be opened ({e.Message}); --db names another, --db none runs without one", e);
            }
            Freefall.Net.GameStore.Current = Store;
            Freefall.Net.Net.Authenticate = Store.Authenticate;
        }

        static void CloseStore()
        {
            if (Store == null) return;
            Freefall.Net.Net.Authenticate = null;
            Freefall.Net.GameStore.Current = null;
            Store.Dispose();
        }

        /// <summary>Load a scene of the build (main thread): the first one, and those the admin host asks for.</summary>
        public static void StartLoad(SceneAsset scene)
        {
            var load = SceneManager.LoadAsync(scene);
            load.Completed += done =>
            {
                if (done.Superseded) return;
                if (done.Error != null) Log($"[Server] {done.Name} failed in {done.FailedIn}: {done.Error}");
                Log($"[Server] {done.Name} ready {started.Elapsed.TotalSeconds:0.0} s after start ({done.Seconds:0.0} s to load)");
                if (done.Report != null) Log(done.Report);
                ServerState.LastLoad = (done.Name, done.Scene?.Guid, ServerState.Clock.Elapsed.TotalSeconds, done.Seconds, done.Error?.Message);
                TestViewers.Ground();
                if (!sinceReady.IsRunning) sinceReady.Start();
                ServerState.Publish();
            };
        }

        static SceneAsset FindScene()
        {
            var scenes = ServerState.Scenes;
            if (sceneName != null)
            {
                var named = scenes.FirstOrDefault(s => string.Equals(s.Name, sceneName, StringComparison.OrdinalIgnoreCase));
                if (named != null) return named;
                Log($"[Server] --scene {sceneName}: the game has no such scene ({string.Join(", ", scenes.Select(s => s.Name))})");
            }
            // The build's last scene: the first ones are its startup and menu
            return scenes.LastOrDefault() ?? throw new InvalidDataException("None of the game's scenes is in its packs");
        }

        static void Status(int ticks, double tickSum, double tickMax, double seconds)
        {
            var memory = ProcessMemory.Read();
            var loading = SceneManager.IsLoading ? $", loading: {SceneManager.Loading?.Activity}" : "";
            // The thread's culture is the invariant one (Main)
            Log($"[Server] {ticks / Math.Max(seconds, 1e-3):0.0} ticks/s, tick {tickSum / Math.Max(ticks, 1):0.00} ms avg {tickMax:0.0} max, " +
                $"{EntityManager.Entities.Count:N0} entities, heap {GC.GetTotalMemory(false) / 1048576.0:0} MB, " +
                $"working set {memory.WorkingSet / 1048576.0:0} MB{loading}");
        }

        /// <summary>The project's scripts (FreefallScripts.dll in the game folder), registered as the player registers them.</summary>
        static void LoadScripts()
        {
            AppDomain.CurrentDomain.AssemblyResolve += (s, e) =>
            {
                var path = Path.Combine(gameFolder, new AssemblyName(e.Name).Name + ".dll");
                return File.Exists(path) ? Assembly.LoadFrom(path) : null;
            };

            var scripts = Path.Combine(gameFolder, "FreefallScripts.dll");
            if (!File.Exists(scripts))
            {
                Log("[Server] No FreefallScripts.dll: the game runs without its scripts");
                return;
            }
            var assembly = Assembly.LoadFrom(scripts);
            Freefall.Reflection.Reflector.RegisterAssemblies(assembly);
            Log($"[Server] Scripts: {assembly.GetName().Name}, {assembly.GetTypes().Length} types");
        }

        static void ParseArgs(string[] args)
        {
            for (int i = 0; i < args.Length; i++)
            {
                switch (args[i].ToLowerInvariant())
                {
                    case "--game" when i + 1 < args.Length:
                        gameFolder = Path.GetFullPath(args[++i]);
                        break;
                    case "--scene" when i + 1 < args.Length:
                        sceneName = args[++i];
                        break;
                    case "--viewer" when i + 1 < args.Length:
                        var p = args[++i].Split(',').Select(v => float.Parse(v, CultureInfo.InvariantCulture)).ToArray();
                        viewerAt = p.Length == 3 ? new Vector3(p[0], p[1], p[2]) : new Vector3(p[0], 0f, p[1]);
                        break;
                    case "--tick" when i + 1 < args.Length:
                        tickHz = Math.Clamp(double.Parse(args[++i], CultureInfo.InvariantCulture), 1, 240);
                        break;
                    case "--quit" when i + 1 < args.Length:
                        quitAfter = double.Parse(args[++i], CultureInfo.InvariantCulture);
                        break;
                    case "--status" when i + 1 < args.Length:
                        statusEvery = double.Parse(args[++i], CultureInfo.InvariantCulture);
                        break;
                    case "--log" when i + 1 < args.Length:
                        logPath = Path.GetFullPath(args[++i]);
                        break;
                    case "--admin-port" when i + 1 < args.Length:
                        adminPort = Math.Clamp(int.Parse(args[++i], CultureInfo.InvariantCulture), 0, 65535);
                        break;
                    case "--port" when i + 1 < args.Length:
                        gamePort = Math.Clamp(int.Parse(args[++i], CultureInfo.InvariantCulture), 0, 65535);
                        break;
                    case "--allow-wrong-world":
                        allowWrongWorld = true;
                        break;
                    case "--no-pcg-cache":
                        noPcgCache = true;
                        break;
                    case "--no-tray":
                        tray = false;
                        break;
                    case "--device":
                        makeDevice = true;
                        break;
                    case "--warp":
                        Freefall.Graphics.GraphicsDevice.UseWarp = true;
                        makeDevice = true;
                        break;
                    case "--net-test" when i + 1 < args.Length:
                        var test = args[++i];
                        // The store with stand-in characters: "store" or "store:<chars>" (the welcome's data padded to that many)
                        if (test.StartsWith("store", StringComparison.OrdinalIgnoreCase))
                        {
                            StoreTest.Enabled = true;
                            if (test.Length > 6 && int.TryParse(test[6..], NumberStyles.Integer, CultureInfo.InvariantCulture, out int chars))
                                StoreTest.WelcomeChars = chars;
                        }
                        // Tests of the refusals from the server's side: "fingerprint" takes every client's world for another
                        else Freefall.Net.Net.TestMismatch = test;
                        break;
                    case "--bind" when i + 1 < args.Length:
                        bindAddress = args[++i];
                        break;
                    case "--db" when i + 1 < args.Length:
                        dbPath = args[++i];
                        if (!string.Equals(dbPath, "none", StringComparison.OrdinalIgnoreCase)) dbPath = Path.GetFullPath(dbPath);
                        break;
                    case "--user" when i + 1 < args.Length:
                        userArg = args[++i];
                        break;
                }
            }
        }

        /// <summary>
        /// server.log in <see cref="UserFolder"/> (the run before kept as server-prev.log), or the file <c>--log</c> names;
        /// the server's own lines also on stdout (the engine's are there already: Debug writes them).
        /// </summary>
        static void StartLog()
        {
            ServerLog.Start(logPath, UserFolder);
            Freefall.Debug.OnLog += (message, _) => ServerLog.Write(message, console: false);
            AppDomain.CurrentDomain.UnhandledException += (s, e) => Log($"[Server] Unhandled: {e.ExceptionObject}");
            Log($"[Server] {DateTime.Now:yyyy-MM-dd HH:mm:ss}, game folder {gameFolder}, log {ServerLog.FilePath}");
        }

        public static void Log(string line) => ServerLog.Write(line, console: true);
    }
}
