using System.Diagnostics;
using System.Globalization;
using System.Numerics;
using System.Reflection;
using Freefall;
using Freefall.Assets;
using Freefall.Assets.Packs;
using Freefall.Base;
using Freefall.Components;
using Freefall.Graphics;

namespace Freefall.Server
{
    /// <summary>
    /// The dedicated server of a published Freefall game (SERVER_PLAN.md). Next to it (or in the folder <c>--game</c>
    /// names): Data/ with game.manifest and the packs, and FreefallScripts.dll. It starts the engine with a GPU device and no
    /// window (<see cref="Engine.InitializeServer"/>), opens the packs, loads the scripts, loads one scene of the build and
    /// ticks at a fixed rate. Every player will be a viewer of the world; until clients connect, <c>--viewer x,z</c> stands one
    /// in. Writes server.log into %LOCALAPPDATA%\&lt;Product&gt; Server.
    /// Switches: <c>--game &lt;folder&gt;</c>, <c>--scene &lt;name&gt;</c> (default: the build's last scene),
    /// <c>--viewer x,z</c> or <c>x,y,z</c>, <c>--tick &lt;hz&gt;</c> (60), <c>--quit &lt;seconds&gt;</c> (after the scene is ready),
    /// <c>--status &lt;seconds&gt;</c> (a status line that often, 10), <c>--log &lt;file&gt;</c> (instead of server.log).
    /// </summary>
    static class Program
    {
        static string gameFolder = AppContext.BaseDirectory;
        static string? sceneName;
        static Vector3? viewerAt;
        static double tickHz = 60, quitAfter = -1, statusEvery = 10;
        static StreamWriter? log;
        static volatile bool stopping;
        static readonly object logLock = new();

        public static string UserFolder { get; private set; } = "";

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
            StartLog();
            Console.CancelKeyPress += (s, e) => { e.Cancel = true; stopping = true; Log("[Server] Stopping (Ctrl+C)"); };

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
                log?.Dispose();
            }
        }

        static void Run(string dataFolder, PackManifest manifest)
        {
            if (manifest.Scenes.Count == 0)
                throw new InvalidDataException("The game has no scenes (its manifest lists none)");

            // Its own shader cache (compute shaders only), and the engine's files from their pack: before the first shader
            ShaderCache.SetRoot(Path.Combine(UserFolder, "ShaderCache"));
            if (!string.IsNullOrEmpty(manifest.EnginePack))
                EngineFiles.Mount(PackSet.Open(new[] { Path.Combine(dataFolder, manifest.EnginePack) }));

            var started = Stopwatch.StartNew();
            Engine.InitializeServer();
            Engine.UserFolder = UserFolder;
            Time.Initialize();
            Log($"[Server] Engine up in {started.Elapsed.TotalSeconds:0.0} s");

            Engine.OpenGame(dataFolder, manifest);
            LoadScripts();
            // Created now: a server never draws, and nothing updates while it loads (Systems.CreatePending)
            Systems.CreatePending();

            var scene = FindScene(manifest);
            Log($"[Server] Loading {scene.Name}");

            // The stand-in viewer: the world cells, the terrain's collision and the NPCs' rings follow viewers
            Entity? viewer = null;
            if (viewerAt is { } at)
            {
                viewer = new Entity("Server viewer") { Flags = EntityFlags.DontDestroy | EntityFlags.DontSave };
                viewer.Transform.Position = at;
                Vicinity.AddViewer(viewer.Transform);
            }

            SceneLoad.LogSteps = true;
            var sinceReady = new Stopwatch();
            var load = SceneManager.LoadAsync(scene);
            load.Completed += done =>
            {
                if (done.Error != null) Log($"[Server] {done.Name} failed in {done.FailedIn}: {done.Error}");
                Log($"[Server] {done.Name} ready {started.Elapsed.TotalSeconds:0.0} s after start ({done.Seconds:0.0} s to load)");
                if (done.Report != null) Log(done.Report);
                if (viewer != null && viewerAt is { Y: 0f } flat)
                {
                    var terrain = ComponentCache<TerrainRenderer>.All.Count > 0 ? ComponentCache<TerrainRenderer>.All[0] : null;
                    if (terrain != null)
                        viewer.Transform.Position = new Vector3(flat.X, terrain.GetHeight(flat) + 1.8f, flat.Z);
                }
                sinceReady.Start();
            };

            // The loop: a tick, then sleep to the next one
            var clock = Stopwatch.StartNew();
            double period = 1.0 / tickHz, next = 0, lastStatus = 0;
            int ticks = 0;
            double tickSum = 0, tickMax = 0;
            while (!stopping)
            {
                double t0 = clock.Elapsed.TotalSeconds;
                Engine.Tick();
                double ms = (clock.Elapsed.TotalSeconds - t0) * 1000.0;
                ticks++;
                tickSum += ms;
                tickMax = Math.Max(tickMax, ms);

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

                next = Math.Max(next + period, now - period);   // never more than one tick behind: no catch-up bursts
                double wait = next - clock.Elapsed.TotalSeconds;
                if (wait > 0.002) Thread.Sleep((int)((wait - 0.001) * 1000));
                while (clock.Elapsed.TotalSeconds < next) Thread.SpinWait(50);
            }

            Engine.NotifyGameEnding();
            Log($"[Server] Closed after {started.Elapsed.TotalSeconds:0.0} s");
            Engine.Shutdown();
        }

        static SceneAsset FindScene(PackManifest manifest)
        {
            var scenes = manifest.Scenes.Select(guid => Engine.Assets.LoadByGuid<SceneAsset>(guid)).Where(s => s != null).ToList();
            if (sceneName != null)
            {
                var named = scenes.FirstOrDefault(s => string.Equals(s!.Name, sceneName, StringComparison.OrdinalIgnoreCase));
                if (named != null) return named;
                Log($"[Server] --scene {sceneName}: the game has no such scene ({string.Join(", ", scenes.Select(s => s!.Name))})");
            }
            // The build's last scene: the first ones are its startup and menu
            return scenes.LastOrDefault() ?? throw new InvalidDataException("None of the game's scenes is in its packs");
        }

        static void Status(int ticks, double tickSum, double tickMax, double seconds)
        {
            using var process = Process.GetCurrentProcess();
            var loading = SceneManager.IsLoading ? $", loading: {SceneManager.Loading?.Activity}" : "";
            // The thread's culture is the invariant one (Main)
            Log($"[Server] {ticks / Math.Max(seconds, 1e-3):0.0} ticks/s, tick {tickSum / Math.Max(ticks, 1):0.00} ms avg {tickMax:0.0} max, " +
                $"{EntityManager.Entities.Count:N0} entities, heap {GC.GetTotalMemory(false) / 1048576.0:0} MB, " +
                $"working set {process.WorkingSet64 / 1048576.0:0} MB{loading}");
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
                }
            }
        }

        /// <summary>
        /// server.log in <see cref="UserFolder"/> (the run before kept as server-prev.log), or the file <c>--log</c> names;
        /// the server's own lines also on stdout (the engine's are there already: Debug writes them).
        /// </summary>
        static void StartLog()
        {
            var path = logPath ?? Path.Combine(UserFolder, "server.log");
            try
            {
                Directory.CreateDirectory(Path.GetDirectoryName(path)!);
                if (logPath == null && File.Exists(path)) File.Copy(path, Path.Combine(UserFolder, "server-prev.log"), overwrite: true);
                log = new StreamWriter(path, append: false) { AutoFlush = true };
            }
            catch (Exception) { log = null; }
            Freefall.Debug.OnLog += (message, _) => Write(message, console: false);
            AppDomain.CurrentDomain.UnhandledException += (s, e) => Log($"[Server] Unhandled: {e.ExceptionObject}");
            Log($"[Server] {DateTime.Now:yyyy-MM-dd HH:mm:ss}, game folder {gameFolder}, log {path}");
        }

        static string? logPath;

        public static void Log(string line) => Write(line, console: true);

        static void Write(string line, bool console)
        {
            lock (logLock)
            {
                if (console) Console.WriteLine(line);
                log?.WriteLine(line);
            }
        }
    }
}
