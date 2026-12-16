
using System.Drawing;
using System.Drawing.Imaging;
using System.Globalization;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Windows.Forms;
using Freefall;
using Freefall.Assets;
using Freefall.Assets.Packs;
using Freefall.Base;
using Freefall.Components;
using Freefall.Graphics;
using Freefall.UI;
using Vortice.Mathematics;
using Vortice.WinForms;

namespace Freefall.Player
{
    /// <summary>
    /// A published Freefall game. Next to it (or in the folder <c>--game</c> names): Data/ with game.manifest and the
    /// packs, and FreefallScripts.dll (the project's scripts). It opens a window (borderless fullscreen; Alt+Enter
    /// toggles a window), starts the engine in game mode on the packs, loads the scripts, starts loading the build's
    /// first scene (SceneManager.LoadAsync, from the first frame on) and draws the game's UI (GameUI, Graphics.Overlay)
    /// over the picture. Writes nothing into its own folder, which an installer may have made read-only (Program Files):
    /// what it writes goes to %LOCALAPPDATA%\&lt;Product&gt; (<see cref="UserFolder"/>): player.log (the run before is
    /// player-prev.log) and the shader cache.
    /// Development switches: <c>--game &lt;folder&gt;</c>, <c>--windowed [WxH]</c>, <c>--screenshot &lt;seconds&gt; &lt;file.png&gt;</c>
    /// (the window that long after the first scene is ready; a negative number: that long after the window opened, while it
    /// may still load), <c>--quit &lt;seconds&gt;</c> (after the first scene is ready), <c>--scene &lt;name&gt;</c> (start in that
    /// scene of the build's instead of its first), <c>--remove-device &lt;seconds&gt;</c> (remove the GPU device that long after
    /// the first scene is ready, to test how a GPU hang is reported), <c>--dred</c> (D3D12's device-removed breadcrumbs and
    /// page-fault report, as <c>FREEFALL_DRED=1</c>: a GPU hang then names the pass and the resource in player.log),
    /// <c>--profiler [port]</c> (the game's profiler on 127.0.0.1, 21735 by default, as the editor's and the server's
    /// GET /api/debug/profiler: <see cref="ProfilerPort"/>).
    /// Network (SERVER_PLAN.md step 4): <c>--connect host[:port]</c> (a client of a dedicated server, port 21740 by default:
    /// Startup and the menu are skipped, the server's scene is loaded), <c>--name &lt;name&gt;</c> (the player's, the Windows
    /// user's by default), <c>--user &lt;folder&gt;</c> (a user folder of its own for the save, the options and player.log:
    /// %LOCALAPPDATA%\&lt;Product&gt;\Users\&lt;folder&gt;, or the path given; two games on one PC), <c>--netsim ms,loss%</c>
    /// (LiteNetLib's simulated latency and loss on what this client receives), <c>--net-test protocol|build|fingerprint</c>
    /// (claims another one: the server's refusal is tested), <c>--no-pcg-cache</c> (every generator runs at a load, as in a
    /// build whose PCG cache was not packed: for comparing a client's and a server's generated worlds).
    /// </summary>
    static class Program
    {
        [DllImport("user32.dll")]
        static extern bool PrintWindow(IntPtr hwnd, IntPtr hdc, uint flags);
        const uint PW_CLIENTONLY = 1, PW_RENDERFULLCONTENT = 2;

        static RenderForm form = null!;
        static RenderView view = null!;
        static SquidRenderer ui = null!;
        static StreamWriter? log;
        static readonly SquidKeyboard keyboard = new();

        static string gameFolder = AppContext.BaseDirectory;
        static bool windowed;
        static bool noPcgCache;         // --no-pcg-cache: every generator runs at a load
        static int profilerPort;        // --profiler [port]: the profiler on localhost (0 = off)
        static System.Drawing.Size windowSize = new(1600, 900);
        static double screenshotAfter = double.NaN, quitAfter = -1, removeDeviceAfter = -1;
        static string? screenshotFile;
        static string? startSceneName;  // --scene: start in this scene of the game's instead of its first (tests)
        static string? connectTo;       // --connect host:port: a client of a dedicated server, in the server's scene
        static string playerName = Environment.UserName;   // --name: what the server and the others call this player
        static string? userArg;         // --user: a user folder of its own (saves, options, log), for two games on one PC
        static int netLatencyMs, netLossPercent;   // --netsim latency,loss: LiteNetLib's simulation of a slow, lossy line
        static bool everJoined;         // --connect: the server let this client in at some point
        static bool closeAfterTick;     // --connect could not join: the window closes once the tick is done
        static readonly System.Diagnostics.Stopwatch sinceStart = new();    // from the start scene being ready
        static readonly System.Diagnostics.Stopwatch sinceWindow = new();   // from the first frame

        [STAThread]
        static int Main(string[] args)
        {
            Thread.CurrentThread.CurrentCulture = CultureInfo.InvariantCulture;
            ParseArgs(args);
            ProductFolder = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), ProductName());
            // --user: a folder of its own under the product's (or the path given), so a second game on this PC keeps its
            // own save, options and log. The shader cache stays the product's: it belongs to the computer, not the player
            UserFolder = userArg != null ? Path.GetFullPath(Path.Combine(ProductFolder, "Users", userArg)) : ProductFolder;
            StartLog();

            try
            {
                Run();
                return exitCode;
            }
            catch (Exception ex)
            {
                // A GPU hang or fault reaches the CPU later and elsewhere: as a NullReferenceException from a Map that
                // returned null, a failed Close or Present. Name the removal and its reason first (DRED's report with
                // FREEFALL_DRED=1), since the exception alone says nothing about it.
                int removed = DeviceRemovedCode();
                if (removed != 0) Engine.Device.LogDeviceRemoved("the player's last frame");
                Log($"[Player] Stopped by an error: {ex}");
                var message = removed != 0
                    ? $"The graphics card stopped responding (0x{removed:X8}, {GraphicsDevice.RemovedReasonName(removed)}).\n\nThe details are in {Path.Combine(UserFolder, "player.log")}."
                    : ex.Message;
                MessageBox.Show(message, "The game stopped", MessageBoxButtons.OK, MessageBoxIcon.Error);
                return 1;
            }
            finally
            {
                log?.Dispose();
            }
        }

        /// <summary>
        /// Where the game writes: %LOCALAPPDATA%\&lt;Product&gt;. Its own folder may be read-only (installed for all users
        /// under Program Files), and a write there threw UnauthorizedAccessException at the first line of the log.
        /// </summary>
        static string UserFolder = "";

        /// <summary>%LOCALAPPDATA%\&lt;Product&gt;: the user folder unless <c>--user</c> names another; the shader cache is always here.</summary>
        static string ProductFolder = "";

        // The device-removed reason when the GPU device is gone (0 when it is fine or was never made)
        static int DeviceRemovedCode()
        {
            try
            {
                var reason = Engine.Device?.NativeDevice?.DeviceRemovedReason;
                return reason is { Failure: true } r ? r.Code : 0;
            }
            catch (Exception) { return 0; }
        }

        // No shader compiled yet for this game on this computer: its first start (or one after the cache was cleared)
        static bool FirstStart()
        {
            var cache = Path.Combine(ProductFolder, "ShaderCache");
            try { return !Directory.Exists(cache) || !Directory.EnumerateFiles(cache, "*.cso").Any(); }
            catch (Exception) { return false; }
        }

        // What the window says while the engine starts compiling its shaders: plain WinForms text on the black window,
        // painted before Engine.Initialize blocks the thread, and taken away before the first frame
        static System.Windows.Forms.Label ShowPreparingNotice()
        {
            var notice = new System.Windows.Forms.Label
            {
                Text = "Preparing shaders for your graphics card\n\nThe first start takes a little longer. After that the game starts at once.",
                Dock = DockStyle.Fill,
                TextAlign = System.Drawing.ContentAlignment.MiddleCenter,
                ForeColor = System.Drawing.Color.FromArgb(204, 189, 158),   // the title's worn bone, no clean white
                BackColor = System.Drawing.Color.Black,
                Font = new System.Drawing.Font("Segoe UI", 15f),
            };
            form.Controls.Add(notice);
            form.Refresh();
            Log("[Player] First start: compiling the shaders");
            return notice;
        }

        // The product's name from the manifest, before anything else is read (the log goes into its folder); "Freefall"
        // when the manifest cannot be read, which Run then reports
        static string ProductName()
        {
            try
            {
                var product = PackManifest.Load(Path.Combine(gameFolder, "Data", PackManifest.FileName)).Product;
                return string.IsNullOrWhiteSpace(product) ? "Freefall" : product;
            }
            catch (Exception) { return "Freefall"; }
        }

        static void Run()
        {
            var dataFolder = Path.Combine(gameFolder, "Data");
            var manifest = PackManifest.Load(Path.Combine(dataFolder, PackManifest.FileName));
            var product = string.IsNullOrWhiteSpace(manifest.Product) ? "Freefall" : manifest.Product;
            if (manifest.Scenes.Count == 0)
                throw new InvalidDataException("The game has no scenes (its manifest lists none)");

            // Its own shader cache, not the editor's, and the engine's files from their pack: before the engine compiles its
            // first shader (Engine.Initialize)
            ShaderCache.SetRoot(Path.Combine(ProductFolder, "ShaderCache"));
            if (!string.IsNullOrEmpty(manifest.EnginePack))
                EngineFiles.Mount(PackSet.Open(new[] { Path.Combine(dataFolder, manifest.EnginePack) }));

            Application.SetHighDpiMode(HighDpiMode.PerMonitorV2);
            // A client names its player in the title: two games on one PC are told apart
            var title = connectTo != null ? $"{product} ({playerName})" : product;
            form = new RenderForm { Text = title, BackColor = System.Drawing.Color.Black, StartPosition = FormStartPosition.CenterScreen };
            if (windowed) form.ClientSize = windowSize;
            else Fullscreen(true);
            form.Show();

            // The first start compiles every shader the engine starts with (~100, 11 s) before the window shows anything: it
            // says so meanwhile, in plain text, since nothing of the engine can draw yet
            var notice = FirstStart() ? ShowPreparingNotice() : null;

            Engine.Initialize(form.Handle, form.ClientSize.Width, form.ClientSize.Height, editor: false);
            view = RenderView.All[0];
            view.ClearColor = new Color4(0f, 0f, 0f, 1f);   // before the first scene, and while a load hides the world
            form.SizeChanged += (s, e) =>
            {
                if (form.WindowState == FormWindowState.Minimized) return;
                view.Resize(form.ClientSize.Width, form.ClientSize.Height);
            };
            Time.Initialize();
            if (profilerPort > 0)
                Log(ProfilerPort.Start(profilerPort, () => (view.Width, view.Height), out var portError)
                    ? $"[Player] --profiler: the profiler on 127.0.0.1:{profilerPort}"
                    : $"[Player] --profiler: port {profilerPort} not opened ({portError})");

            ui = new SquidRenderer(Engine.Device);
            Squid.Gui.Renderer = ui;
            Engine.UserFolder = UserFolder;      // the game's options go there
            Engine.Window = new PlayerWindow();  // and set its window mode through this
            var reported = new HashSet<string>();
            Squid.Gui.ControlException = (control, ex) =>
            {
                if (reported.Add(control.GetType().FullName + "|" + ex.Message))
                    Freefall.Debug.LogError("[GUI]", $"{control.GetType().Name} skipped: {ex}");
            };

            Engine.QuitRequested += () => form.Close();   // a menu's Quit
            form.FormClosing += (s, e) => Engine.NotifyGameEnding();   // any close: game code saves while the world is there
            Application.AddMessageFilter(new InputFilter());
            keyboard.Attach(form);
            // The clipboard for the game UI's text boxes (Ctrl+C, Ctrl+V), as the editor's desktop gives it: a server's
            // address pasted into the main menu's Join Server. The main thread is STA, as the clipboard wants
            Squid.Gui.OnSetClipboard = text =>
            {
                try { if (!string.IsNullOrEmpty(text)) Clipboard.SetText(text); }
                catch (Exception) { }   // another program holds it: nothing copied
            };
            Squid.Gui.OnGetClipboard = () =>
            {
                try { return Clipboard.ContainsText() ? Clipboard.GetText() : string.Empty; }
                catch (Exception) { return string.Empty; }
            };
            form.KeyDown += (s, e) =>
            {
                if (e.Alt && e.KeyCode == System.Windows.Forms.Keys.Enter) { Fullscreen(form.FormBorderStyle != FormBorderStyle.None); e.Handled = true; }
            };

            Engine.OpenGame(dataFolder, manifest);
            if (noPcgCache)
            {
                Engine.Settings.PcgCache = false;
                Log("[Player] --no-pcg-cache: every generator runs at a load");
            }
            LoadScripts();
            CommandBuffer.PrepareCuller(Engine.Device);
            CommandBuffer.InitializeCuller(Engine.Device);
            if (notice != null)
            {
                // From the first frame on the game says it itself (the loading screen, while shaders compile)
                form.Controls.Remove(notice);
                notice.Dispose();
                var stats = Shader.CacheStats;
                Log($"[Player] First start: {stats.Misses} shaders compiled before the first frame ({stats.CompileMs / 1000:0.0} s of DXC)");
            }

            // Every scene's cameras draw into the window (the start scene, and any game code loads later)
            SceneManager.Loaded += (scene, entities) =>
            {
                foreach (var camera in ComponentCache<Camera>.All)
                    camera.Target = view;
                Log($"[Player] Scene {scene?.Name}: {entities.Count} entities");
            };

            // The window shows from the first frame on while the start scene loads in slices: the game's UI draws over a
            // black picture (a loading screen of the game's, once one of its scenes has put it up), the half-made world
            // is not drawn. --screenshot and --quit count from the moment the start scene is ready.
            SceneManager.HideWorldWhileLoading = true;
            // Each load's steps and the component types it wakes, line by line: a native crash (a driver, PhysX, the
            // audio under Proton) leaves nothing else, and the last line says where it was
            SceneLoad.LogSteps = true;
            if (connectTo != null)
                Connect();
            else
            {
                SceneAsset? start = null;
                if (startSceneName != null)
                {
                    start = manifest.Scenes.Select(guid => Engine.Assets.LoadByGuid<SceneAsset>(guid))
                        .FirstOrDefault(scene => string.Equals(scene?.Name, startSceneName, StringComparison.OrdinalIgnoreCase));
                    if (start == null) Log($"[Player] --scene {startSceneName}: the game has no such scene, starting with its first");
                }
                start ??= Engine.Assets.LoadByGuid<SceneAsset>(manifest.Scenes[0])
                    ?? throw new InvalidDataException($"The start scene {manifest.Scenes[0]} is not in the packs");
                SceneManager.LoadAsync(start).Completed += StartSceneReady;
            }
            view.OnAfterRender = DrawUI;
            sinceWindow.Start();

            RenderLoop.Run(form, Tick, true);

            Log($"[Player] Closed after {sinceStart.Elapsed.TotalSeconds:0.0} s; {Artifacts.OpenedFromPacks} artifacts read from the packs, " +
                $"{EngineFiles.ReadFromPack} engine files from {manifest.EnginePack ?? "the disk"}");
            // The GPU may still draw the last frames with the UI's buffers and pipeline: done with them first
            view.WaitForGpu();
            ui.Dispose();
            Engine.Shutdown();
        }

        // The start scene, or the server's, is ready: --screenshot and --quit count from here
        static void StartSceneReady(SceneLoad done)
        {
            if (done.Superseded) return;
            Log($"[Player] {done.Name} ready {sinceWindow.Elapsed.TotalSeconds:0.0} s after the window opened");
            sinceStart.Start();
        }

        /// <summary>
        /// --connect: a client of a dedicated server. Startup and the main menu are skipped: the engine connects, takes the
        /// welcome, loads the server's scene (as --scene loads one) and reports its world fingerprint (Freefall.Net.Net). A
        /// refusal, or a connection lost before the world was loaded, ends the game with the reason in player.log.
        /// </summary>
        static void Connect()
        {
            var at = connectTo!;
            int colon = at.LastIndexOf(':');
            string host = colon > 0 ? at[..colon] : at;
            int port = colon > 0 && int.TryParse(at[(colon + 1)..], out int p) ? p : Freefall.Net.Net.DefaultPort;

            Freefall.Net.Net.JoinLoadStarted += load =>
            {
                Log($"[Player] Loading the server's scene {load.Name}");
                load.Completed += StartSceneReady;
            };
            Freefall.Net.Net.Disconnected += reason =>
            {
                // Once in, a lost connection leaves the world running here (step 4 has nothing else to go back to)
                if (everJoined)
                {
                    Log($"[Player] The connection is gone ({reason}): the world goes on here alone");
                    return;
                }
                Log($"[Player] Could not join {at}: {reason}");
                exitCode = 3;
                // After the tick: this runs inside it (Net.Poll), and the rest of the tick still draws into the window
                closeAfterTick = true;
            };
            Freefall.Net.Net.Connect(host, port, playerName, netLatencyMs, netLossPercent);
        }

        /// <summary>The process's exit code: 0, or 3 when --connect could not join.</summary>
        static int exitCode;

        /// <summary>The project's scripts (FreefallScripts.dll in the game folder), registered like the editor registers them; plugin DLLs resolve from the same folder.</summary>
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
                Log("[Player] No FreefallScripts.dll: the game runs without its scripts");
                return;
            }
            var assembly = Assembly.LoadFrom(scripts);
            Freefall.Reflection.Reflector.RegisterAssemblies(assembly);
            Log($"[Player] Scripts: {assembly.GetName().Name}, {assembly.GetTypes().Length} types");
        }

        static void Tick()
        {
            Engine.Tick();
            everJoined |= Freefall.Net.Net.HasJoined;
            if (closeAfterTick)
            {
                closeAfterTick = false;
                form.Close();
                return;
            }

            double t = sinceStart.Elapsed.TotalSeconds;
            if (screenshotFile != null && !double.IsNaN(screenshotAfter)
                && (screenshotAfter >= 0 ? sinceStart.IsRunning && t >= screenshotAfter : sinceWindow.Elapsed.TotalSeconds >= -screenshotAfter))
            {
                screenshotAfter = double.NaN;
                Screenshot(screenshotFile);
            }
            if (quitAfter >= 0 && sinceStart.IsRunning && t >= quitAfter)
            {
                quitAfter = -1;
                form.Close();
            }
            if (removeDeviceAfter >= 0 && sinceStart.IsRunning && t >= removeDeviceAfter)
            {
                // Tests the report of a GPU hang or fault (DeviceRemovedCode): the device is gone from here on
                removeDeviceAfter = -1;
                Log("[Player] --remove-device: removing the GPU device");
                using var device5 = Engine.Device.NativeDevice.QueryInterfaceOrNull<Vortice.Direct3D12.ID3D12Device5>();
                device5?.RemoveDevice();
            }
        }

        /// <summary>After the picture is in the back buffer: the game's UI (its desktop draws the marks game code asked for, Graphics.Overlay).</summary>
        static void DrawUI(RenderView target)
        {
            var cmd = target.CommandList;
            var size = new Squid.Point(target.Width, target.Height);

            // The desktop over the whole window, in the game UI's units (GameUI.Scale)
            GameUI.Place(new Squid.Point(0, 0), size);

            // Squid's input: the window's mouse in those units unless the game holds it (locked: nothing of the UI follows it)
            Squid.Gui.TimeElapsed = Time.DeltaMilliseconds;
            var mouse = form.PointToClient(Cursor.Position);
            var at = GameUI.ToUnits(new Squid.Point(mouse.X, mouse.Y));
            if (Input.IsMouseLocked) Squid.Gui.SetMouse(-100000, -100000, 0);
            else Squid.Gui.SetMouse(at.x, at.y, -Input.MouseWheelDelta);
            Squid.Gui.SetButtons((Control.MouseButtons & MouseButtons.Left) != 0, (Control.MouseButtons & MouseButtons.Right) != 0,
                                 (Control.MouseButtons & MouseButtons.Middle) != 0);
            keyboard.Feed();

            GameUI.Update();
            GameUI.Desktop.Update();

            cmd.SetRenderTargets(target.BackBufferTarget, target.DepthBufferTarget);
            cmd.SetViewport(new Viewport(0, 0, target.Width, target.Height, 0.0f, 1.0f));
            cmd.SetScissorRect(new RectI(0, 0, target.Width, target.Height));
            ui.SetContext(cmd.Native, target.Width, target.Height);

            // One desktop, one batch: the game UI's desktop draws the overlay's marks and the frame rate under its controls
            GameUI.Draw();
        }

        /// <summary>
        /// The window to game code (Engine.Window): the options' window mode, as Alt+Enter. With <c>--windowed</c> (tests)
        /// it stays a window, whatever the options say.
        /// </summary>
        sealed class PlayerWindow : IGameWindow
        {
            public bool Fullscreen
            {
                get => form.FormBorderStyle == FormBorderStyle.None;
                set
                {
                    if (!windowed && value != Fullscreen) Program.Fullscreen(value);
                }
            }
        }

        /// <summary>Borderless over the whole screen the window is on, or back to a window.</summary>
        static void Fullscreen(bool on)
        {
            if (on)
            {
                form.FormBorderStyle = FormBorderStyle.None;
                form.Bounds = Screen.FromControl(form).Bounds;
            }
            else
            {
                form.FormBorderStyle = FormBorderStyle.Sizable;
                form.ClientSize = windowSize;
                var screen = Screen.FromControl(form).WorkingArea;
                form.Location = new System.Drawing.Point(screen.X + (screen.Width - form.Width) / 2, screen.Y + (screen.Height - form.Height) / 2);
            }
        }

        /// <summary>The window as it is on screen, game UI included (as the editor's screenshots), to a PNG.</summary>
        static void Screenshot(string file)
        {
            var client = form.ClientRectangle;
            using var bitmap = new Bitmap(client.Width, client.Height, PixelFormat.Format32bppArgb);
            using (var g = System.Drawing.Graphics.FromImage(bitmap))
            {
                var hdc = g.GetHdc();
                PrintWindow(form.Handle, hdc, PW_CLIENTONLY | PW_RENDERFULLCONTENT);
                g.ReleaseHdc(hdc);
            }
            var path = Path.GetFullPath(file);
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            bitmap.Save(path, ImageFormat.Png);
            Log($"[Player] Screenshot {client.Width}x{client.Height} {sinceWindow.Elapsed.TotalSeconds:0.0} s after the window opened" +
                (sinceStart.IsRunning ? $", {sinceStart.Elapsed.TotalSeconds:0.0} s after the start scene was ready" : ", still loading") + $": {path}");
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
                    case "--windowed":
                        windowed = true;
                        if (i + 1 < args.Length && args[i + 1].Split('x') is [var w, var h] && int.TryParse(w, out int width) && int.TryParse(h, out int height))
                        {
                            windowSize = new System.Drawing.Size(width, height);
                            i++;
                        }
                        break;
                    case "--screenshot" when i + 2 < args.Length:
                        screenshotAfter = double.Parse(args[++i], CultureInfo.InvariantCulture);
                        screenshotFile = args[++i];
                        break;
                    case "--quit" when i + 1 < args.Length:
                        quitAfter = double.Parse(args[++i], CultureInfo.InvariantCulture);
                        break;
                    case "--scene" when i + 1 < args.Length:
                        startSceneName = args[++i];
                        break;
                    case "--no-pcg-cache":
                        noPcgCache = true;
                        break;
                    case "--profiler":
                        profilerPort = ProfilerPort.DefaultPort;
                        if (i + 1 < args.Length && int.TryParse(args[i + 1], out int port) && port > 0)
                        {
                            profilerPort = port;
                            i++;
                        }
                        break;
                    case "--remove-device" when i + 1 < args.Length:
                        removeDeviceAfter = double.Parse(args[++i], CultureInfo.InvariantCulture);
                        break;
                    case "--dred":
                        // What FREEFALL_DRED=1 does (read when the device is made), as a switch a tester can put on a shortcut
                        Environment.SetEnvironmentVariable("FREEFALL_DRED", "1");
                        break;
                    case "--connect" when i + 1 < args.Length:
                        connectTo = args[++i];
                        break;
                    case "--name" when i + 1 < args.Length:
                        playerName = args[++i];
                        break;
                    case "--user" when i + 1 < args.Length:
                        userArg = args[++i];
                        break;
                    case "--netsim" when i + 1 < args.Length:
                        // latency ms, loss percent: what this client receives is delayed and dropped (LiteNetLib's simulation)
                        var sim = args[++i].Split(',');
                        netLatencyMs = int.Parse(sim[0], CultureInfo.InvariantCulture);
                        netLossPercent = sim.Length > 1 ? int.Parse(sim[1], CultureInfo.InvariantCulture) : 0;
                        break;
                    case "--net-test" when i + 1 < args.Length:
                        // Tests of the server's refusals: "protocol", "build" or "fingerprint" claims a different one
                        Freefall.Net.Net.TestMismatch = args[++i];
                        break;
                }
            }
        }

        /// <summary>
        /// player.log in <see cref="UserFolder"/>: what the engine reports (warnings, errors, LogAlways) and the player's own
        /// lines. The last run's log is kept as player-prev.log. No log at all (the game runs on) when none can be written.
        /// </summary>
        static void StartLog()
        {
            try
            {
                Directory.CreateDirectory(UserFolder);
                var path = Path.Combine(UserFolder, "player.log");
                if (File.Exists(path)) File.Copy(path, Path.Combine(UserFolder, "player-prev.log"), overwrite: true);
                log = new StreamWriter(path, append: false) { AutoFlush = true };
                Freefall.Debug.OnLog += (message, _) => Log(message);
                AppDomain.CurrentDomain.UnhandledException += (s, e) => Log($"[Player] Unhandled: {e.ExceptionObject}");
                Log($"[Player] {DateTime.Now:yyyy-MM-dd HH:mm:ss}, game folder {gameFolder}, log {path}");
            }
            catch (Exception) { log = null; }   // read-only, full, or denied: an IOException is not the only one
        }

        static readonly object logLock = new();

        static void Log(string line)
        {
            lock (logLock)
                log?.WriteLine(line);
        }

        /// <summary>WM messages to the engine's Input: raw mouse movement, buttons, keys.</summary>
        sealed class InputFilter : IMessageFilter
        {
            public bool PreFilterMessage(ref System.Windows.Forms.Message m)
            {
                if (m.Msg == 0x00FF)   // WM_INPUT
                    Input.ProcessRawInput(m.LParam);
                Input.ProcessMessage((uint)m.Msg, (UIntPtr)(long)m.WParam, m.LParam);
                return false;
            }
        }
    }
}
