using System.Diagnostics;
using System.Drawing;
using System.Windows.Forms;
using Freefall.Server.Admin;

namespace Freefall.Server
{
    /// <summary>
    /// The server in the notification area (the user, 2026-12-05: a server started without a console was to be found only
    /// in the Task Manager). Its icon says on hover what it runs: the scene or the load under way, the players and the
    /// tick, from the status the admin host shows (ServerState.Snapshot, published once a second). Its menu opens the admin
    /// page and the log, and shuts the server down through the same countdown as the page's (ServerState.ScheduleShutdown,
    /// asked of the main thread: <see cref="TakeShutdown"/>). A balloon says when the scene is ready.
    ///
    /// The icon has a thread of its own with a message loop (the server's own loop is the ticks'). Only where somebody is
    /// logged on to see it (Environment.UserInteractive): a server run as a service or over a remote shell has none, as
    /// with --no-tray.
    /// </summary>
    static class ServerTray
    {
        static Thread? thread;
        static NotifyIcon? icon;
        static SynchronizationContext? context;
        static volatile bool shutdownAsked;
        static bool readyTold;

        /// <summary>Puts the icon in the notification area, if there is one to see.</summary>
        public static void Start()
        {
            if (thread != null || !Environment.UserInteractive) return;
            var started = new ManualResetEventSlim();
            thread = new Thread(() => Run(started)) { Name = "Server tray", IsBackground = true };
            thread.SetApartmentState(ApartmentState.STA);
            thread.Start();
            started.Wait(2000);
        }

        /// <summary>Takes the icon away (it would stay in the notification area until the mouse passed over it).</summary>
        public static void Stop()
        {
            var at = context;
            if (at == null) return;
            try
            {
                at.Send(_ =>
                {
                    if (icon != null)
                    {
                        icon.Visible = false;
                        icon.Dispose();
                        icon = null;
                    }
                    Application.ExitThread();
                }, null);
            }
            catch (Exception) { }
            context = null;
        }

        /// <summary>Whether Shut down was clicked since the last look (main thread, between ticks).</summary>
        public static bool TakeShutdown()
        {
            if (!shutdownAsked) return false;
            shutdownAsked = false;
            return true;
        }

        static void Run(ManualResetEventSlim started)
        {
            try
            {
                Application.EnableVisualStyles();
                context = new WindowsFormsSynchronizationContext();
                SynchronizationContext.SetSynchronizationContext(context);

                var menu = new ContextMenuStrip();
                menu.Items.Add("Open the admin page", null, (_, _) => OpenAdminPage());
                menu.Items.Add("Open the log", null, (_, _) => Open(ServerLog.FilePath));
                menu.Items.Add(new ToolStripSeparator());
                menu.Items.Add("Shut down", null, (_, _) => shutdownAsked = true);

                icon = new NotifyIcon
                {
                    Icon = OwnIcon(),
                    Text = $"{ServerState.Product} server: starting",
                    ContextMenuStrip = menu,
                    Visible = true,
                };
                icon.DoubleClick += (_, _) => OpenAdminPage();

                var timer = new System.Windows.Forms.Timer { Interval = 1000 };
                timer.Tick += (_, _) => Show();
                timer.Start();
                started.Set();
                Application.Run();
                timer.Dispose();
            }
            catch (Exception e)
            {
                started.Set();
                Program.Log($"[Server] No icon in the notification area: {e.Message}");
            }
        }

        // The hover text (at most 127 characters) and, once, a balloon when the scene is ready
        static void Show()
        {
            var shown = icon;
            var status = ServerState.Snapshot;
            if (shown == null || status == null) return;
            string text;
            if (status.Shutdown != null) text = $"{status.Product} server: shutting down";
            else if (status.Loading is { } load) text = $"{status.Product} server: loading {load.Name} ({load.Progress:P0})";
            else if (status.Scene is { } scene)
            {
                int players = status.Players.Count(p => p.State == "joined");
                text = $"{status.Product} server: {scene.Name}, {players} player{(players == 1 ? "" : "s")}, {status.Tick.AvgMs10s:0.0} ms a tick";
                if (!readyTold && scene.ReadyAt != null)
                {
                    readyTold = true;
                    shown.ShowBalloonTip(4000, $"{status.Product} server", $"{scene.Name} is ready: players can join on UDP {status.GamePort}", ToolTipIcon.Info);
                }
            }
            else text = $"{status.Product} server: starting";
            shown.Text = text.Length > 127 ? text[..127] : text;
        }

        // The server exe's own icon (the game's, when the publish gave it one), else Windows' plain one
        static Icon OwnIcon()
        {
            try
            {
                var exe = Environment.ProcessPath;
                if (exe != null && Icon.ExtractAssociatedIcon(exe) is { } own) return own;
            }
            catch (Exception) { }
            return SystemIcons.Application;
        }

        static void OpenAdminPage()
        {
            int port = ServerState.AdminPort;
            if (port > 0) Open($"http://localhost:{port}/");
        }

        static void Open(string? what)
        {
            if (string.IsNullOrEmpty(what)) return;
            try { Process.Start(new ProcessStartInfo(what) { UseShellExecute = true }); }
            catch (Exception e) { Program.Log($"[Server] Could not open {what}: {e.Message}"); }
        }
    }
}
