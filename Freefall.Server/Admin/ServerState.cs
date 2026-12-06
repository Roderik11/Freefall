using System.Diagnostics;
using System.Runtime.InteropServices;
using Freefall.Assets;
using Freefall.Base;

namespace Freefall.Server.Admin
{
    /// <summary>
    /// What the admin host reads about the running server, kept by the main thread: the tick times (every tick's in a ring,
    /// and a line per second for the chart), and a status snapshot made a few times a second. The host's reads (status,
    /// ticks, viewers) take the snapshot from any thread, so a page that polls queues no work on the tick (SERVER_PLAN.md
    /// "Admin and analytics": reads from a snapshot, actions through the queue).
    /// </summary>
    static class ServerState
    {
        /// <summary>Seconds since the server started.</summary>
        public static readonly Stopwatch Clock = Stopwatch.StartNew();
        public static readonly DateTime StartedUtc = DateTime.UtcNow;

        public static string Product = "";
        public static string? BuildVersion;
        public static string GameFolder = "";
        public static int AdminPort;
        public static double TickHz = 60;

        /// <summary>The build's scenes, by name and GUID (what scene/load accepts).</summary>
        public static IReadOnlyList<SceneAsset> Scenes = Array.Empty<SceneAsset>();

        /// <summary>The scene that last finished loading: when (uptime s), how long it took, and whether it failed.</summary>
        public static (string Name, string? Guid, double ReadyAt, double LoadSeconds, string? Error)? LastLoad;

        // --- Ticks ---

        public const int TicksKept = 600;
        public const int SecondsKept = 3600;

        /// <summary>One second of ticks: when it ended (uptime s), how many ran, their mean and longest ms, how many overran.</summary>
        public readonly record struct Second(double T, int N, float Avg, float Max, int Late);

        private static readonly float[] tickMs = new float[TicksKept];
        private static long tickCount;
        private static readonly Second[] seconds = new Second[SecondsKept];
        private static long secondCount;
        private static readonly object secondsGate = new();

        private static double secondStart, secondSum, secondMax;
        private static int secondTicks, secondLate;
        private static double nextSnapshot;

        /// <summary>The latest status (null until the first tick).</summary>
        public static volatile StatusSnapshot? Snapshot;

        /// <summary>A second was closed (main thread): the admin host sends the status to the page.</summary>
        public static event Action<StatusSnapshot>? SecondClosed;

        /// <summary>The ticks begin (main thread): the first second counts from here, and the snapshot is made.</summary>
        public static void Begin()
        {
            secondStart = Clock.Elapsed.TotalSeconds;
            Publish();
        }

        /// <summary>A tick ran for 'ms' (Engine.Tick alone). Main thread, every tick; no allocation but once a second.</summary>
        public static void Ticked(double ms)
        {
            tickMs[tickCount % TicksKept] = (float)ms;
            tickCount++;
            secondTicks++;
            secondSum += ms;
            secondMax = Math.Max(secondMax, ms);
            if (ms > 1000.0 / TickHz) secondLate++;

            double now = Clock.Elapsed.TotalSeconds;
            if (now - secondStart >= 1.0)
            {
                var closed = new Second(Math.Round(now, 2), secondTicks, (float)(secondSum / Math.Max(secondTicks, 1)), (float)secondMax, secondLate);
                lock (secondsGate)
                {
                    seconds[secondCount % SecondsKept] = closed;
                    secondCount++;
                }
                secondStart = now;
                secondSum = secondMax = 0;
                secondTicks = secondLate = 0;
                var snapshot = Publish();
                SecondClosed?.Invoke(snapshot);
            }
            else if (now >= nextSnapshot)
                Publish();
        }

        /// <summary>The last 'count' seconds, oldest first.</summary>
        public static List<Second> Seconds(int count)
        {
            lock (secondsGate)
            {
                long start = Math.Max(Math.Max(0, secondCount - SecondsKept), secondCount - Math.Max(0, count));
                var list = new List<Second>((int)(secondCount - start));
                for (long i = start; i < secondCount; i++)
                    list.Add(seconds[i % SecondsKept]);
                return list;
            }
        }

        /// <summary>The last 'count' ticks' ms, oldest first (a tick may be written while it is read: the values are floats).</summary>
        public static float[] Ticks(int count)
        {
            long end = tickCount;
            long start = Math.Max(Math.Max(0, end - TicksKept), end - Math.Max(0, count));
            var list = new float[end - start];
            for (long i = start; i < end; i++)
                list[i - start] = tickMs[i % TicksKept];
            return list;
        }

        public static long TickCount => tickCount;

        // --- Shutdown ---

        /// <summary>When the server stops (uptime s), and why; null when no shutdown is pending.</summary>
        public static (double At, string? Reason)? ShutdownAt;

        private static readonly int[] Announce = { 600, 300, 120, 60, 30, 10, 5, 4, 3, 2, 1 };
        private static int announced = int.MaxValue;

        /// <summary>Start a countdown (main thread). A second shutdown replaces the first.</summary>
        public static void ScheduleShutdown(double seconds, string? reason)
        {
            // At least half a second: the reply to whoever asked goes out before the host stops
            seconds = Math.Max(0.5, seconds);
            ShutdownAt = (Clock.Elapsed.TotalSeconds + seconds, reason);
            // This line says the first time; the countdown goes on from the next mark under it
            announced = Announce.Where(m => m >= seconds).DefaultIfEmpty(int.MaxValue).Min();
            Program.Log($"[Server] Shutting down in {seconds:0.#} s{(reason != null ? $": {reason}" : "")}");
            Publish();
        }

        public static bool CancelShutdown()
        {
            if (ShutdownAt == null) return false;
            ShutdownAt = null;
            Program.Log("[Server] Shutdown cancelled");
            Publish();
            return true;
        }

        /// <summary>Main thread, every tick: announces the countdown and says when it is time to stop.</summary>
        public static bool ShutdownDue()
        {
            if (ShutdownAt is not { } shutdown) return false;
            double left = shutdown.At - Clock.Elapsed.TotalSeconds;
            if (left <= 0) return true;
            foreach (var mark in Announce)
            {
                if (left <= mark && mark < announced)
                {
                    announced = mark;
                    if (left < mark - 0.5) break; // a mark long passed when the countdown began
                    Program.Log($"[Server] Shutting down in {mark} s{(shutdown.Reason != null ? $": {shutdown.Reason}" : "")}");
                    break;
                }
            }
            return false;
        }

        // --- The snapshot ---

        /// <summary>Make a new status snapshot now (main thread): after a change an admin asked for, and a few times a second.</summary>
        public static StatusSnapshot Publish()
        {
            double now = Clock.Elapsed.TotalSeconds;
            nextSnapshot = now + 0.25;

            var load = SceneManager.Loading;
            var last = Seconds(10);
            var memory = ProcessMemory.Read();
            var snapshot = new StatusSnapshot
            {
                Product = Product,
                BuildVersion = BuildVersion,
                GameFolder = GameFolder,
                Pid = Environment.ProcessId,
                AdminPort = AdminPort,
                StartedUtc = StartedUtc,
                Uptime = Math.Round(now, 1),
                Scene = SceneManager.Current == null ? null : new SceneStatus(SceneManager.Current.Name, SceneManager.Current.Guid,
                    LastLoad?.Name == SceneManager.Current.Name ? LastLoad?.ReadyAt : null,
                    LastLoad?.Name == SceneManager.Current.Name ? LastLoad?.LoadSeconds : null),
                LastLoadError = LastLoad?.Error,
                Loading = load == null ? null : new LoadStatus(load.Name, SceneLoad.Describe(load.Current), load.Activity,
                    Math.Round(load.Progress, 3), Math.Round(load.Seconds, 1)),
                Tick = new TickStatus(
                    TickHz,
                    tickCount,
                    last.Count > 0 ? last[^1].N : 0,
                    last.Count > 0 ? Math.Round(last[^1].Avg, 3) : 0,
                    last.Count > 0 ? Math.Round(last[^1].Max, 3) : 0,
                    last.Count > 0 ? last[^1].Late : 0,
                    last.Count > 0 ? Math.Round(last.Sum(s => s.Avg * s.N) / Math.Max(1, last.Sum(s => s.N)), 3) : 0,
                    last.Count > 0 ? Math.Round(last.Max(s => s.Max), 3) : 0),
                Entities = EntityManager.Entities.Count,
                Memory = new MemoryStatus(
                    Math.Round(GC.GetTotalMemory(false) / 1048576.0, 1),
                    Math.Round(memory.WorkingSet / 1048576.0, 1),
                    Math.Round(memory.Private / 1048576.0, 1),
                    Math.Round(memory.PeakWorkingSet / 1048576.0, 1),
                    new[] { GC.CollectionCount(0), GC.CollectionCount(1), GC.CollectionCount(2) }),
                Viewers = TestViewers.Describe(),
                EngineViewers = Vicinity.Viewers.Count,
                Vicinity = new VicinityStatus(Vicinity.Count, Vicinity.Active),
                Shutdown = ShutdownAt is { } s ? new ShutdownStatus(Math.Round(Math.Max(0, s.At - now), 1), s.Reason) : null,
                Sockets = Program.Host?.Sockets.Count ?? 0,
                GamePort = Freefall.Net.Net.Port,
                Players = ServerPlayers.Describe(),
                Clock = ServerClock.Now(),
            };
            Snapshot = snapshot;
            return snapshot;
        }

        /// <summary>A scene of the build by name (any case) or GUID.</summary>
        public static SceneAsset? FindScene(string nameOrGuid)
            => Scenes.FirstOrDefault(s => string.Equals(s.Name, nameOrGuid, StringComparison.OrdinalIgnoreCase)
                                          || string.Equals(s.Guid, nameOrGuid, StringComparison.OrdinalIgnoreCase));
    }

    public sealed record SceneStatus(string Name, string? Guid, double? ReadyAt, double? LoadSeconds);
    public sealed record LoadStatus(string Name, string Step, string Activity, double Progress, double Seconds);
    public sealed record TickStatus(double Hz, long Count, int Rate, double AvgMs, double MaxMs, int Late, double AvgMs10s, double MaxMs10s);
    public sealed record MemoryStatus(double HeapMB, double WorkingSetMB, double PrivateMB, double PeakWorkingSetMB, int[] Collections);
    public sealed record VicinityStatus(int Registered, int Active);
    public sealed record ShutdownStatus(double InSeconds, string? Reason);
    public sealed record ViewerStatus(int Id, string Name, double X, double Y, double Z, bool OnGround);

    /// <summary>The server as the admin host shows it (GET /api/server/status, MCP server_status, the page).</summary>
    public sealed class StatusSnapshot
    {
        public string Product { get; init; } = "";
        public string? BuildVersion { get; init; }
        public string GameFolder { get; init; } = "";
        public int Pid { get; init; }
        public int AdminPort { get; init; }
        public DateTime StartedUtc { get; init; }
        /// <summary>Seconds since the start.</summary>
        public double Uptime { get; init; }
        /// <summary>The scene loaded now: when it was ready (uptime s) and how long its load took.</summary>
        public SceneStatus? Scene { get; init; }
        public string? LastLoadError { get; init; }
        /// <summary>A load in progress: its step, what it does, how far.</summary>
        public LoadStatus? Loading { get; init; }
        /// <summary>The last second's ticks (rate, mean, longest, how many overran 1/hz) and the last ten seconds'.</summary>
        public TickStatus Tick { get; init; } = null!;
        public int Entities { get; init; }
        public MemoryStatus Memory { get; init; } = null!;
        /// <summary>The test viewers the admin host placed (--viewer and viewer_add).</summary>
        public List<ViewerStatus> Viewers { get; init; } = new();
        /// <summary>Every viewer the world follows (Vicinity.Viewers), the test viewers included.</summary>
        public int EngineViewers { get; init; }
        public VicinityStatus Vicinity { get; init; } = null!;
        public ShutdownStatus? Shutdown { get; init; }
        /// <summary>Pages connected to /ws.</summary>
        public int Sockets { get; init; }
        /// <summary>The UDP port players connect to (0: not listening).</summary>
        public int GamePort { get; init; }
        /// <summary>The players who joined and those still joining: endpoint, round trip, loss, bytes.</summary>
        public List<PlayerStatus> Players { get; init; } = new();
        /// <summary>The game time: day, hour, whether it runs and how fast (POST /api/server/clock sets it).</summary>
        public ClockStatus Clock { get; init; } = null!;
    }

    /// <summary>The process's memory from GetProcessMemoryInfo: cheap, where Process.WorkingSet64 walks every process.</summary>
    static class ProcessMemory
    {
        [StructLayout(LayoutKind.Sequential)]
        private struct Counters
        {
            public uint cb;
            public uint PageFaultCount;
            public nuint PeakWorkingSetSize;
            public nuint WorkingSetSize;
            public nuint QuotaPeakPagedPoolUsage;
            public nuint QuotaPagedPoolUsage;
            public nuint QuotaPeakNonPagedPoolUsage;
            public nuint QuotaNonPagedPoolUsage;
            public nuint PagefileUsage;
            public nuint PeakPagefileUsage;
            public nuint PrivateUsage;
        }

        [DllImport("kernel32.dll", EntryPoint = "K32GetProcessMemoryInfo", SetLastError = true)]
        private static extern bool GetProcessMemoryInfo(IntPtr process, out Counters counters, uint size);

        [DllImport("kernel32.dll")]
        private static extern IntPtr GetCurrentProcess();

        public static (long WorkingSet, long Private, long PeakWorkingSet) Read()
        {
            var size = (uint)Marshal.SizeOf<Counters>();
            if (!GetProcessMemoryInfo(GetCurrentProcess(), out var c, size))
                return (Environment.WorkingSet, 0, 0);
            return ((long)c.WorkingSetSize, (long)c.PrivateUsage, (long)c.PeakWorkingSetSize);
        }
    }
}
