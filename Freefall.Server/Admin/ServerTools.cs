using System.ComponentModel;
using System.Text.Json;
using Freefall.Hosting;
using ModelContextProtocol.Protocol;
using ModelContextProtocol.Server;

namespace Freefall.Server.Admin
{
    /// <summary>
    /// The server's MCP tools: the admin routes for Claude, as the editor's tools are for the editor. Commands the game's
    /// scripts declare are reached with 'routes' and 'route_call' (Freefall.Hosting.RouteTools).
    /// </summary>
    [McpServerToolType]
    public static class ServerTools
    {
        public const string Instructions =
            "Controls a running Freefall dedicated server (a published game with no window, ticking at a fixed rate). " +
            "Start with server_status: scene, load in progress, tick times, entities, memory, test viewers, players, uptime. " +
            "player_list shows who is connected over the game's UDP port, with account, round trip, loss and bytes; " +
            "account_list the store's accounts (one account = one character) with their items and who is on. " +
            "Reads (status, ticks, log, viewers) come from a snapshot and never wait for a tick; engine_stats and profiler run " +
            "between ticks. Everything that changes something (scene_load, viewer_*, server_shutdown, route_call with POST) " +
            "goes into the audit log (audit_log). Test viewers stand in for players: the world cells, the terrain's collision " +
            "and the NPCs follow them. Commands the game's scripts declare are listed by 'routes' and called with 'route_call'. " +
            "The same routes answer REST at /api on this port, and the admin page is at /.";

        [McpServerTool(Name = "server_status", Title = "Server status", ReadOnly = true, OpenWorld = false)]
        [Description("The server now: product and build, scene (when it was ready, how long it loaded), a load in progress " +
                     "(step, activity, progress), ticks (target hz, last second's rate, mean, longest and late ticks, the last ten " +
                     "seconds' mean and longest), entities, memory (managed heap, working set, private bytes, GC counts), test " +
                     "viewers, viewers the world follows, uptime, a pending shutdown, pages connected. Call this first.")]
        public static Task<CallToolResult> Status() => McpBridge.Get("/api/server/status");

        [McpServerTool(Name = "server_ticks", Title = "Tick times", ReadOnly = true, OpenWorld = false)]
        [Description("Tick times: a line per second (t = uptime s, n = ticks, avg and max ms, late = ticks over 1/hz) and the last " +
                     "ticks one by one. For where a tick's time goes, use 'profiler'.")]
        public static Task<CallToolResult> Ticks(
            [Description("Seconds of history (at most 3600)")] int seconds = 60,
            [Description("Single ticks (at most 600)")] int ticks = 60)
            => McpBridge.Get("/api/server/ticks", ("seconds", seconds), ("ticks", ticks));

        [McpServerTool(Name = "scene_list", Title = "List scenes", ReadOnly = true, OpenWorld = false)]
        [Description("The build's scenes (name, guid), and the one loaded or loading.")]
        public static Task<CallToolResult> Scenes() => McpBridge.Get("/api/server/scenes");

        [McpServerTool(Name = "scene_load", Title = "Load scene", Destructive = true, OpenWorld = false)]
        [Description("Load a scene of the build by name or GUID (scene_list). A load in progress is superseded. Waits until the " +
                     "scene is ready unless wait=false (TestWorld takes about a minute), then returns the status.")]
        public static async Task<CallToolResult> LoadScene(
            [Description("Scene name (any case) or GUID")] string scene,
            [Description("Wait until the load is done")] bool wait = true,
            [Description("Max seconds to wait")] int waitSeconds = 600)
        {
            var start = await McpBridge.Post("/api/server/scene/load", new { scene });
            if (start.IsError == true || !wait) return start;

            // The snapshot shows the load from the tick after the command ran; until then it may still say nothing loads
            var deadline = DateTime.UtcNow.AddSeconds(waitSeconds);
            await Task.Delay(300);
            while (DateTime.UtcNow < deadline)
            {
                var s = ServerState.Snapshot;
                if (s != null && s.Loading == null) break;
                await Task.Delay(500);
            }
            var status = await McpBridge.Get("/api/server/status");
            if (ServerState.Snapshot?.Loading != null)
                return McpBridge.Error($"Still loading after {waitSeconds} s: {TextOf(status)}");
            return status;
        }

        [McpServerTool(Name = "engine_stats", Title = "Engine stats", ReadOnly = true, OpenWorld = false)]
        [Description("Engine stats for what runs on a server: ticks, entities, world cells (records, cells, what is made of them " +
                     "near the viewers), video memory by maker, on-demand textures, the clock, environment and weather, decals, " +
                     "and the system tree in update order with each system's time in the last tick.")]
        public static Task<CallToolResult> EngineStats() => McpBridge.Get("/api/debug/stats");

        [McpServerTool(Name = "profiler", Title = "Profiler", ReadOnly = true, OpenWorld = false)]
        [Description("Where the tick's time goes: 'tree' is main-thread CPU time (the tick's phases, systems, each component " +
                     "type's loop, the admin commands), 'gpuTree' the GPU's where it is timed. Average and max ms over the last " +
                     "'frames' ticks (max 300); 'slowest' shows the slowest of them instead, 'frame' one tick by index (from " +
                     "longFrames: every tick over 100 ms). Sections under 'minMs' (unless they spike to 10x that) are left out.")]
        public static Task<CallToolResult> Profiler(int frames = 120, double minMs = 0.05, bool slowest = false,
            [Description("One recorded tick by index (from longFrames); -1 = none")] long frame = -1)
            => McpBridge.Get("/api/debug/profiler", ("frames", frames), ("minMs", minMs), ("slowest", slowest), ("frame", frame));

        [McpServerTool(Name = "console_log", Title = "Server log", ReadOnly = true, OpenWorld = false)]
        [Description("The server's log (its own [Server] lines and the engine's), oldest first, each with a sequence number. " +
                     "'offset' skips that many of the newest lines (paging back); 'after' returns the lines after that sequence " +
                     "number instead (following the log).")]
        public static Task<CallToolResult> ConsoleLog(int count = 50, int offset = 0,
            [Description("Only lines after this sequence number; -1 = the newest")] long after = -1)
            => McpBridge.Get("/api/console/log", ("count", count), ("offset", offset), ("after", after));

        [McpServerTool(Name = "player_list", Title = "List players", ReadOnly = true, OpenWorld = false)]
        [Description("The players connected over the game's UDP port: id, name, state (joined, or joining: loading the server's " +
                     "scene), endpoint, round trip ms, loss %, bytes and packets in and out, when they joined and for how long, " +
                     "and the account in the store (0: none, or its key not yet checked).")]
        public static Task<CallToolResult> Players() => McpBridge.Get("/api/server/players");

        [McpServerTool(Name = "account_list", Title = "List accounts", ReadOnly = true, OpenWorld = false)]
        [Description("The store's accounts (world.db; one account = one character, tied to the key on its player's PC): id, " +
                     "name, created and last seen (UTC), when its character was last saved, its item count, and whether it is " +
                     "on (joined or joining, with its player id). Also the store: file, schema, the writer's snapshots (every " +
                     "5 s), characters and items written and deleted, failures, the last write's ms, what is queued.")]
        public static Task<CallToolResult> Accounts([Description("At most this many accounts, oldest first")] int limit = 1000)
            => McpBridge.Get("/api/server/accounts", ("limit", limit));

        [McpServerTool(Name = "viewer_list", Title = "List viewers", ReadOnly = true, OpenWorld = false)]
        [Description("The test viewers (id, name, position, whether they stand on the ground), and how many viewers the world follows.")]
        public static Task<CallToolResult> Viewers() => McpBridge.Get("/api/server/viewers");

        [McpServerTool(Name = "viewer_add", Title = "Add viewer", OpenWorld = false)]
        [Description("Add a test viewer at world x, z: a stand-in for a player that the world cells, the terrain's collision and " +
                     "the NPCs' rings follow. Without y it stands on the ground (and again after each load). Returns its id.")]
        public static Task<CallToolResult> AddViewer(float x, float z,
            [Description("Height; omit to stand on the ground")] float? y = null,
            [Description("A name for the log and the page")] string? name = null)
            => McpBridge.Post("/api/server/viewers", new { x, z, y, name });

        [McpServerTool(Name = "viewer_move", Title = "Move viewer", Idempotent = true, OpenWorld = false)]
        [Description("Move a test viewer to world x, z (and y, or on the ground).")]
        public static Task<CallToolResult> MoveViewer(int id, float x, float z,
            [Description("Height; omit to stand on the ground")] float? y = null)
            => McpBridge.Post($"/api/server/viewers/{id}/move", new { x, z, y });

        [McpServerTool(Name = "viewer_remove", Title = "Remove viewer", Destructive = true, OpenWorld = false)]
        [Description("Remove a test viewer.")]
        public static Task<CallToolResult> RemoveViewer(int id) => McpBridge.Post($"/api/server/viewers/{id}/remove");

        [McpServerTool(Name = "server_shutdown", Title = "Shut down", Destructive = true, OpenWorld = false)]
        [Description("Stop the server after a countdown, announced in the log (600, 300, 120, 60, 30, 10, 5..1 s before); 0 = now. " +
                     "cancel=true cancels a pending one. The process exits: nothing restarts it.")]
        public static Task<CallToolResult> Shutdown(
            [Description("Seconds before it stops")] double seconds = 0,
            [Description("Why, for the log and the audit")] string? reason = null,
            [Description("Cancel a pending shutdown instead")] bool cancel = false)
            => cancel ? McpBridge.Post("/api/server/shutdown/cancel") : McpBridge.Post("/api/server/shutdown", new { seconds, reason });

        [McpServerTool(Name = "server_clock", Title = "Game time", OpenWorld = false)]
        [Description("The game time, read or set. With no arguments it reads it: day, hour, whether it runs and how fast. " +
                     "'hour' sets that hour of today, as the Dev tab's slider does (earlier hours go back); 'day' moves the " +
                     "calendar (moons and the climate's weather with it); 'running' false stops the clock at its hour; 'rate' " +
                     "paces it in game seconds per real second (TestWorld's 3.6: a game hour in about 17 min). Every player's " +
                     "clock follows at once, and the weather, the sky and the NPCs' days with it.")]
        public static Task<CallToolResult> Clock(
            [Description("Hour of the day: 21.5, or \"21:30\"")] string? hour = null,
            [Description("Day number, 0 or more")] int? day = null,
            [Description("Run (true) or stop (false) the clock")] bool? running = null,
            [Description("Game seconds per real second")] float? rate = null)
        {
            if (hour == null && day == null && running == null && rate == null) return McpBridge.Get("/api/server/clock");
            return McpBridge.Post("/api/server/clock", new { hour, day, running, rate });
        }

        [McpServerTool(Name = "audit_log", Title = "Audit log", ReadOnly = true, OpenWorld = false)]
        [Description("The audit log's last entries: every command that changed something, when, from which endpoint and client, " +
                     "with what arguments and its status.")]
        public static Task<CallToolResult> Audit(int count = 50) => McpBridge.Get("/api/server/audit", ("count", count));

        private static string TextOf(CallToolResult result)
            => result.Content.OfType<TextContentBlock>().FirstOrDefault()?.Text ?? "";
    }
}
