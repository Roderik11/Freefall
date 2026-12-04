using System.ComponentModel;
using System.Globalization;
using System.Text.Json;
using Freefall.Base;
using Freefall.Commands;
using Freefall.Components;
using Freefall.Graphics;
using Freefall.Hosting;
using Freefall.World;

namespace Freefall.Server.Admin
{
    // The server's admin commands (SERVER_PLAN.md "Admin and analytics"). Reads that a page polls (status, ticks, viewers,
    // the log) are IAsyncCommands that take the snapshot or a ring off the main thread; everything that touches the engine
    // or changes something runs on the main thread between ticks. Every non-GET command is audited by the host.

    [CommandRoute("GET", "/api/server/status")]
    [Description("The server now: scene, load in progress, ticks (last second and last ten), entities, memory, viewers, uptime, a pending shutdown.")]
    public sealed class StatusCommand : Command, IAsyncCommand
    {
        public override CommandResult Execute(CommandContext context) => CommandResult.Json(ServerState.Publish());

        public Task<CommandResult> ExecuteAsync(CommandContext context)
            => Task.FromResult(ServerState.Snapshot is { } snapshot
                ? CommandResult.Json(snapshot)
                : CommandResult.Error(503, "The server has not ticked yet"));
    }

    [CommandRoute("GET", "/api/server/ticks")]
    [Description("Tick times: a line per second (t = uptime s, n ticks, avg and max ms, late = over 1/hz) for 'seconds' (600, at most 3600), and the last 'ticks' ticks' ms (120, at most 600).")]
    public sealed class TicksCommand : Command, IAsyncCommand
    {
        public override CommandResult Execute(CommandContext context) => ExecuteAsync(context).Result;

        public Task<CommandResult> ExecuteAsync(CommandContext context)
        {
            var q = context.Query;
            int seconds = q.TryGetValue("seconds", out var s) && int.TryParse(s, out var sv) ? Math.Clamp(sv, 0, ServerState.SecondsKept) : 600;
            int ticks = q.TryGetValue("ticks", out var t) && int.TryParse(t, out var tv) ? Math.Clamp(tv, 0, ServerState.TicksKept) : 120;
            return Task.FromResult(CommandResult.Json(new
            {
                hz = ServerState.TickHz,
                budgetMs = Math.Round(1000.0 / ServerState.TickHz, 3),
                seconds = ServerState.Seconds(seconds).Select(x => new { t = x.T, n = x.N, avg = Math.Round(x.Avg, 3), max = Math.Round(x.Max, 3), late = x.Late }),
                ticks = ServerState.Ticks(ticks).Select(x => Math.Round(x, 3)),
            }));
        }
    }

    [CommandRoute("GET", "/api/console/log")]
    [Description("The server's log (its own lines and the engine's), oldest first: 'count' newest lines (50), 'offset' newest ones skipped, or the first 'count' after sequence number 'after'.")]
    public sealed class LogCommand : Command, IAsyncCommand
    {
        public override CommandResult Execute(CommandContext context) => ExecuteAsync(context).Result;

        public Task<CommandResult> ExecuteAsync(CommandContext context)
        {
            var q = context.Query;
            int count = q.TryGetValue("count", out var c) && int.TryParse(c, out var cv) ? Math.Clamp(cv, 0, ServerLog.Keep) : 50;
            int offset = q.TryGetValue("offset", out var o) && int.TryParse(o, out var ov) ? Math.Max(0, ov) : 0;
            long after = q.TryGetValue("after", out var a) && long.TryParse(a, out var av) ? av : -1;
            var (lines, total) = ServerLog.Tail(count, offset, after);
            return Task.FromResult(CommandResult.Json(new
            {
                total,
                count = lines.Count,
                file = ServerLog.FilePath,
                entries = lines.Select(e => new { seq = e.Seq, time = e.Time, message = e.Text }),
            }));
        }
    }

    [CommandRoute("GET", "/api/server/scenes")]
    [Description("The build's scenes (name, guid) and which is loaded or loading.")]
    public sealed class ScenesCommand : Command
    {
        public override CommandResult Execute(CommandContext context) => CommandResult.Json(new
        {
            current = SceneManager.Current?.Name,
            loading = SceneManager.Loading?.Name,
            scenes = ServerState.Scenes.Select(s => new { name = s.Name, guid = s.Guid }),
        });
    }

    [CommandRoute("POST", "/api/server/scene/load", WhileLoading = true)]
    [Description("Load a scene of the build by name or GUID: {\"scene\": \"Startup\"}. Returns at once; the status shows the load. A load in progress is superseded.")]
    public sealed class LoadSceneCommand : Command
    {
        public override CommandResult Execute(CommandContext context)
        {
            using var body = context.ParseBody();
            var name = body.RootElement.TryGetProperty("scene", out var s) ? s.GetString() : null;
            if (string.IsNullOrWhiteSpace(name))
                return CommandResult.BadRequest("Give 'scene': a scene name or GUID (GET /api/server/scenes lists them)");
            var scene = ServerState.FindScene(name);
            if (scene == null)
                return CommandResult.NotFound($"The game has no scene '{name}' ({string.Join(", ", ServerState.Scenes.Select(x => x.Name))})");

            Program.Log($"[Server] Loading {scene.Name} (admin: {context.Caller ?? "internal"})");
            Program.StartLoad(scene);
            ServerState.Publish();
            return CommandResult.Json(new { status = "loading", scene = scene.Name, guid = scene.Guid });
        }
    }

    [CommandRoute("GET", "/api/debug/stats")]
    [Description("Engine stats as the editor's engine_stats has them, for what runs on a server: ticks, entities, world cells, " +
                 "video memory by maker, on-demand textures, the clock and weather, decals, the system tree with each system's time.")]
    public sealed class EngineStatsCommand : Command
    {
        public override CommandResult Execute(CommandContext context)
        {
            return CommandResult.Json(new
            {
                tickCount = Engine.TickCount,
                frameIndex = Engine.FrameIndex,
                deltaMs = Time.DeltaMilliseconds,
                entityCount = EntityManager.Entities.Count,
                meshRegistryCount = Safe(() => MeshRegistry.Count),
                pcgExecutions = Safe(() => PCGComponent.ExecuteCount),
                vicinity = new { registered = Vicinity.Count, active = Vicinity.Active, viewers = Vicinity.Viewers.Count },
                // The game time, and what the weather is made of now
                clock = Safe(() => new { day = GameClock.Day, timeOfDay = GameClock.TimeOfDay, hours = GameClock.Hours, running = GameClock.Running, GameClock.GameSecondsPerSecond }),
                environment = Safe(() => ComponentCache<EnvironmentController>.All.Count > 0 ? ComponentCache<EnvironmentController>.All[0].Describe() : null),
                weather = Safe(() => Weather.Describe()),
                decals = Safe(() => DecalBuffer.Instance?.Describe()),
                // Video memory: what this process has in the adapter's local memory and the budget the OS gives it (MiB),
                // every committed resource by its maker, and the on-demand textures (none should be held: nothing draws)
                vram = Safe(() => Engine.Device?.DescribeVideoMemory()),
                gpuMemory = Safe(() => Engine.Device != null ? GpuMemory.Describe(Engine.Device) : null),
                onDemandTextures = Safe(() => OnDemandTextures.Describe()),
                // The world cells: records, cells, what is made of them near the viewers
                worldCells = Safe(() => WorldCells.Describe()),
                // System tree in update order, one "Name  ms" line per system (indent = nesting)
                systems = Safe(() => Systems.Describe().Split('\n', StringSplitOptions.RemoveEmptyEntries)),
            });
        }

        // One part that throws on a server (something that expects a view) must not cost the rest
        private static object? Safe(Func<object?> part)
        {
            try { return part(); }
            catch (Exception ex) { return $"<{ex.GetType().Name}: {ex.Message}>"; }
        }
    }

    [CommandRoute("GET", "/api/debug/profiler")]
    [Description("The profiler's tree over the last 'frames' ticks (120): the tick's phases and systems with avg and max ms; 'slowest=true' or 'frame=<index>' for one tick. As the editor's profiler.")]
    public sealed class ProfilerCommand : Command
    {
        public override CommandResult Execute(CommandContext context) => CommandResult.Json(ProfilerReport.Build(context.Query));
    }

    [CommandRoute("GET", "/api/server/players")]
    [Description("The players: id, name, state (joined, or joining: loading the scene), endpoint, round trip ms, loss %, bytes and packets in and out, when they joined and for how long. The UDP port they connect to.")]
    public sealed class PlayersCommand : Command, IAsyncCommand
    {
        public override CommandResult Execute(CommandContext context)
            => CommandResult.Json(new { port = Freefall.Net.Net.Port, players = ServerPlayers.Describe() });

        public Task<CommandResult> ExecuteAsync(CommandContext context)
            => Task.FromResult(ServerState.Snapshot is { } s
                ? CommandResult.Json(new { port = s.GamePort, players = s.Players })
                : CommandResult.Error(503, "The server has not ticked yet"));
    }

    [CommandRoute("GET", "/api/server/viewers")]
    [Description("The test viewers (id, name, position, whether they stand on the ground) and how many viewers the world follows.")]
    public sealed class ViewersCommand : Command, IAsyncCommand
    {
        public override CommandResult Execute(CommandContext context) => CommandResult.Json(new { viewers = TestViewers.Describe(), all = Vicinity.Viewers.Count });

        public Task<CommandResult> ExecuteAsync(CommandContext context)
            => Task.FromResult(ServerState.Snapshot is { } s
                ? CommandResult.Json(new { viewers = s.Viewers, all = s.EngineViewers })
                : CommandResult.Error(503, "The server has not ticked yet"));
    }

    [CommandRoute("POST", "/api/server/viewers")]
    [Description("Add a test viewer: {\"x\": 1744, \"z\": 1765, \"y\": 31, \"name\": \"north gate\"}; without y it stands on the ground. The world cells, the terrain's collision and the NPCs' rings follow it.")]
    public sealed class AddViewerCommand : Command
    {
        public override CommandResult Execute(CommandContext context)
        {
            if (!ViewerArgs.TryRead(context, out var x, out var z, out var y, out var name, out var error)) return error!;
            int id = TestViewers.Add(name, x, z, y);
            Program.Log($"[Server] Viewer {id} added at {x:0.#}, {z:0.#} (admin: {context.Caller ?? "internal"})");
            ServerState.Publish();
            return CommandResult.Json(new { id, viewers = TestViewers.Describe() });
        }
    }

    [CommandRoute("POST", "/api/server/viewers/{id}/move")]
    [Description("Move a test viewer: {\"x\": ..., \"z\": ..., \"y\": ...}; without y it stands on the ground.")]
    public sealed class MoveViewerCommand : Command
    {
        public override CommandResult Execute(CommandContext context)
        {
            int id = context.GetInt("id");
            if (!ViewerArgs.TryRead(context, out var x, out var z, out var y, out _, out var error)) return error!;
            if (!TestViewers.Move(id, x, z, y)) return CommandResult.NotFound($"No viewer {id}");
            ServerState.Publish();
            return CommandResult.Json(new { id, viewers = TestViewers.Describe() });
        }
    }

    [CommandRoute("POST", "/api/server/viewers/{id}/remove")]
    [Description("Remove a test viewer.")]
    public sealed class RemoveViewerCommand : Command
    {
        public override CommandResult Execute(CommandContext context)
        {
            int id = context.GetInt("id");
            if (!TestViewers.Remove(id)) return CommandResult.NotFound($"No viewer {id}");
            Program.Log($"[Server] Viewer {id} removed (admin: {context.Caller ?? "internal"})");
            ServerState.Publish();
            return CommandResult.Json(new { removed = id, viewers = TestViewers.Describe() });
        }
    }

    [CommandRoute("POST", "/api/server/shutdown", WhileLoading = true)]
    [Description("Stop the server after a countdown: {\"seconds\": 60, \"reason\": \"update\"}; 0 = now. The log announces it (60, 30, 10, 5..1 s). A new one replaces a pending one.")]
    public sealed class ShutdownCommand : Command
    {
        public override CommandResult Execute(CommandContext context)
        {
            using var body = context.ParseBody();
            var root = body.RootElement;
            double seconds = root.TryGetProperty("seconds", out var s) && s.TryGetDouble(out var sv) ? Math.Max(0, sv) : 0;
            string? reason = root.TryGetProperty("reason", out var r) && r.ValueKind == JsonValueKind.String ? r.GetString() : null;
            ServerState.ScheduleShutdown(seconds, reason);
            return CommandResult.Json(new { status = "shutting down", seconds, reason });
        }
    }

    [CommandRoute("POST", "/api/server/shutdown/cancel", WhileLoading = true)]
    [Description("Cancel a pending shutdown.")]
    public sealed class CancelShutdownCommand : Command
    {
        public override CommandResult Execute(CommandContext context)
            => ServerState.CancelShutdown()
                ? CommandResult.Json(new { status = "cancelled" })
                : CommandResult.Error(409, "No shutdown is pending");
    }

    [CommandRoute("GET", "/api/server/audit")]
    [Description("The audit log's last 'count' lines (50): every command that changed something, who sent it (endpoint, way in, User-Agent), when, with what arguments and how it ended.")]
    public sealed class AuditCommand : Command, IAsyncCommand
    {
        public override CommandResult Execute(CommandContext context) => ExecuteAsync(context).Result;

        public Task<CommandResult> ExecuteAsync(CommandContext context)
        {
            var audit = CommandHost.Current?.Audit;
            if (audit == null) return Task.FromResult(CommandResult.Error(404, "No audit log"));
            int count = context.Query.TryGetValue("count", out var c) && int.TryParse(c, out var cv) ? Math.Clamp(cv, 1, 5000) : 50;
            var lines = audit.Tail(count);
            // Each line is a JSON object already: the reply is their array
            return Task.FromResult(new CommandResult { Body = $"{{\"file\":{JsonSerializer.Serialize(audit.Path)},\"entries\":[{string.Join(",", lines)}]}}" });
        }
    }

    [CommandRoute("GET", "/api/routes")]
    [Description("Every route this host serves, with the command's type, assembly and description.")]
    public sealed class RoutesCommand : Command, IAsyncCommand
    {
        public override CommandResult Execute(CommandContext context) => ExecuteAsync(context).Result;

        public Task<CommandResult> ExecuteAsync(CommandContext context)
            => Task.FromResult(CommandResult.Json(CommandHost.Current?.Routes ?? Array.Empty<RouteInfo>()));
    }

    static class ViewerArgs
    {
        public static bool TryRead(CommandContext context, out float x, out float z, out float? y, out string? name, out CommandResult? error)
        {
            x = z = 0;
            y = null;
            name = null;
            error = null;
            using var body = context.ParseBody();
            var root = body.RootElement;
            if (!root.TryGetProperty("x", out var xs) || !xs.TryGetSingle(out x) || !root.TryGetProperty("z", out var zs) || !zs.TryGetSingle(out z))
            {
                error = CommandResult.BadRequest("Give 'x' and 'z' (world metres), and 'y' to place it at a height instead of on the ground");
                return false;
            }
            if (root.TryGetProperty("y", out var ys) && ys.ValueKind == JsonValueKind.Number) y = ys.GetSingle();
            if (root.TryGetProperty("name", out var n) && n.ValueKind == JsonValueKind.String) name = n.GetString();
            return true;
        }
    }
}
