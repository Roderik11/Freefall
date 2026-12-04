using System.Text.Json;
using Freefall.Hosting;

namespace Freefall.Server.Admin
{
    /// <summary>
    /// The server's admin host: the shared <see cref="CommandHost"/> on localhost (--admin-port, 21730 by default) with the
    /// server's commands and MCP tools, the generic route tools for the game's own commands, the admin page from wwwroot
    /// next to the exe, a WebSocket that carries the log and the status, and the audit log beside the server's log.
    /// Localhost only: an admin reaches it through an SSH tunnel (SERVER_PLAN.md "Security").
    /// </summary>
    static class AdminHost
    {
        public const int DefaultPort = 21730;

        private static readonly JsonSerializerOptions Json = new() { PropertyNamingPolicy = JsonNamingPolicy.CamelCase };

        /// <summary>The page's backlog on connecting: this many of the newest log lines.</summary>
        private const int Backlog = 500;

        public static CommandHost? Start(int port)
        {
            var host = new CommandHost(new CommandHostOptions
            {
                Port = port,
                Name = "freefall-server",
                Version = "1.0.0",
                Instructions = ServerTools.Instructions,
                ToolAssemblies = new[] { typeof(AdminHost).Assembly },
                RouteTools = true,
                WebRoot = Path.Combine(AppContext.BaseDirectory, "wwwroot"),
                WebSocket = true,
                AuditLog = Path.Combine(ServerLog.Folder, "admin-audit.log"),
                Owner = "server",
                StatusTool = "server_status",
            });
            host.Start();
            if (!host.IsListening)
            {
                Program.Log($"[Server] The admin host could not listen on localhost:{port} (another server on that port? --admin-port picks another, 0 turns it off)");
                host.Dispose();
                return null;
            }

            // Every change an admin made, in the server's own log as well (who, what, how it ended)
            host.Audit!.Written += entry =>
                Program.Log($"[Admin] {entry["who"]} {entry["via"]}: {entry["method"]} {entry["path"]}" +
                            (entry["args"] is { } args ? $" {args.ToJsonString()}" : "") + $" -> {entry["status"]}");

            // The page: the newest lines on connecting, then every line and once a second the status
            host.Sockets.Opened += client =>
            {
                var (lines, _) = ServerLog.Tail(Backlog);
                client.Send(JsonSerializer.Serialize(new { type = "backlog", lines = lines.Select(Line) }, Json));
                if (ServerState.Snapshot is { } snapshot)
                    client.Send(JsonSerializer.Serialize(new { type = "status", status = snapshot }, Json));
            };
            ServerLog.Line += entry =>
            {
                if (host.Sockets.Count > 0)
                    host.Sockets.Broadcast(JsonSerializer.Serialize(new { type = "log", line = Line(entry) }, Json));
            };
            ServerState.SecondClosed += snapshot =>
            {
                if (host.Sockets.Count > 0)
                    host.Sockets.Broadcast(JsonSerializer.Serialize(new { type = "status", status = snapshot }, Json));
            };

            Program.Log($"[Server] Admin host on http://localhost:{port}/ (page /, REST /api, MCP /mcp, WebSocket /ws), " +
                        $"audit log {host.Audit.Path}");
            return host;
        }

        private static object Line(ServerLog.Entry e) => new { seq = e.Seq, time = e.Time, text = e.Text };
    }
}
