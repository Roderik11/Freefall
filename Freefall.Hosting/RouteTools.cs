using System.ComponentModel;
using System.Text.Json;
using System.Text.Json.Nodes;
using ModelContextProtocol.Protocol;
using ModelContextProtocol.Server;

namespace Freefall.Hosting
{
    /// <summary>
    /// Every route over MCP. A project's scripts declare commands (kick, give an item, set the weather) without MCP tools of
    /// their own; these two reach them. Added by <see cref="CommandHostOptions.RouteTools"/>.
    /// </summary>
    [McpServerToolType]
    public static class RouteTools
    {
        [McpServerTool(Name = "routes", Title = "List command routes", ReadOnly = true, OpenWorld = false)]
        [Description("Every REST route this host serves: method, pattern, the command's type and assembly (the engine, the server, " +
                     "or the game's scripts) and its description. Call one with route_call.")]
        public static CallToolResult Routes([Description("Only routes whose pattern, type or assembly contains this")] string? filter = null)
        {
            var host = CommandHost.Current;
            if (host == null) return McpBridge.Error("The command server is not running.");

            var list = new JsonArray();
            foreach (var r in host.Routes)
            {
                if (filter != null && !(r.Pattern.Contains(filter, StringComparison.OrdinalIgnoreCase)
                                        || r.Type.Contains(filter, StringComparison.OrdinalIgnoreCase)
                                        || r.Assembly.Contains(filter, StringComparison.OrdinalIgnoreCase)))
                    continue;
                list.Add(new JsonObject
                {
                    ["method"] = r.Method,
                    ["pattern"] = r.Pattern,
                    ["type"] = r.Type,
                    ["assembly"] = r.Assembly,
                    ["description"] = r.Description,
                });
            }
            return new CallToolResult { Content = [new TextContentBlock { Text = list.ToJsonString() }] };
        }

        [McpServerTool(Name = "route_call", Title = "Call a command route", OpenWorld = false)]
        [Description("Call any route 'routes' lists, as REST would: e.g. method 'POST', path '/api/game/broadcast', body {\"text\": \"...\"}. " +
                     "Path parameters go into the path, query parameters after '?'. Calls that change something are audited.")]
        public static Task<CallToolResult> RouteCall(
            [Description("GET, POST, ...")] string method,
            [Description("The path with its parameters and query, e.g. /api/server/viewers/2/move")] string path,
            [Description("JSON body (POST)")] JsonObject? body = null)
            => McpBridge.Call(method.ToUpperInvariant(), path, body?.ToJsonString());
    }
}
