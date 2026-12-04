using System.Collections.Concurrent;
using System.ComponentModel;
using System.Net;
using System.Reflection;
using System.Text;
using System.Text.RegularExpressions;
using Freefall.Base;
using Freefall.Commands;
using Freefall.Reflection;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.FileProviders;
using Microsoft.Extensions.Logging;

namespace Freefall.Hosting
{
    /// <summary>What a <see cref="CommandHost"/> serves and how it names itself.</summary>
    public sealed class CommandHostOptions
    {
        /// <summary>The port on localhost. Nothing listens on any other address.</summary>
        public int Port { get; init; }

        /// <summary>The MCP server's name and version (what an MCP client shows).</summary>
        public string Name { get; init; } = "freefall";
        public string Version { get; init; } = "1.0.0";

        /// <summary>The MCP server's instructions to the model.</summary>
        public string? Instructions { get; init; }

        /// <summary>Assemblies whose [McpServerToolType] classes become MCP tools.</summary>
        public IReadOnlyList<Assembly> ToolAssemblies { get; init; } = Array.Empty<Assembly>();

        /// <summary>
        /// Adds the MCP tools 'routes' and 'route_call' (<see cref="RouteTools"/>): every route over MCP, the commands a
        /// project's scripts declare included, which have no tools of their own.
        /// </summary>
        public bool RouteTools { get; init; }

        /// <summary>"POST /api/..." routes that may run while a scene loads, besides GETs and [CommandRoute(WhileLoading = true)].</summary>
        public IReadOnlyCollection<string> AllowedWhileLoading { get; init; } = Array.Empty<string>();

        /// <summary>A folder of static files served at / (index.html by default), or null for none.</summary>
        public string? WebRoot { get; init; }

        /// <summary>A WebSocket at /ws whose clients get what <see cref="HostSockets.Broadcast"/> sends.</summary>
        public bool WebSocket { get; init; }

        /// <summary>A file every command that changes something is appended to (<see cref="AuditLog"/>), or null for none.</summary>
        public string? AuditLog { get; init; }

        /// <summary>Who runs the main thread, for messages ("editor", "server").</summary>
        public string Owner { get; init; } = "editor";

        /// <summary>The MCP tool that reports a scene load's progress, named in the refusal of a command during a load.</summary>
        public string StatusTool { get; init; } = "editor_status";

        /// <summary>How long a request waits for the main thread to run its command.</summary>
        public TimeSpan MainThreadTimeout { get; init; } = TimeSpan.FromSeconds(60);
    }

    /// <summary>
    /// The command host of the editor and the dedicated server: Kestrel on localhost with
    ///   /api/...    REST, one route per <see cref="Command"/> marked [CommandRoute], found in every assembly registered with
    ///               the <see cref="Reflector"/> (the engine, the editor or server, the project's scripts);
    ///   /mcp        Model Context Protocol (Streamable HTTP, stateless), tools from <see cref="CommandHostOptions.ToolAssemblies"/>
    ///               that call the same routes through <see cref="McpBridge"/>;
    ///   /ws         a WebSocket for what the owner broadcasts (the server's log tail and status), when asked for;
    ///   /           static files from <see cref="CommandHostOptions.WebRoot"/>, when given.
    ///
    /// Requests arrive on thread-pool threads; every command runs on the main thread through a queue the owner drains once
    /// per tick (<see cref="ProcessCommands"/>), except <see cref="IAsyncCommand"/>s, which marshal their own engine work.
    /// </summary>
    public class CommandHost : IDisposable
    {
        /// <summary>The host of this process (one per process: the editor's or the server's).</summary>
        public static CommandHost? Current { get; private set; }

        public CommandHostOptions Options { get; }

        /// <summary>The clients of /ws.</summary>
        public HostSockets Sockets { get; } = new();

        /// <summary>The audit log, when the options name one.</summary>
        public AuditLog? Audit { get; }

        /// <summary>Whether Kestrel is up.</summary>
        public bool IsListening => _app != null;

        /// <summary>
        /// Who sent the request being handled on this async flow ("127.0.0.1:53211 rest"), set by the host's middleware and
        /// flowing into MCP tools, so a command an MCP tool dispatches is audited with the MCP client's endpoint.
        /// </summary>
        public static CallerInfo? Caller => s_caller.Value;

        private static readonly AsyncLocal<CallerInfo?> s_caller = new();

        private readonly ConcurrentQueue<Action> _mainThreadQueue = new();
        private readonly HashSet<string> _allowedWhileLoading;
        private volatile RouteEntry[] _routes = Array.Empty<RouteEntry>();
        private Dictionary<Type, RouteEntry> _byType = new();
        private int _routesGeneration = int.MinValue;
        private WebApplication? _app;

        public CommandHost(CommandHostOptions options)
        {
            Options = options;
            Current = this;
            _allowedWhileLoading = new HashSet<string>(options.AllowedWhileLoading, StringComparer.OrdinalIgnoreCase);
            if (options.AuditLog != null) Audit = new AuditLog(options.AuditLog);
            DiscoverCommands();
        }

        // --- Commands ---

        /// <summary>
        /// Every [CommandRoute] command in the assemblies registered with the Reflector, one instance per route. Run again
        /// whenever the Reflector's assemblies change (a script hot reload), on the main thread: the old instances of a
        /// script's commands would otherwise keep its unloaded assembly alive. Routes of types still registered are kept as
        /// they were (their compiled regexes cost a few ms each to make again).
        /// </summary>
        private void DiscoverCommands()
        {
            int generation = Reflector.Generation;
            var routes = new List<RouteEntry>();
            var byKey = new Dictionary<string, Type>();
            var byType = new Dictionary<Type, RouteEntry>();

            foreach (var type in Reflector.GetTypes(typeof(Command)))
            {
                if (type.IsAbstract) continue;
                var attr = type.GetCustomAttribute<CommandRouteAttribute>();
                if (attr == null) continue;

                var key = $"{attr.Method} {attr.Pattern}";
                if (byKey.TryGetValue(key, out var first))
                {
                    Debug.LogWarning("CommandServer", $"{key} is declared by {first.FullName} and {type.FullName}; {first.Name} serves it");
                    continue;
                }

                if (!_byType.TryGetValue(type, out var entry))
                {
                    Command instance;
                    try { instance = (Command)Activator.CreateInstance(type)!; }
                    catch (Exception ex)
                    {
                        Debug.LogWarning("CommandServer", $"{type.FullName} ({key}) could not be created: {ex.InnerException?.Message ?? ex.Message}");
                        continue;
                    }
                    entry = new RouteEntry(attr, instance);
                }

                byKey[key] = type;
                byType[type] = entry;
                routes.Add(entry);
            }

            // Static routes before parameterized ones for correct matching
            _routes = routes.OrderBy(r => r.HasParams).ToArray();
            _byType = byType;
            _routesGeneration = generation;
            Debug.Log($"[CommandServer] Discovered {routes.Count} commands");
        }

        /// <summary>The routes served now, static ones first.</summary>
        public IReadOnlyList<RouteInfo> Routes => _routes.Select(r => r.Info).ToArray();

        // --- Hosting ---

        public void Start()
        {
            try
            {
                var builder = WebApplication.CreateBuilder(new WebApplicationOptions
                {
                    ContentRootPath = AppContext.BaseDirectory
                });

                builder.Logging.ClearProviders();
                builder.WebHost.ConfigureKestrel(o => o.ListenLocalhost(Options.Port));

                var mcp = builder.Services
                    .AddMcpServer(o =>
                    {
                        o.ServerInfo = new() { Name = Options.Name, Version = Options.Version };
                        o.ServerInstructions = Options.Instructions;
                    })
                    .WithHttpTransport(o => o.Stateless = true);
                foreach (var assembly in Options.ToolAssemblies)
                    mcp.WithToolsFromAssembly(assembly, McpJson.Options);
                // As IEnumerable<Type>: a Type[] binds to the generic WithTools<T>(T target), which looks for tools on the
                // array's own methods and registers none
                if (Options.RouteTools)
                    mcp.WithTools((IEnumerable<Type>)new[] { typeof(RouteTools) }, McpJson.Options);

                _app = builder.Build();

                _app.Use(async (ctx, next) =>
                {
                    // Localhost binding alone doesn't stop a browser page from POSTing here
                    // (DNS rebinding / cross-site requests). Reject any foreign Origin.
                    var origin = ctx.Request.Headers.Origin.ToString();
                    if (origin.Length > 0 && !IsLocalOrigin(origin))
                    {
                        ctx.Response.StatusCode = StatusCodes.Status403Forbidden;
                        return;
                    }

                    // A page whose own name was rebound to 127.0.0.1 sends no Origin on a same-origin GET, but its Host is
                    // still its name: only loopback names may read. An SSH tunnel arrives as localhost too.
                    if (!IsLocalHost(ctx.Request.Host.Host))
                    {
                        ctx.Response.StatusCode = StatusCodes.Status403Forbidden;
                        return;
                    }

                    s_caller.Value = CallerInfo.Of(ctx);
                    await next();
                });

                if (Options.WebSocket)
                {
                    _app.UseWebSockets(new WebSocketOptions { KeepAliveInterval = TimeSpan.FromSeconds(30) });
                    _app.Map("/ws", Sockets.AcceptAsync);
                }

                if (Options.WebRoot != null && Directory.Exists(Options.WebRoot))
                {
                    var files = new PhysicalFileProvider(Options.WebRoot);
                    _app.UseDefaultFiles(new DefaultFilesOptions { FileProvider = files });
                    _app.UseStaticFiles(new StaticFileOptions
                    {
                        FileProvider = files,
                        // The page changes with the server's build; a cached copy would talk to routes that moved
                        OnPrepareResponse = c => c.Context.Response.Headers.CacheControl = "no-cache",
                    });
                }

                _app.MapMcp("/mcp");
                _app.Map("/api/{**path}", HandleRestAsync);

                _app.StartAsync().GetAwaiter().GetResult();
                Debug.Log($"[CommandServer] Listening on http://localhost:{Options.Port}/ (MCP at /mcp, REST at /api)");
            }
            catch (Exception ex)
            {
                Debug.LogWarning("CommandServer", $"Failed to start: {ex.Message}");
                // A port in use: the owner runs on without a host, so nothing of this one may linger
                try { (_app as IDisposable)?.Dispose(); } catch { }
                _app = null;
            }
        }

        public void Stop()
        {
            if (_app == null) return;
            Sockets.CloseAll();
            try { _app.StopAsync().Wait(TimeSpan.FromSeconds(2)); } catch { }
            _app = null;
            Debug.Log("[CommandServer] Stopped.");
        }

        private static bool IsLocalOrigin(string origin)
        {
            return Uri.TryCreate(origin, UriKind.Absolute, out var uri)
                && (uri.IsLoopback || uri.Host == "localhost");
        }

        private static bool IsLocalHost(string host)
        {
            if (host.Length == 0) return true; // HTTP/1.0 sends none; the socket is on loopback anyway
            if (host.Equals("localhost", StringComparison.OrdinalIgnoreCase) || host.EndsWith(".localhost", StringComparison.OrdinalIgnoreCase))
                return true;
            return IPAddress.TryParse(host.Trim('[', ']'), out var address) && IPAddress.IsLoopback(address);
        }

        // --- Main-thread marshalling ---

        /// <summary>
        /// Called on the main thread once per tick: runs everything queued by RunOnMainThread. First picks up commands of
        /// assemblies registered or unloaded since the last tick.
        /// </summary>
        public void ProcessCommands()
        {
            if (Reflector.Generation != _routesGeneration)
                DiscoverCommands();

            while (_mainThreadQueue.TryDequeue(out var action))
                action();
        }

        /// <summary>
        /// Run a function on the main thread and await its result. Safe to call from any thread.
        /// </summary>
        public Task<T> RunOnMainThread<T>(Func<T> func)
        {
            var tcs = new TaskCompletionSource<T>(TaskCreationOptions.RunContinuationsAsynchronously);
            _mainThreadQueue.Enqueue(() =>
            {
                if (tcs.Task.IsCompleted) return; // timed out already
                try { tcs.TrySetResult(func()); }
                catch (Exception ex) { tcs.TrySetException(ex); }
            });
            return tcs.Task.WaitAsync(Options.MainThreadTimeout);
        }

        /// <summary>
        /// Dispatch a route on the main thread (IAsyncCommands run their own async path instead), as the caller of this async
        /// flow (<see cref="Caller"/>). Exceptions become 500 results. Commands that change something are audited.
        /// </summary>
        public Task<CommandResult> DispatchAsync(string method, string pathAndQuery, string? body)
            => DispatchAsync(method, pathAndQuery, body, s_caller.Value);

        public async Task<CommandResult> DispatchAsync(string method, string pathAndQuery, string? body, CallerInfo? caller)
        {
            RouteEntry? route = null;
            CommandResult result;
            try
            {
                // Route matching touches no engine state, so it is safe off the main thread.
                route = MatchRoute(method, pathAndQuery, body, caller, out var context);
                if (route == null)
                    return NoRoute(method, pathAndQuery);
                if (route.Command is IAsyncCommand asyncCommand)
                    result = RefuseWhileLoading(route) ?? await asyncCommand.ExecuteAsync(context!);
                else
                    result = await RunOnMainThread(() => RefuseWhileLoading(route) ?? route.Command.Execute(context!));
            }
            catch (TimeoutException)
            {
                result = CommandResult.Error(504, $"Command timed out waiting for the {Options.Owner} main thread");
            }
            catch (Exception ex)
            {
                result = CommandResult.Error(500, ex.Message);
            }

            if (route != null && route.Info.Changes)
                Audit?.Write(caller, route.Info, pathAndQuery, body, result.StatusCode);
            return result;
        }

        /// <summary>A 409 for a command that changes things while a scene loads (SceneManager.IsLoading); null when it may run.</summary>
        private CommandResult? RefuseWhileLoading(RouteEntry route)
        {
            var load = SceneManager.Loading;
            if (load == null) return null;
            if (route.Info.Method == "GET" || route.WhileLoading || _allowedWhileLoading.Contains(route.Info.Key)) return null;
            return CommandResult.Error(409, $"A scene is loading ({load.Name}: {SceneLoad.Describe(load.Current)}, {load.Progress:P0}); " +
                                            $"try again when it is done ({Options.StatusTool} shows it)");
        }

        // --- REST pass-through ---

        private async Task HandleRestAsync(HttpContext ctx)
        {
            string? body = null;
            if (ctx.Request.ContentLength > 0 || ctx.Request.Headers.TransferEncoding.Count > 0)
            {
                using var reader = new StreamReader(ctx.Request.Body, Encoding.UTF8);
                body = await reader.ReadToEndAsync();
            }

            var pathAndQuery = ctx.Request.Path.Value + ctx.Request.QueryString.Value;
            var result = await DispatchAsync(ctx.Request.Method, pathAndQuery, body);

            ctx.Response.StatusCode = result.StatusCode;
            ctx.Response.ContentType = result.ContentType;

            if (result.BinaryBody != null)
                await ctx.Response.Body.WriteAsync(result.BinaryBody);
            else if (result.Body != null)
                await ctx.Response.WriteAsync(result.Body, Encoding.UTF8);
        }

        // --- Route matching ---

        /// <summary>Synchronous dispatch; main thread only. Not audited: the caller is code in this process.</summary>
        public CommandResult DispatchCommand(string method, string pathAndQuery, string? body)
        {
            var route = MatchRoute(method, pathAndQuery, body, null, out var context);
            return route != null ? route.Command.Execute(context!) : NoRoute(method, pathAndQuery);
        }

        private RouteEntry? MatchRoute(string method, string pathAndQuery, string? body, CallerInfo? caller, out CommandContext? context)
        {
            // Strip query string for route matching, but preserve full path for commands
            var routePath = RoutePath(pathAndQuery);

            foreach (var route in _routes)
            {
                if (route.TryMatch(method, routePath, out var parameters))
                {
                    context = new CommandContext
                    {
                        Path = pathAndQuery,
                        Body = body,
                        Params = parameters!,
                        Caller = caller?.ToString(),
                    };
                    return route;
                }
            }

            context = null;
            return null;
        }

        private static string RoutePath(string pathAndQuery)
        {
            var qIdx = pathAndQuery.IndexOf('?');
            return qIdx >= 0 ? pathAndQuery.Substring(0, qIdx) : pathAndQuery;
        }

        private static CommandResult NoRoute(string method, string pathAndQuery)
            => CommandResult.NotFound($"No command registered for {method} {RoutePath(pathAndQuery)}");

        // --- Inner types ---

        /// <summary>
        /// A registered route with its pattern, compiled regex, and command instance.
        /// </summary>
        private sealed class RouteEntry
        {
            public RouteInfo Info { get; }
            public Command Command { get; }
            public bool HasParams { get; }
            public bool WhileLoading { get; }

            private readonly Regex _regex;
            private readonly string[] _paramNames;

            public RouteEntry(CommandRouteAttribute attr, Command command)
            {
                Command = command;
                WhileLoading = attr.WhileLoading;
                var type = command.GetType();
                Info = new RouteInfo(attr.Method, attr.Pattern, type.FullName ?? type.Name, type.Assembly.GetName().Name ?? "",
                                     type.GetCustomAttribute<DescriptionAttribute>()?.Description);

                // Extract parameter names and build regex
                // "/api/entity/{id}/transform" → regex: ^/api/entity/(?<id>[^/]+)/transform$
                var paramList = new List<string>();
                var regexPattern = "^" + Regex.Replace(attr.Pattern, @"\{(\w+)\}", m =>
                {
                    paramList.Add(m.Groups[1].Value);
                    return $"(?<{m.Groups[1].Value}>[^/]+)";
                }) + "$";

                _regex = new Regex(regexPattern, RegexOptions.Compiled);
                _paramNames = paramList.ToArray();
                HasParams = _paramNames.Length > 0;
            }

            public bool TryMatch(string method, string path, out Dictionary<string, string>? parameters)
            {
                parameters = null;

                if (!string.Equals(Info.Method, method, StringComparison.OrdinalIgnoreCase))
                    return false;

                var match = _regex.Match(path);
                if (!match.Success)
                    return false;

                parameters = new Dictionary<string, string>();
                foreach (var name in _paramNames)
                    parameters[name] = match.Groups[name].Value;

                return true;
            }
        }

        public void Dispose()
        {
            Stop();
            if (Current == this) Current = null;
        }
    }

    /// <summary>A route as the host serves it: what 'routes' lists.</summary>
    public sealed record RouteInfo(string Method, string Pattern, string Type, string Assembly, string? Description)
    {
        public string Key => $"{Method} {Pattern}";

        /// <summary>Whether it changes something (anything but GET): those are audited.</summary>
        public bool Changes => Method != "GET";
    }

    /// <summary>Who sent a request: the remote endpoint, the way in (rest, mcp, ws, page) and the client's User-Agent.</summary>
    public sealed record CallerInfo(string Endpoint, string Via, string? Agent)
    {
        public static CallerInfo Of(HttpContext ctx)
        {
            var path = ctx.Request.Path.Value ?? "";
            var via = path.StartsWith("/mcp", StringComparison.OrdinalIgnoreCase) ? "mcp"
                    : path.StartsWith("/api", StringComparison.OrdinalIgnoreCase) ? "rest"
                    : path.StartsWith("/ws", StringComparison.OrdinalIgnoreCase) ? "ws"
                    : "page";
            var agent = ctx.Request.Headers.UserAgent.ToString();
            var address = ctx.Connection.RemoteIpAddress;
            var endpoint = address != null ? new IPEndPoint(address, ctx.Connection.RemotePort).ToString() : "?";
            return new CallerInfo(endpoint, via, agent.Length > 0 ? agent : null);
        }

        public override string ToString() => $"{Endpoint} {Via}";
    }
}
