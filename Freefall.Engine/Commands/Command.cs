using System;
using System.Collections.Generic;
using System.Text.Json;
using System.Threading.Tasks;

namespace Freefall.Commands
{
    /// <summary>
    /// Marks a <see cref="Command"/> as a handler of one HTTP route of a command host (the editor's on localhost:21721, the
    /// server's admin port). Path parameters use {name}, e.g. "/api/scene/entity/{id}". The host finds every command in the
    /// assemblies registered with <see cref="Freefall.Reflection.Reflector"/>, so a project script declares one the way it
    /// declares a system. Lives in the engine, which has no ASP.NET, so scripts and the player compile against it; only the
    /// editor and the server host it (Freefall.Hosting).
    /// </summary>
    [AttributeUsage(AttributeTargets.Class, AllowMultiple = false)]
    public class CommandRouteAttribute : Attribute
    {
        public string Method { get; }
        public string Pattern { get; }

        /// <summary>
        /// The command may run while a scene loads. GET routes always may; anything else waits by default, since the scene
        /// is half built and the world paused (a new load that supersedes the running one is the usual exception).
        /// </summary>
        public bool WhileLoading { get; set; }

        public CommandRouteAttribute(string method, string pattern)
        {
            Method = method.ToUpperInvariant();
            Pattern = pattern;
        }
    }

    /// <summary>
    /// Context passed to command handlers. Contains the parsed request
    /// and extracted path parameters from the route pattern.
    /// </summary>
    public class CommandContext
    {
        /// <summary>Original request path, with its query string.</summary>
        public string Path { get; init; } = "";

        /// <summary>Raw request body (null if none).</summary>
        public string? Body { get; init; }

        /// <summary>Path parameters extracted from route pattern, e.g. {id} → "12345".</summary>
        public Dictionary<string, string> Params { get; init; } = new();

        /// <summary>
        /// Who sent it, as the host saw it: the remote endpoint and the way in ("127.0.0.1:53211 rest"), or null for a call
        /// made inside the process. What the server's audit log records as "who".
        /// </summary>
        public string? Caller { get; init; }

        private Dictionary<string, string>? _query;

        /// <summary>The query string's values by name (any case), unescaped.</summary>
        public Dictionary<string, string> Query => _query ??= ParseQuery(Path);

        /// <summary>Parse the body as JSON.</summary>
        public JsonDocument ParseBody() => JsonDocument.Parse(Body ?? "{}");

        /// <summary>Get a path parameter as ulong.</summary>
        public ulong GetULong(string name)
        {
            if (Params.TryGetValue(name, out var val) && ulong.TryParse(val, out var result))
                return result;
            throw new ArgumentException($"Missing or invalid path parameter: {name}");
        }

        /// <summary>Get a path parameter as int.</summary>
        public int GetInt(string name)
        {
            if (Params.TryGetValue(name, out var val) && int.TryParse(val, out var result))
                return result;
            throw new ArgumentException($"Missing or invalid path parameter: {name}");
        }

        /// <summary>Get a path parameter as string.</summary>
        public string GetString(string name)
        {
            if (Params.TryGetValue(name, out var val))
                return val;
            throw new ArgumentException($"Missing path parameter: {name}");
        }

        public static Dictionary<string, string> ParseQuery(string path)
        {
            var result = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            var qIdx = path.IndexOf('?');
            if (qIdx < 0) return result;

            foreach (var pair in path.Substring(qIdx + 1).Split('&'))
            {
                var eqIdx = pair.IndexOf('=');
                if (eqIdx > 0)
                    result[Uri.UnescapeDataString(pair.Substring(0, eqIdx))] = Uri.UnescapeDataString(pair.Substring(eqIdx + 1));
            }
            return result;
        }
    }

    /// <summary>
    /// Result returned by command handlers.
    /// </summary>
    public class CommandResult
    {
        public int StatusCode { get; set; } = 200;
        public string ContentType { get; set; } = "application/json";
        public string? Body { get; set; }
        public byte[]? BinaryBody { get; set; }

        public static CommandResult Json(object obj)
        {
            return new CommandResult
            {
                StatusCode = 200,
                ContentType = "application/json",
                // Options made per call: kept ones would cache the metadata of a script command's result types and hold
                // the old script assembly after a hot reload
                Body = JsonSerializer.Serialize(obj, new JsonSerializerOptions { PropertyNamingPolicy = JsonNamingPolicy.CamelCase })
            };
        }

        public static CommandResult Error(int code, string message)
        {
            return new CommandResult
            {
                StatusCode = code,
                ContentType = "application/json",
                Body = JsonSerializer.Serialize(new { error = message })
            };
        }

        public static CommandResult NotFound(string message) => Error(404, message);
        public static CommandResult BadRequest(string message) => Error(400, message);
    }

    /// <summary>
    /// Base class of every command a host serves. Subclass it and add a [CommandRoute] attribute to register an endpoint;
    /// the host creates one instance per route and runs <see cref="Execute"/> on the main thread, between ticks.
    /// </summary>
    public abstract class Command
    {
        public abstract CommandResult Execute(CommandContext context);
    }

    /// <summary>
    /// A command that must span several frames (e.g. a screenshot waits for a cue to play), or that only reads a snapshot
    /// and need not wait for the tick. When the host dispatches it, ExecuteAsync runs on a thread-pool thread instead of the
    /// main thread: marshal engine work yourself. Execute remains the synchronous main-thread fallback.
    /// </summary>
    public interface IAsyncCommand
    {
        Task<CommandResult> ExecuteAsync(CommandContext context);
    }
}
