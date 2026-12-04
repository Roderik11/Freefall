using System.Text.Json;
using System.Text.Json.Nodes;

namespace Freefall.Hosting
{
    /// <summary>
    /// Every command that changes something (any route but a GET), one JSON line each: when (UTC), who (the remote endpoint,
    /// the way in, the client's User-Agent), what (method and path), with what arguments (the body) and how it ended (the
    /// status). Appended and closed line by line, so a crash loses nothing; admin actions are few, so the file is not rotated.
    /// </summary>
    public sealed class AuditLog
    {
        public string Path { get; }

        /// <summary>A line was written (on the request's thread): the owner may echo it into its own log.</summary>
        public event Action<JsonObject>? Written;

        private readonly object _lock = new();

        public AuditLog(string path)
        {
            Path = path;
            var folder = System.IO.Path.GetDirectoryName(path);
            if (!string.IsNullOrEmpty(folder)) Directory.CreateDirectory(folder);
        }

        public void Write(CallerInfo? caller, RouteInfo route, string pathAndQuery, string? body, int status)
        {
            var entry = new JsonObject
            {
                ["time"] = DateTime.UtcNow.ToString("O"),
                ["who"] = caller?.Endpoint ?? "process",
                ["via"] = caller?.Via ?? "internal",
                ["agent"] = caller?.Agent,
                ["method"] = route.Method,
                ["path"] = pathAndQuery,
                ["route"] = route.Pattern,
                ["args"] = Arguments(body),
                ["status"] = status,
            };

            var line = entry.ToJsonString();
            try
            {
                lock (_lock) File.AppendAllText(Path, line + Environment.NewLine);
            }
            catch (Exception ex)
            {
                Debug.LogWarning("Audit", $"Could not write {Path}: {ex.Message}");
            }
            Written?.Invoke(entry);
        }

        /// <summary>The last lines, oldest first.</summary>
        public List<string> Tail(int count)
        {
            lock (_lock)
            {
                if (!File.Exists(Path)) return new List<string>();
                var lines = File.ReadAllLines(Path);
                return lines.Skip(Math.Max(0, lines.Length - count)).ToList();
            }
        }

        // The body as JSON where it is JSON, else as text
        private static JsonNode? Arguments(string? body)
        {
            if (string.IsNullOrWhiteSpace(body)) return null;
            try { return JsonNode.Parse(body); }
            catch (JsonException) { return JsonValue.Create(body); }
        }
    }
}
