using System;
using Freefall.Editor.Mcp;
using Freefall.Hosting;

namespace Freefall.Editor
{
    /// <summary>
    /// AI-agent command server for the editor: the shared <see cref="CommandHost"/> (Freefall.Hosting) on localhost:21721 with:
    ///   /mcp        — Model Context Protocol endpoint (Streamable HTTP, stateless). Tools live in Mcp/.
    ///   /api/...    — plain REST pass-through to the same EditorCommand routes, for curl/scripts.
    ///
    /// Requests arrive on thread-pool threads; all editor/engine work is marshalled onto the main
    /// thread via RunOnMainThread, drained once per frame by ProcessCommands().
    ///
    /// Commands are auto-discovered via [CommandRoute] attributes on EditorCommand subclasses (and on any Command a
    /// project script declares).
    /// </summary>
    public class EditorCommandServer : CommandHost
    {
        public static EditorCommandServer Instance { get; private set; } = null!;

        public const int DefaultPort = 21721;

        /// <summary>
        /// DefaultPort, or FREEFALL_EDITOR_PORT: a second editor (e.g. a build under test next to the one in use)
        /// needs a port of its own, the first one keeps 21721.
        /// </summary>
        public static readonly int Port =
            int.TryParse(Environment.GetEnvironmentVariable("FREEFALL_EDITOR_PORT"), out var port) && port > 0 ? port : DefaultPort;

        // Writes that are harmless while a scene loads (the camera, the window, settings, a new load that supersedes the
        // running one, reads that need a body). Every other write waits: the scene is half built and the world paused.
        private static readonly string[] WritesWhileLoading =
        {
            "POST /api/camera/move", "POST /api/camera/focus", "POST /api/editor/window", "POST /api/editor/scene-maximized",
            "POST /api/settings", "POST /api/scene/load", "POST /api/scene/query", "POST /api/terrain/heights",
            "POST /api/terrain/sample", "POST /api/play/input", "POST /api/play/input/stop", "POST /api/selection",
        };

        public EditorCommandServer() : base(new CommandHostOptions
        {
            Port = EditorCommandServer.Port,
            Name = "freefall-editor",
            Version = "1.0.0",
            Instructions = McpInstructions.Text,
            ToolAssemblies = new[] { typeof(EditorCommandServer).Assembly },
            AllowedWhileLoading = WritesWhileLoading,
            Owner = "editor",
            StatusTool = "editor_status",
        })
        {
            Instance = this;
        }
    }
}
