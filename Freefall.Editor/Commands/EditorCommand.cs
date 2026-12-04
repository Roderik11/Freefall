using Freefall.Commands;

namespace Freefall.Editor.Commands
{
    // The route attribute, CommandContext, CommandResult and the Command base type live in the engine (Freefall.Commands),
    // so project scripts declare commands too; the host that serves them is Freefall.Hosting. The editor's project file
    // brings Freefall.Commands into every file with a global using.

    /// <summary>
    /// Base class for all editor commands. Subclass this and add a [CommandRoute]
    /// attribute to register a new endpoint. Commands are auto-discovered via reflection.
    /// </summary>
    public abstract class EditorCommand : Command
    {
    }

    /// <summary>
    /// A command that must span several frames (e.g. screenshot waits for a cue to play). When dispatched
    /// through EditorCommandServer.DispatchAsync, ExecuteAsync runs on a thread-pool thread instead of the
    /// main thread — marshal engine work yourself. Execute remains the synchronous main-thread fallback.
    /// </summary>
    public interface IAsyncEditorCommand : IAsyncCommand
    {
    }
}
