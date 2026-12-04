namespace Freefall.Editor.Publishing
{
    /// <summary>
    /// The dedicated server's binaries for a server publish (<see cref="BuildTarget.Server"/>): <c>dotnet publish</c> of
    /// Freefall.Server (SERVER_PLAN.md: a console exe with a GPU device and no window) as <see cref="PlayerBuild"/> builds
    /// the player, Release, win-x64, self-contained, with its own artifacts path in the project's Library so it never
    /// shares the player's build or the editor's bin and obj. It runs from a folder laid out as the game's: Data/ with the
    /// manifest, the packs and the engine pack (its compute shaders), and FreefallScripts.dll beside the exe, which keeps
    /// its own name. Needs the .NET SDK and the source checkout, as the player does.
    /// </summary>
    public static class ServerBuild
    {
        /// <summary>The server's exe, as the build writes it and as it ships.</summary>
        public const string AppHost = "Freefall.Server.exe";
        const string ProjectFile = "Freefall.Server.csproj";

        /// <summary>
        /// What the server's folder leaves out of its publish: the upscalers' DLLs, which reach every exe referencing the
        /// engine as its publish items (UpscalerFiles). A server draws nothing, so they would only be 114 MB to copy.
        /// </summary>
        public static readonly string[] LeaveOut = UpscalerFiles.Fsr.Concat(UpscalerFiles.Dlss).ToArray();

        /// <summary>The server project, found by walking up from the editor's folder; null outside a source checkout.</summary>
        public static string? FindProject()
        {
            for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir != null; dir = dir.Parent)
            {
                var candidate = Path.Combine(dir.FullName, "Freefall.Server", ProjectFile);
                if (File.Exists(candidate)) return candidate;
            }
            return null;
        }

        /// <summary>Where a project's server is built: Library/Server/win-x64 (build/ for obj and bin, publish/ for the result).</summary>
        public static string StagingFolder(string libraryDirectory) => Path.Combine(libraryDirectory, "Server", PlayerBuild.Runtime);

        /// <summary>Worker: build and publish the server into <paramref name="staging"/>/publish and return that folder.</summary>
        public static string Build(string project, string staging, Action<string, float> report) =>
            PlayerBuild.Publish(project, staging, AppHost, "the server", report);
    }
}
