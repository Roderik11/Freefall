using System;
using System.IO;
using Freefall.Assets;
using Freefall.Graphics;

namespace Freefall.Editor.Commands
{
    /// <summary>
    /// POST /api/impostor/capture — capture a prefab's impostor again (Graphics.Impostors) and say what came of it.
    /// Body: {"prefab": guid, "out": absolute folder (optional: the atlases as PNGs, &lt;name&gt;_colour, _shape,
    /// _occlusion), "frames", "tile", "supersample" (optional: Impostors.Frames, UprightTile and FreeTile both,
    /// Supersample, kept until changed again)}.
    /// What already draws with the prefab's impostor keeps the old one until its generator runs again.
    /// </summary>
    [CommandRoute("POST", "/api/impostor/capture")]
    public class CaptureImpostorCommand : EditorCommand
    {
        public override CommandResult Execute(CommandContext context)
        {
            if (string.IsNullOrEmpty(context.Body))
                return CommandResult.BadRequest("Body required: {\"prefab\": guid, \"out\": folder}");
            using var doc = context.ParseBody();
            var root = doc.RootElement;
            if (!root.TryGetProperty("prefab", out var pf) || pf.GetString() is not { Length: > 0 } guid)
                return CommandResult.BadRequest("'prefab' (a GUID) required");
            var prefab = Engine.Assets.LoadByGuid<Prefab>(guid);
            if (prefab == null) return CommandResult.BadRequest($"No prefab {guid}");
            if (root.TryGetProperty("frames", out var f)) Impostors.Frames = f.GetInt32();
            if (root.TryGetProperty("tile", out var t)) Impostors.UprightTile = Impostors.FreeTile = t.GetInt32();
            if (root.TryGetProperty("supersample", out var s)) Impostors.Supersample = s.GetInt32();
            string? output = root.TryGetProperty("out", out var o) ? o.GetString() : null;
            if (!string.IsNullOrEmpty(output))
            {
                if (!Path.IsPathRooted(output)) return CommandResult.BadRequest("'out' must be an absolute folder");
                Directory.CreateDirectory(output);
            }
            try
            {
                Impostors.Forget(prefab);
                Impostors.DumpFolder = output;
                var impostor = Impostors.Of(prefab);
                if (impostor == null)
                    return CommandResult.Error(500, "No impostor: the prefab draws nothing a G-buffer takes, or the capture failed (see the console)");
                return CommandResult.Json(new
                {
                    name = impostor.Name,
                    frames = impostor.Frames,
                    tile = impostor.Tile,
                    upright = impostor.Hemi,
                    vegetation = impostor.Vegetation,
                    centre = new[] { impostor.Centre.X, impostor.Centre.Y, impostor.Centre.Z },
                    halfWidth = impostor.HalfWidth,
                    halfHeight = impostor.HalfHeight,
                    depth = impostor.Depth,
                    surface = new[] { impostor.Surface.X, impostor.Surface.Y },
                    vramBytes = impostor.VramBytes,
                    captureMs = Math.Round(impostor.CaptureMs),
                    folder = output,
                });
            }
            catch (Exception ex)
            {
                return CommandResult.BadRequest(ex.GetBaseException().Message);
            }
            finally
            {
                Impostors.DumpFolder = null;
            }
        }
    }
}
