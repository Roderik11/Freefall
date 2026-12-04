using Freefall.Base;
using Freefall.World;

namespace Freefall.Editor.Commands
{
    /// <summary>
    /// GET /api/scene/fingerprint — for every top-level entity, a hash of the static meshes under it
    /// (which mesh, where). Two loads of the same scene, or the state before and after regenerating,
    /// can be compared entity by entity to find a generator whose output is not reproducible.
    /// 'exact' covers every bit of the world matrices; 'coarse' only positions rounded to a centimetre,
    /// so a difference in 'exact' alone is float noise.
    /// ?under=&lt;uid&gt; lists the children of that entity instead of the top-level entities (the records of a generator
    /// below it under the child it lies in), to find which part of a large group differs.
    /// 'world' is the world fingerprint a client of a server reports (the engine's <see cref="SceneFingerprint.OfWorld"/>).
    /// </summary>
    [CommandRoute("GET", "/api/scene/fingerprint")]
    public class SceneFingerprintCommand : EditorCommand
    {
        public override CommandResult Execute(CommandContext context)
        {
            // The entities summed one by one: the top-level ones, or the children of ?under=<uid>
            Entity? under = null;
            var qs = CommandHelpers.ParseQueryString(context.Path);
            if (qs.TryGetValue("under", out var underText))
            {
                if (!ulong.TryParse(underText, out var underUid) || CommandHelpers.FindEntityByUid(underUid) is not { } found)
                    return CommandResult.NotFound($"No entity with uid {underText}");
                under = found;
            }

            var entities = new System.Collections.Generic.List<object>();
            int total = 0;
            ulong totalExact = 0, totalCoarse = 0;
            foreach (var (entity, sum) in SceneFingerprint.ByEntity(under))
            {
                if (sum.Count == 0) continue;
                total += sum.Count;
                totalExact += sum.Exact;
                totalCoarse += sum.Coarse;
                entities.Add(new
                {
                    uid = entity.UID.ToString(),
                    name = entity.Name,
                    meshes = sum.Count,
                    exact = sum.Exact.ToString("x16"),
                    coarse = sum.Coarse.ToString("x16"),
                });
            }

            return CommandResult.Json(new
            {
                meshes = total,
                exact = totalExact.ToString("x16"),
                coarse = totalCoarse.ToString("x16"),
                world = under == null ? SceneFingerprint.OfWorld().ToString() : null,
                entities,
            });
        }
    }
}
