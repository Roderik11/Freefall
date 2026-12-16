using System;
using System.Collections.Generic;
using System.Reflection;
using Freefall.Base;
using Freefall.Graphics;

namespace Freefall.Editor.Commands
{
    [CommandRoute("GET", "/api/settings")]
    public class GetSettingsCommand : EditorCommand
    {
        public override CommandResult Execute(CommandContext context)
        {
            var settings = Engine.Settings;
            var result = new Dictionary<string, object>();

            foreach (var prop in typeof(EngineSettings).GetProperties(BindingFlags.Public | BindingFlags.Instance))
            {
                if (!prop.CanRead) continue;
                // Skip the FrozenViewProjection matrix — not useful via API
                if (prop.PropertyType == typeof(System.Numerics.Matrix4x4)) continue;

                try
                {
                    var val = prop.GetValue(settings);
                    result[ToCamelCase(prop.Name)] = val is Enum e ? e.ToString() : val;
                }
                catch { result[ToCamelCase(prop.Name)] = "<error>"; }
            }

            return CommandResult.Json(result);
        }

        private static string ToCamelCase(string s) =>
            string.IsNullOrEmpty(s) ? s : char.ToLowerInvariant(s[0]) + s.Substring(1);
    }

    [CommandRoute("POST", "/api/settings")]
    public class SetSettingsCommand : EditorCommand
    {
        public override CommandResult Execute(CommandContext context)
        {
            if (string.IsNullOrEmpty(context.Body))
                return CommandResult.BadRequest("Body required with setting key-value pairs");

            using var doc = context.ParseBody();
            var root = doc.RootElement;
            var settings = Engine.Settings;
            var changed = new Dictionary<string, object>();

            foreach (var prop in typeof(EngineSettings).GetProperties(BindingFlags.Public | BindingFlags.Instance))
            {
                if (!prop.CanWrite) continue;

                // Try camelCase and PascalCase
                var camel = char.ToLowerInvariant(prop.Name[0]) + prop.Name.Substring(1);
                System.Text.Json.JsonElement val;
                if (!root.TryGetProperty(camel, out val) && !root.TryGetProperty(prop.Name, out val))
                    continue;

                try
                {
                    object converted;
                    if (prop.PropertyType == typeof(bool))
                        converted = val.GetBoolean();
                    else if (prop.PropertyType == typeof(int))
                        converted = val.GetInt32();
                    else if (prop.PropertyType == typeof(float))
                        converted = val.GetSingle();
                    else if (prop.PropertyType.IsEnum)
                        converted = Enum.Parse(prop.PropertyType, val.GetString(), ignoreCase: true);
                    else
                        continue;

                    prop.SetValue(settings, converted);
                    changed[camel] = converted is Enum e ? e.ToString() : converted;
                }
                catch (Exception ex)
                {
                    changed[camel] = $"<error: {ex.Message}>";
                }
            }

            // Persist immediately (also saved on exit) so the change survives a crash or forced restart: the project's
            // settings into its file, the machine's into the editor's preferences
            if (changed.Count > 0)
            {
                ProjectSettings.Save();
                EditorPreferences.Save();
            }

            return CommandResult.Json(new { status = "updated", changed });
        }
    }

    [CommandRoute("GET", "/api/debug/stats")]
    public class GetDebugStatsCommand : EditorCommand
    {
        public override CommandResult Execute(CommandContext context)
        {
            return CommandResult.Json(new
            {
                fps = (int)(1f / Math.Max(Time.RealDelta, 0.001)),
                deltaMs = Time.DeltaMilliseconds,
                entityCount = EntityManager.Entities.Count,
                frameIndex = Engine.FrameIndex,
                // Frames since start: two readings a few seconds apart give an averaged frame time
                tickCount = Engine.TickCount,
                batchCount = CommandBuffer.LastBatchCount,
                drawCallCount = CommandBuffer.LastDrawCallCount,
                visibleCount = CommandBuffer.Culler?.LastVisibleCount ?? 0,
                occludedCount = CommandBuffer.Culler?.LastHiZOccludedCount ?? 0,
                grassInstanceCount = Freefall.Components.TerrainRenderer.LastInstanceCount,
                bladeClumpCount = Freefall.Components.TerrainRenderer.LastBladeInstanceCount,
                meshInstanceCount = Freefall.Components.TerrainRenderer.LastMeshInstanceCount,
                meshDrawCount = Freefall.Components.TerrainRenderer.LastMeshDrawCount,
                meshRegistryCount = MeshRegistry.Count, // sub-batch ids: GPU culler buffers hold MaxSubBatches (4096)
                terrainRebakeRequests = Freefall.Components.TerrainRenderer.RebakeRequestCount,
                pcgExecutions = Freefall.Components.PCGComponent.ExecuteCount,
                // Shared particle pool: emitters, slots handed out to them, slots the GPU pool holds
                particleEmitters = Freefall.Base.Systems.Get<ParticleSystem>()?.EmitterCount ?? 0,
                particleSlots = Freefall.Base.Systems.Get<ParticleSystem>()?.AllocatedSlots ?? 0,
                particlePoolSlots = Freefall.Base.Systems.Get<ParticleSystem>()?.PoolSlots ?? 0,
                // Point light shadows, per renderer: the lights picked last frame, their tile size, faces and fade
                pointShadows = Freefall.Graphics.LocalShadows.DescribeAll(),
                // Lamps (PointLight.OnlyWhenDark): how many are lit, the share of the open ground's daylight that reaches
                // them, those lit while the open ground's lamps are out (rooms, caves)
                lamps = Freefall.Graphics.PointLightBuffer.Instance?.DescribeLamps(),
                // Sun cascades: entries whose caster shades no visible receiver (EngineSettings.ShadowReceiverCulling)
                sunShadowReceivers = Freefall.Graphics.ShadowReceivers.DescribeAll(),
                // Sun cascades this frame: view depth range, the radius of each square and its texel size
                sunCascades = Freefall.Components.DirectionalLight.DescribeCascades(),
                // Sky captures (sky visibility past the meshes): their centre, groups still due, groups drawn
                skyCaptures = Freefall.Graphics.SkyCapture.Describe(),
                // The rain and snow's cover map: each level's square as drawn (centre x, z, size), the heights, levels due
                shelterMap = Freefall.Graphics.ShelterMap.Describe(),
                decoSurfaces = Freefall.Graphics.DecoSurfaceMap.Describe(),
                // Camera exposure: auto or locked, the EV in use and its target, the metered luminance, the daylight
                exposure = Freefall.Graphics.AutoExposure.Describe(),
                // The cloud layer as the air takes it: its mean density toward the sun and the moon, how much it hides them
                cloudDeck = Freefall.Graphics.Atmosphere.DescribeCloudDeck(),
                // The bodies lighting the near fog volume and the aerial perspective this frame: one that adds nothing is left out
                airLitBy = Freefall.Graphics.Atmosphere.AirLitBy,
                // The cloths picked for simulation last frame, their particles, and how many at each LOD of their mesh
                cloth = Freefall.Graphics.ClothSystem.Describe(),
                // The volumetric clouds: on, the slab's heights, this frame's bake, the wind's offset and heading, towers
                clouds = Freefall.Graphics.Clouds.Describe(),
                weather = Freefall.Graphics.Weather.Describe(),
                // The game time, and what the weather is made of now: the climate's spell, a held preset, the zones
                clock = new { day = GameClock.Day, timeOfDay = GameClock.TimeOfDay, hours = GameClock.Hours, running = GameClock.Running, GameClock.GameSecondsPerSecond },
                environment = ComponentCache<Freefall.Components.EnvironmentController>.All.Count > 0
                    ? ComponentCache<Freefall.Components.EnvironmentController>.All[0].Describe() : null,
                // Decals: registry slots the cull walks, and the spawned ones (footprints, blood) since the scene loaded
                decals = Freefall.Graphics.DecalBuffer.Instance?.Describe(),
                // Video memory: what this process has in the adapter's local memory and the budget the OS gives it (MiB)
                vram = Engine.Device?.DescribeVideoMemory(),
                // On-demand textures (the terrain's brushes): GPU copies held or idle, their MiB, loads since the start
                onDemandTextures = Freefall.Graphics.OnDemandTextures.Describe(),
                // Where video memory goes: every committed resource by its maker, the largest ones, texture assets by
                // folder, and what the ledger cannot see (swap chain, pipelines, the driver's own)
                gpuMemory = Engine.Device != null ? Freefall.Graphics.GpuMemory.Describe(Engine.Device) : null,
                // The world cells (PCGComponent.Cells): records, cells, what is made of them near and round the camera, far forms
                worldCells = Freefall.World.WorldCells.Describe(),
                // System tree in update order, one "Name  ms" line per system (indent = nesting)
                systems = Freefall.Base.Systems.Describe().Split('\n', StringSplitOptions.RemoveEmptyEntries)
            });
        }
    }
}
