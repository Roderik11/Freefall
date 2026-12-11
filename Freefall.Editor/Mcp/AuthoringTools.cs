using System.ComponentModel;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using ModelContextProtocol.Protocol;
using ModelContextProtocol.Server;

namespace Freefall.Editor.Mcp
{
    [Description("Area filter: a circle (center + radius) or a rectangle (min + max) on the ground plane")]
    public record AreaFilter(
        [property: Description("Circle center")] PointXZ? Center = null,
        [property: Description("Circle radius, default 100")] float? Radius = null,
        [property: Description("Rectangle min corner")] PointXZ? Min = null,
        [property: Description("Rectangle max corner")] PointXZ? Max = null);

    /// <summary>Content authoring tools: PCG graphs, materials, bulk scene queries/edits, prefab measurement.</summary>
    [McpServerToolType]
    public static class AuthoringTools
    {
        // --- PCG / node graphs ---

        [McpServerTool(Name = "graph_node_types", Title = "List graph node types", ReadOnly = true, OpenWorld = false)]
        [Description("Every graph node type (PCG samplers, filters, transforms, spawners, ...) with category, input/output port names " +
                     "and editable settings with their types and defaults. Read this before graph_edit.")]
        public static Task<CallToolResult> NodeTypes() => McpBridge.Get("/api/graph/nodetypes");

        [McpServerTool(Name = "component_docs", Title = "What a component's fields mean", ReadOnly = true, OpenWorld = false)]
        [Description("What each member of a component or asset type does, from the code itself: type, enum values (each with its meaning), " +
                     "default, range, header, and the field's description; its inspector buttons and what they do. Works for engine types " +
                     "(HeightStamp, SplatStamp, DecoStamp, WaterBody, PCGComponent, RuntimeMesh...), assets (TerrainLayer, Biome...) and the " +
                     "project's script components (TownPad, LaneRoute...). Read it before setting fields you have not used. Without 'types': the " +
                     "type names with a line each, filtered by 'search'.")]
        public static Task<CallToolResult> ComponentDocs(
            [Description("Type names, comma-separated, e.g. 'SplatStamp,DecoStamp'")] string? types = null,
            [Description("Without 'types': only type names or summaries containing this")] string? search = null)
            => McpBridge.Get("/api/component/docs", ("types", types), ("search", search));

        [McpServerTool(Name = "graph_get", Title = "Get graph", ReadOnly = true, OpenWorld = false)]
        [Description("A node graph asset (e.g. PCGGraph): nodes with ids, types, settings and ports; connections as " +
                     "{from:{node,port}, to:{node,port}} (producer → consumer); and the entities whose PCGComponent uses it.")]
        public static Task<CallToolResult> GetGraph(string guid) => McpBridge.Get("/api/graph/get", ("guid", guid));

        [McpServerTool(Name = "graph_edit", Title = "Edit graph", Destructive = true, OpenWorld = false)]
        [Description("Apply edit ops to a node graph in order, then save + reimport it and (run=true) re-execute every PCGComponent " +
                     "using it; the result lists each user's spawn count. Ops (JSON objects): " +
                     "{op:'add', type:'DensityNoise', values:{...}, ref:'noise'} — 'ref' names the new node for later ops in the same call; " +
                     "{op:'set', node:5, values:{Scale:40}}; {op:'remove', node:5}; " +
                     "{op:'connect', from:3, fromPort:'Output', to:'noise', toPort:'Input'} (ports default Output→Input); " +
                     "{op:'disconnect', from:3, to:7}. Settings use the same encodings as entity_set_properties " +
                     "(lists of objects for SpawnPrefab.Entities: [{Prefab:'guid', Weight:1}]). Create a new graph with asset_create type 'PCGGraph'. " +
                     "When a call adds nodes, the whole graph is auto-arranged left to right afterwards; pass arrange=false to keep an existing hand-made layout.")]
        public static Task<CallToolResult> EditGraph(
            string guid,
            [Description("Edit operations, applied in order")] JsonArray ops,
            [Description("Re-run PCG components that use this graph")] bool run = true,
            [Description("Auto-arrange the graph when this call added nodes")] bool arrange = true)
            => McpBridge.Post("/api/graph/edit", new JsonObject
            {
                ["guid"] = guid,
                ["ops"] = ops.DeepClone(),
                ["run"] = run,
                ["arrange"] = arrange,
            }.ToJsonString());

        [McpServerTool(Name = "pcg_execute", Title = "Run PCG", OpenWorld = false)]
        [Description("Re-run the PCGComponent on an entity (or all PCG components when id is omitted) and report spawn counts and timing per component. " +
                     "PCG output regenerates on load and whenever its spline or graph changes; it is never saved into the scene.")]
        public static async Task<CallToolResult> ExecutePcg([Description("Entity id with a PCGComponent; omit for all")] int? id = null,
            [Description(EntityRefs.UidHelp)] string? uid = null)
        {
            var (rid, err) = await EntityRefs.Resolve(id, uid, required: false);
            return err ?? await McpBridge.Post("/api/pcg/execute", new { id = rid });
        }

        [McpServerTool(Name = "pcg_pause", Title = "Pause PCG", OpenWorld = false)]
        [Description("Pause or resume PCG regeneration and the terrain's bakes editor-wide: one transaction round a bulk edit. While paused the " +
                     "terrain bakes no heights, paint or decoration (the stamps' changes gather and bake once, for the regions touched, on resume), " +
                     "so nothing that listens for new heights rebuilds per edit. Pause before bulk terrain or spline work (placing or editing many " +
                     "HeightStamps/SplatStamps, moving splines, deleting stamps): while paused every change only queues the PCG components " +
                     "it touches and nothing regenerates, graph_edit's re-run included. Resume when done: each queued component regenerates once, " +
                     "in the usual order, after the terrain heights have arrived. pcg_execute still runs what it names while paused. A scene load " +
                     "(scene_load, scene_new, play and stop) resumes it. Saving while paused is fine: PCG output is never saved. " +
                     "editor_status shows pcg.paused and pcg.pending. Omit 'paused' to only report.")]
        public static Task<CallToolResult> PausePcg([Description("true = pause, false = resume; omit to only report")] bool? paused = null)
            => McpBridge.Post("/api/pcg/pause", paused.HasValue ? new JsonObject { ["paused"] = paused.Value }.ToJsonString() : "{}");

        // --- Materials ---

        [McpServerTool(Name = "material_set_textures", Title = "Set material textures", Destructive = true, OpenWorld = false)]
        [Description("Assign texture slots on a Material by slot name → texture GUID (e.g. {Albedo:'...', Normal:'...', Metallic:'...'}; null/\"\" clears a slot), optionally its effect, " +
                     "then save + reimport. The result lists the material's slot names. Create the material first with asset_create type 'Material'.")]
        public static Task<CallToolResult> SetMaterialTextures(
            string guid,
            [Description("Slot name → texture GUID; null or \"\" clears that slot")] JsonObject textures,
            [Description("Effect GUID (optional)")] string? effect = null)
            => McpBridge.Post("/api/material/settextures", new JsonObject
            {
                ["guid"] = guid,
                ["textures"] = textures.DeepClone(),
                ["effect"] = effect,
            }.ToJsonString());

        // --- Scene queries & bulk edits ---

        [McpServerTool(Name = "scene_query", Title = "Query entities", ReadOnly = true, OpenWorld = false)]
        [Description("Entities matching all given filters, with world position, rotation, scale and prefab GUID, plus a per-name histogram. " +
                     "Top-level, hand-authored entities only unless topLevelOnly=false / includeGenerated=true (PCG output).")]
        public static Task<CallToolResult> Query(
            [Description("Name pattern with * wildcards")] string? name = null,
            [Description("Component type name")] string? component = null,
            [Description("Prefab GUID or name")] string? prefab = null,
            AreaFilter? area = null,
            bool topLevelOnly = true,
            bool includeGenerated = false,
            [Description("Only return count + histogram")] bool summaryOnly = false,
            int limit = 200)
            => McpBridge.Post("/api/scene/query", new { name, component, prefab, area, topLevelOnly, includeGenerated, summaryOnly, limit });

        [McpServerTool(Name = "entities_delete", Title = "Delete entities (bulk)", Destructive = true, OpenWorld = false)]
        [Description("Delete many entities at once: by 'ids' and/or the same filters as scene_query (name, component, prefab, area). " +
                     "Use dryRun=true first to see the count and per-name histogram. At least one of ids/filters is required.")]
        public static async Task<CallToolResult> DeleteMany(
            int[]? ids = null,
            string? name = null,
            string? component = null,
            string? prefab = null,
            AreaFilter? area = null,
            bool topLevelOnly = true,
            bool dryRun = false,
            [Description("Persistent entity UIDs (strings), in addition to 'ids'")] string[]? uids = null)
        {
            var (all, err) = await EntityRefs.ResolveMany(ids, uids);
            if (err != null) return err;
            var idList = ids == null && uids == null ? null : all;
            return await McpBridge.Post("/api/scene/delete", new { ids = idList, name, component, prefab, area, topLevelOnly, dryRun });
        }

        [McpServerTool(Name = "entity_remove_component", Title = "Remove component", Destructive = true, OpenWorld = false)]
        [Description("Remove a component (by type name) from an entity. Transform cannot be removed.")]
        public static async Task<CallToolResult> RemoveComponent(string type, int? id = null, [Description(EntityRefs.UidHelp)] string? uid = null)
        {
            var (rid, err) = await EntityRefs.Resolve(id, uid);
            return err ?? await McpBridge.Post($"/api/entity/{rid}/removecomponent", new { type });
        }

        [McpServerTool(Name = "entity_unpack", Title = "Unpack prefab instance", Destructive = true, OpenWorld = false)]
        [Description("Turn a prefab instance (and everything under it) into plain entities, like the Explorer's 'Unpack'. " +
                     "A prefab instance is saved as a reference to its prefab plus a transform: a component added to it, or a value " +
                     "changed on it, is gone after the next scene load (and Play saves and reloads). Unpack an instance before adding to it.")]
        public static async Task<CallToolResult> UnpackEntity(int? id = null, [Description(EntityRefs.UidHelp)] string? uid = null)
        {
            var (rid, err) = await EntityRefs.Resolve(id, uid);
            return err ?? await McpBridge.Post($"/api/entity/{rid}/unpack", new { });
        }

        [McpServerTool(Name = "prefab_apply", Title = "Apply instance to its prefab", Destructive = true, OpenWorld = false)]
        [Description("Write a prefab instance back into its prefab, like the Explorer's 'Apply to Prefab': the prefab becomes what this " +
                     "instance is (its components and their values, the transform reset), and every other instance is brought in line. " +
                     "The way to add a component to a prefab: add it to one instance, set it up, then apply. Everything changed on that " +
                     "instance goes into the prefab, so apply from one that is otherwise untouched; only members a component marks " +
                     "[PerInstance] (a rolled character's Seed) stay out. The prefab is changed in memory: follow with asset_save " +
                     "(guid in the result) to keep it.")]
        public static async Task<CallToolResult> ApplyToPrefab(int? id = null, [Description(EntityRefs.UidHelp)] string? uid = null)
        {
            var (rid, err) = await EntityRefs.Resolve(id, uid);
            return err ?? await McpBridge.Post($"/api/entity/{rid}/applytoprefab", new { });
        }

        [McpServerTool(Name = "prefab_create", Title = "Create prefab from entity", OpenWorld = false)]
        [Description("Save an entity and everything under it as a new prefab asset (the root's transform reset), like dragging it into " +
                     "the Asset Browser. 'path' is relative to Assets, e.g. 'Effects/Brazier Fire.prefab' (default: the Assets root, " +
                     "named after the entity); an existing file is never overwritten (a numeric suffix is added). The entity is left as it " +
                     "is: delete it if it was only built to make the prefab. Returns the new guid.")]
        public static async Task<CallToolResult> CreatePrefab(int? id = null, [Description(EntityRefs.UidHelp)] string? uid = null,
            [Description("Asset path relative to Assets, e.g. 'Effects/Brazier Fire.prefab'")] string? path = null)
        {
            var (rid, err) = await EntityRefs.Resolve(id, uid);
            return err ?? await McpBridge.Post($"/api/entity/{rid}/createprefab", new { path });
        }

        [McpServerTool(Name = "prefab_measure", Title = "Measure prefabs", ReadOnly = true, OpenWorld = false)]
        [Description("Bounds (min/max/size, relative to the prefab pivot at the origin) of one or more prefabs without placing them in the scene. " +
                     "Use before choosing scale ranges for PCG spawners or placing modular pieces; empty=true means the prefab renders nothing.")]
        public static Task<CallToolResult> MeasurePrefabs(string[] guids)
            => McpBridge.Post("/api/prefab/measure", new { guids });
    }
}
