namespace Freefall.Editor.Mcp
{
    /// <summary>Sent to MCP clients on initialize — conventions an agent needs before its first call.</summary>
    public static class McpInstructions
    {
        public const string Text = """
            Controls the running Freefall editor (DX12 game engine). Every call executes on the editor's main thread.

            Workflow
            - Start with editor_status. If no project is open, use project_list_recent + project_open.
            - Before any scene work read the repo's .claude/skills/freefall-scene-building/reference.md whole: the one sheet
              for stamps, grass, water levels, PCG, town plans, roads, the builders, recipes and the checks after each change.
              What a component's or asset's field means comes from the code: component_docs types=A,B.
            - The ten rules that cost the most when broken:
              1. Look at the spot (pictures from above and at eye height, the stamps under it) before changing it, and
                 check with pictures after; a script's numbers are not a check.
              2. Find the builder that owns a thing (TownPlan, RiverBuilder, WoodlandBuilder, RockDresser, LaneRoute...)
                 and change its input; hand edits to its output are undone by its next run.
              3. Stamps run in ascending Priority within three separate stacks (height, paint, decoration). A Set only
                 flattens what lower priorities built: read the stamps under a site and outrank every Add you cross.
              4. A closed-spline HeightStamp fades INWARD and grows by its Radius (default 4): Radius 0 ends it on the outline.
              5. Grass grows through meshes and water. Clear it by painting a layer the grass does not need under the
                 surface, or with a DecoStamp Multiply 0 above every Add (P1000) on the surface's own outline. Paint
                 does not clear entries that need no layer, such as the rushes along every shore.
              6. A river's surface is its spline Y + Depth x width^DepthWithWidth; build decks and floors from that level.
              7. Scatter moves only when its PCG reruns: pcg_execute the areas round a new stamp or building. ExcludeStamps
                 sees only local SplatStamps.
              8. Doors are never blocked; nothing (walls, hedges, props) crosses a street or a door. Check doors at eye height.
              9. Never save the scene unasked (the user saves). Prefab instances keep no overrides.
              10. Every scene-building lesson goes into reference.md as a rule.
            - Verify visual changes with screenshot: target='editor' shows the whole UI (inspector, console, panels),
              target='viewport' only the 3D view; use 'crop' at maxSize=0 to inspect small details at full resolution.
            - After an action, console_log shows warnings/errors it produced (console_clear first to isolate them).

            Entities & components
            - Entity ids are ints that are only valid until the next scene load or editor restart. Every entity result also
              carries a 'uid' string (persistent, saved in the scene); every entity tool accepts uid instead of id. Keep uids for
              anything you will touch again later. Generated PCG output gets new uids on every regeneration.
            - Member names in entity_set_properties / asset_set_properties are exact PascalCase C# names; read them from
              entity_get / asset_get first. Only top-level members can be set (no 'A.B' paths): lists are replaced whole
              with a JSON array, nested data objects (e.g. TerrainDecorator.Variants entries) with a JSON object of their members.
            - Value encodings: vectors {x,y,z} or [x,y,z]; quaternions {x,y,z,w}; Color3/Color4 [r,g,b(,a)]; enums by name;
              asset references by GUID string; entity references {"entity": id} / {"entityUid": "uid"} (null clears);
              component references the same plus optional "component": "Type".
            - Prefer prefab GUIDs over mesh GUIDs for entity_instantiate. Anything repeated over an area goes through PCG
              (below): there is no scatter tool.
            - Terrain is authored ONLY with stamp components on entities, edited via entity_add_component +
              entity_set_properties; there is no painting and the Terrain asset holds no layers. HeightStamp shapes the
              ground, SplatStamp places a TerrainLayer asset (Layer = its GUID), DecoStamp places or thins a TerrainDecorator
              asset. Shape=Local is a circle or the entity's Spline; Shape=Global covers the terrain the entity is parented
              under and is limited by the stamp's filter (HeightRange, SlopeRange, RequireLayers, ExcludeLayers) — that is
              how terrain-wide rules are written. Stamps composite in ascending Priority: a later SplatStamp paints over an
              earlier one. A BiomeStamp places a Biome asset (a list of layer rules and decorator rules, each with its own
              filter): its rules paint and grow inside the stamp's shape as splat/deco stamps would, at its Priority.
              terrain_info lists the layers, decorators and biomes the stamps currently put on the terrain.

            Assets
            - The editor loads assets from its Library cache: editing .asset files on disk does NOT reach it. Use asset_set_properties
              (saves + reimports), and asset_create for new assets. Material texture slots: material_set_textures.
            - Import settings of source files (models, textures, audio, ...) are not asset members: asset_get_import_settings /
              asset_set_import_settings (one file or a whole folder). asset_reimport forces a reimport of a folder whose files did
              not change (after an importer change); asset_refresh only imports files newer than their last import.

            Placement & PCG (prefer PCG for anything repeated)
            - Scatter vegetation, rocks, clutter, lanterns etc. with PCG: an entity with a Spline (closed = area) and a
              PCGComponent whose Graph is a PCGGraph asset. Moving/reshaping the spline re-runs it; output is regenerated, never saved.
            - Spline entity pivots belong at the centre of their points, not at the origin, so users can move them by the transform.
              entity_build takes world points and sets the pivot. After editing Spline.Points directly, call spline_recenter.
            - Author graphs with graph_node_types → graph_get → graph_edit (add/set/remove/connect in one call; re-runs users).
              A node's seed hangs on its id: change settings with 'set', never by removing and re-adding nodes. graph_edit
              re-runs every user of the graph. With Cells on, pcg_execute's counts are containers, not placements: look.
            - Bulk stamp or spline work (tens or hundreds of HeightStamps/SplatStamps placed, edited, moved or deleted): call
              pcg_pause paused=true first and pcg_pause paused=false when done. Paused, each change only queues the PCG
              components it touches; the resume regenerates each of them once. A scene load resumes it; editor_status shows it.
            - prefab_inspect before placing buildings/lights: door sides + ground-level flag, working lights/emitters, problems.
            - prefab_measure gives prefab sizes without placing them; scene_query / entities_delete work on many entities at once.
            - Hand-placed assemblies (a building from modular kit pieces, a market stall set) go in with ONE entity_instantiate_batch
              call: item transforms local to a new 'group' entity, so the assembly moves/turns as a unit. Never loop entity_instantiate.

            Limits
            - C# engine/editor changes need a rebuild and editor restart (editor_shutdown first; the DLL is locked while running).
            - Shaders hot-reload from the checkout's Freefall.Engine/Resources/Shaders when saved.
            - Saving a project script reloads scripts and re-lays every TownPlan: the editor may not answer for a while;
              wait with editor_status, then read console_log.
            - This server is stateless: after an editor restart, calls simply work again once it is back up.
            """;
    }
}
