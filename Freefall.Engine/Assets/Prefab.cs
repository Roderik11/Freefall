using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using Freefall.Base;
using Freefall.Components;
using Freefall.Reflection;
using Freefall.Serialization;

namespace Freefall.Assets
{
    /// <summary>
    /// A Prefab is a reusable entity template — a hierarchy of entities
    /// serialized as a flat list, identical to the .scene YAML format.
    /// Instantiation clones via serialize/deserialize: a fresh UID for a copy's root, and for its parts ids made from
    /// the root's (<see cref="GivePartIds"/>), the same at every load of a saved copy.
    /// </summary>
    [AssetTypeAlias("PrefabData")]
    public class Prefab : Asset
    {
        /// <summary>
        /// Raw YAML source for the prefab. Stored so we can re-parse
        /// on each Instantiate() call to get fresh instances.
        /// </summary>
        public byte[] SourceYaml { get; set; }

        /// <summary>
        /// Name of the root entity in this prefab (for display/debugging).
        /// </summary>
        public string RootEntityName { get; set; }

        /// <summary>
        /// Number of entities in this prefab (for display/debugging).
        /// </summary>
        public int EntityCount { get; set; }

        private static readonly ProfilerMarker _instantiateMarker = ProfilerMarker.Get("Prefab.Instantiate");

        // The entity names this prefab's copies share (Instantiate): one string per name, kept with the asset
        private readonly Dictionary<string, string> _names = new();
        private static readonly ProfilerMarker _applyMarker = ProfilerMarker.Get("Prefab.ApplyTo");

        // The prefabs ApplyTo is inside of, outermost first: a prefab that holds itself, at any depth, stops there
        [ThreadStatic] private static List<string>? _applying;

        // What parsing SourceYaml does, recorded at the first instance and replayed for the next ones (PCG and kits
        // instantiate the same prefab thousands of times). Tied to the YAML array it was recorded from: a new
        // SourceYaml (reimport, prefab update) records again, and so does a script reload (Recording.IsCurrent).
        private sealed record Template(byte[] Yaml, YAMLSerializer.Recording Recording);
        private Template? _template;

        /// <summary>Diagnostics: FREEFALL_PREFAB_TEMPLATES=0 before starting parses every instance (to compare scenes with scene_fingerprint).</summary>
        public static readonly bool UseTemplates = Environment.GetEnvironmentVariable("FREEFALL_PREFAB_TEMPLATES") != "0";

        // The serializer the replays use, one per thread and taken while in use (a prefab hydrated inside a replay gets
        // one of its own). Every load resets what it reads. A new one per copy was a YAML serializer with its map and
        // lists, made and dropped for every copy (ram.md "What a spawn takes").
        [ThreadStatic] private static EntitySerializer? _replaySerializer;

        /// <summary>The prefab's entities, made anew (fresh UIDs): replays the recorded parse when it still applies.</summary>
        private List<Entity> LoadEntities(bool skipPrefabHydration)
        {
            var yaml = SourceYaml;
            var template = _template;
            if (UseTemplates && template != null && ReferenceEquals(template.Yaml, yaml) && template.Recording.IsCurrent
                && !template.Recording.HasFailed)
            {
                var replayer = _replaySerializer ?? new EntitySerializer { DuplicateMode = true };
                _replaySerializer = null;
                try
                {
                    return replayer.LoadFromRecording(template.Recording, skipPrefabHydration);
                }
                finally
                {
                    _replaySerializer = replayer;
                }
            }

            var serializer = new EntitySerializer { DuplicateMode = true };
            if (!UseTemplates || template != null && ReferenceEquals(template.Yaml, yaml) && template.Recording.IsCurrent)
                return serializer.LoadFromBytes(yaml, skipPrefabHydration);   // templates off, or this YAML's replay fails

            var recording = new YAMLSerializer.Recording();
            var entities = serializer.LoadFromBytes(yaml, recording, skipPrefabHydration);
            _template = new Template(yaml, recording);
            return entities;
        }

        private static readonly ProfilerMarker _preloadMarker = ProfilerMarker.Get("Prefab.Preload");

        // The YAML whose assets Preload loaded: a new SourceYaml (reimport, prefab update) loads again
        private byte[]? _preloaded;

        /// <summary>
        /// Loads every asset the prefab's copies use (meshes, materials, animation clips, sound banks, the assets of the
        /// prefabs inside it), so that its first <see cref="Instantiate"/> finds them loaded. For what is spawned later
        /// in play, called while a load screen is up (a worn horse item's prefab, at the wearer's wake-up): the first
        /// summon of the Bay Horse loaded its mesh, clips and sounds in the frame, 255 ms. Nothing is made in the world.
        /// Main thread. Once per <see cref="SourceYaml"/>: later calls return at once. Returns the ms it took.
        /// </summary>
        public double Preload() => Preload(null);

        private double Preload(HashSet<Prefab>? visiting)
        {
            var yaml = SourceYaml;
            if (yaml == null || ReferenceEquals(_preloaded, yaml) || Engine.Assets == null) return 0;
            visiting ??= new HashSet<Prefab>();
            if (!visiting.Add(this)) return 0;   // a prefab that holds itself, at any depth

            using var _ = _preloadMarker.Auto();
            long start = System.Diagnostics.Stopwatch.GetTimestamp();

            // The references in the YAML are GUIDs (32 hex digits): each one the asset database knows is loaded as its
            // recorded type, which is the field's type the copies resolve it as (one cache entry: AssetManager.CacheKey)
            foreach (var guid in GuidTokens(yaml))
            {
                if (string.Equals(guid, Guid, StringComparison.OrdinalIgnoreCase)) continue;
                var type = AssetDatabase.GetAssetType(guid);
                if (type == null || type == typeof(SceneAsset)) continue;
                var asset = Engine.Assets.LoadByGuid(guid, type);
                if (asset is Prefab inner) inner.Preload(visiting);
            }

            _preloaded = yaml;
            return System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        }

        // Every run of exactly 32 hex digits in the bytes, lower-cased, each once (as the publish scan reads references)
        private static IEnumerable<string> GuidTokens(byte[] bytes)
        {
            var seen = new HashSet<string>();
            int start = -1;
            for (int i = 0; i <= bytes.Length; i++)
            {
                byte b = i < bytes.Length ? bytes[i] : (byte)0;
                if (b is >= (byte)'0' and <= (byte)'9' or >= (byte)'a' and <= (byte)'f' or >= (byte)'A' and <= (byte)'F')
                {
                    if (start < 0) start = i;
                    continue;
                }
                if (start >= 0 && i - start == 32)
                {
                    var token = Encoding.ASCII.GetString(bytes, start, 32).ToLowerInvariant();
                    if (seen.Add(token)) yield return token;
                }
                start = -1;
            }
        }

        /// <summary>
        /// Instantiate this prefab: parse the YAML, assign fresh UIDs,
        /// resolve asset references, and register entities in EntityManager.
        /// Returns the root entity (first in the list).
        /// </summary>
        public Entity Instantiate()
        {
            using var _ = _instantiateMarker.Auto();
            if (SourceYaml == null || SourceYaml.Length == 0)
            {
                Debug.LogWarning("Prefab", $"Cannot instantiate '{Name}': no source YAML");
                return null;
            }

            // The serializer handles everything:
            //   - Deserializes entities (Entity constructor auto-generates fresh UIDs + registers)
            //   - Resolves UID cross-references within the prefab
            //   - Resolves asset references via LoadByGuid
            // The prefabs inside are hydrated here, after the parts have their ids, as ApplyTo does: a copy placed now
            // has the ids the next load of the scene gives it
            var entities = LoadEntities(skipPrefabHydration: true);

            if (entities.Count == 0)
            {
                Debug.LogWarning("Prefab", $"Cannot instantiate '{Name}': YAML produced 0 entities");
                return null;
            }

            GivePartIds(entities[0].UID, entities);
            HydrateNested(entities, 0);

            // Tag all entities as instances of this prefab
            foreach (var e in entities)
            {
                e.Prefab = this;
                break;
            }

            // The copies' names as one string per name of this prefab: the YAML made every copy its own (48 B per
            // entity of a cliff rock's kind, ram.md)
            lock (_names)
            {
                foreach (var e in entities)
                {
                    if (e.Name == null) continue;
                    if (_names.TryGetValue(e.Name, out var shared)) e.Name = shared;
                    else _names[e.Name] = e.Name;
                }
            }

            Debug.Log($"[Prefab] Instantiated '{Name}': {entities.Count} entities");
            return entities[0]; // root entity
        }

        /// <summary>
        /// Get the YAML source as a string (for saving to .prefab file).
        /// </summary>
        public string ToYaml()
        {
            if (SourceYaml == null) return string.Empty;
            return Encoding.UTF8.GetString(SourceYaml);
        }

        /// <summary>
        /// Apply this prefab's components to an existing entity.
        /// Used during scene loading: the entity already has UID + Transform from the scene file,
        /// so we only add the components defined in the prefab (MeshRenderer, RigidBody, etc.).
        /// For multi-entity prefabs, child entities are re-parented to the target.
        /// </summary>
        public void ApplyTo(Entity target)
        {
            using var _ = _applyMarker.Auto();
            if (SourceYaml == null || SourceYaml.Length == 0) return;

            var prefabEntities = LoadEntities(skipPrefabHydration: true);

            if (prefabEntities.Count == 0) return;

            // The parts take ids from the saved root before the prefabs inside take theirs from them
            GivePartIds(target.UID, prefabEntities);
            HydrateNested(prefabEntities, 1);

            // Copy non-Transform components from the prefab's root entity to the target
            // Detach first: the deserializer registered them in ComponentCache under the temporary root, and a
            // component left there is listed twice in ComponentCache<T>.All and stays referenced by the root.
            var root = prefabEntities[0];
            foreach (var component in root.Components.ToList())
            {
                if (component is Transform) continue;
                root.DetachComponent(component);
                target.AddComponent(component);
            }

            // Re-parent child entities: any entity whose Transform.Parent was the root
            // gets re-parented to the target's Transform
            for (int i = 1; i < prefabEntities.Count; i++)
            {
                var child = prefabEntities[i];
                if (child.Transform.Parent == root.Transform)
                    child.Transform.Parent = target.Transform;
            }

            // Tag it
            target.Prefab = this;

            // Destroy the now-empty temporary root (children were re-parented above and stay alive). Merely
            // unregistering it leaked it: its Transform keeps a TransformBuffer slot that references the entity.
            root.Destroy();
        }

        /// <summary>
        /// A copy's parts take ids made from its root's UID and their place in the prefab, never fresh ones: the root's
        /// components but its Transform, every other entity and each of its components. A saved copy is its root alone
        /// in the scene file, so its parts are made again at every load; with fresh ids they came back as others each
        /// time. The terrain bakes stamps of equal Priority in the order of their UIDs
        /// (<see cref="Freefall.Components.TerrainStamp.CompareBakeOrder"/>), so the goblin kit's GV Scrape stamps (213 in TestWorld, all at
        /// P23, a hut's two overlapping) went onto the ground in another order at every load: the heights came out
        /// otherwise, the editor could not keep its saved ones (a 10 s readback), the terrain stood on Save Changed Assets
        /// after every load, and the PCG cache's ground keys round the villages changed, so 98 generators ran in every
        /// load (2026-12-14). The same as the project's StableIds for what scripts make in code (pcg_determinism.md).
        /// </summary>
        private static void GivePartIds(ulong rootUid, List<Entity> entities)
        {
            ulong place = 0;
            foreach (var component in entities[0].Components)
                if (component is not Transform) component.UID = PartId(rootUid, place++);
            for (int i = 1; i < entities.Count; i++)
            {
                var entity = entities[i];
                entity.UID = PartId(rootUid, (1UL << 32) + (ulong)i);
                place = 0;
                foreach (var component in entity.Components) component.UID = PartId(entity.UID, place++);
            }
        }

        /// <summary>The id of a copy's part: SplitMix64 of its owner's id and its place. The same in every run, never 0.</summary>
        internal static ulong PartId(ulong owner, ulong place)
        {
            ulong z = owner + 0x9E3779B97F4A7C15UL * (place + 1);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
            z ^= z >> 31;
            return z == 0 ? 1 : z;
        }

        /// <summary>
        /// The prefab's entities that are prefab instances themselves (a building made of its model's own prefabs) are in
        /// its YAML as references only, so they need their prefab's components too. Read without hydration, a scene load
        /// brought them back as bare Transforms: Eldermoor's bank lost its plinth and safe at the first reload
        /// (2026-10-29). Called once the parts have their ids, so the prefabs inside make theirs from them.
        /// </summary>
        private void HydrateNested(List<Entity> entities, int from)
        {
            _applying ??= new List<string>();
            _applying.Add(Guid);
            try
            {
                for (int i = from; i < entities.Count; i++)
                {
                    var child = entities[i];
                    var guid = child.Prefab?.Guid;
                    if (string.IsNullOrEmpty(guid) || _applying.Contains(guid)) continue;
                    if (Engine.Assets?.LoadByGuid(guid, typeof(Prefab)) is not Prefab nested) continue;
                    child.Prefab = nested;
                    nested.ApplyTo(child);
                }
            }
            finally
            {
                _applying.RemoveAt(_applying.Count - 1);
            }
        }

        public static Prefab Create(Entity source)
        {
            // Collect the full hierarchy: root + all descendants (depth-first)
            var hierarchy = new List<Entity>();
            CollectHierarchy(source, hierarchy);

            // Temporarily zero out root transform for serialization
            var savedPos = source.Transform.Position;
            var savedRot = source.Transform.Rotation;
            var savedScale = source.Transform.Scale;
            var savedParent = source.Transform.Parent;

            // Temporarily clear prefab reference so SaveToString emits ALL components
            // (otherwise it only emits Transform for prefab instances)
            var savedPrefab = source.Prefab;
            source.Prefab = null;

            source.Transform.Position = System.Numerics.Vector3.Zero;
            source.Transform.Rotation = System.Numerics.Quaternion.Identity;
            source.Transform.Scale = System.Numerics.Vector3.One;
            source.Transform.Parent = null;

            // Serialize the entire hierarchy to YAML
            var serializer = new EntitySerializer();
            var yaml = serializer.SaveToString(hierarchy);

            // Restore transform and prefab reference
            source.Transform.Position = savedPos;
            source.Transform.Rotation = savedRot;
            source.Transform.Scale = savedScale;
            source.Transform.Parent = savedParent;
            source.Prefab = savedPrefab;

            var prefab = new Prefab
            {
                Name = source.Name,
                SourceYaml = Encoding.UTF8.GetBytes(yaml),
                RootEntityName = source.Name,
                EntityCount = hierarchy.Count
            };
            prefab.MarkDirty();

            Debug.Log($"[Prefab] Updated created '{prefab.Name}' ({hierarchy.Count} entities)");

            return prefab;
        }

        /// <summary>
        /// Capture an instance's current state back into this prefab's source YAML,
        /// then propagate the changes to all other instances.
        /// Flow: instance → prefab asset → all other instances.
        /// Transform is reset to identity in the saved prefab.
        /// Returns the number of other instances updated.
        /// </summary>
        public int UpdateFromInstance(Entity source)
        {
            // Collect the full hierarchy: root + all descendants (depth-first)
            var hierarchy = new List<Entity>();
            CollectHierarchy(source, hierarchy);

            // Temporarily zero out root transform for serialization
            var savedPos = source.Transform.Position;
            var savedRot = source.Transform.Rotation;
            var savedScale = source.Transform.Scale;
            var savedParent = source.Transform.Parent;

            // Temporarily clear prefab reference so SaveToString emits ALL components
            // (otherwise it only emits Transform for prefab instances)
            var savedPrefab = source.Prefab;
            source.Prefab = null;

            source.Transform.Position = System.Numerics.Vector3.Zero;
            source.Transform.Rotation = System.Numerics.Quaternion.Identity;
            source.Transform.Scale = System.Numerics.Vector3.One;
            source.Transform.Parent = null;

            // What belongs to the instance stays out of the prefab
            var own = SetAsidePerInstance(hierarchy);

            // Serialize the entire hierarchy to YAML
            var serializer = new EntitySerializer();
            var yaml = serializer.SaveToString(hierarchy);

            foreach (var (component, field, value) in own)
                field.SetValue(component, value);

            // Restore transform and prefab reference
            source.Transform.Position = savedPos;
            source.Transform.Rotation = savedRot;
            source.Transform.Scale = savedScale;
            source.Transform.Parent = savedParent;
            source.Prefab = savedPrefab;

            // Update the prefab asset
            SourceYaml = Encoding.UTF8.GetBytes(yaml);
            RootEntityName = source.Name;
            EntityCount = hierarchy.Count;
            MarkDirty();

            Debug.Log($"[Prefab] Updated prefab '{Name}' from instance '{source.Name}' ({hierarchy.Count} entities)");

            // Propagate to all other instances
            return UpdateAllInstances();
        }

        /// <summary>
        /// For the moment an instance is written into this prefab: give its <see cref="PerInstanceAttribute"/>
        /// members the values the prefab has for them (on a component the prefab does not have yet:
        /// the value a new one has), and return what to put back afterwards. Without this, applying
        /// an instance wrote down who that one instance happened to be (the seed a character rolled)
        /// and every instance came back as the same one.
        /// </summary>
        private List<(Component component, Field field, object value)> SetAsidePerInstance(List<Entity> hierarchy)
        {
            var aside = new List<(Component, Field, object)>();

            // The prefab as it stands, entity for entity while both have the same shape; else only the roots
            List<Entity> template = null;
            if (SourceYaml != null && SourceYaml.Length > 0)
                template = new EntitySerializer { DuplicateMode = true }.LoadFromBytes(SourceYaml, skipPrefabHydration: true);

            var written = hierarchy.Where(e => !e.DontSave).ToList();
            bool sameShape = template != null && template.Count == written.Count;

            for (int i = 0; i < written.Count; i++)
            {
                var counterpart = sameShape ? template[i]
                                : i == 0 && template != null && template.Count > 0 ? template[0] : null;

                foreach (var component in written[i].Components)
                {
                    var type = component.GetType();
                    Component theirs = null, fresh = null;
                    bool looked = false;

                    foreach (var field in Reflector.GetMapping(type))
                    {
                        if (field.Ignored || !field.CanWrite || field.GetAttribute<PerInstanceAttribute>() == null) continue;

                        if (!looked)
                        {
                            looked = true;
                            theirs = counterpart?.Components.FirstOrDefault(c => c.GetType() == type);
                        }

                        var from = theirs ?? (fresh ??= (Component)Activator.CreateInstance(type));
                        aside.Add((component, field, field.GetValue(component)));
                        field.SetValue(component, field.GetValue(from));
                    }
                }
            }

            if (template != null)
                for (int i = template.Count - 1; i >= 0; i--)
                    template[i].Destroy();

            return aside;
        }

        /// <summary>
        /// Delta-update a single live entity from prefab source.
        /// Uses a pre-deserialized template to avoid redundant YAML parsing.
        /// Matches components by type: copies fields for existing, adds new, removes orphaned.
        /// Preserves Transform (position, rotation, scale).
        /// </summary>
        public void UpdateInstance(Entity target, Entity template)
        {
            // Build type → component map from template (skip Transform)
            var templateComponents = new Dictionary<Type, Component>();
            foreach (var comp in template.Components)
            {
                if (comp is Transform) continue;
                templateComponents[comp.GetType()] = comp;
            }

            // Walk target's non-Transform components
            var toRemove = new List<Component>();
            var matchedTypes = new HashSet<Type>();

            foreach (var comp in target.Components)
            {
                if (comp is Transform) continue;
                var type = comp.GetType();

                if (templateComponents.TryGetValue(type, out var templateComp))
                {
                    // Type exists in both — delta copy fields; what belongs to the instance stays its own
                    CopyFields(templateComp, comp, keepPerInstance: true);
                    matchedTypes.Add(type);
                }
                else
                {
                    // Orphaned: exists in target but not in template
                    toRemove.Add(comp);
                }
            }

            // Remove orphaned components
            foreach (var comp in toRemove)
                target.RemoveComponent(comp);

            // Add new components (in template but not in target)
            foreach (var (type, templateComp) in templateComponents)
            {
                if (matchedTypes.Contains(type)) continue;

                // Add a fresh copy, never the template's own instance: the template is shared by every
                // instance being updated and is destroyed afterwards (which destroys its components).
                // The copy gets its own Id/UID from the Component constructor.
                var copy = (Component)Activator.CreateInstance(type);
                CopyFields(templateComp, copy);
                copy.Enabled = templateComp.Enabled;
                target.AddComponent(copy);
            }

            // Ensure prefab link
            target.Prefab = this;
        }

        /// <summary>
        /// Update all live instances of this prefab in the scene.
        /// Deserializes YAML once and reuses the template for all instances.
        /// Returns the number of entities updated.
        /// </summary>
        public int UpdateAllInstances()
        {
            if (SourceYaml == null || SourceYaml.Length == 0) return 0;

            // Deserialize once
            var serializer = new EntitySerializer { DuplicateMode = true };
            var templateEntities = serializer.LoadFromBytes(SourceYaml, skipPrefabHydration: true);
            if (templateEntities.Count == 0) return 0;

            var template = templateEntities[0];

            // Find all instances
            var instances = EntityManager.Entities
                .Where(e => e.Prefab == this)
                .ToList();

            foreach (var instance in instances)
                UpdateInstance(instance, template);

            // Clean up temporary template entities
            // Must use Destroy() — not just RemoveEntity — to unregister
            // components from ComponentCaches (MeshRenderer, etc.)
            for (int i = templateEntities.Count - 1; i >= 0; i--)
                templateEntities[i].Destroy();

            Debug.Log($"[Prefab] Updated {instances.Count} instances of '{Name}'");
            return instances.Count;
        }

        /// <summary>
        /// After a hot reload of this prefab (<paramref name="oldYaml"/> = its YAML before): live instances whose
        /// root MeshRenderer still has the old prefab's per-slot materials take the new ones. A model's own prefab
        /// numbers its slots in the order the parts first appear in the file, so a part added to the model (an
        /// apple tree's fruit, written after the wood) moves every later slot: the reloaded mesh's parts then drew
        /// with their neighbours' materials until the scene was loaded again. A list an instance has changed on its
        /// own stays as it is. Returns how many instances changed.
        /// </summary>
        internal int FollowMaterialSlots(byte[]? oldYaml)
        {
            if (oldYaml == null || oldYaml.Length == 0 || SourceYaml == null || SourceYaml.Length == 0) return 0;
            var instances = EntityManager.Entities.Where(e => e.Prefab == this).ToList();
            if (instances.Count == 0) return 0;

            var before = new EntitySerializer { DuplicateMode = true }.LoadFromBytes(oldYaml, skipPrefabHydration: true);
            var after = new EntitySerializer { DuplicateMode = true }.LoadFromBytes(SourceYaml, skipPrefabHydration: true);
            int changed = 0;
            var was = before.Count > 0 ? before[0].GetComponent<MeshRenderer>() : null;
            var now = after.Count > 0 ? after[0].GetComponent<MeshRenderer>() : null;
            if (was != null && now != null && !SameSlots(was.Materials, now.Materials))
            {
                foreach (var instance in instances)
                {
                    var renderer = instance.GetComponent<MeshRenderer>();
                    if (renderer == null || !SameSlots(renderer.Materials, was.Materials)) continue;
                    renderer.Materials = now.Materials
                        .Select(o => new MaterialOverride { MaterialSlot = o.MaterialSlot, Material = o.Material })
                        .ToList();
                    changed++;
                }
            }

            for (int i = before.Count - 1; i >= 0; i--) before[i].Destroy();
            for (int i = after.Count - 1; i >= 0; i--) after[i].Destroy();
            if (changed > 0)
                Debug.Log($"[Prefab] '{Name}': {changed} of {instances.Count} instances take its new material slots");
            return changed;
        }

        /// <summary>The same material in every slot (by asset GUID: a reload keeps the instance, a load resolves anew).</summary>
        private static bool SameSlots(List<MaterialOverride>? a, List<MaterialOverride>? b)
        {
            int na = a?.Count ?? 0, nb = b?.Count ?? 0;
            if (na != nb) return false;
            for (int i = 0; i < na; i++)
            {
                var slot = a![i];
                var other = b!.Find(o => o.MaterialSlot == slot.MaterialSlot);
                if (other == null) return false;
                if (!ReferenceEquals(other.Material, slot.Material) && other.Material?.Guid != slot.Material?.Guid) return false;
            }
            return true;
        }

        /// <summary>
        /// Copy serializable fields from source component to target component (same type).
        /// Uses Reflector.GetMapping for field discovery, skips DontSerialize/Ignored fields.
        /// Only copies fields from the concrete type — Component base fields (Entity, UID, Id, etc.)
        /// are infrastructure and must not be overwritten.
        /// </summary>
        private static void CopyFields(Component source, Component target, bool keepPerInstance = false)
        {
            var mapping = Reflector.GetMapping(source.GetType());

            foreach (var field in mapping)
            {
                if (field.Ignored) continue;
                if (!field.CanWrite) continue;
                if (field.DeclaringType == typeof(Component)) continue;
                if (keepPerInstance && field.GetAttribute<PerInstanceAttribute>() != null) continue;

                try
                {
                    var value = field.GetValue(source);
                    field.SetValue(target, value);
                }
                catch { /* skip fields that fail to copy */ }
            }
        }
        /// <summary>
        /// Collect an entity and all its descendants depth-first.
        /// Used by UpdateFromInstance to serialize the full prefab hierarchy.
        /// </summary>
        private static void CollectHierarchy(Entity entity, List<Entity> result)
        {
            result.Add(entity);
            int childCount = entity.Transform.GetChildCount();
            for (int i = 0; i < childCount; i++)
            {
                var child = entity.Transform.GetChild(i);
                if (child?.Entity != null)
                    CollectHierarchy(child.Entity, result);
            }
        }
    }
}
