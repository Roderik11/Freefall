using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using Freefall.Assets;
using Freefall.Base;
using Freefall.Components;
using Freefall.Graphics;

namespace Freefall.World
{
    /// <summary>
    /// What a prefab draws, read once per prefab from one copy of it: its renderers' LOD chains (for the world cells'
    /// instances) and what its coarsest LOD is made of (for the far forms). Main thread; the parts are read-only after.
    /// </summary>
    internal static class PrefabShapes
    {
        /// <summary>What a part of the coarsest LOD is: a closed shell in a world-space material (a rock: Auto gives it an
        /// impostor), a tree's cards (an impostor in their place, or themselves in the far forest), or neither.</summary>
        internal enum Kind { Shell, Card, Skip }

        internal sealed class Part
        {
            public Material? Material;
            public Kind Kind;
            public Vector3 Centre;                           // cards: the part's bounds centre (what the effect lays them flat about)
            public Mesh? Mesh;                               // where the part comes from: a far forest draws it as it is
            public int PartIndex;
            public Matrix4x4 ToRoot;                         // its renderer under the prefab's root
        }

        /// <summary>What a part's material makes it, as its effect declares (render state Far=): a shell (a rock), a tree's
        /// cards, or neither.</summary>
        internal static Kind KindOf(Material? m) => FarOf(m) switch
        {
            "Shell" => Kind.Shell,
            "Cards" => Kind.Card,
            _ => Kind.Skip,
        };

        /// <summary>What a material's effect declares it is to the far forms (ShaderRenderState.Far), or null.</summary>
        internal static string? FarOf(Material? m) => m?.Effect?.RenderState?.Far;

        /// <summary>One MeshRenderer of a prefab: its mesh, where it sits under the root, and its LOD chain heads with their
        /// materials, as MeshRenderer.AddDraws registers them.</summary>
        internal sealed class Renderer
        {
            public Mesh Mesh = null!;
            public Matrix4x4 ToRoot;
            public (int Part, Material Material)[] Chains = Array.Empty<(int, Material)>();

            /// <summary>The local matrices from the renderer's entity up to the root's child (the root's own is the
            /// placement's): a copy's world matrix is made from them level by level, as Transform.Matrix makes it, so a
            /// record's renderer has exactly the matrix its entity would have (<see cref="WorldOf"/>). Empty: on the root.</summary>
            public Matrix4x4[] Chain = Array.Empty<Matrix4x4>();

            /// <summary>Drawn: the renderer is enabled.</summary>
            public bool Enabled;

            /// <summary>Static for the navmesh bake: no RigidBody on it or above it in the prefab, or a static one.</summary>
            public bool Static;

            /// <summary>Under a NavMeshBlocker in the prefab: the bake clears the navmesh over and round it.</summary>
            public bool Blocks;

            /// <summary>Leaves and nothing solid: it draws with a foliage effect and has no collider on it or above it in
            /// the prefab (a bush, a hedge, a grass cluster). Bodies go through it, so the navmesh bake leaves it out.</summary>
            public bool Plant;

            /// <summary>Where it reaches its coarsest LOD: its radius × LODBias × its scale in the prefab over the coarsest
            /// LOD's screen size; × the placement's scale × LODScale × √FoVFactor = the distance (as cull_instances.hlsl
            /// switches). 0 = no LOD chain: it looks the same at every distance.</summary>
            public float CoarseTerm;

            /// <summary>What its coarsest LOD (with the parts outside the chain) is made of: tree cards (the far forest's
            /// cards or an impostor can stand for them), CliffRock shells (an impostor), anything else (no far form).</summary>
            public bool CoarseCards, CoarseShells, CoarseOther;

            /// <summary>Its world matrix in a copy whose root stands at <paramref name="rootWorld"/>, computed as the
            /// engine's transforms compute it (local × parent's world, level by level), to the bit.</summary>
            public Matrix4x4 WorldOf(in Matrix4x4 rootWorld)
            {
                var m = rootWorld;
                for (int i = Chain.Length - 1; i >= 0; i--) m = Chain[i] * m;
                return m;
            }
        }

        internal static float MaxAxisScale(in Matrix4x4 m) => MathF.Sqrt(MathF.Max(
            new Vector3(m.M11, m.M12, m.M13).LengthSquared(),
            MathF.Max(new Vector3(m.M21, m.M22, m.M23).LengthSquared(), new Vector3(m.M31, m.M32, m.M33).LengthSquared())));

        // A transform's local matrix, as Transform.Matrix makes it
        private static Matrix4x4 LocalMatrix(Transform t) =>
            Matrix4x4.CreateScale(t.Scale) * Matrix4x4.CreateFromQuaternion(t.Rotation) * Matrix4x4.CreateTranslation(t.Position);

        private static readonly Dictionary<Prefab, Part[]> s_parts = new();
        private static readonly HashSet<Prefab> s_wants = new();

        /// <summary>A plant is given an impostor by Auto from this radius on (a bush; a grass cluster or a flower is
        /// too small to be worth a picture and a tree of the far forest a placement).</summary>
        public const float MinPlantRadius = 1f;

        /// <summary>
        /// What FarForm.Auto gives an impostor: a tree (its coarsest LOD is cards), a rock (a CliffRock shell), or a
        /// bush: a renderer with a LOD chain whose finest LOD draws with a foliage effect, <see cref="MinPlantRadius"/>
        /// or more in radius. Its impostor takes the mesh's place where it is sharp enough, so the chain's coarse LODs
        /// are never drawn (the generated bushes' were clumps of large leaves).
        /// </summary>
        public static bool WantsImpostor(Prefab prefab)
        {
            if (!s_parts.ContainsKey(prefab)) Of(prefab);
            return s_wants.Contains(prefab);
        }

        // A plant's leaves (gbuffer_foliage, a project's OpaqueFoliage: Far=Foliage), as Impostors takes it
        private static bool IsFoliage(Material? m) => FarOf(m) == "Foliage";

        /// <summary>Whether any part the renderer draws uses a foliage effect (leaves, grass blades).</summary>
        internal static bool DrawsFoliage(MeshRenderer r)
        {
            var mesh = r.Mesh;
            if (mesh == null) return false;
            for (int pi = 0; pi < mesh.MeshParts.Count; pi++)
            {
                var part = mesh.MeshParts[pi];
                if (!part.Enabled) continue;
                var m = r.Materials.FirstOrDefault(x => x.MaterialSlot == part.MaterialSlot)?.Material ?? r.Material;
                if (IsFoliage(m)) return true;
            }
            return false;
        }

        /// <summary>A plant bodies go through: it draws foliage and nothing on it or above it has a collider. The navmesh
        /// bake leaves it out (bushes and hedges cut holes in the navmesh round them until 2026-12-12).</summary>
        internal static bool IsSoftPlant(MeshRenderer r) => DrawsFoliage(r) && r.Entity?.GetComponentInParents<Collider>() == null;
        private static readonly Dictionary<Prefab, Renderer[]> s_renderers = new();

        public static Renderer[] RenderersOf(Prefab prefab)
        {
            if (!s_renderers.TryGetValue(prefab, out var renderers))
            {
                Of(prefab);
                renderers = s_renderers.GetValueOrDefault(prefab) ?? Array.Empty<Renderer>();
            }
            return renderers;
        }

        // What was read of a prefab names its meshes' parts by index. Nothing forgot it before 2026-12-04: when a reimport
        // put a part before the others (a tree's collision part), every part took the material of the one before it, the
        // impostors captured then drew a tree's wood alone or nothing, and those captures were cached as current. So a
        // prefab is read again after any reload of it or of a mesh it draws, and its impostor is captured again.
        static PrefabShapes()
        {
            Mesh.DrawPartsChanged += mesh =>
            {
                foreach (var prefab in s_renderers.Where(kv => kv.Value.Any(r => r.Mesh == mesh)).Select(kv => kv.Key).ToArray())
                {
                    Forget(prefab);
                    Impostors.Forget(prefab);
                }
            };
            MessageDispatcher.AddListener("AssetReloaded", msg =>
            {
                if (msg.Data is not Prefab prefab) return;
                Forget(prefab);
                Impostors.Forget(prefab);
            });
        }

        /// <summary>Forget what was read of a prefab (it was reimported).</summary>
        public static void Forget(Prefab prefab)
        {
            s_parts.Remove(prefab);
            s_wants.Remove(prefab);
            s_renderers.Remove(prefab);
            s_live.Remove(prefab);
            s_stateful.Remove(prefab);
        }

        // Live prefabs, with the first component that makes each one live; record prefabs map to null
        private static readonly Dictionary<Prefab, string?> s_live = new();

        // Record prefabs with a component that keeps state of its own (IRecordState)
        private static readonly HashSet<Prefab> s_stateful = new();

        /// <summary>A record prefab with state of its own (an <see cref="IRecordState"/> component anywhere in it): its
        /// records have ids, and what changed is kept in <see cref="WorldState"/> while their cells are away.</summary>
        public static bool IsStateful(Prefab prefab)
        {
            if (!s_live.ContainsKey(prefab)) Of(prefab);
            return s_stateful.Contains(prefab);
        }

        /// <summary>
        /// Why a prefab must be an entity wherever it is placed (the type of the first component that is neither drawn,
        /// solid, nor marked <see cref="CellRecordAttribute"/>), or null: it is kept as a record.
        /// </summary>
        public static string? LiveBecause(Prefab prefab)
        {
            if (!s_live.ContainsKey(prefab)) Of(prefab);
            return s_live.GetValueOrDefault(prefab);
        }

        /// <summary>A component a record stands for: drawn, solid or blocking the navmesh, marked as needing no copy far away,
        /// or keeping state of its own that waits in <see cref="WorldState"/> while its cell is away.</summary>
        internal static bool IsRecordComponent(Component c) =>
            c is Transform or MeshRenderer or Collider or NavMeshBlocker or IRecordState
            || c is RigidBody { IsStatic: true }
            || c.GetType().IsDefined(typeof(CellRecordAttribute), true);

        /// <summary>
        /// <see cref="IsRecordComponent"/> by type, for a component a process leaves out when it reads a prefab (a
        /// [ClientOnly] one on a dedicated server): whether a client, which has it, would still keep the prefab a record.
        /// A static body is told apart only on an instance; a body is never left out.
        /// </summary>
        internal static bool IsRecordType(Type t) =>
            typeof(Transform).IsAssignableFrom(t) || typeof(MeshRenderer).IsAssignableFrom(t) || typeof(Collider).IsAssignableFrom(t)
            || typeof(NavMeshBlocker).IsAssignableFrom(t) || typeof(IRecordState).IsAssignableFrom(t)
            || t.IsDefined(typeof(CellRecordAttribute), true);

        public static Part[] Of(Prefab prefab)
        {
            if (s_parts.TryGetValue(prefab, out var parts)) return parts;
            var list = new List<Part>();
            var renderers = new List<Renderer>();
            string? live = null;
            bool plant = false;
            Serialization.YAMLSerializer.TakeSkipped();
            var root = prefab.Instantiate();
            // A component left out in this process (a dedicated server skips [ClientOnly] lights, sounds, emitters) makes the
            // prefab live as it does on a client: a server and its clients then place it alike, and the PCG cache's readers,
            // which read live placements and records apart, find the same around them (else the server ran 29 of TestWorld's
            // generators again, and their output was not what the clients restored: the world fingerprints differed)
            var skipped = Serialization.YAMLSerializer.TakeSkipped();
            if (root != null)
            {
                if (skipped != null) live = skipped;
                // Live: anything a record does not stand for, anywhere in the prefab; stateful: a component that keeps state
                var stack = new Stack<Transform>();
                stack.Push(root.Transform);
                bool stateful = false;
                while (stack.Count > 0 && live == null)
                {
                    var t = stack.Pop();
                    foreach (var c in t.Entity.Components)
                    {
                        if (!IsRecordComponent(c)) { live = c.GetType().Name; break; }
                        stateful |= c is IRecordState;
                    }
                    for (int i = 0; i < t.Count; i++) stack.Push(t.GetChild(i));
                }
                if (stateful && live == null) s_stateful.Add(prefab);

                foreach (var r in root.GetComponentsInChildren<MeshRenderer>())
                {
                    var mesh = r.Mesh;
                    if (mesh == null || r.Entity == null) continue;
                    Material? MaterialOf(int slot) => r.Materials.FirstOrDefault(m => m.MaterialSlot == slot)?.Material ?? r.Material;

                    // Its place under the root, level by level; a body or blocker on its way up
                    var chain = new List<Matrix4x4>();
                    bool isStatic = true, bodyFound = false, blocks = false, solid = false;
                    for (var t = r.Transform; t != null; t = t.Parent)
                    {
                        var e = t.Entity;
                        // The nearest body up decides, as the bake's GetComponentInParents does; above the root there is
                        // only the cell's or the output's static body
                        if (!bodyFound && e?.GetComponent<RigidBody>() is { } body) { bodyFound = true; isStatic = body.IsStatic; }
                        if (e?.GetComponent<NavMeshBlocker>() is { Enabled: true }) blocks = true;
                        if (e?.GetComponent<Collider>() != null) solid = true;
                        if (t == root.Transform) break;
                        chain.Add(LocalMatrix(t));
                    }
                    var renderer = new Renderer { Mesh = mesh, Chain = chain.ToArray(), Enabled = r.Enabled, Static = isStatic, Blocks = blocks,
                                                  Plant = !solid && DrawsFoliage(r) };
                    var toRoot = renderer.WorldOf(Matrix4x4.Identity);

                    var chains = new List<(int, Material)>();
                    foreach (int head in mesh.DrawPartIndices)
                    {
                        if (head >= mesh.MeshParts.Count) continue;
                        var material = MaterialOf(mesh.MeshParts[head].MaterialSlot);
                        if (material != null) chains.Add((head, material));
                    }
                    renderer.ToRoot = toRoot;
                    renderer.Chains = chains.ToArray();
                    renderers.Add(renderer);

                    // Its coarsest LOD: where it starts, and what it is made of (the parts outside the chain draw at every
                    // distance, so they count as well)
                    var meshBox = mesh.BoundingBox;
                    float radius = Vector3.Distance(meshBox.Max, (meshBox.Min + meshBox.Max) * 0.5f) * MaxAxisScale(toRoot);
                    // A bush: a plant with a LOD chain, large enough to be worth an impostor
                    if (r.Enabled && mesh.LODs.Count > 1 && radius >= MinPlantRadius)
                        foreach (int pi in mesh.LODs[0].MeshPartIndices)
                            if (pi >= 0 && pi < mesh.MeshParts.Count && mesh.MeshParts[pi].Enabled && IsFoliage(MaterialOf(mesh.MeshParts[pi].MaterialSlot)))
                                plant = true;
                    IEnumerable<int> coarseParts;
                    if (mesh.LODs.Count > 1)
                    {
                        var coarsest = mesh.LODs[^1];
                        if (coarsest.ScreenSize > 0f && coarsest.ScreenSize < float.MaxValue)
                            renderer.CoarseTerm = radius * mesh.LODBias / coarsest.ScreenSize;
                        coarseParts = coarsest.MeshPartIndices.Concat(mesh.NonLodPartIndices ?? Array.Empty<int>());
                    }
                    else coarseParts = Enumerable.Range(0, mesh.MeshParts.Count);
                    foreach (int pi in coarseParts)
                    {
                        if (pi < 0 || pi >= mesh.MeshParts.Count || !mesh.MeshParts[pi].Enabled) continue;
                        var kind = KindOf(MaterialOf(mesh.MeshParts[pi].MaterialSlot));
                        if (kind == Kind.Card) renderer.CoarseCards = true;
                        else if (kind == Kind.Shell) renderer.CoarseShells = true;
                        else renderer.CoarseOther = true;
                    }

                    var last = mesh.LODs.Count > 0 ? mesh.LODs[^1].MeshPartIndices : Enumerable.Range(0, mesh.MeshParts.Count).ToArray();
                    foreach (int pi in last)
                    {
                        var part = mesh.MeshParts[pi];
                        var material = MaterialOf(part.MaterialSlot);
                        var kind = KindOf(material);
                        if (kind == Kind.Skip) continue;
                        var sphere = part.BoundingSphere;
                        list.Add(new Part
                        {
                            Material = material, Kind = kind,
                            Centre = Vector3.Transform(new Vector3(sphere.X, sphere.Y, sphere.Z), toRoot),
                            Mesh = mesh, PartIndex = pi, ToRoot = toRoot,
                        });
                    }
                }
                root.Destroy();
            }
            parts = list.ToArray();
            if (parts.Length > 0 || plant) s_wants.Add(prefab);
            s_parts[prefab] = parts;
            s_renderers[prefab] = renderers.ToArray();
            s_live[prefab] = root == null ? "nothing (the prefab made no entity)" : live;
            return parts;
        }
    }
}
