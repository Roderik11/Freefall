using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Numerics;
using System.Runtime.InteropServices;
using Freefall.Components;
using Freefall.Graphics;

namespace Freefall.World
{
    /// <summary>
    /// What is drawn as an entity and is no record of the world cells (placed by hand, or by a generator without Cells),
    /// of a mesh an impostor stands in for. Such a mesh's draws stop where its impostor takes over
    /// (<see cref="Mesh.ImpostorTerm"/>: every <see cref="MeshRenderer"/>'s draws have a tree of the far forest to hand
    /// over to, DrawBucket.ImpostorCutBit), so each of these renderers gets a tree of the far forest too, with an
    /// impostor of its mesh as it draws it (<see cref="Impostors.OfMesh"/>): a tree, a rock or a bush placed by hand
    /// hands over as its neighbours from a generator do. A mesh nothing holds an impostor of is left alone: it keeps
    /// its whole LOD chain.
    ///
    /// <para>A renderer says when its draws are registered and when they go (<see cref="Drawn"/>, <see cref="Gone"/>) and
    /// when it moved (<see cref="Moved"/>); a mesh says when an impostor first holds it (<see cref="MeshHeld"/>). Those
    /// only note it. Once a frame (<see cref="Update"/>, from <see cref="WorldCellSystem"/>) the renderers that came and
    /// are still there get their impostors, and the block of far forest trees is made again if any came, went or moved.
    /// So a copy that lives within one call (the one <see cref="PrefabShapes"/> reads a prefab from) captures nothing,
    /// and a near cell's copy is known as one by then whatever the order it was made and parented in: those are left
    /// out, their records have trees of their own (or, of a kind without an impostor, keep their whole chain:
    /// PersistentRenderer.NoImpostorCut).</para>
    ///
    /// Main thread, but for <see cref="Moved"/>, which only sets a flag.
    /// </summary>
    internal static class LooseTrees
    {
        private static readonly Dictionary<MeshRenderer, Impostor> s_trees = new();
        private static readonly HashSet<MeshRenderer> s_came = new();   // to look at: registered, or their mesh came to be held, since the last update
        private static readonly Dictionary<Mesh, HashSet<MeshRenderer>> s_drawn = new();   // every renderer with draws, by its mesh
        private static readonly Dictionary<MeshRenderer, Mesh> s_meshOf = new();           // the mesh each was noted under
        private static readonly List<MeshRenderer> s_scratch = new();
        private static readonly object s_owner = new();   // what the far forest knows the block by
        private static volatile bool s_dirty;
        private static bool s_inForest;

        // New captures in one update stop after this long; the rest wait for the next frame (a cached one takes about 4 ms,
        // a fresh one 30 to 140)
        private const double CaptureBudgetMs = 30.0;

        /// <summary>Trees it holds, and renderers it has yet to look at.</summary>
        public static int Count => s_trees.Count + s_came.Count;

        /// <summary>Trees it holds.</summary>
        public static int Trees => s_trees.Count;

        /// <summary>The renderer registered its draws.</summary>
        public static void Drawn(MeshRenderer renderer)
        {
            if (!Engine.IsClient) return;   // a server has no far forest: nothing to note for it
            var mesh = renderer.Mesh;
            Forget(renderer);
            if (mesh == null) return;
            if (!s_drawn.TryGetValue(mesh, out var set)) s_drawn[mesh] = set = new HashSet<MeshRenderer>();
            set.Add(renderer);
            s_meshOf[renderer] = mesh;
            if (!mesh.ImpostorStandsIn) return;   // nothing stands in for its mesh: looked at when something does
            s_came.Add(renderer);
            s_dirty = true;
        }

        /// <summary>Its draws went (disabled, destroyed, parked, about to be registered again).</summary>
        public static void Gone(MeshRenderer renderer) => Forget(renderer);

        // Out of every list; its tree goes with the next update
        private static void Forget(MeshRenderer renderer)
        {
            if (s_meshOf.Remove(renderer, out var mesh) && s_drawn.TryGetValue(mesh, out var set))
            {
                set.Remove(renderer);
                if (set.Count == 0) s_drawn.Remove(mesh);
            }
            bool had = s_came.Remove(renderer);
            if (s_trees.Remove(renderer))
            {
                renderer.Loose = false;
                had = true;
            }
            if (had) s_dirty = true;
        }

        /// <summary>An impostor holds the mesh from now on (the far forest draws with one captured from it): the
        /// renderers that draw it as entities are looked at.</summary>
        public static void MeshHeld(Mesh mesh)
        {
            if (!s_drawn.TryGetValue(mesh, out var set)) return;
            foreach (var renderer in set)
                if (!s_trees.ContainsKey(renderer)) s_came.Add(renderer);
            s_dirty = true;
        }

        /// <summary>One of them moved.</summary>
        public static void Moved() => s_dirty = true;

        /// <summary>The far forest's trees for them, made again if any came, went or moved. Once a frame.</summary>
        public static void Update()
        {
            if (!s_dirty) return;
            s_dirty = false;

            // Those that came: an impostor each, within the budget
            if (s_came.Count > 0)
            {
                long start = Stopwatch.GetTimestamp();
                s_scratch.Clear();
                s_scratch.AddRange(s_came);
                foreach (var renderer in s_scratch)
                {
                    if (Stopwatch.GetElapsedTime(start).TotalMilliseconds > CaptureBudgetMs)
                    {
                        s_dirty = true;   // the rest next frame
                        break;
                    }
                    s_came.Remove(renderer);
                    var mesh = renderer.Mesh;
                    if (mesh == null || renderer.Entity == null || !mesh.ImpostorStandsIn) continue;
                    if (renderer.NoImpostorCut || WorldCells.IsCellCopy(renderer.Entity)) continue;
                    var impostor = Impostors.OfMesh(mesh, renderer.GetMaterial);
                    if (impostor == null) continue;
                    s_trees[renderer] = impostor;
                    renderer.Loose = true;
                }
                s_scratch.Clear();
            }

            if (s_trees.Count == 0)
            {
                if (s_inForest) WorldCells.Forest.Remove(s_owner);
                s_inForest = false;
                return;
            }

            var kinds = new List<FarForest.Kind>();
            var kindOf = new Dictionary<Impostor, int>();
            var trees = new List<FarForest.Tree>(s_trees.Count);
            foreach (var (renderer, impostor) in s_trees)
            {
                var transform = renderer.Transform;
                if (transform == null || impostor.Gone) continue;
                if (!kindOf.TryGetValue(impostor, out int kind))
                {
                    kind = kinds.Count;
                    kindOf[impostor] = kind;
                    kinds.Add(FarForest.Kind.Of(impostor, ring: false));   // by its own distance alone: an entity's mesh is drawn at any
                }
                trees.Add(FarForest.Tree.Of(transform.WorldMatrix, impostor, kind));
            }
            if (trees.Count == 0)
            {
                if (s_inForest) WorldCells.Forest.Remove(s_owner);
                s_inForest = false;
                return;
            }
            WorldCells.Forest.Set(s_owner, kinds, CollectionsMarshal.AsSpan(trees));
            s_inForest = true;
        }
    }
}
