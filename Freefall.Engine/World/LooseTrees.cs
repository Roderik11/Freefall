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
    /// Trees that are no records of the world cells: placed by hand, or by a generator without Cells. A tree's last LOD
    /// is its cards, and an impostor stands in for them wherever a record of the same mesh is drawn (the cards draw
    /// nothing then, <see cref="Mesh.ImpostorStandsIn"/>), so a tree that is only an entity would end at its last mesh
    /// LOD. Each <see cref="MeshRenderer"/> whose mesh ends in cards therefore gets a tree of the far forest too, with an
    /// impostor of its mesh as it draws it (<see cref="Impostors.OfMesh"/>), in place of that last LOD.
    ///
    /// <para>A renderer says when its draws are registered and when they go (<see cref="Drawn"/>, <see cref="Gone"/>) and
    /// when it moved (<see cref="Moved"/>); those only note it. Once a frame (<see cref="Update"/>, from
    /// <see cref="WorldCellSystem"/>) the renderers that came and are still there get their impostors, and the block of
    /// far forest trees is made again if any came, went or moved. So a copy that lives within one call (the one
    /// <see cref="PrefabShapes"/> reads a prefab from) captures nothing, and a near cell's copy is known as one by then
    /// whatever the order it was made and parented in: those are left out, their records have trees of their own.</para>
    ///
    /// Main thread, but for <see cref="Moved"/>, which only sets a flag.
    /// </summary>
    internal static class LooseTrees
    {
        private static readonly Dictionary<MeshRenderer, Impostor> s_trees = new();
        private static readonly HashSet<MeshRenderer> s_came = new();   // registered since the last update, not looked at yet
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
            var mesh = renderer.Mesh;
            if (mesh == null || mesh.LODs.Count < 2)
            {
                Gone(renderer);
                return;
            }
            // Its draws were made again (another mesh or material): looked at afresh
            if (s_trees.Remove(renderer)) renderer.Loose = false;
            s_came.Add(renderer);
            s_dirty = true;
        }

        /// <summary>Its draws went (disabled, destroyed, parked, about to be registered again).</summary>
        public static void Gone(MeshRenderer renderer)
        {
            bool had = s_came.Remove(renderer);
            if (s_trees.Remove(renderer))
            {
                renderer.Loose = false;
                had = true;
            }
            if (had) s_dirty = true;
        }

        /// <summary>One of them moved.</summary>
        public static void Moved() => s_dirty = true;

        // Its coarsest LOD has a part in the crossmesh effect
        private static bool EndsInCards(MeshRenderer renderer, Mesh mesh)
        {
            var coarsest = mesh.LODs[^1];
            if (coarsest.ScreenSize <= 0f || coarsest.ScreenSize >= float.MaxValue) return false;
            foreach (int part in coarsest.MeshPartIndices)
            {
                if (part < 0 || part >= mesh.MeshParts.Count) continue;
                var effect = renderer.GetMaterial(mesh.MeshParts[part].MaterialSlot)?.Effect?.Name;
                if (effect != null && effect.Contains("crossmesh", StringComparison.OrdinalIgnoreCase)) return true;
            }
            return false;
        }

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
                    if (mesh == null || renderer.Entity == null || mesh.LODs.Count < 2) continue;
                    if (!EndsInCards(renderer, mesh) || WorldCells.IsCellCopy(renderer.Entity)) continue;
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
                    kinds.Add(FarForest.Kind.Of(impostor, 0, ring: false));   // in place of the mesh's last LOD, wherever it is
                }
                var m = transform.WorldMatrix;
                trees.Add(new FarForest.Tree
                {
                    Position = m.Translation,
                    Yaw = MathF.Atan2(-m.M13, m.M11),
                    ScaleAcross = new Vector3(m.M11, m.M12, m.M13).Length(),
                    ScaleUp = new Vector3(m.M21, m.M22, m.M23).Length(),
                    Kind = kind,
                    Turn = Quaternion.Identity,
                });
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
