using System;
using System.Collections.Generic;
using System.Numerics;
using Assimp;
using Freefall.Graphics;

namespace Freefall.Assets.Importers
{
    public partial class ModelImporter
    {
        /// <summary>
        /// The custom property a node sets (an integer, 1) to say its meshes carry baked wind in UV channels 1-7
        /// (<see cref="WindReader"/>). The tree builders set it on every LOD object (Tools/BlenderKits build_tree.py);
        /// Blender's FBX export writes it as a user property, which Assimp puts in the node's metadata.
        /// </summary>
        public const string WindProperty = "FreefallWind";

        /// <summary>The meshes of every node that declares <see cref="WindProperty"/> (or under one that does).</summary>
        private static void CollectWindMeshes(Assimp.Node node, bool declared, HashSet<int> meshes)
        {
            if (node.Metadata != null && node.Metadata.TryGetValue(WindProperty, out var entry)
                && Convert.ToDouble(entry.Data) > 0)
                declared = true;
            if (declared && node.HasMeshes)
                foreach (var m in node.MeshIndices)
                    meshes.Add(m);
            if (node.HasChildren)
                foreach (var child in node.Children)
                    CollectWindMeshes(child, declared, meshes);
        }

        /// <summary>
        /// Baked wind as the tree builders write it: a mesh whose node declares <see cref="WindProperty"/> carries, in
        /// the file's own frame and metres, per vertex
        ///   UV1 (stem.x, stem.y)   UV2 (stem.z, branch)   UV3 (pivot.x, pivot.y)   UV4 (pivot.z, radius)
        ///   UV5 (reach.x, reach.y) UV6 (reach.z, parent)  UV7 (the card's length, octahedral)
        /// The stem is the point the vertex turns about (a card's base; on the wood the vertex itself). Branch and parent
        /// are the file's ids of the branch the vertex rides and of the one that branch grows from (-1: none, the trunk);
        /// pivot, radius and reach are that branch's own and the same on all its vertices (its base, its thickness there,
        /// the chord to its end). The ids are gathered into a table per mesh (<see cref="MeshData.WindBranches"/>), each
        /// vertex keeping its stem, its branch's index and its card's direction (<see cref="MeshData.Wind"/>).
        /// Vectors are turned into the engine's frame exactly as the positions are (LeftHanded's mirror, the importer's
        /// own turn, the scale), so a wood vertex's stem lands on the vertex: <see cref="Build"/> counts them as a check.
        /// </summary>
        private sealed class WindReader
        {
            private readonly float _scale;
            private readonly bool _leftHanded, _flipV;
            private readonly List<Vector3> _stem = new();
            private readonly List<int> _branch = new();
            private readonly List<Vector3> _along = new();
            private readonly Dictionary<int, (Vector3 Pivot, float Radius, Vector3 Reach, int Parent)> _branches = new();

            public WindReader(float scale, bool leftHanded, bool flipV)
            {
                _scale = scale;
                _leftHanded = leftHanded;
                _flipV = flipV;
            }

            /// <summary>Vertex i of a mesh that carries the wind.</summary>
            public void Read(Assimp.Mesh mesh, int i, Vector3 position)
            {
                var ch = mesh.TextureCoordinateChannels;
                if (mesh.TextureCoordinateChannelCount < 8 || ch[7].Count <= i)
                {
                    None(position);
                    return;
                }

                Vector3D c1 = ch[1][i], c2 = ch[2][i], c3 = ch[3][i], c4 = ch[4][i], c5 = ch[5][i], c6 = ch[6][i], c7 = ch[7][i];
                _stem.Add(Turn(c1.X, V(c1), c2.X));
                int branch = (int)MathF.Round(V(c2));
                _branch.Add(branch);
                if (branch >= 0 && !_branches.ContainsKey(branch))
                    _branches[branch] = (Turn(c3.X, V(c3), c4.X), V(c4) * _scale, Turn(c5.X, V(c5), c6.X), (int)MathF.Round(V(c6)));
                var along = OctDecode(c7.X, V(c7));
                _along.Add(along == Vector3.Zero ? along : Vector3.Normalize(Turn(along.X, along.Y, along.Z)));
            }

            /// <summary>A vertex of a mesh without wind (a far card in the same file): it turns about nothing.</summary>
            public void None(Vector3 position)
            {
                _stem.Add(position);
                _branch.Add(-1);
                _along.Add(Vector3.Zero);
            }

            // A channel's second number (FlipUVs turns every channel's v over)
            private float V(Vector3D c) => _flipV ? 1f - c.Y : c.Y;

            // A position or a vector from the file's frame into the engine's, as ExtractMeshDataPerNode turns positions
            private Vector3 Turn(float x, float y, float z)
            {
                if (_leftHanded) z = -z;                  // Assimp's MakeLeftHanded
                return new Vector3(-x, y, -z) * _scale;   // the importer's own turn; Assimp's GlobalScale
            }

            private static Vector3 OctDecode(float x, float y)
            {
                var v = new Vector3(x, y, 1f - MathF.Abs(x) - MathF.Abs(y));
                if (v.Z < 0f)
                {
                    float ox = v.X;
                    v.X = (1f - MathF.Abs(v.Y)) * (ox >= 0f ? 1f : -1f);
                    v.Y = (1f - MathF.Abs(ox)) * (v.Y >= 0f ? 1f : -1f);
                }
                return v.LengthSquared() < 1e-8f ? Vector3.Zero : Vector3.Normalize(v);
            }

            // A unit direction at 6 bits a side (tree_wind.hlsli WindOctDecode)
            private static uint Oct6(Vector3 d)
            {
                float sum = MathF.Abs(d.X) + MathF.Abs(d.Y) + MathF.Abs(d.Z);
                if (sum < 1e-6f) return 32u | (32u << 6);
                float x = d.X / sum, y = d.Y / sum;
                if (d.Z < 0f)
                    (x, y) = ((1f - MathF.Abs(y)) * (x >= 0f ? 1f : -1f), (1f - MathF.Abs(x)) * (y >= 0f ? 1f : -1f));
                uint u = (uint)Math.Clamp((int)MathF.Round((x * 0.5f + 0.5f) * 63f), 0, 63);
                uint v = (uint)Math.Clamp((int)MathF.Round((y * 0.5f + 0.5f) * 63f), 0, 63);
                return u | (v << 6);
            }

            /// <summary>
            /// A mesh's wind: its vertices (indices into what was read, in the mesh's order) with the branches they ride
            /// and those branches' ancestors. Null when none of its vertices rides a branch.
            /// </summary>
            public (Vector4[]? Wind, WindBranch[]? Branches) Build(List<int> vertices, Vector3[] positions, string mesh, string file)
            {
                var used = new SortedSet<int>();
                foreach (var vi in vertices)
                {
                    int b = _branch[vi];
                    while (b >= 0 && _branches.TryGetValue(b, out var row) && used.Add(b))
                        b = row.Parent;
                }
                if (used.Count == 0)
                    return (null, null);
                if (used.Count >= WindBranch.None)
                {
                    Debug.LogWarning("ModelImporter", $"'{file}' {mesh}: {used.Count} wind branches, at most {WindBranch.None - 1}: no baked wind");
                    return (null, null);
                }

                var index = new Dictionary<int, uint>();
                foreach (var id in used)
                    index[id] = (uint)index.Count;
                var branches = new WindBranch[used.Count];
                foreach (var id in used)
                {
                    var row = _branches[id];
                    branches[index[id]] = new WindBranch
                    {
                        Pivot = row.Pivot,
                        Radius = row.Radius,
                        Reach = row.Reach,
                        Parent = row.Parent >= 0 && index.TryGetValue(row.Parent, out var p) ? p : WindBranch.None,
                    };
                }

                var wind = new Vector4[vertices.Count];
                int onWood = 0, cards = 0;
                float farthest = 0f;
                for (int k = 0; k < vertices.Count; k++)
                {
                    int vi = vertices[k];
                    uint b = _branch[vi] >= 0 && index.TryGetValue(_branch[vi], out var ix) ? ix : WindBranch.None;
                    uint packed = b | (Oct6(_along[vi]) << 12);              // under 2^24: exact as a float
                    wind[k] = new Vector4(_stem[vi], packed);
                    float d2 = Vector3.DistanceSquared(_stem[vi], positions[k]);
                    if (d2 < 1e-6f) onWood++;
                    else { cards++; farthest = MathF.Max(farthest, d2); }
                }

                // The wood's stems are its own vertices: none on them means the vectors came through in another frame
                // or scale than the positions, and every card would turn about the wrong point
                if (onWood == 0)
                    Debug.LogWarning("ModelImporter", $"'{file}' {mesh}: no baked wind stem lies on its vertex: the wind's frame or scale is not the positions'");
                Debug.LogAlways($"[ModelImporter] '{file}' {mesh}: baked wind, {branches.Length} branches, " +
                                $"{onWood} vertices on the wood, {cards} on cards (stems up to {MathF.Sqrt(farthest):0.0} m away)");
                return (wind, branches);
            }
        }
    }
}
