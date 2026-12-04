using System.Collections.Generic;
using System.Numerics;
using Vortice.Mathematics;
using Freefall.Animation;

namespace Freefall.Graphics
{
    /// <summary>
    /// CPU-only parsed mesh data from Assimp. No GPU resources.
    /// Created on background threads, consumed on main thread to create Mesh.
    /// </summary>
    public class MeshData
    {
        public Vector3[] Positions;
        public Vector3[] Normals;
        public Vector4[] Tangents;  // XYZ = tangent direction, W = bitangent sign (±1)
        public Vector3[]? PushNormals;  // Mesh.ComputePushNormals, made at import (MeshPacker v8); null = made with the Mesh
        public Vector2[] UVs;
        public uint[] Indices;
        public List<MeshPart> Parts = new List<MeshPart>();
        public BoundingBox BoundingBox;

        // Skeleton
        public Bone[] Bones;
        public BoneWeight[] BoneWeights;

        // LOD grouping (populated by ModelImporter when sub-meshes have LOD naming)
        public List<MeshLOD> LODs = new List<MeshLOD>();

        /// <summary>
        /// Material name per MaterialSlot. Populated from FBX material assignments.
        /// Used at asset creation time to resolve DefaultMaterials for MeshRenderer auto-init.
        /// Index = MaterialSlot, Value = material name from FBX.
        /// </summary>
        public string[] MaterialNames;

        /// <summary>
        /// Baked wind (MeshPacker v9; null = none): per vertex, xyz the point in mesh space it hangs from and turns about
        /// (a leaf card's stem; the wood's vertices their own position, so they only ride their branch), w a whole number
        /// held exactly (under 2^24, so never a NaN's bits on its way through): the vertex's branch in
        /// <see cref="WindBranches"/> (bits 0-11, <see cref="WindBranch.None"/> = the trunk) and the direction of a card's
        /// length, octahedral at 6 bits a side (bits 12-17 and 18-23). Written by the tree builders (ModelImporter
        /// "Baked wind"), read by tree_wind.hlsli.
        /// </summary>
        public Vector4[]? Wind;

        /// <summary>The branches the vertices of <see cref="Wind"/> ride, each turning about its own base and riding its parent.</summary>
        public WindBranch[]? WindBranches;
    }

    /// <summary>
    /// A branch of a tree's baked wind (tree_wind.hlsli WindBranch, 32 bytes): where it leaves its parent, how thick it is
    /// there, the chord from there to its end (direction and length), and the branch it grows from (or None: the trunk).
    /// The shader works out from the thickness and length how fast it sways and how far it bends, as a beam would.
    /// </summary>
    [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
    public struct WindBranch
    {
        /// <summary>No branch: a vertex on the trunk, a branch growing from the trunk. Also the most a mesh can have.</summary>
        public const uint None = 0xFFF;

        public Vector3 Pivot;
        public float Radius;
        public Vector3 Reach;
        public uint Parent;
    }
}
