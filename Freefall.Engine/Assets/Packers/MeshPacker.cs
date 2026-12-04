using System.IO;
using System.Numerics;
using Freefall.Assets;
using Freefall.Animation;
using Vortice.Mathematics;

namespace Freefall.Graphics
{
    /// <summary>
    /// Binary packer for MeshData (CPU-only mesh representation).
    /// Stores positions, normals, UVs, indices, mesh parts, bounding box,
    /// bones, and bone weights. Uses length-prefixed arrays.
    /// 
    /// This packs MeshData (not Mesh) because Mesh has GPU resources.
    /// At load time, the caller creates GPU buffers from the unpacked MeshData.
    /// </summary>
    [AssetPacker(".mesh")]
    public class MeshPacker : AssetPacker<MeshData>
    {
        public override int Version => 10;

        public override void Pack(BinaryWriter w, MeshData data)
        {
            // Vertex arrays
            w.WriteArray(data.Positions);
            w.WriteArray(data.Normals);
            w.WriteArray(data.UVs);
            w.WriteArray(data.Tangents);
            // The screen-space displacement's push normals (v8+), made here so a scene load does not weld every mesh
            w.WriteArray(Mesh.PushNormalsOf(data) ?? Mesh.ComputePushNormals(data.Positions, data.Normals, data.Indices));

            // Indices
            w.WriteArray(data.Indices);

            // Bounding box
            w.Write(data.BoundingBox.Min);
            w.Write(data.BoundingBox.Max);

            // Mesh parts
            w.Write(data.Parts?.Count ?? 0);
            if (data.Parts != null)
            {
                foreach (var part in data.Parts)
                {
                    w.Write(part.Name ?? string.Empty);
                    w.Write(part.Enabled);
                    w.Write(part.BaseVertex);
                    w.Write(part.BaseIndex);
                    w.Write(part.NumIndices);
                    w.Write(part.MaterialSlot);
                    w.Write(part.BoundingBox.Min);
                    w.Write(part.BoundingBox.Max);
                    w.Write(part.BoundingSphere);
                    w.Write(part.Collision);                    // v10+
                }
            }

            // Skeleton
            bool hasBones = data.Bones != null && data.Bones.Length > 0;
            w.Write(hasBones);
            if (hasBones)
            {
                w.Write(data.Bones.Length);
                foreach (var bone in data.Bones)
                    bone.Write(w);

                // Bone weights (same count as vertices)
                w.Write(data.BoneWeights?.Length ?? 0);
                if (data.BoneWeights != null)
                {
                    foreach (var bw in data.BoneWeights)
                    {
                        w.Write(bw.BoneIDs);
                        w.Write(bw.Weights);
                    }
                }
            }

            // LODs (v2+)
            w.Write(data.LODs?.Count ?? 0);
            if (data.LODs != null)
            {
                foreach (var lod in data.LODs)
                {
                    var indices = lod.MeshPartIndices ?? System.Array.Empty<int>();
                    w.Write(indices.Length);
                    foreach (var idx in indices)
                        w.Write(idx);
                }
            }

            // MaterialNames (v6+)
            w.Write(data.MaterialNames?.Length ?? 0);
            if (data.MaterialNames != null)
            {
                foreach (var name in data.MaterialNames)
                    w.Write(name ?? string.Empty);
            }

            // Baked wind (v9+): per vertex, then the branches
            w.WriteArray(data.Wind);
            w.Write(data.WindBranches?.Length ?? 0);
            if (data.WindBranches != null)
            {
                foreach (var b in data.WindBranches)
                {
                    w.Write(b.Pivot);
                    w.Write(b.Radius);
                    w.Write(b.Reach);
                    w.Write(b.Parent);
                }
            }
        }

        public override MeshData Unpack(BinaryReader r, int version)
        {
            var data = new MeshData();

            // Vertex arrays
            data.Positions = r.ReadVector3Array();
            data.Normals = r.ReadVector3Array();
            data.UVs = r.ReadVector2Array();
            
            // Tangents (v7+)
            if (version >= 7)
                data.Tangents = r.ReadVector4Array();
            else
                data.Tangents = null;

            // Push normals (v8+; older packs make them with the Mesh)
            if (version >= 8)
            {
                var push = r.ReadVector3Array();
                data.PushNormals = push.Length > 0 ? push : null;
            }

            // Indices
            data.Indices = r.ReadUInt32Array();

            // Bounding box
            data.BoundingBox = new BoundingBox(r.ReadVector3(), r.ReadVector3());

            // Mesh parts
            int partCount = r.ReadInt32();
            for (int i = 0; i < partCount; i++)
            {
                var part = new MeshPart
                {
                    Name = r.ReadString(),
                    Enabled = version >= 3 ? r.ReadBoolean() : true,
                    BaseVertex = r.ReadInt32(),
                    BaseIndex = r.ReadInt32(),
                    NumIndices = r.ReadInt32(),
                    MaterialSlot = version >= 5 ? r.ReadInt32() : 0,
                    BoundingBox = new BoundingBox(r.ReadVector3(), r.ReadVector3()),
                    BoundingSphere = r.ReadVector4()
                };
                if (version >= 10)
                    part.Collision = r.ReadBoolean();   // a collision part: the physics cook takes those alone
                data.Parts.Add(part);
            }

            // Skeleton
            bool hasBones = r.ReadBoolean();
            if (hasBones)
            {
                int boneCount = r.ReadInt32();
                data.Bones = new Bone[boneCount];
                for (int i = 0; i < boneCount; i++)
                {
                    data.Bones[i] = new Bone();
                    data.Bones[i].Read(r);
                }

                int weightCount = r.ReadInt32();
                if (weightCount > 0)
                {
                    data.BoneWeights = new BoneWeight[weightCount];
                    for (int i = 0; i < weightCount; i++)
                    {
                        data.BoneWeights[i] = new BoneWeight
                        {
                            BoneIDs = r.ReadVector4(),
                            Weights = r.ReadVector4()
                        };
                    }
                }
            }

            // LODs (v2+)
            if (version >= 2)
            {
                int lodCount = r.ReadInt32();
                for (int i = 0; i < lodCount; i++)
                {
                    int indexCount = r.ReadInt32();
                    var partIndices = new int[indexCount];
                    for (int j = 0; j < indexCount; j++)
                        partIndices[j] = r.ReadInt32();

                    // Skip v4 MaterialSlots (removed in v5)
                    if (version == 4)
                    {
                        int slotCount = r.ReadInt32();
                        for (int j = 0; j < slotCount; j++) r.ReadInt32();
                    }
                    data.LODs.Add(new MeshLOD { MeshPartIndices = partIndices });
                }
            }

            // MaterialNames (v6+)
            if (version >= 6)
            {
                int matCount = r.ReadInt32();
                if (matCount > 0)
                {
                    data.MaterialNames = new string[matCount];
                    for (int i = 0; i < matCount; i++)
                        data.MaterialNames[i] = r.ReadString();
                }
            }

            // Baked wind (v9+)
            if (version >= 9)
            {
                var wind = r.ReadVector4Array();
                data.Wind = wind.Length > 0 ? wind : null;
                int branchCount = r.ReadInt32();
                if (branchCount > 0)
                {
                    data.WindBranches = new WindBranch[branchCount];
                    for (int i = 0; i < branchCount; i++)
                    {
                        data.WindBranches[i] = new WindBranch
                        {
                            Pivot = r.ReadVector3(),
                            Radius = r.ReadSingle(),
                            Reach = r.ReadVector3(),
                            Parent = r.ReadUInt32(),
                        };
                    }
                }
            }

            return data;
        }
    }
}
