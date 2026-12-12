using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.InteropServices;
using Freefall.Base;
using Freefall.Components;
using Freefall.Graphics;

namespace Freefall.Navigation
{
    /// <summary>
    /// Deterministic 64-bit hashing for bake inputs. The hashes are stored with the baked tiles,
    /// so System.HashCode (seeded per process) cannot be used.
    /// </summary>
    internal static class NavHash
    {
        public static ulong Mix(ulong h, ulong v)
        {
            ulong x = h * 0x9E3779B97F4A7C15UL + v;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9UL;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBUL;
            return x ^ (x >> 31);
        }

        public static ulong Mix(ulong h, float v) => Mix(h, BitConverter.SingleToUInt32Bits(v));

        public static ulong Mix(ulong h, Vector3 v) => Mix(Mix(Mix(h, v.X), v.Y), v.Z);

        public static ulong Bytes(ulong h, ReadOnlySpan<byte> data)
        {
            var words = MemoryMarshal.Cast<byte, ulong>(data);
            foreach (ulong word in words)
                h = Mix(h, word);

            ulong tail = 0;
            for (int i = words.Length * sizeof(ulong); i < data.Length; i++)
                tail = (tail << 8) | data[i];

            return Mix(Mix(h, tail), (ulong)data.Length);
        }
    }

    /// <summary>A terrain's height data as the bake sees it.</summary>
    internal sealed class TerrainSource
    {
        /// <summary>The terrain's heights and holes as they were when the bake took them (a store is never changed).</summary>
        public readonly Freefall.Assets.TerrainPages Pages;
        public readonly Vector3 Position;
        public readonly Vector2 Size;
        public readonly float MaxHeight;
        public readonly ulong Hash;

        private readonly int _dimX;
        private readonly int _dimZ;

        /// <summary>A hole stamp cuts the terrain somewhere.</summary>
        public bool HasHoles => Pages.HasHoles;

        public TerrainSource(Freefall.Assets.TerrainPages pages, Vector3 position, Vector2 size, float maxHeight)
        {
            Pages = pages;
            Position = position;
            Size = size;
            MaxHeight = maxHeight;
            _dimX = pages.Resolution - 1;
            _dimZ = pages.Resolution - 1;

            // 2: samples at texel centres (SampleHeight, 2026-10-24); 3: one sample on every vertex (2026-11-07); a terrain
            // hashed another way is baked again
            ulong h = NavHash.Mix(NavHash.Mix(3, position), maxHeight);
            Hash = NavHash.Mix(NavHash.Mix(h, size.X), size.Y);
        }

        /// <summary>True where a HoleStamp opens the terrain (terrain-local position): no navmesh there.</summary>
        public bool IsHole(float localX, float localZ) => Pages.IsHole(Size, localX, localZ);

        /// <summary>
        /// World height at a terrain-local position, as the terrain is drawn and collided with: bilinear over the
        /// samples, sample i at i · size / (N − 1), one on every vertex (TerrainRenderer.GetHeight, TerrainCollider), so
        /// the navmesh lies where characters actually stand. Clamped at the edges.
        /// </summary>
        public float SampleHeight(float localX, float localZ)
        {
            float fx = Math.Clamp(localX / Size.X * _dimX, 0, _dimX);
            float fz = Math.Clamp(localZ / Size.Y * _dimZ, 0, _dimZ);
            return Position.Y + Pages.Height01(fx, fz) * MaxHeight;
        }
    }

    /// <summary>
    /// The triangles of one mesh that take part in the bake (highest LOD only), cut into spatially
    /// compact chunks. Shared by every instance of the mesh, so a tile only has to transform the
    /// chunks of an instance that actually reach into it.
    /// </summary>
    internal sealed class MeshGeometry
    {
        public const int ChunkTriangles = 256;

        public struct Chunk
        {
            public int VertexStart, VertexCount;
            public int IndexStart, IndexCount;
            public Vector3 Center, Extents;
        }

        /// <summary>Chunk-local vertices, chunk after chunk.</summary>
        public Vector3[] Positions = [];

        /// <summary>Triangle indices, relative to the owning chunk's VertexStart.</summary>
        public int[] Indices = [];

        public Chunk[] Chunks = [];
        public Vector3 Center, Extents;
        public ulong Hash;

        private Vector3[]? _sourcePositions;
        private uint[]? _sourceIndices;
        private (int baseVertex, int start, int count)[]? _ranges;

        /// <summary>Capture what to bake from a mesh. Main thread; the heavy part is Prepare().</summary>
        public static MeshGeometry? FromMesh(Mesh mesh)
        {
            var positions = mesh.Positions;
            var indices = mesh.CpuIndices;
            if (positions == null || indices == null || positions.Length == 0 || indices.Length < 3)
                return null;

            var parts = mesh.MeshParts;
            var ranges = new List<(int, int, int)>();

            void AddPart(int partIndex)
            {
                if (partIndex < 0 || partIndex >= parts.Count) return;
                var part = parts[partIndex];
                if (part.Enabled && part.NumIndices >= 3)
                    ranges.Add((part.BaseVertex, part.BaseIndex, part.NumIndices));
            }

            if (parts.Count == 0)
            {
                ranges.Add((0, 0, indices.Length));
            }
            else if (mesh.LODs.Count > 0)
            {
                // Only the highest-detail geometry: LOD0 plus parts outside the LOD chain
                if (mesh.LODs[0].MeshPartIndices != null)
                    foreach (int partIndex in mesh.LODs[0].MeshPartIndices) AddPart(partIndex);
                if (mesh.NonLodPartIndices != null)
                    foreach (int partIndex in mesh.NonLodPartIndices) AddPart(partIndex);
            }
            else
            {
                for (int partIndex = 0; partIndex < parts.Count; partIndex++) AddPart(partIndex);
            }

            if (ranges.Count == 0) return null;

            return new MeshGeometry
            {
                _sourcePositions = positions,
                _sourceIndices = indices,
                _ranges = ranges.ToArray(),
            };
        }

        /// <summary>Hash the source data and build the chunks. Any thread, once.</summary>
        public void Prepare()
        {
            var positions = _sourcePositions!;
            var indices = _sourceIndices!;
            var ranges = _ranges!;
            _sourcePositions = null;
            _sourceIndices = null;
            _ranges = null;

            // ── Hash + triangle list ──
            ulong hash = NavHash.Bytes(1, MemoryMarshal.AsBytes(positions.AsSpan()));
            int capacity = 0;
            foreach (var (_, start, count) in ranges)
                capacity += Math.Max(0, Math.Min(start + count, indices.Length) - start);

            var triangles = new int[capacity];
            int n = 0;
            foreach (var (baseVertex, start, count) in ranges)
            {
                int end = Math.Min(start + count, indices.Length);
                if (start < 0 || end - start < 3) continue;

                hash = NavHash.Mix(hash, (ulong)baseVertex);
                hash = NavHash.Bytes(hash, MemoryMarshal.AsBytes(indices.AsSpan(start, end - start)));

                for (int i = start; i + 2 < end; i += 3)
                {
                    long a = baseVertex + (long)indices[i], b = baseVertex + (long)indices[i + 1], c = baseVertex + (long)indices[i + 2];
                    if (a >= positions.Length || b >= positions.Length || c >= positions.Length) continue;
                    if (a == b || b == c || a == c) continue;

                    triangles[n++] = (int)a;
                    triangles[n++] = (int)b;
                    triangles[n++] = (int)c;
                }
            }
            Hash = hash;

            int triCount = n / 3;
            if (triCount == 0) return;

            // ── Bounds ──
            var min = new Vector3(float.MaxValue);
            var max = new Vector3(float.MinValue);
            for (int i = 0; i < n; i++)
            {
                min = Vector3.Min(min, positions[triangles[i]]);
                max = Vector3.Max(max, positions[triangles[i]]);
            }
            Center = (min + max) * 0.5f;
            Extents = (max - min) * 0.5f;

            // ── Spatial order (Morton code of the centroid), so consecutive triangles are neighbours ──
            int[]? order = null;
            if (triCount > ChunkTriangles)
            {
                var size = Vector3.Max(max - min, new Vector3(1e-6f));
                var scale = new Vector3(1023f) / size;
                var keys = new uint[triCount];
                order = new int[triCount];

                for (int t = 0; t < triCount; t++)
                {
                    var centroid = (positions[triangles[t * 3]] + positions[triangles[t * 3 + 1]] + positions[triangles[t * 3 + 2]]) / 3f;
                    var q = (centroid - min) * scale;
                    keys[t] = Spread((uint)q.X) | (Spread((uint)q.Y) << 1) | (Spread((uint)q.Z) << 2);
                    order[t] = t;
                }
                Array.Sort(keys, order);
            }

            // ── Chunks, each with its own compact vertex list ──
            int chunkCount = (triCount + ChunkTriangles - 1) / ChunkTriangles;
            var chunks = new Chunk[chunkCount];
            var outPositions = new List<Vector3>(Math.Min(positions.Length, n));
            var outIndices = new int[n];

            // Output index of a source vertex. An entry below the current chunk's start belongs to an
            // earlier chunk (or is unset), so the array never needs clearing between chunks.
            var remap = new int[positions.Length];
            Array.Fill(remap, -1);

            int o = 0;
            for (int c = 0; c < chunkCount; c++)
            {
                int firstTri = c * ChunkTriangles;
                int lastTri = Math.Min(triCount, firstTri + ChunkTriangles);
                int vertexStart = outPositions.Count;
                int indexStart = o;
                var cmin = new Vector3(float.MaxValue);
                var cmax = new Vector3(float.MinValue);

                for (int t = firstTri; t < lastTri; t++)
                {
                    int src = (order != null ? order[t] : t) * 3;
                    for (int k = 0; k < 3; k++)
                    {
                        int v = triangles[src + k];
                        int mapped = remap[v];
                        if (mapped < vertexStart)
                        {
                            mapped = outPositions.Count;
                            remap[v] = mapped;
                            outPositions.Add(positions[v]);
                            cmin = Vector3.Min(cmin, positions[v]);
                            cmax = Vector3.Max(cmax, positions[v]);
                        }
                        outIndices[o++] = mapped - vertexStart;
                    }
                }

                chunks[c] = new Chunk
                {
                    VertexStart = vertexStart,
                    VertexCount = outPositions.Count - vertexStart,
                    IndexStart = indexStart,
                    IndexCount = o - indexStart,
                    Center = (cmin + cmax) * 0.5f,
                    Extents = (cmax - cmin) * 0.5f,
                };
            }

            Positions = outPositions.ToArray();
            Indices = outIndices;
            Chunks = chunks;
        }

        // Spread the low 10 bits of x so that two zero bits follow each one
        private static uint Spread(uint x)
        {
            x &= 0x3ff;
            x = (x ^ (x << 16)) & 0xff0000ff;
            x = (x ^ (x << 8)) & 0x0300f00f;
            x = (x ^ (x << 4)) & 0x030c30c3;
            x = (x ^ (x << 2)) & 0x09249249;
            return x;
        }

        /// <summary>World-space box around a local box under a transform.</summary>
        public static void TransformBounds(in Matrix4x4 m, Vector3 center, Vector3 extents, out Vector3 worldCenter, out Vector3 worldExtents)
        {
            worldCenter = Vector3.Transform(center, m);
            worldExtents = new Vector3(
                MathF.Abs(m.M11) * extents.X + MathF.Abs(m.M21) * extents.Y + MathF.Abs(m.M31) * extents.Z,
                MathF.Abs(m.M12) * extents.X + MathF.Abs(m.M22) * extents.Y + MathF.Abs(m.M32) * extents.Z,
                MathF.Abs(m.M13) * extents.X + MathF.Abs(m.M23) * extents.Y + MathF.Abs(m.M33) * extents.Z);
        }
    }

    internal struct MeshInstance
    {
        public int Geometry;
        public Matrix4x4 World;

        /// <summary>The transform flips the winding, so triangle normals point the other way.</summary>
        public bool Mirrored;

        /// <summary>Under a NavMeshBlocker: the navmesh is cleared over and round its bounds.</summary>
        public bool Blocks;

        public ulong Hash;
        public Vector3 Min, Max;
    }

    /// <summary>A NavMeshArea's box as the bake has it: its outline on the ground (four corners, x and z), its height range.</summary>
    internal sealed class AreaVolume
    {
        public float[] Verts = [];   // x, y, z of each corner, y the bottom
        public float YMin, YMax;
        public Vector2 Min, Max;     // level bounds
        public int Area;             // Recast area id
        public ulong Hash;
    }

    /// <summary>
    /// Everything a bake reads from the scene, captured on the main thread so the bake itself can
    /// run on worker threads. Holds references to mesh and height arrays, never copies of them.
    /// </summary>
    /// <summary>A NavMeshRegion as the bake took it: a closed outline, or a circle, grown by Margin.</summary>
    internal readonly struct BakeRegion
    {
        public readonly Vector2[]? Outline;
        public readonly Vector2 Center;
        public readonly float Radius;
        public readonly float Margin;

        public BakeRegion(Vector2[]? outline, Vector2 center, float radius, float margin)
        {
            Outline = outline; Center = center; Radius = radius; Margin = margin;
        }

        /// <summary>The region's bounds on the ground plane, margin included.</summary>
        public void Bounds(out Vector2 min, out Vector2 max)
        {
            if (Outline == null)
            {
                min = Center - new Vector2(Radius + Margin);
                max = Center + new Vector2(Radius + Margin);
                return;
            }
            min = new Vector2(float.MaxValue); max = new Vector2(float.MinValue);
            foreach (var p in Outline) { min = Vector2.Min(min, p); max = Vector2.Max(max, p); }
            min -= new Vector2(Margin); max += new Vector2(Margin);
        }

        /// <summary>Whether a point is in the region or within <paramref name="reach"/> + Margin of it.</summary>
        public bool Near(Vector2 p, float reach)
        {
            float d = reach + Margin;
            if (Outline == null)
                return Vector2.DistanceSquared(p, Center) <= (Radius + d) * (Radius + d);

            bool inside = false;
            float nearestSq = float.MaxValue;
            for (int i = 0, j = Outline.Length - 1; i < Outline.Length; j = i++)
            {
                Vector2 a = Outline[j], b = Outline[i];
                if ((a.Y > p.Y) != (b.Y > p.Y) && p.X < (b.X - a.X) * (p.Y - a.Y) / (b.Y - a.Y) + a.X)
                    inside = !inside;
                var ab = b - a;
                float t = Math.Clamp(Vector2.Dot(p - a, ab) / MathF.Max(ab.LengthSquared(), 1e-9f), 0f, 1f);
                nearestSq = MathF.Min(nearestSq, Vector2.DistanceSquared(p, a + ab * t));
            }
            return inside || nearestSq <= d * d;
        }
    }

    internal sealed class NavMeshBakeInput
    {
        public readonly List<TerrainSource> Terrains = [];
        public readonly List<MeshGeometry> Geometries = [];
        public MeshInstance[] Instances = [];
        public readonly List<AreaVolume> Areas = [];

        /// <summary>The NavMeshRegions' areas on the ground plane. Empty: the whole grid is baked.</summary>
        public readonly List<BakeRegion> Regions = [];

        public static NavMeshBakeInput Collect()
        {
            var input = new NavMeshBakeInput();

            foreach (var renderer in ComponentCache<TerrainRenderer>.All)
            {
                var terrain = renderer.Terrain;
                var pages = terrain?.Pages;
                if (pages is not { HasHeights: true } || pages.Resolution < 2 || renderer.Transform == null) continue;

                // The store as it is now: a hole stamp moved meanwhile makes a new one, the bake keeps this
                input.Terrains.Add(new TerrainSource(pages, renderer.Transform.Position, terrain!.TerrainSize, terrain.MaxHeight));
            }

            // Mesh -> index into Geometries, or -1 for a mesh with nothing to bake
            var geometryOf = new Dictionary<Mesh, int>();
            var instances = new List<MeshInstance>();

            // The renderers under a blocker, found from the few blockers rather than a walk up from every renderer
            var blocked = new HashSet<MeshRenderer>();
            foreach (var blocker in ComponentCache<NavMeshBlocker>.All)
            {
                if (blocker.Entity == null || !blocker.Enabled) continue;
                foreach (var renderer in blocker.Entity.GetComponentsInChildren<MeshRenderer>())
                    blocked.Add(renderer);
            }

            void Add(Mesh mesh, in Matrix4x4 world, bool blocks)
            {
                if (!geometryOf.TryGetValue(mesh, out int geometry))
                {
                    var prepared = MeshGeometry.FromMesh(mesh);
                    geometry = prepared != null ? input.Geometries.Count : -1;
                    if (prepared != null) input.Geometries.Add(prepared);
                    geometryOf[mesh] = geometry;
                }
                if (geometry < 0) return;

                instances.Add(new MeshInstance
                {
                    Geometry = geometry,
                    World = world,
                    Mirrored = world.GetDeterminant() < 0,
                    Blocks = blocks,
                });
            }

            foreach (var renderer in ComponentCache<MeshRenderer>.All)
            {
                var mesh = renderer.Mesh;
                var entity = renderer.Entity;
                if (mesh == null || entity == null || !renderer.Enabled) continue;

                // Placement ghosts are not part of the scene yet
                if (renderer.ReplacementMaterial != null) continue;

                // A near world cell's copy: its record is taken below, wherever the viewers are
                if (World.WorldCells.IsCellCopy(entity)) continue;

                // Only static geometry: no RigidBody, or a static one
                var body = entity.GetComponentInParents<RigidBody>();
                if (body != null && !body.IsStatic) continue;

                // Leaves bodies go through (a bush, a hedge, grass with no collider) are no obstacle
                if (World.PrefabShapes.IsSoftPlant(renderer)) continue;

                Add(mesh, renderer.Transform?.Matrix ?? Matrix4x4.Identity, blocked.Contains(renderer));
            }

            // The world cells' records, each renderer with the matrix its entity would have: a tile's input (and hash) is
            // the same whichever cells are spawned, and the same as with every placement an entity
            World.WorldCells.ForEachRenderer((rd, world) =>
            {
                if (rd.Enabled && rd.Static && !rd.Plant) Add(rd.Mesh, world, rd.Blocks);
            });

            input.Instances = instances.ToArray();

            // Where to bake at all (NavMeshRegion): none = everywhere
            foreach (var region in ComponentCache<NavMeshRegion>.All)
            {
                if (region.Entity == null || !region.Enabled) continue;
                var outline = region.Outline(out var center);
                input.Regions.Add(new BakeRegion(outline, center, MathF.Max(region.Radius, 0f), MathF.Max(region.Margin, 0f)));
            }

            // The NavMeshAreas' boxes: their outlines on the ground and their height ranges in world space
            foreach (var area in ComponentCache<NavMeshArea>.All)
            {
                if (area.Entity == null || !area.Enabled || area.Transform == null) continue;
                var m = area.Transform.WorldMatrix;
                var half = area.Size * 0.5f;
                var verts = new float[12];
                float yMin = float.MaxValue, yMax = float.MinValue;
                var min = new Vector2(float.MaxValue);
                var max = new Vector2(float.MinValue);
                for (int k = 0; k < 8; k++)
                {
                    var corner = Vector3.Transform(area.Center + half * new Vector3((k & 1) != 0 ? 1 : -1, (k & 2) != 0 ? 1 : -1, (k & 4) != 0 ? 1 : -1), m);
                    yMin = MathF.Min(yMin, corner.Y);
                    yMax = MathF.Max(yMax, corner.Y);
                    min = Vector2.Min(min, new Vector2(corner.X, corner.Z));
                    max = Vector2.Max(max, new Vector2(corner.X, corner.Z));
                }
                // The outline: the box's bottom corners in turn round it (x−z−, x+z−, x+z+, x−z+)
                ReadOnlySpan<(int x, int z)> round = [(-1, -1), (1, -1), (1, 1), (-1, 1)];
                for (int k = 0; k < 4; k++)
                {
                    var corner = Vector3.Transform(area.Center + half * new Vector3(round[k].x, -1, round[k].z), m);
                    verts[k * 3] = corner.X;
                    verts[k * 3 + 1] = yMin;
                    verts[k * 3 + 2] = corner.Z;
                }

                ulong hash = NavHash.Bytes(0xA4EAUL + (ulong)area.Kind, MemoryMarshal.AsBytes(new ReadOnlySpan<float>(verts)));
                hash = NavHash.Mix(hash, ((ulong)BitConverter.SingleToUInt32Bits(yMin) << 32) | BitConverter.SingleToUInt32Bits(yMax));
                input.Areas.Add(new AreaVolume
                {
                    Verts = verts, YMin = yMin, YMax = yMax, Min = min, Max = max,
                    Area = Base.NavMeshWorld.IndoorsArea, Hash = hash,
                });
            }
            return input;
        }

        /// <summary>World bounds and hash of every instance. Needs the geometries prepared.</summary>
        public void PrepareInstances()
        {
            var instances = Instances;
            for (int i = 0; i < instances.Length; i++)
            {
                ref var instance = ref instances[i];
                var geometry = Geometries[instance.Geometry];

                MeshGeometry.TransformBounds(instance.World, geometry.Center, geometry.Extents, out var center, out var extents);
                instance.Min = center - extents;
                instance.Max = center + extents;

                var world = instance.World;
                ulong hash = NavHash.Bytes(geometry.Hash, MemoryMarshal.AsBytes(new ReadOnlySpan<Matrix4x4>(in world)));
                if (instance.Blocks) hash = NavHash.Mix(hash, 0xB10C4E5UL);
                instance.Hash = hash;
            }
        }
    }
}
