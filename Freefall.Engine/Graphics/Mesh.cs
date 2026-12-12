using System;
using System.Threading;
using System.Collections.Generic;
using Vortice.Direct3D12;
using Vortice.DXGI;
using Vortice.Mathematics;
using System.Numerics;
using static Vortice.Direct3D12.D3D12;
using Freefall.Assets;
using Freefall.Animation;

namespace Freefall.Graphics
{
    /// <summary>Patch edge stitching type for Terrain.</summary>
    public enum PatchType
    {
        Default,
        N, E, S, W,
        NE, NW, SE, SW,
        Center
    }

    [Serializable]
    public class MeshPart
    {
        public string Name = string.Empty;
        public bool Enabled = true;
        public int BaseVertex;
        public int BaseIndex;
        public int NumIndices;
        public int MaterialSlot;  // Index into MeshRenderer.Materials[]
        public BoundingBox BoundingBox;
        public Vector4 BoundingSphere; // Local-space bounding sphere (center.xyz, radius)
        /// <summary>
        /// Geometry for physics only (the model file names it a collision mesh: ModelImporter.IsCollisionPart), never
        /// drawn. A mesh that has any is cooked from those alone, not from what it draws (MeshPacker v10+).
        /// </summary>
        public bool Collision;

    }

    /// <summary>
    /// A single LOD level, referencing a subset of MeshParts by index.
    /// </summary>
    public class MeshLOD
    {
        public int[] MeshPartIndices;

        /// <summary>
        /// Screen size (bounding sphere diameter as a fraction of viewport height) below which
        /// this LOD takes over from the previous one. Derived from triangle counts by
        /// Mesh.ComputeLODScreenSizes; LOD 0 is always float.MaxValue.
        /// </summary>
        [NonSerialized]
        public float ScreenSize = float.MaxValue;
    }

    [AssetTypeAlias("MeshData")]
    public partial class Mesh : Asset, IDisposable
    {
        private static volatile int _instanceCount;
        private readonly int _instanceId = Interlocked.Increment(ref _instanceCount);
        public int GetInstanceId() => _instanceId;
        
        public List<MeshPart> MeshParts { get; set; } = new List<MeshPart>();

        // LOD chain: each MeshLOD references a subset of MeshParts by index.
        // Populated by ModelImporter when sub-meshes have LOD naming conventions.
        public List<MeshLOD> LODs { get; set; } = new List<MeshLOD>();

        /// <summary>
        /// Indices of MeshParts not belonging to any LOD level.
        /// Drawn alongside the active LOD. Null if empty or no LODs.
        /// </summary>
        public int[]? NonLodPartIndices { get; set; }

        /// <summary>
        /// Per-mesh LOD distance bias. Default 1.0.
        /// Higher values keep high-detail LODs visible longer.
        /// Multiplied with global Engine.Settings.LODScale.
        /// </summary>
        [ValueRange(0.1f, 10.0f)]
        public float LODBias
        {
            get => _lodBias;
            set
            {
                if (_lodBias == value) return;
                _lodBias = value;
                // The bias is folded into the GPU LOD chain (MeshRegistry), so refresh the entries.
                if (_meshPartIds != null) RegisterMeshParts();
            }
        }
        private float _lodBias = 1.0f;

        public bool IsDynamic { get; set; }

        /// <summary>
        /// Screen size at which LOD 0 is considered to have exactly the triangle density it needs.
        /// Every lower LOD switches in where it reaches that same density, so the chain adapts to
        /// how many LODs a mesh has and how strongly each one is reduced.
        /// </summary>
        public const float LODReferenceScreenSize = 0.5f;

        /// <summary>Objects smaller than this fraction of viewport height are not drawn.</summary>
        public const float LODCullScreenSize = 0.006f;

        // A LOD must switch in at least this much below the previous one, even if it barely
        // reduces the triangle count (or the chain is not monotonic).
        private const float LODMinStep = 0.8f;

        // ...and at most this much below it. Billboard/impostor LODs have almost no triangles
        // (their detail is in the texture), so the density formula alone would put them at the
        // cull size and they would never show.
        private const float LODMaxStep = 0.5f;

        private const float LODCullScreenSizeSq = LODCullScreenSize * LODCullScreenSize;

        /// <summary>
        /// Derive MeshLOD.ScreenSize for every LOD: ScreenSize[i] = reference * sqrt(tris[i] / tris[0]).
        /// </summary>
        public void ComputeLODScreenSizes()
        {
            if (LODs.Count == 0) return;

            long baseIndices = CountLODIndices(LODs[0]);
            LODs[0].ScreenSize = float.MaxValue;

            float previous = LODReferenceScreenSize;
            for (int i = 1; i < LODs.Count; i++)
            {
                long indices = CountLODIndices(LODs[i]);
                float ratio = baseIndices > 0 ? MathF.Min(1f, (float)indices / baseIndices) : 1f;
                float size = LODReferenceScreenSize * MathF.Sqrt(ratio);
                size = Math.Clamp(size, previous * LODMaxStep, i == 1 ? previous : previous * LODMinStep);
                LODs[i].ScreenSize = size;
                previous = size;
            }
        }

        private long CountLODIndices(MeshLOD lod)
        {
            long count = 0;
            if (lod.MeshPartIndices != null)
                foreach (var idx in lod.MeshPartIndices)
                    if (idx < MeshParts.Count)
                        count += MeshParts[idx].NumIndices;
            return count;
        }

        /// <summary>
        /// Part indices a renderer submits each frame: the head of every LOD chain plus the non-LOD
        /// parts (all parts if the mesh has no LOD chain). LOD selection happens on the GPU: the
        /// culling pass walks from each head to the part of the active LOD (see MeshRegistry.MeshPartLod).
        /// </summary>
        public int[] DrawPartIndices
        {
            get
            {
                // Runtime-built meshes fill MeshParts without calling ComputeNonLodPartIndices
                var draw = _drawPartIndices;
                if (draw == null || (LODs.Count == 0 && draw.Length != MeshParts.Count))
                {
                    ComputeLODChain();
                    draw = _drawPartIndices!;
                }
                return draw;
            }
        }
        private int[]? _drawPartIndices;

        // Per part: first/last LOD index containing it and the part that takes over at the next LOD
        // (same material slot), or -1. Null if the mesh has no LOD chain.
        private int[]? _partLodFirst;
        private int[]? _partLodLast;
        private int[]? _partLodNext;

        /// <summary>
        /// Build the per-part LOD chain: each part links to the part with the same material slot in
        /// the next LOD that has one. Parts nothing links to are the chain heads.
        /// </summary>
        private void ComputeLODChain()
        {
            int partCount = MeshParts.Count;
            bool hadDrawParts = _drawPartIndices != null;

            if (LODs.Count == 0)
            {
                _partLodFirst = _partLodLast = _partLodNext = null;
                var all = new int[partCount];
                for (int i = 0; i < partCount; i++) all[i] = i;
                _drawPartIndices = all;
                if (hadDrawParts) DrawPartsChanged?.Invoke(this);
                return;
            }

            var first = new int[partCount];
            var last = new int[partCount];
            var next = new int[partCount];
            Array.Fill(first, -1);
            Array.Fill(last, -1);
            Array.Fill(next, -1);

            for (int lod = 0; lod < LODs.Count; lod++)
            {
                var indices = LODs[lod].MeshPartIndices;
                if (indices == null) continue;
                foreach (var idx in indices)
                {
                    if (idx >= partCount) continue;
                    if (first[idx] < 0) first[idx] = lod;
                    last[idx] = lod;
                }
            }

            var isTarget = new bool[partCount];
            for (int lod = 0; lod < LODs.Count; lod++)
            {
                var indices = LODs[lod].MeshPartIndices;
                if (indices == null) continue;
                foreach (var p in indices)
                {
                    if (p >= partCount || first[p] != lod) continue;
                    int slot = MeshParts[p].MaterialSlot;

                    for (int l = last[p] + 1; l < LODs.Count && next[p] < 0; l++)
                    {
                        var candidates = LODs[l].MeshPartIndices;
                        if (candidates == null) continue;
                        foreach (var q in candidates)
                        {
                            if (q >= partCount || first[q] != l || isTarget[q]) continue;
                            if (MeshParts[q].MaterialSlot != slot) continue;
                            next[p] = q;
                            isTarget[q] = true;
                            break;
                        }
                    }
                }
            }

            var draw = new List<int>();
            for (int i = 0; i < partCount; i++)
                if (first[i] >= 0 && !isTarget[i])
                    draw.Add(i);
            if (NonLodPartIndices != null)
                draw.AddRange(NonLodPartIndices);

            _partLodFirst = first;
            _partLodLast = last;
            _partLodNext = next;
            _drawPartIndices = draw.ToArray();
            if (hadDrawParts) DrawPartsChanged?.Invoke(this);
        }

        /// <summary>
        /// Raised when the DrawPartIndices or geometry of an already-used mesh change (hot reload,
        /// rebuilt LOD chain, runtime mesh whose part count changed). Renderers with GPU-resident
        /// draws re-register; there is no per-frame check that would notice otherwise.
        /// </summary>
        public static event Action<Mesh>? DrawPartsChanged;

        /// <summary>
        /// LOD data for one part's MeshRegistry entry. Distances are stored as "k" values:
        /// k = distanceSq / (Camera.FoVFactor * LODScale² * instanceScale²), so a screen-size threshold T
        /// becomes k = radius² * LODBias² / T². The mesh radius and bias are folded in here.
        /// </summary>
        /// <param name="center">Mesh-local centre every part measures distance to, so they switch together.</param>
        /// <param name="cullK">Beyond this k the mesh is smaller than LODCullScreenSize. 0 = never.</param>
        /// <param name="nearK">The part is not drawn closer than this. 0 = no limit.</param>
        /// <param name="farK">Beyond this the next part takes over. 0 = no limit.</param>
        /// <param name="nextPartIndex">Part of the next LOD, or -1.</param>
        internal void GetPartLod(int partIndex, out Vector3 center, out float cullK, out float nearK, out float farK, out int nextPartIndex)
        {
            var box = BoundingBox;
            center = (box.Min + box.Max) * 0.5f;
            float radiusSq = Vector3.DistanceSquared(box.Max, center);

            cullK = radiusSq / LODCullScreenSizeSq;
            nearK = 0;
            farK = 0;
            nextPartIndex = -1;

            var first = _partLodFirst;
            var last = _partLodLast;
            var next = _partLodNext;
            if (first == null || last == null || next == null) return;
            if (partIndex >= first.Length || first[partIndex] < 0) return;

            float biased = radiusSq * _lodBias * _lodBias;
            int a = first[partIndex];
            int b = last[partIndex];
            if (a > 0 && a < LODs.Count)
            {
                float t = LODs[a].ScreenSize;
                nearK = biased / (t * t);
            }
            if (b + 1 < LODs.Count)
            {
                float t = LODs[b + 1].ScreenSize;
                farK = biased / (t * t);
            }
            nextPartIndex = next[partIndex];
        }

        /// <summary>
        /// Compute NonLodPartIndices from LODs and MeshParts.
        /// Call after both LODs and MeshParts are populated.
        /// </summary>
        public void ComputeNonLodPartIndices()
        {
            ComputeLODScreenSizes();

            if (LODs.Count == 0 || MeshParts.Count == 0)
            {
                NonLodPartIndices = null;
                ComputeLODChain();
                return;
            }

            var inLod = new bool[MeshParts.Count];
            foreach (var lod in LODs)
                if (lod.MeshPartIndices != null)
                    foreach (var idx in lod.MeshPartIndices)
                        if (idx < inLod.Length)
                            inLod[idx] = true;

            var nonLod = new List<int>();
            for (int i = 0; i < inLod.Length; i++)
                if (!inLod[i] && MeshParts[i].Enabled)
                    nonLod.Add(i);

            NonLodPartIndices = nonLod.Count > 0 ? nonLod.ToArray() : null;
            ComputeLODChain();
        }
        
        // Buffers
        private ID3D12Resource _posBuffer = null!;
        private VertexBufferView _posView;
        private ID3D12Resource _normBuffer = null!;
        private VertexBufferView _normView;
        private ID3D12Resource _uvBuffer = null!;
        private VertexBufferView _uvView;
        private ID3D12Resource? _tanBuffer;
        private ID3D12Resource? _pushNormBuffer;
        private ID3D12Resource? _windBuffer;
        private ID3D12Resource? _windBranchBuffer;

        private int _vertexCount;
        private ID3D12Resource _indexBuffer = null!;
        public IndexBufferView IndexBufferView => _indexBufferView;
        private IndexBufferView _indexBufferView;
        private int _indexCount;

        // Bindless Indices
        public uint PosBufferIndex { get; internal set; }
        public uint NormBufferIndex { get; internal set; }
        public uint UVBufferIndex { get; internal set; }
        public uint TanBufferIndex { get; internal set; }
        /// <summary>The push normals (<see cref="ComputePushNormals"/>): what the screen-space displacement pushes a
        /// vertex's height along (gbuffer.fx). 0 = none: it pushes along the vertex normal.</summary>
        public uint PushNormBufferIndex { get; internal set; }
        /// <summary>Baked wind per vertex (<see cref="MeshData.Wind"/>, tree_wind.hlsli). 0 = none: the shaders' wind by place.</summary>
        public uint WindBufferIndex { get; internal set; }
        /// <summary>The branches the baked wind's vertices ride (<see cref="MeshData.WindBranches"/>). 0 with <see cref="WindBufferIndex"/>.</summary>
        public uint WindBranchBufferIndex { get; internal set; }
        public uint IndexBufferIndex { get; internal set; }

        public BoundingBox BoundingBox { get; set; }
        
        // CPU-side data retained for physics cooking
        public Vector3[]? Positions { get; private set; }
        public uint[]? CpuIndices { get; private set; }

        /// <summary>Lets go of the CPU copies a mesh keeps for physics cooking and the navmesh bake: a world cells' far
        /// mesh is never cooked or baked (its stand-in shells would block the bake where the real rocks stand).</summary>
        internal void DropCpuCopies()
        {
            Positions = null;
            CpuIndices = null;
        }

        /// <summary>
        /// Above 0: an impostor of the far forest stands in for this mesh from where its picture is as sharp on the
        /// screen as the mesh would be, and a draw that has a tree of the far forest (DrawBucket.ImpostorCutBit) draws
        /// nothing from there on, whatever LODs the chain has left: the distance is this × the instance's scale ×
        /// LODScale × √FoVFactor, as the LOD chain's distances are (MeshRegistry.MeshPartLod.HandK is its square), and
        /// the far forest shows the impostor from the same distance (<see cref="Impostor.HandTerm"/>). The largest of
        /// what the impostors that hold it ask for; set by <see cref="Impostors.Hold"/>, <see cref="Impostors.Release"/>
        /// and <see cref="Impostors.TermsChanged"/>.
        /// </summary>
        public float ImpostorTerm { get; private set; }

        /// <summary>An impostor of the far forest stands in for it far off (<see cref="ImpostorTerm"/>).</summary>
        public bool ImpostorStandsIn => ImpostorTerm > 0f;

        // The impostors the far forest draws with that were captured from this mesh, and the largest scale it sits at
        // in what each was captured from (a prefab's child): an impostor's term is in its prefab's units
        private List<(Impostor Impostor, float Scale)>? _impostorHolders;

        /// <summary>An impostor captured from this mesh is drawn by the far forest from now on (or no longer): the
        /// distance its draws stop at is worked out again. True when it went from none to one, or back.</summary>
        internal bool HoldImpostor(Impostor impostor, float scale, bool hold)
        {
            _impostorHolders ??= new();
            int before = _impostorHolders.Count;
            _impostorHolders.RemoveAll(h => ReferenceEquals(h.Impostor, impostor));
            if (hold) _impostorHolders.Add((impostor, MathF.Max(scale, 1e-4f)));
            RefreshImpostorTerm();
            return (before == 0) != (_impostorHolders.Count == 0);
        }

        /// <summary>The impostors' distances changed (the view's size, LODScale, the sharpness asked for). <paramref name="force"/>:
        /// its LOD entries are written again even so (the far tier's hold-off came or went: Impostors.CutsChanged).</summary>
        internal void RefreshImpostorTerm(bool force = false)
        {
            float term = 0f;
            if (_impostorHolders != null)
                foreach (var (impostor, scale) in _impostorHolders)
                    term = MathF.Max(term, impostor.HandTerm / scale);
            if (term == ImpostorTerm && !force) return;
            ImpostorTerm = term;
            if (_meshPartIds != null) RegisterMeshParts();
        }

        public Vector4 LocalBoundingSphere
        {
            get
            {
                var center = BoundingBox.Center;
                var radius = (BoundingBox.Max - center).Length();
                return new Vector4(center, radius);
            }
        }

        // Skeleton / Animation
        /// <summary>The skeleton asset this mesh was imported with (for retargeting).</summary>
        public Animation.Skeleton Skeleton { get; set; }

        /// <summary>Bone data. Prefers Skeleton asset, falls back to inline MeshPacker data.</summary>
        public Bone[]? Bones => Skeleton?.Bones;

        public BoneWeight[]? BoneWeights { get; set; }
        public Matrix4x4 RootRotation { get; set; } = Matrix4x4.Identity;
        
        private ID3D12Resource? _boneWeightBuffer;
        public uint BoneWeightBufferIndex { get; private set; }

        /// <summary>
        /// Pre-cooked PhysX triangle mesh. Populated during asset loading
        /// so that RigidBody.Awake() doesn't need to cook on the main thread.
        /// </summary>
        [System.Text.Json.Serialization.JsonIgnore]
        public PhysX.TriangleMesh? CookedTriMesh { get; set; }

        // A cook started by RequestPhysicsCook: the cooked bytes, made into CookedTriMesh by CookPhysicsMesh
        private System.Threading.Tasks.Task<System.IO.MemoryStream>? _physicsCook;
        private PhysX.Cooking? _physicsCooking;

        /// <summary>A cook for <see cref="CookedTriMesh"/> is under way (<see cref="RequestPhysicsCook"/>).</summary>
        public bool PhysicsCookRequested => _physicsCook != null;

        /// <summary>
        /// Start cooking the physics triangle mesh on a worker; <see cref="CookPhysicsMesh"/> takes the result (waiting
        /// for it if need be). MeshCollider asks in Early(), so a wake-up of thousands of colliders cooks its meshes
        /// in parallel instead of one after another in Awake() (Eldermoor's first Play: 376 meshes, 3.5 s). Main thread:
        /// the cooking object goes into PhysX.Net's object table, which is not thread-safe.
        /// </summary>
        public void RequestPhysicsCook()
        {
            if (CookedTriMesh != null || _physicsCook != null || Positions == null || CpuIndices == null)
                return;
            var cooking = Freefall.Base.PhysicsWorld.Physics.CreateCooking();
            var positions = Positions;
            var indices = CpuIndices;
            var parts = MeshParts.ToArray();
            var lodFirst = _partLodFirst;
            _physicsCooking = cooking;
            _physicsCook = System.Threading.Tasks.Task.Run(() => Cook(cooking, positions, indices, parts, lodFirst));
        }

        /// <summary>
        /// Make <see cref="CookedTriMesh"/>: from the cook <see cref="RequestPhysicsCook"/> started, or cooked now.
        /// Main thread.
        /// </summary>
        public void CookPhysicsMesh()
        {
            if (CookedTriMesh != null || Positions == null || CpuIndices == null)
                return;

            System.IO.MemoryStream stream;
            var cooking = _physicsCooking;
            try
            {
                if (_physicsCook != null)
                    stream = _physicsCook.GetAwaiter().GetResult();
                else
                {
                    cooking = Freefall.Base.PhysicsWorld.Physics.CreateCooking();
                    stream = Cook(cooking, Positions, CpuIndices, MeshParts.ToArray(), _partLodFirst);
                }
            }
            finally
            {
                // Cooking objects were never released before: one per mesh stayed in the object table
                Freefall.Base.PhysXRelease.Release(cooking);
                _physicsCook = null;
                _physicsCooking = null;
            }

            CookedTriMesh = Freefall.Base.PhysicsWorld.Physics.CreateTriangleMesh(stream);
        }

        // Any thread: reads only what it is given
        private static System.IO.MemoryStream Cook(PhysX.Cooking cooking, Vector3[] positions, uint[] indices, MeshPart[] parts, int[]? lodFirst)
        {
            // A mesh with collision parts collides as those alone: what it draws may be far finer than anything should
            // stop on (a tree's leaf cards and twigs; its collision mesh is the trunk and the thick limbs). Otherwise:
            // coarser LODs would collide as more surfaces just inside the first, so cook LOD 0 and the parts outside
            // the LOD chain, not the parts that only lower LODs draw.
            bool collisionOnly = System.Array.Exists(parts, p => p.Collision);
            int[] triangles;
            if (lodFirst == null && !collisionOnly)
                triangles = System.Array.ConvertAll(indices, i => (int)i);
            else
            {
                var list = new List<int>(indices.Length);
                for (int p = 0; p < parts.Length; p++)
                {
                    if (collisionOnly ? !parts[p].Collision : lodFirst != null && p < lodFirst.Length && lodFirst[p] > 0)
                        continue;
                    var part = parts[p];
                    int end = Math.Min(part.BaseIndex + part.NumIndices, indices.Length);
                    for (int i = part.BaseIndex; i < end; i++)
                        list.Add((int)indices[i] + part.BaseVertex);
                }
                triangles = list.ToArray();
            }

            var desc = new PhysX.TriangleMeshDesc()
            {
                Flags = (PhysX.MeshFlag)0,
                Triangles = triangles,
                Points = positions
            };

            var stream = new System.IO.MemoryStream();
            cooking.CookTriangleMesh(desc, stream);
            stream.Position = 0;
            return stream;
        }

        /// <summary>
        /// A fingerprint of everything the physics cook reads (positions, indices, which parts are LOD 0), so meshes of
        /// equal geometry share one cooked mesh: a reload's new Mesh objects of the same assets, and RuntimeMesh output
        /// rebuilt the same on every load under a new name. 64-bit FNV-1a by words.
        /// </summary>
        public ulong PhysicsGeometryKey()
        {
            ulong h = 14695981039346656037UL;
            void Mix(ReadOnlySpan<byte> bytes)
            {
                var words = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, ulong>(bytes);
                foreach (var w in words) h = (h ^ w) * 1099511628211UL;
                for (int i = words.Length * 8; i < bytes.Length; i++) h = (h ^ bytes[i]) * 1099511628211UL;
                h = (h ^ (ulong)bytes.Length) * 1099511628211UL;
            }
            if (Positions != null) Mix(System.Runtime.InteropServices.MemoryMarshal.AsBytes(Positions.AsSpan()));
            if (CpuIndices != null) Mix(System.Runtime.InteropServices.MemoryMarshal.AsBytes(CpuIndices.AsSpan()));
            if (_partLodFirst != null)
            {
                Mix(System.Runtime.InteropServices.MemoryMarshal.AsBytes(_partLodFirst.AsSpan()));
                foreach (var part in MeshParts)
                    h = ((h ^ (ulong)(uint)part.BaseIndex) * 1099511628211UL ^ (ulong)(uint)part.NumIndices ^ ((ulong)(uint)part.BaseVertex << 32)) * 1099511628211UL;
            }
            // Which parts are collision parts (the cook takes those alone)
            foreach (var part in MeshParts)
                if (part.Collision)
                    h = ((h ^ (ulong)(uint)part.BaseIndex) * 1099511628211UL ^ 0xC011u) * 1099511628211UL;
            return h;
        }

        private int[]? _meshPartIds;

        public Mesh() { }

        public Mesh(GraphicsDevice device, Vector3[] positions, Vector3[] normals, Vector2[] uvs, uint[] indices)
            : this(device, positions, normals, uvs, indices, pushNormals: true) { }

        /// <param name="pushNormals">
        /// False for a mesh no effect displaces (only gbuffer.fx reads them: a water body's water.fx, a crop canopy's
        /// crop_canopy.fx do not): no welding for them, no buffer (PushNormBufferIndex 0).
        /// </param>
        public Mesh(GraphicsDevice device, Vector3[] positions, Vector3[] normals, Vector2[] uvs, uint[] indices, bool pushNormals)
        {
            CreateBuffers(device, positions, normals, null, uvs, indices, pushNormals ? null : Array.Empty<Vector3>());
            MarkReady();
        }

        public Mesh(GraphicsDevice device, MeshData data)
        {
            CreateBuffers(device, data.Positions, data.Normals, data.Tangents, data.UVs, data.Indices, PushNormalsOf(data));
            CreateWindBuffers(device, data, streamed: false);
            MeshParts.AddRange(data.Parts);
            _partFlags = PartFlagsOf(data);
            BoundingBox = data.BoundingBox;
            if (data.LODs != null && data.LODs.Count > 0)
                LODs.AddRange(data.LODs);
            ComputeNonLodPartIndices();

            //if (data.Bones != null)
            //    Bones = data.Bones;
            
            if (data.BoneWeights != null && data.BoneWeights.Length > 0)
            {
                BoneWeights = data.BoneWeights;
                CreateBoneWeightBuffer(device);
            }

            MarkReady();
        }

        // Async Compatible Factory
        public static Mesh CreateAsync(GraphicsDevice device, MeshData data)
        {
            var mesh = new Mesh();
            mesh.MeshParts.AddRange(data.Parts);
            mesh._partFlags = PartFlagsOf(data);
            mesh.BoundingBox = data.BoundingBox;
            mesh.BoneWeights = data.BoneWeights;
            if (data.LODs != null && data.LODs.Count > 0)
                mesh.LODs.AddRange(data.LODs);
            mesh.ComputeNonLodPartIndices();

            // A dedicated server draws nothing: a mesh there is what the CPU reads of it (parts, bounds, LODs, bone weights,
            // and the positions and indices colliders and the navmesh cook from), with no GPU buffers and no push normals.
            // Its buffer indices stay 0, the null descriptor. Making them was most of what a mesh cost a server's load.
            if (!Engine.IsClient)
            {
                mesh._vertexCount = data.Positions.Length;
                mesh.Positions = data.Positions;
                mesh.CpuIndices = data.Indices;
                mesh._indexCount = data.Indices?.Length ?? 0;
                return mesh;
            }

            // For meshes, because they are structured buffers, we still create the Committed Resource on Main Thread
            // But we skip the *Upload* part here?
            // Wait, StreamingManager is built for Textures mostly.
            // For Meshes, we can use the same ring buffer logic, but we need 'RecordBufferUpload'.
            
            // To be safe and fast for this iteration:
            // We kept the synchronous buffer creation for Meshes in Stage 3 of the SceneLoader plan.
            // i.e., "Quick call to CreateCommittedResource".
            // So we can reuse CreateBuffers but we need to CHANGE it to NOT do the CopyQueueWait.
            
            mesh.CreateBuffersAsync(device, data.Positions, data.Normals, data.Tangents, data.UVs, data.Indices, PushNormalsOf(data));
            mesh.CreateWindBuffers(device, data, streamed: true);

            // Bone weights?
            if (data.BoneWeights != null && data.BoneWeights.Length > 0)
            {
                mesh.CreateBoneWeightBuffer(device);
            }


            return mesh;
        }

        private void CreateBuffers(GraphicsDevice device, Vector3[] positions, Vector3[] normals, Vector4[] tangents, Vector2[] uvs, uint[] indices, Vector3[]? pushNormals)
        {
            // Legacy Synchronous Path
             _vertexCount = positions.Length;
             
            // Retain CPU-side data for physics cooking
            Positions = positions;
            CpuIndices = indices;

            // A dedicated server draws nothing: a mesh built there (RuntimeMesh, a kit's pieces) is its CPU data, as an
            // imported one is (CreateAsync). Until 2026-12-12 these made 1,411 GPU buffers on TestWorld's server (100 MB)
            if (!Engine.IsClient)
            {
                _indexCount = indices?.Length ?? 0;
                return;
            }

            // All of the mesh's buffers in one copy list, submitted without a CPU wait (GraphicsDevice.SubmitCommandList
            // makes every direct-queue list GPU-wait for earlier copies). One wait per buffer, polled with Thread.Sleep(1),
            // made a generated mesh cost ~5 ms: RuntimeMesh took ~0.8 s of a scene load's wake-up on Eldermoor.
            using var uploads = new BufferUploads(device);
            _posBuffer = uploads.Create(positions);
            _posView = new VertexBufferView { BufferLocation = _posBuffer.GPUVirtualAddress, SizeInBytes = (uint)(positions.Length * 12), StrideInBytes = 12 };

            _normBuffer = uploads.Create(normals);
            _normView = new VertexBufferView { BufferLocation = _normBuffer.GPUVirtualAddress, SizeInBytes = (uint)(normals.Length * 12), StrideInBytes = 12 };

            _uvBuffer = uploads.Create(uvs);
            _uvView = new VertexBufferView { BufferLocation = _uvBuffer.GPUVirtualAddress, SizeInBytes = (uint)(uvs.Length * 8), StrideInBytes = 8 };

            PosBufferIndex = device.AllocateBindlessIndex();
            CreateStructuredBufferSRV(device, _posBuffer, (uint)positions.Length, 12, PosBufferIndex);

            NormBufferIndex = device.AllocateBindlessIndex();
            CreateStructuredBufferSRV(device, _normBuffer, (uint)normals.Length, 12, NormBufferIndex);

            UVBufferIndex = device.AllocateBindlessIndex();
            CreateStructuredBufferSRV(device, _uvBuffer, (uint)uvs.Length, 8, UVBufferIndex);

            pushNormals ??= ComputePushNormals(positions, normals, indices);
            if (pushNormals is { Length: > 0 })
            {
                _pushNormBuffer = uploads.Create(pushNormals);
                PushNormBufferIndex = device.AllocateBindlessIndex();
                CreateStructuredBufferSRV(device, _pushNormBuffer, (uint)pushNormals.Length, 12, PushNormBufferIndex);
            }

            // Tangent buffer (float4, 16 bytes per vertex)
            if (tangents != null && tangents.Length > 0)
            {
                _tanBuffer = uploads.Create(tangents);
                TanBufferIndex = device.AllocateBindlessIndex();
                CreateStructuredBufferSRV(device, _tanBuffer, (uint)tangents.Length, 16, TanBufferIndex);
            }

            if (indices != null)
            {
                _indexCount = indices.Length;
                _indexBuffer = uploads.Create(indices);
                 _indexBufferView = new IndexBufferView { BufferLocation = _indexBuffer.GPUVirtualAddress, SizeInBytes = (uint)(indices.Length * 4), Format = Format.R32_UInt };
                 
                IndexBufferIndex = device.AllocateBindlessIndex();
                CreateStructuredBufferSRV(device, _indexBuffer, (uint)indices.Length, 4, IndexBufferIndex);
            }
        }
        
        /// <summary>
        /// The baked wind's two buffers (<see cref="MeshData.Wind"/>, <see cref="MeshData.WindBranches"/>), when the mesh
        /// has them and one per vertex: uploaded through the streaming manager as the other buffers of a streamed mesh,
        /// else at once.
        /// </summary>
        private void CreateWindBuffers(GraphicsDevice device, MeshData data, bool streamed)
        {
            if (!Engine.IsClient) return;   // nothing sways on a server
            var wind = data.Wind;
            var branches = data.WindBranches;
            if (wind == null || wind.Length != data.Positions.Length || branches is not { Length: > 0 })
                return;

            if (streamed)
            {
                _windBuffer = device.CreateDefaultBuffer(wind.Length * 16, ResourceFlags.None);
                _windBranchBuffer = device.CreateDefaultBuffer(branches.Length * 32, ResourceFlags.None);
                StreamingManager.Instance.EnqueueBufferUpload(_windBuffer, wind);
                StreamingManager.Instance.EnqueueBufferUpload(_windBranchBuffer, branches);
            }
            else
            {
                using var uploads = new BufferUploads(device);
                _windBuffer = uploads.Create(wind);
                _windBranchBuffer = uploads.Create(branches);
            }

            WindBufferIndex = device.AllocateBindlessIndex();
            CreateStructuredBufferSRV(device, _windBuffer, (uint)wind.Length, 16, WindBufferIndex);
            WindBranchBufferIndex = device.AllocateBindlessIndex();
            CreateStructuredBufferSRV(device, _windBranchBuffer, (uint)branches.Length, 32, WindBranchBufferIndex);
        }

        private static readonly ProfilerMarker _pushNormalsMarker = ProfilerMarker.Get("Push normals");

        /// <summary>
        /// A mesh's push normals as its data holds them (packed at import), none for a skinned mesh (gbuffer_skinned.fx
        /// does not displace: an empty array, so none are made), or null: made with the Mesh.
        /// </summary>
        public static Vector3[]? PushNormalsOf(MeshData data) =>
            data.PushNormals ?? (data.BoneWeights is { Length: > 0 } ? Array.Empty<Vector3>() : null);

        /// <summary>
        /// What the screen-space displacement pushes each vertex's height along (gbuffer.fx): the normals of the
        /// triangles round its position, weighted by their angle there, over every vertex at that position. A hard
        /// edge splits its vertices, each with its own face's normal; pushed along those, the two faces parted at the
        /// edge, no pixel landed in the gap and the inversion drew a band of stretched texture along it (a fortification
        /// plinth's top edge, the keep's stair nosings, user, 2026-10-24). Pushed along these, both sides of an edge
        /// move alike. A vertex keeps its own normal where the triangles round it cancel (the two sides of a card) or
        /// point against it. Null without triangles. Imported meshes have them packed (MeshPacker v8); generated ones
        /// (RuntimeMesh) make them here, on the main thread: the profiler's "Push normals".
        /// </summary>
        public static Vector3[]? ComputePushNormals(Vector3[] positions, Vector3[] normals, uint[]? indices)
        {
            if (positions == null || normals == null || indices == null || indices.Length < 3
                || normals.Length != positions.Length)
                return null;
            int count = positions.Length;
            using var _ = _pushNormalsMarker.Auto(count);

            // Every vertex to the first at its position: open addressing on the position's bits (a Dictionary of
            // Vector3 took twice as long as everything else here)
            var welded = new int[count];
            int size = (int)System.Numerics.BitOperations.RoundUpToPowerOf2((uint)Math.Max(count * 2, 16));
            var table = new int[size];      // vertex + 1; 0 = empty
            int mask = size - 1;
            for (int i = 0; i < count; i++)
            {
                var p = positions[i];
                int slot = (int)(PositionHash(p) & (uint)mask);
                while (true)
                {
                    int held = table[slot];
                    if (held == 0)
                    {
                        table[slot] = i + 1;
                        welded[i] = i;
                        break;
                    }
                    if (positions[held - 1] == p)
                    {
                        welded[i] = held - 1;
                        break;
                    }
                    slot = (slot + 1) & mask;
                }
            }

            var sum = new Vector3[count];
            for (int t = 0; t + 2 < indices.Length; t += 3)
            {
                int a = (int)indices[t], b = (int)indices[t + 1], c = (int)indices[t + 2];
                if (a >= count || b >= count || c >= count) continue;
                Vector3 pa = positions[a], pb = positions[b], pc = positions[c];
                var face = Vector3.Cross(pb - pa, pc - pa);
                float lengthSq = face.LengthSquared();
                if (lengthSq < 1e-24f) continue;
                face /= MathF.Sqrt(lengthSq);
                // Out the side the mesh's own normals face, whichever way the triangles wind
                if (Vector3.Dot(face, normals[a] + normals[b] + normals[c]) < 0f) face = -face;
                sum[welded[a]] += face * Corner(pb - pa, pc - pa);
                sum[welded[b]] += face * Corner(pc - pb, pa - pb);
                sum[welded[c]] += face * Corner(pa - pc, pb - pc);
            }

            var push = new Vector3[count];
            for (int i = 0; i < count; i++)
            {
                var s = sum[welded[i]];
                float lengthSq = s.LengthSquared();
                push[i] = lengthSq > 1e-12f && Vector3.Dot(s, normals[i]) > 0f ? s / MathF.Sqrt(lengthSq) : normals[i];
            }
            return push;

            // A triangle's angle at a corner (radians), acos by Abramowitz and Stegun 4.4.45 (|error| < 7e-5)
            static float Corner(Vector3 u, Vector3 v)
            {
                float lengths = u.LengthSquared() * v.LengthSquared();
                if (lengths <= 1e-30f) return 0f;
                float x = Math.Clamp(Vector3.Dot(u, v) / MathF.Sqrt(lengths), -1f, 1f);
                float ax = MathF.Abs(x);
                float r = MathF.Sqrt(1f - ax) * (1.5707288f + ax * (-0.2121144f + ax * (0.0742610f - 0.0187293f * ax)));
                return x >= 0f ? r : MathF.PI - r;
            }
        }

        // A position's hash; -0 and 0 are one place (adding 0 turns -0 into 0)
        private static uint PositionHash(Vector3 p)
        {
            uint h = BitConverter.SingleToUInt32Bits(p.X + 0f) * 0x8DA6B343u
                   ^ BitConverter.SingleToUInt32Bits(p.Y + 0f) * 0xD8163841u
                   ^ BitConverter.SingleToUInt32Bits(p.Z + 0f) * 0xCB1AB31Fu;
            h ^= h >> 16;
            h *= 0x7FEB352Du;
            h ^= h >> 15;
            return h;
        }

        private void CreateBuffersAsync(GraphicsDevice device, Vector3[] positions, Vector3[] normals, Vector4[] tangents, Vector2[] uvs, uint[] indices, Vector3[]? pushNormals)
        {
            // 1. Create GPU Resources (Fast, no upload)
            _vertexCount = positions.Length;
            
            // Retain CPU-side data for physics cooking
            Positions = positions;
            CpuIndices = indices;

            // A dedicated server draws nothing: a mesh built there (RuntimeMesh, a kit's pieces) is its CPU data, as an
            // imported one is (CreateAsync). Until 2026-12-12 these made 1,411 GPU buffers on TestWorld's server (100 MB)
            if (!Engine.IsClient)
            {
                _indexCount = indices?.Length ?? 0;
                return;
            }
            _posBuffer = device.CreateDefaultBuffer(positions.Length * 12, ResourceFlags.None);
            _normBuffer = device.CreateDefaultBuffer(normals.Length * 12, ResourceFlags.None);
            _uvBuffer = device.CreateDefaultBuffer(uvs.Length * 8, ResourceFlags.None);
            
            // 2. Initialize Views and SRVs
             _posView = new VertexBufferView { BufferLocation = _posBuffer.GPUVirtualAddress, SizeInBytes = (uint)(positions.Length * 12), StrideInBytes = 12 };
             _normView = new VertexBufferView { BufferLocation = _normBuffer.GPUVirtualAddress, SizeInBytes = (uint)(normals.Length * 12), StrideInBytes = 12 };
             _uvView = new VertexBufferView { BufferLocation = _uvBuffer.GPUVirtualAddress, SizeInBytes = (uint)(uvs.Length * 8), StrideInBytes = 8 };

            PosBufferIndex = device.AllocateBindlessIndex();
            CreateStructuredBufferSRV(device, _posBuffer, (uint)positions.Length, 12, PosBufferIndex);

            NormBufferIndex = device.AllocateBindlessIndex();
            CreateStructuredBufferSRV(device, _normBuffer, (uint)normals.Length, 12, NormBufferIndex);

            UVBufferIndex = device.AllocateBindlessIndex();
            CreateStructuredBufferSRV(device, _uvBuffer, (uint)uvs.Length, 8, UVBufferIndex);

            pushNormals ??= ComputePushNormals(positions, normals, indices);
            if (pushNormals is { Length: > 0 })
            {
                _pushNormBuffer = device.CreateDefaultBuffer(pushNormals.Length * 12, ResourceFlags.None);
                PushNormBufferIndex = device.AllocateBindlessIndex();
                CreateStructuredBufferSRV(device, _pushNormBuffer, (uint)pushNormals.Length, 12, PushNormBufferIndex);
                StreamingManager.Instance.EnqueueBufferUpload(_pushNormBuffer, pushNormals);
            }

            // Tangent buffer (float4, 16 bytes per vertex)
            if (tangents != null && tangents.Length > 0)
            {
                _tanBuffer = device.CreateDefaultBuffer(tangents.Length * 16, ResourceFlags.None);
                TanBufferIndex = device.AllocateBindlessIndex();
                CreateStructuredBufferSRV(device, _tanBuffer, (uint)tangents.Length, 16, TanBufferIndex);
                StreamingManager.Instance.EnqueueBufferUpload(_tanBuffer, tangents);
            }
            
            // 3. Queue Uploads
            StreamingManager.Instance.EnqueueBufferUpload(_posBuffer, positions);
            StreamingManager.Instance.EnqueueBufferUpload(_normBuffer, normals);
            StreamingManager.Instance.EnqueueBufferUpload(_uvBuffer, uvs);
            
            if (indices != null)
            {
                _indexCount = indices.Length;
                _indexBuffer = device.CreateDefaultBuffer(indices.Length * 4, ResourceFlags.None);
                _indexBufferView = new IndexBufferView { BufferLocation = _indexBuffer.GPUVirtualAddress, SizeInBytes = (uint)(indices.Length * 4), Format = Format.R32_UInt };
                
                IndexBufferIndex = device.AllocateBindlessIndex();
                CreateStructuredBufferSRV(device, _indexBuffer, (uint)indices.Length, 4, IndexBufferIndex);
                
                StreamingManager.Instance.EnqueueBufferUpload(_indexBuffer, indices);
            }

            // Set fence logic? 
            // Since we enqueue multiple buffers, we need the *last* fence.
            // The Streaming Manager could return a "Task" or "Fence" for the batch?
        }
        
        /// <summary>
        /// Default-heap buffers filled by one copy list, submitted when disposed and not waited for: the next direct-queue
        /// list GPU-waits for it. The staging buffers, the list and its allocator go through the deferred disposal, which
        /// outlasts the frames that could still be copying from them.
        /// </summary>
        private sealed class BufferUploads : IDisposable
        {
            private readonly GraphicsDevice _device;
            private readonly List<ID3D12Resource> _staging = new();
            private ID3D12CommandAllocator? _allocator;
            private ID3D12GraphicsCommandList? _list;

            public BufferUploads(GraphicsDevice device) => _device = device;

            public ID3D12Resource Create<T>(T[] data) where T : unmanaged
            {
                int size = data.Length * System.Runtime.InteropServices.Marshal.SizeOf<T>();
                var buffer = _device.CreateCommittedResource(
                    new HeapProperties(HeapType.Default), HeapFlags.None, ResourceDescription.Buffer((ulong)size), ResourceStates.Common, null);

                var upload = _device.CreateUploadBuffer(data);
                _staging.Add(upload);
                if (_list == null)
                {
                    _allocator = _device.NativeDevice.CreateCommandAllocator(CommandListType.Copy);
                    _list = _device.NativeDevice.CreateCommandList<ID3D12GraphicsCommandList>(0, CommandListType.Copy, _allocator);
                }
                _list.CopyResource(buffer, upload);
                return buffer;
            }

            public void Dispose()
            {
                if (_list == null) return;
                _list.Close();
                _device.CopyQueueSubmit(_list);

                foreach (var upload in _staging)
                    _device.DeferDispose(upload);
                _device.DeferDispose(_list);
                _device.DeferDispose(_allocator);
                _list = null;
            }
        }

        // Helper
        private static ID3D12Resource CreateBuffer<T>(GraphicsDevice device, T[] data) where T : unmanaged
        {
             int size = data.Length * System.Runtime.InteropServices.Marshal.SizeOf<T>();
             var buffer = device.CreateCommittedResource(
                new HeapProperties(HeapType.Default), HeapFlags.None, ResourceDescription.Buffer((ulong)size), ResourceStates.Common, null);
             
             // Synchronous Upload
             var uploadBuffer = device.CreateUploadBuffer(data);
             using (var cmd = device.NativeDevice.CreateCommandAllocator(CommandListType.Copy))
             using (var list = device.NativeDevice.CreateCommandList<ID3D12GraphicsCommandList>(0, CommandListType.Copy, cmd))
             {
                 list.CopyResource(buffer, uploadBuffer);
                 list.Close();
                 device.CopyQueueSubmitAndWait(list);
             }
             uploadBuffer.Dispose();
             return buffer;
        }

        private void CreateStructuredBufferSRV(GraphicsDevice device, ID3D12Resource resource, uint numElements, uint stride, uint bindlessIndex)
        {
            var srvDesc = new ShaderResourceViewDescription
            {
                Format = Format.Unknown,
                ViewDimension = ShaderResourceViewDimension.Buffer,
                Shader4ComponentMapping = ShaderComponentMapping.Default,
                Buffer = new BufferShaderResourceView { FirstElement = 0, NumElements = numElements, StructureByteStride = stride }
            };
            device.NativeDevice.CreateShaderResourceView(resource, srvDesc, device.GetCpuHandle(bindlessIndex));
        }

        // Methods related to MeshRegistry, BoneWeights, Draw() etc. preserved...
        public int GetMeshPartId(int partIndex) { if (_meshPartIds == null) return -1; return _meshPartIds.Length > partIndex ? _meshPartIds[partIndex] : -1; }
        public void RegisterMeshParts() { if (MeshParts.Count == 0) return; _meshPartIds = MeshRegistry.RegisterMesh(this); }
        
        /// <summary>
        /// Bumped by ReplaceGeometry. Renderers compare it to invalidate bounds cached from this instance.
        /// </summary>
        public int GeometryVersion { get; private set; }

        /// <summary>
        /// Hot reload: take over <paramref name="source"/>'s GPU buffers, parts, LODs and bounds so every
        /// renderer referencing this instance draws the new geometry. <paramref name="source"/> receives the
        /// old buffers and is disposed after the frames in flight retire; it must be a freshly created,
        /// never-registered mesh whose uploads have completed (StreamingManager.Flush). Main thread only.
        /// </summary>
        public void ReplaceGeometry(Mesh source)
        {
            _cullBones = null;
            (_posBuffer, source._posBuffer) = (source._posBuffer, _posBuffer);
            (_normBuffer, source._normBuffer) = (source._normBuffer, _normBuffer);
            (_uvBuffer, source._uvBuffer) = (source._uvBuffer, _uvBuffer);
            (_tanBuffer, source._tanBuffer) = (source._tanBuffer, _tanBuffer);
            (_pushNormBuffer, source._pushNormBuffer) = (source._pushNormBuffer, _pushNormBuffer);
            (_windBuffer, source._windBuffer) = (source._windBuffer, _windBuffer);
            (_windBranchBuffer, source._windBranchBuffer) = (source._windBranchBuffer, _windBranchBuffer);
            (_indexBuffer, source._indexBuffer) = (source._indexBuffer, _indexBuffer);
            (_boneWeightBuffer, source._boneWeightBuffer) = (source._boneWeightBuffer, _boneWeightBuffer);
            (_posView, source._posView) = (source._posView, _posView);
            (_normView, source._normView) = (source._normView, _normView);
            (_uvView, source._uvView) = (source._uvView, _uvView);
            (_indexBufferView, source._indexBufferView) = (source._indexBufferView, _indexBufferView);

            // Bindless indices travel with their buffers: the old ones are released when source is disposed.
            (PosBufferIndex, source.PosBufferIndex) = (source.PosBufferIndex, PosBufferIndex);
            (NormBufferIndex, source.NormBufferIndex) = (source.NormBufferIndex, NormBufferIndex);
            (UVBufferIndex, source.UVBufferIndex) = (source.UVBufferIndex, UVBufferIndex);
            (TanBufferIndex, source.TanBufferIndex) = (source.TanBufferIndex, TanBufferIndex);
            (PushNormBufferIndex, source.PushNormBufferIndex) = (source.PushNormBufferIndex, PushNormBufferIndex);
            (WindBufferIndex, source.WindBufferIndex) = (source.WindBufferIndex, WindBufferIndex);
            (WindBranchBufferIndex, source.WindBranchBufferIndex) = (source.WindBranchBufferIndex, WindBranchBufferIndex);
            (IndexBufferIndex, source.IndexBufferIndex) = (source.IndexBufferIndex, IndexBufferIndex);
            (BoneWeightBufferIndex, source.BoneWeightBufferIndex) = (source.BoneWeightBufferIndex, BoneWeightBufferIndex);

            _vertexCount = source._vertexCount;
            _indexCount = source._indexCount;
            Positions = source.Positions;
            CpuIndices = source.CpuIndices;
            BoneWeights = source.BoneWeights;
            Skeleton = source.Skeleton ?? Skeleton;

            // Swap list references rather than mutating: nothing else holds the old lists.
            MeshParts = source.MeshParts;
            LODs = source.LODs;
            NonLodPartIndices = source.NonLodPartIndices;
            _drawPartIndices = source._drawPartIndices;
            _partLodFirst = source._partLodFirst;
            _partLodLast = source._partLodLast;
            _partLodNext = source._partLodNext;
            _partFlags = source._partFlags;
            BoundingBox = source.BoundingBox;

            // Stale collision data; the next Collider cooks from the new Positions (a cook under way had the old ones).
            CookedTriMesh = null;
            if (_physicsCook != null)
            {
                var cooking = _physicsCooking;
                _physicsCook.ContinueWith(_ => Engine.RunOnMainThreadAsync(() => Freefall.Base.PhysXRelease.Release(cooking)));
                _physicsCook = null;
                _physicsCooking = null;
            }

            // Refresh registry entries in place (same MeshPartIds, new buffer indices/ranges/bounds),
            // then free the ids of parts that no longer exist.
            int oldPartCount = _meshPartIds?.Length ?? 0;
            if (MeshParts.Count > 0)
                RegisterMeshParts();
            else
                _meshPartIds = null;
            if (oldPartCount > MeshParts.Count)
                MeshRegistry.Unregister(this, MeshParts.Count);

            GeometryVersion++;
            DrawPartsChanged?.Invoke(this);
            Engine.Device.DeferDispose(source);
        }

        public int IndexCount => _indexCount;
        public int VertexCount => _vertexCount;
        
        /// <summary>
        /// Raw indexed draw. Does NOT set any push constants — caller is responsible for all root signature state.
        /// </summary>
        public void DrawIndexed(ID3D12GraphicsCommandList commandList)
        {
             if (_indexCount > 0)
             {
                 commandList.IASetIndexBuffer(_indexBufferView);
                 commandList.DrawIndexedInstanced((uint)_indexCount, 1, 0, 0, 0);
             }
             else
             {
                 commandList.DrawInstanced((uint)_vertexCount, 1, 0, 0);
             }
        }
        
        /// <summary>
        /// Raw instanced indexed draw. Does NOT set any push constants — caller is responsible for all root signature state.
        /// </summary>
        public void DrawIndexedInstanced(ID3D12GraphicsCommandList commandList, int instanceCount)
        {
             if (_indexCount > 0) 
             { 
                 commandList.IASetIndexBuffer(_indexBufferView); 
                 commandList.DrawIndexedInstanced((uint)_indexCount, (uint)instanceCount, 0, 0, 0); 
             }
             else 
             { 
                 commandList.DrawInstanced((uint)_vertexCount, (uint)instanceCount, 0, 0); 
             }
        }
        
        /// <summary>
        /// Backwards-compatible Draw (single instance). Does NOT set push constants.
        /// </summary>
        public void Draw(ID3D12GraphicsCommandList commandList) => DrawIndexed(commandList);
        
        // Per part, MeshRegistry.MeshFlags bits, worked out from the vertex data as the mesh is made (the UVs are not kept)
        private uint[]? _partFlags;

        /// <summary>A part's MeshRegistry.MeshFlags bits (MeshPartEntry.Flags, common.fx MESH_*).</summary>
        internal uint PartFlags(int partIndex)
            => _partFlags != null && (uint)partIndex < (uint)_partFlags.Length ? _partFlags[partIndex] : 0u;

        // MeshFlags.ShadeLevels: a part whose leaf cards carry the tree generators' shade levels, a card's level as the whole
        // part of its u (treegen.py emit_card; gbuffer_foliage.fx CROWN_SHADE_*). A card at level 0 keeps u within 0..1, so
        // only the part as a whole tells a crown with levels from one without: some vertex at u 1 or more (less the hair
        // gbuffer_foliage.fx takes off before its floor, since an old mesh's last atlas column ends at u = 1 exactly)
        private static uint[]? PartFlagsOf(MeshData data)
        {
            var uvs = data.UVs;
            var indices = data.Indices;
            var parts = data.Parts;
            if (uvs == null || indices == null || parts.Count == 0)
                return null;
            uint[]? flags = null;
            for (int p = 0; p < parts.Count; p++)
            {
                var part = parts[p];
                int end = Math.Min(part.BaseIndex + part.NumIndices, indices.Length);
                for (int i = Math.Max(part.BaseIndex, 0); i < end; i++)
                {
                    long v = indices[i] + (long)part.BaseVertex;
                    if ((ulong)v < (ulong)uvs.Length && uvs[v].X - 0.0005f >= 1f)
                    {
                        flags ??= new uint[parts.Count];
                        flags[p] |= MeshRegistry.MeshFlags.ShadeLevels;
                        break;
                    }
                }
            }
            return flags;
        }

        // Per part, the bone that carries most of its vertices + 1 (0: none), worked out once
        private uint[]? _cullBones;

        /// <summary>
        /// The bone that carries most of a skinned part's vertices, + 1; 0 for a part without bone weights. The GPU
        /// culler puts the part's bind-pose sphere through that bone's skinning matrix (MeshRegistry.MeshPartEntry).
        /// </summary>
        internal uint CullBoneOf(int partIndex)
        {
            var weights = BoneWeights;
            var indices = CpuIndices;
            if (weights == null || indices == null || (uint)partIndex >= (uint)MeshParts.Count) return 0;

            var bones = _cullBones;
            if (bones == null || bones.Length != MeshParts.Count)
            {
                bones = new uint[MeshParts.Count];
                var sums = new Dictionary<int, float>();
                for (int p = 0; p < bones.Length; p++)
                {
                    sums.Clear();
                    var part = MeshParts[p];
                    int end = Math.Min(part.BaseIndex + part.NumIndices, indices.Length);
                    for (int i = part.BaseIndex; i < end; i++)
                    {
                        long v = indices[i] + (long)part.BaseVertex;
                        if ((ulong)v >= (ulong)weights.Length) continue;
                        var w = weights[v];
                        Add(sums, w.BoneIDs.X, w.Weights.X);
                        Add(sums, w.BoneIDs.Y, w.Weights.Y);
                        Add(sums, w.BoneIDs.Z, w.Weights.Z);
                        Add(sums, w.BoneIDs.W, w.Weights.W);
                    }

                    int best = -1;
                    float most = 0f;
                    foreach (var (bone, sum) in sums)
                        if (sum > most) { most = sum; best = bone; }
                    bones[p] = best >= 0 ? (uint)best + 1u : 0u;
                }
                _cullBones = bones;
            }
            return bones[partIndex];

            static void Add(Dictionary<int, float> sums, float bone, float weight)
            {
                if (weight <= 0f) return;
                int index = (int)bone;
                sums[index] = sums.TryGetValue(index, out float sum) ? sum + weight : weight;
            }
        }

        public void CreateBoneWeightBuffer(GraphicsDevice device)
        {
            if (BoneWeights == null || BoneWeights.Length == 0 || !Engine.IsClient) return;
            
            _boneWeightBuffer = CreateBuffer(device, BoneWeights);
            BoneWeightBufferIndex = device.AllocateBindlessIndex();
            CreateStructuredBufferSRV(device, _boneWeightBuffer, (uint)BoneWeights.Length,
                (uint)System.Runtime.InteropServices.Marshal.SizeOf<BoneWeight>(), BoneWeightBufferIndex);
        }

        public void Dispose()
        {
            var device = Engine.Device;

            // Free MeshRegistry slots so they can be reused
            MeshRegistry.Unregister(this);

            _posBuffer?.Dispose();
            _normBuffer?.Dispose();
            _uvBuffer?.Dispose();
            _indexBuffer?.Dispose();
            _boneWeightBuffer?.Dispose();
            _tanBuffer?.Dispose();
            _pushNormBuffer?.Dispose();
            _windBuffer?.Dispose();
            _windBranchBuffer?.Dispose();

            // Release bindless descriptor slots
            if (device != null)
            {
                if (PosBufferIndex > 0) device.ReleaseBindlessIndex(PosBufferIndex);
                if (NormBufferIndex > 0) device.ReleaseBindlessIndex(NormBufferIndex);
                if (UVBufferIndex > 0) device.ReleaseBindlessIndex(UVBufferIndex);
                if (IndexBufferIndex > 0) device.ReleaseBindlessIndex(IndexBufferIndex);
                if (BoneWeightBufferIndex > 0) device.ReleaseBindlessIndex(BoneWeightBufferIndex);
                if (TanBufferIndex > 0) device.ReleaseBindlessIndex(TanBufferIndex);
                if (PushNormBufferIndex > 0) device.ReleaseBindlessIndex(PushNormBufferIndex);
                if (WindBufferIndex > 0) device.ReleaseBindlessIndex(WindBufferIndex);
                if (WindBranchBufferIndex > 0) device.ReleaseBindlessIndex(WindBranchBufferIndex);
            }
        }

        // ============================================================
        // Terrain Patch Meshes — ported from Apex Mesh.Grid.cs
        // 33×33 grid, vertices centered at origin (-16..+16)
        // Shader expects: uv = (pos.xz + 16) * (1/32)
        // ============================================================

        private const int PatchNum = 33;
        private const float PatchOffset = (float)(PatchNum - 1) / 2; // 16

        private static void GeneratePatchVertices(out Vector3[] verts, out Vector3[] norms, out Vector2[] uvs)
        {
            int count = PatchNum * PatchNum;
            verts = new Vector3[count];
            norms = new Vector3[count];
            uvs = new Vector2[count];

            for (int z = 0; z < PatchNum; z++)
            {
                for (int x = 0; x < PatchNum; x++)
                {
                    int index = z * PatchNum + x;
                    verts[index] = new Vector3(x - PatchOffset, 0, z - PatchOffset);
                    norms[index] = Vector3.UnitY;
                    uvs[index] = new Vector2(x, z) / (PatchNum - 1);
                }
            }
        }

        private static Mesh BuildPatch(GraphicsDevice device, uint[] indices)
        {
            GeneratePatchVertices(out var verts, out var norms, out var uvs);
            var mesh = new Mesh(device, verts, norms, uvs, indices);
            // XZ: vertices span [-PatchOffset, +PatchOffset] = [-16, +16]
            // Y: 0 in mesh space; actual height range set by Terrain.Awake via SetPatchBounds()
            mesh.BoundingBox = new BoundingBox(
                new Vector3(-PatchOffset, 0, -PatchOffset),
                new Vector3(PatchOffset, 0, PatchOffset));
            mesh.MeshParts.Add(new MeshPart { NumIndices = indices.Length, BoundingBox = mesh.BoundingBox, BoundingSphere = mesh.LocalBoundingSphere });
            return mesh;
        }

        public static Mesh CreatePatch(GraphicsDevice device)
        {
            var indices = new uint[(PatchNum - 1) * (PatchNum - 1) * 6];
            int id = 0;

            for (int y = 0; y < PatchNum - 1; y++)
            {
                for (int x = 0; x < PatchNum - 1; x++)
                {
                    uint v0 = (uint)(x + y * PatchNum);
                    uint v1 = (uint)((x + 1) + y * PatchNum);
                    uint v2 = (uint)(x + (y + 1) * PatchNum);
                    uint v3 = (uint)((x + 1) + (y + 1) * PatchNum);

                    indices[id++] = v2; indices[id++] = v1; indices[id++] = v0;
                    indices[id++] = v2; indices[id++] = v3; indices[id++] = v1;
                }
            }

            return BuildPatch(device, indices);
        }

        public static Mesh CreateCube(GraphicsDevice device, float size)
        {
            float s = size * 0.5f;
            // 24 verts (4 per face, unique normals)
            Vector3[] verts = {
                // Front face (Z-)
                new(-s, s,-s), new( s, s,-s), new(-s,-s,-s), new( s,-s,-s),
                // Back face (Z+)
                new( s, s, s), new(-s, s, s), new( s,-s, s), new(-s,-s, s),
                // Top face (Y+)
                new(-s, s, s), new( s, s, s), new(-s, s,-s), new( s, s,-s),
                // Bottom face (Y-)
                new(-s,-s,-s), new( s,-s,-s), new(-s,-s, s), new( s,-s, s),
                // Left face (X-)
                new(-s, s, s), new(-s, s,-s), new(-s,-s, s), new(-s,-s,-s),
                // Right face (X+)
                new( s, s,-s), new( s, s, s), new( s,-s,-s), new( s,-s, s),
            };
            Vector3[] norms = {
                -Vector3.UnitZ, -Vector3.UnitZ, -Vector3.UnitZ, -Vector3.UnitZ,
                 Vector3.UnitZ,  Vector3.UnitZ,  Vector3.UnitZ,  Vector3.UnitZ,
                 Vector3.UnitY,  Vector3.UnitY,  Vector3.UnitY,  Vector3.UnitY,
                -Vector3.UnitY, -Vector3.UnitY, -Vector3.UnitY, -Vector3.UnitY,
                -Vector3.UnitX, -Vector3.UnitX, -Vector3.UnitX, -Vector3.UnitX,
                 Vector3.UnitX,  Vector3.UnitX,  Vector3.UnitX,  Vector3.UnitX,
            };
            Vector2[] uvs = {
                // Front face
                new(0,0), new(1,0), new(0,1), new(1,1),
                // Back face
                new(0,0), new(1,0), new(0,1), new(1,1),
                // Top face
                new(0,0), new(1,0), new(0,1), new(1,1),
                // Bottom face
                new(0,0), new(1,0), new(0,1), new(1,1),
                // Left face
                new(0,0), new(1,0), new(0,1), new(1,1),
                // Right face
                new(0,0), new(1,0), new(0,1), new(1,1),
            };
            uint[] indices = {
                0,1,2, 2,1,3,     // Front
                4,5,6, 6,5,7,     // Back
                8,9,10, 10,9,11,  // Top
                12,13,14, 14,13,15, // Bottom
                16,17,18, 18,17,19, // Left
                20,21,22, 22,21,23, // Right
            };
            var mesh = new Mesh(device, verts, norms, uvs, indices);
            mesh.BoundingBox = new BoundingBox(new Vector3(-s, -s, -s), new Vector3(s, s, s));
            mesh.MeshParts.Add(new MeshPart { NumIndices = indices.Length, BoundingBox = mesh.BoundingBox, BoundingSphere = mesh.LocalBoundingSphere });
            return mesh;
        }
        
        public static Mesh CreateSphere(GraphicsDevice device, float radius, int slices, int stacks)
        {
            int vertCount = (slices + 1) * (stacks + 1);
            var verts = new Vector3[vertCount];
            var norms = new Vector3[vertCount];
            var uvs = new Vector2[vertCount];
            int vi = 0;
            for (int stack = 0; stack <= stacks; stack++)
            {
                float phi = MathF.PI * stack / stacks;
                for (int slice = 0; slice <= slices; slice++)
                {
                    float theta = 2 * MathF.PI * slice / slices;
                    float x = MathF.Sin(phi) * MathF.Cos(theta);
                    float y = MathF.Cos(phi);
                    float z2 = MathF.Sin(phi) * MathF.Sin(theta);
                    norms[vi] = new Vector3(x, y, z2);
                    verts[vi] = norms[vi] * radius;
                    uvs[vi] = new Vector2((float)slice / slices, (float)stack / stacks);
                    vi++;
                }
            }
            int idxCount = slices * stacks * 6;
            var indices = new uint[idxCount];
            int ii = 0;
            for (int stack = 0; stack < stacks; stack++)
            {
                for (int slice = 0; slice < slices; slice++)
                {
                    uint a = (uint)(stack * (slices + 1) + slice);
                    uint b = a + 1;
                    uint c = (uint)((stack + 1) * (slices + 1) + slice);
                    uint d = c + 1;
                    indices[ii++] = a; indices[ii++] = b; indices[ii++] = c;
                    indices[ii++] = b; indices[ii++] = d; indices[ii++] = c;
                }
            }
            var mesh = new Mesh(device, verts, norms, uvs, indices);
            mesh.BoundingBox = new BoundingBox(new Vector3(-radius, -radius, -radius), new Vector3(radius, radius, radius));
            mesh.MeshParts.Add(new MeshPart { NumIndices = indices.Length, BoundingBox = mesh.BoundingBox, BoundingSphere = mesh.LocalBoundingSphere });
            return mesh;
        }

        public static Mesh CreateQuad(GraphicsDevice device)
        {
            float size = 1.0f;
            Vector3[] verts = {
                new(-size, size, 0), new(size, size, 0),
                new(-size,-size, 0), new(size,-size, 0)
            };
            Vector3[] norms = { Vector3.UnitZ, Vector3.UnitZ, Vector3.UnitZ, Vector3.UnitZ };
            Vector2[] uvs = { new(0,0), new(1,0), new(0,1), new(1,1) };
            uint[] indices = { 0, 1, 2, 2, 1, 3 };
            var mesh = new Mesh(device, verts, norms, uvs, indices);
            mesh.BoundingBox = new BoundingBox(new Vector3(-size, -size, 0), new Vector3(size, size, 0));
            mesh.MeshParts.Add(new MeshPart { NumIndices = indices.Length, BoundingBox = mesh.BoundingBox, BoundingSphere = mesh.LocalBoundingSphere });
            return mesh;
        }

        /// <summary>
        /// Create a cylinder along the Y axis from y=0 to y=height.
        /// </summary>
        public static Mesh CreateCylinder(GraphicsDevice device, float radius, float height, int slices)
        {
            int vertCount = (slices + 1) * 2;
            var verts = new Vector3[vertCount];
            var norms = new Vector3[vertCount];
            var uvs = new Vector2[vertCount];

            for (int i = 0; i <= slices; i++)
            {
                float theta = 2 * MathF.PI * i / slices;
                float x = MathF.Cos(theta) * radius;
                float z = MathF.Sin(theta) * radius;
                var normal = Vector3.Normalize(new Vector3(x, 0, z));

                // Bottom ring
                verts[i] = new Vector3(x, 0, z);
                norms[i] = normal;
                uvs[i] = new Vector2((float)i / slices, 0);

                // Top ring
                verts[i + slices + 1] = new Vector3(x, height, z);
                norms[i + slices + 1] = normal;
                uvs[i + slices + 1] = new Vector2((float)i / slices, 1);
            }

            var indices = new uint[slices * 6];
            int ii = 0;
            for (int i = 0; i < slices; i++)
            {
                uint bl = (uint)i;
                uint br = (uint)(i + 1);
                uint tl = (uint)(i + slices + 1);
                uint tr = (uint)(i + slices + 2);
                indices[ii++] = bl; indices[ii++] = tl; indices[ii++] = br;
                indices[ii++] = br; indices[ii++] = tl; indices[ii++] = tr;
            }

            var mesh = new Mesh(device, verts, norms, uvs, indices);
            mesh.BoundingBox = new BoundingBox(new Vector3(-radius, 0, -radius), new Vector3(radius, height, radius));
            mesh.MeshParts.Add(new MeshPart { NumIndices = indices.Length, BoundingBox = mesh.BoundingBox, BoundingSphere = mesh.LocalBoundingSphere });
            return mesh;
        }

        /// <summary>
        /// An open tube along the Y axis from y=0 to y=height for effects (vfx.fx): <paramref name="radiusBottom"/>
        /// at its foot, <paramref name="radiusTop"/> at its head (0 = a cone), <paramref name="rings"/> rows of
        /// quads along it so the vertex shader can bend it (a pulse swelling it needs a few rows per pulse length).
        /// U runs once round it (0..1, the seam's vertices doubled), V from 0 at the foot to 1 at the head. Normals
        /// point out of the side, tilted with the taper.
        /// </summary>
        public static Mesh CreateTube(GraphicsDevice device, float radiusBottom, float radiusTop, float height, int slices, int rings)
        {
            slices = Math.Max(slices, 3);
            rings = Math.Max(rings, 1);
            int columns = slices + 1;
            var verts = new Vector3[columns * (rings + 1)];
            var norms = new Vector3[verts.Length];
            var uvs = new Vector2[verts.Length];

            // The side's slope: radius lost per metre of height
            float slope = height > 0f ? (radiusBottom - radiusTop) / height : 0f;
            for (int r = 0; r <= rings; r++)
            {
                float v = (float)r / rings;
                float radius = radiusBottom + (radiusTop - radiusBottom) * v;
                for (int s = 0; s <= slices; s++)
                {
                    float theta = 2 * MathF.PI * s / slices;
                    float x = MathF.Cos(theta), z = MathF.Sin(theta);
                    int i = r * columns + s;
                    verts[i] = new Vector3(x * radius, height * v, z * radius);
                    norms[i] = Vector3.Normalize(new Vector3(x, slope, z));
                    uvs[i] = new Vector2((float)s / slices, v);
                }
            }

            var indices = new uint[slices * rings * 6];
            int ii = 0;
            for (int r = 0; r < rings; r++)
            {
                for (int s = 0; s < slices; s++)
                {
                    uint bl = (uint)(r * columns + s), br = bl + 1;
                    uint tl = bl + (uint)columns, tr = tl + 1;
                    indices[ii++] = bl; indices[ii++] = tl; indices[ii++] = br;
                    indices[ii++] = br; indices[ii++] = tl; indices[ii++] = tr;
                }
            }

            float wide = MathF.Max(radiusBottom, radiusTop);
            var mesh = new Mesh(device, verts, norms, uvs, indices);
            mesh.BoundingBox = new BoundingBox(new Vector3(-wide, 0, -wide), new Vector3(wide, height, wide));
            mesh.MeshParts.Add(new MeshPart { NumIndices = indices.Length, BoundingBox = mesh.BoundingBox, BoundingSphere = mesh.LocalBoundingSphere });
            return mesh;
        }

        /// <summary>
        /// Create a cone along the Y axis from y=0 (base) to y=height (tip).
        /// </summary>
        public static Mesh CreateCone(GraphicsDevice device, float radius, float height, int slices)
        {
            // Vertices: base ring + tip + base center
            int vertCount = slices + 2;
            var verts = new Vector3[vertCount];
            var norms = new Vector3[vertCount];
            var uvs = new Vector2[vertCount];

            // Slope normal factor
            float slopeLen = MathF.Sqrt(radius * radius + height * height);
            float ny = radius / slopeLen;
            float nr = height / slopeLen;

            for (int i = 0; i < slices; i++)
            {
                float theta = 2 * MathF.PI * i / slices;
                float x = MathF.Cos(theta);
                float z = MathF.Sin(theta);
                verts[i] = new Vector3(x * radius, 0, z * radius);
                norms[i] = Vector3.Normalize(new Vector3(x * nr, ny, z * nr));
                uvs[i] = new Vector2((float)i / slices, 0);
            }

            // Tip vertex
            verts[slices] = new Vector3(0, height, 0);
            norms[slices] = Vector3.UnitY;
            uvs[slices] = new Vector2(0.5f, 1);

            // Base center
            verts[slices + 1] = Vector3.Zero;
            norms[slices + 1] = -Vector3.UnitY;
            uvs[slices + 1] = new Vector2(0.5f, 0);

            // Side triangles + base triangles
            var indices = new uint[slices * 6];
            int ii = 0;
            uint tipIdx = (uint)slices;
            uint centerIdx = (uint)(slices + 1);
            for (int i = 0; i < slices; i++)
            {
                uint cur = (uint)i;
                uint next = (uint)((i + 1) % slices);
                // Side
                indices[ii++] = cur; indices[ii++] = tipIdx; indices[ii++] = next;
                // Base
                indices[ii++] = next; indices[ii++] = centerIdx; indices[ii++] = cur;
            }

            var mesh = new Mesh(device, verts, norms, uvs, indices);
            mesh.BoundingBox = new BoundingBox(new Vector3(-radius, 0, -radius), new Vector3(radius, height, radius));
            mesh.MeshParts.Add(new MeshPart { NumIndices = indices.Length, BoundingBox = mesh.BoundingBox, BoundingSphere = mesh.LocalBoundingSphere });
            return mesh;
        }

        /// <summary>
        /// Load an OBJ file from disk. Supports v/vn/vt/f (v/vt/vn format) and g groups as MeshParts.
        /// Ported from Apex OBJReader.
        /// </summary>
        public static Mesh LoadOBJ(GraphicsDevice device, string path, float scale = 1f)
        {
            var culture = System.Globalization.CultureInfo.InvariantCulture;
            string data = System.IO.File.ReadAllText(path);
            string[] lines = data.Split(new[] { "\r\n", "\n" }, StringSplitOptions.RemoveEmptyEntries);

            var positions = new List<Vector3>();
            var normals = new List<Vector3>();
            var uvs = new List<Vector2>();

            var vertexList = new List<Vector3>();
            var normalList = new List<Vector3>();
            var uvList = new List<Vector2>();
            var indexList = new List<uint>();

            var parts = new List<MeshPart>();
            var part = new MeshPart();
            parts.Add(part);

            int newVertices = 0;
            int baseIndex = 0;
            var hashMap = new Dictionary<string, int>();

            var min = new Vector3(float.MaxValue);
            var max = new Vector3(float.MinValue);

            foreach (string line in lines)
            {
                if (line.Length == 0) continue;
                string[] cl = line.Split(new[] { ' ' }, StringSplitOptions.RemoveEmptyEntries);

                if (line.StartsWith("v "))
                {
                    var pos = new Vector3(
                        float.Parse(cl[1], culture),
                        float.Parse(cl[2], culture),
                        float.Parse(cl[3], culture)) * scale;
                    positions.Add(pos);
                    min = Vector3.Min(min, pos);
                    max = Vector3.Max(max, pos);
                }
                else if (line.StartsWith("vn "))
                {
                    normals.Add(new Vector3(
                        float.Parse(cl[1], culture),
                        float.Parse(cl[2], culture),
                        float.Parse(cl[3], culture)));
                }
                else if (line.StartsWith("vt "))
                {
                    uvs.Add(new Vector2(
                        float.Parse(cl[1], culture),
                        float.Parse(cl[2], culture)));
                }
                else if (line.StartsWith("g "))
                {
                    baseIndex += part.NumIndices;
                    part = new MeshPart { BaseIndex = baseIndex, Name = line.Substring(2) };
                    parts.Add(part);
                }
                else if (line.StartsWith("f "))
                {
                    int num = cl.Length - 1;
                    var vertHash = new List<string>(num);

                    for (int i = 1; i < cl.Length; i++)
                    {
                        string[] tri = cl[i].Split('/');
                        int pv = int.Parse(tri[0]) - 1;
                        int pvt = tri.Length > 1 && tri[1].Length > 0 ? int.Parse(tri[1]) - 1 : 0;
                        int pvn = tri.Length > 2 ? int.Parse(tri[2]) - 1 : 0;

                        string hash = $"{pv}_{pvt}_{pvn}";
                        vertHash.Add(hash);

                        if (!hashMap.ContainsKey(hash))
                        {
                            hashMap[hash] = newVertices;
                            vertexList.Add(positions[pv]);
                            normalList.Add(pvn < normals.Count ? normals[pvn] : Vector3.UnitY);
                            uvList.Add(pvt < uvs.Count ? uvs[pvt] : Vector2.Zero);
                            newVertices++;
                        }
                    }

                    if (num == 3)
                    {
                        indexList.Add((uint)hashMap[vertHash[2]]);
                        indexList.Add((uint)hashMap[vertHash[0]]);
                        indexList.Add((uint)hashMap[vertHash[1]]);
                        part.NumIndices += 3;
                    }
                    else if (num == 4)
                    {
                        indexList.Add((uint)hashMap[vertHash[2]]);
                        indexList.Add((uint)hashMap[vertHash[3]]);
                        indexList.Add((uint)hashMap[vertHash[0]]);
                        indexList.Add((uint)hashMap[vertHash[2]]);
                        indexList.Add((uint)hashMap[vertHash[0]]);
                        indexList.Add((uint)hashMap[vertHash[1]]);
                        part.NumIndices += 6;
                    }
                    else if (num > 4)
                    {
                        for (int r = 0; r < num - 2; r++)
                        {
                            indexList.Add((uint)hashMap[vertHash[0]]);
                            indexList.Add((uint)hashMap[vertHash[r + 1]]);
                            indexList.Add((uint)hashMap[vertHash[r + 2]]);
                            part.NumIndices += 3;
                        }
                    }
                }
            }

            // Remove empty parts
            parts.RemoveAll(p => p.NumIndices <= 0);

            var mesh = new Mesh(device, vertexList.ToArray(), normalList.ToArray(), uvList.ToArray(), indexList.ToArray());
            mesh.BoundingBox = new BoundingBox(min, max);
            mesh.MeshParts.AddRange(parts);
            return mesh;
        }

    }
}
