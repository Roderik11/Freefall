using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Freefall.Base;
using Freefall.Components;
using Vortice.Direct3D;
using Vortice.Direct3D12;

namespace Freefall.Graphics
{
    /// <summary>
    /// Simulates and draws every <see cref="ParticleEmitter"/> from one shared GPU pool.
    ///
    /// The pool is cut into chunks of <see cref="ChunkSize"/> slots (one compute thread group); an emitter
    /// owns a contiguous run of chunks sized from EmitRate x Lifetime and uses it as a ring: each frame
    /// the CPU advances a cursor and the slots under it respawn. No dead list, no per-emitter buffers.
    ///
    /// Per frame: this system (UpdateGroup, after scripts) builds one table row per emitter.
    /// <see cref="ParticleRenderSystem"/> (RenderGroup) uploads the table and enqueues, per rendered view,
    /// a cull dispatch (emitter bounds vs frustum + Hi-Z), one simulate dispatch over the whole pool
    /// that also appends live particles of visible emitters to a draw list, and one indirect draw per
    /// render mode. See .agent/knowledge/rendering_engine/features/particles.md.
    /// </summary>
    [UpdateInEditor]
    [ClientOnly]
    public sealed class ParticleSystem : EntitySystem
    {
        public const int ChunkSize = 256;           // = PARTICLE_CHUNK_SIZE
        private const uint NoEmitter = 0xFFFFFFFF;  // = PARTICLE_NO_EMITTER
        private const int MinPoolChunks = 64;
        private const int MaxPoolChunks = 16384;    // 4.2M particles
        private const int MaxEmitterChunks = 4096;  // 1M particles
        private const int RenderModeCount = 3;      // = PARTICLE_MODE_COUNT (the sprite modes)
        private const int DistortMode = 2;          // = PARTICLE_MODE_DISTORT
        private const int MeshMode = 3;             // = PARTICLE_MODE_MESH
        private const int MeshCascades = 8;         // = PARTICLE_MESH_CASCADES: room per particle in a cascade list
        private const int MeshArgsPerRow = 8;       // = PARTICLE_MESH_ARGS: the camera's DrawInstanced, then the cascades'
        private const int CoreStride = 32;          // ParticleCore
        private const int VisualStride = 16;        // ParticleVisual
        private const uint FlagReset = 1;           // = PARTICLE_FLAG_RESET
        private const uint FlagFlipbookRandom = 2;  // = PARTICLE_FLAG_FLIPBOOK_RANDOM
        private const uint FlagFlipbookBlend = 4;   // = PARTICLE_FLAG_FLIPBOOK_BLEND
        private const uint FlagLit = 8;             // = PARTICLE_FLAG_LIT
        private const uint FlagSurfMist = 16;       // = PARTICLE_FLAG_SURF_MIST
        private const uint FlagVolume = 32;         // = PARTICLE_FLAG_VOLUME
        private const uint FlagWrap = 64;           // = PARTICLE_FLAG_WRAP
        private const uint FlagCover = 128;         // = PARTICLE_FLAG_COVER
        private const uint FlagWater = 256;         // = PARTICLE_FLAG_WATER
        private const uint FlagPyro = 512;          // = PARTICLE_FLAG_PYRO
        private const uint FlagBubble = 1024;       // = PARTICLE_FLAG_BUBBLE

        /// <summary>
        /// The weather's wind (world space), set by <see cref="EnvironmentController"/>. Emitters take
        /// the share of it their <see cref="ParticleEmitter.WeatherWind"/> asks for.
        /// </summary>
        public static Vector3 WeatherWind;

        /// <summary>One table row. Must match struct ParticleEmitter in particle_common.hlsli.</summary>
        [StructLayout(LayoutKind.Sequential)]
        private struct EmitterRow
        {
            public Vector3 Position;       public float ParticleRadius;
            public Vector3 EmitDirection;  public float SpreadCos;
            public Vector3 Gravity;        public float Lifetime;
            public Vector3 ShapeExtents;   public float ShapeRadius;
            public Vector3 AxisX;          public float ConeTan;
            public Vector3 AxisY;          public float LifetimeRandomness;
            public Vector3 AxisZ;          public float SizeRandomness;
            public Vector3 Wind;           public float Drag;
            public Vector2 SpeedRange;     public float RotationRange;      public float Bounciness;
            public uint Shape;             public uint DirectionMode;       public uint EmitFromShell;      public uint CollisionMode;
            public uint CollisionResponse; public float PlaneHeight;        public float CollisionThickness; public uint RandomSeed;
            public uint FirstSlot;         public uint Capacity;            public uint EmitStart;          public uint EmitCount;
            public Vector4 ColorStart;
            public Vector4 ColorEnd;
            public Vector2 SizeStartEnd;   public float Aspect;             public float StretchFactor;
            public uint TextureIdx;        public uint FlipbookCols;        public uint FlipbookRows;       public uint FlipbookFrameCount;
            public float FlipbookAnimSpeed; public uint BillboardMode;      public uint SoftEnabled;        public float SoftRange;
            public Vector3 BoundsCenter;   public float BoundsRadius;
            public uint RenderMode;        public uint Flags;               public float Intensity;         public float FadeInRate;
            public float Turbulence;       public float TurbulenceFrequency; public float WindLean;         public float Follow;
            public Vector3 Carry;          public float PivotX;
            public Vector3 LeanWind;       public float PivotY;
            public float ForwardScatter;   public float MultipleScattering; public float PyroFire;          public float PyroTemperature;
            public uint MotionTextureIdx;  public float MotionStrength;     public uint Jets;               public float JetSpreadCos;
            public Vector3 Inherit;        public uint Places;              // its places this frame (BurstAt): first row in bits 0-23, count in 24-31
            public Vector3 MeshCenter;     public uint MeshList;            // Mesh mode: the mesh's centre / its run of the mesh lists
            public uint MeshVertices;      public float ShrinkRate;         public uint DistortShape;       public float DistortAirSize;
            public float DistortStrength;  public float DistortRise;        public float DistortRoughness;  public float DistortPad;
        }

        /// <summary>A burst's place this frame (ParticleEmitter.BurstAt). Must match struct BurstPlace in particle_common.hlsli.</summary>
        [StructLayout(LayoutKind.Sequential)]
        private struct PlaceRow
        {
            public Vector3 Position;       public uint Begin;               // where its particles sit in the frame's emission
            public Quaternion Rotation;
            public Vector3 Velocity;       public uint End;                 // what they inherit (InheritVelocity × what threw them)
        }

        /// <summary>Everything the system keeps per emitter. The component itself only holds authored data.</summary>
        private sealed class Entry
        {
            public ParticleEmitter Emitter = null!;
            public int FirstChunk = -1;
            public int ChunkCount;
            public uint Cursor;          // next ring slot to respawn
            public float Accumulator;    // fractional particles carried to the next frame
            public uint Frame;
            public bool Reset;           // its chunks hold another emitter's particles
            public long ResetSerial;
            public bool PoolFull;
            public float OutFor;         // seconds it has been disabled
            public bool Asleep;          // disabled and its particles gone: its last row stands (OnEnabledChanged wakes it)

            // Derived values, recomputed only when their source changes (no trig per emitter per frame)
            public float SpreadAngle = float.NaN;
            public float ConeAngle = float.NaN;
            public Vector3 EmitDirection = new(float.NaN);
            public float SpreadCos;
            public float ConeTan;
            public Vector3 Direction;
            public float JetSpread = float.NaN;
            public float JetSpreadCos;

            // Moving emitters (FollowEmitter): live particles have been carried along as far as CarriedTo,
            // where the emitter was in the last row a simulate ran with. RowPosition / RowSerial: the last
            // row written, which may never be simulated (a frame that is not rendered).
            public Vector3 CarriedTo = new(float.NaN);
            public Vector3 RowPosition;
            public long RowSerial = -1;
            public Vector3 LastPosition = new(float.NaN);
            public Vector3 Velocity;     // smoothed, m/s: a flame leans from it, a trail widens the bounds
            public Vector3 Lean;         // the spring a followed flame leans by (m/s of wind), and its rate
            public Vector3 LeanRate;

            // Bursts at places of their own (BurstAt): the box round the places whose particles may still live and until
            // when (the system's clock), and until when what it let go at its own place may (the box leaves it out after)
            public Vector3 PlaceMin, PlaceMax;
            public double PlaceUntil = -1.0, OwnUntil = -1.0;
            public float PlaceSpeed;     // the fastest velocity given at those places (|x|+|y|+|z|): they drift that far
            public List<ParticleEmitter.Place> SparePlaces = [];

            // Mesh mode (RenderMode Mesh), as of its last row: the mesh's parts it draws (its first LOD's), each part's
            // registry id and indices, the most of them, its centre and radius about it; what it draws with
            public bool IsMesh;
            public Mesh? DrawnMesh;
            public int[] PartIds = [];
            public int[] PartIndices = [];
            public uint MeshVertices;
            public Vector3 MeshCenter;
            public float MeshRadius;
            public float PartRadius;     // the largest part's radius about its own centre (MeshVariants)
            public bool Variants;        // MeshVariants: each particle one of the parts
            public Material? DrawMaterial;
            public Material? WarnedMaterial;
            public int Row;              // its row (= the emitter's SystemIndex) in the frame's mesh draws
        }

        // The lean spring of a followed flame: about 1.6 swings a second, a third of critical damping,
        // so it swings past once or twice and settles. LeanGiveWay (m/s, |x|+|y|+|z|): the lean grows
        // ever slower past it.
        private const float LeanStiffness = 100f, LeanDamping = 6f, LeanGiveWay = 6f;

        private readonly List<Entry> _entries = [];
        private EmitterRow[] _rows = new EmitterRow[64];
        private int _rowCount;
        private PlaceRow[] _placeRows = new PlaceRow[64];
        private int _placeCount;
        private double _clock;            // seconds of particle time (Time.Delta summed): when places' particles have died
        private readonly int[] _modeCount = new int[RenderModeCount];

        // Mesh emitters this frame: the awake ones drawn (their particles are simulated and listed in the opaque pass), the
        // mesh lists' length (every mesh emitter's capacity), the chunks their phase dispatches over
        private readonly List<Entry> _meshDraws = [];
        private int _meshSlots;
        private int _meshChunkStart, _meshChunkEnd;
        private int _uploadedMeshChunkStart, _uploadedMeshChunkEnd, _uploadedMeshDraws;
        private bool _anyDepthCollision;
        private bool _anyVolumetric;     // some Lit emitter is Volumetric: the near fog volume takes its particles
        private bool _anyWeather;        // some sprite emitter stops under cover or is born on the ground: the sea field is made
        private bool _anyRain;           // some Water weather emitter is emitting (drops, splashes): they strike the water (RainImpacts)

        /// <summary>Points a side of the sea's field round the camera (particle_compute.hlsl SEA_FIELD_CELLS).</summary>
        private const int SeaFieldCells = 128;

        /// <summary>Metres between its points (SEA_FIELD_CELL): 64 m across, the weather's boxes (±12, ±20 m) inside it.</summary>
        private const float SeaFieldCell = 0.5f;

        // Chunk allocator: free runs sorted by start
        private readonly List<(int Start, int Count)> _free = [];
        private int _chunkCapacity;
        private int _highWater;   // chunks up to here are dispatched

        // Which gather the GPU has seen (Reset flags must survive frames that were never rendered)
        private long _gatherSerial;
        private long _uploadedSerial;
        private long _simulatedSerial = -1;

        // GPU
        private StreamingBuffer<EmitterRow>? _emitters;
        private StreamingBuffer<PlaceRow>? _places;
        private StreamingBuffer<uint>? _chunkMap;
        private GraphicsBuffer? _core;
        private GraphicsBuffer? _visual;
        private GraphicsBuffer? _drawList;     // _poolSlots entries per render mode
        private GraphicsBuffer? _drawArgs;     // 4 uints per render mode
        private GraphicsBuffer? _visibility;   // one uint per emitter row
        private GraphicsBuffer? _meshArgs;     // MeshArgsPerRow uints per emitter row (mesh emitters' draws)
        private GraphicsBuffer? _meshList;     // the camera's mesh lists: pool slots, every mesh emitter's run
        private GraphicsBuffer? _meshShadow;   // the cascades' (cascade << 29 | slot), MeshCascades per slot of a run
        private GraphicsBuffer? _seaField;     // the sea's height round the camera, SeaFieldCells² floats (CSSeaField)
        private int _meshListSlots;
        private bool _meshReady;               // the mesh phase ran in this view: its cascade lists may be drawn
        private int _meshSimulatedTick = -1;
        private GraphicsBuffer?[] _frameConstants = new GraphicsBuffer?[CommandBuffer.FrameCount];
        private int _poolSlots;

        // b1 ParticleFrame in particle_compute.hlsl, field for field; written by the view that simulates
        [StructLayout(LayoutKind.Sequential)]
        private struct FrameData
        {
            public Matrix4x4 CollisionViewProjection;   // the one the depth G-buffer was drawn with
            public Matrix4x4 ShelterViewProjection;     // SkyCapture.Shelter: world → the top-down capture
            public uint ShelterDepth, ShelterSlice, TerrainPages; public float TerrainMaxHeight;
            public Vector3 TerrainOrigin; public uint BurstPlaces;    // StructuredBuffer<BurstPlace>: this frame's places (BurstAt)
            public Vector2 TerrainSize; public uint WaterSlice; public float SnowDrift;   // SkyCapture.Water: the lakes' and rivers' slice; Weather.SnowDrift (SnowEdge)
        }

        // Pool contents still to be copied into the grown buffers
        private GraphicsBuffer? _copyCore;
        private GraphicsBuffer? _copyVisual;
        private int _copySlots;

        private ComputeShader? _compute;
        private int _kCull, _kSimulate, _kMeshShadow, _kSeaField, _kRainClear;
        private Effect? _drawEffect;
        private Material? _drawMaterial;
        private ID3D12DescriptorHeap[]? _heaps;
        private bool _failed;

        private int _preparedTick = -1;
        private bool _prepared;
        private int _simulatedTick = -1;
        private bool _drawReady;
        private bool _distortReady;       // the same, until the Distortion pass at the view's end
        private int _uploadedRows;
        private int _uploadedHighWater;

        /// <summary>Emitters currently registered.</summary>
        public int EmitterCount => _entries.Count;

        /// <summary>Pool slots handed out to emitters (the simulate dispatch covers up to the highest one).</summary>
        public int AllocatedSlots { get; private set; }

        /// <summary>Slots the GPU pool can hold.</summary>
        public int PoolSlots => _poolSlots;

        /// <summary>
        /// The pool as the last simulation left it (it runs in the transparent pass, after the near fog volume: a frame
        /// old), for the volume's injection of Volumetric emitters (VolumetricFog). False when no emitter is Volumetric or
        /// the pool is being regrown (its copy runs later in the frame: one frame without them).
        /// </summary>
        internal bool VolumeSources(ID3D12GraphicsCommandList cmd, out uint core, out uint visual, out uint emitters,
            out uint chunkMap, out uint slots)
        {
            core = visual = emitters = chunkMap = slots = 0;
            if (!_anyVolumetric || _core == null || _visual == null || _emitters == null || _chunkMap == null
                || _copyCore != null || _uploadedHighWater == 0)
                return false;
            _core.Transition(cmd, ResourceStates.NonPixelShaderResource);
            _visual.Transition(cmd, ResourceStates.NonPixelShaderResource);
            core = _core.SrvIndex;
            visual = _visual.SrvIndex;
            emitters = _emitters.SrvIndex;
            chunkMap = _chunkMap.SrvIndex;
            slots = (uint)Math.Min(_uploadedHighWater * ChunkSize, _poolSlots);
            return true;
        }

        // ────────────── Emitter registration ──────────────

        protected internal override void Initialize()
        {
            if (Unsafe.SizeOf<EmitterRow>() != 448)
                throw new InvalidOperationException("EmitterRow must match struct ParticleEmitter in particle_common.hlsli (448 bytes)");

            ComponentCache<ParticleEmitter>.Added += OnAdded;
            ComponentCache<ParticleEmitter>.Removed += OnRemoved;

            foreach (var emitter in ComponentCache<ParticleEmitter>.All)
                OnAdded(emitter);
        }

        protected internal override void Destroy()
        {
            ComponentCache<ParticleEmitter>.Added -= OnAdded;
            ComponentCache<ParticleEmitter>.Removed -= OnRemoved;
        }

        private void OnAdded(ParticleEmitter emitter)
        {
            if (emitter.SystemIndex >= 0) return;
            emitter.SystemIndex = _entries.Count;
            _entries.Add(new Entry { Emitter = emitter });
        }

        private void OnRemoved(ParticleEmitter emitter)
        {
            int index = emitter.SystemIndex;
            if (index >= 0 && index < _entries.Count && _entries[index].Emitter == emitter)
                RemoveEntry(index);
        }

        private void RemoveEntry(int index)
        {
            var entry = _entries[index];
            ReleaseChunks(entry);
            entry.Emitter.SystemIndex = -1;

            int last = _entries.Count - 1;
            if (index != last)
            {
                // The last entry takes the freed row: its chunks have to name the new row
                var moved = _entries[last];
                _entries[index] = moved;
                moved.Emitter.SystemIndex = index;
                MapChunks(moved, (uint)index);
                if (last < _rows.Length) _rows[index] = _rows[last];
            }
            _entries.RemoveAt(last);
        }

        // ────────────── Chunk allocation ──────────────

        private static int ChunksFor(ParticleEmitter emitter)
        {
            // Most particles alive at once, plus headroom for the frame-sized emission steps
            float life = MathF.Max(0.01f, emitter.Lifetime) * (1f + Math.Clamp(emitter.LifetimeRandomness, 0f, 1f));
            float slots = MathF.Min(MathF.Max(0f, emitter.EmitRate) * life * 1.05f + Math.Max(0, emitter.BurstRoom) + 16f,
                MaxEmitterChunks * (float)ChunkSize);
            return Math.Clamp((int)MathF.Ceiling(slots / ChunkSize), 1, MaxEmitterChunks);
        }

        private void Reallocate(Entry entry, int index, int chunks)
        {
            ReleaseChunks(entry);

            int start = AllocateChunks(chunks);
            if (start < 0)
            {
                if (!entry.PoolFull)
                    Debug.LogWarning("ParticleSystem", $"Particle pool is full ({MaxPoolChunks * ChunkSize} particles): '{entry.Emitter.Entity?.Name}' emits nothing");
                entry.PoolFull = true;
                return;
            }

            entry.PoolFull = false;
            entry.FirstChunk = start;
            entry.ChunkCount = chunks;
            entry.Cursor = 0;
            entry.Reset = true;
            entry.ResetSerial = _gatherSerial;
            AllocatedSlots += chunks * ChunkSize;
            _highWater = Math.Max(_highWater, start + chunks);
            MapChunks(entry, (uint)index);
        }

        private void ReleaseChunks(Entry entry)
        {
            if (entry.ChunkCount == 0) return;

            MapChunks(entry, NoEmitter);
            FreeChunks(entry.FirstChunk, entry.ChunkCount);
            AllocatedSlots -= entry.ChunkCount * ChunkSize;
            entry.FirstChunk = -1;
            entry.ChunkCount = 0;

            _highWater = 0;
            foreach (var other in _entries)
                _highWater = Math.Max(_highWater, other.FirstChunk + other.ChunkCount);
        }

        private void MapChunks(Entry entry, uint row)
        {
            for (int c = 0; c < entry.ChunkCount; c++)
                _chunkMap!.Set(entry.FirstChunk + c, row);
        }

        private int AllocateChunks(int count)
        {
            while (true)
            {
                for (int i = 0; i < _free.Count; i++)
                {
                    var (start, free) = _free[i];
                    if (free < count) continue;

                    if (free == count) _free.RemoveAt(i);
                    else _free[i] = (start + count, free - count);
                    return start;
                }

                if (_chunkCapacity >= MaxPoolChunks) return -1;

                // Grow: the new chunks join the free list, the GPU buffers follow in PrepareFrame
                int old = _chunkCapacity;
                _chunkCapacity = Math.Min(MaxPoolChunks, Math.Max(MinPoolChunks, old * 2));

                _chunkMap ??= new StreamingBuffer<uint>(Engine.Device, MinPoolChunks);
                _chunkMap.EnsureCapacity(_chunkCapacity);
                for (int c = old; c < _chunkCapacity; c++)
                    _chunkMap.Set(c, NoEmitter);

                FreeChunks(old, _chunkCapacity - old);
            }
        }

        private void FreeChunks(int start, int count)
        {
            int i = 0;
            while (i < _free.Count && _free[i].Start < start) i++;
            _free.Insert(i, (start, count));

            if (i + 1 < _free.Count && _free[i].Start + _free[i].Count == _free[i + 1].Start)
            {
                _free[i] = (_free[i].Start, _free[i].Count + _free[i + 1].Count);
                _free.RemoveAt(i + 1);
            }

            if (i > 0 && _free[i - 1].Start + _free[i - 1].Count == _free[i].Start)
            {
                _free[i - 1] = (_free[i - 1].Start, _free[i - 1].Count + _free[i].Count);
                _free.RemoveAt(i);
            }
        }

        // ────────────── Gather (UpdateGroup, after scripts) ──────────────

        public override void Update()
        {
            // An emitter destroyed before its Added notification never gets a Removed one
            for (int i = _entries.Count - 1; i >= 0; i--)
            {
                var emitter = _entries[i].Emitter;
                if (emitter.IsDestroyed && !emitter.Announced)
                    RemoveEntry(i);
            }

            int count = _entries.Count;
            if (_rows.Length < count)
                Array.Resize(ref _rows, Math.Max(count, _rows.Length * 2));

            _gatherSerial++;
            _anyDepthCollision = false;
            _anyVolumetric = false;
            _anyWeather = false;
            _anyRain = false;
            Array.Clear(_modeCount);

            float dt = (float)Time.Delta;
            _clock += dt;
            _placeCount = 0;
            _meshDraws.Clear();
            _meshSlots = 0;
            _meshChunkStart = int.MaxValue;
            _meshChunkEnd = 0;
            for (int i = 0; i < count; i++)
            {
                var entry = _entries[i];
                bool awake = !entry.Asleep || entry.Emitter.BurstOwed;
                if (awake)
                    BuildRow(entry, i, ref _rows[i], dt);

                // A mesh emitter's run of the mesh lists, asleep or not (its standing row names it); the awake ones are
                // simulated and drawn in the opaque pass (RenderMeshes)
                if (entry.IsMesh)
                {
                    _rows[i].MeshList = (uint)_meshSlots;
                    _meshSlots += entry.ChunkCount * ChunkSize;
                    if (awake && entry.ChunkCount > 0)
                    {
                        _meshChunkStart = Math.Min(_meshChunkStart, entry.FirstChunk);
                        _meshChunkEnd = Math.Max(_meshChunkEnd, entry.FirstChunk + entry.ChunkCount);
                        if (entry.PartIds.Length > 0 && entry.DrawMaterial != null)
                        {
                            entry.Row = i;
                            _meshDraws.Add(entry);
                            entry.DrawMaterial.Touch();     // its textures on the GPU while it draws (Material.OnDemand)
                        }
                    }
                }
            }
            if (_meshChunkEnd == 0) _meshChunkStart = 0;

            _rowCount = count;
        }

        /// <summary>
        /// A mesh emitter's mesh and material, looked at again when they change: its first LOD's parts with their registry
        /// ids and indices, its centre and radius, and the material (one with the pass Particles, else the default).
        /// </summary>
        private static void SyncMesh(Entry entry, ParticleEmitter e)
        {
            var mesh = e.Mesh;
            if (mesh != entry.DrawnMesh || (mesh != null && entry.PartIds.Length == 0))
            {
                entry.DrawnMesh = mesh;
                entry.PartIds = [];
                entry.PartIndices = [];
                entry.MeshVertices = 0;
                entry.PartRadius = 0f;
                if (mesh != null && mesh.MeshParts.Count > 0)
                {
                    int[] parts;
                    if (mesh.LODs.Count > 0 && mesh.LODs[0].MeshPartIndices is { Length: > 0 } lod0) parts = lod0;
                    else
                    {
                        parts = new int[mesh.MeshParts.Count];
                        for (int p = 0; p < parts.Length; p++) parts[p] = p;
                    }
                    if (mesh.GetMeshPartId(parts[0]) < 0) mesh.RegisterMeshParts();
                    var ids = new List<int>(parts.Length);
                    var indices = new List<int>(parts.Length);
                    foreach (int p in parts)
                    {
                        if (p < 0 || p >= mesh.MeshParts.Count || !mesh.MeshParts[p].Enabled) continue;
                        int id = mesh.GetMeshPartId(p);
                        if (id < 0) continue;
                        ids.Add(id);
                        indices.Add(mesh.MeshParts[p].NumIndices);
                        entry.MeshVertices = Math.Max(entry.MeshVertices, (uint)mesh.MeshParts[p].NumIndices);
                        entry.PartRadius = Math.Max(entry.PartRadius, mesh.MeshParts[p].BoundingSphere.W);
                    }
                    entry.PartIds = [.. ids];
                    entry.PartIndices = [.. indices];
                    var sphere = mesh.LocalBoundingSphere;
                    entry.MeshCenter = new Vector3(sphere.X, sphere.Y, sphere.Z);
                    entry.MeshRadius = sphere.W;
                }
            }

            var material = e.MeshMaterial;
            if (material == null || !material.HasPass("Particles"))
            {
                if (material != null && entry.WarnedMaterial != material)
                {
                    entry.WarnedMaterial = material;
                    Debug.LogWarning("ParticleSystem", $"'{e.Entity?.Name}': material '{material.Name}' has no pass Particles " +
                        "(not the default gbuffer effect): its mesh particles draw with the default material");
                }
                material = Freefall.Assets.InternalAssets.DefaultMaterial;
            }
            entry.DrawMaterial = material;
        }

        /// <summary>
        /// An emitter was enabled or disabled (ParticleEmitter.OnEnabledChanged): one asleep is gathered again. A town's
        /// chimneys that are out cost the gather nothing once their smoke has gone.
        /// </summary>
        internal void EnabledChanged(ParticleEmitter emitter)
        {
            int index = emitter.SystemIndex;
            if (index < 0 || index >= _entries.Count || _entries[index].Emitter != emitter) return;
            var entry = _entries[index];
            entry.Asleep = false;
            entry.OutFor = 0f;
        }

        private void BuildRow(Entry entry, int index, ref EmitterRow row, float dt)
        {
            var e = entry.Emitter;

            // Destroyed or detached this frame (Removed arrives at the next wake-up): let its particles run out
            if (e.IsDestroyed || e.Entity == null)
            {
                row.EmitCount = 0;
                row.Flags = 0;
                return;
            }

            // Mesh mode: simulated and drawn in the opaque pass, its mesh's parts and material looked at when they change
            bool mesh = e.RenderMode == ParticleRenderMode.Mesh;
            entry.IsMesh = mesh;
            if (mesh) SyncMesh(entry, e);
            entry.Variants = mesh && e.MeshVariants && entry.PartIds.Length > 1;

            // Pool space follows the authored rate. Shrinking waits for a factor of two so a rate that
            // is being animated does not restart the emitter every frame.
            int wanted = ChunksFor(e);
            if (wanted > entry.ChunkCount || wanted * 2 < entry.ChunkCount)
                Reallocate(entry, index, wanted);

            // The GPU has killed the previous owner's particles once a simulate ran with the flag
            if (entry.Reset && _simulatedSerial >= entry.ResetSerial)
                entry.Reset = false;

            uint capacity = (uint)(entry.ChunkCount * ChunkSize);

            float rate = e.Enabled ? MathF.Max(0f, e.EmitRate) * MathF.Max(0f, e.EmitRateScale) : 0f;
            // Surf: its points are tried round the camera, ShapeExtents each way (particle_compute.hlsl spawn_surf), and
            // nothing is born where no wave breaks; with no surf anywhere in that box (inland, out at sea) none are tried
            if (rate > 0f && e.Shape == EmissionShape.Surf && Camera.Main is { } eye
                && !Freefall.Components.OceanRenderer.SurfNearDrawn(eye.Position, MathF.Max(e.ShapeExtents.X, e.ShapeExtents.Z)))
                rate = 0f;
            entry.Accumulator += rate * dt;
            uint emit = (uint)entry.Accumulator;
            entry.Accumulator -= emit;
            uint burst = (uint)Math.Max(0, e.TakeBurst());   // ParticleEmitter.Burst: let go of at once, enabled or not
            emit += burst;
            if (emit > capacity) emit = capacity;

            if (e.SpreadAngle != entry.SpreadAngle)
            {
                entry.SpreadAngle = e.SpreadAngle;
                entry.SpreadCos = MathF.Cos(Math.Clamp(e.SpreadAngle, 0f, 180f) * (MathF.PI / 180f));
            }
            if (e.JetSpread != entry.JetSpread)
            {
                entry.JetSpread = e.JetSpread;
                entry.JetSpreadCos = MathF.Cos(Math.Clamp(e.JetSpread, 0f, 45f) * (MathF.PI / 180f));
            }
            if (e.ConeAngle != entry.ConeAngle)
            {
                entry.ConeAngle = e.ConeAngle;
                entry.ConeTan = MathF.Tan(Math.Clamp(e.ConeAngle, 0f, 89f) * (MathF.PI / 180f));
            }
            if (e.EmitDirection != entry.EmitDirection)
            {
                entry.EmitDirection = e.EmitDirection;
                entry.Direction = e.EmitDirection.LengthSquared() > 1e-8f ? Vector3.Normalize(e.EmitDirection) : Vector3.UnitY;
            }

            var transform = e.Transform!;
            var position = transform.WorldPosition;
            var wind = e.WindOverride ?? e.Wind + WeatherWind * Math.Clamp(e.WeatherWind, 0f, 1f);
            float drag = MathF.Max(0f, e.Drag);
            float turbulence = MathF.Max(0f, e.Turbulence);
            float lifetime = MathF.Max(0.01f, e.Lifetime);
            float lifeRandom = Math.Clamp(e.LifetimeRandomness, 0f, 1f);
            float sizeRandom = Math.Clamp(e.SizeRandomness, 0f, 1f);
            float aspect = MathF.Max(0.01f, e.Aspect);
            float stretch = MathF.Max(0f, e.StretchFactor);
            float speedMin = MathF.Min(e.SpeedRange.X, e.SpeedRange.Y);
            float speedMax = MathF.Max(e.SpeedRange.X, e.SpeedRange.Y);
            // A mesh is simulated before the depth is drawn, and would meet its own surface in it: no depth collision
            var collision = mesh && e.CollisionMode == ParticleCollisionMode.Depth ? ParticleCollisionMode.None : e.CollisionMode;
            bool depthCollision = collision == ParticleCollisionMode.Depth;
            _anyDepthCollision |= depthCollision;
            _anyVolumetric |= e.Volumetric && e.Lit && !mesh;
            _anyWeather |= !mesh && (e.StopUnderCover || e.Shape is EmissionShape.Ground or EmissionShape.SnowEdge);
            _anyRain |= !mesh && e.Enabled && e.Water && e.Lit && e.EmitRateScale > 0f && e.EmitRate > 0f
                && (e.StopUnderCover || e.Shape == EmissionShape.Ground);

            // A moving emitter. Its velocity, smoothed over about a tenth of a second (a hand's jitter
            // is not a wind), and how far its live particles are carried along this frame: from where
            // they were last carried to, in case frames went by that were never simulated.
            float follow = Math.Clamp(e.FollowEmitter, 0f, 1f);
            if (float.IsNaN(entry.LastPosition.X)) entry.Velocity = Vector3.Zero;
            else if (dt > 0f)
            {
                var moved = position - entry.LastPosition;
                if (MathF.Abs(moved.X) + MathF.Abs(moved.Y) + MathF.Abs(moved.Z) > 10f) entry.Velocity = Vector3.Zero;   // put somewhere else
                else entry.Velocity += (moved / dt - entry.Velocity) * MathF.Min(1f, dt * 10f);
            }
            entry.LastPosition = position;

            if (entry.RowSerial >= 0 && _simulatedSerial >= entry.RowSerial) entry.CarriedTo = entry.RowPosition;
            if (float.IsNaN(entry.CarriedTo.X)) entry.CarriedTo = position;
            var carry = follow > 0f ? (position - entry.CarriedTo) * follow : Vector3.Zero;
            entry.RowPosition = position;
            entry.RowSerial = _gatherSerial;
            float speed = MathF.Abs(entry.Velocity.X) + MathF.Abs(entry.Velocity.Y) + MathF.Abs(entry.Velocity.Z);

            // What the particles born now get of the emitter's own velocity (InheritVelocity): the told one, else the
            // measured; only the share FollowEmitter does not already carry them by
            float inheritShare = Math.Clamp(e.InheritVelocity, 0f, 1f) * (1f - follow);
            var inherit = inheritShare > 0f ? (e.Velocity ?? entry.Velocity) * inheritShare : Vector3.Zero;

            // Bursts at places of their own (ParticleEmitter.BurstAt): after what it lets go where it stands, each place's
            // run of the frame's emission, with the place's turn and velocity. The bounds grow over the places whose
            // particles may still live (and over its own place while what it let go there may)
            float placeLife = lifetime * (1f + lifeRandom);
            if (emit > 0) entry.OwnUntil = _clock + placeLife;
            uint places = 0;
            var taken = e.TakePlaces(entry.SparePlaces);
            if (taken != null)
            {
                int first = _placeCount;
                float placeInherit = Math.Clamp(e.InheritVelocity, 0f, 1f);
                for (int k = 0; k < taken.Count && k < 255 && emit < capacity; k++)
                {
                    var place = taken[k];
                    uint end = (uint)Math.Min((long)capacity, (long)emit + place.Count);
                    if (_placeCount == _placeRows.Length) Array.Resize(ref _placeRows, _placeRows.Length * 2);
                    var velocity = place.Velocity * placeInherit;
                    _placeRows[_placeCount++] = new PlaceRow
                    {
                        Position = place.Position, Begin = emit, Rotation = place.Rotation, Velocity = velocity, End = end,
                    };
                    float placeSpeed = MathF.Abs(velocity.X) + MathF.Abs(velocity.Y) + MathF.Abs(velocity.Z);
                    if (entry.PlaceUntil < _clock)
                    {
                        entry.PlaceMin = entry.PlaceMax = place.Position;
                        entry.PlaceSpeed = placeSpeed;
                    }
                    else
                    {
                        entry.PlaceMin = Vector3.Min(entry.PlaceMin, place.Position);
                        entry.PlaceMax = Vector3.Max(entry.PlaceMax, place.Position);
                        entry.PlaceSpeed = MathF.Max(entry.PlaceSpeed, placeSpeed);
                    }
                    entry.PlaceUntil = _clock + placeLife;
                    emit = end;
                }
                if (_placeCount > first) places = (uint)first | ((uint)(_placeCount - first) << 24);
                entry.SparePlaces = taken;   // emptied and handed back at the next take
            }

            // The wind a sprite leans in. One carried along leans back from the way it goes, but not at
            // once and not rigidly: the lean is a damped spring, a little late when the carrier sets off
            // and swinging past when it stops or turns, and it gives way less and less the faster the
            // carrier goes (a run does not lay the flame flat). An emitter that stays put leans in its
            // wind as it always did.
            var leanTarget = wind - entry.Velocity * follow;
            Vector3 leanWind;
            if (follow > 0f)
            {
                float step = MathF.Min(dt, 0.05f);
                var pull = (leanTarget - entry.Lean) * LeanStiffness - entry.LeanRate * LeanDamping;
                entry.LeanRate += pull * step;
                entry.Lean += entry.LeanRate * step;
                float l1 = MathF.Abs(entry.Lean.X) + MathF.Abs(entry.Lean.Y) + MathF.Abs(entry.Lean.Z);
                leanWind = entry.Lean / (1f + l1 / LeanGiveWay);
            }
            else
            {
                entry.Lean = leanWind = leanTarget;
                entry.LeanRate = Vector3.Zero;
            }

            // Bounds for culling, from |x|+|y|+|z| norms: a little loose, but no square roots.
            // Gravity moves a particle by up to g*L²/2, so the sphere sits a quarter of the way along.
            float life = lifetime * (1f + lifeRandom);
            float gravity = MathF.Abs(e.Gravity.X) + MathF.Abs(e.Gravity.Y) + MathF.Abs(e.Gravity.Z);
            float drift = drag > 0f ? (MathF.Abs(wind.X) + MathF.Abs(wind.Y) + MathF.Abs(wind.Z)) : 0f;
            // Turbulence pushes one way for a while at most: drag caps the speed it builds up
            drift += drag > 0f ? MathF.Min(turbulence / drag, 0.5f * turbulence * life) : 0.5f * turbulence * life;
            float topSpeed = MathF.Max(MathF.Abs(speedMin), MathF.Abs(speedMax))
                           + MathF.Abs(inherit.X) + MathF.Abs(inherit.Y) + MathF.Abs(inherit.Z);
            float shape = e.Shape switch
            {
                EmissionShape.Point => 0f,
                EmissionShape.Box => MathF.Abs(e.ShapeExtents.X) + MathF.Abs(e.ShapeExtents.Y) + MathF.Abs(e.ShapeExtents.Z),
                _ => MathF.Abs(e.ShapeRadius),
            };
            float size = MathF.Max(e.StartSize, e.EndSize) * (1f + sizeRandom);
            float particleRadius = 0.5f * size * (1f + aspect);
            float windLean = MathF.Max(0f, e.WindLean);
            if (mesh)   // turned about its centre (a variant about its part's): the sphere round it, scaled
                particleRadius = size * (entry.Variants ? entry.PartRadius : entry.MeshRadius);
            else if (e.BillboardMode == ParticleBillboardMode.VelocityStretched)
                particleRadius += 0.5f * stretch * (topSpeed + gravity * life + drift);
            else
            {
                particleRadius += size * (MathF.Abs(e.Pivot.X) + MathF.Abs(e.Pivot.Y) * aspect);
                if (windLean > 0f)   // 1.4: the lean wavers; a followed flame's old sprites lean up to 1.6 times as far
                    particleRadius += 1.4f * (1f + 0.6f * follow) * windLean * (MathF.Abs(leanWind.X) + MathF.Abs(leanWind.Y) + MathF.Abs(leanWind.Z));
            }

            // What the emitter leaves behind as it moves: particles that do not follow it trail back along its way
            drift += speed * (1f - follow);

            int mode = e.RenderMode switch
            {
                ParticleRenderMode.Mesh => MeshMode,
                ParticleRenderMode.Distortion => DistortMode,
                ParticleRenderMode.Transparent => 1,
                _ => 0,
            };
            if (!mesh) _modeCount[mode]++;

            row = new EmitterRow
            {
                Position = position,
                ParticleRadius = particleRadius,
                EmitDirection = entry.Direction,
                SpreadCos = entry.SpreadCos,
                Gravity = e.Gravity,
                Lifetime = lifetime,
                ShapeExtents = Vector3.Abs(e.ShapeExtents),
                ShapeRadius = MathF.Abs(e.ShapeRadius),
                AxisX = transform.Right,
                ConeTan = entry.ConeTan,
                AxisY = transform.Up,
                LifetimeRandomness = lifeRandom,
                AxisZ = transform.Forward,
                SizeRandomness = sizeRandom,
                Wind = wind,
                Drag = drag,
                SpeedRange = new Vector2(speedMin, speedMax),
                RotationRange = e.RotationRange,
                Bounciness = Math.Clamp(e.Bounciness, 0f, 1f),
                Shape = (uint)e.Shape,
                DirectionMode = (uint)e.DirectionMode,
                EmitFromShell = e.EmitFromShell ? 1u : 0u,
                CollisionMode = (uint)collision,
                CollisionResponse = (uint)e.CollisionResponse,
                PlaneHeight = e.PlaneHeight,
                CollisionThickness = MathF.Max(0.01f, e.CollisionThickness),
                RandomSeed = Hash(++entry.Frame + (uint)e.Id * 0x9E3779B9u),
                FirstSlot = (uint)(Math.Max(entry.FirstChunk, 0) * ChunkSize),
                Capacity = capacity,
                EmitStart = entry.Cursor,
                EmitCount = emit,
                ColorStart = e.ColorStart,
                ColorEnd = e.ColorEnd,
                SizeStartEnd = new Vector2(e.StartSize, e.EndSize),
                Aspect = aspect,
                StretchFactor = stretch,
                TextureIdx = e.ParticleTexture?.BindlessIndex ?? 0u,
                MotionTextureIdx = e.FlipbookBlend ? e.FlipbookMotion?.BindlessIndex ?? 0u : 0u,
                MotionStrength = MathF.Max(0f, e.FlipbookMotionStrength),
                Jets = (uint)Math.Clamp(e.Jets, 0, 256) | ((uint)(Math.Clamp(e.JetSlowest, 0f, 1f) * 255f + 0.5f) << 16),
                JetSpreadCos = entry.JetSpreadCos,
                FlipbookCols = (uint)Math.Max(1, e.FlipbookColumns),
                FlipbookRows = (uint)Math.Max(1, e.FlipbookRows),
                FlipbookFrameCount = (uint)Math.Max(0, e.FlipbookFrameCount),
                FlipbookAnimSpeed = e.FlipbookAnimSpeed,
                BillboardMode = (uint)e.BillboardMode,
                SoftEnabled = e.SoftParticles ? 1u : 0u,
                SoftRange = e.SoftRange,
                BoundsCenter = position + e.Gravity * (0.25f * life * life),
                // Surf: born anywhere round the camera where the sea breaks, Ground on whatever surface lies under the sky
                // there (roofs high over the emitter, a valley floor far below), so never culled as a whole (each particle is)
                BoundsRadius = e.Shape is EmissionShape.Surf or EmissionShape.Ground or EmissionShape.SnowEdge ? 1e6f
                    : shape + topSpeed * life + 0.25f * gravity * life * life + drift * life + particleRadius,
                RenderMode = (uint)mode,
                // A mesh takes only what moves it: how it looks is its material's
                Flags = (entry.Reset ? FlagReset : 0u)
                    | (e.WrapInBox && e.Shape == EmissionShape.Box ? FlagWrap : 0u)
                    | (e.StopUnderCover ? FlagCover : 0u)
                    | (mesh ? 0u : (e.FlipbookRandomStart ? FlagFlipbookRandom : 0u)
                        | (e.FlipbookBlend ? FlagFlipbookBlend : 0u)
                        | (e.Lit ? FlagLit : 0u)
                        | (e.SurfMist ? FlagSurfMist : 0u)
                        | (e.Volumetric && e.Lit ? FlagVolume : 0u)
                        | (e.Water && e.Lit ? FlagWater : 0u)
                        | (e.Bubbles && e.Lit ? FlagBubble : 0u)
                        | (e.Pyro ? FlagPyro | FlagLit : 0u)),
                Intensity = MathF.Max(0f, e.Intensity),
                FadeInRate = e.FadeIn > 0f ? 1f / MathF.Min(e.FadeIn, 1f) : 0f,
                Turbulence = turbulence,
                TurbulenceFrequency = 1f / MathF.Max(0.01f, e.TurbulenceSize),
                WindLean = windLean,
                Follow = follow,
                Carry = carry,
                PivotX = e.Pivot.X,
                LeanWind = leanWind,
                PivotY = e.Pivot.Y,
                ForwardScatter = Math.Clamp(e.ForwardScatter, 0f, 0.9f),
                MultipleScattering = Math.Clamp(e.MultipleScattering, 0f, 1f),
                PyroFire = MathF.Max(0f, e.PyroFire),
                PyroTemperature = Math.Clamp(e.PyroTemperature, 1000f, 15000f),
                Inherit = inherit,
                Places = places,
                MeshCenter = entry.MeshCenter,
                MeshVertices = mesh ? entry.MeshVertices : 0u,
                ShrinkRate = mesh && e.MeshShrink > 0f ? 1f / MathF.Min(e.MeshShrink, 1f) : 0f,
                DistortShape = (uint)e.DistortionShape,
                DistortStrength = e.Distortion,
                DistortAirSize = MathF.Max(0.01f, e.DistortionAirSize),
                DistortRise = e.DistortionRise,
                DistortRoughness = Math.Clamp(e.DistortionRoughness, 0f, 1f),
            };

            // Places whose particles may still live: the bounds take in their box (and its own place while what it let go
            // there may live), and how far what they were given carries them
            if (entry.PlaceUntil >= _clock && e.Shape is not (EmissionShape.Surf or EmissionShape.Ground or EmissionShape.SnowEdge))
            {
                var lo = entry.PlaceMin;
                var hi = entry.PlaceMax;
                if (entry.OwnUntil >= _clock)
                {
                    lo = Vector3.Min(lo, position);
                    hi = Vector3.Max(hi, position);
                }
                var half = (hi - lo) * 0.5f;
                row.BoundsCenter = (lo + hi) * 0.5f + e.Gravity * (0.25f * life * life);
                row.BoundsRadius += half.X + half.Y + half.Z + entry.PlaceSpeed * life;
            }

            if (capacity > 0)
                entry.Cursor = (entry.Cursor + emit) % capacity;

            // Disabled for longer than its particles live (and nothing of another emitter's left to clear): this row,
            // which emits nothing, stands until it is enabled again
            entry.OutFor = e.Enabled || burst > 0 || places != 0 ? 0f : entry.OutFor + dt;
            entry.Asleep = !e.Enabled && !entry.Reset && entry.OutFor > life + 0.5f;
        }

        // PCG hash, same as the shader's
        private static uint Hash(uint input)
        {
            uint state = input * 747796405u + 2891336453u;
            uint word = ((state >> (int)((state >> 28) + 4)) ^ state) * 277803737u;
            return (word >> 22) ^ word;
        }

        // ────────────── Render side (called by ParticleRenderSystem) ──────────────

        /// <summary>
        /// Once per tick, before the first view enqueues: size the GPU pool and upload this frame's table.
        /// False when there is nothing to simulate or draw.
        /// </summary>
        internal bool PrepareFrame()
        {
            if (_preparedTick == Engine.TickCount) return _prepared;
            _preparedTick = Engine.TickCount;
            _prepared = false;

            if (_failed || _rowCount == 0 || _chunkCapacity == 0) return false;

            try
            {
                EnsureResources();
            }
            catch (Exception ex)
            {
                _failed = true;
                Debug.LogError("ParticleSystem", $"Init failed, particles are disabled: {ex.Message}");
                return false;
            }

            _emitters!.BulkWrite(_rows.AsSpan(0, _rowCount));
            _places!.BulkWrite(_placeRows.AsSpan(0, Math.Max(1, _placeCount)));
            _chunkMap!.Upload();

            _uploadedSerial = _gatherSerial;
            _uploadedRows = _rowCount;
            _uploadedHighWater = _highWater;
            _uploadedMeshDraws = _meshDraws.Count;
            _uploadedMeshChunkStart = _meshChunkStart;
            _uploadedMeshChunkEnd = Math.Min(_meshChunkEnd, _highWater);
            return _prepared = _highWater > 0;
        }

        /// <summary>Mesh emitters were gathered this tick: RenderMeshes and RenderMeshShadows have work.</summary>
        internal bool HasMeshes => _prepared && _uploadedMeshDraws > 0 && _uploadedMeshChunkEnd > _uploadedMeshChunkStart;

        private void EnsureResources()
        {
            var device = Engine.Device;

            if (_compute == null)
            {
                _compute = new ComputeShader("particle_compute.hlsl");
                _kCull = _compute.FindKernel("CSCull");
                _kSimulate = _compute.FindKernel("CSSimulate");
                _kMeshShadow = _compute.FindKernel("CSMeshShadow");
                _kSeaField = _compute.FindKernel("CSSeaField");
                _kRainClear = _compute.FindKernel("CSRainImpactsClear");

                _drawEffect = new Effect("particle_draw");
                _drawMaterial = new Material(_drawEffect);

                // Structured, as both kernels declare it (RWStructuredBuffer<uint>): a raw view was a stride mismatch (GBV)
                _drawArgs = GraphicsBuffer.CreateStructured<uint>(RenderModeCount * 4, uav: true);
                for (int i = 0; i < _frameConstants.Length; i++)
                    _frameConstants[i] = GraphicsBuffer.CreateConstantBuffer<FrameData>();

                _emitters = new StreamingBuffer<EmitterRow>(device, 64);
                _places = new StreamingBuffer<PlaceRow>(device, 64);
                _heaps = [device.SrvHeap];
            }

            int slots = _chunkCapacity * ChunkSize;
            if (_poolSlots < slots)
            {
                var core = GraphicsBuffer.CreateStructured(slots, CoreStride, srv: true, uav: true);
                var visual = GraphicsBuffer.CreateStructured(slots, VisualStride, srv: true, uav: true);

                if (_core != null)
                {
                    // Live particles move over on the command list (CopyGrownPool). If a copy is
                    // already pending, the buffers in between never held anything newer.
                    if (_copyCore == null)
                    {
                        _copyCore = _core;
                        _copyVisual = _visual;
                        _copySlots = _poolSlots;
                    }
                    else
                    {
                        device.DeferDispose(_core);
                        device.DeferDispose(_visual);
                    }
                }

                device.DeferDispose(_drawList);
                _drawList = GraphicsBuffer.CreateStructured<uint>(slots * RenderModeCount, srv: true, uav: true);

                _core = core;
                _visual = visual;
                _poolSlots = slots;
            }

            if (_visibility == null || _visibility.ElementCount < _rowCount)
            {
                device.DeferDispose(_visibility);
                _visibility = GraphicsBuffer.CreateStructured<uint>(Math.Max(64, _rowCount * 2), uav: true);
            }

            // Mesh emitters: arguments per row, and the lists for their runs (made when the first one draws)
            if (_meshDraws.Count > 0)
            {
                if (_meshArgs == null || _meshArgs.ElementCount < _rowCount * MeshArgsPerRow)
                {
                    device.DeferDispose(_meshArgs);
                    _meshArgs = GraphicsBuffer.CreateStructured<uint>(Math.Max(64, _rowCount * 2) * MeshArgsPerRow, uav: true);
                }
                if (_meshList == null || _meshListSlots < _meshSlots)
                {
                    device.DeferDispose(_meshList);
                    device.DeferDispose(_meshShadow);
                    _meshListSlots = Math.Max(_meshSlots, 4 * ChunkSize);
                    _meshList = GraphicsBuffer.CreateStructured<uint>(_meshListSlots, srv: true, uav: true);
                    _meshShadow = GraphicsBuffer.CreateStructured<uint>(_meshListSlots * MeshCascades, srv: true, uav: true);
                }
            }
        }

        /// <summary>Transparent pass: cull + simulate for this view, then its Transparent-mode particles.</summary>
        internal void RenderTransparent(ID3D12GraphicsCommandList cmd)
        {
            _drawReady = _distortReady = Compute(cmd, mesh: false);
            if (_drawReady) DrawSorted(cmd, 1);
        }

        /// <summary>
        /// A Distortion-mode emitter that may bend the camera's picture: its bounds in view, and near enough to move a pixel
        /// by what distortion.hlsli draws at all (DISTORT_LEAST_PIXELS). Asked before the view is drawn: without one the
        /// whole pass is left out (ScreenDistortion).
        /// </summary>
        internal bool DistortionInView(Camera camera)
        {
            if (_modeCount[DistortMode] == 0) return false;
            Span<Vector4> planes = stackalloc Vector4[6];
            new Frustum(camera.ViewProjection).GetPlanes(planes);
            var eye = camera.Position;
            float pixels = 0.5f * (DeferredRenderer.Current?.Composite?.Native.Description.Height ?? 1440f) * camera.Projection.M22;
            for (int i = 0; i < _uploadedRows; i++)
            {
                ref readonly var row = ref _rows[i];
                if (row.RenderMode != DistortMode || _entries[i].Asleep) continue;
                float reach = MathF.Max(Vector3.Distance(row.BoundsCenter, eye) - row.BoundsRadius, 0.1f);
                if (MathF.Abs(row.DistortStrength) * pixels / reach < 0.08f) continue;
                bool inside = true;
                for (int p = 0; p < 6 && inside; p++)
                    inside = Vector3.Dot(new Vector3(planes[p].X, planes[p].Y, planes[p].Z), row.BoundsCenter) + planes[p].W <= row.BoundsRadius;
                if (inside) return true;
            }
            return false;
        }

        /// <summary>Distortion pass of the same view (ScreenDistortion), after everything else of it: how far the Distortion-mode particles bend the picture.</summary>
        internal void RenderDistortion(ID3D12GraphicsCommandList cmd)
        {
            if (_distortReady) Draw(cmd, DistortMode, RenderPass.Distortion);
            _distortReady = false;
        }

        /// <summary>Forward pass of the same view: Forward-mode particles from the lists built above.</summary>
        internal void RenderForward(ID3D12GraphicsCommandList cmd)
        {
            if (_drawReady) DrawSorted(cmd, 0);
            if (!OrderIndependentTransparency.Active) _drawReady = false;
        }

        /// <summary>OITMoments pass of the same view (EngineSettings.Transparency Moments): what both modes hide.</summary>
        internal void RenderOITMoments(ID3D12GraphicsCommandList cmd)
        {
            if (!_drawReady) return;
            Draw(cmd, 0, RenderPass.OITMoments);
            Draw(cmd, 1, RenderPass.OITMoments);
        }

        /// <summary>OIT pass of the same view, after the Forward pass's water: both modes, lit as Forward-mode particles.</summary>
        internal void RenderOIT(ID3D12GraphicsCommandList cmd)
        {
            if (_drawReady)
            {
                Draw(cmd, 0, RenderPass.OIT);
                Draw(cmd, 1, RenderPass.OIT);
            }
            _drawReady = false;
        }

        // A sorted draw, kept to its side of a split compare while the other side takes the particles through the OIT pass
        private void DrawSorted(ID3D12GraphicsCommandList cmd, int mode)
        {
            if (!OrderIndependentTransparency.Active)
            {
                Draw(cmd, mode, RenderPass.Transparent);
                return;
            }
            if (!OrderIndependentTransparency.Sorted) return;
            cmd.RSSetScissorRect(OrderIndependentTransparency.SortedScissor);
            Draw(cmd, mode, RenderPass.Transparent);
            cmd.RSSetScissorRect(OrderIndependentTransparency.FullScissor);
        }

        // mesh: the mesh emitters' phase, at the head of the opaque pass (their chunks only, listed per emitter for the
        // G-buffer and the cascades); else the sprites', in the transparent pass (with depth collision)
        private bool Compute(ID3D12GraphicsCommandList cmd, bool mesh)
        {
            var renderer = DeferredRenderer.Current;
            if (renderer == null || renderer.FrustumConstantsAddress == 0) return false;
            if (mesh && (_meshArgs == null || _meshList == null)) return false;

            var device = Engine.Device;

            // Only the first view of a tick advances the simulation; later ones just build their lists. Each phase on its
            // own: they simulate chunks of their own
            bool simulate = (mesh ? _meshSimulatedTick : _simulatedTick) != Engine.TickCount;
            if (mesh) _meshSimulatedTick = Engine.TickCount;
            else _simulatedTick = Engine.TickCount;

            cmd.SetDescriptorHeaps(1, _heaps!);
            cmd.SetComputeRootSignature(device.GlobalRootSignature);

            CopyGrownPool(cmd);

            _core!.Transition(cmd, ResourceStates.UnorderedAccess);
            _visual!.Transition(cmd, ResourceStates.UnorderedAccess);
            _visibility!.Transition(cmd, ResourceStates.UnorderedAccess);
            if (mesh)
            {
                _meshArgs!.Transition(cmd, ResourceStates.UnorderedAccess);
                _meshList!.Transition(cmd, ResourceStates.UnorderedAccess);
            }
            else
            {
                _drawList!.Transition(cmd, ResourceStates.UnorderedAccess);
                _drawArgs!.Transition(cmd, ResourceStates.UnorderedAccess);
            }

            // Depth collision reads this frame's depth and normals. The pass runs inside the G-buffer
            // fill, where both are still bound as render targets: make them readable for the dispatch.
            // Not for the meshes: they are simulated before the depth is drawn.
            var camera = Camera.Main;
            bool depth = !mesh && simulate && _anyDepthCollision && camera != null
                && renderer.DepthGBuffer != null && renderer.Normals != null;
            var frameConstants = _frameConstants[Engine.FrameIndex % _frameConstants.Length]!;
            if (simulate)
            {
                // What covers the weather from the sky (StopUnderCover): the meshes seen from above, the terrain's surface.
                // Both phases write it, the sprites' last (what both dispatches read): the meshes read none of the
                // collision's view, only the places and the cover
                var shelter = SkyCapture.Shelter;
                var terrain = Atmosphere.TerrainCover;
                unsafe
                {
                    *frameConstants.WritePtr<FrameData>() = new FrameData
                    {
                        CollisionViewProjection = depth ? camera!.ViewProjection : Matrix4x4.Identity,
                        ShelterViewProjection = shelter.VP,
                        ShelterDepth = shelter.Depth,
                        ShelterSlice = shelter.Slice,
                        TerrainPages = terrain.Pages,
                        TerrainMaxHeight = terrain.MaxHeight,
                        TerrainOrigin = terrain.Origin,
                        TerrainSize = terrain.Size,
                        WaterSlice = SkyCapture.Water,
                        SnowDrift = Weather.SnowDrift,
                        BurstPlaces = _places!.SrvIndex,
                    };
                }
            }
            if (depth)
            {
                cmd.ResourceBarrierTransition(renderer.DepthGBuffer!.Native, ResourceStates.RenderTarget, ResourceStates.NonPixelShaderResource);
                cmd.ResourceBarrierTransition(renderer.Normals!.Native, ResourceStates.RenderTarget, ResourceStates.NonPixelShaderResource);
            }

            cmd.SetComputeRootConstantBufferView(1, renderer.FrustumConstantsAddress);            // b0 FrustumPlanes
            cmd.SetComputeRootConstantBufferView(2, frameConstants.Native.GPUVirtualAddress);     // b1 ParticleFrame

            var cs = _compute!;
            cs.SetPushConstant("Emitters", _emitters!.SrvIndex);
            cs.SetPushConstant("ChunkMap", _chunkMap!.SrvIndex);
            cs.SetPushConstant("ParticleCoreUAV", _core.UavIndex);
            cs.SetPushConstant("ParticleVisualUAV", _visual.UavIndex);
            cs.SetPushConstant("VisibilityUAV", _visibility.UavIndex);
            cs.SetPushConstant("DrawListUAV", _drawList!.UavIndex);
            cs.SetPushConstant("DrawArgsUAV", _drawArgs!.UavIndex);
            cs.SetPushConstant("EmitterCount", (uint)_uploadedRows);
            cs.SetPushConstant("PoolSlots", (uint)_poolSlots);
            cs.SetPushConstant("SimulateFlag", simulate ? 1u : 0u);
            cs.SetPushConstant("DeltaTime", BitConverter.SingleToUInt32Bits((float)Time.Delta));
            cs.SetPushConstant("SimTime", BitConverter.SingleToUInt32Bits(Time.TotalTime));
            cs.SetPushConstant("DepthTex", depth ? renderer.DepthGBuffer!.BindlessIndex : 0u);
            cs.SetPushConstant("NormalTex", depth ? renderer.Normals!.BindlessIndex : 0u);
            // The ocean drawn this frame, for the Surf shape's spray and mist (its waves decide where they are born)
            cs.SetPushConstant("OceanData", Freefall.Components.OceanRenderer.DrawnThisTick?.SurfDataSrv ?? 0u);
            cs.SetPushConstant("Phase", mesh ? 1u : 0u);
            cs.SetPushConstant("MeshArgsUAV", mesh ? _meshArgs!.UavIndex : 0u);
            cs.SetPushConstant("MeshListUAV", mesh ? _meshList!.UavIndex : 0u);
            cs.SetPushConstant("ChunkOffset", mesh ? (uint)_uploadedMeshChunkStart : 0u);

            // The sea's surface with its waves round the camera (CSSeaField), where rain and snow end and the splashes are
            // born: the sea is in no capture, and its waves move. Made by the view that simulates while a weather emitter
            // is awake over a drawn sea; the grid snapped to its cells, so a point stays where it is as the camera moves
            uint seaField = 0;
            float seaX = 0f, seaZ = 0f;
            var ocean = Freefall.Components.OceanRenderer.DrawnThisTick;
            if (!mesh && simulate && _anyWeather && ocean != null && ocean.SurfDataSrv != 0 && camera != null)
            {
                _seaField ??= GraphicsBuffer.CreateStructured<float>(SeaFieldCells * SeaFieldCells, uav: true);
                float half = 0.5f * (SeaFieldCells - 1) * SeaFieldCell;
                var eye = camera.Position;
                seaX = MathF.Round((eye.X - half) / SeaFieldCell) * SeaFieldCell;
                seaZ = MathF.Round((eye.Z - half) / SeaFieldCell) * SeaFieldCell;
                seaField = _seaField.UavIndex;
            }
            // Where the rain strikes the water (RainImpacts): water.fx's rings are born there. Written by the view that
            // simulates while a Water weather emitter emits; emptied first when it was made or long idle
            uint impacts = 0;
            if (!mesh && simulate && _anyRain)
            {
                impacts = RainImpacts.Begin(cmd, out bool clear);
                cs.SetPushConstant("RainImpacts", impacts);
                if (clear)
                {
                    cs.Dispatch(_kRainClear, cmd, (uint)(RainImpacts.Layers * RainImpacts.Size * RainImpacts.Size + 63) / 64);
                    cmd.ResourceBarrier(new ResourceBarrier(new ResourceUnorderedAccessViewBarrier(null)));
                }
            }
            cs.SetPushConstant("RainImpacts", impacts);
            cs.SetPushConstant("RainNowMs", RainImpacts.NowMs);
            cs.SetPushConstant("SeaField", seaField);
            cs.SetPushConstant("SeaFieldOriginX", BitConverter.SingleToUInt32Bits(seaX));
            cs.SetPushConstant("SeaFieldOriginZ", BitConverter.SingleToUInt32Bits(seaZ));
            if (seaField != 0)
            {
                PixMarker.Begin(cmd, "Sea field");
                _seaField!.Transition(cmd, ResourceStates.UnorderedAccess);
                cs.Dispatch(_kSeaField, cmd, SeaFieldCells / 8, SeaFieldCells / 8);
                _seaField.UAVBarrier(cmd);
                PixMarker.End(cmd);
            }

            cs.Dispatch(_kCull, cmd, ((uint)_uploadedRows + 63) / 64);
            _visibility.UAVBarrier(cmd);
            if (mesh) _meshArgs!.UAVBarrier(cmd);
            else _drawArgs!.UAVBarrier(cmd);

            cs.Dispatch(_kSimulate, cmd, mesh ? (uint)(_uploadedMeshChunkEnd - _uploadedMeshChunkStart) : (uint)_uploadedHighWater);
            if (impacts != 0) RainImpacts.End(cmd);   // read by the water's draws, later this frame

            if (depth)
            {
                cmd.ResourceBarrierTransition(renderer.DepthGBuffer!.Native, ResourceStates.NonPixelShaderResource, ResourceStates.RenderTarget);
                cmd.ResourceBarrierTransition(renderer.Normals!.Native, ResourceStates.NonPixelShaderResource, ResourceStates.RenderTarget);
            }

            // Hand everything to the draws (these transitions also order them after the dispatch)
            _core.Transition(cmd, ResourceStates.NonPixelShaderResource);
            _visual.Transition(cmd, ResourceStates.NonPixelShaderResource);
            if (mesh)
            {
                _meshList!.Transition(cmd, ResourceStates.NonPixelShaderResource);
                _meshArgs!.Transition(cmd, ResourceStates.IndirectArgument);
            }
            else
            {
                _drawList!.Transition(cmd, ResourceStates.NonPixelShaderResource);
                _drawArgs!.Transition(cmd, ResourceStates.IndirectArgument);
                if (simulate) _simulatedSerial = _uploadedSerial;
            }
            return true;
        }

        /// <summary>
        /// Opaque pass, before its batches: the mesh emitters' phase (their particles simulated and listed for this view),
        /// then each one's parts drawn into the G-buffer through its material's pass Particles (gbuffer.fx,
        /// particle_mesh.hlsli), the same pixel shader as the material's meshes.
        /// </summary>
        internal void RenderMeshes(ID3D12GraphicsCommandList cmd)
        {
            _meshReady = false;
            if (!HasMeshes || !Compute(cmd, mesh: true)) return;
            _meshReady = true;

            var device = Engine.Device;
            PixMarker.Begin(cmd, "Mesh particles");
            uint delta = BitConverter.SingleToUInt32Bits((float)Time.Delta);
            for (int i = 0; i < _uploadedMeshDraws; i++)
            {
                var entry = _meshDraws[i];
                var material = entry.DrawMaterial!;
                material.SetPass("Particles");
                material.Apply(cmd, device);
                material.SetPass(RenderPass.Opaque);
                BindMeshDraw(cmd, entry.Row, 1u);
                cmd.SetGraphicsRoot32BitConstant(0, _meshList!.SrvIndex, 5);                 // the camera's lists
                cmd.SetGraphicsRoot32BitConstant(0, (uint)material.MaterialID, 13);          // ParticleMaterialId
                cmd.SetGraphicsRoot32BitConstant(0, delta, 18);                              // ParticleDeltaTime
                DrawParts(cmd, entry, 0);
            }
            PixMarker.End(cmd);
        }

        /// <summary>
        /// The sun's shadow pass, after its batches (the cascades' full-array depth bound): every live particle of the mesh
        /// emitters listed once per cascade it falls in (CSMeshShadow), then drawn through the pass Shadow_Particles.
        /// </summary>
        internal void RenderMeshShadows(ID3D12GraphicsCommandList cmd)
        {
            if (!_meshReady || _meshShadow == null) return;
            uint cascades = DirectionalLight.CurrentCascadeSrvIndex;
            int cascadeCount = Math.Min(DirectionalLight.CascadeCount, MeshCascades);
            if (cascades == 0 || cascadeCount <= 0) return;
            var device = Engine.Device;
            PixMarker.Begin(cmd, "Mesh particles");

            cmd.SetComputeRootSignature(device.GlobalRootSignature);
            _meshArgs!.Transition(cmd, ResourceStates.UnorderedAccess);
            _meshShadow.Transition(cmd, ResourceStates.UnorderedAccess);
            var cs = _compute!;
            cs.SetPushConstant("Emitters", _emitters!.SrvIndex);
            cs.SetPushConstant("ChunkMap", _chunkMap!.SrvIndex);
            cs.SetPushConstant("EmitterCount", (uint)_uploadedRows);
            cs.SetPushConstant("MeshArgsUAV", _meshArgs.UavIndex);
            cs.SetPushConstant("MeshListUAV", _meshShadow.UavIndex);
            cs.SetPushConstant("ChunkOffset", (uint)_uploadedMeshChunkStart);
            cs.SetPushConstant("Cascades", cascades);
            cs.SetPushConstant("CascadeCount", (uint)cascadeCount);
            cs.SetPushConstant("ParticleCore", _core!.SrvIndex);
            cs.Dispatch(_kMeshShadow, cmd, (uint)(_uploadedMeshChunkEnd - _uploadedMeshChunkStart));
            _meshShadow.Transition(cmd, ResourceStates.NonPixelShaderResource);
            _meshArgs.Transition(cmd, ResourceStates.IndirectArgument);

            for (int i = 0; i < _uploadedMeshDraws; i++)
            {
                var entry = _meshDraws[i];
                var material = entry.DrawMaterial!;
                material.SetPass("Shadow_Particles");
                material.Apply(cmd, device);
                material.SetPass(RenderPass.Opaque);
                BindMeshDraw(cmd, entry.Row, MeshCascades);
                cmd.SetGraphicsRoot32BitConstant(0, _meshShadow.SrvIndex, 20);               // ExpansionBufferIdx
                cmd.SetGraphicsRoot32BitConstant(0, cascades, 21);                           // CascadeBufferSRVIdx
                DrawParts(cmd, entry, 4);
            }
            PixMarker.End(cmd);
        }

        // gbuffer.fx's push constants a mesh particle draw takes in both passes (particle_mesh.hlsli). runScale: where its run
        // starts in the list per slot of the run (the cascades' lists hold MeshCascades entries a slot)
        private void BindMeshDraw(ID3D12GraphicsCommandList cmd, int row, uint runScale)
        {
            cmd.IASetPrimitiveTopology(PrimitiveTopology.TriangleList);
            cmd.SetGraphicsRoot32BitConstant(0, _rows[row].MeshList * runScale, 3);         // InstanceBaseOffset: its run
            cmd.SetGraphicsRoot32BitConstant(0, MeshRegistry.SrvIndex, 6);
            cmd.SetGraphicsRoot32BitConstant(0, Material.MaterialsBufferIndex, 7);
            cmd.SetGraphicsRoot32BitConstant(0, _core!.SrvIndex, 9);
            cmd.SetGraphicsRoot32BitConstant(0, _visual!.SrvIndex, 10);
            cmd.SetGraphicsRoot32BitConstant(0, _emitters!.SrvIndex, 11);
            cmd.SetGraphicsRoot32BitConstant(0, _chunkMap!.SrvIndex, 12);
            cmd.SetGraphicsRoot32BitConstant(0, 0u, 17);                                     // IndexedDraw: pulled
        }

        // Each part of the emitter's mesh, all from the instance count its list was given (args: 0 the camera's, 4 the cascades')
        private void DrawParts(ID3D12GraphicsCommandList cmd, Entry entry, int args)
        {
            var device = Engine.Device;
            int parts = entry.PartIds.Length;
            for (int p = 0; p < parts; p++)
            {
                cmd.SetGraphicsRoot32BitConstant(0, (uint)entry.PartIds[p], 2);              // MeshPartId
                cmd.SetGraphicsRoot32BitConstant(0, (uint)entry.PartIndices[p], 15);         // ParticlePartVertices
                // ParticlePartPick (MeshVariants): this part draws the particles that picked it, of all of them
                cmd.SetGraphicsRoot32BitConstant(0, entry.Variants ? (uint)(p + 1) | ((uint)parts << 16) : 0u, 19);
                cmd.ExecuteIndirect(device.DrawInstancedSignature, 1, _meshArgs!.Native,
                    (ulong)((entry.Row * MeshArgsPerRow + args) * sizeof(uint)), null, 0);
            }
        }

        private void CopyGrownPool(ID3D12GraphicsCommandList cmd)
        {
            if (_copyCore == null) return;

            _copyCore.Transition(cmd, ResourceStates.CopySource);
            _copyVisual!.Transition(cmd, ResourceStates.CopySource);
            _core!.Transition(cmd, ResourceStates.CopyDest);
            _visual!.Transition(cmd, ResourceStates.CopyDest);

            cmd.CopyBufferRegion(_core.Native, 0, _copyCore.Native, 0, (ulong)_copySlots * CoreStride);
            cmd.CopyBufferRegion(_visual.Native, 0, _copyVisual.Native, 0, (ulong)_copySlots * VisualStride);

            Engine.Device.DeferDispose(_copyCore);
            Engine.Device.DeferDispose(_copyVisual);
            _copyCore = null;
            _copyVisual = null;
        }

        // pass: particle_draw.fx's pass to draw with (Transparent for both sorted draws, OITMoments, OIT)
        private void Draw(ID3D12GraphicsCommandList cmd, int mode, RenderPass pass)
        {
            if (_modeCount[mode] == 0) return;

            var device = Engine.Device;
            bool distort = pass == RenderPass.Distortion;
            bool oit = pass != RenderPass.Transparent && !distort;

            // Material.Apply handles PSO, root signature, SceneConstants and the effect's own push
            // constants; the pool's buffer indices go on top.
            _drawMaterial!.SetPass(pass);
            _drawMaterial.Apply(cmd, device);
            _drawMaterial.SetPass(RenderPass.Transparent);

            cmd.SetGraphicsRoot32BitConstant(0, _core!.SrvIndex, 0);                    // ParticleCoreIdx
            cmd.SetGraphicsRoot32BitConstant(0, _visual!.SrvIndex, 1);                  // ParticleVisualIdx
            cmd.SetGraphicsRoot32BitConstant(0, _drawList!.SrvIndex, 2);                // DrawListIdx
            cmd.SetGraphicsRoot32BitConstant(0, (uint)(mode * _poolSlots), 3);          // DrawListOffset
            cmd.SetGraphicsRoot32BitConstant(0, _emitters!.SrvIndex, 4);                // EmittersIdx
            cmd.SetGraphicsRoot32BitConstant(0, _chunkMap!.SrvIndex, 5);                // ChunkMapIdx
            // DepthGBufIdx; in the Distortion pass the hardware depth, which has the water in it
            var renderer = DeferredRenderer.Current;
            cmd.SetGraphicsRoot32BitConstant(0, (distort ? renderer?.Depth?.BindlessIndex : renderer?.DepthGBuffer?.BindlessIndex) ?? 0u, 6);
            // Forward-mode particles that are not Lit are light sources in nits; Transparent ones an albedo the composition
            // lights, or in the OIT passes the shader (lit there like Lit Forward-mode ones, fogged there too)
            float lightScale = mode == 0 || oit ? Atmosphere.EmissiveExposure : 1f;
            cmd.SetGraphicsRoot32BitConstant(0, BitConverter.SingleToUInt32Bits(lightScale), 7);  // LightScale
            cmd.SetGraphicsRoot32BitConstant(0, mode == 0 || oit ? 1u : 0u, 8);                   // ApplyFog
            // The eye under water: the OIT draws come after the underwater pass and fade into the water themselves
            cmd.SetGraphicsRoot32BitConstant(0, oit ? Underwater.FrameSrv : 0u, 9);              // UnderwaterFrameIdx

            cmd.IASetPrimitiveTopology(PrimitiveTopology.TriangleList);

            // The simulate dispatch counted the instances
            cmd.ExecuteIndirect(device.DrawInstancedSignature, 1, _drawArgs!.Native, (ulong)(mode * 16), null, 0);
        }
    }

    /// <summary>
    /// The render half of <see cref="ParticleSystem"/>: runs once per rendered view while draws are being
    /// enqueued. Compute and both draws are custom actions. The Forward draw is a late one, after the pass's
    /// batches: the ocean is a batch, and drawn after the particles it covered every one in front of the water
    /// (custom actions run before batches whatever their enqueue order).
    /// </summary>
    [UpdateInEditor]
    [UpdateInGroup(typeof(RenderGroup))]
    [UpdateAfter(typeof(ScriptDrawSystem))]
    [ClientOnly]
    public sealed class ParticleRenderSystem : EntitySystem
    {
        private ParticleSystem? _particles;
        private Action<ID3D12GraphicsCommandList>? _transparent;
        private Action<ID3D12GraphicsCommandList>? _forward;
        private Action<ID3D12GraphicsCommandList>? _oitMoments;
        private Action<ID3D12GraphicsCommandList>? _oit;
        private Action<ID3D12GraphicsCommandList>? _distortion;
        private Action<ID3D12GraphicsCommandList>? _meshes;
        private Action<ID3D12GraphicsCommandList>? _meshShadows;

        protected internal override void Initialize()
        {
            _particles = Systems.Get<ParticleSystem>();
            if (_particles == null) return;
            _transparent = _particles.RenderTransparent;
            _forward = _particles.RenderForward;
            _oitMoments = _particles.RenderOITMoments;
            _oit = _particles.RenderOIT;
            _distortion = _particles.RenderDistortion;
            _meshes = _particles.RenderMeshes;
            _meshShadows = _particles.RenderMeshShadows;
        }

        public override void Update()
        {
            if (_particles == null || !_particles.PrepareFrame()) return;

            // Mesh emitters: simulated and drawn at the head of the opaque pass, then into the sun's cascades
            if (_particles.HasMeshes)
            {
                CommandBuffer.Enqueue(RenderPass.Opaque, _meshes!);
                CommandBuffer.Enqueue(RenderPass.Shadow, _meshShadows!);
            }
            CommandBuffer.Enqueue(RenderPass.Transparent, _transparent!);
            CommandBuffer.EnqueueLate(RenderPass.Forward, _forward!);
            // Without order (EngineSettings.Transparency): this view's split is known before the draw systems run
            if (OrderIndependentTransparency.MomentsDue && OrderIndependentTransparency.Active)
                CommandBuffer.Enqueue(RenderPass.OITMoments, _oitMoments!);
            if (OrderIndependentTransparency.Active)
                CommandBuffer.Enqueue(RenderPass.OIT, _oit!);
            if (Engine.Settings.ScreenDistortion && Camera.Main is { } camera && _particles.DistortionInView(camera))
                CommandBuffer.Enqueue(RenderPass.Distortion, _distortion!);
        }
    }
}
