using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.InteropServices;
using Freefall.Components;
using Vortice.Direct3D12;
using Vortice.Mathematics;

namespace Freefall.Graphics
{
    public struct BatchKey : IEquatable<BatchKey>
    {
        public Effect Effect;  // Batch by Effect, not Material - materials share Effects

        public BatchKey(Effect effect)
        {
            Effect = effect;
        }

        public bool Equals(BatchKey other)
        {
            return Effect == other.Effect;
        }

        public override int GetHashCode()
        {
            return Effect.GetHashCode();
        }
    }

    // Draw call structure for batching and sorting
    public struct DrawCall
    {
        public BatchKey Key;
        public Mesh Mesh;
        public int MeshPartIndex;
        public Material Material;
        public MaterialBlock MaterialBlock;
        /// <summary>
        /// Transform slot in global TransformBuffer. -1 means use MaterialBlock["World"] fallback.
        /// </summary>
        public int TransformSlot;
        /// <summary>
        /// Per-Animator bone buffer SRV index (0 = static mesh).
        /// </summary>
        public uint BoneBufferIdx;
        /// <summary>
        /// The GPU culler resolves the LOD: MeshPartIndex is a LOD chain head (Mesh.DrawPartIndices)
        /// and small-on-screen culling applies. False draws exactly the given part.
        /// </summary>
        public bool LodManaged;
        /// <summary>
        /// Drawn into no point light's shadow views (MeshRenderer.CastPointLightShadows off).
        /// </summary>
        public bool NoPointShadow;
        /// <summary>
        /// Left out of the sky captures and the shelter map (MeshRenderer.InSkyCaptures off): something that moves.
        /// </summary>
        public bool NoSkyCapture;
        /// <summary>The instance has a tree of the far forest: it draws nothing from where its mesh's impostor takes
        /// over (<see cref="DrawBucket.ImpostorCutBit"/>).</summary>
        public bool ImpostorCut;
        /// <summary>
        /// The object's slot of the instance data buffer (InstanceData), the draw's InstanceDescriptor.CustomDataIdx.
        /// 0 = none of its own: the effect's defaults (Effect.DefaultInstanceSlot).
        /// </summary>
        public int InstanceSlot;
        /// <summary>
        /// An instance of the far tier's near side: past <see cref="FarTier.From"/> it gives way to its far form in
        /// the far forest (InstanceDescriptor.DrawFarTier). Only effects that read it fade (gbuffer_crossmesh, CliffRock).
        /// </summary>
        public bool FarTier;
        /// <summary>With <see cref="FarTier"/>: the far tier profile it gives way at (InstanceDescriptor.MeshPartIdx bits
        /// 8-13, <see cref="Graphics.FarTier.ProfileFor"/>); 0 = <see cref="Graphics.FarTier.From"/>.</summary>
        public byte FarProfile;
    }

    /// <summary>
    /// The persistent (GPU-resident) draws of one renderer: instance records that stay in their
    /// batches across frames instead of being re-enqueued. Owned by the renderer, filled by
    /// CommandBuffer.AddPersistent, released as a whole by CommandBuffer.RemovePersistent.
    /// </summary>
    public sealed class DrawGroup
    {
        // One handle per (draw, render pass). Touched only on the main thread (CommandBuffer.FlushPersistent).
        internal readonly List<InstanceBatch.InstanceHandle> Handles;

        // The material of every draw added, held (Material.Acquire) from AddPersistent to RemovePersistent: a material's
        // on-demand textures are on the GPU while a persistent draw uses it. Locked on itself (adds come from parallel draws).
        internal readonly List<Material> Held;

        public DrawGroup() : this(0) { }

        /// <param name="draws">How many draws it will likely get (a mesh's parts): the lists start at that size instead
        /// of four, 48 B less for a one-part mesh (ram.md)</param>
        public DrawGroup(int draws)
        {
            Handles = new List<InstanceBatch.InstanceHandle>(draws);
            Held = new List<Material>(draws);
        }
    }

    /// <summary>
    /// A component whose draws are GPU-resident. It has no per-frame Draw(): when something its
    /// draws depend on changes it calls CommandBuffer.Invalidate(this), and RefreshDraws runs once
    /// on the main thread before the next frame is rendered.
    /// </summary>
    public interface IPersistentDrawSource
    {
        /// <summary>Bring the registered draws in line with the current state (main thread).</summary>
        void RefreshDraws();
    }

    /// <summary>
    /// Thread-local bucket for collecting GPU-ready arrays during parallel Enqueue.
    /// Stores parallel arrays that can be block-copied with Array.Copy.
    /// </summary>
    public class DrawBucket
    {
        /// <summary>
        /// Pre-staged per-instance data: hash → contiguous byte array (filled at Enqueue time).
        /// </summary>
        public class PerInstanceStaging
        {
            public int PushConstantSlot;    // Graphics push constant slot (from shader)
            public int ElementStride;       // Bytes per element
            public int ElementsPerInstance; // Elements per instance (1 for scalar, N for array)
            public byte[] Data = [];
            public int Count;               // Number of instances staged
            public int BytesPerInstance => ElementsPerInstance * ElementStride;
        }


        // Well-known hash keys for core per-instance data channels
        public static readonly int DescriptorsHash = "Descriptors".GetHashCode();
        // Removed: BoundingSpheresHash — bounding spheres now live in MeshRegistry
        public static readonly int SubbatchIdsHash = "SubbatchIds".GetHashCode();
        
        public Material? FirstMaterial;
        public HashSet<int> UniqueMeshPartIds = [];
        public List<InstanceBatch.RawDraw> Draws = [];
        public Dictionary<int, PerInstanceStaging> PerInstanceData = [];

        public int Count => Draws.Count;        
        
        /// <summary>High bit of a staged subbatch ID: the culler resolves the LOD for this instance.</summary>
        public const uint LodManagedBit = 0x80000000u;
        /// <summary>Bit 30 of a staged subbatch ID: the instance casts no shadow in point lights (cull_instances.hlsl NO_POINT_SHADOW_BIT).</summary>
        public const uint NoPointShadowBit = 0x40000000u;
        /// <summary>
        /// Bit 29 of a staged subbatch ID: the instance is left out of the sky captures and the shelter map, which are drawn
        /// once and kept while the camera stays in a cell: something that moves would leave its darkness, or its shelter
        /// from the rain, where it was (cull_instances.hlsl NO_SKY_CAPTURE_BIT, InstanceBatch.CullShadowAll skipBits).
        /// Under a WeatherFrame what moves has a cover map of its own, drawn from these alone (<see cref="ShadowOnlyBits"/>).
        /// </summary>
        public const uint NoSkyCaptureBit = 0x20000000u;
        /// <summary>
        /// Bit 28 of a staged subbatch ID: the instance has a tree of the far forest, so it draws nothing from where its
        /// mesh's impostor is as sharp as the mesh would be (cull_instances.hlsl IMPOSTOR_CUT_BIT, MeshPartLod.HandK):
        /// the LODs past that distance are never reached. A draw without it keeps its whole chain.
        /// </summary>
        public const uint ImpostorCutBit = 0x10000000u;
        /// <summary>
        /// Bits 24..27 of a staged subbatch ID: the instance's material grows a decorator on its surfaces (Material
        /// "Decorator"), one bit per decorator and coverage (Material.DecoSurfaceBit; cull_instances.hlsl
        /// DECO_SURFACE_BITS). The decoration surface map draws each bit's instances alone. Mesh part ids keep 24 bits.
        /// </summary>
        public const uint DecoSurfaceBits = 0x0F000000u;
        /// <summary>
        /// In a cull's skipBits (<see cref="InstanceBatch.CullShadowAll"/>): keep only the instances that have one of the other
        /// bits instead of leaving them out (cull_instances.hlsl SHADOW_ONLY_BITS): a ship's own cover map draws only what
        /// moves, <see cref="NoSkyCaptureBit"/> | this. Bit 0, a mesh part's, never a skip bit.
        /// </summary>
        public const uint ShadowOnlyBits = 0x1u;
        /// <summary>
        /// In a cull's skipBits: leave out what is drawn with bones too (cull_instances.hlsl SHADOW_NO_BONES): a sail's cloth
        /// or roll, which a ship's own cover map, drawn once, must not keep in the shape it had then. Bit 1, a mesh part's.
        /// </summary>
        public const uint ShadowNoBones = 0x2u;

        public void Add(Mesh mesh, int partIndex, Material material, MaterialBlock block, int transformSlot, uint boneBufferIdx = 0, bool lodManaged = false, bool noPointShadow = false, bool noSkyCapture = false, bool impostorCut = false)
        {
            // Get or register MeshPartId (done during parallel Enqueue!)
            int meshPartId = mesh.GetMeshPartId(partIndex);
            if (meshPartId < 0)
            {
                mesh.RegisterMeshParts();
                meshPartId = mesh.GetMeshPartId(partIndex);
            }
            
            if (FirstMaterial == null) FirstMaterial = material;
            
            // Store GPU-ready data in parallel arrays
            Draws.Add(new InstanceBatch.RawDraw
            {
                Mesh = mesh,
                PartIndex = partIndex,
                Block = block,
                TransformSlot = transformSlot,
                MaterialId = (uint)material.MaterialID,
                MeshPartId = meshPartId,
            });
            
            // Stage core per-instance data through the generic PerInstanceStaging system
            var descriptor = new InstanceDescriptor
            {
                TransformSlot = (uint)transformSlot,
                MaterialId = (uint)material.MaterialID,
                CustomDataIdx = (uint)(material.Effect?.DefaultInstanceSlot ?? 0),   // per-frame draws bring no instance data of their own
                MeshPartIdx = (uint)partIndex,
                BoneBufferIdx = boneBufferIdx
            };

            StageCore(DescriptorsHash, 20, descriptor);       // InstanceDescriptor: 20 bytes (5 uints)
            StageCore(SubbatchIdsHash, 4,  (uint)meshPartId | (lodManaged ? LodManagedBit : 0u) | (noPointShadow ? NoPointShadowBit : 0u)
                                          | (noSkyCapture ? NoSkyCaptureBit : 0u) | (impostorCut ? ImpostorCutBit : 0u) | material.DecoSurfaceBit); // uint: 4 bytes
            UniqueMeshPartIds.Add(meshPartId);
            
            if(block == null) return;

            // Stage per-instance params into contiguous byte arrays (at Enqueue time, not MergeFromBucket)
            foreach (var (hash, param) in block.Parameters)
            {
                if (param is TextureParameterValue) continue;
                
                // Auto-resolve graphics push constant slot from shader resource bindings
                if (param.PushConstantSlot < 0 && material.Effect != null)
                    param.PushConstantSlot = material.Effect.GetPushConstantSlot(hash);
                
                int elemCount = param.GetElementCount();
                int elemStride = param.GetElementStride();
                if (elemCount == 0 || elemStride == 0) continue;
                    
                if (!PerInstanceData.TryGetValue(hash, out var staging))
                {
                    staging = new PerInstanceStaging
                    {
                        PushConstantSlot = param.PushConstantSlot,
                        ElementStride = elemStride,
                        ElementsPerInstance = elemCount,
                    };
                    PerInstanceData[hash] = staging;
                }
                    
                // Ensure capacity
                int bytesPerInst = staging.BytesPerInstance;
                int needed = (staging.Count + 1) * bytesPerInst;
                if (staging.Data.Length < needed)
                    Array.Resize(ref staging.Data, Math.Max(staging.Data.Length * 2, needed));
                    
                // Copy raw bytes at sequential offset (instance N at offset N * bytesPerInstance)
                param.CopyToStaging(staging.Data, staging.Count * bytesPerInst);
                staging.Count++;
            }
        }
        
        public void Clear()
        {
            Draws.Clear();
            UniqueMeshPartIds.Clear();
            FirstMaterial = null;
            foreach (var staging in PerInstanceData.Values)
                staging.Count = 0;
        }
        
        /// <summary>
        /// Stage a core per-instance value (Descriptor, BoundingSphere, SubbatchId) as raw bytes.
        /// </summary>
        private unsafe void StageCore<T>(int hash, int stride, T value) where T : unmanaged
        {
            if (!PerInstanceData.TryGetValue(hash, out var staging))
            {
                staging = new PerInstanceStaging
                {
                    PushConstantSlot = -1,  // Core data — bound by InstanceBatch, not shader
                    ElementStride = stride,
                    ElementsPerInstance = 1,
                };
                PerInstanceData[hash] = staging;
            }
            int needed = (staging.Count + 1) * stride;
            if (staging.Data.Length < needed)
                Array.Resize(ref staging.Data, Math.Max(staging.Data.Length * 2, needed));
            
            fixed (byte* ptr = &staging.Data[staging.Count * stride])
                *(T*)ptr = value;
            staging.Count++;
        }
    }

    public class CommandBuffer
    {
        private static CommandBuffer current;
        private static readonly Stack<CommandBuffer> stack = new Stack<CommandBuffer>();
        private static readonly Stack<CommandBuffer> freeBuffers = new Stack<CommandBuffer>();

        /// <summary>
        /// Optional GPU-based frustum culler. Set to enable GPU culling.
        /// Initialize with: CommandBuffer.GPUCuller = new GPUCuller(Engine.Device);
        /// </summary>
        public static GPUCuller? GPUCuller { get; set; }
        
        /// <summary>Last frame's opaque draw call count (for title bar stats).</summary>
        public static int LastDrawCallCount { get; set; }
        /// <summary>Last frame's opaque batch count (for title bar stats).</summary>
        public static int LastBatchCount { get; set; }
        
        /// <summary>
        /// Current frustum planes for GPU culling (6 planes as Vector4: xyz=normal, w=distance).
        /// Set by renderer before calling Execute.
        /// </summary>
        public static Vector4[]? CurrentFrustumPlanes { get; set; }

        // We assume 3 frames in flight for DX12 safety
        public const int FrameCount = 3;

        class Pass
        {
            // ThreadLocal buckets for per-thread batching - pre-computed GPU-ready arrays
            private readonly ThreadLocal<Dictionary<BatchKey, DrawBucket>> threadLocalBuckets = 
                new(() => new Dictionary<BatchKey, DrawBucket>(), trackAllValues: true);
            
            // Persistent batches - reused across frames
            private readonly Dictionary<BatchKey, InstanceBatch> batches = new Dictionary<BatchKey, InstanceBatch>();
            private readonly List<InstanceBatch> activeBatches = new List<InstanceBatch>();

            private readonly List<InstanceBatch> allBatches = new List<InstanceBatch>();
            
            /// <summary>
            /// Get the active batches from current frame for shadow rendering access.
            /// </summary>
            public IReadOnlyList<InstanceBatch> ActiveBatches => activeBatches;
            
            /// <summary>
            /// Get ALL registered batches (not just camera-visible). Used by shadow pass
            /// so off-screen objects can still cast shadows into the visible area.
            /// </summary>
            public IReadOnlyList<InstanceBatch> AllBatches => allBatches;

            /// <summary>Some batch has a persistent instance, or something was enqueued this frame.</summary>
            public bool HasDraws
            {
                get
                {
                    foreach (var batch in allBatches)
                        if (batch.PersistentCount > 0) return true;
                    foreach (var buckets in threadLocalBuckets.Values)
                        foreach (var bucket in buckets.Values)
                            if (bucket.Count > 0) return true;
                    return false;
                }
            }
            
            // Shared frustum constant buffers for non-opaque passes (no Hi-Z)
            private static ID3D12Resource[]? _frustumConstantsBuffers;
            private static bool _frustumBuffersInitialized;
            
            private static void EnsureFrustumBuffers(GraphicsDevice device)
            {
                if (_frustumBuffersInitialized) return;
                
                _frustumConstantsBuffers = new ID3D12Resource[FrameCount];
                int bufferSize = 256;
                
                for (int i = 0; i < FrameCount; i++)
                    _frustumConstantsBuffers[i] = device.CreateUploadBuffer(bufferSize);
                _frustumBuffersInitialized = true;
            }
            
            /// <summary>
            /// Upload simple frustum planes (no Hi-Z) for non-opaque passes.
            /// </summary>
            private static ulong UploadSimpleFrustumPlanes(GraphicsDevice device, ReadOnlySpan<Vector4> frustumPlanes, Vector3 cameraPosition, uint sortDirection)
            {
                EnsureFrustumBuffers(device);
                
                int frameIndex = Engine.FrameIndex % FrameCount;
                
                var constants = new GPUCuller.FrustumConstants
                {
                    Plane0 = frustumPlanes[0],
                    Plane1 = frustumPlanes[1],
                    Plane2 = frustumPlanes[2],
                    Plane3 = frustumPlanes[3],
                    Plane4 = frustumPlanes[4],
                    Plane5 = frustumPlanes[5],
                    CameraPosition = cameraPosition,
                    SortDirection = sortDirection,
                };
                
                unsafe
                {
                    void* pData;
                    _frustumConstantsBuffers![frameIndex].Map(0, null, &pData);
                    *(GPUCuller.FrustumConstants*)pData = constants;
                    _frustumConstantsBuffers[frameIndex].Unmap(0);
                }
                
                return _frustumConstantsBuffers![frameIndex].GPUVirtualAddress;
            }

            public void Clear()
            {
                // Clear all thread-local buckets
                foreach (var threadBuckets in threadLocalBuckets.Values)
                    foreach (var bucket in threadBuckets.Values)
                        bucket.Clear();
            }

            public void Add(in DrawCall drawCall)
            {
                // Write to thread-local bucket with pre-computed GPU arrays (no contention)
                var buckets = threadLocalBuckets.Value;
                if (!buckets.TryGetValue(drawCall.Key, out var bucket))
                {
                    bucket = new DrawBucket();
                    buckets[drawCall.Key] = bucket;
                }
                bucket.Add(drawCall.Mesh, drawCall.MeshPartIndex, drawCall.Material, drawCall.MaterialBlock, drawCall.TransformSlot, drawCall.BoneBufferIdx, drawCall.LodManaged, drawCall.NoPointShadow, drawCall.NoSkyCapture, drawCall.ImpostorCut);
            }

            /// <summary>
            /// Create or find a batch for GPU-sourced data (bypasses CPU staging).
            /// Attaches pre-filled buffer SRVs from a compute shader.
            /// </summary>
            public void EnsureGPUBatch(
                BatchKey key, Material material, Mesh mesh, int meshPartId,
                uint descriptorsSRV, uint subbatchIdsSRV,
                int instanceCount, ReadOnlySpan<InstanceBatch.GPUBufferBinding> customBindings)
            {
                if (!batches.TryGetValue(key, out var batch))
                {
                    batch = new InstanceBatch(key, material);
                    batches.Add(key, batch);
                    allBatches.Add(batch);
                }

                // Activate for this frame
                if (batch._activeFrame != Engine.FrameIndex)
                {
                    batch._activeFrame = Engine.FrameIndex;
                    batch.Clear();
                    activeBatches.Add(batch);
                }

                // Attach GPU-generated buffers
                batch.AttachGPUData(
                    descriptorsSRV, subbatchIdsSRV,
                    instanceCount, meshPartId, customBindings);
            }

            /// <summary>Find or create the batch for a key (persistent draws; main thread).</summary>
            public InstanceBatch GetOrCreateBatch(BatchKey key, Material material)
            {
                if (!batches.TryGetValue(key, out var batch))
                {
                    batch = new InstanceBatch(key, material);
                    batches.Add(key, batch);
                    allBatches.Add(batch);
                }
                return batch;
            }

            /// <summary>
            /// Execute this pass: merge buckets, upload, build, cull, draw.
            /// </summary>
            /// <param name="frustumGpuAddr">GPU address of frustum constants. 
            /// If 0, a simple frustum (no Hi-Z) is built internally.</param>
            public void Execute(ID3D12GraphicsCommandList commandList, GraphicsDevice device, RenderPass pass, ulong frustumGpuAddr = 0)
            {
                // 0. Execute custom actions (compute shader dispatches etc.) before batch processing
                if (current.customQueues.TryGetValue(pass, out var actions) && actions.Count > 0)
                {
                    using var _ = _customActionsMarker.Auto(actions.Count);
                    PixMarker.Begin(commandList, "Custom actions");
                    foreach (var action in actions)
                        action(commandList);
                    PixMarker.End(commandList);
                    actions.Clear();
                }

                var batching = _batchingMarker.Auto();

                // Apply persistent add/remove requests queued during Draw(). Must happen before any
                // batch is cleared and merged this frame (persistent records sit in front of the frame's draws).
                FlushPersistent();

                // 1. Batch draw calls by Effect
                activeBatches.Clear();

                int drawCallCount = 0;

                // Batches with persistent instances are active every frame, even with no enqueued draws
                foreach (var batch in allBatches)
                {
                    if (batch.PersistentCount == 0 || batch._activeFrame == Engine.FrameIndex) continue;
                    batch._activeFrame = Engine.FrameIndex;
                    batch.Clear();
                    activeBatches.Add(batch);
                    drawCallCount += batch.PersistentCount;
                }

                // Merge all thread-local buckets into batches with block copy
                foreach (var threadBuckets in threadLocalBuckets.Values)
                {
                    foreach (var kvp in threadBuckets)
                    {
                        var key = kvp.Key;
                        var drawBucket = kvp.Value;
                        
                        if (drawBucket.Count == 0) continue;
                        drawCallCount += drawBucket.Count;
                        
                        // Get or create batch for this key
                        if (!batches.TryGetValue(key, out var batch))
                        {
                            batch = new InstanceBatch(key, drawBucket.FirstMaterial!);
                            batches.Add(key, batch);
                            allBatches.Add(batch);
                        }
                        
                        // Activate batch for this frame
                        if (batch._activeFrame != Engine.FrameIndex)
                        {
                            batch._activeFrame = Engine.FrameIndex;
                            batch.Clear();
                            activeBatches.Add(batch);
                        }
                        
                        // Block-copy pre-computed arrays from bucket
                        batch.MergeFromBucket(drawBucket);
                    }
                }
                
                // Re-add GPU-sourced batches that were activated during Draw() via EnsureGPUBatch.
                // These don't go through the bucket merge path but are already configured.
                foreach (var batch in allBatches)
                {
                    if (batch._isGPUSourced && batch._activeFrame == Engine.FrameIndex
                        && !activeBatches.Contains(batch))
                        activeBatches.Add(batch);
                }
                
                // Batches with nothing to draw this frame must not keep last frame's instance count:
                // the shadow pass walks all batches, not only the active ones.
                foreach (var batch in allBatches)
                {
                    if (batch._activeFrame != Engine.FrameIndex)
                        batch.Deactivate();
                }

                batching.Dispose();
                var build = _buildMarker.Auto(activeBatches.Count);

                // GPU culling requires Culler to be initialized
                bool usingGPUPath = Culler != null && pass == RenderPass.Opaque;

                // 2. Build frustum if not provided externally (only the batches read it: none, none built)
                ulong frustumBufferGPUAddress = frustumGpuAddr;
                if (frustumBufferGPUAddress == 0 && activeBatches.Count > 0)
                {
                    var vpMatrix = Engine.Settings.FreezeFrustum
                        ? Engine.Settings.FrozenViewProjection
                        : Camera.Main.ViewProjection;
                    Span<Vector4> frustumPlanes = stackalloc Vector4[6];
                    new Frustum(vpMatrix).GetPlanes(frustumPlanes);
                    // Sort direction: 0 = front-to-back (opaque), 1 = back-to-front (transparent/forward)
                    uint sortDir = (pass == RenderPass.Forward) ? 1u : 0u;
                    frustumBufferGPUAddress = UploadSimpleFrustumPlanes(device, frustumPlanes, Camera.Main.Position, sortDir);
                }

                // A caller's frustum may carry Hi-Z (the forward pass's: DeferredRenderer.UploadForwardFrustum); what draws over
                // everything (a gizmo) is culled by the plain frustum instead
                ulong plainFrustumAddress = 0;
                foreach (var batch in activeBatches)
                {
                    batch._cullUnoccluded = frustumGpuAddr != 0 && !batch.Material.TestsDepth(pass);
                    if (batch._cullUnoccluded && plainFrustumAddress == 0)
                    {
                        var vp = Engine.Settings.FreezeFrustum ? Engine.Settings.FrozenViewProjection : Camera.Main.ViewProjection;
                        Span<Vector4> planes = stackalloc Vector4[6];
                        new Frustum(vp).GetPlanes(planes);
                        plainFrustumAddress = UploadSimpleFrustumPlanes(device, planes, Camera.Main.Position,
                            pass == RenderPass.Forward ? 1u : 0u);
                    }
                }

                foreach (var batch in activeBatches)
                    batch.Material.SetPass(pass);
                
                // 3. Upload transforms, materials (always needed)
                foreach (var batch in activeBatches)
                    batch.UploadInstanceData(device);
                
                foreach (var batch in activeBatches)
                    batch.Build(device, commandList, frustumBufferGPUAddress);
                
                // 4b. Clear cull stats, dispatch GPU culling, copy stats to readback
                if (usingGPUPath)
                    CommandBuffer.Culler?.ClearCullStats(commandList);
                    
                // All batches stage by stage (Visibility / Compaction / Commands rows, not one per batch)
                PixMarker.Begin(commandList, "Culling");
                InstanceBatch.Cull(commandList, activeBatches, frustumBufferGPUAddress, Culler, plainFrustumAddress);
                PixMarker.End(commandList);
                
                if (usingGPUPath)
                    CommandBuffer.Culler?.CopyCullStatsToReadback(commandList);

                build.Dispose();

                // 7. Draw (topology set per-batch: patch for tessellation, triangle list otherwise)
                using var draw = _drawMarker.Auto(activeBatches.Count);

                // Depth pre-pass (EngineSettings.DepthPrepass): batches whose effect has DepthPrepass and Shade passes
                // write their depth before every opaque batch, then draw Shade in Opaque's place below (Equal test)
                if (pass == RenderPass.Opaque && Engine.Settings.DepthPrepass)
                {
                    PixMarker.Begin(commandList, "Depth pre-pass");
                    foreach (var batch in activeBatches)
                    {
                        if (!batch.Material.HasPass("DepthPrepass") || !batch.Material.HasPass("Shade"))
                            continue;
                        PixMarker.Begin(commandList, batch.ProfileName);
                        batch.Material.SetPass("DepthPrepass");
                        batch.Material.Apply(commandList, device);
                        batch.Draw(commandList, device);
                        batch.Material.SetPass("Shade");
                        PixMarker.End(commandList);
                    }
                    PixMarker.End(commandList);
                }

                // Effects with an OIT pass draw there (OrderIndependentTransparency): here only on the side of a split
                // compare that shows the sorted draws, else not at all. Still built and culled above, as the shadow
                // receivers read their culling.
                bool oitAside = pass == RenderPass.Forward && OrderIndependentTransparency.Active;

                PixMarker.Begin(commandList, "Draws");
                foreach (var batch in activeBatches)
                {
                    bool viaOIT = oitAside && batch.Material.HasPass(RenderPass.OIT);
                    if (viaOIT && !OrderIndependentTransparency.Sorted)
                        continue;

                    using var batchScope = batch.ProfileMarker.Auto(batch.DrawCount);
                    PixMarker.Begin(commandList, batch.ProfileName);
                    if (viaOIT)
                        commandList.RSSetScissorRect(OrderIndependentTransparency.SortedScissor);

                    // Apply Material (PSO)
                    batch.Material.Apply(commandList, device);
                    // Push constant slot 16: debug mode (not touched by command signature slots 2-15)
                    commandList.SetGraphicsRoot32BitConstant(0, (uint)Engine.Settings.DebugVisualizationMode, 16);
                    
                    // Forward pass: set slots 0-1 for transparent shaders (shadow map + composite snapshot) and 9 (the
                    // scene's linear view depth: soft edges, volumes that end at the ground; mesh_common.fx SceneDepthIdx).
                    // These are 'reserved' in opaque/sky shaders and harmless to overwrite; a batch that binds a
                    // per-instance buffer to slot 9 sets it after this, in Draw.
                    // Custom actions (ocean) run before batches and set their own root state.
                    if (pass is RenderPass.Forward or RenderPass.OIT or RenderPass.OITMoments)
                    {
                        var renderer = DeferredRenderer.Current;
                        if (renderer != null)
                        {
                            commandList.SetGraphicsRoot32BitConstant(0, renderer.ShadowMapIndex, 0);
                            commandList.SetGraphicsRoot32BitConstant(0, renderer.CompositeSnapshot?.BindlessIndex ?? 0u, 1);
                            commandList.SetGraphicsRoot32BitConstant(0, renderer.DepthGBuffer?.BindlessIndex ?? 0u, 9);
                        }
                    }
                    // Distortion pass (ScreenDistortion): slot 9 is the hardware depth, which has the water in it
                    // (distortion.hlsli DistortBehind)
                    else if (pass == RenderPass.Distortion)
                        commandList.SetGraphicsRoot32BitConstant(0, DeferredRenderer.Current?.Depth?.BindlessIndex ?? 0u, 9);

                    batch.Draw(commandList, device);
                    if (viaOIT)
                        commandList.RSSetScissorRect(OrderIndependentTransparency.FullScissor);
                    PixMarker.End(commandList);
                }
                PixMarker.End(commandList);

                foreach (var batch in activeBatches)
                    batch.ResetBufferState(commandList);

                bool isOpaque = pass == RenderPass.Opaque;
                
                // Expose stats for title bar
                if (isOpaque)
                {
                    CommandBuffer.LastDrawCallCount = drawCallCount;
                    CommandBuffer.LastBatchCount = activeBatches.Count;
                }
            }

            private static readonly ProfilerMarker _customActionsMarker = ProfilerMarker.Get("Compute dispatches");
            private static readonly ProfilerMarker _batchingMarker = ProfilerMarker.Get("Batching");
            private static readonly ProfilerMarker _buildMarker = ProfilerMarker.Get("Build + cull");
            private static readonly ProfilerMarker _drawMarker = ProfilerMarker.Get("Draw batches");
        }

        private Pass[] passes;
        private Dictionary<RenderPass, List<Action<ID3D12GraphicsCommandList>>> customQueues = new Dictionary<RenderPass, List<Action<ID3D12GraphicsCommandList>>>();
        private Dictionary<RenderPass, List<Action<ID3D12GraphicsCommandList>>> lateQueues = new Dictionary<RenderPass, List<Action<ID3D12GraphicsCommandList>>>();
        
        // Static GPU culler - shared by all batches (never run in parallel)
        public static GPUCuller? Culler { get; private set; }

        // Created and compiled ahead by PrepareCuller, not in use until InitializeCuller
        private static GPUCuller? _preparedCuller;

        /// <summary>
        /// Compile the culler's shaders ahead of InitializeCuller (~1.2 s). Any thread: the editor runs it on a
        /// worker while a project opens. A shader that does not compile is reported by InitializeCuller.
        /// </summary>
        public static void PrepareCuller(GraphicsDevice device)
        {
            var culler = new GPUCuller(device);
            try { culler.CompileShaders(); }
            catch (Exception) { /* InitializeCuller compiles again and reports it */ }
            _preparedCuller = culler;
        }

        /// <summary>Main thread: create the culler's buffers (and compile its shaders unless PrepareCuller did).</summary>
        public static void InitializeCuller(GraphicsDevice device)
        {
            Culler = _preparedCuller ?? new GPUCuller(device);
            _preparedCuller = null;
            Culler.Initialize();
            Debug.Log("[CommandBuffer] GPU Culler initialized");
        }
        
        /// <summary>
        /// Get active batches from a render pass for shadow rendering access.
        /// Returns the instance batches that will be drawn in the specified pass.
        /// </summary>
        public static IReadOnlyList<InstanceBatch>? GetActiveBatches(RenderPass pass)
        {
            return current.passes[(int)pass].ActiveBatches;
        }
        
        /// <summary>
        /// Get ALL registered batches from a render pass, including off-screen objects.
        /// Used by shadow rendering so off-screen casters still cast visible shadows.
        /// </summary>
        public static IReadOnlyList<InstanceBatch>? GetAllBatches(RenderPass pass)
        {
            return current.passes[(int)pass].AllBatches;
        }

        static CommandBuffer()
        {
            current = new CommandBuffer();
        }

        private CommandBuffer()
        {
            passes = new Pass[Enum.GetValues(typeof(RenderPass)).Length];
            for (int i = 0; i < passes.Length; i++) passes[i] = new Pass();
            
            foreach (RenderPass pass in Enum.GetValues(typeof(RenderPass)))
            {
                customQueues[pass] = new List<Action<ID3D12GraphicsCommandList>>();
                lateQueues[pass] = new List<Action<ID3D12GraphicsCommandList>>();
            }
        }

        public static void Enqueue(RenderPass pass, Action<ID3D12GraphicsCommandList> action)
        {
            current.customQueues[pass].Add(action);
        }

        /// <summary>
        /// A custom action that runs after the pass's batches instead of before them: for work that should see the
        /// batches' depth, e.g. the terrain's shading after its depth prepass, so hidden terrain pixels are rejected.
        /// </summary>
        public static void EnqueueLate(RenderPass pass, Action<ID3D12GraphicsCommandList> action)
        {
            current.lateQueues[pass].Add(action);
        }

        /// <summary>
        /// Check if a render pass has any pending custom actions.
        /// Use to skip expensive setup (resource copies, transitions) for empty passes.
        /// </summary>
        public static bool HasPendingCommands(RenderPass pass)
        {
            return current.customQueues[pass].Count > 0;
        }

        /// <summary>
        /// Whether a pass has anything to draw this frame, custom actions and batches alike: for a pass whose setup is worth
        /// leaving out when it has not (ScreenDistortion). Draws out of view count, as nothing is culled yet.
        /// </summary>
        public static bool HasDraws(RenderPass pass)
            => current.customQueues[pass].Count > 0 || current.lateQueues[pass].Count > 0 || current.passes[(int)pass].HasDraws;

        /// <summary>
        /// Register a GPU-sourced batch where per-instance buffers were generated by compute shader.
        /// Bypasses CPU staging: the provided SRV indices point directly at GPU-filled buffers.
        /// </summary>
        public static void EnqueueGPUBatch(
            Material material,
            Mesh mesh,
            int meshPartId,
            uint descriptorsSRV,
            uint subbatchIdsSRV,
            int instanceCount,
            ReadOnlySpan<InstanceBatch.GPUBufferBinding> customBindings = default)
        {
            material.Touch();
            var key = new BatchKey(material.Effect);
            var pass = current.passes[(int)RenderPass.Opaque];

            pass.EnsureGPUBatch(key, material, mesh, meshPartId,
                descriptorsSRV, subbatchIdsSRV, instanceCount, customBindings);
        }


        /// <summary>
        /// Enqueue draw call into all applicable RenderPasses based on the Material's Effect passes.
        /// </summary>
        /// <param name="lodManaged">See <see cref="DrawCall.LodManaged"/>.</param>
        public static void Enqueue(Mesh mesh, int meshPartIndex, Material material, MaterialBlock materialBlock, int transformSlot = -1, uint boneBufferIdx = 0, bool lodManaged = false)
        {
            material.Touch();   // drawn this frame: its on-demand textures stay held while it keeps being drawn
            var key = new BatchKey(material.Effect);
            var drawCall = new DrawCall 
            {
                Key = key,
                Mesh = mesh,
                MeshPartIndex = meshPartIndex,
                Material = material,
                MaterialBlock = materialBlock,
                TransformSlot = transformSlot,
                BoneBufferIdx = boneBufferIdx,
                LodManaged = lodManaged
            };

            // Iterate all passes defined in the Effect and enqueue to each
            foreach (var shaderPass in material.GetPasses())
            {
                if (shaderPass.RenderPass is RenderPass.Shadow or RenderPass.LocalShadow || shaderPass.RenderPass == ShaderPass.NamedOnly)
                    continue;
                current.passes[(int)shaderPass.RenderPass].Add(drawCall);
            }
        }
        
        #region Persistent (GPU-resident) draws

        private struct PersistentOp
        {
            public DrawGroup Group;
            public bool Add;      // false = remove every record of the group
            public DrawCall Call; // Add only
        }

        private static int _lastFlushTick = -1;
        private static readonly List<PersistentOp> _persistentOps = new();
        private static readonly Lock _persistentLock = new();

        /// <summary>
        /// Register a draw that stays in its batches until the group is removed: nothing is enqueued
        /// per frame for it. Same parameters as Enqueue. Thread-safe (callable from parallel Draw());
        /// takes effect at the next pass execution. To change a registered draw, remove the group and
        /// add a new one. <paramref name="farTier"/>: an instance of the far tier's near side (DrawCall.FarTier), giving
        /// way at <paramref name="farProfile"/> (DrawCall.FarProfile).
        /// </summary>
        public static void AddPersistent(DrawGroup group, Mesh mesh, int meshPartIndex, Material material, MaterialBlock materialBlock, int transformSlot, uint boneBufferIdx = 0, bool lodManaged = false, int instanceSlot = 0, bool farTier = false, int farProfile = 0, bool noPointShadow = false, bool noSkyCapture = false, bool impostorCut = false)
        {
            var op = new PersistentOp
            {
                Group = group,
                Add = true,
                Call = new DrawCall
                {
                    Key = new BatchKey(material.Effect),
                    Mesh = mesh,
                    MeshPartIndex = meshPartIndex,
                    Material = material,
                    MaterialBlock = materialBlock,
                    TransformSlot = transformSlot,
                    BoneBufferIdx = boneBufferIdx,
                    LodManaged = lodManaged,
                    NoPointShadow = noPointShadow,
                    NoSkyCapture = noSkyCapture,
                    ImpostorCut = impostorCut,
                    InstanceSlot = instanceSlot,
                    FarTier = farTier,
                    FarProfile = (byte)(farProfile & (Graphics.FarTier.MaxProfiles - 1)),
                }
            };

            // Held from now on: its on-demand textures load and are bound as they arrive (Material.OnDemand.cs)
            material.Acquire();
            lock (group.Held)
                group.Held.Add(material);

            // The slot's surfaces read their mesh blending from it if it blends furthest of the slot's parts
            TransformBuffer.Instance?.OfferMaterial(transformSlot, material);

            lock (_persistentLock)
                _persistentOps.Add(op);
        }

        /// <summary>
        /// Remove every persistent draw of a group. Thread-safe; takes effect at the next pass execution.
        /// </summary>
        public static void RemovePersistent(DrawGroup group)
        {
            // Let go of its materials now. A material nobody else holds binds its fallbacks at once, so the draw's last
            // frame (the removal applies at the next pass execution) never reads a copy that may go
            lock (group.Held)
            {
                foreach (var material in group.Held)
                    material.Release();
                group.Held.Clear();
            }

            lock (_persistentLock)
                _persistentOps.Add(new PersistentOp { Group = group, Add = false });
        }

        /// <summary>
        /// Change the bone buffer SRV index of every record of a group, in place. For skinned meshes:
        /// the Animator's bone buffer is triple-buffered, so its SRV index changes every frame, and
        /// re-registering the draws each frame would defeat the point of persistent draws.
        ///
        /// Safe without a lock from the (parallel) update phase: it only writes this group's own
        /// records in the staging arrays and marks them (atomically) for the next upload of every frame
        /// slot, and batches are only restructured during rendering (FlushPersistent, bucket merge).
        /// Records not applied yet (group registered this frame) get the value from their DrawCall.
        /// </summary>
        public static void SetBoneBuffer(DrawGroup group, uint boneBufferIdx)
        {
            var handles = group.Handles;
            for (int i = 0; i < handles.Count; i++)
                handles[i].Batch.SetPersistentBoneBuffer(handles[i], boneBufferIdx);
        }

        private static List<IPersistentDrawSource> _invalidSources = new();
        private static List<IPersistentDrawSource> _refreshingSources = new();
        private static readonly Lock _invalidLock = new();

        /// <summary>
        /// Ask for <paramref name="source"/>.RefreshDraws() to run before the next frame is rendered.
        /// Thread-safe. The source is responsible for not queueing itself twice.
        /// </summary>
        public static void Invalidate(IPersistentDrawSource source)
        {
            lock (_invalidLock)
                _invalidSources.Add(source);
        }

        /// <summary>
        /// Run RefreshDraws on every invalidated source. Main thread. The renderer calls this before
        /// the transform upload, so a transform slot first allocated by a refresh is uploaded the same
        /// frame; FlushPersistent calls it again for anything invalidated later.
        /// </summary>
        public static void RefreshDrawSources()
        {
            lock (_invalidLock)
            {
                if (_invalidSources.Count == 0) return;
                (_invalidSources, _refreshingSources) = (_refreshingSources, _invalidSources);
            }

            // Outside the lock: a refresh may invalidate other sources (they run next time)
            foreach (var source in _refreshingSources)
                source.RefreshDraws();
            _refreshingSources.Clear();
        }

        /// <summary>
        /// Apply queued persistent adds/removes in order. Main thread, called at the start of every
        /// pass execution but only acting on the first one per tick, so the batches of all passes are
        /// up to date before any is merged or culled and then stay fixed for the frame.
        /// </summary>
        private static void FlushPersistent()
        {
            // Once per tick, at the first pass that executes. Batches must not change after that:
            // the passes of a frame share them (the shadow pass culls the opaque pass's batches), and
            // an add can grow a batch, which disposes and re-creates its GPU buffers. Doing that after
            // the batch was culled would leave the shadow pass recording commands on null buffers.
            // Requests queued mid-frame wait for the next one.
            if (_lastFlushTick == Engine.TickCount) return;
            _lastFlushTick = Engine.TickCount;

            RefreshDrawSources();

            lock (_persistentLock)
            {
                if (_persistentOps.Count == 0) return;

                foreach (var op in _persistentOps)
                {
                    if (op.Add)
                    {
                        // One record per render pass of the material's effect, as Enqueue does
                        foreach (var shaderPass in op.Call.Material.GetPasses())
                        {
                            if (shaderPass.RenderPass is RenderPass.Shadow or RenderPass.LocalShadow || shaderPass.RenderPass == ShaderPass.NamedOnly)
                                continue;
                            var batch = current.passes[(int)shaderPass.RenderPass].GetOrCreateBatch(op.Call.Key, op.Call.Material);
                            op.Group.Handles.Add(batch.AddPersistent(op.Call));
                        }
                    }
                    else
                    {
                        // Each handle goes back for reuse once its record is out (InstanceBatch.Recycle): the group's
                        // list was its only holder
                        foreach (var handle in op.Group.Handles)
                        {
                            handle.Batch.RemovePersistent(handle);
                            InstanceBatch.Recycle(handle);
                        }
                        op.Group.Handles.Clear();
                    }
                }

                _persistentOps.Clear();
            }
        }

        #endregion

        /// <summary>
        /// Enqueue all mesh parts into all applicable RenderPasses based on the Material's Effect passes.
        /// </summary>
        public static void Enqueue(Mesh mesh, Material material, MaterialBlock materialBlock, int transformSlot = -1, uint boneBufferIdx = 0)
        {
            for (int i = 0; i < mesh.MeshParts.Count; i++)
            {
                if (mesh.MeshParts[i].Enabled)
                    Enqueue(mesh, i, material, materialBlock, transformSlot, boneBufferIdx);
            }
        }

        public static void Execute(RenderPass pass, ID3D12GraphicsCommandList commandList, GraphicsDevice device, ulong frustumGpuAddr = 0)
        {
            // 1. Custom Actions (single-threaded submission, no concurrent modification possible)
            var queue = current.customQueues[pass];
            for (int i = 0; i < queue.Count; i++)
                queue[i](commandList);
            queue.Clear();

            // 2. Batches
            current.passes[(int)pass].Execute(commandList, device, pass, frustumGpuAddr);

            // 3. Late custom actions (see EnqueueLate)
            var late = current.lateQueues[pass];
            for (int i = 0; i < late.Count; i++)
                late[i](commandList);
            late.Clear();
        }

        /// <summary>
        /// Execute only the custom actions for a pass WITHOUT clearing. 
        /// Use with ClearCustomActions after a loop.
        /// </summary>
        public static void ExecuteCustomActions(RenderPass pass, ID3D12GraphicsCommandList commandList)
        {
            var queue = current.customQueues[pass];
            for (int i = 0; i < queue.Count; i++)
                queue[i](commandList);
        }

        /// <summary>
        /// Clear custom action queue for a render pass.
        /// </summary>
        public static void ClearCustomActions(RenderPass pass)
        {
            current.customQueues[pass].Clear();
        }

        public static void Clear()
        {
            foreach (var pass in current.passes) pass.Clear();
            foreach (var queue in current.customQueues.Values) queue.Clear();
            foreach (var queue in current.lateQueues.Values) queue.Clear();
        }
    }
}
