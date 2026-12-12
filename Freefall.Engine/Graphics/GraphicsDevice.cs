using System;
using System.Threading;
using Vortice.Direct3D12;
using Vortice.DXGI;
using Vortice.Direct3D;
using Vortice.WIC;
using Vortice.Direct3D12.Debug;
using Vortice.Mathematics;
using static Vortice.Direct3D12.D3D12;

namespace Freefall.Graphics
{
    public class GraphicsDevice : IDisposable
    {
        private ID3D12Device _device = null!;
        private ID3D12CommandQueue _commandQueue = null!;
        private ID3D12CommandQueue _copyQueue = null!;
        private IDXGIFactory5 _factory = null!;
        private IWICImagingFactory2 _wicFactory = null!;
        private ID3D12DescriptorHeap _srvHeap = null!;
        private ID3D12DescriptorHeap _rtvHeap = null!;
        private ID3D12DescriptorHeap _dsvHeap = null!;
        private ID3D12RootSignature _globalRootSignature = null!;
        private int _srvDescriptorSize;
        private bool _disposed;
        
        // Descriptor Management
        private const int MaxBindlessDescriptors = 1000000;
        private readonly Stack<uint> _freeBindlessIndices = new Stack<uint>();
        // The same indices as a set: a release of an index already free is caught (ReleaseBindlessIndex)
        private readonly HashSet<uint> _freeBindlessSet = new();
        private int _badBindlessReleases;
        private uint _nextBindlessIndex = 0;
        private readonly object _bindlessLock = new object();
        private readonly object _queueLock = new object();

        // Cross-queue synchronization: copy queue → direct queue
        private ID3D12Fence _copyFence = null!;
        private long _copyFenceValue = 0;
        private long _lastWaitedCopyFenceValue = 0;
        private readonly object _copyFenceLock = new object();

        // Deferred disposal of upload buffers after async copy completes
        private readonly List<(long fenceValue, ID3D12Resource buffer)> _deferredDisposals = new();
        private readonly object _deferredDisposalLock = new object();


        private int _rtvDescriptorSize;
        private int _rtvDescriptorIndex;
        private readonly Stack<int> _freeRtvIndices = new();

        // Target descriptors the device has in all. TestWorld in the editor took all of the 256 render target views
        // it had until 2026-11-28 (an impostor capture found none left); a descriptor is a few dozen bytes.
        private const int RtvCapacity = 1024, DsvCapacity = 256;
        private int _dsvDescriptorSize;
        private int _dsvDescriptorIndex;
        private readonly Stack<int> _freeDsvIndices = new();

        public ID3D12Device NativeDevice => _device;
        public ID3D12CommandQueue CommandQueue => _commandQueue;
        public ID3D12CommandQueue CopyQueue => _copyQueue;
        public IDXGIFactory5 Factory => _factory;
        public IWICImagingFactory2 WicFactory => _wicFactory;
        public ID3D12DescriptorHeap SrvHeap => _srvHeap;
        public ID3D12RootSignature GlobalRootSignature => _globalRootSignature;

        /// <summary>
        /// Set to true when a DEVICE_REMOVED is detected (via fence returning UINT64_MAX).
        /// Once lost, no GPU operations will succeed until the device is recreated.
        /// </summary>
        public volatile bool IsDeviceLost;

        /// <summary>
        /// When true, ReleaseBindlessIndex calls are silently ignored.
        /// Set during batch eviction to prevent descriptor reuse conflicts.
        /// </summary>
        [ThreadStatic]
        public static bool SuppressBindlessRelease;

        public GraphicsDevice()
        {
            Initialize();
        }

        private GraphicsDevice(bool headless) => IsHeadless = headless;

        /// <summary>
        /// A device with no Direct3D in it, for a dedicated server that has none (<see cref="Engine.HasDevice"/>): letting
        /// go of things works as on a real one (<see cref="DeferDispose"/>, <see cref="ReleaseBindlessIndex"/>, the frame's
        /// upkeep), so code that only disposes and releases needs no check, scripts included; making anything on it
        /// (<see cref="NativeDevice"/> is null) fails at once. Code a server runs keeps to its CPU data instead.
        /// </summary>
        public static GraphicsDevice CreateHeadless() => new(headless: true);

        /// <summary>No Direct3D device behind this one (<see cref="CreateHeadless"/>).</summary>
        public bool IsHeadless { get; }

        /// <summary>
        /// Make the device on WARP, Windows' software adapter, instead of the first hardware one: every Windows has it, no
        /// graphics card or driver needed. Set before the device is made (the server's <c>--warp</c>, or FREEFALL_WARP=1).
        /// For measuring what a server's compute work costs on a machine with no GPU (SERVER_PLAN.md "Hosting with a GPU").
        /// </summary>
        public static bool UseWarp;

        /// <summary>The adapter the device was made on, as DXGI names it.</summary>
        public string AdapterName
        {
            get
            {
                try { return Adapter().Description1.Description; }
                catch { return "?"; }
            }
        }

        public bool DredEnabled { get; private set; }
        public bool DebugLayerEnabled { get; private set; }

        /// <summary>
        /// Print the D3D12 validation messages recorded so far (errors and corruption only) to stdout and
        /// clear them: each kind once, with how often it came, so a rare one is not lost behind one that
        /// repeats every frame (the first 40 used to be all a dump showed). No-op unless the debug layer is
        /// on (FREEFALL_D3DDEBUG=1).
        /// </summary>
        public void DumpDebugMessages(string where)
        {
            if (!DebugLayerEnabled) return;
            try
            {
                using var queue = _device.QueryInterfaceOrNull<ID3D12InfoQueue>();
                if (queue == null) return;

                ulong count = queue.NumStoredMessages;
                var kinds = new Dictionary<MessageId, (string Text, MessageSeverity Severity, int Count)>();
                for (ulong i = 0; i < count; i++)
                {
                    var message = queue.GetMessage(i);
                    if (message.Severity != MessageSeverity.Error && message.Severity != MessageSeverity.Corruption) continue;
                    kinds[message.Id] = kinds.TryGetValue(message.Id, out var seen)
                        ? (seen.Text, seen.Severity, seen.Count + 1)
                        : (message.Description, message.Severity, 1);
                }
                // Through the log, so a published game's player.log has them too
                foreach (var (id, (text, severity, n)) in kinds.Take(40))
                    Debug.LogError($"[D3D12 {severity}] ({where}) {id}{(n > 1 ? $" x{n}" : "")}: {text}");
                queue.ClearStoredMessages();
            }
            catch (Exception ex) { Console.WriteLine($"[D3D12] message dump failed: {ex.Message}"); }
        }
        /// <summary>
        /// With the debug layer on, names a new resource after the code that made it (its first callers), so a
        /// validation message about it says which one it is instead of 'Unnamed ID3D12Resource Object'. A no-op
        /// otherwise. Returns the resource.
        /// </summary>
        public T NameForDebug<T>(T resource) where T : ID3D12Object
        {
            if (!DebugLayerEnabled || resource == null) return resource;
            var names = new List<string>(4);
            foreach (var frame in new System.Diagnostics.StackTrace(1, false).GetFrames())
            {
                var method = frame.GetMethod();
                if (method?.DeclaringType == null) continue;
                names.Add($"{method.DeclaringType.Name}.{method.Name}");
                if (names.Count == 4) break;
            }
            resource.Name = string.Join(" < ", names);
            return resource;
        }

        /// <summary>
        /// With the debug layer on, names a new pipeline state as FrameTrace logs it (effect and pass, or file and
        /// kernel), so a GPU-based validation message names the shader where it says 'Unnamed ID3D12PipelineState
        /// Object'; without debug info in the shaders it gives no file location. A no-op otherwise.
        /// </summary>
        public ID3D12PipelineState NamePipeline(ID3D12PipelineState pipeline, string? name)
        {
            if (DebugLayerEnabled && pipeline != null && name != null) pipeline.Name = name;
            return pipeline!;
        }

        private bool _deviceRemovedLogged;

        /// <summary>What a device-removed reason (ID3D12Device::GetDeviceRemovedReason) means, in a few words.</summary>
        public static string RemovedReasonName(int code) => (uint)code switch
        {
            0x887A0005 => "DXGI_ERROR_DEVICE_REMOVED: a page fault or an invalid command on the GPU",
            0x887A0006 => "DXGI_ERROR_DEVICE_HUNG: the GPU took too long or hung (TDR)",
            0x887A0007 => "DXGI_ERROR_DEVICE_RESET: a badly formed command reset the GPU",
            0x887A0020 => "DXGI_ERROR_DRIVER_INTERNAL_ERROR: the driver failed",
            0x887A0001 => "DXGI_ERROR_INVALID_CALL",
            0x8007000E => "E_OUTOFMEMORY: video memory ran out",
            _ => "unknown"
        };

        /// <summary>
        /// Log the device-removed reason once, plus the DRED page-fault allocations and the last breadcrumbs of each
        /// command list when DRED is enabled. Written to stdout too, since the process usually dies right after.
        /// </summary>
        public unsafe void LogDeviceRemoved(string where)
        {
            if (_deviceRemovedLogged) return;
            _deviceRemovedLogged = true;
            IsDeviceLost = true;

            var sb = new System.Text.StringBuilder();
            int code = _device.DeviceRemovedReason.Code;
            sb.AppendLine($"[DeviceRemoved] detected in {where}: reason 0x{code:X8} ({RemovedReasonName(code)})");
            if (!DredEnabled) sb.AppendLine("  (FREEFALL_DRED=1 adds the faulting allocations and the pass the GPU was in)");
            if (DredEnabled)
            {
                try
                {
                    using var dred = _device.QueryInterface<ID3D12DeviceRemovedExtendedData>();
                    if (dred.GetPageFaultAllocationOutput(out var pf).Success)
                    {
                        sb.AppendLine($"  PageFaultVA 0x{pf.PageFaultVA:X}");
                        for (var n = pf.HeadExistingAllocationNode; n != null; n = n.Next)
                            sb.AppendLine($"  existing alloc: {n.AllocationType} '{n.ObjectName}'");
                        for (var n = pf.HeadRecentFreedAllocationNode; n != null; n = n.Next)
                            sb.AppendLine($"  freed alloc:    {n.AllocationType} '{n.ObjectName}'");
                    }
                    using var dred1 = _device.QueryInterfaceOrNull<ID3D12DeviceRemovedExtendedData1>();
                    if (dred1 != null && dred1.GetAutoBreadcrumbsOutput1(out var bc1).Success)
                    {
                        // Breadcrumb contexts carry the PIX marker names (SetBreadcrumbContextEnablement), so the report
                        // names the render pass the GPU was stuck in, not just the op type.
                        int nodes = 0;
                        for (var n = bc1.HeadAutoBreadcrumbNode; n != null; n = n.Next, nodes++)
                            sb.AppendLine($"  node {nodes}: list '{n.CommandListDebugName}' queue '{n.CommandQueueDebugName}' {(n.LastBreadcrumbValue ?? 0)}/{n.BreadcrumbCount}");
                        sb.AppendLine($"  {nodes} breadcrumb nodes");
                        using (var dred2 = _device.QueryInterfaceOrNull<ID3D12DeviceRemovedExtendedData2>())
                            if (dred2 != null) sb.AppendLine($"  DRED device state: {dred2.DeviceState}");
                        for (var n = bc1.HeadAutoBreadcrumbNode; n != null; n = n.Next)
                        {
                            uint done = (uint)(n.LastBreadcrumbValue ?? 0);
                            if (done >= n.BreadcrumbCount) continue; // this list finished
                            var contexts = new System.Collections.Generic.SortedDictionary<uint, string>();
                            if (n.BreadcrumbContexts != null)
                                foreach (var c in n.BreadcrumbContexts) contexts[c.BreadcrumbIndex] = c.ContextString;
                            sb.AppendLine($"  list '{n.CommandListDebugName ?? "(unnamed)"}': completed {done}/{n.BreadcrumbCount} ops");
                            // Open PIX regions at the stuck op: replay Begin/End events up to it
                            var open = new System.Collections.Generic.List<string>();
                            for (uint i = 0; i < Math.Min(done + 1, n.BreadcrumbCount); i++)
                            {
                                var op = n.CommandHistory[i];
                                if (op.ToString() == "BeginEvent") open.Add(contexts.TryGetValue(i, out var s) ? s : "?");
                                else if (op.ToString() == "EndEvent" && open.Count > 0) open.RemoveAt(open.Count - 1);
                            }
                            sb.AppendLine($"    in: {string.Join(" > ", open)}");
                            for (uint i = (uint)Math.Max(0, (int)done - 6); i < Math.Min(n.BreadcrumbCount, done + 3); i++)
                                sb.AppendLine($"    {(i == done ? ">>" : "  ")} {i}: {n.CommandHistory[i]}{(contexts.TryGetValue(i, out var ctx) ? $" '{ctx}'" : "")}");
                        }
                    }
                    else if (dred.GetAutoBreadcrumbsOutput(out var bc).Success)
                    {
                        for (var n = bc.HeadAutoBreadcrumbNode; n != null; n = n.Next)
                        {
                            uint done = (uint)(n.LastBreadcrumbValue ?? 0);
                            if (done >= n.BreadcrumbCount) continue; // this list finished
                            sb.AppendLine($"  list '{n.CommandListDebugName ?? "(unnamed)"}': completed {done}/{n.BreadcrumbCount} ops");
                            for (uint i = (uint)Math.Max(0, (int)done - 3); i < Math.Min(n.BreadcrumbCount, done + 3); i++)
                                sb.AppendLine($"    {(i == done ? ">>" : "  ")} {i}: {n.CommandHistory[i]}");
                        }
                    }
                }
                catch (Exception ex) { sb.AppendLine($"  DRED query failed: {ex.Message}"); }
            }
            if (GpuBreadcrumbs.Enabled)
                try { sb.Append(GpuBreadcrumbs.Report()); }
                catch (Exception ex) { sb.AppendLine($"  GPU breadcrumbs failed: {ex.Message}"); }
            else sb.AppendLine("  (FREEFALL_BREADCRUMBS=1 names the PIX regions the GPU began and did not finish)");
            var text = sb.ToString();
            Console.WriteLine(text);
            Debug.LogError("GraphicsDevice", text);
        }

        private void Initialize()
        {
            // D3D12 Debug Layer — disabled during scene loading (validation overhead causes TDR)
            // if (D3D12GetDebugInterface(out ID3D12Debug? debug).Success && debug != null)
            // {
            //     debug.EnableDebugLayer();
            //     debug.Dispose();
            // }
            
            // Debug layer (opt-in: FREEFALL_D3DDEBUG=1). Slow, and can itself cause a TDR on heavy scene loads, so it
            // is for hunting an invalid command (a command list that fails to Close, a device removal without a
            // page fault): DumpDebugMessages prints what the validation layer recorded. Must precede device creation.
            // FREEFALL_D3DDEBUG=2 adds GPU-based validation, much slower again: it checks what the shaders reach
            // through the bindless heap (resource states, out-of-range descriptors), which the layer alone cannot.
            var debugMode = Environment.GetEnvironmentVariable("FREEFALL_D3DDEBUG");
            DebugLayerEnabled = debugMode is "1" or "2";
            if (DebugLayerEnabled && D3D12GetDebugInterface(out ID3D12Debug? debugLayer).Success && debugLayer != null)
            {
                debugLayer.EnableDebugLayer();
                if (debugMode == "2")
                    using (var debug1 = debugLayer.QueryInterfaceOrNull<ID3D12Debug1>())
                        debug1?.SetEnableGPUBasedValidation(true);
                debugLayer.Dispose();
            }
            else if (DebugLayerEnabled)
            {
                // The layer is d3d12SDKLayers.dll, which only the Windows "Graphics Tools" optional feature installs
                Debug.LogWarning("GraphicsDevice", "FREEFALL_D3DDEBUG=1 but the D3D12 debug layer is not installed (Windows optional feature \"Graphics Tools\")");
                DebugLayerEnabled = false;
            }

            // DRED (opt-in: FREEFALL_DRED=1): records auto-breadcrumbs + page-fault allocations so a device removal
            // can be traced to the faulting resource / command list (see LogDeviceRemoved). Must precede device creation.
            DredEnabled = Environment.GetEnvironmentVariable("FREEFALL_DRED") == "1";
            if (DredEnabled && D3D12GetDebugInterface(out ID3D12DeviceRemovedExtendedDataSettings? dred).Success && dred != null)
            {
                dred.SetAutoBreadcrumbsEnablement(DredEnablement.ForcedOn);
                dred.SetPageFaultEnablement(DredEnablement.ForcedOn);
                using (var dred1 = dred.QueryInterfaceOrNull<ID3D12DeviceRemovedExtendedDataSettings1>())
                    dred1?.SetBreadcrumbContextEnablement(DredEnablement.ForcedOn); // record PIX marker names
                dred.Dispose();
            }

            _factory = DXGI.CreateDXGIFactory1<IDXGIFactory5>();
            if (UseWarp || Environment.GetEnvironmentVariable("FREEFALL_WARP") == "1")
            {
                UseWarp = true;
                using var warp = _factory.EnumWarpAdapter<IDXGIAdapter>();
                _device = D3D12CreateDevice<ID3D12Device>(warp, FeatureLevel.Level_11_0);
            }
            else
            {
                try
                {
                    _device = D3D12CreateDevice<ID3D12Device>(null, FeatureLevel.Level_11_0);
                }
                catch when (!Engine.IsClient)
                {
                    UseWarp = true;
                    using var warp = _factory.EnumWarpAdapter<IDXGIAdapter>();
                    _device = D3D12CreateDevice<ID3D12Device>(warp, FeatureLevel.Level_11_0);
                }
            }

            // Check Shader Model 6.6 Support (a headless server on a basic display adapter without SM 6.6 falls back to WARP)
            var featureData = new FeatureDataShaderModel { HighestShaderModel = (ShaderModel)0x66 };
            bool sm66Supported = _device.CheckFeatureSupport(Vortice.Direct3D12.Feature.ShaderModel, ref featureData) && (int)featureData.HighestShaderModel >= 0x66;
            if (!sm66Supported && !UseWarp && !Engine.IsClient)
            {
                _device.Dispose();
                UseWarp = true;
                using var warp = _factory.EnumWarpAdapter<IDXGIAdapter>();
                _device = D3D12CreateDevice<ID3D12Device>(warp, FeatureLevel.Level_11_0);
                featureData = new FeatureDataShaderModel { HighestShaderModel = (ShaderModel)0x66 };
                sm66Supported = _device.CheckFeatureSupport(Vortice.Direct3D12.Feature.ShaderModel, ref featureData) && (int)featureData.HighestShaderModel >= 0x66;
            }
            Debug.LogAlways($"[GraphicsDevice] Adapter: {AdapterName}{(UseWarp ? " (WARP, software)" : "")}");
            
            // Check Root Signature Version Support
            var rootSigFeatureData = new FeatureDataRootSignature { HighestVersion = RootSignatureVersion.Version11 };
            _device.CheckFeatureSupport(Vortice.Direct3D12.Feature.RootSignature, ref rootSigFeatureData);

            if (sm66Supported)
            {
                Debug.Log("GraphicsDevice", $"Shader Model 6.6 Supported. Reported: {featureData.HighestShaderModel}");
            }
            else
            {
                Debug.LogWarning("GraphicsDevice", $"Shader Model 6.6 NOT supported. Highest: {featureData.HighestShaderModel}");
            }
            Debug.Log("GraphicsDevice", $"Highest Root Signature Version: {rootSigFeatureData.HighestVersion}");

            _commandQueue = _device.CreateCommandQueue(new CommandQueueDescription(CommandListType.Direct));
            _copyQueue = _device.CreateCommandQueue(new CommandQueueDescription(CommandListType.Copy));
            _copyFence = _device.CreateFence(0);

            // Initialize WIC
            _wicFactory = new IWICImagingFactory2();

            // Initialize SRV Descriptor Heap (Global Bindless Heap)
            _srvHeap = _device.CreateDescriptorHeap(new DescriptorHeapDescription
            {
                Type = DescriptorHeapType.ConstantBufferViewShaderResourceViewUnorderedAccessView,
                DescriptorCount = MaxBindlessDescriptors,
                Flags = DescriptorHeapFlags.ShaderVisible
            });
            _srvDescriptorSize = (int)_device.GetDescriptorHandleIncrementSize(DescriptorHeapType.ConstantBufferViewShaderResourceViewUnorderedAccessView);

            // Slot 0 means "none" everywhere: shaders test an index against 0 before they use it, and releases skip it. So
            // it holds a null descriptor for good (reads through it return 0) and is never handed out. Until 2026-11-08 the
            // first resource made took it: the transform buffer's first upload buffer, which StreamingBuffer.Grow replaced
            // while a scene loaded, freeing the buffer but not the slot (0 is never released). Descriptor 0 then pointed at
            // freed memory, and a load through it that the GPU's compiler issues ahead of the shader's own test of the index
            // (the decoration spawn's hole lookup, HoleTexIdx 0 on a terrain without holes) faulted whenever that memory was
            // not in use again. This NVIDIA driver reports such a fault as DXGI_ERROR_DEVICE_HUNG (TDR), no page fault:
            // TestWorld's play load at Riverside 5 times in 6 (stability/testworld_play_hang.md).
            _device.CreateShaderResourceView(null, new ShaderResourceViewDescription
            {
                Format = Format.R32_Typeless,
                ViewDimension = Vortice.Direct3D12.ShaderResourceViewDimension.Buffer,
                Shader4ComponentMapping = ShaderComponentMapping.Default,
                Buffer = new BufferShaderResourceView { FirstElement = 0, NumElements = 1, Flags = BufferShaderResourceViewFlags.Raw },
            }, _srvHeap.GetCPUDescriptorHandleForHeapStart());
            _nextBindlessIndex = 1;

            Debug.Log("GraphicsDevice", $"Bindless SRV Heap initialized with {MaxBindlessDescriptors} slots.");

            // Initialize RTV Descriptor Heap (Non-Shader Visible)
            _rtvHeap = _device.CreateDescriptorHeap(new DescriptorHeapDescription
            {
                Type = DescriptorHeapType.RenderTargetView,
                DescriptorCount = RtvCapacity,
                Flags = DescriptorHeapFlags.None
            });
            _rtvDescriptorSize = (int)_device.GetDescriptorHandleIncrementSize(DescriptorHeapType.RenderTargetView);

            // Initialize DSV Descriptor Heap (Non-Shader Visible)
            _dsvHeap = _device.CreateDescriptorHeap(new DescriptorHeapDescription
            {
                Type = DescriptorHeapType.DepthStencilView,
                DescriptorCount = DsvCapacity,
                Flags = DescriptorHeapFlags.None
            });
            _dsvDescriptorSize = (int)_device.GetDescriptorHandleIncrementSize(DescriptorHeapType.DepthStencilView);

            CreateGlobalRootSignature();
        }

        private void CreateGlobalRootSignature()
        {
            var rootParameters = new RootParameter1[]
            {
                new RootParameter1(new RootConstants(3, 0, 40), ShaderVisibility.All), // Slot 0: Push Constants (mapped to b3) (40 dwords)
                new RootParameter1(RootParameterType.ConstantBufferView, new RootDescriptor1(0, 0), ShaderVisibility.All), // Slot 1: Scene Constants (b0)
                new RootParameter1(RootParameterType.ConstantBufferView, new RootDescriptor1(1, 0), ShaderVisibility.All), // Slot 2: Object/Terrain Constants (b1)
                new RootParameter1(RootParameterType.ConstantBufferView, new RootDescriptor1(2, 0), ShaderVisibility.All), // Slot 3: Tiling Constants (b2)
                new RootParameter1(RootParameterType.ConstantBufferView, new RootDescriptor1(4, 0), ShaderVisibility.All), // Slot 4: TextureIndices (b4)
            };

            var staticSamplers = new StaticSamplerDescription[]
            {
                new StaticSamplerDescription(ShaderVisibility.All, 0, 0) { Filter = Filter.Anisotropic, MaxAnisotropy = 16, AddressU = TextureAddressMode.Wrap, AddressV = TextureAddressMode.Wrap, AddressW = TextureAddressMode.Wrap },
                new StaticSamplerDescription(ShaderVisibility.All, 1, 0) { Filter = Filter.MinMagMipPoint, AddressU = TextureAddressMode.Clamp, AddressV = TextureAddressMode.Clamp, AddressW = TextureAddressMode.Clamp },
                new StaticSamplerDescription(ShaderVisibility.All, 2, 0) { Filter = Filter.MinMagMipLinear, AddressU = TextureAddressMode.Clamp, AddressV = TextureAddressMode.Clamp, AddressW = TextureAddressMode.Clamp },
                new StaticSamplerDescription(ShaderVisibility.All, 3, 0) { Filter = Filter.ComparisonMinMagLinearMipPoint, AddressU = TextureAddressMode.Clamp, AddressV = TextureAddressMode.Clamp, AddressW = TextureAddressMode.Clamp, ComparisonFunction = ComparisonFunction.LessEqual }, // Shadow maps use standard Z (orthographic)
                new StaticSamplerDescription(ShaderVisibility.All, 4, 0) { Filter = Filter.MinMagMipLinear, AddressU = TextureAddressMode.Wrap, AddressV = TextureAddressMode.Wrap, AddressW = TextureAddressMode.Wrap }, // Trilinear wrap for displacement/height maps
            };

            // D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED = 0x400. Not SAMPLER_HEAP_DIRECTLY_INDEXED
            // (0x800): no shader indexes SamplerDescriptorHeap (the samplers are the static ones above) and no
            // sampler heap is ever bound, which that flag requires before every root signature set.
            var flags = RootSignatureFlags.None | (RootSignatureFlags)0x400;
            
            var desc = new VersionedRootSignatureDescription(new RootSignatureDescription1(flags, rootParameters, staticSamplers));
            _globalRootSignature = _device.CreateRootSignature(desc);
            Debug.Log("GraphicsDevice", "Global Bindless Root Signature created (Directly Indexed, Version 1.1).");

            CreateCommandSignatures();
        }

        private void CreateCommandSignatures()
        {
            Debug.Log("GraphicsDevice", $"Creating Command Signatures. RootSig: {_globalRootSignature.NativePointer:X}");
            
            // DrawInstanced Argument
            // IndirectArgumentDescription(IndirectArgumentType type, int constantBufferSlot = 0, int constantBufferVisiblity = 0, int descriptorTableSlot = 0, int descriptorTableNumDescriptors = 0) 
            // Actually usually it's just Type. Let's try explicit struct initialization if constructor fails.
            // Or typically: new IndirectArgumentDescription(IndirectArgumentType.Draw) works in some wrappers.
            // Vortice likely requires explicitly all or using struct initializer.
            // Let's assume constructor is (Type, ...).
            
            var argsDraw = new IndirectArgumentDescription[]
            {
                new IndirectArgumentDescription { Type = IndirectArgumentType.Draw }
            };

            // CreateCommandSignature(CommandSignatureDescription, ID3D12RootSignature)
            int strideDraw = System.Runtime.InteropServices.Marshal.SizeOf<DrawInstancedArguments>();
            Debug.Log("GraphicsDevice", $"DrawInstanced Stride: {strideDraw} (Expected 16)");
            
            var descDraw = new CommandSignatureDescription(strideDraw, argsDraw);
            try {
                _drawInstancedSignature = _device.CreateCommandSignature<ID3D12CommandSignature>(descDraw, null);
            } catch (Exception ex) {
                Debug.LogError("GraphicsDevice", $"Creating DrawInstancedSignature: {ex.Message}");
                // throw; // Let it continue to try the next one? No, it will crash later.
            }

            // DrawIndexedInstanced Argument
            var argsDrawIndexed = new IndirectArgumentDescription[]
            {
                new IndirectArgumentDescription { Type = IndirectArgumentType.DrawIndexed }
            };
            
            int strideIndexed = System.Runtime.InteropServices.Marshal.SizeOf<DrawIndexedInstancedArguments>();
             Debug.Log("GraphicsDevice", $"DrawIndexedInstanced Stride: {strideIndexed} (Expected 20)");

            var descDrawIndexed = new CommandSignatureDescription(strideIndexed, argsDrawIndexed);
            try {
                _drawIndexedInstancedSignature = _device.CreateCommandSignature<ID3D12CommandSignature>(descDrawIndexed, null);
            } catch (Exception ex) {
                 Debug.LogError("GraphicsDevice", $"Creating DrawIndexedInstancedSignature: {ex.Message}");
            }

            // Bindless command signature: 2 root constants + DrawInstanced
            // Per-draw: MeshPartId (slot 2) + InstanceBaseOffset (slot 3)
            // VS looks up mesh buffer indices from MeshRegistry using MeshPartId
            var constantArg = new IndirectArgumentDescription();
            constantArg.Type = IndirectArgumentType.Constant;
            constantArg.Constant.RootParameterIndex = 0;           // Root parameter 0 (push constants)
            constantArg.Constant.DestOffsetIn32BitValues = 2;      // Start at slot 2
            constantArg.Constant.Num32BitValuesToSet = 2;          // 2 slots (2-3): MeshPartId + InstanceBaseOffset
            
            var bindlessArgs = new IndirectArgumentDescription[]
            {
                constantArg,
                new IndirectArgumentDescription { Type = IndirectArgumentType.Draw }
            };
            
            // Stride = 2 constants (8 bytes) + DrawInstancedArguments (16 bytes) = 24 bytes
            int bindlessStride = 2 * sizeof(uint) + System.Runtime.InteropServices.Marshal.SizeOf<DrawInstancedArguments>();
            var bindlessDesc = new CommandSignatureDescription(bindlessStride, bindlessArgs);
            
            try {
                _bindlessCommandSignature = _device.CreateCommandSignature<ID3D12CommandSignature>(bindlessDesc, _globalRootSignature);
                Debug.Log("GraphicsDevice", $"Bindless command signature created ({bindlessStride} byte stride)");
            } catch (Exception ex) {
                Debug.LogError("GraphicsDevice", $"Creating BindlessCommandSignature: {ex.Message}");
            }

            // Mesh-mode terrain decorators: 14 root constants (slots 2-15, see CS_BinMeshInstances) + DrawInstanced.
            // They used BindlessCommandSignature after it shrank to 2 constants / 24 bytes, so the 72-byte commands
            // were read as garbage draw args (descriptor indices as vertex/instance counts) and slots 4-15 were
            // never set — nothing rendered, and it is a GPU-hang hazard as soon as a mesh decorator exists.
            var meshDecoConstants = new IndirectArgumentDescription();
            meshDecoConstants.Type = IndirectArgumentType.Constant;
            meshDecoConstants.Constant.RootParameterIndex = 0;
            meshDecoConstants.Constant.DestOffsetIn32BitValues = 2;
            meshDecoConstants.Constant.Num32BitValuesToSet = 14;
            var meshDecoArgs = new IndirectArgumentDescription[]
            {
                meshDecoConstants,
                new IndirectArgumentDescription { Type = IndirectArgumentType.Draw }
            };
            int meshDecoStride = 14 * sizeof(uint) + System.Runtime.InteropServices.Marshal.SizeOf<DrawInstancedArguments>(); // 72
            try {
                _meshDecoCommandSignature = _device.CreateCommandSignature<ID3D12CommandSignature>(
                    new CommandSignatureDescription(meshDecoStride, meshDecoArgs), _globalRootSignature);
            } catch (Exception ex) {
                Debug.LogError("GraphicsDevice", $"Creating MeshDecoCommandSignature: {ex.Message}");
            }

            // BindlessCommandSignature as an indexed draw: the 2 constants, the mesh's index buffer, DrawIndexed
            // (IndexedDrawCommand, 48 bytes with padding)
            var indexedArgs = new IndirectArgumentDescription[]
            {
                constantArg,
                new IndirectArgumentDescription { Type = IndirectArgumentType.IndexBufferView },
                new IndirectArgumentDescription { Type = IndirectArgumentType.DrawIndexed }
            };
            try {
                _indexedCommandSignature = _device.CreateCommandSignature<ID3D12CommandSignature>(
                    new CommandSignatureDescription(IndirectDrawSizes.IndexedCommandSize, indexedArgs), _globalRootSignature);
            } catch (Exception ex) {
                Debug.LogError("GraphicsDevice", $"Creating IndexedCommandSignature: {ex.Message}");
            }

            // DispatchMesh command signature: 3 uints (groupsX, groupsY, groupsZ)
            var argsDispatchMesh = new IndirectArgumentDescription[]
            {
                new IndirectArgumentDescription { Type = IndirectArgumentType.DispatchMesh }
            };
            int strideMesh = 3 * sizeof(uint); // 12 bytes
            var descMesh = new CommandSignatureDescription(strideMesh, argsDispatchMesh);
            try {
                _dispatchMeshSignature = _device.CreateCommandSignature<ID3D12CommandSignature>(descMesh, null);
                Debug.Log("GraphicsDevice", $"DispatchMesh command signature created ({strideMesh} byte stride)");
            } catch (Exception ex) {
                Debug.LogError("GraphicsDevice", $"Creating DispatchMeshSignature: {ex.Message}");
            }

            // Compute Dispatch command signature: 3 uints (groupsX, groupsY, groupsZ)
            var argsDispatch = new IndirectArgumentDescription[]
            {
                new IndirectArgumentDescription { Type = IndirectArgumentType.Dispatch }
            };
            int strideDispatch = 3 * sizeof(uint); // 12 bytes
            var descDispatch = new CommandSignatureDescription(strideDispatch, argsDispatch);
            try {
                _dispatchSignature = _device.CreateCommandSignature<ID3D12CommandSignature>(descDispatch, null);
                Debug.Log("GraphicsDevice", $"Dispatch command signature created ({strideDispatch} byte stride)");
            } catch (Exception ex) {
                Debug.LogError("GraphicsDevice", $"Creating DispatchSignature: {ex.Message}");
            }
        }

        private ID3D12CommandSignature _drawInstancedSignature;
        private ID3D12CommandSignature _drawIndexedInstancedSignature;
        private ID3D12CommandSignature _bindlessCommandSignature = null!;
        private ID3D12CommandSignature _meshDecoCommandSignature = null!;
        private ID3D12CommandSignature? _indexedCommandSignature;
        private ID3D12CommandSignature _dispatchMeshSignature;
        private ID3D12CommandSignature _dispatchSignature;

        public ID3D12CommandSignature DrawInstancedSignature => _drawInstancedSignature;
        public ID3D12CommandSignature DrawIndexedInstancedSignature => _drawIndexedInstancedSignature;
        /// <summary>Bindless command signature with 14 root constants + DrawInstanced</summary>
        public ID3D12CommandSignature BindlessCommandSignature => _bindlessCommandSignature;
        /// <summary>14 root constants (slots 2-15) + DrawInstanced, 72-byte stride — mesh-mode terrain decorators.</summary>
        public ID3D12CommandSignature MeshDecoCommandSignature => _meshDecoCommandSignature;
        /// <summary>2 root constants (slots 2-3) + index buffer view + DrawIndexed, 48-byte stride (IndexedDrawCommand).</summary>
        public ID3D12CommandSignature? IndexedCommandSignature => _indexedCommandSignature;
        /// <summary>DispatchMesh indirect command signature (3 uints: X, Y, Z)</summary>
        public ID3D12CommandSignature DispatchMeshSignature => _dispatchMeshSignature;
        /// <summary>Compute Dispatch indirect command signature (3 uints: X, Y, Z)</summary>
        public ID3D12CommandSignature DispatchSignature => _dispatchSignature;

        public void Dispose()
        {
            if (_disposed) return;
            
            _srvHeap?.Dispose();
            _rtvHeap?.Dispose();
            _dsvHeap?.Dispose();
            _globalRootSignature?.Dispose();
            _drawInstancedSignature?.Dispose();
            _drawIndexedInstancedSignature?.Dispose();
            _bindlessCommandSignature?.Dispose();
            _meshDecoCommandSignature?.Dispose();
            _indexedCommandSignature?.Dispose();
            _dispatchMeshSignature?.Dispose();
            _dispatchSignature?.Dispose();
            _wicFactory?.Dispose();
            _copyFence?.Dispose();
            _copyQueue?.Dispose();
            _commandQueue?.Dispose();
            _device?.Dispose();
            _factory?.Dispose();
            _disposed = true;
        }

        public ID3D12DescriptorHeap RtvHeap => _rtvHeap;
        public ID3D12DescriptorHeap DsvHeap => _dsvHeap;
        public int SrvDescriptorSize => _srvDescriptorSize;

        public CpuDescriptorHandle AllocateRtv()
        {
             int index;
             if (_freeRtvIndices.Count > 0)
                 index = _freeRtvIndices.Pop();
             else
             {
                 if (_rtvDescriptorIndex >= RtvCapacity) throw new InvalidOperationException("Out of RTV descriptors");
                 index = _rtvDescriptorIndex++;
             }
             return _rtvHeap.GetCPUDescriptorHandleForHeapStart() + (index * _rtvDescriptorSize);
        }

        public void FreeRtv(CpuDescriptorHandle handle)
        {
            int index = (int)(handle.Ptr - _rtvHeap.GetCPUDescriptorHandleForHeapStart().Ptr) / _rtvDescriptorSize;
            _freeRtvIndices.Push(index);
        }

        public CpuDescriptorHandle AllocateDsv()
        {
             int index;
             if (_freeDsvIndices.Count > 0)
                 index = _freeDsvIndices.Pop();
             else
             {
                 if (_dsvDescriptorIndex >= DsvCapacity) throw new InvalidOperationException("Out of DSV descriptors");
                 index = _dsvDescriptorIndex++;
             }
             return _dsvHeap.GetCPUDescriptorHandleForHeapStart() + (index * _dsvDescriptorSize);
        }

        public void FreeDsv(CpuDescriptorHandle handle)
        {
            int index = (int)(handle.Ptr - _dsvHeap.GetCPUDescriptorHandleForHeapStart().Ptr) / _dsvDescriptorSize;
            _freeDsvIndices.Push(index);
        }

        public CpuDescriptorHandle AllocateSrv(out GpuDescriptorHandle gpuHandle)
        {
            return AllocateSrvRange(1, out gpuHandle, out _);
        }

        public CpuDescriptorHandle AllocateSrv(out GpuDescriptorHandle gpuHandle, out uint index)
        {
            return AllocateSrvRange(1, out gpuHandle, out index);
        }

        public CpuDescriptorHandle AllocateSrvRange(int count, out GpuDescriptorHandle gpuHandle)
        {
            return AllocateSrvRange(count, out gpuHandle, out _);
        }

        public CpuDescriptorHandle AllocateSrvRange(int count, out GpuDescriptorHandle gpuHandle, out uint index)
        {
            // For simplicity in this transition, we'll just bump the next bindless index
            // and assume it's at the start of the heap for legacy range compatibility if needed.
            // But ideally, all callers move to AllocateBindlessIndex().
            
            index = 0;
            if (count == 1)
            {
                index = AllocateBindlessIndex();
            }
            else
            {
                // Simple contiguous allocation for ranges
                lock (_bindlessLock)
                {
                    index = _nextBindlessIndex;
                    _nextBindlessIndex += (uint)count;
                    if (_nextBindlessIndex > MaxBindlessDescriptors)
                        throw new InvalidOperationException("Out of bindless descriptors.");
                }
            }

            var cpuHandleAvailable = _srvHeap.GetCPUDescriptorHandleForHeapStart() + ((int)index * _srvDescriptorSize);
            gpuHandle = _srvHeap.GetGPUDescriptorHandleForHeapStart() + ((int)index * _srvDescriptorSize);

            return cpuHandleAvailable;
        }

        public uint AllocateBindlessIndex()
        {
            lock (_bindlessLock)
            {
                if (_freeBindlessIndices.Count > 0)
                {
                    var reused = _freeBindlessIndices.Pop();
                    _freeBindlessSet.Remove(reused);
                    return reused;
                }

                if (_nextBindlessIndex >= MaxBindlessDescriptors)
                    throw new InvalidOperationException("Out of bindless descriptors.");

                return _nextBindlessIndex++;
            }
        }

        /// <summary>
        /// Give an index back. A second release of the same index (or of one never handed out) is ignored and logged:
        /// pushed twice, the index would go to two owners later, and the first one's descriptor would be overwritten
        /// under it (a UAV clear on a render target's view: the access violation in InstanceBatch.ClearUav after a resize).
        /// </summary>
        public void ReleaseBindlessIndex(uint index)
        {
            if (index == 0) return;               // the null descriptor's slot, never handed out (Initialize)
            if (SuppressBindlessRelease) return; // Intentional leak during batch eviction

            lock (_bindlessLock)
            {
                if (index >= _nextBindlessIndex || !_freeBindlessSet.Add(index))
                {
                    if (_badBindlessReleases++ < 20)
                        Debug.LogWarning("GraphicsDevice", $"Bindless index {index} released twice or never allocated: ignored\n{Environment.StackTrace}");
                    return;
                }
                _freeBindlessIndices.Push(index);
            }
        }

        public CpuDescriptorHandle GetCpuHandle(uint index)
        {
            return _srvHeap.GetCPUDescriptorHandleForHeapStart() + ((int)index * _srvDescriptorSize);
        }

        public GpuDescriptorHandle GetGpuHandle(uint index)
        {
            return _srvHeap.GetGPUDescriptorHandleForHeapStart() + ((int)index * _srvDescriptorSize);
        }

        // Reset per-frame temporary descriptor allocations (deprecated for Bindless, but kept for compatibility)
        public void MarkPermanentDescriptors() { }
        public void ResetTemporaryDescriptors() { }

        /// <summary>
        /// Thread-safe command list submission. Use this instead of CommandQueue.ExecuteCommandList directly.
        /// The list runs after every copy submitted before it (a GPU-side wait, see <see cref="WaitForCopyQueue"/>),
        /// so what a copy uploads may be used by the next list whoever recorded it: nobody needs to CPU-wait for copies.
        /// </summary>
        public void SubmitCommandList(ID3D12GraphicsCommandList commandList)
        {
            lock (_queueLock)
            {
                WaitForCopiesLocked();
                _commandQueue.ExecuteCommandList(commandList);
            }
        }

        /// <summary>
        /// Thread-safe submit + GPU wait. For upload operations (textures, meshes) from any thread.
        /// Submits and signals under lock, then waits for completion outside the lock so the 
        /// render thread isn't blocked from submitting frames during the wait.
        /// </summary>
        public void SubmitAndWait(ID3D12GraphicsCommandList commandList)
        {
            var fence = _device.CreateFence(0);
            lock (_queueLock)
            {
                WaitForCopiesLocked();
                _commandQueue.ExecuteCommandList(commandList);
                _commandQueue.Signal(fence, 1);
            }
            // Use event-based wait instead of spin-polling — yields CPU to GPU driver. Until the list has run, however
            // long the work queued before it takes: callers read what it wrote as soon as this returns. A 5 s cap
            // returned early behind a 16 km terrain's bake at 1 m per vertex, and the height readback read its first
            // batch of pages before the copy into it ran (all zeros: the first row of pages saved flat, 2026-11-07).
            if (fence.CompletedValue < 1)
            {
                if (fence.CompletedValue == ulong.MaxValue) { IsDeviceLost = true; }
                else
                {
                    using var waitEvent = new AutoResetEvent(false);
                    fence.SetEventOnCompletion(1, waitEvent.SafeWaitHandle.DangerousGetHandle());
                    long waitStarted = System.Diagnostics.Stopwatch.GetTimestamp();
                    while (!waitEvent.WaitOne(5000))
                    {
                        ulong done = fence.CompletedValue;
                        if (done == ulong.MaxValue || _device.DeviceRemovedReason.Failure) { IsDeviceLost = true; break; }
                        if (done >= 1) break;
                        Debug.LogWarning("GraphicsDevice",
                            $"SubmitAndWait: the GPU is still busy after {System.Diagnostics.Stopwatch.GetElapsedTime(waitStarted).TotalSeconds:0} s; waiting on");
                    }
                    if (fence.CompletedValue == ulong.MaxValue) IsDeviceLost = true;
                }
            }

            // Proactively check for delayed TDR — the fence can signal success
            // but the device may already be dead (TDR detection is asynchronous).
            if (!IsDeviceLost)
            {
                var hr = _device.DeviceRemovedReason;
                if (hr.Failure)
                {
                    IsDeviceLost = true;
                    Debug.LogWarning("GraphicsDevice", $"Delayed device removal detected after SubmitAndWait: 0x{hr.Code:X8}");
                }
            }

            fence.Dispose();
        }

        /// <summary>
        /// Submit a command list to the dedicated copy queue and CPU-wait for completion.
        /// Also signals the cross-queue fence so the direct queue can sync before rendering.
        /// Safe to call from any thread (background loading, etc).
        /// </summary>
        public void CopyQueueSubmitAndWait(ID3D12GraphicsCommandList commandList)
        {
            long targetValue;
            lock (_copyFenceLock)
            {
                // Execute before claiming the fence value: if it throws, no value is left that is never signaled
                // (WaitForCopyQueue would make the direct queue wait on it forever).
                _copyQueue.ExecuteCommandList(commandList);
                targetValue = ++_copyFenceValue;
                _copyQueue.Signal(_copyFence, (ulong)targetValue);
            }
            // CPU-wait for the copy to complete
            while (_copyFence.CompletedValue < (ulong)targetValue)
            {
                if (_copyFence.CompletedValue == ulong.MaxValue) { IsDeviceLost = true; break; }
                Thread.Sleep(1);
            }
        }

        /// <summary>
        /// Submit a command list to the copy queue WITHOUT waiting.
        /// Returns the fence value — the caller must keep upload buffers alive until this value completes.
        /// Throttled: after every MaxPendingCopies submissions, CPU-waits for the batch to drain
        /// so the copy queue doesn't flood and stall the render thread.
        /// </summary>
        private int _pendingCopies;
        private const int MaxPendingCopies = 16;

        public long CopyQueueSubmit(ID3D12GraphicsCommandList commandList)
        {
            long targetValue;
            bool shouldDrain;

            lock (_copyFenceLock)
            {
                _copyQueue.ExecuteCommandList(commandList); // before claiming the value, see CopyQueueSubmitAndWait
                targetValue = ++_copyFenceValue;
                _copyQueue.Signal(_copyFence, (ulong)targetValue);
                shouldDrain = (++_pendingCopies >= MaxPendingCopies);
                if (shouldDrain) _pendingCopies = 0;
            }

            // Drain outside the lock so other threads can still submit
            if (shouldDrain)
            {
                while (_copyFence.CompletedValue < (ulong)targetValue)
                {
                    if (_copyFence.CompletedValue == ulong.MaxValue) { IsDeviceLost = true; break; }
                    Thread.Sleep(1); // Yield CPU to GPU driver
                }
            }

            return targetValue;
        }

        /// <summary>
        /// Schedule an upload buffer for disposal once a copy fence value completes.
        /// Thread-safe.
        /// </summary>
        public void DeferUploadBufferDisposal(long fenceValue, ID3D12Resource uploadBuffer)
        {
            lock (_deferredDisposalLock)
            {
                _deferredDisposals.Add((fenceValue, uploadBuffer));
            }
        }

        /// <summary>
        /// Dispose any upload buffers whose copy fence has completed.
        /// Call periodically (e.g. once per frame or after load).
        /// </summary>
        public void FlushDeferredDisposals()
        {
            lock (_deferredDisposalLock)
            {
                ulong completed = _copyFence.CompletedValue;
                for (int i = _deferredDisposals.Count - 1; i >= 0; i--)
                {
                    if ((ulong)_deferredDisposals[i].fenceValue <= completed)
                    {
                        _deferredDisposals[i].buffer.Dispose();
                        _deferredDisposals.RemoveAt(i);
                    }
                }
            }
        }

        // ── Frame-deferred disposal of arbitrary GPU-owning objects ──
        // The renderer keeps RenderView.FrameCount frames in flight, so a resource referenced by the
        // command list recorded last frame must outlive that many Present()s. Anything a component
        // Destroy() would otherwise dispose immediately (structured buffers, compute PSOs, upload
        // buffers) goes through here instead. Flushed once per tick from Engine.Run.

        /// <summary>Ticks after which whatever a tick's lists read is free again, wherever in a tick it is asked: the frames
        /// in flight and one more (UploadPool, the terrain's readbacks wait as long).</summary>
        internal const int DeferredDisposeFrames = 3 + 1;
        private readonly List<(IDisposable resource, int tickToDispose)> _frameDeferredDisposals = new();

        private IDXGIAdapter3? _memoryAdapter;

        /// <summary>
        /// The adapter's local (video) memory as the OS counts it for this process, in MiB: in use now, and the budget it
        /// gives the process (DXGI QueryVideoMemoryInfo). Null when the adapter cannot be asked. For engine_stats.
        /// </summary>
        public object? DescribeVideoMemory()
            => VideoMemory() is { } vm
                ? new { usageMiB = Math.Round(vm.usage / 1048576.0, 1), budgetMiB = Math.Round(vm.budget / 1048576.0, 1) }
                : null;

        /// <summary>The adapter's local memory in bytes as the OS counts it for this process: in use and its budget.</summary>
        public (long usage, long budget)? VideoMemory()
        {
            try
            {
                var info = Adapter().QueryVideoMemoryInfo(0, MemorySegmentGroup.Local);
                return ((long)info.CurrentUsage, (long)info.Budget);
            }
            catch
            {
                return null;
            }
        }

        /// <summary>
        /// The PCI vendor id of the device's adapter: 0x10DE NVIDIA, 0x1002 AMD, 0x8086 Intel; 0 when it cannot be asked.
        /// DLSS is asked for only on NVIDIA's (Upscaling.Dlss.Available).
        /// </summary>
        public uint VendorId
        {
            get
            {
                try { return (uint)Adapter().Description1.VendorId; }
                catch { return 0; }
            }
        }

        // The DXGI adapter the device was made on (by its LUID)
        private IDXGIAdapter3 Adapter()
        {
            long luid = _device.AdapterLuid;
            // LUID is { uint LowPart; int HighPart }: the same 8 bytes as the long D3D12 hands back
            return _memoryAdapter ??= _factory.EnumAdapterByLuid<IDXGIAdapter3>(
                System.Runtime.CompilerServices.Unsafe.As<long, Vortice.Luid>(ref luid));
        }

        /// <summary>The descriptor heaps the device keeps (the bindless one, RTV, DSV), in bytes.</summary>
        public long DescriptorHeapBytes()
        {
            long Of(ID3D12DescriptorHeap? heap)
                => heap == null ? 0 : (long)heap.Description.DescriptorCount * _device.GetDescriptorHandleIncrementSize(heap.Description.Type);
            return Of(_srvHeap) + Of(_rtvHeap) + Of(_dsvHeap);
        }

        /// <summary>
        /// ID3D12Device.CreateCommittedResource, recorded in the VRAM ledger (<see cref="GpuMemory"/>) under the calling
        /// method, or <paramref name="owner"/> when given; <paramref name="detail"/> says what it is (a texture's name).
        /// Every resource the engine keeps is made through here, so engine_stats can say where video memory goes.
        /// </summary>
        public ID3D12Resource CreateCommittedResource(HeapProperties heapProperties, HeapFlags heapFlags,
            ResourceDescription description, ResourceStates initialState, ClearValue? optimizedClearValue = null,
            string? owner = null, string? detail = null,
            [System.Runtime.CompilerServices.CallerFilePath] string callerFile = "",
            [System.Runtime.CompilerServices.CallerMemberName] string callerMember = "")
        {
            var resource = _device.CreateCommittedResource(heapProperties, heapFlags, description, initialState, optimizedClearValue);
            GpuMemory.Track(_device, resource, heapProperties.Type,
                owner ?? $"{System.IO.Path.GetFileNameWithoutExtension(callerFile)}.{callerMember}", detail);
            return resource;
        }

        /// <summary>
        /// Dispose <paramref name="resource"/> once every frame currently in flight has finished.
        /// Safe to call from Update/Destroy on the main thread; pass null to no-op.
        /// </summary>
        public void DeferDispose(IDisposable? resource)
        {
            if (resource == null) return;
            lock (_deferredDisposalLock)
                _frameDeferredDisposals.Add((resource, Engine.TickCount + DeferredDisposeFrames));
        }

        /// <summary>
        /// Return a bindless slot to the free list once every frame currently in flight has finished.
        /// For the descriptors of a raw resource that goes through <see cref="DeferDispose"/>: a slot freed
        /// at once can be handed out and rewritten while those frames still index the heap with it.
        /// Pass 0 to no-op.
        /// </summary>
        public void DeferReleaseBindlessIndex(uint index)
        {
            if (index == 0) return;
            DeferDispose(new DeferredBindlessIndex(this, index));
        }

        private sealed class DeferredBindlessIndex(GraphicsDevice device, uint index) : IDisposable
        {
            public void Dispose() => device.ReleaseBindlessIndex(index);
        }

        /// <summary>Release frame-deferred resources whose grace period has elapsed. Called once per tick.</summary>
        public void FlushFrameDeferredDisposals()
        {
            lock (_deferredDisposalLock)
            {
                // Dispose what is due (last first, as always), then keep the rest in one pass: removing each due entry
                // from the middle of the list was quadratic after a scene clear, ~0.2 s on Eldermoor
                var list = _frameDeferredDisposals;
                int now = Engine.TickCount;
                for (int i = list.Count - 1; i >= 0; i--)
                {
                    if (now >= list[i].tickToDispose)
                    {
                        try { list[i].resource.Dispose(); }
                        catch (Exception ex) { Debug.LogWarning("GraphicsDevice", $"Deferred dispose failed: {ex.Message}"); }
                    }
                }
                int keep = 0;
                for (int i = 0; i < list.Count; i++)
                    if (now < list[i].tickToDispose) list[keep++] = list[i];
                list.RemoveRange(keep, list.Count - keep);
            }
        }

        /// <summary>
        /// Make the direct (render) queue GPU-wait for any NEW copy queue operations
        /// submitted since the last call. Skips the wait if no new copies have happened.
        /// This is a GPU-side wait — the CPU returns immediately.
        /// </summary>
        public void WaitForCopyQueue()
        {
            lock (_queueLock)
                WaitForCopiesLocked();
        }

        // Under _queueLock: the wait has to come before the list it protects, and _lastWaitedCopyFenceValue is shared
        private void WaitForCopiesLocked()
        {
            long pendingValue;
            lock (_copyFenceLock)
            {
                pendingValue = _copyFenceValue;
            }
            if (pendingValue > _lastWaitedCopyFenceValue)
            {
                _commandQueue.Wait(_copyFence, (ulong)pendingValue);
                _lastWaitedCopyFenceValue = pendingValue;
            }
        }

        public ID3D12Resource CreateTexture2D(Format format, int width, int height, int arraySize = 1, int mipLevels = 1, ResourceFlags flags = ResourceFlags.None, ResourceStates initialState = ResourceStates.Common, Color4? clearValue = null, float? depthClearValue = null)
        {
            var desc = ResourceDescription.Texture2D(format, (uint)width, (uint)height, (ushort)arraySize, (ushort)mipLevels, 1, 0, flags);
            
            ClearValue? optimizedClearValue = null;
            if (clearValue.HasValue && (flags & ResourceFlags.AllowRenderTarget) != 0)
            {
                optimizedClearValue = new ClearValue(format, clearValue.Value);
            }
            else if ((flags & ResourceFlags.AllowDepthStencil) != 0)
            {
                // Default depth clear value
                Format clearFormat = format;
                if (format == Format.R32_Typeless) clearFormat = Format.D32_Float;
                else if (format == Format.R16_Typeless) clearFormat = Format.D16_UNorm;
                else if (format == Format.R24G8_Typeless) clearFormat = Format.D24_UNorm_S8_UInt;

                float clearDepth = depthClearValue ?? 0.0f; // Default: reverse-Z far plane
                optimizedClearValue = new ClearValue(clearFormat, clearDepth, 0);
            }

            try
            {
                return NameForDebug(CreateCommittedResource(
                    new HeapProperties(HeapType.Default),
                    HeapFlags.None,
                    desc,
                    initialState,
                    optimizedClearValue));
            }
            catch (Exception ex)
            {
                var reason = _device.DeviceRemovedReason;
                Debug.LogError("GraphicsDevice", $"CreateCommittedResource FAILED: {ex.Message}");
                Debug.LogError("GraphicsDevice", $"DeviceRemovedReason: {reason}");
                Debug.LogError("GraphicsDevice", $"Format: {format}, Size: {width}x{height}, Flags: {flags}, State: {initialState}");
                throw;
            }
        }

        public ID3D12Resource CreateTexture3D(Format format, int width, int height, int depth, int mipLevels = 1, ResourceFlags flags = ResourceFlags.None, ResourceStates initialState = ResourceStates.Common)
        {
            var desc = new ResourceDescription
            {
                Dimension = ResourceDimension.Texture3D,
                Width = (ulong)width,
                Height = (uint)height,
                DepthOrArraySize = (ushort)depth,
                MipLevels = (ushort)mipLevels,
                Format = format,
                SampleDescription = new SampleDescription(1, 0),
                Layout = TextureLayout.Unknown,
                Flags = flags
            };

            return NameForDebug(CreateCommittedResource(
                new HeapProperties(HeapType.Default),
                HeapFlags.None,
                desc,
                initialState,
                null));
        }

        public void CreateRenderTargetView(ID3D12Resource resource, RenderTargetViewDescription? desc, CpuDescriptorHandle handle)
        {
            _device.CreateRenderTargetView(resource, desc, handle);
        }

        public void CreateDepthStencilView(ID3D12Resource resource, DepthStencilViewDescription? desc, CpuDescriptorHandle handle)
        {
            _device.CreateDepthStencilView(resource, desc, handle);
        }

        public void CreateShaderResourceView(ID3D12Resource resource, ShaderResourceViewDescription? desc, CpuDescriptorHandle handle)
        {
            _device.CreateShaderResourceView(resource, desc, handle);
        }


        public ID3D12Resource CreateUploadBuffer(int size, string? owner = null)
        {
             return CreateCommittedResource(
                new Vortice.Direct3D12.HeapProperties(HeapType.Upload),
                HeapFlags.None,
                ResourceDescription.Buffer((ulong)size),
                ResourceStates.GenericRead,
                null, owner);
        }

        public ID3D12Resource CreateUploadBuffer<T>(T[] data) where T : unmanaged
        {
             int size = data.Length * System.Runtime.InteropServices.Marshal.SizeOf<T>();
             var buffer = CreateCommittedResource(
                new Vortice.Direct3D12.HeapProperties(HeapType.Upload),
                HeapFlags.None,
                ResourceDescription.Buffer((ulong)size),
                ResourceStates.GenericRead,
                null);

            unsafe
            {
                void* pData;
                buffer.Map(0, null, &pData);
                var span = new Span<T>(pData, data.Length);
                data.CopyTo(span);
                buffer.Unmap(0);
            }
            return buffer;
        }

        public void CreateStructuredBufferSRV(ID3D12Resource resource, uint numElements, uint stride, uint bindlessIndex)
        {
            var srvDesc = new ShaderResourceViewDescription
            {
                Format = Format.Unknown,
                ViewDimension = Vortice.Direct3D12.ShaderResourceViewDimension.Buffer,
                Shader4ComponentMapping = ShaderComponentMapping.Default,
                Buffer = new BufferShaderResourceView
                {
                    FirstElement = 0,
                    NumElements = numElements,
                    StructureByteStride = stride,
                    Flags = BufferShaderResourceViewFlags.None
                }
            };
            _device.CreateShaderResourceView(resource, srvDesc, GetCpuHandle(bindlessIndex));
        }

        /// <summary>
        /// Create a default (GPU-only) buffer for UAV usage.
        /// </summary>
        public ID3D12Resource CreateDefaultBuffer(int size, ResourceFlags flags = ResourceFlags.AllowUnorderedAccess)
        {
            return NameForDebug(CreateCommittedResource(
                new HeapProperties(HeapType.Default),
                HeapFlags.None,
                ResourceDescription.Buffer((ulong)size, flags),
                ResourceStates.Common,
                null));
        }

        /// <summary>
        /// Create a UAV descriptor for a structured buffer at a bindless index.
        /// </summary>
        public void CreateStructuredBufferUAV(ID3D12Resource resource, uint numElements, uint stride, uint bindlessIndex)
        {
            var uavDesc = new UnorderedAccessViewDescription
            {
                Format = Format.Unknown,
                ViewDimension = UnorderedAccessViewDimension.Buffer,
                Buffer = new BufferUnorderedAccessView
                {
                    FirstElement = 0,
                    NumElements = numElements,
                    StructureByteStride = stride,
                    CounterOffsetInBytes = 0,
                    Flags = BufferUnorderedAccessViewFlags.None
                }
            };
            _device.CreateUnorderedAccessView(resource, null, uavDesc, GetCpuHandle(bindlessIndex));
        }

        /// <summary>
        /// Create a raw R32_Typeless UAV descriptor at a bindless index.
        /// </summary>
        public void CreateRawBufferUAV(ID3D12Resource resource, uint numElements, uint bindlessIndex)
        {
            var uavDesc = new UnorderedAccessViewDescription
            {
                Format = Format.R32_Typeless,
                ViewDimension = UnorderedAccessViewDimension.Buffer,
                Buffer = new BufferUnorderedAccessView
                {
                    FirstElement = 0,
                    NumElements = numElements,
                    Flags = BufferUnorderedAccessViewFlags.Raw,
                }
            };
            _device.CreateUnorderedAccessView(resource, null, uavDesc, GetCpuHandle(bindlessIndex));
        }

        /// <summary>
        /// Create a raw R32_Typeless SRV descriptor at a bindless index.
        /// </summary>
        public void CreateRawBufferSRV(ID3D12Resource resource, uint numElements, uint bindlessIndex)
        {
            var srvDesc = new ShaderResourceViewDescription
            {
                Format = Format.R32_Typeless,
                ViewDimension = Vortice.Direct3D12.ShaderResourceViewDimension.Buffer,
                Shader4ComponentMapping = ShaderComponentMapping.Default,
                Buffer = new BufferShaderResourceView
                {
                    FirstElement = 0,
                    NumElements = numElements,
                    Flags = BufferShaderResourceViewFlags.Raw,
                }
            };
            _device.CreateShaderResourceView(resource, srvDesc, GetCpuHandle(bindlessIndex));
        }

        /// <summary>
        /// Create a non-shader-visible CPU descriptor handle for ClearUnorderedAccessViewUint on a raw buffer (raw or typed
        /// views only: a clear is not defined on structured ones). The caller keeps <paramref name="heap"/> alive for as long as
        /// it clears and disposes it with the buffer: dropped, the collector frees it and the handle points at freed memory.
        /// </summary>
        public CpuDescriptorHandle AllocateRawClearHandle(ID3D12Resource resource, uint numElements, out ID3D12DescriptorHeap heap)
        {
            heap = _device.CreateDescriptorHeap(new DescriptorHeapDescription
            {
                Type = DescriptorHeapType.ConstantBufferViewShaderResourceViewUnorderedAccessView,
                DescriptorCount = 1,
                Flags = DescriptorHeapFlags.None
            });
            var handle = heap.GetCPUDescriptorHandleForHeapStart();
            var uavDesc = new UnorderedAccessViewDescription
            {
                Format = Format.R32_Typeless,
                ViewDimension = UnorderedAccessViewDimension.Buffer,
                Buffer = new BufferUnorderedAccessView
                {
                    FirstElement = 0,
                    NumElements = numElements,
                    Flags = BufferUnorderedAccessViewFlags.Raw,
                }
            };
            _device.CreateUnorderedAccessView(resource, null, uavDesc, handle);
            return handle;
        }
        
        /// <summary>
        /// Create a compute pipeline state from shader bytecode.
        /// Uses the global root signature.
        /// </summary>
        public ID3D12PipelineState CreateComputePipelineState(byte[] shaderBytecode, string? name = null)
        {
            var desc = new ComputePipelineStateDescription
            {
                RootSignature = _globalRootSignature,
                ComputeShader = shaderBytecode
            };
            FrameTrace.Pipeline("compute", name);
            return NamePipeline(_device.CreateComputePipelineState(desc), name);
        }
    }

    [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
    public struct DrawInstancedArguments
    {
        public int VertexCountPerInstance;
        public int InstanceCount;
        public int StartVertexLocation;
        public int StartInstanceLocation;
    }

    [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
    public struct DrawIndexedInstancedArguments
    {
        public int IndexCountPerInstance;
        public int InstanceCount;
        public int StartIndexLocation;
        public int BaseVertexLocation;
        public int StartInstanceLocation;
    }
}
