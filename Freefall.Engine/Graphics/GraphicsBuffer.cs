using System;
using System.Runtime.CompilerServices;
using Vortice.Direct3D12;
using Vortice.Mathematics;

namespace Freefall.Graphics
{
    /// <summary>
    /// General-purpose GPU buffer with auto-managed bindless descriptors and resource state tracking.
    /// Wraps a single ID3D12Resource (default or upload heap) with optional SRV and UAV.
    /// For triple-buffered upload buffers with dirty tracking, use StreamingBuffer&lt;T&gt; instead.
    /// </summary>
    public class GraphicsBuffer : IDisposable
    {
        private readonly GraphicsDevice _device;
        private readonly ID3D12Resource _resource;
        private readonly CpuDescriptorHandle _clearCpuHandle;
        private readonly bool _hasClearHandle;
        // The clear's view in the shader-visible heap (0: the UAV itself, raw already) and the CPU heap its copy lives in
        private readonly uint _clearIndex;
        private readonly ID3D12DescriptorHeap? _clearHeap;
        private ResourceStates _currentState;
        private bool _disposed;

        /// <summary>Native D3D12 resource.</summary>
        public ID3D12Resource Native => _resource;

        /// <summary>Bindless SRV index (0 if not created).</summary>
        public uint SrvIndex { get; }

        /// <summary>Bindless UAV index (0 if not created).</summary>
        public uint UavIndex { get; }

        /// <summary>Number of elements in the buffer.</summary>
        public int ElementCount { get; }

        /// <summary>Byte stride per element.</summary>
        public int Stride { get; }

        /// <summary>Total size in bytes.</summary>
        public int SizeInBytes => ElementCount * Stride;

        /// <summary>Current resource state for transition tracking.</summary>
        public ResourceStates CurrentState => _currentState;

        /// <summary>Persistently mapped pointer for readback buffers (IntPtr.Zero if not mapped).</summary>
        public IntPtr MappedPtr { get; }

        private GraphicsBuffer(
            GraphicsDevice device,
            ID3D12Resource resource,
            int elementCount,
            int stride,
            uint srvIndex,
            uint uavIndex,
            ResourceStates initialState,
            CpuDescriptorHandle clearCpuHandle,
            bool hasClearHandle,
            IntPtr mappedPtr = default,
            uint clearIndex = 0,
            ID3D12DescriptorHeap? clearHeap = null)
        {
            _device = device;
            _resource = resource;
            ElementCount = elementCount;
            Stride = stride;
            SrvIndex = srvIndex;
            UavIndex = uavIndex;
            _currentState = initialState;
            _clearCpuHandle = clearCpuHandle;
            _hasClearHandle = hasClearHandle;
            _clearIndex = clearIndex;
            _clearHeap = clearHeap;
            MappedPtr = mappedPtr;
        }

        // ────────────── State Management ──────────────

        /// <summary>
        /// Emit a resource barrier if current state differs from target. No-op if already in target state.
        /// </summary>
        public void Transition(ID3D12GraphicsCommandList cmd, ResourceStates target)
        {
            if (_currentState == target) return;
            cmd.ResourceBarrierTransition(_resource, _currentState, target);
            _currentState = target;
        }

        /// <summary>
        /// Emit a UAV barrier for read-after-write synchronization on this buffer.
        /// </summary>
        public void UAVBarrier(ID3D12GraphicsCommandList cmd)
        {
            cmd.ResourceBarrier(new ResourceBarrier(new ResourceUnorderedAccessViewBarrier(_resource)));
        }

        /// <summary>
        /// Clear the UAV to the specified value. Requires UAV to have been created.
        /// </summary>
        public void ClearUAV(ID3D12GraphicsCommandList cmd, Int4 clearValue)
        {
            if (UavIndex == 0 || !_hasClearHandle)
                throw new InvalidOperationException("GraphicsBuffer has no UAV or was not created with ClearUAV support.");

            cmd.ClearUnorderedAccessViewUint(
                _device.GetGpuHandle(_clearIndex != 0 ? _clearIndex : UavIndex),
                _clearCpuHandle,
                _resource,
                clearValue);
        }

        // ────────────── Factory Methods ──────────────

        /// <summary>
        /// Create a GPU-only (default heap) structured buffer with optional SRV and/or UAV.
        /// </summary>
        public static GraphicsBuffer CreateStructured<T>(
            int count,
            bool srv = false,
            bool uav = false,
            ResourceStates initialState = ResourceStates.Common) where T : unmanaged
        {
            var device = Engine.Device;
            int stride = Unsafe.SizeOf<T>();
            int size = count * stride;

            var resource = device.CreateDefaultBuffer(size);

            uint srvIndex = 0;
            if (srv)
            {
                srvIndex = device.AllocateBindlessIndex();
                device.CreateStructuredBufferSRV(resource, (uint)count, (uint)stride, srvIndex);
            }

            uint uavIndex = 0;
            if (uav)
            {
                uavIndex = device.AllocateBindlessIndex();
                device.CreateStructuredBufferUAV(resource, (uint)count, (uint)stride, uavIndex);
            }
            return Structured(device, resource, count, stride, srvIndex, uavIndex, initialState);
        }

        /// <summary>
        /// Create a GPU-only (default heap) structured buffer with explicit stride (no generic type).
        /// </summary>
        public static GraphicsBuffer CreateStructured(
            int count,
            int stride,
            bool srv = false,
            bool uav = false,
            ResourceStates initialState = ResourceStates.Common)
        {
            var device = Engine.Device;
            int size = count * stride;

            var resource = device.CreateDefaultBuffer(size);

            uint srvIndex = 0;
            if (srv)
            {
                srvIndex = device.AllocateBindlessIndex();
                device.CreateStructuredBufferSRV(resource, (uint)count, (uint)stride, srvIndex);
            }

            uint uavIndex = 0;
            if (uav)
            {
                uavIndex = device.AllocateBindlessIndex();
                device.CreateStructuredBufferUAV(resource, (uint)count, (uint)stride, uavIndex);
            }
            return Structured(device, resource, count, stride, srvIndex, uavIndex, initialState);
        }

        /// <summary>
        /// A structured buffer, clearable when it has a UAV: the clear goes through a raw view of the same bytes in a bindless
        /// slot and a CPU heap of its own (ClearUnorderedAccessView* is not defined on structured views).
        /// </summary>
        private static GraphicsBuffer Structured(GraphicsDevice device, ID3D12Resource resource, int count, int stride,
                                                 uint srvIndex, uint uavIndex, ResourceStates initialState)
        {
            int size = count * stride;
            if (uavIndex == 0 || size % 4 != 0)
                return new GraphicsBuffer(device, resource, count, stride, srvIndex, uavIndex, initialState, default, false);

            uint clearIndex = device.AllocateBindlessIndex();
            device.CreateRawBufferUAV(resource, (uint)(size / 4), clearIndex);
            var clearHandle = device.AllocateRawClearHandle(resource, (uint)(size / 4), out var clearHeap);
            return new GraphicsBuffer(device, resource, count, stride, srvIndex, uavIndex, initialState, clearHandle, true,
                                      clearIndex: clearIndex, clearHeap: clearHeap);
        }

        /// <summary>
        /// Create a GPU-only (default heap) raw R32 buffer with optional SRV and/or UAV.
        /// Used for counters, indirect args, and other raw uint buffers.
        /// </summary>
        public static GraphicsBuffer CreateRaw(
            int elementCount,
            bool srv = false,
            bool uav = false,
            bool clearable = false,
            ResourceStates initialState = ResourceStates.Common)
        {
            var device = Engine.Device;
            int size = elementCount * 4;

            var resource = device.CreateDefaultBuffer(size);

            uint srvIndex = 0;
            if (srv)
            {
                srvIndex = device.AllocateBindlessIndex();
                device.CreateRawBufferSRV(resource, (uint)elementCount, srvIndex);
            }

            uint uavIndex = 0;
            CpuDescriptorHandle clearHandle = default;
            bool hasClear = false;
            ID3D12DescriptorHeap? clearHeap = null;
            if (uav)
            {
                uavIndex = device.AllocateBindlessIndex();
                device.CreateRawBufferUAV(resource, (uint)elementCount, uavIndex);

                if (clearable)
                {
                    clearHandle = device.AllocateRawClearHandle(resource, (uint)elementCount, out clearHeap);
                    hasClear = true;
                }
            }

            return new GraphicsBuffer(device, resource, elementCount, 4, srvIndex, uavIndex, initialState, clearHandle, hasClear, clearHeap: clearHeap);
        }

        /// <summary>
        /// Create an upload heap structured buffer with SRV (for CPU→GPU data like constant arrays).
        /// When mapped=true, the buffer is persistently mapped — use WritePtr for writes.
        /// </summary>
        public static unsafe GraphicsBuffer CreateUpload<T>(int count, bool mapped = false, bool srv = true, string? owner = null)
            where T : unmanaged
        {
            var device = Engine.Device;
            int stride = Unsafe.SizeOf<T>();
            int size = Math.Max(256, count * stride);

            var resource = device.CreateUploadBuffer(size, owner);

            // No view for a buffer only copied from (srv: false): 0, as GraphicsBuffer.SrvIndex says
            uint srvIndex = 0;
            if (srv)
            {
                srvIndex = device.AllocateBindlessIndex();
                device.CreateStructuredBufferSRV(resource, (uint)count, (uint)stride, srvIndex);
            }

            IntPtr mappedPtr = default;
            if (mapped)
            {
                void* pData;
                resource.Map(0, null, &pData);
                mappedPtr = (IntPtr)pData;
            }

            return new GraphicsBuffer(device, resource, count, stride, srvIndex, 0,
                ResourceStates.GenericRead, default, false, mappedPtr);
        }

        /// <summary>
        /// Create a persistently mapped upload heap buffer for use as a root constant buffer.
        /// Bind via Native.GPUVirtualAddress with SetComputeRootConstantBufferView.
        /// Write via WritePtr, no Map/Unmap needed.
        /// </summary>
        public static unsafe GraphicsBuffer CreateConstantBuffer<T>() where T : unmanaged
        {
            var device = Engine.Device;
            int stride = Unsafe.SizeOf<T>();
            int size = (stride + 255) & ~255;  // 256-byte aligned for CBV

            var resource = device.CreateUploadBuffer(size);

            // Persistently map — upload CBs stay mapped for their lifetime
            void* pData;
            resource.Map(0, null, &pData);

            return new GraphicsBuffer(device, resource, 1, stride, 0, 0,
                ResourceStates.GenericRead, default, false, (IntPtr)pData);
        }

        /// <summary>
        /// Get a typed write pointer to persistently mapped upload data (constant buffers, etc).
        /// </summary>
        public unsafe T* WritePtr<T>() where T : unmanaged
        {
            if (MappedPtr == IntPtr.Zero)
                throw new InvalidOperationException("Buffer is not persistently mapped.");
            return (T*)MappedPtr;
        }

        /// <summary>
        /// Create a readback heap buffer, persistently mapped for CPU reads.
        /// Use CopyBufferRegion to copy GPU results into this buffer, then read via ReadPtr.
        /// </summary>
        public static unsafe GraphicsBuffer CreateReadback<T>(int count) where T : unmanaged
        {
            var device = Engine.Device;
            int stride = Unsafe.SizeOf<T>();
            int size = count * stride;

            var resource = device.CreateCommittedResource(
                new HeapProperties(HeapType.Readback),
                HeapFlags.None,
                ResourceDescription.Buffer((ulong)size),
                ResourceStates.CopyDest,
                null);

            // Persistently map — readback buffers stay mapped for their lifetime
            void* pData;
            resource.Map(0, null, &pData);

            return new GraphicsBuffer(device, resource, count, stride, 0, 0,
                ResourceStates.CopyDest, default, false, (IntPtr)pData);
        }

        /// <summary>
        /// Get a typed read pointer to the persistently mapped readback data.
        /// </summary>
        public unsafe T* ReadPtr<T>() where T : unmanaged
        {
            if (MappedPtr == IntPtr.Zero)
                throw new InvalidOperationException("Buffer is not mapped for readback.");
            return (T*)MappedPtr;
        }

        /// <summary>
        /// Map the buffer for CPU write access. Only valid for upload buffers.
        /// </summary>
        public unsafe T* Map<T>() where T : unmanaged
        {
            void* ptr;
            _resource.Map(0, null, &ptr);
            return (T*)ptr;
        }

        /// <summary>
        /// Unmap the buffer after CPU writes.
        /// </summary>
        public void Unmap()
        {
            _resource.Unmap(0);
        }

        /// <summary>
        /// Upload a span of data to an upload buffer via Map/Unmap.
        /// </summary>
        public unsafe void Upload<T>(ReadOnlySpan<T> data) where T : unmanaged
        {
            void* ptr;
            _resource.Map(0, null, &ptr);
            if (ptr == null)
            {
                Debug.LogWarning("GraphicsBuffer", "Map returned null pointer (device lost?)");
                return;
            }
            data.CopyTo(new Span<T>(ptr, data.Length));
            _resource.Unmap(0);
        }

        // ────────────── Dispose ──────────────

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;

            _resource?.Dispose();

            if (SrvIndex > 0)
                _device.ReleaseBindlessIndex(SrvIndex);
            if (UavIndex > 0)
                _device.ReleaseBindlessIndex(UavIndex);
            if (_clearIndex > 0)
                _device.ReleaseBindlessIndex(_clearIndex);
            _clearHeap?.Dispose();
        }
    }
}
