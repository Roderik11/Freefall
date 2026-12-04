using System;
using System.Collections.Generic;
using Vortice.Direct3D12;

namespace Freefall.Graphics
{
    /// <summary>
    /// The GPU work of a tick that no view draws: a dedicated server's (<see cref="Engine.IsClient"/> false). Work that a
    /// client records into a view's passes (the sea's FFT, its probes) goes here on a server instead, through
    /// <see cref="Enqueue"/>, and <see cref="Run"/> records it on a list of its own after the tick's update, with the
    /// bindless heap bound, and waits for it. Waiting keeps it simple: what it read back is there at the next tick, and the
    /// device's frame-deferred disposals (counted in ticks) can never free what this list still uses.
    /// </summary>
    public static class ComputeFrame
    {
        private static readonly List<Action<ID3D12GraphicsCommandList>> _work = new();
        private static readonly List<Action> _after = new();
        private static ID3D12CommandAllocator? _allocator;
        private static ID3D12GraphicsCommandList? _list;
        private static readonly ProfilerMarker _marker = ProfilerMarker.Get("Compute frame");

        /// <summary>Record this into the tick's compute list. Main thread.</summary>
        public static void Enqueue(Action<ID3D12GraphicsCommandList> work) => _work.Add(work);

        /// <summary>Run this on the main thread once the tick's list has finished on the GPU (a readback's copy is in).</summary>
        public static void AfterCompletion(Action action) => _after.Add(action);

        /// <summary>Work waiting for the next <see cref="Run"/>.</summary>
        public static int Pending => _work.Count;

        /// <summary>Record, submit and wait for the tick's work; nothing when none was asked for. Main thread, from Engine.Tick.</summary>
        public static void Run(GraphicsDevice device)
        {
            if (_work.Count == 0 && _after.Count == 0) return;
            using var _ = _marker.Auto();

            if (_work.Count > 0)
            {
                if (_allocator == null)
                {
                    _allocator = device.NativeDevice.CreateCommandAllocator(CommandListType.Direct);
                    _list = device.NativeDevice.CreateCommandList<ID3D12GraphicsCommandList>(0, CommandListType.Direct, _allocator, null);
                }
                else
                {
                    _allocator.Reset();
                    _list!.Reset(_allocator, null);
                }

                var list = _list!;
                list.SetDescriptorHeaps(1, new[] { device.SrvHeap });
                for (int i = 0; i < _work.Count; i++)
                {
                    try { _work[i](list); }
                    catch (Exception ex) { Debug.LogError("ComputeFrame", $"Recording failed: {ex}"); }
                }
                _work.Clear();
                list.Close();
                device.SubmitAndWait(list);

                // A server presents no view, the trace's usual end of a frame: without this, a load's traced frames never
                // ended and every tick logged its passes for good
                FrameTrace.FrameDone("submitted");
            }

            for (int i = 0; i < _after.Count; i++)
            {
                try { _after[i](); }
                catch (Exception ex) { Debug.LogError("ComputeFrame", $"After the frame: {ex}"); }
            }
            _after.Clear();
        }
    }
}
