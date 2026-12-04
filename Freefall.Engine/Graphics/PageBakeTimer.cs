using System;
using System.Collections.Generic;
using Vortice.Direct3D12;

namespace Freefall.Graphics
{
    /// <summary>
    /// The GPU time each page slice of a terrain map's bake took (TerrainBaker's paint and decoration page bakes), for
    /// <see cref="TerrainMapResidency"/> to size the next frames' slices by time rather than by rows: a timestamp before and
    /// after each slice's dispatch on the frame's own list, resolved into a readback buffer after the bake, read
    /// <see cref="GraphicsDevice.DeferredDisposeFrames"/> ticks later when that list has run (the wait the terrain's other
    /// readbacks keep). Independent of the profiler's queries (GpuProfiler), which only feed its tree. Slices back to back
    /// may overlap on the GPU: a slice's time is from its start to its end, a little more than its own work when they do.
    /// Main thread (Draw takes, the bake's list records).
    /// </summary>
    internal sealed class PageBakeTimer : IDisposable
    {
        /// <summary>One slice: the page, its slot, the rows baked and the GPU milliseconds they took.</summary>
        public readonly record struct Sample(int Level, int Px, int Py, int Slot, int Rows, double Ms);

        private const int Slots = GraphicsDevice.DeferredDisposeFrames + 1;   // a tick's queries kept until they are read
        private const int QueriesPerSlot = 128;                                // two a slice

        private sealed class Frame
        {
            public int Base;               // first query of this slot
            public int Tick = -1;          // the tick whose bakes it holds, -1 = free or read
            public int Count;
            public bool Resolved;
            public readonly List<(int Level, int Px, int Py, int Slot, int Rows, int Q0, int Q1)> Slices = new();
        }

        private readonly Frame[] _frames = new Frame[Slots];
        private ID3D12QueryHeap? _heap;
        private GraphicsBuffer? _readback;
        private double _msPerTick;
        private bool _unavailable;

        private bool EnsureResources()
        {
            if (_heap != null) return true;
            if (_unavailable) return false;
            try
            {
                var device = Engine.Device;
                _heap = device.NativeDevice.CreateQueryHeap<ID3D12QueryHeap>(
                    new QueryHeapDescription(QueryHeapType.Timestamp, Slots * QueriesPerSlot));
                _readback = GraphicsBuffer.CreateReadback<ulong>(Slots * QueriesPerSlot);
                device.CommandQueue.GetTimestampFrequency(out ulong frequency).CheckError();
                _msPerTick = 1000.0 / frequency;
                for (int i = 0; i < Slots; i++) _frames[i] = new Frame { Base = i * QueriesPerSlot };
                return true;
            }
            catch (Exception ex)
            {
                _unavailable = true;
                Debug.LogWarning("PageBakeTimer", $"GPU timestamps unavailable, page bakes go by rows only: {ex.Message}");
                return false;
            }
        }

        // This tick's frame: a slot left from an older tick is taken over (what it held unread is lost)
        private Frame? Current()
        {
            if (!EnsureResources()) return null;
            int tick = Engine.TickCount;
            var frame = _frames[(int)((uint)tick % Slots)];
            if (frame.Tick != tick)
            {
                frame.Tick = tick;
                frame.Count = 0;
                frame.Resolved = false;
                frame.Slices.Clear();
            }
            return frame;
        }

        /// <summary>A timestamp before a slice's dispatch; -1 when there is no room (the slice goes untimed).</summary>
        public int Begin(ID3D12GraphicsCommandList cmd)
        {
            var frame = Current();
            if (frame == null || frame.Count + 2 > QueriesPerSlot) return -1;
            int q = frame.Base + frame.Count++;
            cmd.EndQuery(_heap!, QueryType.Timestamp, (uint)q);
            return q;
        }

        /// <summary>A timestamp after the slice begun with <paramref name="q0"/>, and what it baked.</summary>
        public void End(ID3D12GraphicsCommandList cmd, int q0, int level, int px, int py, int slot, int rows)
        {
            if (q0 < 0) return;
            var frame = Current()!;
            int q1 = frame.Base + frame.Count++;
            cmd.EndQuery(_heap!, QueryType.Timestamp, (uint)q1);
            frame.Slices.Add((level, px, py, slot, rows, q0, q1));
        }

        /// <summary>After the bake's slices: this tick's timestamps into the readback buffer.</summary>
        public void Resolve(ID3D12GraphicsCommandList cmd)
        {
            var frame = _heap != null ? _frames[(int)((uint)Engine.TickCount % Slots)] : null;
            if (frame == null || frame.Tick != Engine.TickCount || frame.Count == 0) return;
            cmd.ResolveQueryData(_heap!, QueryType.Timestamp, (uint)frame.Base, (uint)frame.Count,
                _readback!.Native, (ulong)frame.Base * sizeof(ulong));
            frame.Resolved = true;
        }

        /// <summary>The slices whose lists have run, into <paramref name="into"/>.</summary>
        public unsafe void Take(List<Sample> into)
        {
            if (_heap == null) return;
            int now = Engine.TickCount;
            ulong* stamps = _readback!.ReadPtr<ulong>();
            foreach (var frame in _frames)
            {
                if (frame.Tick < 0 || now - frame.Tick < GraphicsDevice.DeferredDisposeFrames) continue;
                if (frame.Resolved)
                    foreach (var s in frame.Slices)
                    {
                        ulong t0 = stamps[s.Q0], t1 = stamps[s.Q1];
                        if (t1 > t0) into.Add(new Sample(s.Level, s.Px, s.Py, s.Slot, s.Rows, (t1 - t0) * _msPerTick));
                    }
                frame.Tick = -1;
                frame.Slices.Clear();
            }
        }

        public void Dispose()
        {
            var device = Engine.Device;
            device?.DeferDispose(_heap);
            device?.DeferDispose(_readback);
            _heap = null;
            _readback = null;
        }
    }
}
