using System;
using System.Collections.Generic;
using System.Numerics;

namespace Freefall.Graphics
{
    /// <summary>
    /// Upload buffers written once and read by one tick's lists, kept and handed out again instead of made anew: a buffer
    /// rented in tick T is rented again no sooner than T + <see cref="GraphicsDevice.DeferredDisposeFrames"/>, when every
    /// list that read it has run (the wait <see cref="GraphicsDevice.DeferDispose"/> keeps), wherever in a tick either rent
    /// is made. Every rent gets a buffer of its own, so two in one tick never share one: a bake's buffer must not change
    /// under a bake still on the GPU (TerrainBaker's page shapes: rewriting them fed the earlier bake a changing list, a GPU
    /// hang).
    ///
    /// Persistently mapped (<see cref="GraphicsBuffer.WritePtr{T}"/>), with a structured SRV of <typeparamref name="T"/>
    /// over the buffer's capacity, or none for a buffer only copied from. Capacities are powers of two, and a rent takes
    /// the smallest free one that fits; a buffer not rented for <see cref="IdleTicks"/> goes. Main thread, or one thread at
    /// a time (a lock keeps the list).
    ///
    /// Until 2026-12-04 the terrain's page streams (heights, page tables, page shapes, the surf) made a committed upload
    /// buffer, a descriptor and its view per use and let it go a few ticks later: several of each a frame in a flight.
    /// </summary>
    public sealed class UploadPool<T> : IDisposable where T : unmanaged
    {
        /// <summary>Ticks a buffer may lie unrented before it goes.</summary>
        public const int IdleTicks = 600;

        private sealed class Entry
        {
            public required GraphicsBuffer Buffer;
            public required int Capacity;
            public int FreeAt;     // the tick from which it may be rented again
            public int LastRent;   // the tick it was last rented in
        }

        private readonly List<Entry> _entries = new();
        private readonly string _owner;
        private readonly int _minimum;
        private readonly bool _srv;
        private readonly object _lock = new();
        private int _trimmedAt;

        /// <param name="owner">The name the buffers go under in the GPU memory ledger (engine_stats gpuMemory).</param>
        /// <param name="minimum">The least capacity a buffer is made with, in elements.</param>
        /// <param name="srv">A structured view of T over each buffer (false: copied from only).</param>
        public UploadPool(string owner, int minimum = 64, bool srv = true)
        {
            _owner = owner;
            _minimum = Math.Max(1, minimum);
            _srv = srv;
        }

        /// <summary>Buffers kept now, rented or not.</summary>
        public int Count
        {
            get { lock (_lock) return _entries.Count; }
        }

        /// <summary>
        /// A mapped buffer of at least <paramref name="count"/> elements for this tick's lists, its contents whatever was
        /// written last: write what the lists will read, from the start.
        /// </summary>
        public GraphicsBuffer Rent(int count)
        {
            int now = Engine.TickCount;
            lock (_lock)
            {
                Trim(now);
                Entry? best = null;
                foreach (var e in _entries)
                    if (e.FreeAt <= now && e.Capacity >= count && (best == null || e.Capacity < best.Capacity))
                        best = e;
                if (best == null)
                {
                    int capacity = (int)BitOperations.RoundUpToPowerOf2((uint)Math.Max(count, _minimum));
                    best = new Entry
                    {
                        Buffer = GraphicsBuffer.CreateUpload<T>(capacity, mapped: true, srv: _srv, owner: _owner),
                        Capacity = capacity,
                    };
                    _entries.Add(best);
                }
                best.FreeAt = now + GraphicsDevice.DeferredDisposeFrames;
                best.LastRent = now;
                return best.Buffer;
            }
        }

        // Buffers not rented for IdleTicks go after the frames in flight (looked at once a second or so)
        private void Trim(int now)
        {
            if (now - _trimmedAt < 64) return;
            _trimmedAt = now;
            for (int i = _entries.Count - 1; i >= 0; i--)
            {
                var e = _entries[i];
                if (now - e.LastRent < IdleTicks || e.FreeAt > now) continue;
                Engine.Device?.DeferDispose(e.Buffer);
                _entries.RemoveAt(i);
            }
        }

        /// <summary>Every buffer goes, after the frames in flight.</summary>
        public void Dispose()
        {
            lock (_lock)
            {
                foreach (var e in _entries) Engine.Device?.DeferDispose(e.Buffer);
                _entries.Clear();
            }
        }
    }
}
