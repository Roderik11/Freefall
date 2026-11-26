using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.InteropServices;
using Freefall.Base;

namespace Freefall.Graphics
{
    /// <summary>
    /// Where a river meets the sea (Components.WaterBody.MeetsSea): the line across its channel at its last cross-section,
    /// at the sea's level. Up the river from that line the water is the river's mesh, seaward of it the sea's; neither is
    /// drawn over the other. The sea is cut at the line per pixel (ocean_surf.hlsli OutsideSea), its sea mask is closed up
    /// the river's course (Graphics.SeaMask), and round the line, over <see cref="Blend"/> metres, the sea lies down flat
    /// and takes the river's look (river_mouths.hlsli: the DS's displacement, ocean.fx's shading), so at the line both
    /// sides draw the same water at the same height.
    /// Docs: .agent/knowledge/ocean_system/overview.md "Where a river meets the sea".
    /// </summary>
    public sealed class RiverMouth
    {
        /// <summary>The middle of the line across the channel (world xz).</summary>
        public Vector2 Centre;

        /// <summary>The way the river runs out across the line (world xz, unit): the sea's side.</summary>
        public Vector2 Seaward = Vector2.UnitX;

        /// <summary>Half the line's length (m): the river's surface is this wide there.</summary>
        public float HalfWidth = 1f;

        /// <summary>How far from the line the sea is the open sea again (m).</summary>
        public float Blend = 40f;

        // The river's look, as water.fx draws it: the sea takes it on toward the line
        public float FlowSpeed, RippleStrength, RippleSize, Visibility, RefractionStrength, EdgeFoam;
        public Vector3 WaterColor, ShallowColor;

        /// <summary>
        /// The river's centre line up from the mouth (world xz, the mouth first) and half its surface's width at each
        /// point: the sea mask is closed over it.
        /// </summary>
        public Vector2[] Course = Array.Empty<Vector2>();
        public float[] HalfWidths = Array.Empty<float>();
    }

    /// <summary>
    /// The river mouths of the scene (<see cref="RiverMouth"/>): a WaterBody that meets the sea adds its own with every
    /// surface it builds. The water's shaders get them each frame (<see cref="Srv"/>, <see cref="Count"/>); the ocean
    /// floods its sea mask round them and hears of every change (<see cref="Changed"/>).
    /// </summary>
    public static class RiverMouths
    {
        /// <summary>Mouths the shaders test at most: the nearest to the camera.</summary>
        public const int MaxDrawn = 64;

        /// <summary>
        /// How far up the river from the line the sea is still cut per pixel (m): the sea mask ends within it (its cells
        /// are metres across and its edge is round; the line is exact).
        /// </summary>
        public const float CutLength = 48f;

        /// <summary>river_mouths.hlsli RiverMouth.</summary>
        [StructLayout(LayoutKind.Sequential, Pack = 4)]
        private struct Gpu
        {
            public Vector2 Centre, Seaward;
            public float HalfWidth, Blend, CutLength, FlowSpeed;
            public Vector3 WaterColor; public float Visibility;
            public Vector3 ShallowColor; public float RefractionStrength;
            public float RippleStrength, RippleSize, EdgeFoam, Time;
        }

        private const int FrameCount = 3;

        // Copied on change: readers on any thread walk the array they took
        private static RiverMouth[] _all = Array.Empty<RiverMouth>();
        private static readonly object _lock = new();
        private static readonly GraphicsBuffer?[] _buffers = new GraphicsBuffer?[FrameCount];
        private static int _uploadedTick = -1;
        private static uint _srv, _count;
        private static readonly List<(float Distance, RiverMouth Mouth)> _nearest = new();
        private static float _seaLevel = float.NaN;

        /// <summary>The gate's cells a side at most (<see cref="GateSrv"/>).</summary>
        public const int GateCells = 256;

        // The gate (GateSrv), made again only when a mouth is added, moved or taken away or its blend changes
        private static GraphicsBuffer? _gate;
        private static bool _gateDirty = true;

        /// <summary>Where the camera was when the water was last drawn: the mouths nearest it are uploaded.</summary>
        internal static Vector3 Eye;

        /// <summary>A mouth was added, taken away or moved: the sea mask is flooded anew. Main thread.</summary>
        public static event Action? Changed;

        /// <summary>The sea's level moved: a river that meets it ends at the new one. Main thread.</summary>
        public static event Action? SeaLevelChanged;

        /// <summary>The sea's level (the ocean's plane, world y); NaN while the scene has no sea. The ocean sets it.</summary>
        public static float SeaLevel
        {
            get => _seaLevel;
            set
            {
                if (value.Equals(_seaLevel)) return;
                _seaLevel = value;
                SeaLevelChanged?.Invoke();
            }
        }

        /// <summary>Every mouth, as of now. Any thread: the array is replaced, never written.</summary>
        public static RiverMouth[] All => _all;

        /// <summary>Adds a mouth, or tells of one already added that its line or course changed. Main thread.</summary>
        public static void Publish(RiverMouth mouth)
        {
            lock (_lock)
            {
                if (Array.IndexOf(_all, mouth) < 0)
                {
                    var next = new RiverMouth[_all.Length + 1];
                    _all.CopyTo(next, 0);
                    next[^1] = mouth;
                    _all = next;
                }
            }
            _gateDirty = true;
            Changed?.Invoke();
        }

        /// <summary>A mouth's <see cref="RiverMouth.Blend"/> changed while its line stayed: the gate is made again, the sea
        /// mask is not. Main thread.</summary>
        public static void BlendChanged() => _gateDirty = true;

        public static void Remove(RiverMouth mouth)
        {
            lock (_lock)
            {
                int at = Array.IndexOf(_all, mouth);
                if (at < 0) return;
                var next = new RiverMouth[_all.Length - 1];
                for (int i = 0, j = 0; i < _all.Length; i++)
                    if (i != at) next[j++] = _all[i];
                _all = next;
            }
            _gateDirty = true;
            Changed?.Invoke();
        }

        /// <summary>
        /// How much of the sea's waves a mouth leaves standing at a place, 1 = all of them, 0 at a mouth's line (as
        /// river_mouths.hlsli RiverMouthWeight has it, for the CPU). Any thread.
        /// </summary>
        public static float WavesLeftAt(float x, float z)
        {
            var all = _all;
            float most = 0f;
            for (int i = 0; i < all.Length; i++)
            {
                var m = all[i];
                var q = new Vector2(x, z) - m.Centre;
                float reach = m.Blend + m.HalfWidth;
                if (q.LengthSquared() > reach * reach) continue;
                float along = Vector2.Dot(q, m.Seaward);
                float across = MathF.Max(MathF.Abs(Vector2.Dot(q, new Vector2(-m.Seaward.Y, m.Seaward.X))) - m.HalfWidth, 0f);
                float r = MathF.Sqrt(along * along + across * across);
                float flat = MathF.Min(2f, 0.05f * m.Blend);
                float t = Math.Clamp((r - flat) / MathF.Max(m.Blend - flat, 0.01f), 0f, 1f);
                most = MathF.Max(most, 1f - t * t * (3f - 2f * t));
            }
            return 1f - most;
        }

        /// <summary>The mouths the shaders test this frame (StructuredBuffer&lt;RiverMouth&gt;), 0 when there are none.</summary>
        public static uint Srv
        {
            get
            {
                Upload();
                return _srv;
            }
        }

        /// <summary>How many mouths are in <see cref="Srv"/>.</summary>
        public static uint Count
        {
            get
            {
                Upload();
                return _count;
            }
        }

        /// <summary>
        /// Where any mouth reaches (StructuredBuffer&lt;uint&gt;, river_mouths.hlsli RiverMouthNear), 0 when there are no
        /// mouths. The sea's every pixel and vertex asks it first, so only those near a mouth search the mouths: the search
        /// over every mouth for every pixel cost 0.15 ms over a screen of sea with TestWorld's 11 mouths, and would grow
        /// to ~0.9 ms with <see cref="MaxDrawn"/>. Layout: the cells' origin (x, z) and 1 / cell size as floats, the cells
        /// a side (x | z &lt;&lt; 16), then a bit per cell, row by row (z), set where a mouth's blend or cut reaches into the
        /// cell. Made on the main thread when the mouths change, never per frame. Main thread.
        /// </summary>
        public static uint GateSrv
        {
            get
            {
                if (_gateDirty) BuildGate();
                return _gate?.SrvIndex ?? 0u;
            }
        }

        // How far from its line's centre a mouth touches the sea: its blend (RiverMouthWeight), or the cut up the river
        // (RiverMouthCut), past its half width; a metre more for the cells' rounding
        private static float Reach(RiverMouth m) => MathF.Max(m.Blend, CutLength) + m.HalfWidth + 1f;

        private static unsafe void BuildGate()
        {
            var device = Engine.Device;
            if (device == null) return;
            _gateDirty = false;
            if (_gate != null)
            {
                device.DeferDispose(_gate);   // frames in flight may still read it
                _gate = null;
            }
            var all = _all;
            if (all.Length == 0) return;

            float minX = float.MaxValue, minZ = float.MaxValue, maxX = float.MinValue, maxZ = float.MinValue;
            foreach (var m in all)
            {
                float r = Reach(m);
                minX = MathF.Min(minX, m.Centre.X - r);
                minZ = MathF.Min(minZ, m.Centre.Y - r);
                maxX = MathF.Max(maxX, m.Centre.X + r);
                maxZ = MathF.Max(maxZ, m.Centre.Y + r);
            }
            float cell = MathF.Max(MathF.Max(maxX - minX, maxZ - minZ) / GateCells, 1f);
            int w = Math.Clamp((int)MathF.Ceiling((maxX - minX) / cell), 1, GateCells);
            int h = Math.Clamp((int)MathF.Ceiling((maxZ - minZ) / cell), 1, GateCells);
            var bits = new uint[4 + (w * h + 31) / 32];
            bits[0] = BitConverter.SingleToUInt32Bits(minX);
            bits[1] = BitConverter.SingleToUInt32Bits(minZ);
            bits[2] = BitConverter.SingleToUInt32Bits(1f / cell);
            bits[3] = (uint)w | ((uint)h << 16);
            foreach (var m in all)
            {
                float r = Reach(m);
                int x0 = Math.Max((int)MathF.Floor((m.Centre.X - r - minX) / cell), 0);
                int x1 = Math.Min((int)MathF.Floor((m.Centre.X + r - minX) / cell), w - 1);
                int z0 = Math.Max((int)MathF.Floor((m.Centre.Y - r - minZ) / cell), 0);
                int z1 = Math.Min((int)MathF.Floor((m.Centre.Y + r - minZ) / cell), h - 1);
                for (int z = z0; z <= z1; z++)
                for (int x = x0; x <= x1; x++)
                {
                    // The cell's nearest point to the centre: the disc touches the cell when it lies within the reach
                    float dx = m.Centre.X - Math.Clamp(m.Centre.X, minX + x * cell, minX + (x + 1) * cell);
                    float dz = m.Centre.Y - Math.Clamp(m.Centre.Y, minZ + z * cell, minZ + (z + 1) * cell);
                    if (dx * dx + dz * dz > r * r) continue;
                    int i = z * w + x;
                    bits[4 + (i >> 5)] |= 1u << (i & 31);
                }
            }
            _gate = GraphicsBuffer.CreateUpload<uint>(bits.Length, mapped: true);
            var write = _gate.WritePtr<uint>();
            for (int i = 0; i < bits.Length; i++)
                write[i] = bits[i];
        }

        // Once a tick, when the first water asks: the nearest mouths into this frame's upload buffer
        private static unsafe void Upload()
        {
            if (_uploadedTick == Engine.TickCount) return;
            _uploadedTick = Engine.TickCount;
            _srv = 0;
            _count = 0;
            var all = _all;
            if (all.Length == 0 || Engine.Device == null) return;

            _nearest.Clear();
            var eye = new Vector2(Eye.X, Eye.Z);
            foreach (var mouth in all)
                _nearest.Add((Vector2.DistanceSquared(mouth.Centre, eye), mouth));
            if (_nearest.Count > MaxDrawn)
                _nearest.Sort((a, b) => a.Distance.CompareTo(b.Distance));
            int n = Math.Min(_nearest.Count, MaxDrawn);

            int slot = Engine.FrameIndex % FrameCount;   // a buffer per frame in flight, as the hulls' (WaterHulls)
            var buffer = _buffers[slot] ??= GraphicsBuffer.CreateUpload<Gpu>(MaxDrawn, mapped: true);
            var write = buffer.WritePtr<Gpu>();
            float time = Time.TotalTime;   // the clock water.fx drifts a river's ripples by (WaterData.Time)
            for (int i = 0; i < n; i++)
            {
                var m = _nearest[i].Mouth;
                write[i] = new Gpu
                {
                    Centre = m.Centre, Seaward = m.Seaward,
                    HalfWidth = m.HalfWidth, Blend = m.Blend, CutLength = CutLength, FlowSpeed = m.FlowSpeed,
                    WaterColor = m.WaterColor, Visibility = m.Visibility,
                    ShallowColor = m.ShallowColor, RefractionStrength = m.RefractionStrength,
                    RippleStrength = m.RippleStrength, RippleSize = m.RippleSize, EdgeFoam = m.EdgeFoam, Time = time,
                };
            }
            _srv = buffer.SrvIndex;
            _count = (uint)n;
        }
    }
}
