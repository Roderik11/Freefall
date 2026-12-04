using System;
using System.Numerics;
using System.Threading;
using Freefall.Base;

namespace Freefall.Components
{
    /// <summary>What a water surface belongs to.</summary>
    public enum WaterKind
    {
        None,
        /// <summary>The open sea (OceanRenderer), where its sea mask lets it in.</summary>
        Sea,
        /// <summary>A WaterBody on a closed spline.</summary>
        Lake,
        /// <summary>A WaterBody on an open spline: its surface falls along the river and carries a current.</summary>
        River,
    }

    /// <summary>The water over a place (<see cref="Water.SurfaceAt"/>).</summary>
    public struct WaterSurface
    {
        public WaterKind Kind;

        /// <summary>
        /// World height of the surface over the place: a lake's level, a river's surface there, the sea with its waves where
        /// they have been measured near the place lately (<see cref="Water.WatchSea"/>), else the sea at rest.
        /// </summary>
        public float Height;

        /// <summary>How much the surface rises per metre of x and of z there (a river's fall, a wave's flank).</summary>
        public Vector2 Slope;

        /// <summary>The current at the surface, metres a second over x and z (rivers; zero on still water and the sea).</summary>
        public Vector2 Flow;

        /// <summary>How frozen the water is, 0..1 (WaterBody.Ice; 0 for the sea).</summary>
        public float Ice;

        /// <summary>The lake or river; null for the sea.</summary>
        public WaterBody? Body;

        /// <summary>The ocean; null for a lake or river.</summary>
        public OceanRenderer? Ocean;

        /// <summary>How far under the surface a point is (negative: above it).</summary>
        public readonly float DepthOf(Vector3 point) => Height - point.Y;
    }

    /// <summary>
    /// Where the water is: the surface of the sea, the lakes and the rivers over a place, for whatever needs to know it on
    /// the CPU (a swimmer, the camera going under). Lakes and rivers answer from their built surface (WaterBody's lookup, made
    /// with the mesh); the sea from its sea mask, at rest, or with its waves where the underwater pass has measured them for
    /// someone who asked (<see cref="WatchSea"/>); on a dedicated server, which draws no view, its compute frame measures
    /// them with the same kernel (Graphics.Underwater.MeasureOnServer). Any thread: what it reads is replaced, never written,
    /// while it is read. Docs: .agent/knowledge/ocean_system/underwater.md.
    /// </summary>
    public static class Water
    {
        /// <summary>
        /// The water whose surface is over <paramref name="point"/>, or at most <paramref name="above"/> metres under it
        /// (a point just over the water still finds it). Where surfaces lie over one another (a lake in the hills over the
        /// sea's level, one river over another) the lowest that qualifies: the one the point is in or just over.
        /// </summary>
        public static bool SurfaceAt(Vector3 point, float above, out WaterSurface surface)
            => SurfaceAt(point, above, out surface, false);

        /// <summary>
        /// As <see cref="SurfaceAt(Vector3, float, out WaterSurface)"/>; inside a ship's hull (Graphics.WaterHulls) there is
        /// no water, unless <paramref name="throughHulls"/>: the water the hull floats in (its own buoyancy).
        /// </summary>
        public static bool SurfaceAt(Vector3 point, float above, out WaterSurface surface, bool throughHulls)
        {
            surface = default;
            if (!throughHulls && Graphics.WaterHulls.Inside(point)) return false;
            float best = float.MaxValue;
            float floor = point.Y - above;

            var bodies = ComponentCache<WaterBody>.All;
            for (int i = 0; i < bodies.Count; i++)
            {
                var body = bodies[i];
                if (body == null || !body.Enabled || body.Lookup is not { } lookup) continue;
                if (!lookup.HeightAt(point.X, point.Z, out float y, out var slope, out var flow)) continue;
                if (y < floor || y >= best) continue;
                best = y;
                surface = new WaterSurface
                {
                    Kind = lookup.Flowing ? WaterKind.River : WaterKind.Lake,
                    Height = y, Slope = slope, Flow = flow * body.FlowSpeed, Ice = body.Ice, Body = body,
                };
            }

            var oceans = ComponentCache<OceanRenderer>.All;
            for (int i = 0; i < oceans.Count; i++)
            {
                var ocean = oceans[i];
                if (ocean == null || !ocean.Enabled || !ocean.IsSea(point.X, point.Z)) continue;
                float y = ocean.PlaneY;
                var slope = Vector2.Zero;
                if (SeaWaveAt(new Vector2(point.X, point.Z), out float wave, out var waveSlope))
                {
                    y = wave;
                    slope = waveSlope;
                }
                if (y < floor || y >= best) continue;
                best = y;
                surface = new WaterSurface { Kind = WaterKind.Sea, Height = y, Slope = slope, Ocean = ocean };
            }
            return surface.Kind != WaterKind.None;
        }

        /// <summary>How far under water <paramref name="point"/> is (0 when it is not in any).</summary>
        public static float DepthAt(Vector3 point)
            => SurfaceAt(point, 0f, out var surface) ? MathF.Max(0f, surface.Height - point.Y) : 0f;

        // ── The sea's waves where somebody is: measured on the GPU by the underwater pass (Graphics.Underwater), read back
        // a few frames later; on a dedicated server in its compute frame, read back at the end of the same tick. A place asked
        // for is measured from the next frame on for as long as it keeps being asked for ──

        /// <summary>
        /// Places the sea's height is measured at, at most, per frame: swimmers, the points ships float on, the line round the
        /// hull of the ship nearest the camera. It was 64, and with Low Town's moored ships and the NPC ships of the sea lanes
        /// near, a ship summoned last got none and rode the still sea level under the waves it was seen on (2026-11-22). The
        /// GPU measures a thousand places in the same pass for next to nothing; what kept it small was the CPU's lookup, a
        /// scan of every place, now a hash of cells.
        /// </summary>
        public const int SeaProbes = 1024;

        // Hashes of places by cell (power of two buckets, a chain through Next): the places asked for this frame by 1 m
        // cells (one within a metre of another shares it), the last read back by 2 m cells (an answer within 2 m counts)
        private const int Buckets = 4096;

        private static int Bucket(int cx, int cz) => (int)(((uint)cx * 73856093u) ^ ((uint)cz * 19349663u)) & (Buckets - 1);

        private static readonly object _watchLock = new();
        private static readonly Vector2[] _watched = new Vector2[SeaProbes];
        private static readonly int[] _watchedHead = NewHeads();
        private static readonly int[] _watchedNext = new int[SeaProbes];
        private static int _watchedCount;

        // The last read back: place, height, slope, and the tick it was measured at
        private static readonly Vector4[] _measured = new Vector4[SeaProbes + 1];   // x, z, height, (unused)
        private static readonly Vector2[] _measuredSlope = new Vector2[SeaProbes + 1];
        private static readonly int[] _measuredHead = NewHeads();
        private static readonly int[] _measuredNext = new int[SeaProbes + 1];
        private static int _measuredCount;
        private static int _measuredTick = -1000;
        private static readonly object _measuredLock = new();

        private static int[] NewHeads()
        {
            var heads = new int[Buckets];
            Array.Fill(heads, -1);
            return heads;
        }

        /// <summary>
        /// Asks for the sea's waves to be measured at a place this frame and the next few (a swimmer at sea): the answer
        /// comes back through <see cref="SurfaceAt"/> a few frames later. Places within a metre of one asked for already
        /// share it; past <see cref="SeaProbes"/> places, the rest are not measured, so whoever matters most asks first.
        /// </summary>
        public static void WatchSea(Vector2 xz)
        {
            int cx = (int)MathF.Floor(xz.X), cz = (int)MathF.Floor(xz.Y);
            lock (_watchLock)
            {
                for (int dz = -1; dz <= 1; dz++)
                    for (int dx = -1; dx <= 1; dx++)
                        for (int i = _watchedHead[Bucket(cx + dx, cz + dz)]; i >= 0; i = _watchedNext[i])
                            if (Vector2.DistanceSquared(_watched[i], xz) < 1f) return;
                if (_watchedCount >= SeaProbes) return;
                int at = _watchedCount++;
                int bucket = Bucket(cx, cz);
                _watched[at] = xz;
                _watchedNext[at] = _watchedHead[bucket];
                _watchedHead[bucket] = at;
            }
        }

        /// <summary>The underwater pass (or a server's probe) takes this frame's places to measure (the camera's comes first, its own) and starts over.</summary>
        internal static int TakeWatched(Span<Vector2> into)
        {
            lock (_watchLock)
            {
                int n = Math.Min(_watchedCount, into.Length);
                for (int i = 0; i < n; i++) into[i] = _watched[i];
                for (int i = 0; i < _watchedCount; i++)
                    _watchedHead[Bucket((int)MathF.Floor(_watched[i].X), (int)MathF.Floor(_watched[i].Y))] = -1;
                _watchedCount = 0;
                return n;
            }
        }

        /// <summary>The underwater pass hands back what it read: per place its xz, the surface's height and slope.</summary>
        internal static void TakeMeasured(ReadOnlySpan<Vector2> places, ReadOnlySpan<Vector4> results)
        {
            lock (_measuredLock)
            {
                for (int i = 0; i < _measuredCount; i++)
                    _measuredHead[MeasuredBucket(_measured[i].X, _measured[i].Y)] = -1;
                int n = Math.Min(places.Length, SeaProbes + 1);   // the camera's and every place asked for
                for (int i = 0; i < n; i++)
                {
                    _measured[i] = new Vector4(places[i].X, places[i].Y, results[i].X, 0f);
                    _measuredSlope[i] = new Vector2(results[i].Y, results[i].Z);
                    int bucket = MeasuredBucket(places[i].X, places[i].Y);
                    _measuredNext[i] = _measuredHead[bucket];
                    _measuredHead[bucket] = i;
                }
                _measuredCount = n;
                _measuredTick = Engine.TickCount;
            }
        }

        private static int MeasuredBucket(float x, float z) => Bucket((int)MathF.Floor(x * 0.5f), (int)MathF.Floor(z * 0.5f));

        // ── A dedicated server's trace of the sea it measured, with FREEFALL_SEA_TRACE=1 in its environment: about once a
        // second how many places were measured and their heights, the sea at one place kept from the first trace on (asked
        // for every tick while tracing), and the ship's hull nearest that place with the sea under its pivot ──

        private static readonly bool Trace = Environment.GetEnvironmentVariable("FREEFALL_SEA_TRACE") == "1";
        private static Vector2? _traceAt;
        private static float _tracedAt = float.MinValue;

        /// <summary>The server's sea is traced (FREEFALL_SEA_TRACE=1): its GPU time is stamped too (Graphics.Underwater).</summary>
        internal static bool Tracing => Trace;

        /// <summary>
        /// After a server's probe handed back what it measured (Graphics.Underwater): the trace, when switched on.
        /// <paramref name="frameMs"/>: from the probe's recording to the answers (the compute frame's submit and wait);
        /// <paramref name="gpuMs"/>: the GPU's time from the FFT's start to the probe's end (-1 unknown).
        /// </summary>
        internal static void TraceServer(double frameMs, double gpuMs)
        {
            if (!Trace) return;
            if (_traceAt is { } keep) WatchSea(keep);   // measured from the next tick on, first of all
            float now = Base.Time.TotalTime;
            if (now - _tracedAt < 1f) return;

            int n;
            float low = float.MaxValue, high = float.MinValue;
            Vector2 first = default;
            lock (_measuredLock)
            {
                n = _measuredCount;
                for (int i = 0; i < n; i++)
                {
                    low = MathF.Min(low, _measured[i].Z);
                    high = MathF.Max(high, _measured[i].Z);
                }
                if (n > 0) first = new Vector2(_measured[0].X, _measured[0].Y);
            }
            if (n == 0) return;
            _tracedAt = now;
            if (_traceAt == null)
            {
                _traceAt = first;
                WatchSea(first);
            }

            var at = _traceAt.Value;
            string kept = SeaWaveAt(at, out float h, out var slope)
                ? $"{h:+0.000;-0.000} m, slope ({slope.X:+0.000;-0.000}, {slope.Y:+0.000;-0.000})" : "not measured yet";
            string ship = "no hull within 300 m";
            var hull = Graphics.WaterHulls.NearestWithin(new Vector3(at.X, 0f, at.Y), 300f);
            if (hull != null && System.Numerics.Matrix4x4.Invert(hull.WorldToLocal, out var toWorld))
            {
                // Its pivot is on its waterline amidships: against the sea under it, from the nearest place measured
                var pivot = toWorld.Translation;
                var xz = new Vector2(pivot.X, pivot.Z);
                string under = "not measured";
                lock (_measuredLock)
                {
                    int best = -1;
                    float bestD = float.MaxValue;
                    for (int i = 0; i < _measuredCount; i++)
                    {
                        float d = Vector2.DistanceSquared(new Vector2(_measured[i].X, _measured[i].Y), xz);
                        if (d < bestD) { bestD = d; best = i; }
                    }
                    if (best >= 0)
                    {
                        var place = new Vector2(_measured[best].X, _measured[best].Y);
                        float sea = _measured[best].Z + Vector2.Dot(_measuredSlope[best], xz - place);
                        under = $"{sea:+0.000;-0.000} m (from {MathF.Sqrt(bestD):0.0} m off)";
                    }
                }
                ship = $"hull pivot ({pivot.X:0.0}, {pivot.Z:0.0}) at {pivot.Y:+0.000;-0.000} m, the sea under it {under}";
            }
            Debug.LogAlways($"[SeaProbe] tick {Engine.TickCount}, {now:0.00} s: {n} places measured, " +
                            $"{low:+0.00;-0.00} .. {high:+0.00;-0.00} m; at ({at.X:0.0}, {at.Y:0.0}) {kept}; {ship}; " +
                            $"compute frame {frameMs:0.00} ms (FFT to probe on the GPU {gpuMs:0.000} ms); the sea's wind {Graphics.SeaState.Strength:0.0} m/s, swell {Graphics.SeaState.Swell:0.00}; " +
                            $"Camera.Main {(Camera.Main is { } eye ? $"at ({eye.Position.X:0}, {eye.Position.Z:0})" : "none")}");
        }

        // The sea's surface at a place measured lately (within 2 m of it, at most 20 ticks ago): the nearest of the places
        // read back in its 2 m cell and the eight round it, carried to the place along its slope. Until 2026-11-28 its
        // height as it was, up to 2 m off: on a wave's flank (a slope of 0.3) a shot asked for every 3 m along its way met
        // the water half a metre off where it is drawn
        private static bool SeaWaveAt(Vector2 xz, out float height, out Vector2 slope)
        {
            height = 0f;
            slope = Vector2.Zero;
            int cx = (int)MathF.Floor(xz.X * 0.5f), cz = (int)MathF.Floor(xz.Y * 0.5f);
            lock (_measuredLock)
            {
                if (Engine.TickCount - _measuredTick > 20) return false;
                float bestD = 4f;
                int best = -1;
                for (int dz = -1; dz <= 1; dz++)
                    for (int dx = -1; dx <= 1; dx++)
                        for (int i = _measuredHead[Bucket(cx + dx, cz + dz)]; i >= 0; i = _measuredNext[i])
                        {
                            float d = Vector2.DistanceSquared(new Vector2(_measured[i].X, _measured[i].Y), xz);
                            if (d < bestD) { bestD = d; best = i; }
                        }
                if (best < 0) return false;
                slope = _measuredSlope[best];
                height = _measured[best].Z + Vector2.Dot(slope, xz - new Vector2(_measured[best].X, _measured[best].Y));
                return true;
            }
        }
    }
}
