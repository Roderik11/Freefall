using System;
using System.Numerics;
using System.Runtime.InteropServices;

namespace Freefall.Graphics
{
    /// <summary>
    /// Plants of real geometry shaken for a moment, without bones: a bush a body pushes into, a blade cuts through, an
    /// arrow or a spell passes or bursts beside. Each shake is a place, a reach and a push: every plant whose root stands
    /// within the reach of the place leans the push's way and swings back and forth, dying out over about a second and a
    /// half (<see cref="Lasts"/>), its leaves a little out of step. Game code says when (<see cref="Shake"/>, any thread);
    /// the frame's step hands the live shakes to the shaders, which read them in the vertex shader of a plant's effect
    /// (common.fx FoliageShakeIn: the project's OpaqueFoliage.fx, the generated bushes), records drawn as instances and
    /// near copies alike, since a plant is found by where its root stands. Nothing is done while nothing shakes.
    /// Docs: .agent/knowledge/terrain_system/implementation/grass_bending.md "Bushes shaken".
    /// </summary>
    public static class FoliageShake
    {
        /// <summary>Shakes at once at most (common.fx reads them all in each plant vertex): past it the oldest goes.</summary>
        public const int Most = 64;

        /// <summary>Seconds a shake lasts: by then it has died out to under 2 % (common.fx FOLIAGE_SHAKE_DAMP).</summary>
        public const float Lasts = 1.6f;

        /// <summary>Shakes farther than this from the camera are left out (metres).</summary>
        public const float Within = 200f;

        private const int FrameCount = 3;

        /// <summary>One shake as the shaders read it (common.fx FoliageShakeData, 32 bytes). Reach &lt; 0: thrown outward.</summary>
        [StructLayout(LayoutKind.Sequential, Pack = 4)]
        private struct Data
        {
            public Vector3 At;
            public float Reach;
            public Vector2 Push;
            public float AgeNow;
            public float AgeBefore;
        }

        private struct Live
        {
            public Vector3 At;
            public float Reach;
            public Vector2 Push;
            public double Start;
        }

        private static readonly object _lock = new();
        private static readonly Live[] _live = new Live[Most];
        private static int _count;
        private static readonly Data[] _taken = new Data[Most];
        private static readonly GraphicsBuffer?[] _buffers = new GraphicsBuffer?[FrameCount];
        private static int _steppedTick = -1;
        private static double _lastStep = double.NaN;
        private static Vector3 _eye;

        /// <summary>The shakes now (StructuredBuffer of common.fx FoliageShakeData), 0 while nothing shakes.</summary>
        public static uint Srv { get; private set; }

        /// <summary>How many shakes <see cref="Srv"/> holds.</summary>
        public static uint Count { get; private set; }

        /// <summary>
        /// Shakes the plants whose roots stand within <paramref name="reach"/> metres of <paramref name="at"/> (over the
        /// ground: only x and z count), those nearer the place more. <paramref name="push"/>: the way their tops are thrown
        /// first (only its xz counts) and how far, as a lean: 0.25 throws the top of a 2 m bush 0.25 m (a 3 m one's 0.37 m;
        /// common.fx FoliageShakeIn), then it swings back past where it stood and settles. One bush: its
        /// root's place and a small reach (0.3 m), so its neighbours stand still. A blast: its middle, its radius and a push
        /// out from it (any way: every plant is thrown away from the place). Any thread.
        /// </summary>
        public static void Shake(Vector3 at, float reach, Vector3 push, bool outward = false)
        {
            if (reach <= 0f) return;
            var flat = new Vector2(push.X, push.Z);
            if (!outward && flat.LengthSquared() < 1e-8f) return;
            lock (_lock)
            {
                if (_steppedTick >= 0 && Vector2.DistanceSquared(new Vector2(at.X, at.Z), new Vector2(_eye.X, _eye.Z)) > Within * Within) return;
                int slot = _count;
                if (_count == Most)
                {
                    // The oldest goes: it has died out furthest
                    slot = 0;
                    for (int i = 1; i < _count; i++)
                        if (_live[i].Start < _live[slot].Start) slot = i;
                }
                else _count++;
                _live[slot] = new Live
                {
                    At = at,
                    // Outward: a negative reach says so to the shader, and the push's x is how far (each plant is thrown away
                    // from the place)
                    Reach = outward ? -reach : reach,
                    Push = outward ? new Vector2(MathF.Max(flat.Length(), 1e-3f), 0f) : flat,
                    Start = Base.Time.TotalTime,
                };
            }
        }

        /// <summary>
        /// The frame's step (DeferredRenderer, once a tick, before the G-buffer): the shakes that have died out go, the rest
        /// are written for the shaders with their ages now and at the last step (the motion vectors).
        /// </summary>
        internal static void Step(Vector3 camera)
        {
            if (_steppedTick == Engine.TickCount) return;
            _steppedTick = Engine.TickCount;

            double now = Base.Time.TotalTime;
            double before = double.IsNaN(_lastStep) ? now : _lastStep;
            _lastStep = now;

            int count = 0;
            lock (_lock)
            {
                _eye = camera;
                for (int i = _count - 1; i >= 0; i--)
                {
                    float age = (float)(now - _live[i].Start);
                    if (age > Lasts || age < -1f)
                    {
                        _live[i] = _live[--_count];
                        continue;
                    }
                    var live = _live[i];
                    _taken[count++] = new Data
                    {
                        At = live.At,
                        Reach = live.Reach,
                        Push = live.Push,
                        AgeNow = MathF.Max(age, 0f),
                        AgeBefore = MathF.Max((float)(before - live.Start), 0f),
                    };
                }
            }

            if (count == 0)
            {
                Srv = 0;
                Count = 0;
                return;
            }

            int slot = Engine.FrameIndex % FrameCount;
            var buffer = _buffers[slot] ??= GraphicsBuffer.CreateUpload<Data>(Most, mapped: true);
            unsafe
            {
                var write = buffer.WritePtr<Data>();
                for (int i = 0; i < count; i++) write[i] = _taken[i];
            }
            Srv = buffer.SrvIndex;
            Count = (uint)count;
        }
    }
}
