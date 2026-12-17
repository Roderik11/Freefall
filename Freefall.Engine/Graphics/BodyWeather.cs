using System;
using System.Collections.Generic;
using System.Numerics;
using Freefall.Animation;
using Freefall.Base;
using Freefall.Components;
using PhysX;
using Transform = Freefall.Components.Transform;

namespace Freefall.Graphics
{
    /// <summary>
    /// The weather on bodies: how wet and how snowy each character, mount, animal and monster is, and what it carries.
    /// The ground's weather is one state for the land, laid in the world; a body moves through it, so it has a state of its
    /// own that changes by what happens to it (<see cref="BodyWeatherSystem"/>) and its drops and snow are laid in its rest
    /// pose, so nothing swims over it as it walks, turns and fights.
    ///
    /// Every <see cref="Animator"/> that is being posed has one (<see cref="WeatherBody"/>), without anything in the prefab.
    /// Per skeleton a block of float4s in one pool for all:
    ///   [0] rain wetness, snow, soaking (all 0..1), fresh water (a film and beads, 0..1)
    ///   [1] metres per unit of the rest pose, a number of the body's own, 0, 0
    ///   [2 + 2b] bone b: the world's up in the bone's rest space, averaged over <see cref="BodyWeatherSystem.UpSeconds"/>
    ///            (a limb that swings gets a shorter one: what lies on it is less, and does not flicker as it swings)
    ///   [3 + 2b] bone b: the plane under which water has soaked it (normal, distance, metres of the rest pose)
    /// Skinned pieces find theirs through the stamp after the bones (Animator.Pose, body_weather.hlsli BodyWeatherBlock);
    /// what hangs rigidly on a body (a shield, a sword) has a block of one "bone", its own axes, found by its transform slot
    /// (<see cref="WeatherFrames.SetCarried"/>, read by the decal pass).
    /// Docs: .agent/knowledge/atmospheric_effects/weather.md "The weather on bodies".
    /// </summary>
    public static class BodyWeather
    {
        internal const int Header = 2;          // float4s before the bones
        internal const int PerBone = 2;
        private const int FrameCount = 3;
        private const int MinCapacity = 16384;  // about 110 human skeletons

        /// <summary>A stretch of the pool. <see cref="Data"/> is written by its body's update, on any one thread.</summary>
        internal sealed class Block
        {
            public int Offset;
            public Vector4[] Data = Array.Empty<Vector4>();
            public int Version = 1;             // of Data; a frame's buffer is brought up to it
            public readonly int[] Written = new int[FrameCount];
            public int Index;                   // in _blocks
        }

        private static readonly List<Block> _blocks = new();
        private static readonly Dictionary<int, Stack<Block>> _free = new();    // by length
        private static int _top = 1;            // 0 means "no block" to the shaders
        private static readonly GraphicsBuffer?[] _buffers = new GraphicsBuffer?[FrameCount];
        private static int _uploadedTick = -1;
        private static uint _srv;

        /// <summary>
        /// Whether the shaders look at the bodies' weather at all this frame: something falls or lies, or some body is still
        /// wet or snowy. Off in dry weather, where it costs the shaders nothing.
        /// </summary>
        public static bool Active { get; internal set; }

        /// <summary>Something carried is wet or snowy while the ground may not be: the decal pass has to run for it.</summary>
        internal static bool CarriedActive { get; set; }

        /// <summary>A block for a skeleton of <paramref name="bones"/> bones (1 for a rigid thing). Main thread.</summary>
        internal static Block Take(int bones)
        {
            int length = Header + PerBone * bones;
            Block block;
            if (_free.TryGetValue(length, out var stack) && stack.Count > 0)
            {
                block = stack.Pop();
                Array.Clear(block.Data);
                block.Version++;
            }
            else
            {
                block = new Block { Offset = _top, Data = new Vector4[length] };
                _top += length;
            }
            block.Index = _blocks.Count;
            _blocks.Add(block);
            return block;
        }

        /// <summary>Gives a block back. Main thread.</summary>
        internal static void Return(Block block)
        {
            int last = _blocks.Count - 1;
            if ((uint)block.Index > (uint)last || _blocks[block.Index] != block) return;
            _blocks[block.Index] = _blocks[last];
            _blocks[block.Index].Index = block.Index;
            _blocks.RemoveAt(last);
            if (!_free.TryGetValue(block.Data.Length, out var stack)) _free[block.Data.Length] = stack = new Stack<Block>();
            stack.Push(block);
        }

        /// <summary>The pool for this frame (StructuredBuffer&lt;float4&gt;), 0 while there is nothing to show.</summary>
        public static uint Srv
        {
            get
            {
                Upload();
                return _srv;
            }
        }

        // Once a tick: what changed since this frame's buffer was last written
        private static unsafe void Upload()
        {
            if (_uploadedTick == Engine.TickCount) return;
            _uploadedTick = Engine.TickCount;
            _srv = 0;
            if (!Active || _blocks.Count == 0 || Engine.Device == null) return;

            int f = Engine.FrameIndex % FrameCount;
            var buffer = _buffers[f];
            if (buffer == null || buffer.ElementCount < _top)
            {
                int capacity = MinCapacity;
                while (capacity < _top) capacity *= 2;
                if (buffer != null) Engine.Device.DeferDispose(buffer);
                buffer = _buffers[f] = GraphicsBuffer.CreateUpload<Vector4>(capacity, mapped: true);
                foreach (var block in _blocks) block.Written[f] = 0;
                foreach (var stack in _free.Values)
                    foreach (var block in stack) block.Written[f] = 0;
            }
            var write = buffer.WritePtr<Vector4>();
            foreach (var block in _blocks)
            {
                if (block.Written[f] == block.Version) continue;
                block.Data.AsSpan().CopyTo(new Span<Vector4>(write + block.Offset, block.Data.Length));
                block.Written[f] = block.Version;
            }
            _srv = buffer.SrvIndex;
        }

        /// <summary>
        /// How wet and how snowy a body is now (0..1 each; wet: the rain's and the soaking's, whichever is more). For game
        /// code. False for one that has no state (not posed, or the setting off).
        /// </summary>
        public static bool TryGet(Animator animator, out float wet, out float snow)
        {
            var body = animator?.Weather;
            wet = body != null ? MathF.Max(body.Wet, body.Soak) : 0f;
            snow = body?.Snow ?? 0f;
            return body is { Started: true };
        }

        /// <summary>An Animator gave its bone buffers back or is gone: so does its weather. Main thread.</summary>
        internal static void Gone(Animator animator)
        {
            animator.Weather?.Release();
            animator.Weather = null;
        }

        /// <summary>For engine_stats.</summary>
        public static object Describe() => new
        {
            active = Active,
            bodies = BodyWeatherSystem.Bodies,
            updated = BodyWeatherSystem.Updated,
            blocks = _blocks.Count,
            poolKB = _top * 16 / 1024,
            wettest = BodyWeatherSystem.Wettest,
            snowiest = BodyWeatherSystem.Snowiest,
        };
    }

    /// <summary>One body's weather: its state, its skeletons' blocks and the rigid things it carries.</summary>
    internal sealed class WeatherBody
    {
        internal sealed class Skin
        {
            public Skeleton Skeleton = null!;
            public Animator.BoneBufferEntry Bones = null!;
            public BodyWeather.Block Block = null!;
            public Vector3[] Pivots = null!;    // the bones' joints in the rest pose, its own units
            public float[] Depths = null!;      // how deep each joint was when the water last soaked it (m)
        }

        internal sealed class Item
        {
            public MeshRenderer Renderer = null!;
            public int Slot;
            public BodyWeather.Block Block = null!;
            public Matrix4x4 World;             // gathered for the update
            public float Depth = float.MinValue;
        }

        public readonly Animator Animator;
        public float Wet, Snow, Soak, Fresh;    // 0..1
        public bool Started;
        public double Last = double.NaN, Next;
        public readonly List<Skin> Skins = new();
        public readonly List<Item> Items = new();
        private int _partsVersion = -1;
        private readonly float _seed;

        // Gathered on the main thread for the update
        public Matrix4x4 World;
        public Vector3 At;
        public float Height, Open = 1f, Warmth, Dt;
        public bool Roofed;
        public double OpenAsked = double.NegativeInfinity;

        public WeatherBody(Animator animator)
        {
            Animator = animator;
            _seed = (animator.Stagger * 0.618034f) % 1f;
        }

        /// <summary>Nothing on it: only the water has to be looked for.</summary>
        public bool Dry => Wet <= 0f && Snow <= 0f && Soak <= 0f && Fresh <= 0f;

        /// <summary>Its skeletons and what it carries, found again when the hierarchy changed. Main thread.</summary>
        public void Find()
        {
            // The skeletons posed now: one more when it changed clothes
            foreach (var (skeleton, bones) in Animator.BoneBuffers)
            {
                if (bones.Weather != null || bones.Buffer == null) continue;
                bones.Weather = BodyWeather.Take(skeleton.Bones.Length);
                var depths = new float[skeleton.Bones.Length];
                Array.Fill(depths, float.MinValue);
                Skins.Add(new Skin
                {
                    Skeleton = skeleton, Bones = bones, Block = bones.Weather,
                    Pivots = PivotsOf(skeleton), Depths = depths,
                });
            }

            if (_partsVersion == AnimatorSystem.PartsVersion) return;
            _partsVersion = AnimatorSystem.PartsVersion;
            s_found.Clear();
            if (Animator.Parts.Count > 0) Collect(Animator.Transform!, true);

            for (int i = Items.Count - 1; i >= 0; i--)
            {
                var item = Items[i];
                int at = s_found.IndexOf(item.Renderer);
                if (at >= 0 && !item.Renderer.IsDestroyed && item.Renderer.Transform.TransformSlot == item.Slot)
                {
                    s_found.RemoveAt(at);
                    continue;
                }
                Drop(item);
                Items.RemoveAt(i);
            }
            foreach (var renderer in s_found)
            {
                int slot = renderer.Transform.TransformSlot;
                if (slot < 0) continue;
                var block = BodyWeather.Take(1);
                renderer.Carried = true;
                WeatherFrames.SetCarried(slot, (uint)block.Offset);
                Items.Add(new Item { Renderer = renderer, Slot = slot, Block = block });
            }
            s_found.Clear();
        }

        private static readonly List<MeshRenderer> s_found = new();

        // Every rigid mesh under the Animator, but what has an Animator of its own (a rider on its mount) or a frame
        private static void Collect(Transform t, bool root)
        {
            var entity = t?.Entity;
            if (entity == null) return;
            if (!root && (entity.GetComponent<Animator>() != null || entity.GetComponent<WeatherFrame>() is { Enabled: true })) return;
            var renderer = entity.GetComponent<MeshRenderer>();
            if (renderer != null && !renderer.IsDestroyed) s_found.Add(renderer);
            for (int i = 0; i < t!.Count; i++)
                Collect(t.GetChild(i), false);
        }

        private static void Drop(Item item)
        {
            WeatherFrames.RemoveCarried(item.Slot, (uint)item.Block.Offset);
            if (!item.Renderer.IsDestroyed) item.Renderer.Carried = false;
            BodyWeather.Return(item.Block);
        }

        public void Release()
        {
            foreach (var item in Items) Drop(item);
            Items.Clear();
            foreach (var skin in Skins)
            {
                skin.Bones.Weather = null;
                BodyWeather.Return(skin.Block);
            }
            Skins.Clear();
            _partsVersion = -1;
            Started = false;
        }

        private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<Skeleton, Vector3[]> s_pivots = new();

        // Where the joints are among the mesh's vertices (a flipped skeleton's are turned half round, as GetPose does)
        private static Vector3[] PivotsOf(Skeleton skeleton) => s_pivots.GetValue(skeleton, static s =>
        {
            var pivots = new Vector3[s.Bones.Length];
            for (int i = 0; i < pivots.Length; i++)
                if (Matrix4x4.Invert(s.Bones[i].OffsetMatrix, out var rest))
                    pivots[i] = s.FlipXZ ? new Vector3(-rest.M41, rest.M42, -rest.M43) : rest.Translation;
            return pivots;
        });

        // ── The update (any one thread) ──

        /// <summary>What the body's surroundings do to it over <see cref="Dt"/>, then its blocks.</summary>
        public void Update(in BodyWeatherSystem.Air air)
        {
            float dt = Dt;
            // The water it stands or swims in, unless that is frozen
            float surface = float.MinValue;
            if (Water.SurfaceAt(At, 0f, out var water) && water.Ice < 0.5f)
                surface = water.Height;
            float depth = surface - At.Y;
            bool inWater = depth > 0.02f;

            if (!inWater && Dry && Started && !air.Falls)
            {
                // Dry in dry weather: nothing to follow. The averages start anew when something comes
                if (_settled) return;
                _settled = true;
                Write(air, float.MinValue, true, out _);
                return;
            }
            bool fresh = _settled || !Started;
            _settled = false;

            if (inWater)
            {
                // Half dry since the last time: the line starts anew
                if (Soak < 0.5f)
                {
                    foreach (var skin in Skins) Array.Fill(skin.Depths, float.MinValue);
                    foreach (var item in Items) item.Depth = float.MinValue;
                }
                Soak = 1f;
            }
            Write(air, inWater ? surface : float.MinValue, fresh, out float swing, stateToo: false);
            Step(air, dt, swing, inWater ? depth : 0f);
            WriteState();
        }

        private bool _settled;

        private void Step(in BodyWeatherSystem.Air air, float dt, float swing, float depth)
        {
            float freezing = Weather.FreezingLevelAt(At);
            float cold = Weather.SnowShareAt(At.Y, freezing);      // 1 = it freezes here

            if (air.ByHand)
            {
                // Settings › Override Weather Surfaces: what it sets, within a moment, as far as it reaches a body
                float k = 1f - MathF.Exp(-dt / 0.7f);
                Wet += (air.HandWet * Open - Wet) * k;
                Snow += (air.HandSnow * Open * (1f - 0.8f * MathF.Min(swing / Running, 1f)) - Snow) * k;
                Fresh += (air.HandWet * Open - Fresh) * k;
                Soak = depth > 0f ? 1f : MathF.Max(Soak - dt / SoakDrySeconds, 0f);
                Started = true;
                return;
            }

            if (!Started)
            {
                // It was here before anyone looked: as wet and snowy as this weather has made it by now
                Started = true;
                Wet = MathF.Min(air.Rain * 2f, 1f) * Open;
                Fresh = Wet;
                Snow = MathF.Min(air.Snow * 2f, 1f) * Open * 0.5f * (1f - MathF.Min(swing / Running, 1f));
                return;
            }

            // Snow: gathers while it falls on a body that keeps still, is shaken off by limbs that swing, melts where it is
            // warm and leaves the body wet
            float fall = MathF.Min(air.Snow, 1.5f) * Open;
            Snow += fall * (1f - Snow) * dt / SnowSeconds;
            float shake = swing / Running;
            Snow *= MathF.Exp(-dt * shake * shake / ShakeSeconds);
            float melt = (1f - cold) / MeltSeconds + (1f - Open) / MeltInsideSeconds + Warmth / MeltByFireSeconds;
            float melted = Snow * (1f - MathF.Exp(-dt * melt));
            Snow -= melted;
            if (depth > 0f) Snow *= MathF.Exp(-dt * MathF.Min(depth / 0.5f, 1f) * 4f);
            if (Snow < 0.004f && fall <= 0f) Snow = 0f;

            // Wet: fills in rain, dries in the air, sooner in the sun and wind, under a roof and soonest by a fire
            float rain = MathF.Min(air.Rain, 1.5f) * Open;
            float dry = 1f + 2f * air.Sun * Open + (1f - Open) * 0.5f + Warmth * 10f;
            Wet += rain * (1f - Wet) * dt / WetSeconds + melted * 0.7f;
            if (rain <= 0.02f) Wet -= dt * dry / DrySeconds;
            Wet = Math.Clamp(Wet, 0f, 1f);
            if (depth <= 0f) Soak = MathF.Max(Soak - dt * dry / SoakDrySeconds, 0f);

            // The film and the beads of water just come
            float running = MathF.Max(MathF.Min(rain * 1.5f, 1f) * Wet, depth > 0f ? 1f : 0f);
            Fresh = running > Fresh ? Fresh + (running - Fresh) * (1f - MathF.Exp(-dt / 2f))
                                    : MathF.Max(running, Fresh - dt * (1f + Warmth * 3f) / FreshSeconds);
        }

        // How fast: seconds to fill at a heavy fall, to dry out in still shade
        private const float WetSeconds = 14f, DrySeconds = 240f, SoakDrySeconds = 300f, FreshSeconds = 25f;
        private const float SnowSeconds = 55f, MeltSeconds = 35f, MeltInsideSeconds = 60f, MeltByFireSeconds = 10f;
        // How far the limbs of a runner are from their average (mean over the bones, 0..2), and how soon that shakes snow off
        private const float Running = 0.35f, ShakeSeconds = 12f;

        private void WriteState()
        {
            var state = new Vector4(Wet, Snow, Soak, Fresh);
            foreach (var skin in Skins) { skin.Block.Data[0] = state; skin.Block.Version++; }
            foreach (var item in Items) { item.Block.Data[0] = state; item.Block.Version++; }
        }

        // Each bone's up, averaged, and the plane the water has soaked it to. swing: how far the limbs are from their average
        private void Write(in BodyWeatherSystem.Air air, float surface, bool fresh, out float swing, bool stateToo = true)
        {
            float k = fresh ? 1f : 1f - MathF.Exp(-Dt / BodyWeatherSystem.UpSeconds);
            var up = new Vector3(World.M12, World.M22, World.M32);          // world height per unit of the body's axes
            float sum = 0f;
            int count = 0;
            bool soaked = Soak > 0f;
            foreach (var skin in Skins)
            {
                if (skin.Bones.PosedTick < 0) continue;
                var data = skin.Block.Data;
                var bones = skin.Bones.StagingMatrices;                      // transposed, as the shader takes them
                float unit = 0f;
                for (int b = 0; b < skin.Pivots.Length; b++)
                {
                    ref var m = ref bones[b];
                    var rise = new Vector3(m.M11 * up.X + m.M21 * up.Y + m.M31 * up.Z,
                                           m.M12 * up.X + m.M22 * up.Y + m.M32 * up.Z,
                                           m.M13 * up.X + m.M23 * up.Y + m.M33 * up.Z);
                    float scale = rise.Length();                             // metres per unit of the rest pose
                    if (!(scale > 1e-8f) || !float.IsFinite(scale)) continue;
                    if (unit == 0f) unit = scale;
                    var now = rise / scale;
                    int at = BodyWeather.Header + BodyWeather.PerBone * b;
                    sum += Average(data, at, now, k);
                    count++;

                    if (!soaked) { data[at + 1] = NoWater; skin.Depths[b] = float.MinValue; continue; }
                    if (surface == float.MinValue) continue;
                    // (the translation is the transposed matrix's last column)
                    float height = m.M14 * World.M12 + m.M24 * World.M22 + m.M34 * World.M32 + World.M42;
                    float joint = Vector3.Dot(skin.Pivots[b], rise) + height;
                    SoakTo(data, at + 1, now, surface - height, surface - joint, ref skin.Depths[b]);
                }
                data[1] = new Vector4(unit, _seed, 0f, 0f);
            }
            foreach (var item in Items)
            {
                var data = item.Block.Data;
                ref var m = ref item.World;
                var now = new Vector3(Unit(m.M11, m.M12, m.M13), Unit(m.M21, m.M22, m.M23), Unit(m.M31, m.M32, m.M33));
                Average(data, BodyWeather.Header, now, k);
                data[1] = new Vector4(1f, _seed, 0f, 0f);
                if (!soaked) { data[BodyWeather.Header + 1] = NoWater; item.Depth = float.MinValue; }
                else if (surface != float.MinValue)
                    SoakTo(data, BodyWeather.Header + 1, now, surface - m.M42, surface - m.M42, ref item.Depth);
            }
            swing = count > 0 ? sum / count : 0f;
            if (stateToo) WriteState();
        }

        // Soaked nowhere: a plane nothing is under
        private static readonly Vector4 NoWater = new(0f, 0f, 0f, -1f);

        // The share of an axis's height in its length: the world's up along it
        private static float Unit(float x, float y, float z)
        {
            float length = MathF.Sqrt(x * x + y * y + z * z);
            return length > 1e-8f ? y / length : 0f;
        }

        private static float Average(Vector4[] data, int at, Vector3 now, float k)
        {
            var mean = new Vector3(data[at].X, data[at].Y, data[at].Z);
            mean += (now - mean) * k;
            data[at] = new Vector4(mean, 0f);
            return Vector3.Distance(now, mean);
        }

        // The highest the water reached up this bone stays its line after it has left the water; far over it, none
        private static void SoakTo(Vector4[] data, int at, Vector3 up, float level, float depth, ref float deepest)
        {
            if (depth < deepest - 0.02f) return;
            deepest = depth;
            data[at] = depth < -1.5f ? NoWater : new Vector4(up, level);
        }
    }

    /// <summary>
    /// Steps the bodies' weather (<see cref="WeatherBody"/>) after the scripts: in turns, ten times a second for what is
    /// posed every frame and less often for what is small on the screen, not at all for what is not posed. What needs the
    /// hierarchy, the transforms and the physics scene is gathered on the main thread; the rest runs on the workers. In dry
    /// weather a dry body is only looked at twice a second, for the water it may have stepped into.
    /// </summary>
    [ClientOnly]
    [UpdateInEditor]
    public sealed class BodyWeatherSystem : EntitySystem
    {
        /// <summary>
        /// Seconds a bone's up is averaged over: long against a stride (a thigh's snow would come and go with each step),
        /// and against a blow (a shield raised for a second takes no snow), short against a change of pose (a body that lies
        /// down takes the snow on its new upper side).
        /// </summary>
        public static float UpSeconds = 6f;

        /// <summary>What falls now, at the camera, for every body near it.</summary>
        public struct Air
        {
            public float Rain, Snow, Sun;
            public bool Falls;                  // something falls, or the weather is set by hand
            public bool ByHand;
            public float HandWet, HandSnow;
        }

        internal static int Bodies { get; private set; }
        internal static int Updated { get; private set; }
        internal static float Wettest { get; private set; }
        internal static float Snowiest { get; private set; }

        private static readonly ProfilerMarker StepMarker = ProfilerMarker.Get("Body weather");
        private readonly List<WeatherBody> _due = new();
        private readonly List<Vector4> _fires = new();      // place, reach
        private double _firesAt = double.NegativeInfinity;
        private Air _air;
        private Action<int>? _updateOne;
        private bool _on;

        // A flickering light at least this bright is a fire one can dry at: a brazier's 1000 lm, a bonfire's 2250, not a
        // lantern's 100 or a torch's 300 (PointLight.Lumens)
        private const float FireLumens = 700f;
        private const float FiresWithin = 80f;
        // A roof the cover map does not know (a ship under way, a place past its 256 m): asked of the physics scene this often
        private const double RoofSeconds = 1.0;
        private const float RoofWithin = 25f;

        public override void Update()
        {
            bool on = Engine.Settings.WeatherOnBodies;
            if (!on)
            {
                if (_on)
                    foreach (var animator in ComponentCache<Animator>.All) BodyWeather.Gone(animator);
                _on = false;
                BodyWeather.Active = BodyWeather.CarriedActive = false;
                Bodies = Updated = 0;
                return;
            }
            _on = true;

            using var _ = StepMarker.Auto();
            var settings = Engine.Settings;
            double now = Time.TotalTime;
            _air = new Air
            {
                Rain = Weather.Rain, Snow = Weather.Snow, Sun = Math.Clamp(Daylight.SunHeight(), 0f, 1f),
                ByHand = settings.OverrideWeatherSurfaces,
                HandWet = settings.OverrideWetness, HandSnow = settings.OverrideSnowCover,
            };
            _air.Falls = _air.ByHand || _air.Rain > 0.01f || _air.Snow > 0.01f;

            _due.Clear();
            int bodies = 0;
            bool any = false, carried = false;
            float wettest = 0f, snowiest = 0f;
            var animators = ComponentCache<Animator>.All;
            for (int i = 0; i < animators.Count; i++)
            {
                var animator = animators[i];
                if (animator.PoseEvery <= 0 || animator.PosedFrame < 0 || !animator.Enabled || animator.IsDestroyed || animator.Entity == null)
                    continue;
                bodies++;
                var body = animator.Weather ??= new WeatherBody(animator) { Next = now + 0.1 * ((animator.Stagger * 0.618034) % 1.0) };
                if (!body.Dry)
                {
                    any = true;
                    carried |= body.Items.Count > 0;
                    wettest = MathF.Max(wettest, MathF.Max(body.Wet, body.Soak));
                    snowiest = MathF.Max(snowiest, body.Snow);
                }
                // (the clock set back: a scene loaded anew)
                if (now < body.Next && body.Next - now < 5.0 && body.Started) continue;

                double every = animator.PoseEvery switch { 1 => 0.1, 2 => 0.2, 4 => 0.4, _ => 0.8 };
                if (!_air.Falls && body.Dry) every = Math.Max(every, 0.5);
                body.Dt = double.IsNaN(body.Last) || now < body.Last ? 0.1f : (float)Math.Min(now - body.Last, 30.0);
                body.Last = now;
                body.Next = now + every;
                Gather(body, now);
                _due.Add(body);
            }
            Bodies = bodies;
            Updated = _due.Count;
            Wettest = wettest;
            Snowiest = snowiest;

            ParallelWork.For(_due.Count, _updateOne ??= UpdateOne);

            bool ground = Weather.SurfaceWetness > 0.001f || Weather.SnowAnywhere;
            BodyWeather.Active = bodies > 0 && (any || ground || _air.Falls);
            BodyWeather.CarriedActive = carried;
        }

        private void UpdateOne(int i)
        {
            var body = _due[i];
            try { body.Update(_air); }
            catch (Exception e) { CallbackErrors.Report(body.Animator, "BodyWeather", e); }
        }

        private void Gather(WeatherBody body, double now)
        {
            var animator = body.Animator;
            body.Find();
            body.World = animator.Transform.Matrix;
            body.At = body.World.Translation;
            body.Height = MathF.Max(animator.BoundsCenter.Y * 2f * animator.Transform.WorldScale.Y, 0.3f);
            foreach (var item in body.Items)
                if (!item.Renderer.IsDestroyed) item.World = item.Renderer.Transform.Matrix;

            // The shelter and the fires only count while something falls or is on it
            if (!_air.Falls && body.Dry) return;
            var head = body.At + new Vector3(0f, body.Height, 0f);
            float open = ShelterMap.OpenAt(head);
            if (now - body.OpenAsked >= RoofSeconds || now < body.OpenAsked)
            {
                body.OpenAsked = now;
                body.Roofed = open > 0.05f && Roofed(head + new Vector3(0f, 0.3f, 0f));
            }
            body.Open = body.Roofed ? 0f : open;

            if (now - _firesAt > 1.0 || now < _firesAt) FindFires(now);
            float warmth = 0f;
            foreach (var fire in _fires)
            {
                float d = Vector3.Distance(new Vector3(fire.X, fire.Y, fire.Z), body.At + new Vector3(0f, MathF.Min(body.Height * 0.5f, 1f), 0f));
                warmth = MathF.Max(warmth, Math.Clamp((fire.W - d) / (0.5f * fire.W), 0f, 1f));
            }
            body.Warmth = warmth;
        }

        private void FindFires(double now)
        {
            _firesAt = now;
            _fires.Clear();
            var camera = Camera.Main;
            if (camera == null) return;
            var eye = camera.Position;
            var lights = ComponentCache<PointLight>.All;
            for (int i = 0; i < lights.Count; i++)
            {
                var light = lights[i];
                if (light.Flicker <= 0f || light.Lumens < FireLumens || !light.Enabled || light.Entity == null) continue;
                var at = light.Transform.WorldPosition;
                if (Vector3.DistanceSquared(at, eye) > FiresWithin * FiresWithin) continue;
                _fires.Add(new Vector4(at, MathF.Min(2.5f * MathF.Sqrt(light.Lumens / 1000f), 6f)));
            }
        }

        private readonly RaycastHitData[] _hits = new RaycastHitData[16];

        // Something solid over a head: a deck, a roof, a cave's rock (the terrain is a collider too). Only what a Collider
        // made: never a capsule, its own or a rider's
        private bool Roofed(Vector3 head)
        {
            var scene = PhysicsWorld.Scene;
            if (scene == null) return false;
            int count = scene.RaycastInto(head, Vector3.UnitY, RoofWithin, _hits, out _);
            for (int i = 0; i < count; i++)
            {
                var shape = _hits[i].Shape;
                if (shape != null && (shape.Flags & ShapeFlag.TriggerShape) == 0 && shape.UserData is Collider) return true;
            }
            return false;
        }
    }
}
