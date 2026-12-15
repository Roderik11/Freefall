using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.InteropServices;
using Vortice.Direct3D12;
using Vortice.DXGI;

namespace Freefall.Graphics
{
    /// <summary>
    /// Grass and plants round the camera pushed aside by the bodies going through them: a field <see cref="Size"/>² over
    /// <see cref="Span"/> metres of which way and how far a plant is laid over (grass_bend_cs.hlsl), stepped once a tick
    /// and pressed by whatever the frame puts in it (<see cref="Press"/>: a character's capsule, an animal's body line,
    /// later a spell's blast). The plants spring back by <see cref="KeptPerSecond"/>; a body standing still holds them
    /// down, one walking leaves a trail that rises behind it. Its texels are world cells wrapped into the texture, so it
    /// follows the camera without being moved. The procedural grass, the plants and the cards read it at their roots
    /// (common.fx GrassBendAt), their shadows too. It runs only while something pressed in the last
    /// <see cref="LivesFor"/> seconds; otherwise nothing is done and the shaders skip it.
    /// Docs: .agent/knowledge/terrain_system/implementation/grass_bending.md.
    /// </summary>
    public static class GrassBending
    {
        /// <summary>Cells a side (common.fx GRASS_BEND_SIZE, grass_bend_cs.hlsl SIZE).</summary>
        public const int Size = 512;

        /// <summary>Metres a side: 12.5 cm cells, out to 32 m from the camera (common.fx GRASS_BEND_SPAN).</summary>
        public const float Span = 64f;

        public const float Cell = Span / Size;

        /// <summary>Share of a plant's bend left after a second: a trodden trail stands up again over 3–4 s.</summary>
        public const float KeptPerSecond = 0.4f;

        /// <summary>Seconds the field goes on after the last press: by then every plant stands again.</summary>
        public const float LivesFor = 8f;

        private const int MaxBenders = 256;
        private const int FrameCount = 3;

        /// <summary>One body pressing the plants (grass_bend_cs.hlsl GrassBender, 32 bytes).</summary>
        [StructLayout(LayoutKind.Sequential, Pack = 4)]
        private struct Bender
        {
            public Vector2 A;
            public Vector2 B;
            public float Radius;
            public float Press;
            public Vector2 Velocity;
        }

        private static readonly object _lock = new();
        private static readonly List<Bender> _pending = new();
        private static readonly Bender[] _taken = new Bender[MaxBenders];
        private static float _alive;
        private static Vector2 _eye;                       // where the field was centred at the last step

        private static ComputeShader? _shader;
        private static int _kStep;
        private static RenderTexture2D[]? _fields;         // the last step's and this one's, in turn
        private static readonly ResourceStates[] _states = new ResourceStates[2];
        private static int _cur;
        private static readonly GraphicsBuffer?[] _benders = new GraphicsBuffer?[FrameCount];
        private static int _originX, _originZ;              // the window's corner, in cells
        private static bool _fresh = true;
        private static int _steppedTick = -1;
        private static double _lastStep;

        /// <summary>The bend now (Texture2D&lt;float2&gt;), 0 while nothing presses the plants.</summary>
        public static uint Srv { get; private set; }

        /// <summary>The bend as the step before left it, for the motion vectors; 0 = none (the shaders take <see cref="Srv"/>).</summary>
        public static uint PrevSrv { get; private set; }

        /// <summary>World xz the field is centred on.</summary>
        public static Vector2 Center { get; private set; }

        /// <summary>
        /// A body in the plants this frame: its capsule's line over the ground from <paramref name="a"/> to
        /// <paramref name="b"/> (the same point for an upright capsule, nose and tail for an animal's), <paramref name="radius"/>
        /// metres round it, moving at <paramref name="velocity"/> (only its xz counts). <paramref name="press"/>: 0..1, how
        /// hard it bears down (1 = walking through, less for something light or off the ground: the caller knows whether
        /// its body is in the plants at all). The plants under it are laid the way it moves, those at its side out from it.
        /// Every frame it is there; places farther than the field reaches from the camera are left out. Any thread.
        /// </summary>
        public static void Press(Vector3 a, Vector3 b, float radius, Vector3 velocity, float press = 1f)
            => Press(a, b, radius, velocity, press, body: true);

        /// <summary>
        /// The grass bent as <see cref="Press"/> bends it, by something that is no body (a spell's wind, a blast's ring):
        /// not one of the bodies <see cref="Pressed"/> tells of. Any thread.
        /// </summary>
        public static void Blow(Vector3 a, Vector3 b, float radius, Vector3 velocity, float press = 1f)
            => Press(a, b, radius, velocity, press, body: false);

        private static void Press(Vector3 a, Vector3 b, float radius, Vector3 velocity, float press, bool body)
        {
            if (radius <= 0f || press <= 0f) return;
            float reach = Span * 0.5f + radius * 2f;
            var mid = new Vector2((a.X + b.X) * 0.5f, (a.Z + b.Z) * 0.5f);
            if (MathF.Abs(mid.X - _eye.X) > reach || MathF.Abs(mid.Y - _eye.Y) > reach) return;

            // Kept for game code whose plants are not the grass (Pressed: a bush a body walks into), whether or not the
            // grass bends
            if (body)
                lock (_lock)
                    if (_pendingPresses.Count < MaxBenders)
                        _pendingPresses.Add(new PlantPress { A = a, B = b, Radius = radius, Velocity = velocity, Press = MathF.Min(press, 1f) });
            if (!Engine.Settings.GrassBending) return;
            var bender = new Bender
            {
                A = new Vector2(a.X, a.Z),
                B = new Vector2(b.X, b.Z),
                Radius = radius,
                Press = MathF.Min(press, 1f),
                Velocity = new Vector2(velocity.X, velocity.Z),
            };
            lock (_lock)
            {
                if (_pending.Count < MaxBenders) _pending.Add(bender);
                _alive = LivesFor;
            }
        }

        /// <summary>One body in the plants, as <see cref="Press"/> was given it (<see cref="Pressed"/>).</summary>
        public struct PlantPress
        {
            /// <summary>Its line over the ground, as pressed (heights included).</summary>
            public Vector3 A, B;
            public float Radius;
            public Vector3 Velocity;
            /// <summary>0..1, how hard it bore down.</summary>
            public float Press;
        }

        private static readonly List<PlantPress> _pendingPresses = new();
        private static PlantPress[] _pressed = new PlantPress[MaxBenders];
        private static int _pressedCount;

        /// <summary>
        /// The bodies that pressed the plants in the frame before the last step (characters, mounts, animals, spells: every
        /// <see cref="Press"/> within the field's reach of the camera, whether or not <see cref="EngineSettings.GrassBending"/>
        /// is on), copied into <paramref name="into"/> (at most its length); how many. For game code whose plants are not the
        /// grass: a bush that shakes and rustles when a body walks into it. A frame late. Any thread.
        /// </summary>
        public static int Pressed(PlantPress[] into)
        {
            if (into == null) return 0;
            lock (_lock)
            {
                int n = Math.Min(_pressedCount, into.Length);
                Array.Copy(_pressed, into, n);
                return n;
            }
        }

        /// <summary>An upright capsule standing on <paramref name="feet"/> (a character): <see cref="Press"/> with one point.</summary>
        public static void Press(Vector3 feet, float radius, Vector3 velocity, float press = 1f)
            => Press(feet, feet, radius, velocity, press);

        /// <summary>
        /// The frame's step, before the G-buffer is drawn (DeferredRenderer): the plants spring back by the time since the
        /// last step, the window follows the camera by whole cells and the frame's bodies press theirs down. Leaves both
        /// fields readable by every shader stage.
        /// </summary>
        internal static void Step(ID3D12GraphicsCommandList list, Vector3 camera)
        {
            // Once a tick, by the first view drawn (the editor's other viewports read the same field)
            if (_steppedTick == Engine.TickCount) return;
            _steppedTick = Engine.TickCount;
            _eye = new Vector2(camera.X, camera.Z);

            double now = Base.Time.TotalTime;
            float dt = (float)Math.Clamp(now - _lastStep, 0.0, 0.25);
            _lastStep = now;
            int count;
            bool live = Engine.Settings.GrassBending;
            lock (_lock)
            {
                // The frame's bodies for Pressed, whether or not the grass bends
                _pressedCount = Math.Min(_pendingPresses.Count, _pressed.Length);
                for (int i = 0; i < _pressedCount; i++) _pressed[i] = _pendingPresses[i];
                _pendingPresses.Clear();

                _alive -= dt;
                live &= _alive > 0f;
                count = live ? Math.Min(_pending.Count, MaxBenders) : 0;
                for (int i = 0; i < count; i++) _taken[i] = _pending[i];
                _pending.Clear();
                if (!live) _alive = MathF.Max(_alive, 0f);
            }
            if (!live)
            {
                Srv = PrevSrv = 0;
                _fresh = true;
                return;
            }

            EnsureResources();
            var device = Engine.Device;
            list.SetDescriptorHeaps(1, new[] { device.SrvHeap });
            list.SetComputeRootSignature(device.GlobalRootSignature);
            PixMarker.Begin(list, "Grass bending");

            int prevOriginX = _originX, prevOriginZ = _originZ;
            _originX = (int)MathF.Floor(camera.X / Cell) - Size / 2;
            _originZ = (int)MathF.Floor(camera.Z / Cell) - Size / 2;
            Center = new Vector2((_originX + Size / 2) * Cell, (_originZ + Size / 2) * Cell);

            int slot = Engine.FrameIndex % FrameCount;
            var benders = _benders[slot] ??= GraphicsBuffer.CreateUpload<Bender>(MaxBenders, mapped: true);
            unsafe
            {
                var write = benders.WritePtr<Bender>();
                for (int i = 0; i < count; i++) write[i] = _taken[i];
            }

            int prev = _cur, next = 1 - _cur;
            ToState(list, prev, Read);
            ToState(list, next, ResourceStates.UnorderedAccess);
            var s = _shader!;
            s.SetPushConstant(_kStep, "PrevSrv", _fields![prev].BindlessIndex);
            s.SetPushConstant(_kStep, "OutUAV", _fields[next].UavIndex);
            s.SetPushConstant(_kStep, "BendersSrv", benders.SrvIndex);
            s.SetPushConstant(_kStep, "BenderCount", (uint)count);
            s.SetPushConstant(_kStep, "OriginX", unchecked((uint)_originX));
            s.SetPushConstant(_kStep, "OriginZ", unchecked((uint)_originZ));
            s.SetPushConstant(_kStep, "PrevOriginX", unchecked((uint)prevOriginX));
            s.SetPushConstant(_kStep, "PrevOriginZ", unchecked((uint)prevOriginZ));
            s.SetPushConstant(_kStep, "KeptBits", BitConverter.SingleToUInt32Bits(MathF.Pow(KeptPerSecond, dt)));
            s.SetPushConstant(_kStep, "Fresh", _fresh ? 1u : 0u);
            s.Dispatch(_kStep, list, Size / 8, Size / 8);
            ToState(list, next, Read);

            PrevSrv = _fresh ? 0u : _fields[prev].BindlessIndex;
            Srv = _fields[next].BindlessIndex;
            _cur = next;
            _fresh = false;
            PixMarker.End(list);
        }

        private static void EnsureResources()
        {
            if (_fields != null) return;
            _shader = new ComputeShader("grass_bend_cs.hlsl");
            _kStep = _shader.FindKernel("CSStep");
            _fields = new RenderTexture2D[2];
            for (int i = 0; i < 2; i++)
            {
                _fields[i] = new RenderTexture2D(Engine.Device, Size, Size, Format.R16G16_Float, randomWrite: true);
                _states[i] = ResourceStates.Common;
            }
            _cur = 0;
        }

        // Read by the step (compute) and by the plants (mesh and amplification shaders: non-pixel)
        private const ResourceStates Read = ResourceStates.PixelShaderResource | ResourceStates.NonPixelShaderResource;

        private static void ToState(ID3D12GraphicsCommandList list, int i, ResourceStates state)
        {
            if (_states[i] == state) return;
            list.ResourceBarrierTransition(_fields![i].Native, _states[i], state);
            _states[i] = state;
        }
    }
}
