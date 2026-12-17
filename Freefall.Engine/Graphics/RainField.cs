using System;
using System.Numerics;
using System.Runtime.InteropServices;
using Freefall.Base;
using Freefall.Components;
using Vortice.Direct3D;
using Vortice.Direct3D12;

namespace Freefall.Graphics
{
    /// <summary>
    /// The rain as a field: a lattice of drops fixed in the world that the camera moves through, nothing simulated.
    ///
    /// Each drop's place is a function of its number and the clock (rain_field_cs.hlsl): a hashed place in its box, falling
    /// at a steady speed of its own, carried sideways by the wind. Round the camera stand
    /// <see cref="EngineSettings.RainFieldCascades"/> boxes, each <see cref="Step"/> times the one inside it and holding
    /// as many drops (<see cref="EngineSettings.RainFieldDrops"/>); a drop is wrapped into its box, so the boxes are
    /// always full, however fast the camera moves, turns or is put elsewhere, and no drop moves with the camera. The
    /// density hands over from each box to the next where they meet. A drop is drawn as a streak (rain_field.fx) while
    /// it is over the surface the sky sees under it (weather_surface.hlsli: meshes from above, the terrain, lakes and
    /// rivers, the sea with its waves from <see cref="SeaField"/>). Where it has passed that surface it struck it: the
    /// strike rings the water (<see cref="RainImpacts"/>, water.fx) and every
    /// <see cref="EngineSettings.RainSplashEvery"/>-th drop throws up a splash there, a body of water found per pixel
    /// and lit as water (rain_splash.fx), standing along the surface's own slope. Streak, ring and splash are one
    /// drop's, at any distance.
    ///
    /// How much falls is <see cref="Weather.Rain"/> at the camera, in sheets that drift with the wind; the wind is
    /// <see cref="Weather.FallWind"/>. Per view: one compute pass in the Transparent pass (the drops in view and their
    /// splashes into two lists), then the two draws in the OIT passes (or sorted in the Forward pass). The strikes are
    /// written by the first view of a tick.
    ///
    /// It replaces, while <see cref="EngineSettings.RainField"/> is on, the rain emitter and the splash emitter an
    /// EnvironmentController drives (they are held at no emission) and the rain of the far layers
    /// (<see cref="PrecipitationLayers"/>); snow and hail stay with those. Docs: atmospheric_effects/weather.md §3.
    /// </summary>
    public static class RainField
    {
        /// <summary>Each cascade's box is this many times the one inside it (rain_field_cs.hlsl FIELD_STEP).</summary>
        public const float Step = 3f;

        /// <summary>Seconds after which the fall repeats (FIELD_LOOP): the clock is handed over as the share of it gone.</summary>
        public const double LoopSeconds = 256.0;

        /// <summary>The drops fall at speeds between these (m/s): large drops' terminal speeds.</summary>
        public const float SpeedMin = 7f, SpeedMax = 9.5f;

        private const int MaxCascades = 4;
        private const int FrameCount = 3;
        private const int DropStride = 32;      // rain_field.hlsli RainDrop
        private const int SplashStride = 48;    // rain_field.hlsli RainSplash

        /// <summary>Must match RainFrame in rain_field.hlsli (288 bytes). The snow field fills one too (SnowField).</summary>
        [StructLayout(LayoutKind.Sequential)]
        internal struct Frame
        {
            public Matrix4x4 ShelterVP;
            public uint ShelterDepth, ShelterSlice, WaterSlice, TerrainPages;
            public Vector3 TerrainOrigin; public uint Ocean;
            public Vector2 TerrainSize; public Vector2 SeaOrigin;
            public Vector2 SeaFarOrigin; public uint SeaField; public uint Cascades;
            public Vector3 Extent; public uint DropsPerCascade;
            public Vector2 Drift; public float Loop; public float Share;
            public Vector2 Wind; public float SpeedMin; public float SpeedMax;
            public Vector3 Eye; public float DeltaTime;
            public uint SplashStride; public float SplashLife; public float SplashSize; public float SplashShare;
            public uint NowMs; public uint Pad0; public float StreakRadius; public float Pad1;
            public Matrix4x4 ViewProjection;    // the one the depth G-buffer was drawn with
        }

        private static ComputeShader? _compute;
        private static int _kBegin, _kClearImpacts, _kField;
        private static Material? _streakMaterial, _splashMaterial;
        private static GraphicsBuffer? _drops, _splashes, _args;
        private static readonly GraphicsBuffer?[] _frames = new GraphicsBuffer?[FrameCount];
        private static ID3D12DescriptorHeap[]? _heaps;
        private static int _dropCapacity, _splashCapacity;
        private static bool _failed;

        // The field's clock and how far the wind has carried it, kept while it does not rain too: the rain that comes
        // back is not the rain that left
        private static double _clock, _driftX, _driftZ;
        private static Vector3 _wind;
        private static int _cascades, _dropsPerCascade, _splashEvery;
        private static float _extent, _height;

        private static int _preparedTick = -1;
        private static bool _prepared;
        private static int _computedTick = -1;
        private static bool _ready;

        /// <summary>The field makes the rain (else the emitters and the far layers do).</summary>
        public static bool Enabled => Engine.Settings.RainField;

        /// <summary>It rains at the camera, and the field draws it.</summary>
        public static bool Active => Enabled && Weather.Rain > 0.002f && !Underwater.CameraUnder;

        /// <summary>Once a tick, before the views enqueue: the clock and the wind's carry move on. False = nothing to draw.</summary>
        internal static bool PrepareFrame()
        {
            if (_preparedTick == Engine.TickCount) return _prepared;
            _preparedTick = Engine.TickCount;
            _prepared = false;

            var settings = Engine.Settings;
            _cascades = Math.Clamp(settings.RainFieldCascades, 1, MaxCascades);
            _dropsPerCascade = Math.Clamp(settings.RainFieldDrops, 64, 1 << 20) / 64 * 64;
            _extent = Math.Clamp(settings.RainFieldExtent, 2f, 64f);
            _height = Math.Clamp(settings.RainFieldHeight, 4f, 128f);
            _splashEvery = Math.Max(0, settings.RainSplashEvery);

            float dt = Time.Delta;
            _clock = (_clock + dt) % LoopSeconds;
            _wind = Weather.FallWind(0.5f * (SpeedMin + SpeedMax));
            double period = 2.0 * _extent * Math.Pow(Step, _cascades - 1);
            _driftX = Wrap(_driftX + _wind.X * dt, period);
            _driftZ = Wrap(_driftZ + _wind.Z * dt, period);

            if (_failed || !Active) return false;
            try
            {
                EnsureResources();
            }
            catch (Exception ex)
            {
                _failed = true;
                Debug.LogError("RainField", $"Init failed, the rain is not drawn: {ex.Message}");
                return false;
            }
            return _prepared = true;
        }

        private static double Wrap(double value, double period) => value - Math.Floor(value / period) * period;

        private static void EnsureResources()
        {
            var device = Engine.Device;
            if (_compute == null)
            {
                if (Marshal.SizeOf<Frame>() != 288)
                    throw new InvalidOperationException("RainField.Frame must match RainFrame in rain_field.hlsli (288 bytes)");
                _compute = new ComputeShader("rain_field_cs.hlsl");
                _kBegin = _compute.FindKernel("CSBegin");
                _kClearImpacts = _compute.FindKernel("CSClearImpacts");
                _kField = _compute.FindKernel("CSField");
                _streakMaterial = new Material(new Effect("rain_field"));
                _splashMaterial = new Material(new Effect("rain_splash"));
                _args = GraphicsBuffer.CreateStructured<uint>(8, uav: true);
                for (int i = 0; i < FrameCount; i++)
                    _frames[i] = GraphicsBuffer.CreateUpload<Frame>(1, mapped: true);
                _heaps = [device.SrvHeap];
            }

            // Room for every drop to be in view at once, and every splash of theirs
            int drops = _cascades * _dropsPerCascade;
            if (_dropCapacity < drops)
            {
                device.DeferDispose(_drops);
                _drops = GraphicsBuffer.CreateStructured(drops, DropStride, srv: true, uav: true);
                _dropCapacity = drops;
            }
            int splashes = _splashEvery > 0 ? drops / _splashEvery + _cascades : 64;
            if (_splashCapacity < splashes)
            {
                device.DeferDispose(_splashes);
                _splashes = GraphicsBuffer.CreateStructured(splashes, SplashStride, srv: true, uav: true);
                _splashCapacity = splashes;
            }
        }

        /// <summary>Transparent pass: this view's drops and splashes into their lists; the first view writes the strikes.</summary>
        internal static unsafe void Compute(ID3D12GraphicsCommandList cmd)
        {
            _ready = false;
            var renderer = DeferredRenderer.Current;
            var camera = Camera.Main;
            if (!_prepared || renderer == null || renderer.FrustumConstantsAddress == 0 || camera == null) return;

            var device = Engine.Device;
            bool first = _computedTick != Engine.TickCount;
            _computedTick = Engine.TickCount;

            cmd.SetDescriptorHeaps(1, _heaps!);
            cmd.SetComputeRootSignature(device.GlobalRootSignature);
            PixMarker.Begin(cmd, "Rain field");

            var eye = camera.Position;
            bool sea = SeaField.Ensure(cmd, eye);
            var shelter = SkyCapture.Shelter;
            var terrain = Atmosphere.TerrainCover;
            var settings = Engine.Settings;
            var frame = _frames[Engine.FrameIndex % FrameCount]!;
            *frame.WritePtr<Frame>() = new Frame
            {
                ShelterVP = shelter.VP,
                ShelterDepth = shelter.Depth,
                ShelterSlice = shelter.Slice,
                WaterSlice = SkyCapture.Water,
                TerrainPages = terrain.Pages,
                TerrainOrigin = terrain.Origin,
                Ocean = OceanRenderer.DrawnThisTick?.SurfDataSrv ?? 0u,
                TerrainSize = terrain.Size,
                SeaOrigin = SeaField.Origin,
                SeaFarOrigin = SeaField.FarOrigin,
                SeaField = sea ? SeaField.Srv : 0u,
                Cascades = (uint)_cascades,
                Extent = new Vector3(_extent, _height, _extent),
                DropsPerCascade = (uint)_dropsPerCascade,
                Drift = new Vector2((float)_driftX, (float)_driftZ),
                Loop = (float)(_clock / LoopSeconds),
                Share = Math.Clamp(Weather.Rain, 0f, 1f),
                Wind = new Vector2(_wind.X, _wind.Z),
                SpeedMin = SpeedMin,
                SpeedMax = SpeedMax,
                Eye = eye,
                DeltaTime = Time.Delta,
                SplashStride = (uint)_splashEvery,
                SplashLife = Math.Clamp(settings.RainSplashLife, 0.05f, 2f),
                SplashSize = Math.Clamp(settings.RainSplashSize, 0.005f, 1f),
                SplashShare = 1f,
                NowMs = RainImpacts.NowMs,
                StreakRadius = 0.5f,
                ViewProjection = camera.ViewProjection,
            };

            cmd.SetComputeRootConstantBufferView(1, renderer.FrustumConstantsAddress);    // b0 FrustumPlanes
            var cs = _compute!;
            cs.SetPushConstant("Frame", frame.SrvIndex);
            cs.SetPushConstant("DropsUAV", _drops!.UavIndex);
            cs.SetPushConstant("SplashesUAV", _splashes!.UavIndex);
            cs.SetPushConstant("ArgsUAV", _args!.UavIndex);

            // What the screen shows is a surface for the rain too: what moves is in no capture (a ship, a character), so
            // by the captures alone it fell through decks and nothing splashed on them. This frame's depth and normals,
            // still bound as render targets in this pass (the G-buffer fill): readable for the dispatch
            bool screen = renderer.DepthGBuffer != null && renderer.Normals != null;
            if (screen)
            {
                cmd.ResourceBarrierTransition(renderer.DepthGBuffer!.Native, ResourceStates.RenderTarget, ResourceStates.NonPixelShaderResource);
                cmd.ResourceBarrierTransition(renderer.Normals!.Native, ResourceStates.RenderTarget, ResourceStates.NonPixelShaderResource);
            }
            cs.SetPushConstant("Depth", screen ? renderer.DepthGBuffer!.BindlessIndex : 0u);
            cs.SetPushConstant("Normals", screen ? renderer.Normals!.BindlessIndex : 0u);

            // Where the rain strikes the water (water.fx's rings are born there): written by the first view of a tick,
            // emptied first when it was made or long idle
            uint impacts = 0;
            if (first)
            {
                impacts = RainImpacts.Begin(cmd, out bool clear);
                cs.SetPushConstant("ImpactsUAV", impacts);
                if (clear)
                {
                    cs.Dispatch(_kClearImpacts, cmd, (uint)(RainImpacts.Layers * RainImpacts.Size * RainImpacts.Size + 63) / 64);
                    cmd.ResourceBarrier(new ResourceBarrier(new ResourceUnorderedAccessViewBarrier(null)));
                }
            }
            cs.SetPushConstant("ImpactsUAV", impacts);

            _drops.Transition(cmd, ResourceStates.UnorderedAccess);
            _splashes.Transition(cmd, ResourceStates.UnorderedAccess);
            _args.Transition(cmd, ResourceStates.UnorderedAccess);
            cs.Dispatch(_kBegin, cmd, 1);
            _args.UAVBarrier(cmd);
            cs.Dispatch(_kField, cmd, (uint)(_cascades * _dropsPerCascade + 63) / 64);
            if (impacts != 0) RainImpacts.End(cmd);   // read by the water's draws, later this frame
            if (screen)
            {
                cmd.ResourceBarrierTransition(renderer.DepthGBuffer!.Native, ResourceStates.NonPixelShaderResource, ResourceStates.RenderTarget);
                cmd.ResourceBarrierTransition(renderer.Normals!.Native, ResourceStates.NonPixelShaderResource, ResourceStates.RenderTarget);
            }

            // Hand the lists to the draws (these transitions also order them after the dispatch)
            _drops.Transition(cmd, ResourceStates.NonPixelShaderResource);
            _splashes.Transition(cmd, ResourceStates.NonPixelShaderResource);
            _args.Transition(cmd, ResourceStates.IndirectArgument);
            PixMarker.End(cmd);
            _ready = true;
        }

        /// <summary>Forward pass of the same view, after its water: sorted, when order-independent transparency is off.</summary>
        internal static void Render(ID3D12GraphicsCommandList cmd)
        {
            if (!OrderIndependentTransparency.Active)
            {
                Draw(cmd, RenderPass.Transparent);
                _ready = false;
                return;
            }
            if (!OrderIndependentTransparency.Sorted) return;
            cmd.RSSetScissorRect(OrderIndependentTransparency.SortedScissor);
            Draw(cmd, RenderPass.Transparent);
            cmd.RSSetScissorRect(OrderIndependentTransparency.FullScissor);
        }

        internal static void RenderOITMoments(ID3D12GraphicsCommandList cmd) => Draw(cmd, RenderPass.OITMoments);

        internal static void RenderOIT(ID3D12GraphicsCommandList cmd)
        {
            Draw(cmd, RenderPass.OIT);
            _ready = false;
        }

        // The streaks, then the splashes, each from the count the compute pass gave its list
        private static void Draw(ID3D12GraphicsCommandList cmd, RenderPass pass)
        {
            if (!_ready) return;
            var device = Engine.Device;
            cmd.SetDescriptorHeaps(1, _heaps!);

            _streakMaterial!.SetPass(pass);
            _streakMaterial.Apply(cmd, device);
            _streakMaterial.SetPass(RenderPass.Transparent);
            cmd.SetGraphicsRoot32BitConstant(0, _drops!.SrvIndex, 0);         // DropsIdx
            cmd.SetGraphicsRoot32BitConstant(0, BitConverter.SingleToUInt32Bits(1f / MathF.Max(Time.Delta, 1e-4f)), 1);    // PerSecondBits
            cmd.IASetPrimitiveTopology(PrimitiveTopology.TriangleList);
            cmd.ExecuteIndirect(device.DrawInstancedSignature, 1, _args!.Native, 0, null, 0);

            if (_splashEvery <= 0) return;
            _splashMaterial!.SetPass(pass);
            _splashMaterial.Apply(cmd, device);
            _splashMaterial.SetPass(RenderPass.Transparent);
            cmd.SetGraphicsRoot32BitConstant(0, _splashes!.SrvIndex, 0);      // SplashesIdx
            cmd.IASetPrimitiveTopology(PrimitiveTopology.TriangleList);
            cmd.ExecuteIndirect(device.DrawInstancedSignature, 1, _args.Native, 16, null, 0);
        }
    }

    /// <summary>
    /// The render half of <see cref="RainField"/>: once per rendered view while draws are enqueued. The compute pass is a
    /// custom action of the Transparent pass (as the particles' is), the draws go to the OIT passes, or after the Forward
    /// pass's batches (the water) when transparency is sorted.
    /// </summary>
    [UpdateInEditor]
    [UpdateInGroup(typeof(RenderGroup))]
    [UpdateAfter(typeof(ScriptDrawSystem))]
    [ClientOnly]
    public sealed class RainFieldRenderSystem : EntitySystem
    {
        private static readonly Action<ID3D12GraphicsCommandList> _compute = RainField.Compute;
        private static readonly Action<ID3D12GraphicsCommandList> _render = RainField.Render;
        private static readonly Action<ID3D12GraphicsCommandList> _oitMoments = RainField.RenderOITMoments;
        private static readonly Action<ID3D12GraphicsCommandList> _oit = RainField.RenderOIT;

        public override void Update()
        {
            if (!RainField.PrepareFrame()) return;
            CommandBuffer.Enqueue(RenderPass.Transparent, _compute);
            CommandBuffer.EnqueueLate(RenderPass.Forward, _render);
            if (OrderIndependentTransparency.MomentsDue && OrderIndependentTransparency.Active)
                CommandBuffer.Enqueue(RenderPass.OITMoments, _oitMoments);
            if (OrderIndependentTransparency.Active)
                CommandBuffer.Enqueue(RenderPass.OIT, _oit);
        }
    }
}
