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
    /// The snow as a field: a lattice of flakes fixed in the world that the camera moves through, nothing simulated, on the
    /// rain field's lattice (<see cref="RainField"/>, weather_field.hlsli).
    ///
    /// Each flake's place is a function of its number and the clock (snow_field_cs.hlsl): a hashed place in its box, falling
    /// at a slow speed of its own (<see cref="SpeedMin"/>-<see cref="SpeedMax"/>), swaying on circles of its own (wider in a
    /// gale, and lifted and dropped by its eddies), carried by the whole wind near the ground, gusts and all
    /// (<see cref="Wind.Local"/>: in a gale the snow flies nearly level). Round the camera stand
    /// <see cref="EngineSettings.SnowFieldCascades"/> boxes, each three times the one inside it and holding as many flakes
    /// (<see cref="EngineSettings.SnowFieldFlakes"/>). A flake is drawn (snow_field.fx) while it is over the surface it falls
    /// onto: the surface the sky sees under it, the first mesh its slanted way meets (nothing in a wall's lee), what the
    /// screen shows on its way. The first box draws single flakes, the outer ones sheets that carry the flakes round them.
    ///
    /// How much falls is <see cref="Weather.Snow"/> at the camera, in sheets that drift with the wind; the white-out is the
    /// air's (Weather.HazeKm). Blowing snow is not the field's: <see cref="Weather.SnowDrift"/> (ribbons on the lattice were
    /// tried and dropped the same day: cards that tilted over every edge, "like a conveyer belt of disconnected quads",
    /// user). Per view: one compute pass in the Transparent pass, then the draw in the OIT passes (or sorted in the Forward
    /// pass).
    ///
    /// It replaces, while <see cref="EngineSettings.SnowField"/> is on, the snow emitter an EnvironmentController drives
    /// (held at no emission) and the snow of the far layers (<see cref="PrecipitationLayers"/>); hail stays with its
    /// emitter. Docs: atmospheric_effects/weather.md §3.
    /// </summary>
    public static class SnowField
    {
        /// <summary>The flakes fall at speeds between these (m/s): aggregates of dendrites, faster for rimed ones.</summary>
        public const float SpeedMin = 0.6f, SpeedMax = 1.5f;

        /// <summary>
        /// Where no snow falls the field flies the dust the wind lifts (<see cref="Weather.DustLift"/>): grit settling at
        /// these speeds (m/s; carried by the whole wind, so a storm drives it level), thinning by e every
        /// <see cref="DustScale"/> metres over the surface under it, tan specks of <see cref="Weather.DustColor"/>
        /// (snow_field.fx). Snow and dust never fly together: lying snow and anything falling hold the dust.
        /// </summary>
        public const float DustSpeedMin = 0.15f, DustSpeedMax = 0.5f, DustScale = 2.5f;

        /// <summary>The field flies dust this frame rather than snow.</summary>
        public static bool Dust => Weather.Snow <= 0.002f;

        private const int MaxCascades = 4;
        private const int FrameCount = 3;
        private const int FlakeStride = 32;     // snow_field.hlsli SnowFlake

        private static ComputeShader? _compute;
        private static int _kBegin, _kField;
        private static Material? _material;
        private static GraphicsBuffer? _flakes, _args;
        private static readonly GraphicsBuffer?[] _frames = new GraphicsBuffer?[FrameCount];
        private static ID3D12DescriptorHeap[]? _heaps;
        private static int _flakeCapacity;
        private static bool _failed;

        // The field's clock and how far the wind has carried it, kept while it does not snow too
        private static double _clock, _driftX, _driftZ;
        private static Vector3 _wind;
        private static int _cascades, _flakesPerCascade;
        private static float _extent, _height;

        private static int _preparedTick = -1;
        private static bool _prepared;
        private static bool _ready;
        private static bool _drawDust;          // what this view's list holds (Compute), for the draw

        /// <summary>The field makes the snow (else the emitter and the far layers do).</summary>
        public static bool Enabled => Engine.Settings.SnowField;

        /// <summary>It snows at the camera, or the wind lifts dust there, and the field draws it.</summary>
        public static bool Active => Enabled && (Weather.Snow > 0.002f || Weather.DustLift > 0.01f) && !Underwater.CameraUnder;

        /// <summary>Once a tick, before the views enqueue: the clock and the wind's carry move on. False = nothing to draw.</summary>
        internal static bool PrepareFrame()
        {
            if (_preparedTick == Engine.TickCount) return _prepared;
            _preparedTick = Engine.TickCount;
            _prepared = false;

            var settings = Engine.Settings;
            _cascades = Math.Clamp(settings.SnowFieldCascades, 1, MaxCascades);
            _flakesPerCascade = Math.Clamp(settings.SnowFieldFlakes, 64, 1 << 20) / 64 * 64;
            _extent = Math.Clamp(settings.SnowFieldExtent, 2f, 64f);
            _height = Math.Clamp(settings.SnowFieldHeight, 4f, 128f);

            float dt = Time.Delta;
            _clock = (_clock + dt) % RainField.LoopSeconds;
            // The whole wind near the ground, gusts and all: a flake has no weight to keep it from going with every gust.
            // (Weather.FallWind caps it at 0.8 of the fall for the far layers, which fold past that: 0.8 m/s for snow)
            _wind = Wind.Local;
            double period = 2.0 * _extent * Math.Pow(RainField.Step, _cascades - 1);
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
                Debug.LogError("SnowField", $"Init failed, the snow is not drawn: {ex.Message}");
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
                _compute = new ComputeShader("snow_field_cs.hlsl");
                _kBegin = _compute.FindKernel("CSBegin");
                _kField = _compute.FindKernel("CSField");
                _material = new Material(new Effect("snow_field"));
                _args = GraphicsBuffer.CreateStructured<uint>(4, uav: true);
                for (int i = 0; i < FrameCount; i++)
                    _frames[i] = GraphicsBuffer.CreateUpload<RainField.Frame>(1, mapped: true);
                _heaps = [device.SrvHeap];
            }

            // Room for every flake to be in view at once
            int flakes = _cascades * _flakesPerCascade;
            if (_flakeCapacity < flakes)
            {
                device.DeferDispose(_flakes);
                _flakes = GraphicsBuffer.CreateStructured(flakes, FlakeStride, srv: true, uav: true);
                _flakeCapacity = flakes;
            }
        }

        /// <summary>Transparent pass: this view's flakes into their list.</summary>
        internal static unsafe void Compute(ID3D12GraphicsCommandList cmd)
        {
            _ready = false;
            var renderer = DeferredRenderer.Current;
            var camera = Camera.Main;
            if (!_prepared || renderer == null || renderer.FrustumConstantsAddress == 0 || camera == null) return;

            var device = Engine.Device;
            cmd.SetDescriptorHeaps(1, _heaps!);
            cmd.SetComputeRootSignature(device.GlobalRootSignature);
            PixMarker.Begin(cmd, "Snow field");

            var eye = camera.Position;
            bool sea = SeaField.Ensure(cmd, eye);
            var shelter = SkyCapture.Shelter;
            var terrain = Atmosphere.TerrainCover;
            var frame = _frames[Engine.FrameIndex % FrameCount]!;
            bool dust = Dust;
            _drawDust = dust;
            *frame.WritePtr<RainField.Frame>() = new RainField.Frame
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
                DropsPerCascade = (uint)_flakesPerCascade,
                Drift = new Vector2((float)_driftX, (float)_driftZ),
                Loop = (float)(_clock / RainField.LoopSeconds),
                Share = Math.Clamp(dust ? Weather.DustLift : Weather.Snow, 0f, 1f),
                Wind = new Vector2(_wind.X, _wind.Z),
                SpeedMin = dust ? DustSpeedMin : SpeedMin,
                SpeedMax = dust ? DustSpeedMax : SpeedMax,
                Kind = dust ? 1u : 0u,
                DustScale = DustScale,
                Eye = eye,
                DeltaTime = Time.Delta,
                StreakRadius = 0.3f,
                ViewProjection = camera.ViewProjection,
            };

            cmd.SetComputeRootConstantBufferView(1, renderer.FrustumConstantsAddress);    // b0 FrustumPlanes
            var cs = _compute!;
            cs.SetPushConstant("Frame", frame.SrvIndex);
            cs.SetPushConstant("FlakesUAV", _flakes!.UavIndex);
            cs.SetPushConstant("ArgsUAV", _args!.UavIndex);

            // What the screen shows is a surface for the snow too (a deck, a character): this frame's depth and normals,
            // still bound as render targets in this pass (the G-buffer fill), readable for the dispatch
            bool screen = renderer.DepthGBuffer != null && renderer.Normals != null;
            if (screen)
            {
                cmd.ResourceBarrierTransition(renderer.DepthGBuffer!.Native, ResourceStates.RenderTarget, ResourceStates.NonPixelShaderResource);
                cmd.ResourceBarrierTransition(renderer.Normals!.Native, ResourceStates.RenderTarget, ResourceStates.NonPixelShaderResource);
            }
            cs.SetPushConstant("Depth", screen ? renderer.DepthGBuffer!.BindlessIndex : 0u);
            cs.SetPushConstant("Normals", screen ? renderer.Normals!.BindlessIndex : 0u);

            _flakes.Transition(cmd, ResourceStates.UnorderedAccess);
            _args.Transition(cmd, ResourceStates.UnorderedAccess);
            cs.Dispatch(_kBegin, cmd, 1);
            _args.UAVBarrier(cmd);
            cs.Dispatch(_kField, cmd, (uint)(_cascades * _flakesPerCascade + 63) / 64);
            if (screen)
            {
                cmd.ResourceBarrierTransition(renderer.DepthGBuffer!.Native, ResourceStates.NonPixelShaderResource, ResourceStates.RenderTarget);
                cmd.ResourceBarrierTransition(renderer.Normals!.Native, ResourceStates.NonPixelShaderResource, ResourceStates.RenderTarget);
            }

            // Hand the list to the draw (these transitions also order it after the dispatch)
            _flakes.Transition(cmd, ResourceStates.NonPixelShaderResource);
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

        // The flakes, from the count the compute pass gave their list
        private static void Draw(ID3D12GraphicsCommandList cmd, RenderPass pass)
        {
            if (!_ready) return;
            var device = Engine.Device;
            cmd.SetDescriptorHeaps(1, _heaps!);
            _material!.SetPass(pass);
            _material.Apply(cmd, device);
            _material.SetPass(RenderPass.Transparent);
            cmd.SetGraphicsRoot32BitConstant(0, _flakes!.SrvIndex, 0);        // FlakesIdx
            // Dust: the specks' colour (DWORDs 1-3) and the kind (4)
            var colour = Weather.DustColor;
            cmd.SetGraphicsRoot32BitConstant(0, BitConverter.SingleToUInt32Bits(colour.X), 1);
            cmd.SetGraphicsRoot32BitConstant(0, BitConverter.SingleToUInt32Bits(colour.Y), 2);
            cmd.SetGraphicsRoot32BitConstant(0, BitConverter.SingleToUInt32Bits(colour.Z), 3);
            cmd.SetGraphicsRoot32BitConstant(0, _drawDust ? 1u : 0u, 4);
            cmd.IASetPrimitiveTopology(PrimitiveTopology.TriangleList);
            cmd.ExecuteIndirect(device.DrawInstancedSignature, 1, _args!.Native, 0, null, 0);
        }
    }

    /// <summary>
    /// The render half of <see cref="SnowField"/>: once per rendered view while draws are enqueued, as the rain field's
    /// (<see cref="RainFieldRenderSystem"/>).
    /// </summary>
    [UpdateInEditor]
    [UpdateInGroup(typeof(RenderGroup))]
    [UpdateAfter(typeof(RainFieldRenderSystem))]
    public sealed class SnowFieldRenderSystem : EntitySystem
    {
        private static readonly Action<ID3D12GraphicsCommandList> _compute = SnowField.Compute;
        private static readonly Action<ID3D12GraphicsCommandList> _render = SnowField.Render;
        private static readonly Action<ID3D12GraphicsCommandList> _oitMoments = SnowField.RenderOITMoments;
        private static readonly Action<ID3D12GraphicsCommandList> _oit = SnowField.RenderOIT;

        public override void Update()
        {
            if (!SnowField.PrepareFrame()) return;
            CommandBuffer.Enqueue(RenderPass.Transparent, _compute);
            CommandBuffer.EnqueueLate(RenderPass.Forward, _render);
            if (OrderIndependentTransparency.MomentsDue && OrderIndependentTransparency.Active)
                CommandBuffer.Enqueue(RenderPass.OITMoments, _oitMoments);
            if (OrderIndependentTransparency.Active)
                CommandBuffer.Enqueue(RenderPass.OIT, _oit);
        }
    }
}
