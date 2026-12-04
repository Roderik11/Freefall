using System;
using System.Numerics;
using System.Runtime.InteropServices;
using Vortice.Direct3D12;
using Freefall.Base;
using Freefall.Components;

namespace Freefall.Graphics
{
    /// <summary>
    /// The camera in the water (underwater_cs.hlsl), after the forward pass has drawn the water and before the glass and
    /// particles: every pixel whose near-plane point is under the surface sees through water. What it sees fades into the
    /// water's own light with the distance (the same Beer-Lambert as the surface's view of its bed: ShallowColor over
    /// Visibility), the light that reaches things down there is dimmed by the water above them and plays over them as
    /// caustics, and where the near plane crosses the surface (the camera half in) a waterline runs across the picture.
    /// The surfaces themselves are drawn from below by water.fx and ocean.fx (Snell's window, the mirror past it).
    ///
    /// The surface near the camera: a lake's level or a river's slope from Water.SurfaceAt (the CPU); the sea's with its
    /// waves, measured on the GPU at the camera by the probe kernel from the ocean's own displacement (ocean_surf.hlsli),
    /// at the places swimmers asked for too (Water.WatchSea), read back a few frames later for them. A dedicated server, with
    /// no camera and no view, measures only those places, with the same kernel, in its compute frame (<see cref="MeasureOnServer"/>).
    /// Docs: .agent/knowledge/ocean_system/underwater.md.
    /// </summary>
    public sealed class Underwater : IDisposable
    {
        /// <summary>This frame's water at the camera. Must match UnderwaterFrame in underwater.hlsli (144 bytes).</summary>
        [StructLayout(LayoutKind.Sequential, Pack = 4)]
        private struct Frame
        {
            public Vector2 Slope; public float SurfaceY; public uint Sea;         // the surface near the camera (Sea: take it from the probe)
            public Vector3 ShallowColor; public float Visibility;                  // the water's look (WaterBody / OceanRenderer)
            public Vector3 WaterColor; public float Caustics;
            public Vector3 SunDirection; public float SunUp;                       // the light's way (from the sun) and how high it stands
            public Vector3 SunColor; public float SunIntensity;
            public uint DepthSrv, NormalsSrv, ProbeCount, OceanData;
            public uint LinearDepthSrv;                                            // the opaque scene's view depth: what is not water
            public float Shafts;                                                   // EngineSettings.UnderwaterShafts
            public uint LightSrv; public float LightTexel;                         // the light under the waves (WaterCaustics); 0 = none
            public Vector2 LightOrigin; public Vector2 SunShear;
            public float LightPlaneY, LightSpan, LightMips;
            public float Motes;                                                    // EngineSettings.UnderwaterMotes
        }

        private const int FrameCount = 3;
        private const int MoteCells = 32;   // the motes' grid a side (MOTE_CELLS in underwater_cs.hlsl)
        private readonly ComputeShader _shader;
        private readonly int _kWater, _kProbe, _kMotes, _kMoteClear, _kShafts;
        private readonly GraphicsBuffer[] _frames = new GraphicsBuffer[FrameCount];
        private readonly GraphicsBuffer[] _places = new GraphicsBuffer[FrameCount];   // the probe's places (xz, as float4)
        private readonly GraphicsBuffer _probe;                                       // its answers: height, slope x, slope z, 1
        private readonly GraphicsBuffer[] _readback = new GraphicsBuffer[FrameCount];
        private readonly Vector2[][] _asked = new Vector2[FrameCount][];
        private readonly int[] _askedCount = new int[FrameCount];
        // What came back and the places asked for this frame, held here: at Water.SeaProbes (1024) they are too big for the stack
        private readonly Vector4[] _got = new Vector4[Water.SeaProbes + 1];
        private readonly Vector2[] _watched = new Vector2[Water.SeaProbes];
        private DirectionalLight? _sun;
        private WaterCaustics? _caustics;
        // Where the specks were drawn (CSMotes), render size: their share of the temporal upscaler's reactive mask
        private RenderTexture2D? _moteMask;
        private ResourceStates _moteMaskState;
        // The shafts at half the resolution (CSShafts), added by CSUnderwater
        private RenderTexture2D? _shafts;
        private ResourceStates _shaftsState;

        /// <summary>
        /// The camera's eye was under the water when the last frame was drawn (its near point at the middle of the picture):
        /// the weather's falling rain and snow stop for it (EnvironmentController, the precipitation layers).
        /// </summary>
        public static bool CameraUnder { get; private set; }

        /// <summary>
        /// This frame's water at the camera (StructuredBuffer of UnderwaterFrame, underwater.hlsli) while the eye is under,
        /// else 0: the particles drawn after the pass (the OIT draws) fade into the water with it, as what is opaque does.
        /// </summary>
        public static uint FrameSrv { get; private set; }

        /// <summary>
        /// Where this frame's specks were drawn (Texture2D&lt;float&gt;, render size, NonPixelShaderResource), for the
        /// temporal upscaler's reactive mask (OrderIndependentTransparency.ComposeReactive); 0 when none were. Specks
        /// smaller than a pixel carry no motion vectors of their own: without it FSR averaged nearly all of them away.
        /// </summary>
        public uint MoteMaskSrv { get; private set; }

        public Underwater()
        {
            _shader = new ComputeShader("underwater_cs.hlsl");
            _kWater = _shader.FindKernel("CSUnderwater");
            _kProbe = _shader.FindKernel("CSProbe");
            _kMotes = _shader.FindKernel("CSMotes");
            _kMoteClear = _shader.FindKernel("CSMoteClear");
            _kShafts = _shader.FindKernel("CSShafts");
            _probe = GraphicsBuffer.CreateStructured<Vector4>(Water.SeaProbes + 1, srv: true, uav: true);
            for (int i = 0; i < FrameCount; i++)
            {
                _frames[i] = GraphicsBuffer.CreateUpload<Frame>(1, mapped: true);
                _places[i] = GraphicsBuffer.CreateUpload<Vector4>(Water.SeaProbes + 1, mapped: true);
                _readback[i] = GraphicsBuffer.CreateReadback<Vector4>(Water.SeaProbes + 1);
                _asked[i] = new Vector2[Water.SeaProbes + 1];
            }
        }

        /// <summary>
        /// The pass over <paramref name="composite"/> (RenderTarget on entry and on return; <paramref name="depth"/> in
        /// DepthWrite on entry and on return), when the camera is in or near water. False when there was nothing to do.
        /// </summary>
        public unsafe bool Execute(ID3D12GraphicsCommandList list, Camera camera, RenderTexture2D composite, DepthTexture2D depth,
            RenderTexture2D linearDepth, RenderTexture2D normals, Action<ID3D12GraphicsCommandList> bindSceneConstants,
            ResourceStates depthRead, uint shadowMap)
        {
            int slot = Engine.FrameIndex % FrameCount;

            // What came back from the probe FrameCount frames ago (this slot's last use): the swimmers' sea, the camera's
            TakeAnswers(slot);

            var ocean = OceanRenderer.DrawnThisTick;
            var eye = camera.Position;
            var surface = default(WaterSurface);
            bool found = Engine.Settings.Underwater && Water.SurfaceAt(eye, 6f, out surface);
            // Near the water: a lake or river within a hand's breadth over the eye's height, the sea within its waves
            bool near = found && (surface.Kind == WaterKind.Sea
                ? ocean != null && surface.Ocean == ocean && eye.Y < surface.Height + 4f
                : eye.Y < surface.Height + 0.3f);
            CameraUnder = near && eye.Y < surface.Height;
            FrameSrv = 0;
            MoteMaskSrv = 0;

            // The world's sounds as through water while the eye is under (Engine.Muffled), eased over about a tenth of a second
            float muffled = Engine.Muffled + ((CameraUnder ? 1f : 0f) - Engine.Muffled) * MathF.Min(1f, Base.Time.SmoothDelta * 10f);
            Engine.Muffled = MathF.Abs(muffled - (CameraUnder ? 1f : 0f)) < 0.01f ? (CameraUnder ? 1f : 0f) : muffled;

            // The places to measure the sea at: the camera's (when it is at sea), then the swimmers'
            int watchedCount = Water.TakeWatched(_watched);
            bool seaEye = near && surface.Kind == WaterKind.Sea;
            int probes = ocean != null && ocean.SurfDataSrv != 0 && (seaEye || watchedCount > 0)
                ? AskPlaces(slot, new Vector2(eye.X, eye.Z), watchedCount)
                : 0;
            if (!near && probes == 0) return false;

            if (_sun == null || _sun.IsDestroyed) _sun = EntityManager.FindComponent<DirectionalLight>();
            var sun = _sun;
            var sunDir = sun != null ? Vector3.Normalize(Vector3.Transform(Vector3.UnitZ, sun.Entity.Transform.Rotation)) : -Vector3.UnitY;
            Vector3 shallow, colour;
            float visibility;
            if (surface.Body is { } body)
            {
                shallow = new Vector3(body.ShallowColor.R, body.ShallowColor.G, body.ShallowColor.B);
                colour = new Vector3(body.WaterColor.R, body.WaterColor.G, body.WaterColor.B);
                visibility = body.Visibility;
            }
            else if (surface.Ocean is { } sea)
            {
                shallow = new Vector3(sea.ShallowColor.R, sea.ShallowColor.G, sea.ShallowColor.B);
                colour = new Vector3(sea.OceanColor.R, sea.OceanColor.G, sea.OceanColor.B);
                visibility = sea.UnderwaterVisibility;
            }
            else
            {
                shallow = new Vector3(0.45f, 0.7f, 0.55f);
                colour = new Vector3(0.004f, 0.02f, 0.018f);
                visibility = 3.5f;
            }

            // The light under the waves, from the surface's own waves (WaterCaustics): while the eye is under the sea and
            // the sun is up
            var toSun = -sunDir;
            bool lit = CameraUnder && toSun.Y > 0.02f
                && (Engine.Settings.UnderwaterCaustics > 0f || Engine.Settings.UnderwaterShafts > 0f);
            var waves = default(WaterCaustics.Surface);
            bool hasWaves = false;
            if (lit && seaEye && ocean != null && ocean.SurfDataSrv != 0)
            {
                waves.OceanData = ocean.SurfDataSrv;
                waves.PlaneY = ocean.Transform.WorldPosition.Y;
                hasWaves = true;
            }
            else if (lit && surface.Body is { } lake && lake.CausticSurface(out waves))
            {
                waves.PlaneY = surface.Height;
                hasWaves = true;
            }

            *_frames[slot].WritePtr<Frame>() = new Frame
            {
                Slope = surface.Slope,
                SurfaceY = surface.Height,
                Sea = seaEye && probes > 0 ? 1u : 0u,
                ShallowColor = shallow,
                Visibility = MathF.Max(visibility, 0.1f),
                WaterColor = colour,
                Caustics = Engine.Settings.UnderwaterCaustics,
                SunDirection = sunDir,
                SunUp = MathF.Max(0f, -sunDir.Y),
                SunColor = sun != null ? new Vector3(sun.Color.R, sun.Color.G, sun.Color.B) : Vector3.Zero,
                SunIntensity = sun?.Intensity ?? 0f,
                DepthSrv = depth.BindlessIndex,
                NormalsSrv = normals.BindlessIndex,
                ProbeCount = (uint)probes,
                OceanData = ocean?.SurfDataSrv ?? 0u,
                LinearDepthSrv = linearDepth.BindlessIndex,
                Shafts = Engine.Settings.UnderwaterShafts,
                LightSrv = 0,
                LightTexel = WaterCaustics.Texel,
                SunShear = WaterCaustics.SunShear(toSun),
                LightPlaneY = waves.PlaneY,
                LightSpan = WaterCaustics.Span,
                LightMips = WaterCaustics.Mips,
                Motes = Engine.Settings.UnderwaterMotes,
            };
            if (CameraUnder) FrameSrv = _frames[slot].SrvIndex;

            list.SetDescriptorHeaps(1, new[] { Engine.Device.SrvHeap });
            list.SetComputeRootSignature(Engine.Device.GlobalRootSignature);
            bindSceneConstants(list);
            _shader.SetPushConstant("Frame", _frames[slot].SrvIndex);
            _shader.SetPushConstant("Places", _places[slot].SrvIndex);
            _shader.SetPushConstant("ProbeUAV", _probe.UavIndex);
            _shader.SetPushConstant("CompositeUAV", composite.UavIndex);

            PixMarker.Begin(list, "Underwater");
            if (hasWaves)
            {
                _caustics ??= new WaterCaustics();
                _caustics.Execute(list, waves, eye, waves.PlaneY - eye.Y, toSun, shadowMap);
                var frame = _frames[slot].WritePtr<Frame>();
                frame->LightSrv = _caustics.Srv;
                frame->LightOrigin = _caustics.Origin;
            }
            if (probes > 0)
                DispatchProbe(list, probes);
            if (near)
            {
                _probe.Transition(list, ResourceStates.UnorderedAccess);
                list.ResourceBarrierTransition(depth.Native, ResourceStates.DepthWrite, depthRead);
                list.ResourceBarrierTransition(composite.Native, ResourceStates.RenderTarget, ResourceStates.UnorderedAccess);
                var desc = composite.Native.Description;
                // The shafts at half the resolution first, while the light under the waves is there to march through
                _shader.SetPushConstant("Shafts", 0u);
                if (hasWaves && Engine.Settings.UnderwaterShafts > 0f)
                {
                    int hw = ((int)desc.Width + 1) / 2, hh = ((int)desc.Height + 1) / 2;
                    if (_shafts == null || _shafts.Native.Description.Width != (ulong)hw || _shafts.Native.Description.Height != (uint)hh)
                    {
                        if (_shafts != null) Engine.Device.DeferDispose(new DeferredTexture(_shafts));
                        _shafts = new RenderTexture2D(Engine.Device, hw, hh, Vortice.DXGI.Format.R16G16B16A16_Float, randomWrite: true, renderTarget: false);
                        _shaftsState = ResourceStates.Common;
                    }
                    list.ResourceBarrierTransition(_shafts.Native, _shaftsState, ResourceStates.UnorderedAccess);
                    _shader.SetPushConstant("ShaftsUAV", _shafts.UavIndex);
                    _shader.Dispatch(_kShafts, list, (uint)(hw + 7) / 8, (uint)(hh + 7) / 8);
                    list.ResourceBarrierTransition(_shafts.Native, ResourceStates.UnorderedAccess, ResourceStates.NonPixelShaderResource);
                    _shaftsState = ResourceStates.NonPixelShaderResource;
                    _shader.SetPushConstant("Shafts", _shafts.BindlessIndex);
                }
                _shader.Dispatch(_kWater, list, (uint)(desc.Width + 7) / 8, (uint)(desc.Height + 7) / 8);
                // The specks floating in the water, over what the pass just made (one thread a cell of the grid round the camera)
                if (CameraUnder && Engine.Settings.UnderwaterMotes > 0f)
                {
                    int w = (int)desc.Width, h = (int)desc.Height;
                    if (_moteMask == null || _moteMask.Native.Description.Width != (ulong)w || _moteMask.Native.Description.Height != (uint)h)
                    {
                        if (_moteMask != null) Engine.Device.DeferDispose(new DeferredTexture(_moteMask));
                        _moteMask = new RenderTexture2D(Engine.Device, w, h, Vortice.DXGI.Format.R8_UNorm, randomWrite: true, renderTarget: false);
                        _moteMaskState = ResourceStates.Common;
                    }
                    list.ResourceBarrierTransition(_moteMask.Native, _moteMaskState, ResourceStates.UnorderedAccess);
                    _shader.SetPushConstant("MoteMaskUAV", _moteMask.UavIndex);
                    _shader.Dispatch(_kMoteClear, list, (uint)(w + 7) / 8, (uint)(h + 7) / 8);
                    list.ResourceBarrier(new ResourceBarrier(new ResourceUnorderedAccessViewBarrier(composite.Native)));
                    list.ResourceBarrier(new ResourceBarrier(new ResourceUnorderedAccessViewBarrier(_moteMask.Native)));
                    _shader.Dispatch(_kMotes, list, MoteCells * MoteCells * MoteCells / 64);
                    list.ResourceBarrierTransition(_moteMask.Native, ResourceStates.UnorderedAccess, ResourceStates.NonPixelShaderResource);
                    _moteMaskState = ResourceStates.NonPixelShaderResource;
                    MoteMaskSrv = _moteMask.BindlessIndex;
                }
                list.ResourceBarrierTransition(composite.Native, ResourceStates.UnorderedAccess, ResourceStates.RenderTarget);
                list.ResourceBarrierTransition(depth.Native, depthRead, ResourceStates.DepthWrite);
            }
            if (probes > 0)
                CopyAnswers(list, slot, probes);
            PixMarker.End(list);
            return near;
        }

        // ── The sea's probe (CSProbe): the sea's height and slope at the places asked for, from the ocean's own displacement.
        // One way of measuring for the client's pass above, which puts the camera's place first, and for a dedicated server's
        // compute frame below, which has no camera: so both float the ships on the same sea ──

        // What came back from this slot's last use, handed to Water (the swimmers', the ships', the camera's places)
        private unsafe void TakeAnswers(int slot)
        {
            int n = _askedCount[slot];
            if (n == 0) return;
            var results = _readback[slot].ReadPtr<Vector4>();
            var got = _got.AsSpan(0, n);
            for (int i = 0; i < n; i++) got[i] = results[i];
            Water.TakeMeasured(_asked[slot].AsSpan(0, n), got);
            _askedCount[slot] = 0;
        }

        // This frame's places into the slot's buffer: first (the camera's on a client), then the first watchedCount of those
        // asked for (in _watched), as many as fit; how many there are
        private unsafe int AskPlaces(int slot, Vector2? first, int watchedCount)
        {
            var places = _places[slot].WritePtr<Vector4>();
            var asked = _asked[slot];
            int probes = 0;
            if (first is { } at)
            {
                asked[probes] = at;
                places[probes++] = new Vector4(at.X, at.Y, 0f, 0f);
            }
            for (int i = 0; i < watchedCount && probes < Water.SeaProbes + 1; i++)
            {
                asked[probes] = _watched[i];
                places[probes++] = new Vector4(_watched[i].X, _watched[i].Y, 0f, 0f);
            }
            return probes;
        }

        // CSProbe over the places (the push constants Frame, Places and ProbeUAV set); the answers stay in the probe buffer
        // as unordered access, where CSUnderwater reads the camera's
        private void DispatchProbe(ID3D12GraphicsCommandList list, int probes)
        {
            _probe.Transition(list, ResourceStates.UnorderedAccess);
            _shader.Dispatch(_kProbe, list, (uint)(probes + 7) / 8);   // eight places a group (CSProbe)
            list.ResourceBarrier(new ResourceBarrier(new ResourceUnorderedAccessViewBarrier(_probe.Native)));
        }

        // The answers copied into the slot's readback, read when the slot comes round again (TakeAnswers)
        private void CopyAnswers(ID3D12GraphicsCommandList list, int slot, int probes)
        {
            _probe.Transition(list, ResourceStates.CopySource);
            list.CopyBufferRegion(_readback[slot].Native, 0, _probe.Native, 0, (ulong)(probes * 16));
            _askedCount[slot] = probes;
        }

        // ── On a dedicated server (Engine.IsClient false): no camera and no view, only the places asked for (Water.WatchSea),
        // measured in the tick's compute frame after the FFT (OceanRenderer.Update) and handed back as soon as the GPU is done
        // (ComputeFrame waits for it), so the ships read them at the next tick's update: one tick late, not FrameCount ──

        private static Underwater? _server;
        private static int _serverTick = -1;
        private Action<ID3D12GraphicsCommandList>? _measureOnServer;
        private Action? _answersOnServer;
        private int _serverSlot;

        /// <summary>
        /// A dedicated server's probe: the sea measured this tick at the places asked for, in the compute frame (once a tick,
        /// whichever ocean asks; the one simulated this tick is measured, <see cref="OceanRenderer.DrawnThisTick"/>). Main
        /// thread, after this tick's FFT was enqueued.
        /// </summary>
        internal static void MeasureOnServer()
        {
            if (Engine.IsClient || _serverTick == Engine.TickCount) return;
            _serverTick = Engine.TickCount;
            var probe = _server ??= new Underwater();
            ComputeFrame.Enqueue(probe._measureOnServer ??= probe.MeasureSea);
        }

        /// <summary>A dedicated server's probe made ahead, its kernels compiled while the scene loads (OceanRenderer.Awake).</summary>
        internal static void PrepareOnServer()
        {
            if (!Engine.IsClient) _server ??= new Underwater();
        }

        // Recorded into the compute frame (ComputeFrame.Run, main thread): the bindless heap is bound, nothing else
        private unsafe void MeasureSea(ID3D12GraphicsCommandList list)
        {
            int watchedCount = Water.TakeWatched(_watched);
            var ocean = OceanRenderer.DrawnThisTick;
            if (ocean == null || ocean.SurfDataSrv == 0 || watchedCount == 0) return;

            int slot = Engine.TickCount % FrameCount;
            int probes = AskPlaces(slot, null, watchedCount);
            // CSProbe reads only these two of the frame
            *_frames[slot].WritePtr<Frame>() = new Frame { ProbeCount = (uint)probes, OceanData = ocean.SurfDataSrv };

            list.SetComputeRootSignature(Engine.Device.GlobalRootSignature);
            _shader.SetPushConstant("Frame", _frames[slot].SrvIndex);
            _shader.SetPushConstant("Places", _places[slot].SrvIndex);
            _shader.SetPushConstant("ProbeUAV", _probe.UavIndex);
            PixMarker.Begin(list, "Sea probe");
            DispatchProbe(list, probes);
            CopyAnswers(list, slot, probes);
            PixMarker.End(list);

            StampOnServer(list, end: true);

            _serverSlot = slot;
            _serverRecorded = System.Diagnostics.Stopwatch.GetTimestamp();
            ComputeFrame.AfterCompletion(_answersOnServer ??= () =>
            {
                TakeAnswers(_serverSlot);
                Water.TraceServer(System.Diagnostics.Stopwatch.GetElapsedTime(_serverRecorded).TotalMilliseconds, SeaGpuMs());
            });
        }

        private long _serverRecorded;

        // The sea's GPU time on a server while it is traced (Water.Tracing): a timestamp before the FFT
        // (OceanRenderer.Simulate) and one after the probe, resolved into a readback read once the frame is done. The
        // compute frame's wall time also holds the submit and whatever else the GPU was doing (an editor on the same card)
        private static ID3D12QueryHeap? _seaTimer;
        private static GraphicsBuffer? _seaTimes;
        private static double _timerTicksPerMs;
        private static bool _seaStamped;

        /// <summary>A timestamp of the sea's work on a server, while it is traced: before the FFT, and after the probe (<paramref name="end"/>).</summary>
        internal static void StampOnServer(ID3D12GraphicsCommandList list, bool end)
        {
            if (Engine.IsClient || !Water.Tracing) return;
            if (_seaTimer == null)
            {
                _seaTimer = Engine.Device.NativeDevice.CreateQueryHeap<ID3D12QueryHeap>(new QueryHeapDescription(QueryHeapType.Timestamp, 2));
                _seaTimes = GraphicsBuffer.CreateReadback<ulong>(2);
                Engine.Device.CommandQueue.GetTimestampFrequency(out ulong frequency).CheckError();
                _timerTicksPerMs = frequency / 1000.0;
            }
            list.EndQuery(_seaTimer, QueryType.Timestamp, end ? 1u : 0u);
            if (!end) return;
            list.ResolveQueryData(_seaTimer, QueryType.Timestamp, 0, 2, _seaTimes!.Native, 0);
            _seaStamped = true;
        }

        // The last frame's FFT-to-probe GPU time (ms); -1 when it was not stamped
        private static unsafe double SeaGpuMs()
        {
            if (!_seaStamped || _seaTimes == null) return -1;
            _seaStamped = false;
            var t = _seaTimes.ReadPtr<ulong>();
            return t[1] > t[0] ? (t[1] - t[0]) / _timerTicksPerMs : -1;
        }

        // RenderTexture2D.Dispose hides Texture.Dispose: wrapped, DeferDispose releases its descriptors too
        private sealed class DeferredTexture(RenderTexture2D texture) : IDisposable
        {
            public void Dispose() => texture.Dispose();
        }

        public void Dispose()
        {
            foreach (var f in _frames) f?.Dispose();
            foreach (var p in _places) p?.Dispose();
            foreach (var r in _readback) r?.Dispose();
            _probe.Dispose();
            _caustics?.Dispose();
            _moteMask?.Dispose();
            _shafts?.Dispose();
            _shader.Dispose();
        }
    }
}
