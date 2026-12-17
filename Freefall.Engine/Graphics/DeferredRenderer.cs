using System;
using System.Collections.Generic;
using System.IO;
using System.Numerics;
using System.Runtime.InteropServices;
using Freefall.Base;
using Freefall.Components;
using Vortice.Direct3D12;
using Vortice.DXGI;
using Vortice.Mathematics;

namespace Freefall.Graphics
{
    public class DeferredRenderer : RenderPipeline
    {
        private const int FrameCount = 3;
        
        /// <summary>
        /// The renderer drawing now, inside its <see cref="Render"/>; between frames the first one made: the window's in a
        /// game, the scene viewport's in the editor (whose window view has none), null before it exists.
        /// </summary>
        public static DeferredRenderer Current { get; private set; } = null!;

        public RenderTexture2D Albedo;
        public RenderTexture2D Normals;
        public RenderTexture2D Data;
        public RenderTexture2D DepthGBuffer;  // Linear view-space depth (R32_Float), cleared to 0
        public RenderTexture2D EntityIdBuffer; // Per-pixel entity ID (R32_UInt) for mouse picking
        public RenderTexture2D HeightBuffer;   // Per-pixel displacement vectors for SSDM (RG16_Float)

        /// <summary>
        /// Motion vectors (RG16F, render size): last frame's UV minus this frame's for the surface each pixel shows,
        /// with neither frame's jitter (motion_cs.hlsl). The G-buffer's seventh target, cleared to "unwritten": effects
        /// with MotionVectors=true write their surface's own motion, and <see cref="CameraMotion"/> gives every other
        /// pixel the camera's after the forward pass. Read by the upscaler; in NonPixelShaderResource from then on.
        /// </summary>
        public RenderTexture2D Motion = null!;
        private ResourceStates _motionState = ResourceStates.Common;
        private ComputeShader _motionCS = null!;
        private int _kCameraMotion, _kMotionView;

        // What the cleared motion target holds (motion_cs.hlsl MOTION_UNWRITTEN)
        private static readonly Color4 MotionUnwritten = new(32768f, 32768f, 0f, 0f);

        // Last frame's camera for the motion vectors: its view-projection without translation or jitter, and where it was
        private Matrix4x4 _prevMotionVP;
        private Vector3 _prevMotionCameraPos;
        private bool _motionHistory;
        private Camera? _motionCamera;

        /// <summary>
        /// This frame's sub-pixel offset of the camera in render pixels (x right, y down, each within ±0.5), or zero
        /// while no temporal upscaler wants one (<see cref="EngineSettings.CameraJitter"/> for now). The projection is
        /// moved by it (Camera.Jitter); the motion vectors leave it out.
        /// </summary>
        public Vector2 JitterPixels { get; private set; }

        /// <summary>How many different jitter offsets go round before the sequence repeats (8 × the upscale ratio², as FSR asks).</summary>
        public int JitterPhases { get; private set; } = 1;
        private int _jitterIndex;

        // This frame's view-projection without translation, jittered as drawn, inverted (SceneConstants.CameraInverse)
        private Matrix4x4 _cameraInverse;

        /// <summary>
        /// This frame's jitter (Halton 2, 3 over <see cref="JitterPhases"/>) set on the camera, or none. In render pixels:
        /// the projection moves by 2 × pixels / render size in NDC, y flipped.
        /// </summary>
        private void UpdateJitter(Camera camera)
        {
            if (!TemporalUpscaling && !Engine.Settings.CameraJitter)
            {
                JitterPixels = Vector2.Zero;
                JitterPhases = 1;
                camera.Jitter = Vector2.Zero;
                return;
            }
            float ratio = (float)DisplayWidth / RenderWidth;
            // The upscaler's own count (the same Halton sequence, so its offsets are these)
            JitterPhases = TemporalUpscaling ? _upscaler!.JitterPhaseCount(RenderWidth, DisplayWidth)
                                             : Math.Max(8, (int)MathF.Ceiling(8f * ratio * ratio));
            int i = (_jitterIndex++ % JitterPhases) + 1;
            JitterPixels = new Vector2(Halton(i, 2) - 0.5f, Halton(i, 3) - 0.5f);
            camera.Jitter = new Vector2(2f * JitterPixels.X / RenderWidth, -2f * JitterPixels.Y / RenderHeight);
        }

        private static float Halton(int index, int radix)
        {
            float result = 0f, f = 1f;
            while (index > 0)
            {
                f /= radix;
                result += f * (index % radix);
                index /= radix;
            }
            return result;
        }

        /// <summary>
        /// The camera's motion for every pixel no effect wrote its own into (motion_cs.hlsl CSCameraMotion), after the
        /// forward pass: the depth's point through this frame's jittered camera, projected by last frame's camera and
        /// this frame's without jitter. The hardware depth is in ShaderRead; Motion is left in NonPixelShaderResource.
        /// </summary>
        /// <summary>
        /// This frame's camera for the motion vectors (its view-projection without translation or jitter) beside last
        /// frame's, before anything draws: the G-buffer effects with MotionVectors=true read both (SceneConstants
        /// MotionVP, PrevMotionVP, PrevCamPos), and so does <see cref="CameraMotion"/>. A new camera (a switch, the
        /// first frame) has no last frame: this frame stands for it.
        /// </summary>
        private void BeginMotion(Camera camera)
        {
            var rotation = Matrix4x4.CreateLookAtLeftHanded(Vector3.Zero, camera.Forward, camera.Up);
            _motionVP = rotation * camera.UnjitteredProjection;
            _motionCameraPos = camera.Position;
            // The wind as the effects get it this frame (Camera.SetShaderParams), for next frame's PrevWind*
            _motionWind = new WindState(Wind.LocalDirection, Wind.LocalStrength, Wind.Phase, Wind.Offset);
            // A cut: no last frame for this camera, or it jumped (a teleport, the editor's camera framing a selection).
            // The temporal upscaler starts its history over then.
            bool cut = !_motionHistory || !ReferenceEquals(_motionCamera, camera)
                       || Vector3.DistanceSquared(_motionCameraPos, _prevMotionCameraPos) > CameraCutDistance * CameraCutDistance;
            _upscalerReset |= cut;
            if (!_motionHistory || !ReferenceEquals(_motionCamera, camera))
            {
                _prevMotionVP = _motionVP;
                _prevMotionCameraPos = _motionCameraPos;
                _prevMotionWind = _motionWind;
            }
        }

        private Matrix4x4 _motionVP;
        private Vector3 _motionCameraPos;

        // Metres the camera may move in a frame before it counts as a cut (a gallop is ~0.3 m a frame at 60 fps)
        private const float CameraCutDistance = 25f;

        /// <summary>
        /// The temporal upscaler (FSR, DLSS) in the plain upscale's place: the composite, depth and motion (render size) into Upscaled (display size,
        /// left in NonPixelShaderResource for the bloom and the finalize pass). The SDK records its own heaps and root
        /// signature, so the engine's are set again after it. False if the dispatch failed (the plain upscale then).
        /// </summary>
        private bool TemporalUpscale(Camera camera, ID3D12GraphicsCommandList list)
        {
            var target = Upscaled!;
            Transition(list, target.Native, _upscaledState, ResourceStates.UnorderedAccess);
            _upscaledState = ResourceStates.UnorderedAccess;

            // The exposure FSR tonemaps with: 1, the colour being pre-exposed. A 1x1 target cleared once (a texture
            // uploaded on the copy queue would sit in Common, not the state FSR is told)
            if (_upscaleExposure == null)
            {
                _upscaleExposure = new RenderTexture2D(Engine.Device, 1, 1, Format.R32_Float);
                list.ResourceBarrierTransition(_upscaleExposure.Native, ResourceStates.Common, ResourceStates.RenderTarget);
                list.ClearRenderTargetView(_upscaleExposure.RtvHandle, new Color4(1f, 0f, 0f, 0f));
                list.ResourceBarrierTransition(_upscaleExposure.Native, ResourceStates.RenderTarget, ResourceStates.NonPixelShaderResource);
            }

            // Particles, trails and vfx write no motion vectors: where they are, and where the history still holds them,
            // it is told to count for less
            var reactive = Engine.Settings.UpscaleReactiveMask
                ? _oit.ComposeReactive(list, Motion, _upscalerReset, _underwater?.MoteMaskSrv ?? 0u)?.Native : null;
            bool done = _upscaler!.Dispatch(list, Composite.Native, Depth.Native, Motion.Native, _upscaleExposure.Native, reactive, target.Native,
                RenderWidth, RenderHeight, DisplayWidth, DisplayHeight, JitterPixels, _upscalerReset,
                camera.NearPlane, camera.FarPlane, camera.FieldOfView * (MathF.PI / 180f),
                MathF.Max(Time.RealDelta, 1e-4f) * 1000f, Engine.Settings.UpscaleSharpness);
            _upscalerReset = false;

            list.SetDescriptorHeaps(1, new[] { Engine.Device.SrvHeap });
            list.SetComputeRootSignature(Engine.Device.GlobalRootSignature);
            list.SetGraphicsRootSignature(Engine.Device.GlobalRootSignature);
            if (!done) return false;
            Transition(list, target.Native, ResourceStates.UnorderedAccess, ResourceStates.NonPixelShaderResource);
            _upscaledState = ResourceStates.NonPixelShaderResource;
            return true;
        }

        // The wind of a frame as the shaders' WindFrame has it (common.fx WindNow / WindBefore)
        private readonly record struct WindState(Vector3 Direction, float Strength, float Phase, Vector2 Offset);
        private WindState _motionWind, _prevMotionWind;

        private void CameraMotion(Camera camera, ID3D12GraphicsCommandList list)
        {
            var currentVP = _motionVP;
            var position = _motionCameraPos;

            list.SetDescriptorHeaps(1, new[] { Engine.Device.SrvHeap });
            list.SetComputeRootSignature(Engine.Device.GlobalRootSignature);
            Transition(list, Motion.Native, _motionState, ResourceStates.UnorderedAccess);
            _motionCS.SetPushConstant(_kCameraMotion, "Depth", Depth.BindlessIndex);
            _motionCS.SetPushConstant(_kCameraMotion, "MotionUAV", Motion.UavIndex);
            _motionCS.SetPushConstant(_kCameraMotion, "RenderWidth", (uint)RenderWidth);
            _motionCS.SetPushConstant(_kCameraMotion, "RenderHeight", (uint)RenderHeight);
            _motionCS.SetParam("JitteredInverse", _cameraInverse);
            _motionCS.SetParam("CurrentVP", currentVP);
            _motionCS.SetParam("PreviousVP", _prevMotionVP);
            _motionCS.SetParam("CameraMove", position - _prevMotionCameraPos);
            _motionCS.SetParam("MotionViewPixels", 16f);
            _motionCS.Dispatch(_kCameraMotion, list, ((uint)RenderWidth + 7) / 8, ((uint)RenderHeight + 7) / 8);
            list.ResourceBarrier(new ResourceBarrier(new ResourceUnorderedAccessViewBarrier(Motion.Native)));
            Transition(list, Motion.Native, ResourceStates.UnorderedAccess, ResourceStates.NonPixelShaderResource);
            _motionState = ResourceStates.NonPixelShaderResource;

            // Where the picture is bent, its motion is that of what it shows there
            if (TemporalUpscaling || Engine.Settings.DebugVisualizationMode == DebugVizMode.Motion)
                _distortion.BendMotion(list, camera, Motion, CompositeSnapshot!, Depth, _upscalerReset);

            _prevMotionVP = currentVP;
            _prevMotionCameraPos = position;
            _prevMotionWind = _motionWind;
            _motionHistory = true;
            _motionCamera = camera;
        }

        /// <summary>DebugVizMode.Motion: the motion field painted over the tonemapped picture (LdrOutput in PixelShaderResource, before SMAA).</summary>
        private void MotionView(ID3D12GraphicsCommandList list)
        {
            list.SetDescriptorHeaps(1, new[] { Engine.Device.SrvHeap });
            list.SetComputeRootSignature(Engine.Device.GlobalRootSignature);
            Transition(list, LdrOutput.Native, ResourceStates.PixelShaderResource, ResourceStates.UnorderedAccess);
            _motionCS.SetPushConstant(_kMotionView, "MotionSrv", Motion.BindlessIndex);
            _motionCS.SetPushConstant(_kMotionView, "OutputUAV", LdrOutput.UavIndex);
            _motionCS.SetPushConstant(_kMotionView, "RenderWidth", (uint)RenderWidth);
            _motionCS.SetPushConstant(_kMotionView, "RenderHeight", (uint)RenderHeight);
            _motionCS.SetPushConstant(_kMotionView, "DisplayWidth", (uint)DisplayWidth);
            _motionCS.SetPushConstant(_kMotionView, "DisplayHeight", (uint)DisplayHeight);
            _motionCS.Dispatch(_kMotionView, list, ((uint)DisplayWidth + 7) / 8, ((uint)DisplayHeight + 7) / 8);
            list.ResourceBarrier(new ResourceBarrier(new ResourceUnorderedAccessViewBarrier(LdrOutput.Native)));
            Transition(list, LdrOutput.Native, ResourceStates.UnorderedAccess, ResourceStates.PixelShaderResource);
        }
        public DepthTexture2D Depth;
        
        public RenderTexture2D LightBuffer = null!;
        /// <summary>How much of the sky each opaque pixel sees past the terrain and the meshes (sky_visibility_cs.hlsl),
        /// R8G8 (green: the sky toward the directional light past the meshes); read by the directional light.</summary>
        public RenderTexture2D SkyVisibilityTex = null!;
        /// <summary>Its bindless SRV this frame, 0 when not drawn (the directional light then looks it up itself).</summary>
        public uint SkyVisibilitySrv { get; private set; }
        private ResourceStates _skyVisState = ResourceStates.Common;
        private ComputeShader _skyVisCS = null!;
        private int _kSkyVis;
        public RenderTexture2D Composite = null!;     // HDR intermediate (R16G16B16A16_Float), the render size
        public RenderTexture2D LdrOutput = null!;     // Final tonemapped output (R8G8B8A8_UNorm), the display size
        public RenderTexture2D? CompositeSnapshot;

        // What bends the picture behind it, at the end of the forward pass
        private readonly ScreenDistortion _distortion = new();
        private readonly MotionBlur _motionBlur = new();
        private readonly ScreenLens _screenLens = new();

        /// <summary>
        /// The view's size: the picture from the upscale on (bloom, tonemapper, SMAA, blit). Picks are asked and
        /// answered in it (<see cref="RequestPick"/>).
        /// </summary>
        public int DisplayWidth { get; private set; } = 1;
        public int DisplayHeight { get; private set; } = 1;

        /// <summary>
        /// The size the scene is drawn at (<see cref="EngineSettings.RenderScale"/> of the display size): every target
        /// up to <see cref="Composite"/>, and everything sized from them (fog, clouds, light clusters, GTAO, Hi-Z).
        /// </summary>
        /// <summary>
        /// The decal pass (and the weather's wet surfaces and snow, drawn by it) on the G-buffer. Off for the world map's
        /// bake: its orthographic camera has no linear depth in the G-buffer to place decals by.
        /// </summary>
        public bool DrawDecals = true;

        /// <summary>
        /// Every frame copies its G-buffer for the CPU (<see cref="ReadBackGBuffer"/>) as the opaque pass and the decals left
        /// it: before the sky pass and the forward pass, so the depth is the ground's and not the water's over it. For the
        /// world map's bake.
        /// </summary>
        public bool CaptureGBuffer;

        // The capture's readback buffers (albedo, normals, depth), kept while the size holds; the frame drawn last wrote them
        private ID3D12Resource?[]? _capture;
        private readonly uint[] _capturePitch = new uint[3];
        private int _captureWidth, _captureHeight;
        private bool _captured;
        private static readonly int[] CaptureBytes = { 8, 8, 4 };

        private void RecordGBufferCapture(ID3D12GraphicsCommandList list)
        {
            int w = RenderWidth, h = RenderHeight;
            var native = Engine.Device.NativeDevice;
            if (_capture == null || _captureWidth != w || _captureHeight != h)
            {
                // A size change happens at a resize point, with the GPU idle (RenderView.ProcessPendingResize)
                DisposeCapture();
                _capture = new ID3D12Resource[3];
                for (int i = 0; i < 3; i++)
                {
                    _capturePitch[i] = (uint)((w * CaptureBytes[i] + 255) & ~255);
                    _capture[i] = native.CreateCommittedResource(new HeapProperties(HeapType.Readback), HeapFlags.None,
                        ResourceDescription.Buffer((ulong)_capturePitch[i] * (uint)h), ResourceStates.CopyDest);
                }
                _captureWidth = w;
                _captureHeight = h;
            }

            // Albedo and normals are still render targets here, the depth still written to
            var sources = new (ID3D12Resource Resource, ResourceStates State)[]
            {
                (Albedo.Native, ResourceStates.RenderTarget), (Normals.Native, ResourceStates.RenderTarget), (Depth.Native, ResourceStates.DepthWrite),
            };
            for (int i = 0; i < 3; i++)
            {
                var (resource, state) = sources[i];
                Transition(list, resource, state, ResourceStates.CopySource);
                var footprint = new PlacedSubresourceFootPrint
                {
                    Offset = 0,
                    Footprint = new SubresourceFootPrint(resource.Description.Format, (uint)w, (uint)h, 1, _capturePitch[i]),
                };
                list.CopyTextureRegion(new TextureCopyLocation(_capture[i]!, footprint), 0, 0, 0, new TextureCopyLocation(resource, 0), null);
                Transition(list, resource, ResourceStates.CopySource, state);
            }
            _captured = true;
        }

        private void DisposeCapture()
        {
            if (_capture != null)
                foreach (var buffer in _capture) buffer?.Dispose();
            _capture = null;
            _captured = false;
        }

        /// <summary>
        /// The G-buffer the last frame copied while <see cref="CaptureGBuffer"/> was on, row by row without padding: the
        /// albedo (RGBA16F, 8 bytes a pixel), the normals (RGBA16 SNORM, world space) and the hardware depth (32-bit float,
        /// reverse-Z). Main thread, between frames (after the frame was submitted): waits for the GPU to finish it.
        /// </summary>
        public (byte[] Albedo, byte[] Normals, byte[] Depth) ReadBackGBuffer()
        {
            if (!_captured || _capture == null) throw new InvalidOperationException("No frame has copied its G-buffer: turn CaptureGBuffer on and draw one");
            var result = new byte[3][];
            for (int i = 0; i < 3; i++) result[i] = new byte[_captureWidth * CaptureBytes[i] * _captureHeight];
            ReadBackGBuffer(result[0], result[1], result[2]);
            return (result[0], result[1], result[2]);
        }

        /// <summary>
        /// <see cref="ReadBackGBuffer()"/> into the caller's arrays, which must hold the whole render size (8, 8 and 4 bytes a
        /// pixel): the bake reads a 2048² G-buffer every frame while a chunk settles, 80 MB of new arrays a look otherwise.
        /// </summary>
        public void ReadBackGBuffer(byte[] albedo, byte[] normals, byte[] depth)
        {
            if (!_captured || _capture == null) throw new InvalidOperationException("No frame has copied its G-buffer: turn CaptureGBuffer on and draw one");
            RenderView.Primary?.WaitForGpu();
            int w = _captureWidth, h = _captureHeight;
            var result = new[] { albedo, normals, depth };
            for (int i = 0; i < 3; i++)
            {
                int rowBytes = w * CaptureBytes[i];
                var data = result[i];
                if (data.Length < rowBytes * h) throw new ArgumentException($"G-buffer readback needs {rowBytes * h} bytes, got {data.Length}");
                unsafe
                {
                    void* mapped;
                    _capture[i]!.Map(0, &mapped);
                    for (int y = 0; y < h; y++)
                        System.Runtime.InteropServices.Marshal.Copy((IntPtr)((byte*)mapped + (long)y * _capturePitch[i]), data, y * rowBytes, rowBytes);
                    _capture[i]!.Unmap(0);
                }
            }
        }

        public int RenderWidth { get; private set; } = 1;
        public int RenderHeight { get; private set; } = 1;

        /// <summary>True while the scene is drawn smaller than the view and scaled up to it.</summary>
        public bool Upscales => RenderWidth != DisplayWidth || RenderHeight != DisplayHeight;

        /// <summary>
        /// The composite scaled up to the display size (R16G16B16A16_Float, pre-exposed HDR), which the bloom and the
        /// finalize pass read in its place; null while the scene is drawn at the display size.
        /// </summary>
        public RenderTexture2D? Upscaled;
        private ResourceStates _upscaledState = ResourceStates.Common;
        private ComputeShader _upscaleCS = null!;
        private int _kUpscale;

        /// <summary>What the passes after the upscale read: the upscaled picture, or the composite when there is none.</summary>
        private RenderTexture2D PostSource => Upscaled ?? Composite;
        public DepthTextureArray2D ShadowTextureArray = null!;

        /// <summary>
        /// Bindless index of the shadow cascades rendered this frame, or 0 when none were (shadows switched off
        /// in the settings, or no light queued its cascades). Shaders skip shadowing for 0, so pass this rather
        /// than ShadowTextureArray.BindlessIndex, which would show the last cascades ever rendered.
        /// </summary>
        public uint ShadowMapIndex => _shadowsRendered ? ShadowTextureArray.BindlessIndex : 0u;
        private bool _shadowsRendered;

        // The shadow array is created once in DepthWrite and survives resizes, so its state is tracked here and
        // not through _isFirstFrame (which a resize resets)
        private ResourceStates _shadowMapState = ResourceStates.DepthWrite;

        /// <summary>Hi-Z depth pyramid, matched to this pipeline's depth buffer dimensions.</summary>
        public HiZPyramid? HiZPyramid { get; private set; }

        /// <summary>Shadow Hi-Z pyramid for occlusion culling shadow casters.</summary>
        public ShadowHiZPyramid? ShadowHiZPyramid { get; private set; }

        /// <summary>Screen-space shadow pass (Bend Studio technique).</summary>
        public ScreenSpaceShadows? ScreenSpaceShadows { get; private set; }

        /// <summary>The near fog volume (god rays): the air near the camera lit with the sun's shadows.</summary>
        public VolumetricFog? VolumetricFog { get; private set; }
        private uint _fogVolumeIdx;             // this frame's SceneConstants.FogVolumeIdx (0 = off)
        // Which visible point lights reach a place off the surfaces (the air, particles): SceneConstants.LightClustersIdx
        private readonly LightClusters _lightClusters = new();
        // Decals and the weather on the G-buffer, right after the opaque pass (1b)
        private readonly DecalPass _decals = new();
        private readonly MeshBlendPass _meshBlend = new();
        // Screen-space reflections, after the lighting, before the composition (made on first use)
        private ScreenSpaceReflections? _ssr;
        /// <summary>The water's screen-space reflections' pyramids (nearest depth, the scene's colour), made before the
        /// forward pass on frames a WaterBody draws; null until then. WaterBody hands their SRVs to water.fx.</summary>
        public WaterReflections? WaterReflections { get; private set; }
        private PrecipitationLayers? _precipitation;
        // Glass, particles, trails and vfx without order, after the Forward pass's water (EngineSettings.Transparency)
        private readonly OrderIndependentTransparency _oit = new();

        // The camera in the water (Underwater.cs): made with the first frame that draws
        private Underwater? _underwater;
        private uint _ssrSrv;
        // This view's aerial perspective volume (the far haze), sized to its target: SceneConstants.AerialPerspectiveIdx
        private readonly AerialPerspectiveVolume _aerialPerspective = new();
        // This view's volumetric clouds (half size): SceneConstants.CloudTargetIdx
        private readonly CloudView _cloudView = new();
        private uint _cloudTargetIdx;
        private Matrix4x4 _relativeVP;          // this frame's view-projection without translation

        // Screen-space shadows of the highest ranked point lights (TracePointLightScreenShadows): a mask each, and
        // the registry slot it was traced for this frame (NoScreenShadow = none), for the point light pass
        private const int MaxScreenShadowedPointLights = 4;
        private const uint NoScreenShadow = uint.MaxValue;
        private readonly ScreenSpaceShadows?[] _pointScreenShadows = new ScreenSpaceShadows?[MaxScreenShadowedPointLights];
        private readonly uint[] _pointScreenShadowSlots = { NoScreenShadow, NoScreenShadow, NoScreenShadow, NoScreenShadow };
        private readonly uint[] _topPickSlots = new uint[MaxScreenShadowedPointLights];

        /// <summary>Ground truth ambient occlusion (spatial-only GTAO).</summary>
        public GTAO? Gtao { get; private set; }

        /// <summary>Screen-space displacement mapping (wavefront cooperative march).</summary>
        public ScreenSpaceDisplacement? ScreenSpaceDisplacement { get; private set; }

        /// <summary>SMAA 1x anti-aliasing (Jimenez et al. 2012).</summary>
        public SMAA? Smaa { get; private set; }

        /// <summary>Sparse 3D Radiance Cascades (world-space GI, experimental). Null while
        /// EngineSettings.EnableRadianceCascades is off: they took ~200 MiB a renderer, allocated whether on or not.</summary>
        public RadianceCascades? RadianceCascades { get; private set; }

        // Radiance cascades exist only while the setting is on: made when it turns on (at the light buffer's size, as
        // Initialize made them), let go when it turns off, their buffers disposed once the frames in flight are done
        private void SyncRadianceCascades()
        {
            bool on = Engine.Settings.EnableRadianceCascades;
            if (on && RadianceCascades == null && LightBuffer?.Native is { } light)
            {
                var desc = light.Description;
                RadianceCascades = new RadianceCascades();
                RadianceCascades.Initialize((int)desc.Width, (int)desc.Height);
            }
            else if (!on && RadianceCascades != null)
            {
                Engine.Device.DeferDispose(RadianceCascades);
                RadianceCascades = null;
            }
        }

        /// <summary>HDR Bloom (COD-style dual-filter pyramid).</summary>
        public BloomPyramid? BloomPyramid { get; private set; }

        private Material matClear = null!;
        private Material matDirectionalLight = null!;
        /// <summary>Directional light material — used by RC to borrow SceneConstants binding.</summary>
        internal Material DirectionalLightMaterial => matDirectionalLight;
        private ComputeShader _compositionCS = null!;
        private int _kCompose;
        public ComputeShader DirectionalLightCS { get; private set; } = null!;
        private int _kDirectionalLight;
        
        // Point lights: the GPU culls the light registry (PointLightBuffer) into this renderer's visible list after
        // the opaque pass; the shadow selection and the tiled lighting (light_point_cs.hlsl) read it
        private ComputeShader _pointLightCS = null!;
        private int _kPointLight;
        private ComputeShader _lightCullCS = null!;   // point_light_cull.hlsl
        private int _kCountLights, _kCullLights;
        private GraphicsBuffer? _visibleLights;       // UAV: RWStructuredBuffer<PointLightData>[MaxVisible]
        private GraphicsBuffer? _visibleLightCount;   // UAV: [0] lights in the list, [1] lights in view (RWByteAddressBuffer)
        private GraphicsBuffer? _lightImportance;     // UAV: lights in view per importance band (which make the list)
        private GraphicsBuffer[]? _lightFrameParams;  // per-frame upload: PointLightFrame (camera, budget, fade)
        private uint _lightFrame;                     // this renderer's frames, for the shadow selection's state
        private bool _pointLightsCulled;

        /// <summary>Point light shadows: the local shadow atlas and the lights picked for it each frame.</summary>
        public LocalShadows? LocalShadows { get; private set; }

        /// <summary>Sun shadow receivers: this frame's visible surfaces per cascade tile, tested by the cascade culling.</summary>
        public ShadowReceivers? ShadowReceivers { get; private set; }

        /// <summary>
        /// This frame's visible point lights (RWStructuredBuffer&lt;PointLightData&gt; UAV) and their count
        /// (RWByteAddressBuffer UAV, [0]) once the light cull has run, else 0 and 0: the shadow receivers mark the sun
        /// samples the shadow selection takes around each.
        /// </summary>
        internal (uint lights, uint count) VisiblePointLights =>
            _pointLightsCulled ? (_visibleLights!.UavIndex, _visibleLightCount!.UavIndex) : (0u, 0u);

        private bool _isFirstFrame = true;
        private bool _compositeSnapshotFirstFrame = true;

        /// <summary>
        /// The targets were made since the last frame (a resize too): still in Common, not in the states the frame leaves
        /// them in. <see cref="Composite"/> is in NonPixelShaderResource from the opaque pass to composition otherwise.
        /// </summary>
        internal bool IsFirstFrame => _isFirstFrame;
        
        // Bloom compute shader and kernel indices
        private ComputeShader _bloomCS = null!;
        private int _kBloomThreshold;
        private int _kBloomDownsample;
        private int _kBloomUpsample;
        
        // Finalize compute shader (HDR → LDR: bloom + tonemap + gamma)
        private ComputeShader _finalizeCS = null!;
        private int _kFinalize;
        
        // Readback staging for picking (1x1 pixel each)
        private GraphicsBuffer? _entityIdReadback;
        private GraphicsBuffer? _depthReadback;
        private GraphicsBuffer? _normalReadback;
        private int _pickRequestX = -1;   // in the G-buffer (render size)
        private int _pickRequestY = -1;
        private int _pickDisplayX = -1;   // as asked, in the view (display size)
        private int _pickDisplayY = -1;
        private Animator? _pickSeeThrough;
        private bool _pickResultReady;
        private bool _pickCopyPending;
        
        // Saved pick coordinates for world position reconstruction
        private int _readbackPixelX;
        private int _readbackPixelY;
        
        // Cached array to avoid per-frame allocation
        private CpuDescriptorHandle[]? _cachedGBufferRtvHandles;
        
        // Frustum constant buffers (per-frame, uploaded once before batch loop)
        private GraphicsBuffer[]? _frustumConstantsBuffers;
        private bool _frustumBuffersInitialized;
        // The forward pass's (UploadForwardFrustum), apart: the opaque pass's are read by the GPU after both are written
        private GraphicsBuffer[]? _forwardFrustumBuffers;
        
        // Previous frame's ViewProjection — Hi-Z depth is 1 frame behind,
        // so occlusion must project using the VP that matches the depth data
        private System.Numerics.Matrix4x4 _previousFrameViewProjection;

        /// <summary>
        /// GPU address of this view's frustum + Hi-Z constants (GPUCuller.FrustumConstants), valid from the
        /// Opaque pass on. For compute passes that cull against the same frustum as the mesh culler.
        /// </summary>
        public ulong FrustumConstantsAddress { get; private set; }

        public DeferredRenderer()
        {
        }

        public override void Initialize(int width, int height)
        {
            // First renderer sets Current; Render() handles save/restore per viewport
            Current ??= this;

            // Create render textures first: the scene's at the render size, the picture's at the view's
            SetSizes(width, height);
            CreateRenderTextures(RenderWidth, RenderHeight);
            CreateDisplayTextures();

            // Create Materials
            matClear = new Material(new Effect("cleargbuffer"));
            matDirectionalLight = new Material(new Effect("light_directional"));

            // Compile composition compute shader
            _compositionCS = new ComputeShader("composition_cs.hlsl");
            _kCompose = _compositionCS.FindKernel("CSCompose");

            // Compile directional light compute shader
            DirectionalLightCS = new ComputeShader("light_directional_cs.hlsl");
            _kDirectionalLight = DirectionalLightCS.FindKernel("CSDirectionalLight");

            // Sky visibility of the opaque surfaces (terrain + sky captures), for the directional light and composition
            _skyVisCS = new ComputeShader("sky_visibility_cs.hlsl");
            _kSkyVis = _skyVisCS.FindKernel("CSSkyVisibility");

            // Point lights: GPU cull of the registry, then tiled lighting on the visible list
            _pointLightCS = new ComputeShader("light_point_cs.hlsl");
            _kPointLight = _pointLightCS.FindKernel("CSPointLight");
            _lightCullCS = new ComputeShader("point_light_cull.hlsl");
            _kCountLights = _lightCullCS.FindKernel("CSCountLights");
            _kCullLights = _lightCullCS.FindKernel("CSCullLights");
            _visibleLights = GraphicsBuffer.CreateStructured<PointLightBuffer.VisibleLight>(PointLightBuffer.MaxVisible, uav: true);
            _visibleLightCount = GraphicsBuffer.CreateRaw(2, uav: true, clearable: true);
            _lightImportance = GraphicsBuffer.CreateStructured<uint>(64, uav: true);
            _lightFrameParams = new GraphicsBuffer[FrameCount];
            for (int i = 0; i < FrameCount; i++)
                _lightFrameParams[i] = GraphicsBuffer.CreateUpload<PointLightBuffer.FrameParams>(1, mapped: true);

            // Shadow Map Array (Cascades)
            ShadowTextureArray = new DepthTextureArray2D(2048, 2048, DirectionalLight.MaxCascades);

            // Point light shadows (own atlas, independent of the cascades)
            LocalShadows = new LocalShadows();

            // Where visible surfaces sample the cascades, for the cascade culling (DirectionalLight.DrawShadows)
            ShadowReceivers = new ShadowReceivers();

            // Hi-Z pyramid (matched to depth buffer size)
            HiZPyramid = new HiZPyramid();
            HiZPyramid.Create(Engine.Device, RenderWidth, RenderHeight);
            
            // Shadow Hi-Z pyramid (matched to shadow map size)
            ShadowHiZPyramid = new ShadowHiZPyramid();
            ShadowHiZPyramid.Create(Engine.Device, 2048, 2048, DirectionalLight.MaxCascades);
            
            // Screen-space shadows
            ScreenSpaceShadows = new ScreenSpaceShadows();

            // Near fog volume
            VolumetricFog = new VolumetricFog();

            // Ambient occlusion
            Gtao = new GTAO();

            // Screen-space displacement
            ScreenSpaceDisplacement = new ScreenSpaceDisplacement();

            // Radiance Cascades GI: made only while EngineSettings.EnableRadianceCascades is on (SyncRadianceCascades)

            // SMAA anti-aliasing
            Smaa = new SMAA();

            // Bloom pyramid, from the picture at the display size
            BloomPyramid = new BloomPyramid();
            BloomPyramid.Create(Engine.Device, DisplayWidth, DisplayHeight);
            _bloomCS = new ComputeShader("bloom_cs.hlsl");
            _kBloomThreshold = _bloomCS.FindKernel("CSBloomThreshold");
            _kBloomDownsample = _bloomCS.FindKernel("CSBloomDownsample");
            _kBloomUpsample = _bloomCS.FindKernel("CSBloomUpsample");

            // Finalize pass (HDR → LDR)
            _finalizeCS = new ComputeShader("finalize_cs.hlsl");
            _kFinalize = _finalizeCS.FindKernel("CSFinalize");

            // The composite scaled up to the display size (EngineSettings.RenderScale below 1)
            _upscaleCS = new ComputeShader("upscale_cs.hlsl");
            _kUpscale = _upscaleCS.FindKernel("CSUpscale");

            // Motion vectors: the camera's motion where no effect wrote its own, and the debug view. One per renderer:
            // a compute shader's parameters are one buffer a frame, and each view has its own camera
            _motionCS = new ComputeShader("motion_cs.hlsl");
            _kCameraMotion = _motionCS.FindKernel("CSCameraMotion");
            _kMotionView = _motionCS.FindKernel("CSMotionView");
        }

        /// <summary>
        /// The display size is the view's. While a temporal upscaler runs (<see cref="ChooseUpscaler"/>) the render size is
        /// its mode's share of it (EngineSettings.UpscaleMode): DLSS's own optimal size, or 1, 1/1.5, 1/1.7, 1/2, 1/3 each
        /// way as FSR rounds it; else EngineSettings.RenderScale of it; at least a pixel.
        /// </summary>
        private void SetSizes(int width, int height)
        {
            DisplayWidth = Math.Max(1, width);
            DisplayHeight = Math.Max(1, height);
            var settings = Engine.Settings;
            _temporalKind = ChooseUpscaler(settings);
            _temporalWanted = _temporalKind != UpscalerKind.Off;
            if (_temporalWanted)
            {
                if (_temporalKind == UpscalerKind.DLSS
                    && Upscaling.Dlss.RenderSize(DisplayWidth, DisplayHeight, settings!.UpscaleMode, out int w, out int h))
                {
                    RenderWidth = w;
                    RenderHeight = h;
                    return;
                }
                float ratio = settings!.UpscaleMode switch
                {
                    UpscaleQuality.NativeAA => 1f,
                    UpscaleQuality.Quality => 1.5f,
                    UpscaleQuality.Balanced => 1.7f,
                    UpscaleQuality.Performance => 2f,
                    _ => 3f,
                };
                RenderWidth = Math.Clamp((int)(DisplayWidth / ratio), 1, DisplayWidth);
                RenderHeight = Math.Clamp((int)(DisplayHeight / ratio), 1, DisplayHeight);
                return;
            }
            float scale = settings?.RenderScale ?? 1f;
            RenderWidth = scale >= 1f ? DisplayWidth : Math.Clamp((int)MathF.Round(DisplayWidth * scale), 1, DisplayWidth);
            RenderHeight = scale >= 1f ? DisplayHeight : Math.Clamp((int)MathF.Round(DisplayHeight * scale), 1, DisplayHeight);
        }

        /// <summary>The temporal upscaler that runs for EngineSettings.Upscaler (<see cref="Upscaling.Upscalers.Resolve"/>).</summary>
        private static UpscalerKind ChooseUpscaler(EngineSettings? settings)
            => Upscaling.Upscalers.Resolve(settings?.Upscaler ?? UpscalerKind.Off);

        // The temporal upscaler chosen and available (SetSizes: Off, FSR or DLSS); _upscaler is it while one could be made
        private bool _temporalWanted;
        private UpscalerKind _temporalKind;
        private Upscaling.ITemporalUpscaler? _upscaler;
        private bool _upscalerReset = true;
        private RenderTexture2D? _upscaleExposure;   // 1x1 R32_Float holding 1 (TemporalUpscale), kept in NonPixelShaderResource

        // The smallest view a temporal upscaler is made for, pixels either way (CreateDisplayTextures)
        private const int MinTemporalSize = 256;

        /// <summary>True while a temporal upscaler (FSR, DLSS) rebuilds the picture: the camera is jittered and SMAA is skipped.</summary>
        public bool TemporalUpscaling => _upscaler?.Created == true;

        /// <summary>The temporal upscaler running for this view ("FSR 3.1.6", "DLSS 310.9.16"), or empty.</summary>
        public string UpscalerVersion => _upscaler?.Version ?? "";

        /// <summary>
        /// The targets at the display size: the tonemapped picture, and the upscaled composite while there is one. The
        /// temporal upscaler's context is made here too, for this display size (Initialize, Resize: the GPU is idle).
        /// </summary>
        private void CreateDisplayTextures()
        {
            LdrOutput = new RenderTexture2D(Engine.Device, DisplayWidth, DisplayHeight, Format.R8G8B8A8_UNorm, randomWrite: true);
            Upscaled = Upscales || _temporalWanted
                ? new RenderTexture2D(Engine.Device, DisplayWidth, DisplayHeight, Format.R16G16B16A16_Float, randomWrite: true)
                : null;
            _upscaledState = ResourceStates.Common;

            // Not for a view under MinTemporalSize: the editor's viewport starts at 64x64 until it is laid out, and the
            // SDK threw a C++ exception from its context there, which no P/Invoke catches (the editor died opening a
            // project, 2026-11-19). Such a view takes the plain upscale until a resize makes it big enough.
            if (_temporalWanted && DisplayWidth >= MinTemporalSize && DisplayHeight >= MinTemporalSize)
            {
                if (_temporalKind == UpscalerKind.DLSS)
                {
                    // DLSS makes its feature on the next frame's command list, and logs it there
                    if (_upscaler is not Upscaling.Dlss) { _upscaler?.Dispose(); _upscaler = new Upscaling.Dlss(); }
                    ((Upscaling.Dlss)_upscaler).Create(RenderWidth, RenderHeight, DisplayWidth, DisplayHeight, Engine.Settings.UpscaleMode);
                }
                else
                {
                    if (_upscaler is not Upscaling.Fsr) { _upscaler?.Dispose(); _upscaler = new Upscaling.Fsr(); }
                    var fsr = (Upscaling.Fsr)_upscaler;
                    if (fsr.Create(Engine.Device.NativeDevice, DisplayWidth, DisplayHeight, debugChecks: Engine.IsEditor))
                        Debug.LogAlways($"[Upscaler] {fsr.Version}: {RenderWidth}x{RenderHeight} to {DisplayWidth}x{DisplayHeight} ({Engine.Settings.UpscaleMode}), {fsr.GpuBytes / (1024.0 * 1024.0):F0} MiB of its own");
                }
                _upscalerReset = true;
            }
            else
                _upscaler?.Dispose();
        }

        private void CreateRenderTextures(int width, int height)
        {
            // Unordered access for the decal pass, which reads and writes them (DecalPass; only where the GPU can load
            // these formats that way)
            bool decals = DecalPass.Supported;
            Albedo = new RenderTexture2D(Engine.Device, width, height, Format.R16G16B16A16_Float, randomWrite: decals);
            Normals = new RenderTexture2D(Engine.Device, width, height, Format.R16G16B16A16_SNorm, randomWrite: decals);
            Data = new RenderTexture2D(Engine.Device, width, height, Format.R8G8B8A8_UNorm, randomWrite: decals);
            DepthGBuffer = new RenderTexture2D(Engine.Device, width, height, Format.R32_Float, randomWrite: decals);
            EntityIdBuffer = new RenderTexture2D(Engine.Device, width, height, Format.R32_UInt);
            HeightBuffer = new RenderTexture2D(Engine.Device, width, height, Format.R16G16_Float, randomWrite: decals);
            
            // 1x1 readback buffers for picking
            _entityIdReadback?.Dispose();
            _entityIdReadback = GraphicsBuffer.CreateReadback<uint>(1);
            _depthReadback?.Dispose();
            _depthReadback = GraphicsBuffer.CreateReadback<float>(1);
            _normalReadback?.Dispose();
            _normalReadback = GraphicsBuffer.CreateReadback<ulong>(1); // 4 × int16 = 8 bytes
            _cachedGBufferRtvHandles = null; // force re-creation
            
            // Depth Texture
            Depth = new DepthTexture2D(width, height, Format.D32_Float, true);

            LightBuffer = new RenderTexture2D(Engine.Device, width, height, Format.R16G16B16A16_Float, randomWrite: true);
            SkyVisibilityTex = new RenderTexture2D(Engine.Device, width, height, Format.R8G8_UNorm, randomWrite: true);
            _skyVisState = ResourceStates.Common;
            Composite = new RenderTexture2D(Engine.Device, width, height, Format.R16G16B16A16_Float, randomWrite: true);
            Motion = new RenderTexture2D(Engine.Device, width, height, Format.R16G16_Float, randomWrite: true);
            _motionState = ResourceStates.Common;
        }

        public override void Resize(int width, int height)
        {
            Albedo?.Dispose();
            Normals?.Dispose();
            Data?.Dispose();
            DepthGBuffer?.Dispose();
            EntityIdBuffer?.Dispose();
            HeightBuffer?.Dispose();
            Depth?.Dispose();
            LightBuffer?.Dispose();
            SkyVisibilityTex?.Dispose();
            Composite?.Dispose();
            LdrOutput?.Dispose();
            Upscaled?.Dispose();
            Motion?.Dispose();

            SetSizes(width, height);
            CreateRenderTextures(RenderWidth, RenderHeight);
            CreateDisplayTextures();
            _isFirstFrame = true; // Resource states reset to Common/Texture
            _compositeSnapshotFirstFrame = true;
            CompositeSnapshot?.Dispose();
            CompositeSnapshot = null;

            
            // Recreate Hi-Z pyramid to match new depth buffer dimensions
            HiZPyramid?.Dispose();
            HiZPyramid = new HiZPyramid();
            HiZPyramid.Create(Engine.Device, RenderWidth, RenderHeight);

            // Resize RC GI buffer
            RadianceCascades?.Resize(RenderWidth, RenderHeight);

            // Resize bloom pyramid (the display size: it reads the picture after the upscale)
            BloomPyramid?.Dispose();
            BloomPyramid = new BloomPyramid();
            BloomPyramid.Create(Engine.Device, DisplayWidth, DisplayHeight);
        }

        public override void Clear(Camera camera)
        {
            // Clear Render Targets logic? 
            // In DX12, we Clear via CommandList
            // We'll rely on the beginning of Render frame to clear
        }

        private void EnsureFrustumBuffers(GraphicsDevice device)
        {
            if (_frustumBuffersInitialized) return;
            
            _frustumConstantsBuffers = new GraphicsBuffer[FrameCount];
            for (int i = 0; i < FrameCount; i++)
                _frustumConstantsBuffers[i] = GraphicsBuffer.CreateConstantBuffer<GPUCuller.FrustumConstants>();
            
            _frustumBuffersInitialized = true;
        }
        
        /// <summary>
        /// Upload frustum planes + Hi-Z parameters to a GPU constant buffer.
        /// Returns the GPU virtual address for the constant buffer.
        /// </summary>
        private ulong UploadFrustumConstants(Camera camera, GraphicsDevice device)
        {
            EnsureFrustumBuffers(device);
            
            int frameIndex = Engine.FrameIndex % FrameCount;
            
            // Build frustum from camera (or frozen VP)
            var vpMatrix = Engine.Settings.FreezeFrustum 
                ? Engine.Settings.FrozenViewProjection 
                : camera.ViewProjection;
            Span<Vector4> frustumPlanes = stackalloc Vector4[6];
            new Frustum(vpMatrix).GetPlanes(frustumPlanes);

            var constants = new GPUCuller.FrustumConstants
            {
                Plane0 = frustumPlanes[0],
                Plane1 = frustumPlanes[1],
                Plane2 = frustumPlanes[2],
                Plane3 = frustumPlanes[3],
                Plane4 = frustumPlanes[4],
                Plane5 = frustumPlanes[5],
            };
            
            // Add Hi-Z occlusion data if available and pyramid has been generated
            var culler = CommandBuffer.Culler;
            if (culler != null && HiZPyramid != null && HiZPyramid.FullSRV != 0 
                && HiZPyramid.Ready && !Engine.Settings.DisableHiZ)
            {
                // Hi-Z depth is from the previous frame, so project spheres
                // using the previous frame's VP to match the depth data
                constants.OcclusionProjection = Engine.Settings.FreezeFrustum
                    ? Engine.Settings.FrozenViewProjection
                    : _previousFrameViewProjection;
                constants.HiZSrvIdx = HiZPyramid.FullSRV;
                constants.HiZWidth = HiZPyramid.Width;
                constants.HiZHeight = HiZPyramid.Height;
                constants.HiZMipCount = (uint)HiZPyramid.MipCount;
                constants.NearPlane = camera.NearPlane;
                constants.ProjScale = camera.Projection.M22; // cot(fovY/2) — correct for sphere→screen
            }
            
            // Debug visualization mode
            constants.DebugMode = (uint)Engine.Settings.DebugVisualizationMode;
            
            // Cull stats UAV (always set if culler is initialized)
            if (culler != null)
                constants.CullStatsUAVIdx = culler.CullStatsUAV;
            
            // Camera position + sort direction for GPU depth sorting (opaque = front-to-back)
            constants.CameraPosition = camera.Position;
            constants.SortDirection = 0; // Front-to-back for opaque
            
            // Store current VP for next frame's occlusion projection
            _previousFrameViewProjection = camera.ViewProjection;

            unsafe
            {
                *_frustumConstantsBuffers![frameIndex].WritePtr<GPUCuller.FrustumConstants>() = constants;
            }

            FrustumConstantsAddress = _frustumConstantsBuffers![frameIndex].Native.GPUVirtualAddress;
            return FrustumConstantsAddress;
        }

        // CPU time of recording each pass (what the GPU spends on it is not measured here)
        private static readonly ProfilerMarker _gbufferMarker = ProfilerMarker.Get("G-buffer");
        private static readonly ProfilerMarker _drawSourcesMarker = ProfilerMarker.Get("Draw sources");
        private static readonly ProfilerMarker _transformUploadMarker = ProfilerMarker.Get("Transform upload");
        private static readonly ProfilerMarker _opaqueMarker = ProfilerMarker.Get("Opaque");
        private static readonly ProfilerMarker _shadowsMarker = ProfilerMarker.Get("Shadows");
        private static readonly ProfilerMarker _shadowHiZMarker = ProfilerMarker.Get("Shadow Hi-Z");
        private static readonly ProfilerMarker _skyMarker = ProfilerMarker.Get("Sky");
        private static readonly ProfilerMarker _transparentMarker = ProfilerMarker.Get("Transparent");
        private static readonly ProfilerMarker _lightingMarker = ProfilerMarker.Get("Lighting");
        private static readonly ProfilerMarker _composeMarker = ProfilerMarker.Get("Compose");
        private static readonly ProfilerMarker _forwardMarker = ProfilerMarker.Get("Forward");
        private static readonly ProfilerMarker _postMarker = ProfilerMarker.Get("Post-processing");
        private static readonly ProfilerMarker _blitMarker = ProfilerMarker.Get("Blit");

        public override void Render(Camera camera, ID3D12GraphicsCommandList list)
        {
            // Set Current for duration of this render so DirectionalLight/other components
            // can access G-buffer textures (essential for non-primary editor viewports)
            var previousCurrent = Current;
            Current = this;

            PixMarker.Begin(list, "Deferred renderer");

            // This frame's sub-pixel offset of the camera, before anything takes its matrices (SetShaderParams below)
            UpdateJitter(camera);

            // Ensure Materials buffer is bound (creates SRV for bindless access)
            Material.BindMaterialsBuffer(list, Engine.Device);

            // Cloth for this frame, once a tick, before anything draws it: it also tells the skinned vertex shader
            // where its places are (struct Instance), so before that is uploaded
            ClothSystem.SimulateAll(list);

            // Per-object effect data (struct Instance) that changed since the last frame
            InstanceData.Upload(Engine.Device);

            // This frame's exposure (once per tick: the metering read back from an earlier frame), before any pass
            // pre-exposes its light with it
            AutoExposure.Update();

            // The ripples round the camera, stepped once a tick while something stirs the water (read by the water's draws)
            WaterRipples.Step(list, camera.Position);
            // The ships' waves round the camera, likewise (read by the sea's draws from the next frame on)
            WakeWaves.Step(list, camera.Position);
            // The plants pushed aside by bodies round the camera, once a tick while something presses them (read by the
            // grass and plant draws, their shadows too)
            GrassBending.Step(list, camera.Position);
            // The plants shaken for a moment (a bush walked into or struck), once a tick while any shakes
            FoliageShake.Step(camera.Position);

            // 1. G-Buffer Pass (includes shadow rendering internally)
            using (_gbufferMarker.Auto())
                FillGBuffer(camera, list);

            // 2. Light Pass
            using (_lightingMarker.Auto())
                FillLightBuffer(camera, list);

            // 3. Composition (HDR — no tonemapping), after the screen-space reflections of this frame's lit surfaces
            using (_composeMarker.Auto())
            {
                bool ssr = Engine.Settings.ScreenSpaceReflections && Engine.Settings.AmbientSpecular;
                if (ssr)
                {
                    _ssr ??= new ScreenSpaceReflections();
                    _ssr.Execute(list, this, BindSceneConstantsForCompute);
                }
                _ssrSrv = ssr ? _ssr!.OutputSrvIndex : 0u;
                Compose(camera, list);
            }

            // 4. Forward pass — renders directly to HDR Composite with depth read.
            //    Depth is already in PixelShaderResource after FillGBuffer.
            //    Composite is still in RenderTarget from Compose.
            using (_forwardMarker.Auto())
                RenderForward(camera, list);

            // The point light shadows and the light clusters were read up to the forward pass (particles, ribbons):
            // back to UAV for the next frame's selection and build
            LocalShadows?.EndFrame(list);
            _lightClusters.EndFrame(list);

            // Motion vectors: the camera's motion where no effect wrote its surface's own, with the water's depth in
            PixMarker.Begin(list, "Camera motion");
            CameraMotion(camera, list);
            PixMarker.End(list);

            // Auto exposure metering of the finished HDR image (deferred + forward + sky), before bloom
            var compositeDesc = Composite.Native.Description;
            AutoExposure.Measure(list, Composite.BindlessIndex, (int)compositeDesc.Width, (int)compositeDesc.Height, Atmosphere.Exposure);

            using (_postMarker.Auto())
            {
                // 4c. The composite scaled up to the display size, when the scene was drawn smaller
                //     (EngineSettings.RenderScale): from here on every pass is the view's size
                if (Upscaled != null)
                {
                    // The temporal upscaler (FSR) when it runs, else the plain one
                    PixMarker.Begin(list, !TemporalUpscaling ? "Upscale" : _temporalKind == UpscalerKind.DLSS ? "DLSS" : "FSR");
                    if (!TemporalUpscaling || !TemporalUpscale(camera, list))
                        Upscale(list);
                    PixMarker.End(list);
                }

                // 4d. What passes the camera while the game holds its shutter open (MotionBlur.Exposure; shut, nothing)
                _motionBlur.Render(list, camera, PostSource, Upscaled == null ? CompositeSnapshot : null, Motion, Depth, RenderWidth, RenderHeight);
                // ... and what lies on the eye itself: water running off it, the wind of a very fast flight (ScreenLens; else nothing)
                _screenLens.Render(list, camera, PostSource, Upscaled == null ? CompositeSnapshot : null);

                // 5. Bloom (reads HDR Composite — now includes both deferred + forward)
                bool bloom = BloomPyramid != null && Engine.Settings.EnableBloom;
                if (bloom)
                {
                    // The bloom prefilter masks the sky with the depth (in ShaderRead, readable by compute), and so
                    // does the finalize pass when the bloom spreads light
                    PixMarker.Begin(list, "Bloom");
                    DispatchBloom(list);
                    PixMarker.End(list);
                }

                // 6. Finalize (HDR → LDR: bloom + tonemap + gamma + dither)
                PixMarker.Begin(list, "Finalize");
                Finalize(list);
                PixMarker.End(list);

                // The motion field over the picture (DebugVizMode.Motion)
                if (Engine.Settings.DebugVisualizationMode == DebugVizMode.Motion)
                    MotionView(list);
                // The temporal upscaler's reactive mask over the picture (DebugVizMode.Reactive)
                if (Engine.Settings.DebugVisualizationMode == DebugVizMode.Reactive)
                    _oit.ReactiveView(list, LdrOutput, DisplayWidth, DisplayHeight);
                // What bends the picture, over it (DebugVizMode.Distortion)
                if (Engine.Settings.DebugVisualizationMode == DebugVizMode.Distortion)
                    _distortion.View(list, camera, LdrOutput, Depth, DisplayWidth, DisplayHeight);

                // 7. SMAA Anti-Aliasing (optional, on LDR output); a temporal upscaler anti-aliases already
                if (Smaa != null && Engine.Settings.EnableSMAA && !TemporalUpscaling)
                {
                    PixMarker.Begin(list, "SMAA");
                    var desc = LdrOutput.Native.Description;
                    Smaa.Execute(list, LdrOutput.Native, LdrOutput.BindlessIndex, (int)desc.Width, (int)desc.Height);
                    PixMarker.End(list);
                }
            }

            // 8. Blit to Backbuffer
            using (_blitMarker.Auto())
                BlitToBackBuffer(camera, list);

            PixMarker.End(list); // Deferred renderer

            _isFirstFrame = false;

            // Restore previous Current (stack-safe for nested viewports)
            Current = previousCurrent;
        }
        
        /// <summary>
        /// The hardware depth's state while it is read: pixel and compute shaders both read it (lighting, GTAO,
        /// screen-space shadows, fog, bloom, finalize), and a compute read of a texture in PixelShaderResource
        /// alone is invalid (GPU-based validation flags it; drivers may decompress for one stage only).
        /// </summary>
        private const ResourceStates ShaderRead = ResourceStates.PixelShaderResource | ResourceStates.NonPixelShaderResource;

        private void Transition(ID3D12GraphicsCommandList list, ID3D12Resource res, ResourceStates before, ResourceStates after)
        {
            if (before == after) return;
            list.ResourceBarrierTransition(res, before, after);
        }

        private void FillGBuffer(Camera camera, ID3D12GraphicsCommandList list)
        {
             // A pick asked for this frame that sees through a character: its skin leaves that pixel open.
             // Read here, not in RequestPick: the bone buffers' indices are those of the frame being drawn.
             bool pickHole = _pickRequestX >= 0 && _pickSeeThrough != null;
             camera.PickHolePixel = pickHole ? new Vector2(_pickRequestX + 0.5f, _pickRequestY + 0.5f) : Vector2.Zero;
             camera.PickHoleBones = pickHole ? _pickSeeThrough!.BoneBufferIndices() : default;

             // Set shader parameters globally on all effects (Apex pattern)
             camera.SetShaderParams();

             // Zero-translation CameraInverse: even though GBuffer depth was written with full View,
             // NDC = (worldPos - camPos) × R × P, so inverse(R × P) correctly gives camera-relative pos.
             // Set before anything is drawn: the atmosphere's aerial perspective volume needs it too.
             var relativeVP = Matrix4x4.CreateLookAtLeftHanded(Vector3.Zero, camera.Forward, camera.Up) * camera.Projection;
             Matrix4x4.Invert(relativeVP, out var cameraInverse);
             _cameraInverse = cameraInverse;
             BeginMotion(camera);
             uint prevTransforms = _motionHistory && ReferenceEquals(_motionCamera, camera)
                 ? TransformBuffer.Instance?.PreviousSrvIndex ?? 0u : 0u;

             // The near fog volume this view's passes read (filled after the shadows, 2e below, before anything reads it):
             // its index stays the same from frame to frame, so it is set here with the camera, not mid-frame
             var compositeSize = Composite.Native.Description;
             _fogVolumeIdx = VolumetricFog != null && Engine.Settings.Fog && Engine.Settings.VolumetricFog
                 ? VolumetricFog.Prepare((int)compositeSize.Width, (int)compositeSize.Height) : 0u;
             _relativeVP = relativeVP;
             // ... and this view's aerial perspective volume, sized to it (filled by Atmosphere.Render just below)
             uint aerialPerspectiveIdx = _aerialPerspective.Prepare((int)compositeSize.Width, (int)compositeSize.Height);
             // ... and its volumetric clouds (marched in 2g below, before the sky reads them; 0 = the 2D layer)
             _cloudTargetIdx = _cloudView.Prepare((int)compositeSize.Width, (int)compositeSize.Height);
             // ... and its light clusters (built in 2b below, after the point light shadow selection)
             _lightClusters.Prepare((int)compositeSize.Width, (int)compositeSize.Height);
             // ... and which of its columns take the transparents without order (before the draw systems enqueue)
             _oit.Begin(camera, (int)compositeSize.Width, (int)compositeSize.Height);

             foreach (var pair in Effect.MasterEffects)
             {
                 _oit.SetParameters(pair.Value);
                 // What the OIT draws lie over (taken just before them), for the reactive mask (oit.hlsli OITReactive)
                 pair.Value.SetParameter("OITBehindIdx", CompositeSnapshot?.BindlessIndex ?? 0u);
                 pair.Value.SetParameter("CameraInverse", cameraInverse);
                 pair.Value.SetParameter("CameraRelativeVP", relativeVP);
                 pair.Value.SetParameter("FogVolumeIdx", _fogVolumeIdx);
                 pair.Value.SetParameter("FogVolumeRange", VolumetricFog?.Range ?? 0f);
                 pair.Value.SetParameter("AerialPerspectiveIdx", aerialPerspectiveIdx);
                 pair.Value.SetParameter("CloudTargetIdx", _cloudTargetIdx);
                 pair.Value.SetParameter("CloudDepthIdx", _cloudTargetIdx != 0 ? _cloudView.DepthIndex : 0u);
                 pair.Value.SetParameter("CloudSceneDepthIdx", _cloudTargetIdx != 0 ? _cloudView.SceneDepthIndex : 0u);
                 pair.Value.SetParameter("LightClustersIdx", _lightClusters.ClustersSrv);
                 pair.Value.SetParameter("ClusterLightsIdx", _lightClusters.LightsSrv);
                 pair.Value.SetParameter("BlueNoiseIdx", Freefall.Assets.InternalAssets.BlueNoise?.BindlessIndex ?? 0u);
                 // Motion vectors (common.fx MotionClip, PrevMotionClip, PrevWorldMatrix)
                 pair.Value.SetParameter("MotionVP", _motionVP);
                 pair.Value.SetParameter("PrevMotionVP", _prevMotionVP);
                 pair.Value.SetParameter("PrevCamPos", _prevMotionCameraPos);
                 pair.Value.SetParameter("PrevTransformsIdx", prevTransforms);
                 pair.Value.SetParameter("FrameTick", (uint)Engine.TickCount);
                 // Last frame's wind (common.fx WindBefore): plants and trees put where it had them
                 pair.Value.SetParameter("PrevWindDirection", _prevMotionWind.Direction);
                 pair.Value.SetParameter("PrevWindStrength", _prevMotionWind.Strength);
                 pair.Value.SetParameter("PrevWindPhase", _prevMotionWind.Phase);
                 pair.Value.SetParameter("PrevWindOffset", _prevMotionWind.Offset);
                 // The plants pushed aside by bodies (common.fx GrassBendAt)
                 pair.Value.SetParameter("GrassBendIdx", GrassBending.Srv);
                 pair.Value.SetParameter("GrassBendPrevIdx", GrassBending.PrevSrv);
                 pair.Value.SetParameter("GrassBendCenter", GrassBending.Center);
                 // The plants shaken for a moment (common.fx FoliageShakeIn)
                 pair.Value.SetParameter("FoliageShakeIdx", FoliageShake.Srv);
                 pair.Value.SetParameter("FoliageShakeCount", FoliageShake.Count);
                 // The weather on bodies (body_weather.hlsli)
                 pair.Value.SetParameter("BodyWeatherIdx", BodyWeather.Srv);
             }

             // The atmosphere's LUTs for this view (sky-view, aerial perspective, ambient): the sky dome, the
             // lighting, the composition and the forward passes all read them
             Atmosphere.Render(list, BindSceneConstantsForCompute, _aerialPerspective);

             PixMarker.Begin(list, "GBuffer");
             // First frame: textures start in Common state; subsequent frames: PixelShaderResource
             var fromState = _isFirstFrame ? ResourceStates.Common : ShaderRead;
             var depthFromState = _isFirstFrame ? ResourceStates.Common : ShaderRead;
             
             Transition(list, Albedo.Native, fromState, ResourceStates.RenderTarget);
             Transition(list, Normals.Native, fromState, ResourceStates.RenderTarget);
             Transition(list, Data.Native, fromState, ResourceStates.RenderTarget);
             Transition(list, DepthGBuffer.Native, fromState, ResourceStates.RenderTarget);
             Transition(list, EntityIdBuffer.Native, fromState, ResourceStates.RenderTarget);
             // The height buffer ends its frame in NonPixelShaderResource (only the displacement compute reads it)
             Transition(list, HeightBuffer.Native, _isFirstFrame ? ResourceStates.Common : ResourceStates.NonPixelShaderResource, ResourceStates.RenderTarget);
             // The motion target ends its frame in NonPixelShaderResource (the camera motion pass, the upscaler)
             Transition(list, Motion.Native, _motionState, ResourceStates.RenderTarget);
             _motionState = ResourceStates.RenderTarget;
             Transition(list, Depth.Native, depthFromState, ResourceStates.DepthWrite);

             // Run the RenderGroup: IDraw components (ScriptDrawSystem) and draw systems enqueue their commands.
             // This enqueues DrawShadows callback into ShadowMap pass AND opaque batches
             Systems.RunDraw();
             // Components with GPU-resident draws (no Draw()) update their registrations here
             using (_drawSourcesMarker.Auto())
                 CommandBuffer.RefreshDrawSources();

             // Upload transforms AFTER Draw() so per-frame SetTransform() calls
             // (e.g. terrain patch pool-slot reassignment) are captured before GPU reads
             using (_transformUploadMarker.Auto(TransformBuffer.Instance?.PendingUploads ?? 0))
                 TransformBuffer.Instance?.Upload();

             // === GBuffer Draw ===
             // Cache GBuffer RTV handles to avoid per-frame allocation
             // Seven targets, in Material.GBufferFormats' order: every G-buffer pipeline names all seven
             _cachedGBufferRtvHandles ??= new CpuDescriptorHandle[7];
             _cachedGBufferRtvHandles[0] = Albedo.RtvHandle;
             _cachedGBufferRtvHandles[1] = Normals.RtvHandle;
             _cachedGBufferRtvHandles[2] = Data.RtvHandle;
             _cachedGBufferRtvHandles[3] = DepthGBuffer.RtvHandle;
             _cachedGBufferRtvHandles[4] = EntityIdBuffer.RtvHandle;
             _cachedGBufferRtvHandles[5] = HeightBuffer.RtvHandle;
             _cachedGBufferRtvHandles[6] = Motion.RtvHandle;
             list.OMSetRenderTargets(_cachedGBufferRtvHandles, Depth.DsvHandle);

             list.ClearRenderTargetView(Albedo.RtvHandle, new Color4(0,0,0,0));
             list.ClearRenderTargetView(Normals.RtvHandle, new Color4(0,0,0,0));
             list.ClearRenderTargetView(Data.RtvHandle, new Color4(0,0,0,0));
             list.ClearRenderTargetView(DepthGBuffer.RtvHandle, new Color4(0,0,0,0));
             list.ClearRenderTargetView(EntityIdBuffer.RtvHandle, new Color4(0,0,0,0));
             list.ClearRenderTargetView(HeightBuffer.RtvHandle, new Color4(0,0,0,0));
             list.ClearRenderTargetView(Motion.RtvHandle, MotionUnwritten);
             list.ClearDepthStencilView(Depth.DsvHandle, ClearFlags.Depth, 0.0f, 0); // Reverse depth: far=0

             // Viewport
             var vp = new Viewport(0, 0, Albedo.Native.Description.Width, Albedo.Native.Description.Height);
             var scissor = new RectI(0, 0, (int)Albedo.Native.Description.Width, (int)Albedo.Native.Description.Height);
             
             list.RSSetViewport(vp);
             list.RSSetScissorRect(scissor);

             // 1. Opaque pass FIRST — builds InstanceBatch GPU buffers
             using (_opaqueMarker.Auto())
             {
                 PixMarker.Begin(list, "Opaque");
                 ulong frustumGpuAddr = UploadFrustumConstants(camera, Engine.Device);
                 CommandBuffer.Execute(RenderPass.Opaque, list, Engine.Device, frustumGpuAddr);
                 PixMarker.End(list); // Opaque
             }

             // 1a. Mesh blending: where meshes cut into the ground or each other, softened toward what they meet, before the
             //     decals and the weather are laid over the joins (MeshBlendPass)
             if (_meshBlend.Render(list, camera, this, BindSceneConstantsForCompute))
             {
                 list.OMSetRenderTargets(_cachedGBufferRtvHandles, Depth.DsvHandle);
                 list.RSSetViewport(vp);
                 list.RSSetScissorRect(scissor);
             }

             // 1b. Decals and the weather (wet surfaces, snow) on the opaque G-buffer: everything that reads it later
             //     (GTAO, the screen-space displacement, the lighting, the particles' depth collision) sees them
             if (DrawDecals && _decals.Render(list, camera, this, BindSceneConstantsForCompute))
             {
                 list.OMSetRenderTargets(_cachedGBufferRtvHandles, Depth.DsvHandle);
                 list.RSSetViewport(vp);
                 list.RSSetScissorRect(scissor);
             }

             // Point lights: the GPU culls the light registry into this frame's visible list. Before the shadow pass,
             // whose receiver culling keeps the sun samples the shadow selection (2b) takes around each visible light.
             _pointLightsCulled = CullPointLights(camera, list);

             // 2. Shadow pass — uses opaque batches (now built) for CullShadow/DrawShadow
             //    Must run AFTER Opaque so InstanceBatch GPU state is valid.
             //    Only when shadows are on and a light queued its cascades (DirectionalLight.Draw, above);
             //    otherwise readers get ShadowMapIndex 0 and the grass/terrain shadow actions are dropped
             //    with the rest of the frame's queues (CommandBuffer.Clear).
             _shadowsRendered = false;
             if (ShadowTextureArray != null && Engine.Settings.EnableShadows
                 && CommandBuffer.HasPendingCommands(RenderPass.ShadowMap))
             {
                 using var _ = _shadowsMarker.Auto();
                 PixMarker.Begin(list, "Shadows");
                 // Transition shadow texture to DepthWrite for rendering
                 if (_shadowMapState != ResourceStates.DepthWrite)
                 {
                     list.ResourceBarrierTransition(ShadowTextureArray.Native,
                         _shadowMapState, ResourceStates.DepthWrite);
                 }

                 CommandBuffer.Execute(RenderPass.ShadowMap, list, Engine.Device);
                 
                 // Generate shadow Hi-Z pyramid from this frame's shadow depth
                 if (ShadowHiZPyramid != null && CommandBuffer.Culler != null)
                 {
                     using var hiZ = _shadowHiZMarker.Auto();
                     PixMarker.Begin(list, "Shadow Hi-Z");
                     // Merge barriers: skip intermediate PixelShaderResource state
                     list.ResourceBarrierTransition(ShadowTextureArray.Native,
                         ResourceStates.DepthWrite, ResourceStates.NonPixelShaderResource);
                     
                     CommandBuffer.Culler.GenerateShadowHiZPyramid(
                         list, ShadowTextureArray.BindlessIndex, ShadowHiZPyramid, DirectionalLight.CascadeCount);
                     
                     // Readable from both stages for the rest of the frame: the light pass samples it, and compute
                     // reads it too (the near fog volume, ...); a compute read in PixelShaderResource is a layout
                     // error GBV reports and AMD's drivers act on (stability/amd_close_failure.md)
                     list.ResourceBarrierTransition(ShadowTextureArray.Native,
                         ResourceStates.NonPixelShaderResource, ShaderRead);
                     PixMarker.End(list); // Shadow Hi-Z
                 }
                 else
                 {
                     // No Hi-Z: straight to readable from both stages
                     list.ResourceBarrierTransition(ShadowTextureArray.Native,
                         ResourceStates.DepthWrite, ShaderRead);
                 }
                 _shadowMapState = ShaderRead;
                 _shadowsRendered = true;

                 // Shadow pass changes render targets and viewport for depth rendering.
                 // Restore GBuffer state before Sky pass.
                 // Note: camera.SetShaderParams() is NOT needed here because the shadow pass
                 // now uses a dedicated SceneConstants CBV instead of modifying MasterEffects.
                 list.OMSetRenderTargets(_cachedGBufferRtvHandles, Depth.DsvHandle);
                 list.RSSetViewport(vp);
                 list.RSSetScissorRect(scissor);
                 PixMarker.End(list); // Shadows
             }

             // 2b. Point lights: picks the shadowed ones out of the visible list (culled above) and renders their faces
             //     into their own atlas (independent of the sun's cascades). No point light shadows in daylight.
             if (LocalShadows != null)
             {
                 if (_pointLightsCulled && Engine.Settings.EnableShadows && Engine.Settings.MaxShadowedPointLights > 0)
                 {
                     var frameParams = _lightFrameParams![Engine.FrameIndex % FrameCount];

                     // The selection reads the linear depth (light centres hidden behind walls) and the daylight at each
                     // light judged last frame (2d: lights the daylight drowns get no shadow)
                     Transition(list, DepthGBuffer.Native, ResourceStates.RenderTarget, ResourceStates.NonPixelShaderResource);
                     LocalShadows.Select(list, camera, frameParams.SrvIndex, _visibleLights!.UavIndex,
                         _visibleLightCount!, DepthGBuffer.BindlessIndex, PointLightBuffer.Instance!.LampStatesUav(list));
                     Transition(list, DepthGBuffer.Native, ResourceStates.NonPixelShaderResource, ResourceStates.RenderTarget);

                     if (LocalShadows.Render(list, frameParams.Native.GPUVirtualAddress))
                     {
                         list.OMSetRenderTargets(_cachedGBufferRtvHandles, Depth.DsvHandle);
                         list.RSSetViewport(vp);
                         list.RSSetScissorRect(scissor);
                     }
                 }
                 else
                 {
                     LocalShadows.Skip();
                 }
             }

             // Light clusters: the visible lights sorted by view depth, z-bins and tile masks, for the near fog volume
             // (2e), particles and ribbons. After the selection, which writes each light's shadow into the list; the
             // header also carries this frame's point light shadows and the sun's cascades to the particles.
             _lightClusters.Build(list, _lightFrameParams![Engine.FrameIndex % FrameCount].SrvIndex,
                 _visibleLights!.UavIndex, _pointLightsCulled ? _visibleLightCount!.UavIndex : 0u,
                 LocalShadows?.AtlasIndex ?? 0u, LocalShadows?.ViewBufferSrv ?? 0u, LocalShadows?.LightBufferSrv ?? 0u,
                 ShadowMapIndex, DirectionalLight.CurrentCascadeSrvIndex, Math.Clamp(DirectionalLight.CascadeCount, 0, 8),
                 -DirectionalLight.GetShadowDirection());

             // 2c. Sky captures: the meshes round the camera seen from directions of the sky, for the sky visibility
             //     (sky_capture.hlsli). Four directions per frame while any is due; after the shadows, whose per-batch
             //     culling buffers it reuses.
             if (SkyCapture.Render(list, camera) | ShelterMap.Render(list, camera) | DecoSurfaceMap.Render(list, camera))
             {
                 list.OMSetRenderTargets(_cachedGBufferRtvHandles, Depth.DsvHandle);
                 list.RSSetViewport(vp);
                 list.RSSetScissorRect(scissor);
             }

             // 2d. Lamps: the daylight where each light hangs past the terrain and the meshes, and whether each light
             //     marked OnlyWhenDark is lit by it (point_light_lamps.hlsl); after the captures it reads, for next frame's
             //     cull and shadow selection. Once per frame for all renderers.
             if (_pointLightsCulled)
                 PointLightBuffer.Instance?.UpdateLamps(list, _lightFrameParams![Engine.FrameIndex % FrameCount].SrvIndex);

             // 2e. Near fog volume: the air near the camera lit with this frame's cascades and sky captures, before the
             //     transparent pass, the composition and the forward passes read it (sky_common.fx AtmosphereFog)
             if (_fogVolumeIdx != 0)
                 VolumetricFog!.Render(list, camera.Position, _relativeVP, ShadowMapIndex, BindSceneConstantsForCompute);

             // 2f. Exposure meter: the light at the camera past the terrain, the sky captures and the clouds, and the
             //     lamps near it, for the auto exposure (read back a few frames later)
             AutoExposure.MeterIncident(list, camera.Position, BindSceneConstantsForCompute);

             // 2g. Volumetric clouds: this view's march through the field baked in Atmosphere.Render, before the sky pass
             //     draws them (mesh_skybox.fx, SceneConstants.CloudTargetIdx), each ray up to the opaque surface (the
             //     linear depth is complete here: the opaque pass ran first); composition and the forward passes lay
             //     them over the geometry (sky_common.fx AtmosphereFog)
             if (_cloudTargetIdx != 0)
             {
                 Transition(list, DepthGBuffer.Native, ResourceStates.RenderTarget, ResourceStates.NonPixelShaderResource);
                 _cloudView.Render(list, camera.Position, _relativeVP, BindSceneConstantsForCompute, DepthGBuffer.BindlessIndex);
                 Transition(list, DepthGBuffer.Native, ResourceStates.NonPixelShaderResource, ResourceStates.RenderTarget);
             }

             // 2h. The G-buffer as the opaque pass and the decals left it, copied for the CPU (CaptureGBuffer): before the sky,
             //     whose dome is round the camera, and before the forward pass writes the water's surfaces into the depth
             if (CaptureGBuffer)
                 RecordGBufferCapture(list);

             // 3. Sky pass
             using (_skyMarker.Auto())
             {
                 PixMarker.Begin(list, "Sky");
                 CommandBuffer.Execute(RenderPass.Sky, list, Engine.Device);
                 PixMarker.End(list); // Sky
             }

             // 4. Transparent pass — renders after opaque+sky, can depth-test against both
             using (_transparentMarker.Auto())
             {
                 PixMarker.Begin(list, "Transparent");
                 CommandBuffer.Execute(RenderPass.Transparent, list, Engine.Device);
                 PixMarker.End(list); // Transparent
             }

             // End GBuffer
             Transition(list, Albedo.Native, ResourceStates.RenderTarget, ShaderRead);
             Transition(list, Normals.Native, ResourceStates.RenderTarget, ShaderRead);
             Transition(list, Data.Native, ResourceStates.RenderTarget, ShaderRead);

             // Entity ID readback: promote pending copy from previous frame (GPU has finished it by now)
             if (_pickCopyPending)
             {
                 _pickResultReady = true;
                 _pickCopyPending = false;
             }

             // EntityIdBuffer stays in RenderTarget — Forward pass will also write to it.
             // Transition happens in RenderForward after all draws + readback.
             
             // DepthGBuffer: transition to NonPixelShaderResource for Hi-Z compute pass
             Transition(list, DepthGBuffer.Native, ResourceStates.RenderTarget, ResourceStates.NonPixelShaderResource);
             
             // HeightBuffer: transition to SRV for displacement compute pass
             Transition(list, HeightBuffer.Native, ResourceStates.RenderTarget, ResourceStates.NonPixelShaderResource);
             
             // Generate Hi-Z depth pyramid from LINEAR GBuffer depth (not hardware depth)
             // Linear depth cleared to 0 = no occluder, max() naturally keeps farthest geometry
             // Skip when frustum is frozen — frozen pyramid must match frozen VP for correct occlusion
             if (!Engine.Settings.FreezeFrustum)
             {
                 PixMarker.Begin(list, "Hi-Z Pyramid");
                 CommandBuffer.Culler?.GenerateHiZPyramid(list, DepthGBuffer.BindlessIndex, HiZPyramid);
                 PixMarker.End(list); // Hi-Z Pyramid
             }
             
             // SDSM: Analyze depth buffer for adaptive cascade splits
             // DepthGBuffer is still in NonPixelShaderResource — perfect for compute SRV reads
             // Only feeds adaptive cascade splits: skipped while no shadows are rendered or the splits are fixed
             // (DirectionalLight reads it only with UseAdaptiveSplits; 0.24 ms at 2176×1249 spent for nothing before)
             if (_shadowsRendered && Engine.Settings.UseAdaptiveSplits && CommandBuffer.Culler?.SdsmReady == true)
             {
                 PixMarker.Begin(list, "SDSM Depth Analysis");
                 int depthWidth = (int)DepthGBuffer.Native.Description.Width;
                 int depthHeight = (int)DepthGBuffer.Native.Description.Height;
                 CommandBuffer.Culler.AnalyzeDepth(list, DepthGBuffer.BindlessIndex,
                     depthWidth, depthHeight, camera, -DirectionalLight.GetShadowDirection(), Engine.Settings.MaxShadowDistance);
                 PixMarker.End(list); // SDSM Depth Analysis
             }
             
             // Screen-space displacement mapping: uses height buffer + depth buffer.
             // Produces displaced depth (GBuffer depth remapped through B buffer).
             // Must run BEFORE SSS so shadows see the displaced surface.
             if (ScreenSpaceDisplacement != null && Engine.Settings.EnableSSDM)
             {
                 PixMarker.Begin(list, "Screen-Space Displacement");
                 int sdw = (int)HeightBuffer.Native.Description.Width;
                 int sdh = (int)HeightBuffer.Native.Description.Height;
                 var scvp = Matrix4x4.CreateLookAtLeftHanded(Vector3.Zero, camera.Forward, camera.Up) * camera.Projection;
                 ScreenSpaceDisplacement.Execute(list, HeightBuffer.BindlessIndex, 
                     DepthGBuffer.BindlessIndex, sdw, sdh, scvp);
                 PixMarker.End(list);
             }

             // Screen-space shadows: ray-march against GBuffer linear depth (includes heightmap bias)
             // Must execute before DepthGBuffer transitions to PixelShaderResource (SSS is compute)
             if (ScreenSpaceShadows != null && Engine.Settings.EnableScreenSpaceShadows)
             {
                 PixMarker.Begin(list, "Screen-Space Shadows");
                 var cvp = Matrix4x4.CreateLookAtLeftHanded(Vector3.Zero, camera.Forward, camera.Up) * camera.Projection;
                 var lightDir = -Components.DirectionalLight.GetShadowDirection();   // jumps with the cascades' shadows
                 int dw = (int)DepthGBuffer.Native.Description.Width;
                 int dh = (int)DepthGBuffer.Native.Description.Height;
                 ScreenSpaceShadows.Execute(list, DepthGBuffer.BindlessIndex, dw, dh, lightDir, cvp, camera.NearPlane);
                 PixMarker.End(list);

                 TracePointLightScreenShadows(camera, list, cvp, dw, dh);
             }
             else
                 Array.Fill(_pointScreenShadowSlots, NoScreenShadow);

             // Ambient occlusion: horizon search against GBuffer linear depth + world normals.
             // Consumed by composition (ambient term only).
             if (Gtao != null && Engine.Settings.EnableGTAO)
             {
                 PixMarker.Begin(list, "GTAO");
                 var viewRotation = Matrix4x4.CreateLookAtLeftHanded(Vector3.Zero, camera.Forward, camera.Up);
                 int aw = (int)DepthGBuffer.Native.Description.Width;
                 int ah = (int)DepthGBuffer.Native.Description.Height;
                 Gtao.Execute(list, DepthGBuffer.BindlessIndex, Normals.BindlessIndex, aw, ah, viewRotation, camera.Projection);
                 PixMarker.End(list);
             }

             // Transition GBuffer depth to PixelShaderResource for light pass sampling
             Transition(list, DepthGBuffer.Native, ResourceStates.NonPixelShaderResource, ShaderRead);

             // Hardware depth readable for the light pass and the compute passes after it
             Transition(list, Depth.Native, ResourceStates.DepthWrite, ShaderRead);
             
             PixMarker.End(list); // GBuffer
        }

        private void FillLightBuffer(Camera camera, ID3D12GraphicsCommandList list)
        {
             PixMarker.Begin(list, "Lighting");

             // CameraInverse / CameraRelativeVP: set in FillGBuffer, before the atmosphere pass

             // Radiance Cascades GI — runs while LightBuffer is still in SRV state
             // so it can read last frame's lighting for bounce radiance estimation.
             SyncRadianceCascades();
             if (RadianceCascades != null && Engine.Settings.EnableRadianceCascades)
             {
                 RadianceCascades.Execute(list, camera, this);
             }

             // NOW transition LightBuffer to UAV for directional light (after RC has read it as SRV)
             var fromState = _isFirstFrame ? ResourceStates.Common : ShaderRead;
             Transition(list, LightBuffer.Native, fromState, ResourceStates.UnorderedAccess);

             // How much sky each opaque pixel sees past the terrain and the meshes, for the directional light below
             SkyVisibilitySrv = 0;
             if (Engine.Settings.SkyVisibility)
             {
                 PixMarker.Begin(list, "Sky visibility");
                 if (_skyVisState != ResourceStates.UnorderedAccess)
                     Transition(list, SkyVisibilityTex.Native, _skyVisState, ResourceStates.UnorderedAccess);
                 var size = SkyVisibilityTex.Native.Description;
                 _skyVisCS.SetPushConstant("NormalTex", Normals.BindlessIndex);
                 _skyVisCS.SetPushConstant("DepthTex", Depth.BindlessIndex);
                 _skyVisCS.SetPushConstant("OutputUAV", SkyVisibilityTex.UavIndex);
                 _skyVisCS.SetPushConstant("ScreenWidth", (uint)size.Width);
                 _skyVisCS.SetPushConstant("ScreenHeight", (uint)size.Height);
                 list.SetDescriptorHeaps(1, new[] { Engine.Device.SrvHeap });
                 list.SetComputeRootSignature(Engine.Device.GlobalRootSignature);
                 BindSceneConstantsForCompute(list);
                 _skyVisCS.Dispatch(_kSkyVis, list, ((uint)size.Width + 7) / 8, ((uint)size.Height + 7) / 8);
                 Transition(list, SkyVisibilityTex.Native, ResourceStates.UnorderedAccess, ResourceStates.NonPixelShaderResource);
                 _skyVisState = ResourceStates.NonPixelShaderResource;
                 SkyVisibilitySrv = SkyVisibilityTex.BindlessIndex;
                 PixMarker.End(list);
             }

             // Execute custom Light actions (directional light compute dispatch writes to UAV)
             PixMarker.Begin(list, "Directional Light");
             CommandBuffer.ExecuteCustomActions(RenderPass.Light, list);
             CommandBuffer.ClearCustomActions(RenderPass.Light);
             PixMarker.End(list); // Directional Light
             
             // UAV barrier between directional and point light dispatches
             list.ResourceBarrier(new ResourceBarrier(new ResourceUnorderedAccessViewBarrier(LightBuffer.Native)));
             
             // Point light compute dispatch (tiled culling, writes additively to same UAV)
             PixMarker.Begin(list, "Point Lights");
             DispatchPointLights(camera, list);
             PixMarker.End(list); // Point Lights
             
             // UAV barrier, then compose GI into LightBuffer
             list.ResourceBarrier(new ResourceBarrier(new ResourceUnorderedAccessViewBarrier(LightBuffer.Native)));
             
             // GI composition — adds indirect diffuse to LightBuffer AFTER all direct lighting
             if (RadianceCascades != null && Engine.Settings.EnableRadianceCascades)
             {
                 RadianceCascades.ComposeGI(list, this);
                 list.ResourceBarrier(new ResourceBarrier(new ResourceUnorderedAccessViewBarrier(LightBuffer.Native)));
             }
             
             Transition(list, LightBuffer.Native, ResourceStates.UnorderedAccess, ShaderRead);
             PixMarker.End(list); // Lighting
        }

        private const float PointShadowFadeSeconds = 0.3f;

        // The GPU culls the light registry into this frame's visible list (point_light_cull.hlsl): position from the
        // light's transform, flicker, camera frustum. False when there are no lights.
        private bool CullPointLights(Camera camera, ID3D12GraphicsCommandList list)
        {
             var registry = PointLightBuffer.Instance;
             if (registry == null || registry.SlotCount == 0)
                 return false;
             registry.Upload();

             int frameIdx = Engine.FrameIndex % FrameCount;
             _lightFrame++;
             WriteLightFrameParams(camera, frameIdx);

             PixMarker.Begin(list, "Point light cull");
             _lightCullCS.SetPushConstant("Records", registry.SrvIndex);
             _lightCullCS.SetPushConstant("RecordCount", (uint)registry.SlotCount);
             _lightCullCS.SetPushConstant("Transforms", TransformBuffer.Instance.SrvIndex);
             _lightCullCS.SetPushConstant("FrameParams", _lightFrameParams![frameIdx].SrvIndex);
             _lightCullCS.SetPushConstant("VisibleUAV", _visibleLights!.UavIndex);
             _lightCullCS.SetPushConstant("VisibleCountUAV", _visibleLightCount!.UavIndex);
             _lightCullCS.SetPushConstant("HistogramUAV", _lightImportance!.UavIndex);

             list.SetDescriptorHeaps(1, new[] { Engine.Device.SrvHeap });
             list.SetComputeRootSignature(Engine.Device.GlobalRootSignature);
             // Lamps (OnlyWhenDark) as lit as the daylight where each hangs let them, judged last frame (2d)
             _lightCullCS.SetPushConstant("LampsUAV", registry.LampStatesUav(list));
             _visibleLightCount.ClearUAV(list, new Vortice.Mathematics.Int4(0, 0, 0, 0));
             _lightImportance.ClearUAV(list, new Vortice.Mathematics.Int4(0, 0, 0, 0));
             list.Barriers(
                 new ResourceBarrier(new ResourceUnorderedAccessViewBarrier(_visibleLightCount.Native)),
                 new ResourceBarrier(new ResourceUnorderedAccessViewBarrier(_lightImportance.Native)));

             // Count by importance first: past PointLightBuffer.MaxVisible the least important lights are left out
             uint groups = (uint)((registry.SlotCount + 63) / 64);
             _lightCullCS.Dispatch(_kCountLights, list, groups);
             list.Barriers(
                 new ResourceBarrier(new ResourceUnorderedAccessViewBarrier(_visibleLightCount.Native)),
                 new ResourceBarrier(new ResourceUnorderedAccessViewBarrier(_lightImportance.Native)));
             _lightCullCS.Dispatch(_kCullLights, list, groups);

             list.Barriers(
                 new ResourceBarrier(new ResourceUnorderedAccessViewBarrier(_visibleLights.Native)),
                 new ResourceBarrier(new ResourceUnorderedAccessViewBarrier(_visibleLightCount.Native)));
             PixMarker.End(list);
             return true;
        }

        // Camera and frame for the light cull and the shadow selection, per renderer (PointLightFrame)
        private unsafe void WriteLightFrameParams(Camera camera, int frameIdx)
        {
             // As FillLightBuffer builds it: the view without translation
             var cvp = Matrix4x4.CreateLookAtLeftHanded(Vector3.Zero, camera.Forward, camera.Up) * camera.Projection;
             var c0 = new Vector4(cvp.M11, cvp.M21, cvp.M31, cvp.M41);
             var c1 = new Vector4(cvp.M12, cvp.M22, cvp.M32, cvp.M42);
             var c3 = new Vector4(cvp.M14, cvp.M24, cvp.M34, cvp.M44);
             var terrain = Atmosphere.TerrainCover;

             var p = _lightFrameParams![frameIdx].WritePtr<PointLightBuffer.FrameParams>();
             *p = new PointLightBuffer.FrameParams
             {
                 CameraRelativeVP = cvp,
                 Plane0 = NormalisePlane(c3 + c0),     // left
                 Plane1 = NormalisePlane(c3 - c0),     // right
                 Plane2 = NormalisePlane(c3 + c1),     // bottom
                 Plane3 = NormalisePlane(c3 - c1),     // top
                 Plane4 = new Vector4(Vector3.Normalize(camera.Forward), -camera.NearPlane),
                 CameraPosition = camera.Position,
                 Time = Time.TotalTime,
                 // The view's pixels, not the render size's: which lights make the list does not change with
                 // EngineSettings.RenderScale
                 PixelsPerMetre = 0.5f * DisplayHeight * camera.Projection.M22,
                 FadeStep = Math.Clamp(Time.RealDelta, 0f, 0.1f) / PointShadowFadeSeconds,
                 SunLight = Daylight.SunIlluminance(),
                 Ambient = Daylight.SkyIlluminance(),
                 ShadowBudget = (uint)Math.Clamp(Engine.Settings.MaxShadowedPointLights, 0, LocalShadows.MaxLights),
                 Frame = _lightFrame,
                 Lamps = Daylight.Lamps,
                 TerrainPages = terrain.Pages,
                 TerrainMaxHeight = terrain.MaxHeight,
                 TerrainOrigin = terrain.Origin,
                 TerrainSize = terrain.Size,
                 SunHeight = Daylight.SunHeight(),
                 LampFadeStep = Math.Clamp(Time.Delta, 0f, 0.1f) / Daylight.LampFadeSeconds,
                 Exposure = Atmosphere.Exposure,
             };
        }

        private static Vector4 NormalisePlane(Vector4 plane) =>
             plane / new Vector3(plane.X, plane.Y, plane.Z).Length();

        // Screen-space shadows toward the point lights the shadow selection ranked highest 2 frames ago (its
        // readback): they carry what the atlas cannot resolve, grass blades and flowers, at screen resolution. Each
        // light is traced within its sphere's rectangle on screen, from where its transform is now (a carried torch
        // moves). The point light pass fades a mask with that light's atlas shadow, so it comes and goes with it.
        private void TracePointLightScreenShadows(Camera camera, ID3D12GraphicsCommandList list, Matrix4x4 cameraRelativeVP,
            int width, int height)
        {
             Array.Fill(_pointScreenShadowSlots, NoScreenShadow);
             var registry = PointLightBuffer.Instance;
             int wanted = Math.Clamp(Engine.Settings.ScreenShadowedPointLights, 0, MaxScreenShadowedPointLights);
             if (LocalShadows == null || registry == null || wanted == 0 || !Engine.Settings.EnableShadows
                 || Engine.Settings.MaxShadowedPointLights <= 0)
                 return;

             int count = LocalShadows.TopPicks(_topPickSlots.AsSpan(0, wanted));
             if (count == 0)
                 return;

             PixMarker.Begin(list, "Point light screen-space shadows");
             for (int i = 0; i < count; i++)
             {
                 var light = registry.LightAt((int)_topPickSlots[i]);
                 var transform = light?.Entity?.Transform;
                 if (light == null || transform == null || !light.Enabled)
                     continue;
                 var tracer = _pointScreenShadows[i] ??= new ScreenSpaceShadows();
                 if (tracer.ExecutePoint(list, DepthGBuffer.BindlessIndex, width, height,
                         transform.WorldPosition - camera.Position, light.Range, cameraRelativeVP, camera.NearPlane))
                     _pointScreenShadowSlots[i] = _topPickSlots[i];
             }
             PixMarker.End(list);
        }

        private unsafe void DispatchPointLights(Camera camera, ID3D12GraphicsCommandList list)
        {
             if (!_pointLightsCulled)
                 return;

             var desc = LightBuffer.Native.Description;
             _pointLightCS.SetPushConstant("NormalTex", Normals.BindlessIndex);
             _pointLightCS.SetPushConstant("DepthTex", Depth.BindlessIndex);
             _pointLightCS.SetPushConstant("AlbedoTex", Albedo.BindlessIndex);
             _pointLightCS.SetPushConstant("DataTex", Data.BindlessIndex);
             _pointLightCS.SetPushConstant("OutputUAV", LightBuffer.UavIndex);
             _pointLightCS.SetPushConstant("ScreenWidth", (uint)desc.Width);
             _pointLightCS.SetPushConstant("ScreenHeight", (uint)desc.Height);

             // Point light shadows (atlas 0 = none rendered this frame: the shader skips them)
             _pointLightCS.SetPushConstant("LocalShadowAtlas", LocalShadows?.AtlasIndex ?? 0u);
             _pointLightCS.SetPushConstant("LocalShadowViews", LocalShadows?.ViewBufferSrv ?? 0u);
             _pointLightCS.SetPushConstant("LocalShadowLights", LocalShadows?.LightBufferSrv ?? 0u);

             // Screen-space shadows of the top lights: a light whose registry slot matches reads that mask
             for (int i = 0; i < MaxScreenShadowedPointLights; i++)
             {
                 bool traced = _pointScreenShadowSlots[i] != NoScreenShadow;
                 _pointLightCS.SetPushConstant($"ScreenShadowSlot{i}", _pointScreenShadowSlots[i]);
                 _pointLightCS.SetPushConstant($"ScreenShadowTex{i}", traced ? _pointScreenShadows[i]!.OutputSrvIndex : 0u);
             }

             // Bind root signature, descriptor heap, and SceneConstants cbuffer (b0)
             list.SetDescriptorHeaps(1, new[] { Engine.Device.SrvHeap });
             list.SetComputeRootSignature(Engine.Device.GlobalRootSignature);

             // Bind SceneConstants (b0) for CameraInverse + CameraRelativeVP
             foreach (var cb in matDirectionalLight.ConstantBuffers)
             {
                 if (cb.Slot >= 0)
                 {
                     matDirectionalLight.Effect!.GetMaterialBlock().Apply(cb);
                     cb.Commit();
                     list.SetComputeRootConstantBufferView((uint)cb.Slot, cb.GpuAddress);
                 }
             }

             // On the light clusters (built in FillGBuffer, SceneConstants.LightClustersIdx): each 8×8 group takes the
             // lights its cluster tile and its pixels' depths allow (light_point_cs.hlsl)
             uint groupsX = ((uint)desc.Width + 7) / 8;
             uint groupsY = ((uint)desc.Height + 7) / 8;
             _pointLightCS.Dispatch(_kPointLight, list, groupsX, groupsY);
        }

        /// <summary>
        /// Bind SceneConstants (b0) for a compute pass: the directional light material's copy, which every
        /// SetShaderParams writes like any other effect's. One buffer per frame in flight, so every pass of the
        /// frame reads what was last committed before the list ran.
        /// </summary>
        private void BindSceneConstantsForCompute(ID3D12GraphicsCommandList list)
        {
            foreach (var cb in matDirectionalLight.ConstantBuffers)
            {
                if (cb.Slot == 1) // SceneConstants only
                {
                    matDirectionalLight.Effect!.GetMaterialBlock().Apply(cb);
                    cb.Commit();
                    list.SetComputeRootConstantBufferView((uint)cb.Slot, cb.GpuAddress);
                }
            }
        }

        private void Compose(Camera camera, ID3D12GraphicsCommandList list)
        {
            PixMarker.Begin(list, "Composition");
            // Compute shader path — write directly to Composite UAV
            var fromState = _isFirstFrame ? ResourceStates.Common : ResourceStates.NonPixelShaderResource;
            Transition(list, Composite.Native, fromState, ResourceStates.UnorderedAccess);
            
            list.SetDescriptorHeaps(1, new[] { Engine.Device.SrvHeap });
            list.SetComputeRootSignature(Engine.Device.GlobalRootSignature);
            
            // Push constants via ComputeShader reflection
            _compositionCS.SetPushConstant("AlbedoTex", Albedo.BindlessIndex);
            _compositionCS.SetPushConstant("LightTex", LightBuffer.BindlessIndex);
            _compositionCS.SetPushConstant("DataTex", Data.BindlessIndex);
            _compositionCS.SetPushConstant("NormalTex", Normals.BindlessIndex);
            _compositionCS.SetPushConstant("OutputUAV", Composite.UavIndex);
            
            var desc = Composite.Native.Description;
            _compositionCS.SetPushConstant("ScreenWidth", (uint)desc.Width);
            _compositionCS.SetPushConstant("ScreenHeight", (uint)desc.Height);
            _compositionCS.SetPushConstant("DepthGBuf", DepthGBuffer.BindlessIndex);
            _compositionCS.SetPushConstant("AOTex", Engine.Settings.EnableGTAO ? (Gtao?.OutputSrvIndex ?? 0u) : 0u);
            
            // Pass SSDM displacement texture to composition for ambient parallax
            _compositionCS.SetParam("AODirectStrength", Engine.Settings.GTAODirectStrength);
            _compositionCS.SetParam("AmbientSpecular", Engine.Settings.AmbientSpecular ? 1u : 0u);
            _compositionCS.SetParam("SSRTexIdx", _ssrSrv);
            _compositionCS.SetParam("SSDMTexIdx",Engine.Settings.EnableSSDM ? (ScreenSpaceDisplacement?.OutputSrvIndex ?? 0u) : 0u);

            BindSceneConstantsForCompute(list);

            uint groupsX = ((uint)desc.Width + 7) / 8;
            uint groupsY = ((uint)desc.Height + 7) / 8;
            _compositionCS.Dispatch(_kCompose, list, groupsX, groupsY);
            
            // UAV barrier, then transition to RenderTarget for forward pass
            list.ResourceBarrier(new ResourceBarrier(new ResourceUnorderedAccessViewBarrier(Composite.Native)));
            Transition(list, Composite.Native, ResourceStates.UnorderedAccess, ResourceStates.RenderTarget);
            
            // NOTE: Composite stays in RenderTarget for the Forward pass
            PixMarker.End(list); // Composition
        }

        /// <summary>
        /// Execute bloom: threshold → downsample chain → upsample chain.
        /// Composite (HDR) is in NonPixelShaderResource when this is called.
        /// BloomPyramid texture starts in Common (first frame) or NonPixelShaderResource.
        /// </summary>
        private void DispatchBloom(ID3D12GraphicsCommandList list)
        {
            var bloom = BloomPyramid!;
            var settings = Engine.Settings;

            list.SetDescriptorHeaps(1, new[] { Engine.Device.SrvHeap });
            list.SetComputeRootSignature(Engine.Device.GlobalRootSignature);

            // Transition entire bloom texture to UAV for writing.
            // All mips are in the same state: Common (first frame) or NonPixelShaderResource (subsequent).
            var bloomFrom = _isFirstFrame ? ResourceStates.Common : ResourceStates.NonPixelShaderResource;
            Transition(list, bloom.Texture!, bloomFrom, ResourceStates.UnorderedAccess);

            // --- Pass 1: Threshold (full-res HDR picture → half-res mip 0) ---
            var source = PostSource;
            _bloomCS.SetPushConstant(_kBloomThreshold, "InputSrv", source.BindlessIndex);
            _bloomCS.SetPushConstant(_kBloomThreshold, "OutputUAV", bloom.MipUAVs[0]);
            _bloomCS.SetPushConstant(_kBloomThreshold, "OutputWidth", (uint)DisplayWidth);
            _bloomCS.SetPushConstant(_kBloomThreshold, "OutputHeight", (uint)DisplayHeight);
            // The sky mask reads the depth, which is the render size
            _bloomCS.SetPushConstant(_kBloomThreshold, "DepthWidth", (uint)RenderWidth);
            _bloomCS.SetPushConstant(_kBloomThreshold, "DepthHeight", (uint)RenderHeight);
            _bloomCS.SetPushConstant(_kBloomThreshold, "Param0Bits", BitConverter.SingleToUInt32Bits(settings.BloomThreshold));
            _bloomCS.SetPushConstant(_kBloomThreshold, "Param1Bits", BitConverter.SingleToUInt32Bits(settings.BloomSoftKnee));
            _bloomCS.SetPushConstant(_kBloomThreshold, "Param2Bits", BitConverter.SingleToUInt32Bits(MathF.Max(settings.BloomMaxBrightness, 0f)));
            _bloomCS.SetPushConstant(_kBloomThreshold, "DepthSrv", Depth.BindlessIndex);

            uint threshX = ((uint)bloom.Width + 7) / 8;
            uint threshY = ((uint)bloom.Height + 7) / 8;
            _bloomCS.Dispatch(_kBloomThreshold, list, threshX, threshY);

            // UAV barrier after threshold write
            list.ResourceBarrier(new ResourceBarrier(new ResourceUnorderedAccessViewBarrier(bloom.Texture!)));

            // --- Pass 2: Downsample chain (mip 0 → mip 1 → ... → mip N-1) ---
            // After threshold: all mips in UAV. Source mip transitions to SRV per-iteration.
            for (int i = 1; i < bloom.MipCount; i++)
            {
                int srcW = Math.Max(1, bloom.Width >> (i - 1));
                int srcH = Math.Max(1, bloom.Height >> (i - 1));
                int dstW = Math.Max(1, bloom.Width >> i);
                int dstH = Math.Max(1, bloom.Height >> i);

                // Per-subresource: source mip → SRV, dest mip stays UAV
                list.ResourceBarrier(new ResourceBarrier(
                    new ResourceTransitionBarrier(bloom.Texture!, ResourceStates.UnorderedAccess, ResourceStates.NonPixelShaderResource, (uint)(i - 1))));

                _bloomCS.SetPushConstant(_kBloomDownsample, "InputSrv", bloom.MipSRVs[i - 1]);
                _bloomCS.SetPushConstant(_kBloomDownsample, "OutputUAV", bloom.MipUAVs[i]);
                _bloomCS.SetPushConstant(_kBloomDownsample, "OutputWidth", (uint)dstW);
                _bloomCS.SetPushConstant(_kBloomDownsample, "OutputHeight", (uint)dstH);
                _bloomCS.SetPushConstant(_kBloomDownsample, "Param0Bits", BitConverter.SingleToUInt32Bits(1.0f / srcW));
                _bloomCS.SetPushConstant(_kBloomDownsample, "Param1Bits", BitConverter.SingleToUInt32Bits(1.0f / srcH));

                uint downX = ((uint)dstW + 7) / 8;
                uint downY = ((uint)dstH + 7) / 8;
                _bloomCS.Dispatch(_kBloomDownsample, list, downX, downY);

                list.ResourceBarrier(new ResourceBarrier(new ResourceUnorderedAccessViewBarrier(bloom.Texture!)));
            }
            // State after downsample: mips 0..N-2 = SRV, mip N-1 = UAV

            // --- Pass 3: Upsample chain (mip N-1 → mip N-2 → ... → mip 0) ---
            for (int i = bloom.MipCount - 2; i >= 0; i--)
            {
                int srcW = Math.Max(1, bloom.Width >> (i + 1));
                int srcH = Math.Max(1, bloom.Height >> (i + 1));
                int dstW = Math.Max(1, bloom.Width >> i);
                int dstH = Math.Max(1, bloom.Height >> i);

                // Per-subresource: source mip[i+1] → SRV, dest mip[i] → UAV
                list.Barriers(
                    new ResourceBarrier(new ResourceTransitionBarrier(bloom.Texture!, ResourceStates.UnorderedAccess, ResourceStates.NonPixelShaderResource, (uint)(i + 1))),
                    new ResourceBarrier(new ResourceTransitionBarrier(bloom.Texture!, ResourceStates.NonPixelShaderResource, ResourceStates.UnorderedAccess, (uint)i)));

                _bloomCS.SetPushConstant(_kBloomUpsample, "InputSrv", bloom.MipSRVs[i + 1]);
                _bloomCS.SetPushConstant(_kBloomUpsample, "OutputUAV", bloom.MipUAVs[i]);
                _bloomCS.SetPushConstant(_kBloomUpsample, "OutputWidth", (uint)dstW);
                _bloomCS.SetPushConstant(_kBloomUpsample, "OutputHeight", (uint)dstH);
                _bloomCS.SetPushConstant(_kBloomUpsample, "Param0Bits", BitConverter.SingleToUInt32Bits(1.0f / srcW));
                _bloomCS.SetPushConstant(_kBloomUpsample, "Param1Bits", BitConverter.SingleToUInt32Bits(1.0f / srcH));
                _bloomCS.SetPushConstant(_kBloomUpsample, "Param2Bits", BitConverter.SingleToUInt32Bits(settings.BloomRadius));

                uint upX = ((uint)dstW + 7) / 8;
                uint upY = ((uint)dstH + 7) / 8;
                _bloomCS.Dispatch(_kBloomUpsample, list, upX, upY);

                list.ResourceBarrier(new ResourceBarrier(new ResourceUnorderedAccessViewBarrier(bloom.Texture!)));
            }
            // State after upsample: mip 0 = UAV, mips 1..N-1 = SRV

            // Transition mip 0 to SRV for finalize to sample
            list.ResourceBarrier(new ResourceBarrier(
                new ResourceTransitionBarrier(bloom.Texture!, ResourceStates.UnorderedAccess, ResourceStates.NonPixelShaderResource, 0)));
        }

        /// <summary>
        /// Finalize pass: reads HDR Composite + bloom, applies tonemapping, writes LDR output.
        /// Composite is in NonPixelShaderResource when this is called (after forward/post-process).
        /// </summary>
        private void Finalize(ID3D12GraphicsCommandList list)
        {
            list.SetDescriptorHeaps(1, new[] { Engine.Device.SrvHeap });
            list.SetComputeRootSignature(Engine.Device.GlobalRootSignature);

            // Transition LdrOutput to UAV for writing
            var ldrFrom = _isFirstFrame ? ResourceStates.Common : ResourceStates.PixelShaderResource;
            Transition(list, LdrOutput.Native, ldrFrom, ResourceStates.UnorderedAccess);

            _finalizeCS.SetPushConstant(_kFinalize, "InputSrv", PostSource.BindlessIndex);
            _finalizeCS.SetPushConstant(_kFinalize, "OutputUAV", LdrOutput.UavIndex);
            _finalizeCS.SetPushConstant(_kFinalize, "ScreenWidth", (uint)DisplayWidth);
            _finalizeCS.SetPushConstant(_kFinalize, "ScreenHeight", (uint)DisplayHeight);
            // The bloom's take-back reads the depth, which is the render size
            _finalizeCS.SetPushConstant(_kFinalize, "DepthWidth", (uint)RenderWidth);
            _finalizeCS.SetPushConstant(_kFinalize, "DepthHeight", (uint)RenderHeight);

            // Bloom params (push constants — packed as uint)
            bool bloomActive = BloomPyramid != null && Engine.Settings.EnableBloom && BloomPyramid.MipCount > 0;
            _finalizeCS.SetPushConstant(_kFinalize, "BloomTex", bloomActive ? BloomPyramid!.MipSRVs[0] : 0u);
            _finalizeCS.SetPushConstant(_kFinalize, "BloomIntBits", BitConverter.SingleToUInt32Bits(bloomActive ? Engine.Settings.BloomIntensity : 0f));
            _finalizeCS.SetPushConstant(_kFinalize, "TimeBits", BitConverter.SingleToUInt32Bits(Time.TotalTime));
            _finalizeCS.SetPushConstant(_kFinalize, "DepthSrv", Depth.BindlessIndex);
            _finalizeCS.SetPushConstant(_kFinalize, "BloomThresholdBits", BitConverter.SingleToUInt32Bits(Engine.Settings.BloomThreshold));
            _finalizeCS.SetPushConstant(_kFinalize, "BloomKneeBits", BitConverter.SingleToUInt32Bits(Engine.Settings.BloomSoftKnee));
            _finalizeCS.SetPushConstant(_kFinalize, "BloomMipCount", bloomActive ? (uint)BloomPyramid!.MipCount : 1u);
            _finalizeCS.SetPushConstant(_kFinalize, "BloomSpreads", bloomActive && Engine.Settings.BloomSpreadsLight ? 1u : 0u);
            _finalizeCS.SetPushConstant(_kFinalize, "BloomCapBits", BitConverter.SingleToUInt32Bits(MathF.Max(Engine.Settings.BloomMaxBrightness, 0f)));

            _finalizeCS.SetPushConstant(_kFinalize, "GradeExposureBits", BitConverter.SingleToUInt32Bits(ScreenGrade.Exposure));
            _finalizeCS.SetPushConstant(_kFinalize, "GradeTint", ScreenGrade.Pack(ScreenGrade.Tint, ScreenGrade.TintAmount));
            _finalizeCS.SetPushConstant(_kFinalize, "GradeVignette", ScreenGrade.Pack(ScreenGrade.VignetteColor, ScreenGrade.Vignette));
            _finalizeCS.SetPushConstant(_kFinalize, "GradeDesaturateBits", BitConverter.SingleToUInt32Bits(ScreenGrade.Desaturate));
            _finalizeCS.SetPushConstant(_kFinalize, "GradeBlurBits", BitConverter.SingleToUInt32Bits(ScreenGrade.Blur));
            _finalizeCS.SetPushConstant(_kFinalize, "GradeOverlay", ScreenGrade.Overlay?.BindlessIndex ?? 0u);
            _finalizeCS.SetPushConstant(_kFinalize, "GradeOverlayAmountBits", BitConverter.SingleToUInt32Bits(ScreenGrade.OverlayAmount));

            uint groupsX = ((uint)DisplayWidth + 7) / 8;
            uint groupsY = ((uint)DisplayHeight + 7) / 8;
            _finalizeCS.Dispatch(_kFinalize, list, groupsX, groupsY);

            // UAV barrier, then transition to PixelShaderResource for SMAA/Blit
            list.ResourceBarrier(new ResourceBarrier(new ResourceUnorderedAccessViewBarrier(LdrOutput.Native)));
            Transition(list, LdrOutput.Native, ResourceStates.UnorderedAccess, ResourceStates.PixelShaderResource);
        }

        /// <summary>
        /// The composite (render size, in NonPixelShaderResource after the forward pass) scaled up into
        /// <see cref="Upscaled"/> (display size, left in NonPixelShaderResource for the bloom and the finalize pass):
        /// Catmull-Rom, held inside the four nearest texels so it does not ring round bright edges.
        /// </summary>
        private void Upscale(ID3D12GraphicsCommandList list)
        {
            var target = Upscaled!;
            list.SetDescriptorHeaps(1, new[] { Engine.Device.SrvHeap });
            list.SetComputeRootSignature(Engine.Device.GlobalRootSignature);

            Transition(list, target.Native, _upscaledState, ResourceStates.UnorderedAccess);
            _upscaleCS.SetPushConstant(_kUpscale, "InputSrv", Composite.BindlessIndex);
            _upscaleCS.SetPushConstant(_kUpscale, "OutputUAV", target.UavIndex);
            _upscaleCS.SetPushConstant(_kUpscale, "InputWidth", (uint)RenderWidth);
            _upscaleCS.SetPushConstant(_kUpscale, "InputHeight", (uint)RenderHeight);
            _upscaleCS.SetPushConstant(_kUpscale, "OutputWidth", (uint)DisplayWidth);
            _upscaleCS.SetPushConstant(_kUpscale, "OutputHeight", (uint)DisplayHeight);
            _upscaleCS.Dispatch(_kUpscale, list, ((uint)DisplayWidth + 7) / 8, ((uint)DisplayHeight + 7) / 8);

            list.ResourceBarrier(new ResourceBarrier(new ResourceUnorderedAccessViewBarrier(target.Native)));
            Transition(list, target.Native, ResourceStates.UnorderedAccess, ResourceStates.NonPixelShaderResource);
            _upscaledState = ResourceStates.NonPixelShaderResource;
        }

        /// <summary>Copy the composite (a render target, before and after) into CompositeSnapshot, which the forward passes read.</summary>
        private void SnapshotComposite(ID3D12GraphicsCommandList list)
        {
             if (CompositeSnapshot == null)
             {
                 CompositeSnapshot = new RenderTexture2D(Engine.Device,
                     (int)Composite.Native.Description.Width,
                     (int)Composite.Native.Description.Height,
                     Composite.Native.Description.Format, randomWrite: true);   // ScreenDistortion's scratch, after its readers
             }
             Transition(list, Composite.Native, ResourceStates.RenderTarget, ResourceStates.CopySource);
             Transition(list, CompositeSnapshot.Native,
                 _compositeSnapshotFirstFrame ? ResourceStates.Common : ResourceStates.PixelShaderResource,
                 ResourceStates.CopyDest);
             list.CopyResource(CompositeSnapshot.Native, Composite.Native);
             Transition(list, CompositeSnapshot.Native, ResourceStates.CopyDest, ResourceStates.PixelShaderResource);
             Transition(list, Composite.Native, ResourceStates.CopySource, ResourceStates.RenderTarget);
             _compositeSnapshotFirstFrame = false;
        }

        /// <summary>
        /// The forward pass's culling: the camera's frustum and this frame's Hi-Z pyramid of the opaque depth, built before
        /// the lighting, so a lake's or river's chunks (32 m each, WaterBody) behind the hills are not drawn. Until
        /// 2026-12-16 the pass was culled by the frustum alone: TestWorld's 12,334 water chunks were drawn wherever the view
        /// took them in, 0.35 ms of vertex work for the water in a meadow by a river, most of it hidden. What draws over
        /// everything (gizmos) is culled by the frustum alone (Material.TestsDepth). Sorted back to front only while
        /// blended effects draw in this pass (transparency not order-independent, or its sorted side of a split compare);
        /// else front to back, as the water writes depth: what CommandBuffer's shared frustum gave it before, the
        /// transparency passes' written last.
        /// </summary>
        private ulong UploadForwardFrustum(Camera camera)
        {
            int frameIndex = Engine.FrameIndex % FrameCount;
            if (_forwardFrustumBuffers == null)
            {
                _forwardFrustumBuffers = new GraphicsBuffer[FrameCount];
                for (int i = 0; i < FrameCount; i++)
                    _forwardFrustumBuffers[i] = GraphicsBuffer.CreateConstantBuffer<GPUCuller.FrustumConstants>();
            }

            var vpMatrix = Engine.Settings.FreezeFrustum ? Engine.Settings.FrozenViewProjection : camera.ViewProjection;
            Span<Vector4> planes = stackalloc Vector4[6];
            new Frustum(vpMatrix).GetPlanes(planes);
            var constants = new GPUCuller.FrustumConstants
            {
                Plane0 = planes[0], Plane1 = planes[1], Plane2 = planes[2],
                Plane3 = planes[3], Plane4 = planes[4], Plane5 = planes[5],
                CameraPosition = camera.Position,
                SortDirection = OrderIndependentTransparency.Active && !OrderIndependentTransparency.Sorted ? 0u : 1u,
            };

            // The pyramid is this frame's (built after the G-buffer, unless the frustum is frozen): the current projection
            if (HiZPyramid != null && HiZPyramid.FullSRV != 0 && HiZPyramid.Ready
                && !Engine.Settings.DisableHiZ && !Engine.Settings.FreezeFrustum)
            {
                constants.OcclusionProjection = camera.ViewProjection;
                constants.HiZSrvIdx = HiZPyramid.FullSRV;
                constants.HiZWidth = HiZPyramid.Width;
                constants.HiZHeight = HiZPyramid.Height;
                constants.HiZMipCount = (uint)HiZPyramid.MipCount;
                constants.NearPlane = camera.NearPlane;
                constants.ProjScale = camera.Projection.M22;
            }

            unsafe
            {
                *_forwardFrustumBuffers[frameIndex].WritePtr<GPUCuller.FrustumConstants>() = constants;
            }
            return _forwardFrustumBuffers[frameIndex].Native.GPUVirtualAddress;
        }

        private void RenderForward(Camera camera, ID3D12GraphicsCommandList list)
        {
             PixMarker.Begin(list, "Forward");
             // Snapshot the Composite buffer for forward-pass shaders to read
             // (avoids read/write hazard — ocean writes to Composite while reading the snapshot)
             SnapshotComposite(list);

             // What the water's reflections read: the nearest depth and the scene's colour as pyramids, from this frame's
             // linear depth and the snapshot just taken (the water is not in either)
             if (Engine.Settings.ScreenSpaceReflections && Graphics.WaterReflections.Wanted)
             {
                 WaterReflections ??= new WaterReflections();
                 WaterReflections.Execute(list, this);
             }

             // Depth is in ShaderRead — forward objects can sample it via bindless SRV.
             // Transition depth back to DepthWrite so forward objects can depth-test.
             Transition(list, Depth.Native, ShaderRead, ResourceStates.DepthWrite);

             // Bind render targets for forward pass
             list.OMSetRenderTargets(new[] { Composite.RtvHandle, EntityIdBuffer.RtvHandle }, Depth.DsvHandle);
             list.RSSetViewport(new Viewport(0, 0, Composite.Native.Description.Width, Composite.Native.Description.Height));
             list.RSSetScissorRect(new RectI(0, 0, (int)Composite.Native.Description.Width, (int)Composite.Native.Description.Height));

             // Execute forward pass draws (ocean, gizmos, transparent, etc.)
             PixMarker.Begin(list, "Forward Draws");
             CommandBuffer.Execute(RenderPass.Forward, list, Engine.Device, UploadForwardFrustum(camera));
             PixMarker.End(list); // Forward Draws

             // The camera in the water: over the scene and the water just drawn (from below too), before the glass and
             // particles. Back to the forward targets after it (the pass binds compute state only)
             _underwater ??= new Underwater();
             if (_underwater.Execute(list, camera, Composite, Depth, DepthGBuffer, Normals, BindSceneConstantsForCompute, ShaderRead, ShadowMapIndex))
                 list.OMSetRenderTargets(new[] { Composite.RtvHandle, EntityIdBuffer.RtvHandle }, Depth.DsvHandle);

             // Glass, particles, trails and vfx without order, over the water just drawn (EngineSettings.Transparency).
             // The glass refracts a snapshot taken after the water, so a window shows the sea behind it
             if (OrderIndependentTransparency.Active)
             {
                 SnapshotComposite(list);
                 _oit.Render(list, Composite, Depth);
                 list.OMSetRenderTargets(new[] { Composite.RtvHandle, EntityIdBuffer.RtvHandle }, Depth.DsvHandle);
             }

             // Pick readback: entity ID + depth + normal. A pick asked for before a resize can lie outside the new buffers
             // (the old screen's middle): the copy then ran past the texture and failed the frame's Close with E_INVALIDARG
             // (Alt+Enter in the player). Such a request is dropped; its caller asks again next frame.
              if (_pickRequestX >= 0 && (_pickRequestX >= (int)EntityIdBuffer.Native.Description.Width
                                         || _pickRequestY < 0 || _pickRequestY >= (int)EntityIdBuffer.Native.Description.Height))
              {
                  _pickRequestX = -1;
                  _pickSeeThrough = null;
              }
              if (_pickRequestX >= 0 && _entityIdReadback != null)
              {
                  var pickBox = new Vortice.Mathematics.Box(_pickRequestX, _pickRequestY, 0, _pickRequestX + 1, _pickRequestY + 1, 1);

                  // Entity ID (RenderTarget -> CopySource -> PixelShaderResource)
                  Transition(list, EntityIdBuffer.Native, ResourceStates.RenderTarget, ResourceStates.CopySource);
                  list.CopyTextureRegion(
                      new TextureCopyLocation(_entityIdReadback.Native, new PlacedSubresourceFootPrint { Offset = 0, Footprint = new SubresourceFootPrint(Format.R32_UInt, 1, 1, 1, 256) }),
                      0, 0, 0,
                      new TextureCopyLocation(EntityIdBuffer.Native, 0), pickBox);
                  Transition(list, EntityIdBuffer.Native, ResourceStates.CopySource, ShaderRead);

                  // Depth (PixelShaderResource -> CopySource -> PixelShaderResource)
                  Transition(list, DepthGBuffer.Native, ShaderRead, ResourceStates.CopySource);
                  list.CopyTextureRegion(
                      new TextureCopyLocation(_depthReadback!.Native, new PlacedSubresourceFootPrint { Offset = 0, Footprint = new SubresourceFootPrint(Format.R32_Float, 1, 1, 1, 256) }),
                      0, 0, 0,
                      new TextureCopyLocation(DepthGBuffer.Native, 0), pickBox);
                  Transition(list, DepthGBuffer.Native, ResourceStates.CopySource, ShaderRead);

                  // Normal (PixelShaderResource -> CopySource -> PixelShaderResource)
                  Transition(list, Normals.Native, ShaderRead, ResourceStates.CopySource);
                  list.CopyTextureRegion(
                      new TextureCopyLocation(_normalReadback!.Native, new PlacedSubresourceFootPrint { Offset = 0, Footprint = new SubresourceFootPrint(Format.R16G16B16A16_SNorm, 1, 1, 1, 256) }),
                      0, 0, 0,
                      new TextureCopyLocation(Normals.Native, 0), pickBox);
                  Transition(list, Normals.Native, ResourceStates.CopySource, ShaderRead);

                  _readbackPixelX = _pickDisplayX;
                  _readbackPixelY = _pickDisplayY;
                  _pickCopyPending = true;
                  _pickRequestX = -1;
                  _pickSeeThrough = null;
              }
              else
              {
                  Transition(list, EntityIdBuffer.Native, ResourceStates.RenderTarget, ShaderRead);
              }


             // Transition Composite to NonPixelShaderResource for compute reads (bloom + finalize)
             Transition(list, Composite.Native, ResourceStates.RenderTarget, ResourceStates.NonPixelShaderResource);
             // Depth for PostProcess reads (and the bloom's and finalize's compute)
             Transition(list, Depth.Native, ResourceStates.DepthWrite, ShaderRead);

             // 4a. The picture bent by what stands in front of it: hot air, shock waves. Over the water and the transparents,
             //     before the rain's layers and everything that reads the finished picture. The snapshot has had its last reader
             _distortion.Render(list, camera, Composite, CompositeSnapshot!, Depth, history: TemporalUpscaling);

             // 4b. The rain and snow past the near particles, over the finished forward image (before the exposure is
             //     measured and the bloom): layers in depth, cut by the linear depth, lit as the fog volume's air there
             if (PrecipitationLayers.Due && !Underwater.CameraUnder)
             {
                 _precipitation ??= new PrecipitationLayers();
                 bool fog = _fogVolumeIdx != 0;
                 _precipitation.Execute(list, Composite, DepthGBuffer.BindlessIndex, Depth.BindlessIndex, fog ? VolumetricFog!.LitFroxels : 0u,
                     fog ? VolumetricFog!.LitLamps : 0u, camera, BindSceneConstantsForCompute);
             }

             // PostProcess pass — only do expensive snapshot copy + transitions if commands are queued
             if (CommandBuffer.HasPendingCommands(RenderPass.PostProcess))
             {
                 // Snapshot composite for PostProcess manual blending
                 Transition(list, Composite.Native, ResourceStates.NonPixelShaderResource, ResourceStates.CopySource);
                 Transition(list, CompositeSnapshot.Native, ResourceStates.PixelShaderResource, ResourceStates.CopyDest);
                 list.CopyResource(CompositeSnapshot.Native, Composite.Native);
                 Transition(list, CompositeSnapshot.Native, ResourceStates.CopyDest, ResourceStates.PixelShaderResource);
                 Transition(list, Composite.Native, ResourceStates.CopySource, ResourceStates.RenderTarget);

                 // PostProcess reads CompositeSnapshot + Depth, writes to Composite
                 list.OMSetRenderTargets(Composite.RtvHandle);
                 list.RSSetViewport(new Viewport(0, 0, Composite.Native.Description.Width, Composite.Native.Description.Height));
                 list.RSSetScissorRect(new RectI(0, 0, (int)Composite.Native.Description.Width, (int)Composite.Native.Description.Height));
                 PixMarker.Begin(list, "PostProcess");
                 CommandBuffer.Execute(RenderPass.PostProcess, list, Engine.Device);
                 PixMarker.End(list); // PostProcess

                 // Transition Composite back to NonPixelShaderResource for compute reads
                 Transition(list, Composite.Native, ResourceStates.RenderTarget, ResourceStates.NonPixelShaderResource);
             }
             PixMarker.End(list); // Forward
        }
        

        private void BlitToBackBuffer(Camera camera, ID3D12GraphicsCommandList list)
        {
             PixMarker.Begin(list, "Blit");
             var backBuffer = camera.Target.CurrentBackBuffer;

             // If SMAA is active, blit from its output; otherwise from LdrOutput
             bool useSmaa = Smaa != null && Engine.Settings.EnableSMAA && !TemporalUpscaling && Smaa.BlitSource != null;
             var blitSource = useSmaa ? Smaa!.BlitSource! : LdrOutput.Native;

             Transition(list, blitSource, ResourceStates.PixelShaderResource, ResourceStates.CopySource);
             Transition(list, backBuffer, ResourceStates.RenderTarget, ResourceStates.CopyDest);
             
             list.CopyResource(backBuffer, blitSource);
             
             Transition(list, blitSource, ResourceStates.CopySource, ResourceStates.PixelShaderResource);
             Transition(list, backBuffer, ResourceStates.CopyDest, ResourceStates.RenderTarget);
             PixMarker.End(list); // Blit
        }

        /// <summary>
        /// Request entity ID readback at the specified pixel coordinate.
        /// Result is available next frame via GetPickedEntityId.
        /// </summary>
        /// <param name="seeThrough">
        /// A character whose skin leaves the picked pixel open in the frame it is read from
        /// (gbuffer_skinned's pick hole), so the pick gets what is behind it: the player's own, for
        /// a crosshair that its back or head is in the way of. That one pixel, that one character;
        /// what it holds in its hands (not skinned) still counts.
        /// </param>
        public void RequestPick(int x, int y, Animator? seeThrough = null)
        {
            // Asked in the view's pixels; read from the G-buffer, which is the render size (the same pixel when the
            // scene is drawn at the view's size). The answer gives back the pixel asked for (PickedPixelX/Y).
            _pickDisplayX = x;
            _pickDisplayY = y;
            _pickRequestX = Upscales && x >= 0 ? (int)((x + 0.5f) * RenderWidth / DisplayWidth) : x;
            _pickRequestY = Upscales && y >= 0 ? (int)((y + 0.5f) * RenderHeight / DisplayHeight) : y;
            _pickSeeThrough = seeThrough;
            _pickResultReady = false;
        }

        /// <summary>
        /// Promote a pending pick copy to a ready result.
        /// Call from OnUpdate before checking HasPickResult to eliminate the
        /// 1-frame delay caused by promote normally running at render start.
        /// Safe to call even if no copy is pending.
        /// </summary>
        public void TryPromotePickResult()
        {
            if (_pickCopyPending)
            {
                _pickResultReady = true;
                _pickCopyPending = false;
            }
        }

        /// <summary>
        /// Whether a pick result is ready to read.
        /// </summary>
        public bool HasPickResult => _pickResultReady;

        /// <summary>
        /// Read the picked entity's TransformSlot from the readback buffer.
        /// Returns 0 if no entity (sky/grass), the TransformSlot otherwise.
        /// Call after HasPickResult is true. Also populates PickedMeshPartId.
        /// </summary>
        public unsafe uint GetPickedEntityId()
        {
            if (!_pickResultReady || _entityIdReadback == null) return 0;
            _pickResultReady = false;

            uint packed = *_entityIdReadback.ReadPtr<uint>();
            PickedMeshPartId = packed & 0xFF;        // lower 8 bits = meshpart

            // Read depth (linear view-space)
            PickedDepth = _depthReadback != null ? *_depthReadback.ReadPtr<float>() : 0f;

            // Read normal (SNorm16 × 4 → float)
            if (_normalReadback != null)
            {
                short* nPtr = (short*)_normalReadback.ReadPtr<ulong>();
                PickedNormal = new Vector3(
                    nPtr[0] / 32767f,
                    nPtr[1] / 32767f,
                    nPtr[2] / 32767f);
            }
            else
            {
                PickedNormal = Vector3.UnitY;
            }

            PickedPixelX = _readbackPixelX;
            PickedPixelY = _readbackPixelY;

            // bits 8..29 = the transform slot; the top two are the surface's class for decals (decals_cs.hlsl: 0 static
            // mesh, 1 terrain, 2 vegetation, 3 character)
            PickedEntitySlot = (packed & 0x3FFFFFFFu) >> 8;
            PickSerial++;
            return PickedEntitySlot;
        }

        /// <summary>
        /// The TransformSlot read by the last <see cref="GetPickedEntityId"/> (0 = none), kept with
        /// the pixel, depth and normal it came with. A result can only be taken once, so when two
        /// ask (the editor's viewport and a game script in play mode) the one that comes second
        /// reads it here, and tells by <see cref="PickSerial"/> that it is a new one.
        /// </summary>
        public uint PickedEntitySlot { get; private set; }

        /// <summary>Counts the pick results taken so far.</summary>
        public int PickSerial { get; private set; }

        /// <summary>MeshPart index from the last pick result.</summary>
        public uint PickedMeshPartId { get; private set; }

        /// <summary>Linear view-space depth at the picked pixel. 0 = sky/empty.</summary>
        public float PickedDepth { get; private set; }

        /// <summary>World-space surface normal at the picked pixel.</summary>
        public Vector3 PickedNormal { get; private set; }

        /// <summary>Pixel coordinates of the last pick (viewport-local, the display size: as it was asked for).</summary>
        public int PickedPixelX { get; private set; }
        public int PickedPixelY { get; private set; }

        public override void Dispose()
        {
            Albedo?.Dispose();
            Normals?.Dispose();
            Data?.Dispose();
            DepthGBuffer?.Dispose();
            EntityIdBuffer?.Dispose();
            HeightBuffer?.Dispose();
            Depth?.Dispose();
            LightBuffer?.Dispose();
            SkyVisibilityTex?.Dispose();
            Composite?.Dispose();
            CompositeSnapshot?.Dispose();
            Upscaled?.Dispose();
            _upscaleCS?.Dispose();
            _upscaler?.Dispose();
            _upscaleExposure?.Dispose();
            Motion?.Dispose();
            _motionCS?.Dispose();

            ShadowTextureArray?.Dispose();
            LocalShadows?.Dispose();
            ShadowReceivers?.Dispose();
            ScreenSpaceShadows?.Dispose();
            VolumetricFog?.Dispose();
            _lightClusters.Dispose();
            _decals.Dispose();
            _meshBlend.Dispose();
            DisposeCapture();
            _ssr?.Dispose();
            WaterReflections?.Dispose();
            _precipitation?.Dispose();
            _underwater?.Dispose();
            _oit.Dispose();
            _distortion.Dispose();
            _motionBlur.Dispose();
            _screenLens.Dispose();
            _aerialPerspective.Dispose();
            _cloudView.Dispose();
            foreach (var tracer in _pointScreenShadows) tracer?.Dispose();
            Gtao?.Dispose();
            ScreenSpaceDisplacement?.Dispose();
            RadianceCascades?.Dispose();
            Smaa?.Dispose();
            BloomPyramid?.Dispose();
            _bloomCS?.Dispose();
            LdrOutput?.Dispose();
            _finalizeCS?.Dispose();
            _entityIdReadback?.Dispose();
            _depthReadback?.Dispose();
            _normalReadback?.Dispose();
            _pointLightCS?.Dispose();
            _lightCullCS?.Dispose();
            _visibleLights?.Dispose();
            _visibleLightCount?.Dispose();
            _lightImportance?.Dispose();
            if (_lightFrameParams != null)
                foreach (var b in _lightFrameParams) b?.Dispose();
        }
    }
}
