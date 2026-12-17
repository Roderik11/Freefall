using System;
using Freefall.Base;
using Freefall.Components;
using Vortice.Direct3D12;
using Vortice.DXGI;
using Vortice.Mathematics;

namespace Freefall.Graphics
{
    /// <summary>
    /// The picture bent by what stands in front of it: hot air over a fire, a shock shell, space drawn in round something
    /// void. Particles (<see cref="ParticleRenderMode.Distortion"/>), trails (<see cref="TrailRenderer.Distortion"/>) and
    /// meshes (vfx_distort.fx, or any effect with a pass Distortion) draw how far they move the picture into one target of
    /// half the render size, all added up (distortion.hlsli); the 16 x 16 pixel tiles something bends are then taken from
    /// where those offsets point (distortion_cs.hlsl).
    ///
    /// It runs at the end of the forward pass, over the finished picture: the opaque scene, the sky, the water and the
    /// transparents (the flames are bent by their own heat), before the far rain's layers, the exposure, the upscaler and
    /// the bloom, which all see the bent picture. Nothing nearer than a source is bent or smeared into what is
    /// behind it, and the offsets fade toward the screen's edges.
    ///
    /// With a temporal upscaler the motion vectors follow (<see cref="BendMotion"/>): a bent pixel moves as what it shows
    /// does, and as the bend itself does since last frame, so the history is read where the same thing was and the
    /// shimmer stays sharp.
    ///
    /// Costs nothing while no source is in view (<see cref="CommandBuffer.HasDraws"/>: the particle and trail systems
    /// enqueue only what the camera can see). Docs: .agent/knowledge/rendering_engine/features/distortion.md.
    /// </summary>
    public sealed class ScreenDistortion : IDisposable
    {
        private const int Downscale = 2;                // = DISTORT_DOWNSCALE
        private const int Tile = 16;                    // = TILE in distortion_cs.hlsl
        private const float MostOfHeight = 0.06f;       // no pixel is moved by more than this share of the picture's height

        private static ComputeShader? _cs;
        private static int _kBegin, _kTiles, _kBend, _kPut, _kMotion, _kPutMotion, _kView;

        // This frame's offsets and last frame's, in turn (the second only for a temporal upscaler)
        private readonly RenderTexture2D?[] _offsets = new RenderTexture2D?[2];
        private readonly ResourceStates[] _state = new ResourceStates[2];
        private int _now;
        private long _drawnTick = -1, _previousTick = -1;
        private GraphicsBuffer? _args, _list;
        private int _width, _height, _offsetsWidth, _offsetsHeight;
        private readonly ProfilerMarker _marker = ProfilerMarker.Get("Distortion");

        /// <summary>Something bent the picture in this view's frame.</summary>
        public bool Drawn { get; private set; }

        private static void EnsureShader()
        {
            if (_cs != null) return;
            var cs = new ComputeShader("distortion_cs.hlsl");
            _kBegin = cs.FindKernel("CSBegin");
            _kTiles = cs.FindKernel("CSTiles");
            _kBend = cs.FindKernel("CSBend");
            _kPut = cs.FindKernel("CSPut");
            _kMotion = cs.FindKernel("CSMotion");
            _kPutMotion = cs.FindKernel("CSPutMotion");
            _kView = cs.FindKernel("CSView");
            _cs = cs;
        }

        private void EnsureTargets(int width, int height, bool history)
        {
            EnsureShader();
            if (width != _width || height != _height)
            {
                Release();
                _width = width;
                _height = height;
                _offsetsWidth = (width + Downscale - 1) / Downscale;
                _offsetsHeight = (height + Downscale - 1) / Downscale;
                _list = GraphicsBuffer.CreateRaw(((width + Tile - 1) / Tile) * ((height + Tile - 1) / Tile), uav: true);
            }
            _args ??= GraphicsBuffer.CreateRaw(3, uav: true);
            for (int i = 0; i < 2; i++)
            {
                if (_offsets[i] != null || (i != _now && !history)) continue;
                _offsets[i] = new RenderTexture2D(Engine.Device, _offsetsWidth, _offsetsHeight, Format.R16G16B16A16_Float);
                _state[i] = ResourceStates.Common;
            }
        }

        private void To(ID3D12GraphicsCommandList list, int i, ResourceStates state)
        {
            if (_state[i] == state) return;
            list.ResourceBarrierTransition(_offsets[i]!.Native, _state[i], state);
            _state[i] = state;
        }

        /// <summary>
        /// Draws this view's sources and bends the picture. <paramref name="composite"/> in NonPixelShaderResource and
        /// <paramref name="depth"/> readable by pixel and compute shaders, both left so; <paramref name="scratch"/>: a
        /// target as large as the composite with unordered access, in PixelShaderResource and left so (its contents are
        /// lost). False when nothing distorts. Compute and graphics root state and the render targets are left changed.
        /// </summary>
        /// <param name="history">A temporal upscaler runs: this frame's offsets are kept for the next one's motion.</param>
        public bool Render(ID3D12GraphicsCommandList list, Camera camera, RenderTexture2D composite, RenderTexture2D scratch,
            DepthTexture2D depth, bool history)
        {
            Drawn = false;
            if (!Engine.Settings.ScreenDistortion || camera.Orthographic || !CommandBuffer.HasDraws(RenderPass.Distortion))
                return false;

            using var _ = _marker.Auto();
            var desc = composite.Native.Description;
            if (history) _now ^= 1;     // last frame's stay where they are
            EnsureTargets((int)desc.Width, (int)desc.Height, history);
            var device = Engine.Device;
            PixMarker.Begin(list, "Distortion");

            var offsets = _offsets[_now]!;
            To(list, _now, ResourceStates.RenderTarget);
            list.ClearRenderTargetView(offsets.RtvHandle, new Color4(0f, 0f, 0f, 0f));
            list.OMSetRenderTargets(offsets.RtvHandle);
            list.RSSetViewport(new Viewport(0, 0, _offsetsWidth, _offsetsHeight));
            list.RSSetScissorRect(new RectI(0, 0, _offsetsWidth, _offsetsHeight));
            CommandBuffer.Execute(RenderPass.Distortion, list, device);
            To(list, _now, ResourceStates.NonPixelShaderResource);
            _previousTick = _drawnTick;
            _drawnTick = Engine.TickCount;

            list.SetDescriptorHeaps(1, new[] { device.SrvHeap });
            list.SetComputeRootSignature(device.GlobalRootSignature);
            var cs = _cs!;
            SetCommon(cs, camera, depth);

            // The tiles something bends
            _args!.Transition(list, ResourceStates.UnorderedAccess);
            _list!.Transition(list, ResourceStates.UnorderedAccess);
            cs.Dispatch(_kBegin, list, 1);
            _args.UAVBarrier(list);
            cs.Dispatch(_kTiles, list, (uint)((_offsetsWidth + 7) / 8), (uint)((_offsetsHeight + 7) / 8));
            _list.UAVBarrier(list);
            _args.Transition(list, ResourceStates.IndirectArgument);

            // Bent into the scratch target, then back into the picture
            list.ResourceBarrierTransition(scratch.Native, ResourceStates.PixelShaderResource, ResourceStates.UnorderedAccess);
            Tiles(list, _kBend, composite.BindlessIndex, scratch.UavIndex);
            list.Barriers(
                new ResourceBarrier(new ResourceTransitionBarrier(scratch.Native, ResourceStates.UnorderedAccess, ResourceStates.NonPixelShaderResource)),
                new ResourceBarrier(new ResourceTransitionBarrier(composite.Native, ResourceStates.NonPixelShaderResource, ResourceStates.UnorderedAccess)));
            Tiles(list, _kPut, scratch.BindlessIndex, composite.UavIndex);
            list.Barriers(
                new ResourceBarrier(new ResourceTransitionBarrier(scratch.Native, ResourceStates.NonPixelShaderResource, ResourceStates.PixelShaderResource)),
                new ResourceBarrier(new ResourceTransitionBarrier(composite.Native, ResourceStates.UnorderedAccess, ResourceStates.NonPixelShaderResource)));

            PixMarker.End(list);
            return Drawn = true;
        }

        /// <summary>
        /// After the camera's motion pass: the motion vectors of the bent tiles made those of what they now show (for a
        /// temporal upscaler, or to look at them). <paramref name="motion"/> in NonPixelShaderResource and left so;
        /// <paramref name="scratch"/> as in <see cref="Render"/>; <paramref name="reset"/>: the history starts over.
        /// </summary>
        public void BendMotion(ID3D12GraphicsCommandList list, Camera camera, RenderTexture2D motion, RenderTexture2D scratch,
            DepthTexture2D depth, bool reset)
        {
            if (!Drawn) return;
            PixMarker.Begin(list, "Distortion motion");
            var cs = _cs!;
            list.SetDescriptorHeaps(1, new[] { Engine.Device.SrvHeap });
            list.SetComputeRootSignature(Engine.Device.GlobalRootSignature);
            SetCommon(cs, camera, depth);
            int last = _now ^ 1;
            bool previous = !reset && _previousTick == _drawnTick - 1 && _offsets[last] != null && _state[last] == ResourceStates.NonPixelShaderResource;
            cs.SetPushConstant("PrevOffsets", previous ? _offsets[last]!.BindlessIndex : 0u);

            list.ResourceBarrierTransition(scratch.Native, ResourceStates.PixelShaderResource, ResourceStates.UnorderedAccess);
            Tiles(list, _kMotion, motion.BindlessIndex, scratch.UavIndex);
            list.Barriers(
                new ResourceBarrier(new ResourceTransitionBarrier(scratch.Native, ResourceStates.UnorderedAccess, ResourceStates.NonPixelShaderResource)),
                new ResourceBarrier(new ResourceTransitionBarrier(motion.Native, ResourceStates.NonPixelShaderResource, ResourceStates.UnorderedAccess)));
            Tiles(list, _kPutMotion, scratch.BindlessIndex, motion.UavIndex);
            list.Barriers(
                new ResourceBarrier(new ResourceTransitionBarrier(scratch.Native, ResourceStates.NonPixelShaderResource, ResourceStates.PixelShaderResource)),
                new ResourceBarrier(new ResourceTransitionBarrier(motion.Native, ResourceStates.UnorderedAccess, ResourceStates.NonPixelShaderResource)));
            PixMarker.End(list);
        }

        /// <summary>DebugVizMode.Distortion: the offsets over the finished picture (in PixelShaderResource, left so).</summary>
        public void View(ID3D12GraphicsCommandList list, Camera camera, RenderTexture2D output, DepthTexture2D depth, int displayWidth, int displayHeight)
        {
            EnsureShader();
            var cs = _cs!;
            list.SetDescriptorHeaps(1, new[] { Engine.Device.SrvHeap });
            list.SetComputeRootSignature(Engine.Device.GlobalRootSignature);
            SetCommon(cs, camera, depth);
            if (!Drawn) cs.SetPushConstant("Offsets", 0u);
            cs.SetPushConstant("DisplayWidth", (uint)displayWidth);
            cs.SetPushConstant("DisplayHeight", (uint)displayHeight);
            cs.SetPushConstant("OutputUAV", output.UavIndex);
            list.ResourceBarrierTransition(output.Native, ResourceStates.PixelShaderResource, ResourceStates.UnorderedAccess);
            cs.Dispatch(_kView, list, ((uint)displayWidth + 7) / 8, ((uint)displayHeight + 7) / 8);
            list.ResourceBarrierTransition(output.Native, ResourceStates.UnorderedAccess, ResourceStates.PixelShaderResource);
        }

        private void SetCommon(ComputeShader cs, Camera camera, DepthTexture2D depth)
        {
            cs.SetPushConstant("Offsets", _offsets[_now]?.BindlessIndex ?? 0u);
            cs.SetPushConstant("Depth", depth.BindlessIndex);
            cs.SetPushConstant("ArgsUAV", _args?.UavIndex ?? 0u);
            cs.SetPushConstant("ListUAV", _list?.UavIndex ?? 0u);
            cs.SetPushConstant("Width", (uint)_width);
            cs.SetPushConstant("Height", (uint)_height);
            cs.SetPushConstant("OffsetsWidth", (uint)_offsetsWidth);
            cs.SetPushConstant("OffsetsHeight", (uint)_offsetsHeight);
            cs.SetPushConstant("DepthScaleBits", BitConverter.SingleToUInt32Bits(camera.Projection.M43));
            cs.SetPushConstant("DepthShiftBits", BitConverter.SingleToUInt32Bits(camera.Projection.M33));
            cs.SetPushConstant("MaxPixels", (uint)MathF.Max(4f, _height * MostOfHeight));
        }

        private void Tiles(ID3D12GraphicsCommandList list, int kernel, uint source, uint output)
        {
            var cs = _cs!;
            cs.SetPushConstant("Source", source);
            cs.SetPushConstant("OutputUAV", output);
            cs.BindKernel(kernel, list);
            list.ExecuteIndirect(Engine.Device.DispatchSignature, 1, _args!.Native, 0, null, 0);
        }

        private sealed class DeferredTexture(RenderTexture2D texture) : IDisposable
        {
            public void Dispose() => texture.Dispose();
        }

        private void Release()
        {
            for (int i = 0; i < 2; i++)
            {
                if (_offsets[i] is { } old) Engine.Device.DeferDispose(new DeferredTexture(old));
                _offsets[i] = null;
            }
            if (_list != null) Engine.Device.DeferDispose(_list);
            _list = null;
            _drawnTick = _previousTick = -1;
        }

        public void Dispose()
        {
            foreach (var offsets in _offsets) offsets?.Dispose();
            _args?.Dispose();
            _list?.Dispose();
        }
    }
}
