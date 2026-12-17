using System;
using Freefall.Base;
using Freefall.Components;
using Vortice.Direct3D12;
using Vortice.DXGI;

namespace Freefall.Graphics
{
    /// <summary>
    /// The picture smeared by what passes while the camera's shutter is open (motion_blur_cs.hlsl): each pixel along its
    /// own motion vector. The game opens the shutter when speed should be seen (<see cref="Exposure"/>; Freefall's sky,
    /// SkyEffects) and shuts it again; shut, it costs nothing.
    ///
    /// Where a thing stands in the picture it stays sharp: the body a chase camera flies with, the horizon, the sky; what
    /// goes by close streams. So flying low over a ridge looks fast and flying high over the same land does not, as it is.
    ///
    /// On the finished picture at the display's size, after the upscaler (whose history must not be smeared) and before
    /// the bloom, so a light streaks and then glows. The particles and trails have no motion vectors of their own: they
    /// are smeared as what lies behind them. Docs: .agent/knowledge/rendering_engine/features/motion_blur.md.
    /// </summary>
    public sealed class MotionBlur : IDisposable
    {
        /// <summary>
        /// How long the shutter is open, in seconds (1/60 strong, 1/120 a film camera's at 60 frames, 0 shut). The same
        /// smear at any frame rate. Set by the game each time it changes; EngineSettings.MotionBlur off keeps it shut.
        /// </summary>
        public static float Exposure;

        private const int Tile = 32;                // = TILE in motion_blur_cs.hlsl
        private const float LeastExposure = 1e-4f;

        private static ComputeShader? _cs;
        private static int _kBegin, _kTiles, _kSpread, _kBlur, _kPut;

        private RenderTexture2D? _tiles, _spread, _scratch;
        private ResourceStates _tilesState, _spreadState, _scratchState;
        private GraphicsBuffer? _args, _list;
        private int _width, _height;
        private long _usedTick;
        private readonly ProfilerMarker _marker = ProfilerMarker.Get("Motion blur");

        /// <summary>Whether the shutter is open at all.</summary>
        public static bool Open => Engine.Settings.MotionBlur && Exposure > LeastExposure && Time.Delta > 0f;

        private static void EnsureShader()
        {
            if (_cs != null) return;
            var cs = new ComputeShader("motion_blur_cs.hlsl");
            _kBegin = cs.FindKernel("CSBegin");
            _kTiles = cs.FindKernel("CSTiles");
            _kSpread = cs.FindKernel("CSSpread");
            _kBlur = cs.FindKernel("CSBlur");
            _kPut = cs.FindKernel("CSPut");
            _cs = cs;
        }

        /// <summary>
        /// Smears <paramref name="picture"/> (NonPixelShaderResource, left so). <paramref name="motion"/> and
        /// <paramref name="depth"/> at the render size, readable by compute shaders. <paramref name="scratch"/>: a target as
        /// large as the picture with unordered access, in PixelShaderResource and left so, or null for one of its own.
        /// </summary>
        public void Render(ID3D12GraphicsCommandList list, Camera camera, RenderTexture2D picture, RenderTexture2D? scratch,
            RenderTexture2D motion, DepthTexture2D depth, int renderWidth, int renderHeight)
        {
            if (!Open || camera.Orthographic)
            {
                // The display-sized target is let go of a while after the last flight
                if (_scratch != null && Engine.TickCount - _usedTick > 600) ReleaseScratch();
                return;
            }
            using var _ = _marker.Auto();
            EnsureShader();
            var desc = picture.Native.Description;
            int width = (int)desc.Width, height = (int)desc.Height;
            int tilesX = (width + Tile - 1) / Tile, tilesY = (height + Tile - 1) / Tile;
            if (width != _width || height != _height)
            {
                Release();
                _width = width;
                _height = height;
                _tiles = new RenderTexture2D(Engine.Device, tilesX, tilesY, Format.R16G16_Float, randomWrite: true);
                _spread = new RenderTexture2D(Engine.Device, tilesX, tilesY, Format.R16G16_Float, randomWrite: true);
                _tilesState = _spreadState = ResourceStates.Common;
                _list = GraphicsBuffer.CreateRaw(tilesX * tilesY, uav: true);
            }
            _args ??= GraphicsBuffer.CreateRaw(3, uav: true);
            var target = scratch;
            var targetState = ResourceStates.PixelShaderResource;
            if (target == null)
            {
                if (_scratch == null)
                {
                    _scratch = new RenderTexture2D(Engine.Device, width, height, desc.Format, randomWrite: true);
                    _scratchState = ResourceStates.Common;
                }
                target = _scratch;
                targetState = _scratchState;
            }
            _usedTick = Engine.TickCount;

            PixMarker.Begin(list, "Motion blur");
            list.SetDescriptorHeaps(1, new[] { Engine.Device.SrvHeap });
            list.SetComputeRootSignature(Engine.Device.GlobalRootSignature);
            var cs = _cs!;
            cs.SetPushConstant("MotionSrv", motion.BindlessIndex);
            cs.SetPushConstant("Depth", depth.BindlessIndex);
            cs.SetPushConstant("TilesUAV", _tiles!.UavIndex);
            cs.SetPushConstant("TilesSrv", _tiles.BindlessIndex);
            cs.SetPushConstant("SpreadUAV", _spread!.UavIndex);
            cs.SetPushConstant("SpreadSrv", _spread.BindlessIndex);
            cs.SetPushConstant("ArgsUAV", _args.UavIndex);
            cs.SetPushConstant("ListUAV", _list!.UavIndex);
            cs.SetPushConstant("Width", (uint)width);
            cs.SetPushConstant("Height", (uint)height);
            cs.SetPushConstant("RenderWidth", (uint)renderWidth);
            cs.SetPushConstant("RenderHeight", (uint)renderHeight);
            cs.SetPushConstant("TilesWidth", (uint)tilesX);
            cs.SetPushConstant("TilesHeight", (uint)tilesY);
            cs.SetPushConstant("ShareBits", BitConverter.SingleToUInt32Bits(Exposure / Time.Delta));
            cs.SetPushConstant("DepthScaleBits", BitConverter.SingleToUInt32Bits(camera.Projection.M43));
            cs.SetPushConstant("DepthShiftBits", BitConverter.SingleToUInt32Bits(camera.Projection.M33));
            cs.SetPushConstant("Frame", (uint)(Engine.TickCount & 0xFFFF));

            // The longest motion of each tile, then of it and those round it
            _args.Transition(list, ResourceStates.UnorderedAccess);
            _list.Transition(list, ResourceStates.UnorderedAccess);
            To(list, _tiles, ref _tilesState, ResourceStates.UnorderedAccess);
            To(list, _spread, ref _spreadState, ResourceStates.UnorderedAccess);
            uint groupsX = (uint)((tilesX + 7) / 8), groupsY = (uint)((tilesY + 7) / 8);
            cs.Dispatch(_kBegin, list, 1);
            cs.Dispatch(_kTiles, list, groupsX, groupsY);
            _args.UAVBarrier(list);
            To(list, _tiles, ref _tilesState, ResourceStates.NonPixelShaderResource);
            cs.Dispatch(_kSpread, list, groupsX, groupsY);
            _list.UAVBarrier(list);
            To(list, _spread, ref _spreadState, ResourceStates.NonPixelShaderResource);
            _args.Transition(list, ResourceStates.IndirectArgument);

            // Smeared into the scratch target, then back into the picture
            To(list, target, ref targetState, ResourceStates.UnorderedAccess);
            Listed(list, _kBlur, picture.BindlessIndex, target.UavIndex);
            To(list, target, ref targetState, ResourceStates.NonPixelShaderResource);
            list.ResourceBarrierTransition(picture.Native, ResourceStates.NonPixelShaderResource, ResourceStates.UnorderedAccess);
            Listed(list, _kPut, target.BindlessIndex, picture.UavIndex);
            list.ResourceBarrierTransition(picture.Native, ResourceStates.UnorderedAccess, ResourceStates.NonPixelShaderResource);
            if (scratch != null) To(list, target, ref targetState, ResourceStates.PixelShaderResource);
            else _scratchState = targetState;
            PixMarker.End(list);
        }

        private void Listed(ID3D12GraphicsCommandList list, int kernel, uint source, uint output)
        {
            var cs = _cs!;
            cs.SetPushConstant("Source", source);
            cs.SetPushConstant("OutputUAV", output);
            cs.BindKernel(kernel, list);
            list.ExecuteIndirect(Engine.Device.DispatchSignature, 1, _args!.Native, 0, null, 0);
        }

        private static void To(ID3D12GraphicsCommandList list, RenderTexture2D texture, ref ResourceStates state, ResourceStates wanted)
        {
            if (state == wanted) return;
            list.ResourceBarrierTransition(texture.Native, state, wanted);
            state = wanted;
        }

        private sealed class DeferredTexture(RenderTexture2D texture) : IDisposable
        {
            public void Dispose() => texture.Dispose();
        }

        private void ReleaseScratch()
        {
            if (_scratch != null) Engine.Device.DeferDispose(new DeferredTexture(_scratch));
            _scratch = null;
        }

        private void Release()
        {
            ReleaseScratch();
            if (_tiles != null) Engine.Device.DeferDispose(new DeferredTexture(_tiles));
            if (_spread != null) Engine.Device.DeferDispose(new DeferredTexture(_spread));
            if (_list != null) Engine.Device.DeferDispose(_list);
            _tiles = _spread = null;
            _list = null;
        }

        public void Dispose()
        {
            _scratch?.Dispose();
            _tiles?.Dispose();
            _spread?.Dispose();
            _args?.Dispose();
            _list?.Dispose();
        }
    }
}
