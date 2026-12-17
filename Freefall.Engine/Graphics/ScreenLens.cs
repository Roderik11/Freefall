using System;
using Freefall.Base;
using Freefall.Components;
using Vortice.Direct3D12;
using Vortice.DXGI;

namespace Freefall.Graphics
{
    /// <summary>
    /// What lies on the eye itself and bends the finished picture (screen_lens_cs.hlsl): water running off it after it came up
    /// out of the water (<see cref="Wet"/>), and the air of a very fast flight drawing out the picture's rim
    /// (<see cref="Rush"/>). The game says when; at rest it costs nothing.
    ///
    /// What bends the world's own picture, hot air and pressure waves, is <see cref="ScreenDistortion"/>: that stands in the
    /// world and goes before the temporal upscaler. This lies on the screen and goes after it, where no history smears it,
    /// and before the bloom. The game's UI is drawn later and stays straight. Docs:
    /// .agent/knowledge/rendering_engine/features/distortion.md "On the eye".
    /// </summary>
    public sealed class ScreenLens : IDisposable
    {
        /// <summary>Seconds until the last drop is gone (WATER_SECONDS).</summary>
        public const float WaterSeconds = 2.6f;

        /// <summary>The wind drawing out the picture's rim, 0 none to 1. Set by the game each frame it changes; static, so it must be put back.</summary>
        public static float Rush;

        private static float _age = float.PositiveInfinity, _amount, _seed;
        private static long _agedTick;

        /// <summary>Water still runs off the eye.</summary>
        public static bool IsWet => _age < WaterSeconds && _amount > 0f;

        /// <summary>The eye came up out of the water: a sheet runs down it and breaks into drops. amount: how wet, 0..1 (less: a thinner sheet, sooner gone, fewer drops).</summary>
        public static void Wet(float amount)
        {
            _amount = Math.Clamp(amount, 0f, 1f);
            _age = 0f;
            _seed = (_seed + 7.31f) % 97f;
        }

        /// <summary>No water on it any more (under again, another place).</summary>
        public static void Dry() => _age = float.PositiveInfinity;

        private static ComputeShader? _cs;
        private static int _kWater, _kLens, _kPut;

        private RenderTexture2D? _water, _scratch;
        private ResourceStates _waterState, _scratchState;
        private int _width, _height;
        private long _usedTick;
        private readonly ProfilerMarker _marker = ProfilerMarker.Get("Screen lens");

        /// <summary>
        /// Bends <paramref name="picture"/> (NonPixelShaderResource, left so). <paramref name="scratch"/>: a target as large
        /// with unordered access, in PixelShaderResource and left so, or null for one of its own.
        /// </summary>
        public void Render(ID3D12GraphicsCommandList list, Camera camera, RenderTexture2D picture, RenderTexture2D? scratch)
        {
            if (_agedTick != Engine.TickCount)      // once a frame, however many views are drawn
            {
                _agedTick = Engine.TickCount;
                if (_age < WaterSeconds) _age += Time.Delta;
            }
            bool wet = IsWet, rush = Rush > 0.004f;
            if (!Engine.Settings.ScreenLens || camera.Orthographic || (!wet && !rush))
            {
                // Its targets are let go of a while after they were last wanted
                if ((_water != null || _scratch != null) && Engine.TickCount - _usedTick > 600) Release();
                return;
            }
            using var _ = _marker.Auto();
            if (_cs == null)
            {
                var made = new ComputeShader("screen_lens_cs.hlsl");
                _kWater = made.FindKernel("CSWater");
                _kLens = made.FindKernel("CSLens");
                _kPut = made.FindKernel("CSPut");
                _cs = made;
            }
            var cs = _cs;
            var desc = picture.Native.Description;
            int width = (int)desc.Width, height = (int)desc.Height;
            if (width != _width || height != _height)
            {
                Release();
                _width = width;
                _height = height;
            }
            if (wet && _water == null)
            {
                _water = new RenderTexture2D(Engine.Device, (width + 1) / 2, (height + 1) / 2, Format.R16G16_Float, randomWrite: true);
                _waterState = ResourceStates.Common;
            }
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

            PixMarker.Begin(list, "Screen lens");
            list.SetDescriptorHeaps(1, new[] { Engine.Device.SrvHeap });
            list.SetComputeRootSignature(Engine.Device.GlobalRootSignature);
            cs.SetPushConstant("Width", (uint)width);
            cs.SetPushConstant("Height", (uint)height);
            cs.SetPushConstant("AgeBits", BitConverter.SingleToUInt32Bits(_age));
            cs.SetPushConstant("AmountBits", BitConverter.SingleToUInt32Bits(_amount));
            cs.SetPushConstant("SeedBits", BitConverter.SingleToUInt32Bits(_seed));
            cs.SetPushConstant("RushBits", BitConverter.SingleToUInt32Bits(rush ? MathF.Min(Rush, 1f) : 0f));
            cs.SetPushConstant("ClockBits", BitConverter.SingleToUInt32Bits((float)(Time.TotalTime % 600.0)));
            uint groupsX = (uint)((width + 7) / 8), groupsY = (uint)((height + 7) / 8);

            if (wet)
            {
                To(list, _water!, ref _waterState, ResourceStates.UnorderedAccess);
                cs.SetPushConstant("OutputUAV", _water!.UavIndex);
                cs.Dispatch(_kWater, list, (uint)(((width + 1) / 2 + 7) / 8), (uint)(((height + 1) / 2 + 7) / 8));
                To(list, _water, ref _waterState, ResourceStates.NonPixelShaderResource);
            }
            cs.SetPushConstant("WaterSrv", wet ? _water!.BindlessIndex : 0u);

            To(list, target, ref targetState, ResourceStates.UnorderedAccess);
            cs.SetPushConstant("Source", picture.BindlessIndex);
            cs.SetPushConstant("OutputUAV", target.UavIndex);
            cs.Dispatch(_kLens, list, groupsX, groupsY);
            To(list, target, ref targetState, ResourceStates.NonPixelShaderResource);

            list.ResourceBarrierTransition(picture.Native, ResourceStates.NonPixelShaderResource, ResourceStates.UnorderedAccess);
            cs.SetPushConstant("Source", target.BindlessIndex);
            cs.SetPushConstant("OutputUAV", picture.UavIndex);
            cs.Dispatch(_kPut, list, groupsX, groupsY);
            list.ResourceBarrierTransition(picture.Native, ResourceStates.UnorderedAccess, ResourceStates.NonPixelShaderResource);
            if (scratch != null) To(list, target, ref targetState, ResourceStates.PixelShaderResource);
            else _scratchState = targetState;
            PixMarker.End(list);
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

        private void Release()
        {
            if (_water != null) Engine.Device.DeferDispose(new DeferredTexture(_water));
            if (_scratch != null) Engine.Device.DeferDispose(new DeferredTexture(_scratch));
            _water = _scratch = null;
        }

        public void Dispose()
        {
            _water?.Dispose();
            _scratch?.Dispose();
        }
    }
}
