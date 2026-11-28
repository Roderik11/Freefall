using System;
using System.Numerics;
using Freefall.Components;
using Vortice.Direct3D12;

namespace Freefall.Graphics
{
    /// <summary>
    /// The sea's surface with its waves at the points of two grids round the camera (sea_field_cs.hlsl): where the rain
    /// ends on the sea and its splashes stand (weather_surface.hlsli SeaFieldAt, read by the rain field). The sea is in
    /// no capture and moves; its waves are three steps of the ocean's displacement a place, taken here once a point a
    /// frame instead of once for every drop. A near grid of <see cref="Cells"/>² points <see cref="Cell"/> metres apart
    /// (64 m: the chop round the eye) and a far one <see cref="FarCell"/> apart (256 m: the swell), each snapped to its
    /// own cells so a point stays where it is as the camera moves. Made by whoever asks first in a tick
    /// (<see cref="Ensure"/>), only while an ocean is drawn.
    /// </summary>
    public static class SeaField
    {
        /// <summary>Points a side of each grid (weather_surface.hlsli SEA_FIELD_CELLS).</summary>
        public const int Cells = 128;

        /// <summary>Metres between the near grid's points (SEA_FIELD_CELL).</summary>
        public const float Cell = 0.5f;

        /// <summary>Metres between the far grid's points (SEA_FIELD_FAR_CELL).</summary>
        public const float FarCell = 2f;

        private static GraphicsBuffer? _buffer;
        private static ComputeShader? _shader;
        private static int _kernel;
        private static int _tick = -1;
        private static bool _made;

        /// <summary>The field (StructuredBuffer&lt;float&gt;) while this tick's is made, else 0.</summary>
        public static uint Srv => _made && _tick == Engine.TickCount ? _buffer!.SrvIndex : 0u;

        /// <summary>World xz of the near grid's first point, and of the far grid's.</summary>
        public static Vector2 Origin { get; private set; }
        public static Vector2 FarOrigin { get; private set; }

        /// <summary>
        /// Makes this tick's field round <paramref name="eye"/> if it is not made yet (the descriptor heap and the compute
        /// root signature bound by the caller). False while no ocean is drawn: there is no field then.
        /// </summary>
        internal static bool Ensure(ID3D12GraphicsCommandList cmd, Vector3 eye)
        {
            if (_tick == Engine.TickCount) return _made;
            _tick = Engine.TickCount;
            _made = false;

            var ocean = OceanRenderer.DrawnThisTick;
            if (ocean == null || ocean.SurfDataSrv == 0) return false;

            if (_shader == null)
            {
                _shader = new ComputeShader("sea_field_cs.hlsl");
                _kernel = _shader.FindKernel("CSSeaField");
                _buffer = GraphicsBuffer.CreateStructured<float>(2 * Cells * Cells, srv: true, uav: true);
            }

            Origin = Snap(eye, Cell);
            FarOrigin = Snap(eye, FarCell);
            _shader.SetPushConstant("OceanData", ocean.SurfDataSrv);
            _shader.SetPushConstant("FieldUAV", _buffer!.UavIndex);
            _shader.SetPushConstant("EyeX", BitConverter.SingleToUInt32Bits(eye.X));
            _shader.SetPushConstant("EyeZ", BitConverter.SingleToUInt32Bits(eye.Z));
            _shader.SetPushConstant("OriginX", BitConverter.SingleToUInt32Bits(Origin.X));
            _shader.SetPushConstant("OriginZ", BitConverter.SingleToUInt32Bits(Origin.Y));
            _shader.SetPushConstant("FarOriginX", BitConverter.SingleToUInt32Bits(FarOrigin.X));
            _shader.SetPushConstant("FarOriginZ", BitConverter.SingleToUInt32Bits(FarOrigin.Y));

            PixMarker.Begin(cmd, "Sea field");
            _buffer.Transition(cmd, ResourceStates.UnorderedAccess);
            _shader.Dispatch(_kernel, cmd, Cells / 8, Cells / 8, 2);
            _buffer.Transition(cmd, ResourceStates.NonPixelShaderResource);
            PixMarker.End(cmd);
            return _made = true;
        }

        // The grid's first point: the eye in its middle, on a whole cell
        private static Vector2 Snap(Vector3 eye, float cell)
        {
            float half = 0.5f * (Cells - 1) * cell;
            return new Vector2(MathF.Round((eye.X - half) / cell) * cell, MathF.Round((eye.Z - half) / cell) * cell);
        }
    }
}
