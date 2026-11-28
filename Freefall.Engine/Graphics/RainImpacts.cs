using System;
using Vortice.Direct3D12;

namespace Freefall.Graphics
{
    /// <summary>
    /// Where the rain strikes the water round the camera, so the rings water.fx draws on lakes and rivers (RainRingsAt) are
    /// born where the drops are: per cell of <see cref="Cell"/> metres in each of <see cref="Layers"/> layers (water.fx's
    /// RAIN_CELL and its layer offsets, layer × (0.37, 0.71) cells), the last strike there, packed in a uint: bits 0-19 the
    /// stamp, (ms % <see cref="StampWrap"/>) + 1 on <see cref="NowMs"/>'s clock (0 = never struck), bits 20-25 and 26-31
    /// where in the cell (x and z in 64ths). Laid out by world cell wrapped round <see cref="Size"/> (positive modulo),
    /// index = layer × Size² + z × Size + x, so an entry stays where it is however the camera moves. Written by the
    /// particles (particle_compute.hlsl RainImpact): a raindrop that dies on the sea, a lake or a river, a cell taking no new
    /// one until its ring has run (0.9 s); a rain splash born on one, always, so its crown stands in its ring. Within 13 m
    /// of the eye water.fx draws these, past that its hashed rings. Docs: atmospheric_effects/weather.md §3.
    /// </summary>
    public static class RainImpacts
    {
        /// <summary>Metres a cell (water.fx RAIN_CELL).</summary>
        public const float Cell = 0.3f;

        /// <summary>Cells a side of a layer: 48 m, wrapped round by world cell.</summary>
        public const int Size = 160;

        public const int Layers = 3;

        /// <summary>Stamps run (ms % StampWrap) + 1: 20 bits, never 0.</summary>
        public const uint StampWrap = 1048575u;

        /// <summary>
        /// The entry past the cells: the stamp of now the last strikes were written with (rain_rings.hlsli
        /// RAIN_IMPACT_NOW), kept by the rain field for readers that are handed nothing but the buffer (the sea).
        /// </summary>
        public const int NowAt = Layers * Size * Size;

        /// <summary>Seconds the strikes are read after the rain particles last wrote: a ring's life and to spare.</summary>
        private const float ReadFor = 2f;

        private static GraphicsBuffer? _buffer;
        private static bool _needsClear = true;
        private static float _wroteAt = -1000f;

        /// <summary>The strikes (StructuredBuffer&lt;uint&gt;), for water.fx; 0 while no rain has met the water lately.</summary>
        public static uint Srv => _buffer != null && Base.Time.TotalTime - _wroteAt < ReadFor ? _buffer.SrvIndex : 0u;

        /// <summary>The clock the stamps are on: the game's time in ms (stops with it, as the particles do).</summary>
        public static uint NowMs => (uint)Math.Max(0.0, Base.Time.TotalTime * 1000.0);

        /// <summary>
        /// The rain particles write strikes this frame (ParticleSystem, the sprites' phase that simulates): the buffer's UAV,
        /// in UnorderedAccess. <paramref name="clear"/>: it must be emptied first (made, or the rain was away long enough
        /// for old stamps to come round again): the caller dispatches the clear and a UAV barrier.
        /// </summary>
        internal static uint Begin(ID3D12GraphicsCommandList list, out bool clear)
        {
            if (_buffer == null)
            {
                _buffer = GraphicsBuffer.CreateStructured<uint>(Layers * Size * Size + 1, srv: true, uav: true);
                _needsClear = true;
            }
            // Away more than a minute: clear, so no stamp from a lap of the 17-minute clock ago reads as fresh
            if (Base.Time.TotalTime - _wroteAt > 60f) _needsClear = true;
            clear = _needsClear;
            _needsClear = false;
            _wroteAt = Base.Time.TotalTime;
            _buffer.Transition(list, ResourceStates.UnorderedAccess);
            _buffer.UAVBarrier(list);
            return _buffer.UavIndex;
        }

        /// <summary>After the writes: readable by water.fx's pixel shaders (and any compute) from here on.</summary>
        internal static void End(ID3D12GraphicsCommandList list) =>
            _buffer?.Transition(list, ResourceStates.PixelShaderResource | ResourceStates.NonPixelShaderResource);
    }
}
