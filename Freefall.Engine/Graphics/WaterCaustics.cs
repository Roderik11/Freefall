using System;
using System.Numerics;
using Vortice.Direct3D12;
using Vortice.DXGI;

namespace Freefall.Graphics
{
    /// <summary>
    /// The sunlight under a water surface, focused by its real waves (water_caustics_cs.hlsl): the caustics on what lies
    /// below and the shafts in the water, read by the underwater pass (underwater_cs.hlsl WaterLightAt). Made each frame
    /// the camera is under the water, from the surface as it is drawn: the sea's FFT bands with their displacement and the
    /// shore's damping, or a lake's two ripple bands, and the ripples round the camera on either. Every texel of a window
    /// round the camera is a facet of the surface that lets the sun's light in (bent by its slope, none in the shadow of a
    /// hull or a pier, from the sun's cascades) and down into a stack of slices at fixed depths, where facets' light
    /// meeting makes the bright lines. Each slice has a mip chain, so a reader can take the mean over its footprint: the
    /// shafts' march reads the light averaged over the stretch each step passes under and needs no dither.
    /// Docs: .agent/knowledge/ocean_system/underwater.md "The light under the waves".
    /// </summary>
    public sealed class WaterCaustics : IDisposable
    {
        /// <summary>Slices at fixed depths (WATER_LIGHT_SLICES in underwater.hlsli).</summary>
        public const int Slices = 12;
        /// <summary>Texels a side of mip 0: a facet of the surface each.</summary>
        public const int Size = 512;
        /// <summary>
        /// Metres the window spans: its texel 12.5 cm. The light is read in full out to ~19 m from where the camera's own
        /// light came in and fades out by ~30 m (underwater_cs.hlsl WATER_LIGHT_FULL, WATER_LIGHT_FADED), where the water
        /// has taken most of the view. 48 m left the shafts fading from 10 m: looking up from 11 m down they were gone.
        /// </summary>
        public const float Span = 64f;
        /// <summary>Mips of each slice: 512 down to 8 texels (6 m each).</summary>
        public const int Mips = 7;
        /// <summary>
        /// The window moves by whole texels of its mip 3 (1 m): the coarser mips' texels shift a little under the light as it
        /// moves, but they are Gaussian-smooth (CSMip). By whole texels of its last mip (8 m) the reader's fade round the
        /// camera had to keep within 24 m less 8 of the window's middle.
        /// </summary>
        private const float Snap = Span / Size * 8f;

        /// <summary>The surface the light comes through.</summary>
        public struct Surface
        {
            /// <summary>The sea: its OceanData (OceanRenderer.SurfDataSrv); 0 for a lake.</summary>
            public uint OceanData;
            /// <summary>A lake: the FFT slope maps, its two ripple bands and their 1 / tile over RippleSize, what their slopes are multiplied by, its level.</summary>
            public uint SlopeSrv, BandA, BandB;
            public float TileScaleA, TileScaleB, RippleStrength, PlaneY;
        }

        private readonly ComputeShader _shader;
        private readonly int _kClear, _kSplat, _kResolve, _kMip;
        private ID3D12Resource? _tally, _light;
        private uint _tallyUav, _srv;
        private readonly uint[] _mipUav = new uint[Mips], _mipSrv = new uint[Mips];
        private bool _fresh;

        /// <summary>The slices (Texture2DArray&lt;float&gt;, all mips) as last made; 0 before the first.</summary>
        public uint Srv => _srv;
        /// <summary>The window's corner (world xz) as last made.</summary>
        public Vector2 Origin { get; private set; }
        /// <summary>Metres a texel of mip 0.</summary>
        public const float Texel = Span / Size;

        public WaterCaustics()
        {
            _shader = new ComputeShader("water_caustics_cs.hlsl");
            _kClear = _shader.FindKernel("CSClear");
            _kSplat = _shader.FindKernel("CSSplat");
            _kResolve = _shader.FindKernel("CSResolve");
            _kMip = _shader.FindKernel("CSMip");
        }

        /// <summary>
        /// The light under <paramref name="surface"/> round <paramref name="eye"/>, whose depth under it is
        /// <paramref name="eyeDepth"/>: the window is set where the sunlight that reaches the camera's surroundings came in.
        /// Leaves the slices readable from every stage. The caller has bound the global root signature, the heap and the
        /// scene constants.
        /// </summary>
        public void Execute(ID3D12GraphicsCommandList list, in Surface surface, Vector3 eye, float eyeDepth, Vector3 toSun,
            uint shadowMap)
        {
            Ensure();
            var tally = _tally!;
            var light = _light!;

            // Where flat sunlight goes sideways per metre down, bent in (as the shader's refract): the window stands over
            // where the light round the camera came in
            var shear = SunShear(toSun);
            var centre = new Vector2(eye.X, eye.Z) + MathF.Max(eyeDepth, 0f) * shear;
            var corner = centre - new Vector2(Span * 0.5f);
            Origin = new Vector2(MathF.Floor(corner.X / Snap) * Snap, MathF.Floor(corner.Y / Snap) * Snap);

            _shader.SetPushConstant("TallyUAV", _tallyUav);
            _shader.SetPushConstant("OceanData", surface.OceanData);
            _shader.SetPushConstant("Slope", surface.SlopeSrv);
            _shader.SetPushConstant("BandA", surface.BandA);
            _shader.SetPushConstant("BandB", surface.BandB);
            _shader.SetParam("TileScaleA", surface.TileScaleA);
            _shader.SetParam("TileScaleB", surface.TileScaleB);
            _shader.SetParam("RippleStrength", surface.RippleStrength);
            _shader.SetParam("PlaneY", surface.PlaneY);
            _shader.SetPushConstant("Ripples", WaterRipples.Srv);
            _shader.SetParam("RipplesOriginX", WaterRipples.Origin.X);
            _shader.SetParam("RipplesOriginZ", WaterRipples.Origin.Y);
            _shader.SetParam("RipplesSpan", WaterRipples.Span);
            _shader.SetPushConstant("ShadowMap", shadowMap);
            _shader.SetPushConstant("CascadeBuffer", shadowMap != 0 ? Components.DirectionalLight.CurrentCascadeSrvIndex : 0u);
            _shader.SetPushConstant("CascadeCount", (uint)Math.Clamp(Components.DirectionalLight.CascadeCount, 0, 8));
            _shader.SetParam("OriginX", Origin.X);
            _shader.SetParam("OriginZ", Origin.Y);
            _shader.SetParam("Texel", Texel);
            _shader.SetParam("ToSunX", toSun.X);
            _shader.SetParam("ToSunY", toSun.Y);
            _shader.SetParam("ToSunZ", toSun.Z);

            PixMarker.Begin(list, "Water caustics");
            uint groups = (Size + 7) / 8;
            if (_fresh)
            {
                list.ResourceBarrierTransition(tally, ResourceStates.Common, ResourceStates.UnorderedAccess);
                _shader.SetPushConstant(_kClear, "Size", Size);
                _shader.Dispatch(_kClear, list, groups, groups, Slices);
                list.ResourceBarrier(new ResourceBarrier(new ResourceUnorderedAccessViewBarrier(tally)));
                list.ResourceBarrierTransition(light, ResourceStates.Common, ResourceStates.UnorderedAccess);
                _fresh = false;
            }
            else
            {
                list.ResourceBarrierTransition(light, ResourceStates.AllShaderResource, ResourceStates.UnorderedAccess);
                list.ResourceBarrier(new ResourceBarrier(new ResourceUnorderedAccessViewBarrier(tally)));   // last frame's resolve zeroed it
            }

            // Every facet's light into the slices, then the tallies as light into mip 0 (and back to 0)
            _shader.SetPushConstant(_kSplat, "Size", Size);
            _shader.Dispatch(_kSplat, list, groups, groups);
            list.ResourceBarrier(new ResourceBarrier(new ResourceUnorderedAccessViewBarrier(tally)));
            _shader.SetPushConstant(_kResolve, "Size", Size);
            _shader.SetPushConstant(_kResolve, "LightUAV", _mipUav[0]);
            _shader.Dispatch(_kResolve, list, groups, groups, Slices);

            // Each next mip the mean of four of the one above
            uint size = Size;
            for (int m = 1; m < Mips; m++)
            {
                MipReadable(list, light, m - 1);
                size /= 2;
                _shader.SetPushConstant(_kMip, "Size", size);
                _shader.SetPushConstant(_kMip, "Source", _mipSrv[m - 1]);
                _shader.SetPushConstant(_kMip, "LightUAV", _mipUav[m]);
                _shader.Dispatch(_kMip, list, (size + 7) / 8, (size + 7) / 8, Slices);
            }
            // The last mip too; then every subresource is readable again
            MipReadable(list, light, Mips - 1);
            PixMarker.End(list);
        }

        // Mip m of every slice from written to read: Slices subresources (D3D12 numbers them mip + slice × mips)
        private readonly ResourceBarrier[] _mipBarriers = new ResourceBarrier[Slices];
        private void MipReadable(ID3D12GraphicsCommandList list, ID3D12Resource light, int mip)
        {
            for (int s = 0; s < Slices; s++)
                _mipBarriers[s] = new ResourceBarrier(new ResourceTransitionBarrier(light, ResourceStates.UnorderedAccess,
                    ResourceStates.AllShaderResource, (uint)(mip + s * Mips)));
            list.ResourceBarrier(_mipBarriers);
        }

        /// <summary>How far sunlight entering a flat water surface goes sideways per metre down (xz).</summary>
        public static Vector2 SunShear(Vector3 toSun)
        {
            const float eta = 1f / 1.333f;
            var i = -toSun;   // travelling down
            float cosI = toSun.Y;
            float k = 1f - eta * eta * (1f - cosI * cosI);
            if (k <= 0f || cosI <= 0f) return Vector2.Zero;
            var t = eta * i + (eta * cosI - MathF.Sqrt(k)) * Vector3.UnitY;
            return new Vector2(t.X, t.Z) / MathF.Max(-t.Y, 0.05f);
        }

        private void Ensure()
        {
            if (_tally != null) return;
            var device = Engine.Device;
            _tally = device.CreateTexture2D(Format.R32_UInt, Size, Size, Slices, 1, ResourceFlags.AllowUnorderedAccess, ResourceStates.Common);
            _light = device.CreateTexture2D(Format.R16_Float, Size, Size, Slices, Mips, ResourceFlags.AllowUnorderedAccess, ResourceStates.Common);
            _tally.Name = "WaterCaustics tally";
            _light.Name = "WaterCaustics light";

            _tallyUav = device.AllocateBindlessIndex();
            device.NativeDevice.CreateUnorderedAccessView(_tally, null, new UnorderedAccessViewDescription
            {
                Format = Format.R32_UInt,
                ViewDimension = UnorderedAccessViewDimension.Texture2DArray,
                Texture2DArray = new Texture2DArrayUnorderedAccessView { MipSlice = 0, FirstArraySlice = 0, ArraySize = Slices }
            }, device.GetCpuHandle(_tallyUav));

            for (int m = 0; m < Mips; m++)
            {
                _mipUav[m] = device.AllocateBindlessIndex();
                device.NativeDevice.CreateUnorderedAccessView(_light, null, new UnorderedAccessViewDescription
                {
                    Format = Format.R16_Float,
                    ViewDimension = UnorderedAccessViewDimension.Texture2DArray,
                    Texture2DArray = new Texture2DArrayUnorderedAccessView { MipSlice = (uint)m, FirstArraySlice = 0, ArraySize = Slices }
                }, device.GetCpuHandle(_mipUav[m]));
                _mipSrv[m] = device.AllocateBindlessIndex();
                device.NativeDevice.CreateShaderResourceView(_light, new ShaderResourceViewDescription
                {
                    Format = Format.R16_Float,
                    ViewDimension = ShaderResourceViewDimension.Texture2DArray,
                    Shader4ComponentMapping = ShaderComponentMapping.Default,
                    Texture2DArray = new Texture2DArrayShaderResourceView { MostDetailedMip = (uint)m, MipLevels = 1, FirstArraySlice = 0, ArraySize = Slices }
                }, device.GetCpuHandle(_mipSrv[m]));
            }
            _srv = device.AllocateBindlessIndex();
            device.NativeDevice.CreateShaderResourceView(_light, new ShaderResourceViewDescription
            {
                Format = Format.R16_Float,
                ViewDimension = ShaderResourceViewDimension.Texture2DArray,
                Shader4ComponentMapping = ShaderComponentMapping.Default,
                Texture2DArray = new Texture2DArrayShaderResourceView { MostDetailedMip = 0, MipLevels = Mips, FirstArraySlice = 0, ArraySize = Slices }
            }, device.GetCpuHandle(_srv));
            _fresh = true;
        }

        public void Dispose()
        {
            var device = Engine.Device;
            if (_tally != null)
            {
                device.DeferDispose(_tally);
                device.DeferDispose(_light);
                device.DeferReleaseBindlessIndex(_tallyUav);
                foreach (var i in _mipUav) device.DeferReleaseBindlessIndex(i);
                foreach (var i in _mipSrv) device.DeferReleaseBindlessIndex(i);
                device.DeferReleaseBindlessIndex(_srv);
                _tally = _light = null;
            }
            _shader.Dispose();
        }
    }
}
