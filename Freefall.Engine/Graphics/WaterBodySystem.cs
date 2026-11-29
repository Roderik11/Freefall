using System.Collections.Generic;
using System.Numerics;
using Freefall.Base;
using Freefall.Components;

namespace Freefall.Graphics
{
    /// <summary>
    /// Every lake and river (WaterBody) a frame, after the scripts, in the editor too: its surface built again when it
    /// changed, its shore field and ice kept up, its draw registered again only when it changed (CommandBuffer.AddPersistent)
    /// and its own values written into its instance slot (water.fx struct Instance) when one changed. Until 2026-11-27
    /// WaterBody was an IUpdate and an IDraw that filled a WaterData block and enqueued its mesh every frame, seen or not:
    /// 11 us of CPU a water, 1 ms a frame for TestWorld's 99. What all of them read alike each frame is set once on the
    /// effect by <see cref="WaterBodyRenderSystem"/>.
    /// </summary>
    [UpdateInEditor]
    public sealed class WaterBodySystem : EntitySystem
    {
        protected internal override void Initialize() => Material.EffectChanged += OnEffectChanged;

        protected internal override void Destroy() => Material.EffectChanged -= OnEffectChanged;

        // A recompile or swap of an effect: the batches are keyed by effect and pass, and the slot's layout may have
        // changed, so every water registers again (rare: hot reload, an effect swap in the editor)
        private static void OnEffectChanged(Material material)
        {
            var waters = ComponentCache<WaterBody>.All;
            for (int i = 0; i < waters.Count; i++) waters[i].InvalidateDraw();
        }

        // Every water's shared half on workers, then the main-thread half of the few that have one (a surface to build, a
        // shore field to take, the ice collider to follow, a draw to register): most frames none
        private IReadOnlyList<WaterBody> _waters = System.Array.Empty<WaterBody>();
        private bool[] _main = System.Array.Empty<bool>();
        private readonly System.Action<int> _shared;

        public WaterBodySystem() => _shared = i => _main[i] = _waters[i].StepShared();

        public override void Update()
        {
            var waters = ComponentCache<WaterBody>.All;
            int count = waters.Count;
            if (count == 0) return;
            if (_main.Length < count) _main = new bool[System.Math.Max(count, _main.Length * 2)];
            _waters = waters;
            ParallelWork.For(count, _shared);
            for (int i = 0; i < count; i++)
                if (_main[i]) waters[i].StepMain();
        }
    }

    /// <summary>
    /// The render half of <see cref="WaterBodySystem"/>, once per rendered view: what every water reads alike this frame,
    /// set on the water effect, where the material system puts it into the constants each draw binds (water_common.fx
    /// ObjectConstants under WATER_FRAME_CONSTANTS): the ocean's ripple bands, this view's depth and composite, the
    /// screen-space reflections' pyramids (asked for only when a water is in view), the ripples round the camera, the
    /// hulls that keep the water out, the ships' waves, the rain and the snow. The clock, the sun and the wind come from
    /// the scene's and the light's constants.
    /// </summary>
    [UpdateInEditor]
    [UpdateInGroup(typeof(RenderGroup))]
    public sealed class WaterBodyRenderSystem : EntitySystem
    {
        public override void Update()
        {
            var waters = ComponentCache<WaterBody>.All;
            if (waters.Count == 0) return;
            var effect = Assets.InternalAssets.WaterEffect;
            if (effect == null) return;
            var renderer = DeferredRenderer.Current;

            // The scene in the water (water.fx WaterScreenReflection): the renderer makes what it reads on frames a water in
            // view asks; none on the first (the pyramids come with the next frame) or with the setting off
            WaterReflections? reflections = null;
            if (Engine.Settings.ScreenSpaceReflections)
            {
                bool seen = false;
                for (int i = 0; i < waters.Count && !seen; i++) seen = waters[i].InView();
                if (seen)
                {
                    WaterReflections.Want();
                    reflections = renderer?.WaterReflections;
                }
            }

            // The ripples: the two finest bands of the ocean simulation
            var oceans = ComponentCache<OceanRenderer>.All;
            var ocean = oceans.Count > 0 ? oceans[0] : null;
            var fft = ocean?.FFT;
            WaterBody.RippleBands(ocean, out uint bandA, out uint bandB, out float tileA, out float tileB);

            var depth = renderer?.DepthGBuffer;
            var size = depth != null ? depth.Native.Description : default;
            effect.SetParameter("WaterSlopeSRV", fft?.SlopeSRV ?? 0u);
            effect.SetParameter("WaterNoiseSRV", fft?.NoiseSRV ?? 0u);
            effect.SetParameter("WaterDepthGBufferSRV", depth?.BindlessIndex ?? 0u);
            effect.SetParameter("WaterCompositeSRV", renderer?.CompositeSnapshot?.BindlessIndex ?? 0u);
            effect.SetParameter("WaterInvViewportSize", new Vector2(1f / MathF.Max(1f, depth != null ? size.Width : 1920f),
                                                                    1f / MathF.Max(1f, depth != null ? size.Height : 1080f)));
            effect.SetParameter("WaterTileScaleA", tileA);
            effect.SetParameter("WaterTileScaleB", tileB);
            effect.SetParameter("WaterBandA", bandA);
            effect.SetParameter("WaterBandB", bandB);
            // The snow on the ice by each place's own cold (climate.hlsli), of what the weather laid
            effect.SetParameter("WaterSnowCover", Weather.SnowLaid);
            effect.SetParameter("WaterClimateRect", ClimateMap.Rect);
            effect.SetParameter("WaterClimateNow", ClimateMap.Now);
            effect.SetParameter("WaterClimateMap", ClimateMap.Srv);
            effect.SetParameter("WaterSnowUniform", Weather.SnowUniform ? 1u : 0u);
            effect.SetParameter("WaterSnowAlong", Weather.SnowLaidAlong);
            effect.SetParameter("WaterNearestDepthSRV", (uint)(reflections?.NearestDepthSrv ?? 0u));
            effect.SetParameter("WaterNearestDepthMips", (uint)(reflections?.NearestDepthMips ?? 0u));
            effect.SetParameter("WaterSceneColourSRV", (uint)(reflections?.ColourSrv ?? 0u));
            effect.SetParameter("WaterSceneColourMips", (uint)(reflections?.ColourMipCount ?? 0u));
            effect.SetParameter("WaterRipplesSRV", WaterRipples.Srv);
            effect.SetParameter("WaterRipplesOrigin", WaterRipples.Origin);
            effect.SetParameter("WaterRipplesSpan", WaterRipples.Span);
            effect.SetParameter("WaterHullsSRV", WaterHulls.Srv);
            effect.SetParameter("WaterHullCount", WaterHulls.Count);
            // The ships' waves round the camera (WakeWaves: the bow wave, the Kelvin V, their white water and the calm
            // track), as the sea reads them; and the rain, which rings the water, near the eye where its drops struck
            // (RainImpacts; the stamp of now as the particles stamp their strikes)
            effect.SetParameter("WaterWakeSRV", WakeWaves.Srv);
            effect.SetParameter("WaterWakeCalmSRV", WakeWaves.CalmSrv);
            effect.SetParameter("WaterWakeOrigin", WakeWaves.Origin);
            effect.SetParameter("WaterWakeSpan", WakeWaves.Span);
            effect.SetParameter("WaterRain", Weather.Rain);
            effect.SetParameter("WaterRainImpactsSRV", RainImpacts.Srv);
            effect.SetParameter("WaterRainNowMs", RainImpacts.NowMs % RainImpacts.StampWrap + 1u);
        }
    }
}
