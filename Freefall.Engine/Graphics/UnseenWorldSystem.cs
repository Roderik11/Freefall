using System;
using System.Globalization;
using System.Numerics;
using Freefall.Base;
using Freefall.Components;

namespace Freefall.Graphics
{
    /// <summary>
    /// What a client keeps up as it draws, kept up on a dedicated server, which draws nothing and has no camera
    /// (<see cref="Engine.IsClient"/> false; on a client this system is off). On a client the terrain keeps up its bakes
    /// and holes in its draw, the sky moves the sun in its update at the camera, and the clouds step the weather as they
    /// are made ready for a view. None of that runs on a server: until 2026-12-04 its sun stood at noon, its weather never
    /// stepped and no water froze or thawed there. So once a tick, after the scripts (EnvironmentController has made the
    /// hour's weather from the climate and handed the sky its clouds) and before the waters step their ice:
    ///   • every terrain's upkeep without a draw (<see cref="TerrainRenderer.KeepUpWithoutDraw"/>): the heights stand as
    ///     loaded, a hole stamp that changed cuts the CPU store again;
    ///   • the sun where the clock puts it (<see cref="SkyboxRenderer.StepSun"/>);
    ///   • the weather at <see cref="Weather.Place"/> by the deck's rule (<see cref="Weather.UpdateWithoutView"/>), by
    ///     which every water steps its ice (WaterBody, <see cref="Weather.StepIce"/>) and its ice collider follows.
    /// FREEFALL_WEATHER_TRACE=seconds logs the clock, the sun, the weather and the most frozen waters that often.
    /// Docs: atmospheric_effects/weather.md "On a dedicated server".
    /// </summary>
    [UpdateBefore(typeof(WaterBodySystem))]
    public sealed class UnseenWorldSystem : EntitySystem
    {
        protected internal override void Initialize() => Enabled = !Engine.IsClient;

        public override void Update()
        {
            var terrains = ComponentCache<TerrainRenderer>.All;
            for (int i = 0; i < terrains.Count; i++)
                terrains[i].KeepUpWithoutDraw();

            SkyboxRenderer.StepSun();
            Weather.UpdateWithoutView(Weather.Place);

            if (TraceSeconds > 0) Trace();
        }

        // ── FREEFALL_WEATHER_TRACE ──

        private static readonly double TraceSeconds =
            double.TryParse(Environment.GetEnvironmentVariable("FREEFALL_WEATHER_TRACE"), NumberStyles.Float,
                            CultureInfo.InvariantCulture, out double seconds) && seconds > 0 ? seconds : 0;

        private double _sinceTrace = double.MaxValue;
        private readonly WaterBody?[] _mostFrozen = new WaterBody?[3];

        private void Trace()
        {
            _sinceTrace += Time.Delta;
            if (_sinceTrace < TraceSeconds) return;
            _sinceTrace = 0;

            var sun = SkyboxRenderer.CurrentSunDirection;
            var place = Weather.Place;
            float ground = place.Y;
            var terrains = ComponentCache<TerrainRenderer>.All;
            if (terrains.Count > 0) ground = terrains[0].GetHeight(place);
            var at = new Vector3(place.X, ground, place.Z);

            // The waters with ice, and the three with the most
            var waters = ComponentCache<WaterBody>.All;
            int frozen = 0;
            Array.Clear(_mostFrozen);
            for (int i = 0; i < waters.Count; i++)
            {
                var water = waters[i];
                float ice = water.Ice;
                if (ice <= 0.001f) continue;
                frozen++;
                for (int k = 0; k < _mostFrozen.Length; k++)
                {
                    if (_mostFrozen[k] != null && _mostFrozen[k]!.Ice >= ice) continue;
                    for (int j = _mostFrozen.Length - 1; j > k; j--) _mostFrozen[j] = _mostFrozen[j - 1];
                    _mostFrozen[k] = water;
                    break;
                }
            }
            var line = new System.Text.StringBuilder();
            line.Append(CultureInfo.InvariantCulture,
                $"[Weather] day {GameClock.Day} {GameClock.TimeOfDay:0.000} h, sun ({sun.X:0.0000}, {sun.Y:0.0000}, {sun.Z:0.0000}) " +
                $"{MathF.Asin(Math.Clamp(sun.Y, -1f, 1f)) * 180f / MathF.PI:0.00}° up; at ({place.X:0}, {ground:0}, {place.Z:0}): " +
                $"falls {Weather.Precipitation:0.000} (deck {Clouds.Settings.Coverage:0.00} coverage, {Clouds.Settings.Thickness:0} m from " +
                $"{Clouds.Settings.Base:0} m), snow share {Weather.SnowShareAt(ground, Weather.FreezingLevelAt(at)):0.00} under a freezing " +
                $"level of {Weather.FreezingLevelAt(at):0} m, laid {Weather.SnowLaid:0.000}, snow cover {Weather.SnowCover:0.00}; " +
                $"ice on {frozen} of {waters.Count} waters");
            foreach (var water in _mostFrozen)
            {
                if (water == null) continue;
                var (level, holding, inScene) = water.IceCollider;
                line.Append(CultureInfo.InvariantCulture,
                    $", '{water.Entity?.Name}' {water.Ice:0.0000} (collider at {level:0.00}, {holding} cells hold{(inScene ? "" : ", out of the scene")})");
            }
            Debug.LogAlways(line.ToString());
        }
    }
}
