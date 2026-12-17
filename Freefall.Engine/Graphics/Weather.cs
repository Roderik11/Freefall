using System;
using System.Numerics;
using Vortice.Direct3D12;
using Vortice.DXGI;

namespace Freefall.Graphics
{
    /// <summary>
    /// The weather at the camera, made by the clouds (WEATHER_PLAN.md stage 1). Nothing here is authored: a preset gives
    /// the clouds and the freezing level, and the clouds decide where it rains or snows.
    ///   • A precipitation map round the camera (clouds_cs.hlsl CSPrecipitation, <see cref="MapTexels"/>² texels of
    ///     <see cref="MapTexel"/> m, RG16F: the rate, hail): what reaches the ground at each place, from the cloud column
    ///     over it (a deep deck whose top reaches the ice rains or snows; fair-weather cumulus and a thin overcast do not)
    ///     and from the storm cells' rain shafts (showers; hail in the cores of the heaviest), the same shafts the march draws.
    ///   • Its value at the camera (CSPrecipitationProbe) comes back to the CPU a few frames late and is eased in over a
    ///     few seconds: <see cref="Rain"/>, <see cref="Snow"/> and <see cref="Hail"/> (1 = heavy) drive the weather emitters
    ///     (EnvironmentController), split by the freezing level (<see cref="CloudSettings.FreezingLevel"/>): snow above it,
    ///     sleet in the <see cref="MeltDepth"/> under it, rain below.
    ///   • The wind: the raining cells' outflow (Clouds.StormOutflow) and gusts that grow with the rain, in
    ///     <see cref="Wind.Gust"/>.
    /// Without volumetric clouds the deck's rule is applied to the preset's clouds as a whole (no breaks, no showers).
    /// Docs: .agent/knowledge/atmospheric_effects/weather.md.
    /// </summary>
    public static class Weather
    {
        public const int MapTexels = 128;               // clouds_cs.hlsl: the map's texels each way
        public const float MapTexel = 32f;              // m: the map spans 4 km
        public const float MeltDepth = 300f;            // m under the freezing level over which falling snow melts into rain

        // The deck's rule (clouds_cs.hlsl PRECIP_*): a column precipitates when its cloud is deep and its top reaches the ice
        private const float IceLift = 1000f, IceRange = 1500f, DepthMin = 500f, DepthFull = 2000f;
        private const float EaseSeconds = 4f;           // rain sets in and stops over a few seconds, not in a frame
        private const int FrameCount = 3;

        /// <summary>What falls at the camera (eased; 1 = heavy, the emitters' EmitRate), all kinds together.</summary>
        public static float Precipitation { get; private set; }

        /// <summary>The part of it that falls as rain, as snow, and the hail (0..~1).</summary>
        public static float Rain { get; private set; }
        public static float Snow { get; private set; }
        public static float Hail { get; private set; }

        /// <summary>0..1: how much of the precipitation at the camera's height falls as snow.</summary>
        public static float SnowShare { get; private set; }

        /// <summary>
        /// 0..1: how much of what falls at <paramref name="height"/> (m above sea level) is snow: all of it over the
        /// freezing level, none under its <see cref="MeltDepth"/>, sleet in between.
        /// </summary>
        public static float SnowShareAt(float height) => SnowShareAt(height, Clouds.Settings.FreezingLevel);

        /// <summary>As <see cref="SnowShareAt(float)"/>, for a freezing level given (m above sea level).</summary>
        public static float SnowShareAt(float height, float freezingLevel) =>
            Math.Clamp((height - (freezingLevel - MeltDepth)) / MeltDepth, 0f, 1f);

        /// <summary>
        /// The freezing level at a place (m above sea level): its climate's (ClimateMap: the biomes' climates by where
        /// they lie), the camera's where no biome names one. Any thread.
        /// </summary>
        public static float FreezingLevelAt(Vector3 place) => ClimateMap.FreezingLevelAt(place);

        /// <summary>
        /// How much snow lies at a place whose freezing level is <paramref name="freezingLevel"/> (0..1), of
        /// <paramref name="laid"/>, what the weather has laid of late (0..1): it stands at <paramref name="standsAt"/>
        /// (the place's climate's: Climate.StandingSnow, ClimateMap.StandingAt) from
        /// <see cref="StandsOver"/> metres above the freezing level and gives out down to <see cref="LingersUnder"/> below
        /// it (a cold land is white whatever fell lately; on a mountain the line climbs and sinks with the season and the
        /// spells), and what was laid lies on top where what falls there is snow, up to the full cover. climate.hlsli
        /// SnowLying is the same.
        /// </summary>
        public static float SnowLying(float height, float freezingLevel, float laid, float standsAt = StandsAt)
        {
            float standing = standsAt * SmoothStep(-LingersUnder, StandsOver, height - freezingLevel);
            float cold = Math.Clamp(2f * SnowShareAt(height, freezingLevel), 0f, 1f);
            // The fresh snow on top of what stands, filling what that left open: a fall shows from its first minute
            return standing + (1f - standing) * laid * cold;
        }

        /// <summary>Metres over the freezing level at which the standing snow is whole (climate.hlsli SNOW_STANDS_OVER).</summary>
        public const float StandsOver = 250f;

        /// <summary>
        /// The cover the standing snow reaches where no climate says it (nothing drives the sky); with one it is the
        /// climate's own number, by place (Climate.StandingSnow, default this; ClimateMap.StandingAt). A solid cover in
        /// which the relief, the grass's tips and the trees' inner boughs still show, not the blanket of 1 that buries
        /// them. A snowfall lays the rest on top and it settles back (<see cref="SettleSeconds"/>). At 1 a cold land had
        /// nothing left for a fall to change (user, 2026-11-29: "so there is still some change happening when its
        /// actually snowing"); the dwarf lands at 0.7 were still "too much snow by default" and 0.4 "too low": their
        /// climate has 0.55.
        /// </summary>
        public const float StandsAt = 0.7f;

        /// <summary>
        /// Metres under the freezing level down to which some snow still lies (SNOW_LINGERS_UNDER): what lingers into
        /// the thaw. Wide on purpose: a cold land ends within a kilometre here, where the real one takes a hundred, so at
        /// 250 m the snow ended at a line 60 m wide along the biome's edge.
        /// </summary>
        public const float LingersUnder = 1000f;

        /// <summary>The most <see cref="SnowPatches"/> moves the freezing level (m; SNOW_PATCH_LEVEL).</summary>
        public const float PatchLevel = 500f;

        /// <summary>
        /// What the lie of the land does to where snow stays, as metres on the freezing level: patches some 200 m and
        /// 60 m across, so where the snow gives out it breaks into fields and patches instead of ending at a line.
        /// climate.hlsli SnowPatches is the same pattern: a step sounds as the ground under it shows.
        /// </summary>
        public static float SnowPatches(float x, float z) =>
            0.7f * PatchLevel * PatchNoise(x / 220f, z / 220f) + 0.3f * PatchLevel * PatchNoise(x / 60f + 37.3f, z / 60f + 37.3f);

        // Value noise over the plane, −1..1 (climate.hlsli ClimateNoise: the same hash of the same lattice)
        private static float PatchNoise(float x, float z)
        {
            float cx = MathF.Floor(x), cz = MathF.Floor(z);
            float tx = x - cx, tz = z - cz;
            tx = tx * tx * (3f - 2f * tx);
            tz = tz * tz * (3f - 2f * tz);
            int ix = (int)cx, iz = (int)cz;
            float a = PatchCorner(ix, iz), b = PatchCorner(ix + 1, iz), c = PatchCorner(ix, iz + 1), d = PatchCorner(ix + 1, iz + 1);
            float top = a + (b - a) * tx, bottom = c + (d - c) * tx;
            return top + (bottom - top) * tz;
        }

        private static float PatchCorner(int x, int z)
        {
            uint h = unchecked((uint)x * 0x9E3779B1u ^ (uint)z * 0x85EBCA77u);
            h ^= h >> 15; h = unchecked(h * 0x2C1B3C6Du); h ^= h >> 12; h = unchecked(h * 0x297A2D39u); h ^= h >> 15;
            return (h & 0xFFFFFFu) / 16777215f * 2f - 1f;
        }

        /// <summary>
        /// How much snow lies at a place (0..1; its y is the ground's height there): by its own climate's freezing level
        /// (<see cref="SnowLying"/>), not the camera's; Settings › OverrideWeatherSurfaces sets it for every place. What
        /// the decal pass shows there on open ground. Any thread.
        /// </summary>
        public static float SnowCoverAt(Vector3 place)
        {
            var settings = Engine.Settings;
            if (StandingOnly) return SnowLying(place.Y, PatchedLevelAt(place), 0f, ClimateMap.StandingAt(place));
            if (settings != null && settings.OverrideWeatherSurfaces) return Math.Clamp(settings.OverrideSnowCover, 0f, 1f);
            return SnowLying(place.Y, PatchedLevelAt(place), _snow, ClimateMap.StandingAt(place));
        }

        // The freezing level at a place with the snow's patches on it, as climate.hlsli SnowCoverAt takes it
        private static float PatchedLevelAt(Vector3 place)
        {
            float level = FreezingLevelAt(place);
            float over = place.Y - level;
            if (over > -LingersUnder - PatchLevel && over < StandsOver + PatchLevel)
                level += SnowPatches(place.X, place.Z);
            return level;
        }

        /// <summary>
        /// What the weather has laid of late round the camera (0..1), before the place's own cold is asked: with
        /// <see cref="SnowUniform"/> off the shaders make <see cref="SnowLying"/> of it per place (climate.hlsli).
        /// </summary>
        public static float SnowLaid { get; private set; }

        /// <summary>The snow cover is set by hand (Settings › OverrideWeatherSurfaces): <see cref="SnowLaid"/> is it, everywhere.</summary>
        public static bool SnowUniform { get; private set; }

        /// <summary>
        /// While true the surfaces show only what the land holds: each place's standing snow by its own climate
        /// (<see cref="SnowLying"/> with nothing laid), none of the wetness, puddles, rain or fresh snow the weather of the
        /// moment put down, and Settings › OverrideWeatherSurfaces is ignored. For the world map's bake, which draws the
        /// land and not the hour's weather: a snowy highland stays white on the map, a shower leaves no wet streets. Set and
        /// cleared by whoever needs it; the next weather update takes it.
        /// </summary>
        public static bool StandingOnly;

        /// <summary>
        /// Snow may lie somewhere in the world now: the weather has laid some, or some ground is over its place's
        /// freezing level (ClimateMap.CoolestNow against the highest ground). False = what draws the snow can rest.
        /// </summary>
        public static bool SnowAnywhere { get; private set; }

        /// <summary>
        /// The haze the falling rain and snow make of the air: extinction per km at the ground, which Atmosphere adds to
        /// the aerosols (their ~1.2 km scale height fills the air under the cloud base, their forward phase suits drops and
        /// flakes, and every pass's fog, the sky and the sun's light take it). Visibility is 3.9 / extinction: heavy rain
        /// ~1.3 km, heavy snow ~400 m (flakes scatter ~5× what drops of the same water do); light falls already show (the
        /// rate's 0.63 power, as Marshall-Palmer's for rain). In 0.02 steps, so the atmosphere's tables are made again only
        /// when it changes a step. Before it, a downpour or a snowstorm left the air as clear as a dry day (user, 2026-10-23).
        /// </summary>
        public static float HazeKm { get; private set; }

        private const float RainHazeKm = 3f, SnowHazeKm = 10f, HailHazeKm = 1f;

        /// <summary>The wind near the ground (m/s) at which it starts to lift dust off a dusty land, and at which it blows a
        /// full storm (sand starts to move at ~8 m/s; a severe sandstorm is a gale). From 6 to 18 the Arid Climate's own
        /// wind (6 m/s then) kept the badlands in a sandstorm 18 % of a game year ("we cant leave the biome like this all
        /// the time", user); with these and its wind at 4.5, 3 %, sand moving 14 % (weather.md §6d).</summary>
        public const float DustFrom = 8f, DustFull = 22f;

        /// <summary>
        /// Dust: how much the wind lifts off the land under the camera, 0..1: the land's dust (Climate.Dust by the climates'
        /// shares there, <see cref="ClimateMap.DustAt"/>) × the wind near the ground (<see cref="Wind.Local"/>, gusts and
        /// all) from <see cref="DustFrom"/> to <see cref="DustFull"/> m/s, smoothly, on dry ground: wet ground, lying snow
        /// and anything falling hold it; × <see cref="Storm"/>, so only in a storm. The fog volume draws it streaming over
        /// the ground and billowing up to a few tens of metres (volumetric_fog_cs.hlsl); its storm in the whole air is
        /// <see cref="DustHazeKm"/>.
        /// </summary>
        public static float DustLift { get; private set; }

        /// <summary>
        /// How much of a storm the weather lets loose, 0..1 (EnvironmentPreset.Storm: a climate's storm bursts,
        /// Climate.StormAt; a held preset's 1): below 1 what falls is held under <see cref="BetweenStorms"/> rising to all
        /// of it at 1, hail falls by it and the dust lifts by it. 1 where nothing drives the weather, as before 2026-12-05.
        /// </summary>
        public static float Storm = 1f;

        /// <summary>A storm's squall (m/s, EnvironmentPreset.Squall): added along the wind near the ground with the gusts
        /// (<see cref="Wind.Gust"/>), so round the camera only, as they are.</summary>
        public static float Squall;

        /// <summary>The most that falls between storms (a rate, 1 a downpour): moderate rain or snow under a deep low,
        /// light under a thin deck as before.</summary>
        public const float BetweenStorms = 0.3f;

        /// <summary>
        /// Sand streaming low over the ground on a windy day between storms, 0..1: the land's dust (as
        /// <see cref="DustLift"/>) × the wind near the ground from <see cref="StreamFrom"/> to <see cref="StreamFull"/> m/s,
        /// smoothly, on dry ground, × <see cref="StreamShare"/>. Only the fog volume's streaming sand, lower than a storm's
        /// (volumetric_fog_cs.hlsl DUST_STREAM_SCALE): no billows, no storm in the air (user, 2026-12-05: "Yes, a light
        /// stream", once the dust flew only in storms).
        /// </summary>
        public static float DustStream { get; private set; }

        /// <summary>The wind near the ground (m/s) at which sand starts to stream on a dusty land between storms, and at
        /// which the stream is as much as it gets (<see cref="StreamShare"/> of a storm's).</summary>
        public const float StreamFrom = 5f, StreamFull = 12f;

        /// <summary>A windy day's stream as a share of a storm's streaming sand.</summary>
        public const float StreamShare = 0.2f;

        /// <summary>The dust's colour at the camera (Climate.DustColor: the share of the light it scatters, per channel).</summary>
        public static Vector3 DustColor { get; private set; } = new(0.92f, 0.84f, 0.72f);

        /// <summary>
        /// The dust storm in the whole air: extinction per km at the ground, which Atmosphere adds to the aerosols as
        /// <see cref="HazeKm"/> is, but scattering only <see cref="DustColor"/> of it: the sky, the sun and the distance
        /// darken and turn ochre. <see cref="DustLift"/> eased over <see cref="DustEaseSeconds"/> (a storm comes up and
        /// dies down; the gusts are the near dust's) and squared, so a fresh wind leaves the air clear and a storm thick:
        /// 15 /km at full, ~260 m of visibility. In 0.02 steps, as HazeKm.
        /// </summary>
        public static float DustHazeKm { get; private set; }

        private const float DustStormKm = 15f, DustEaseSeconds = 20f;
        private static float _dustAir;

        /// <summary>
        /// What the near rain and snow emitters make of a heavy fall (rate 1): drops per m³ (EmitRate over the emitter's
        /// box area × its fall speed) and the fall speed (m/s, gravity over drag). EnvironmentController sets them from its
        /// emitters every frame; the far layers (PrecipitationLayers) hold as many drops and lean alike. Constants in the
        /// layers' shader held six to ten times the near rain, and went wrong with every retune of the emitters.
        /// </summary>
        public static float RainDensity { get; set; } = 6.5f;
        public static float RainFallSpeed { get; set; } = 8f;
        public static float SnowDensity { get; set; } = 10f;
        public static float SnowFallSpeed { get; set; } = 1f;

        /// <summary>
        /// The wind falling rain, snow and hail drift in, for something that falls at <paramref name="fallSpeed"/> m/s:
        /// the steady wind (not the gusts), at most 0.8 × the fall speed, as precipitation_layers_cs.hlsl leans the far
        /// field (it must: its cells fold past that). The near drops in the gusting wind, uncapped, fell almost sideways
        /// next to the far field's (user, 2026-10-23).
        /// </summary>
        public static Vector3 FallWind(float fallSpeed)
        {
            var w = Wind.Current;
            var flat = new Vector2(w.X, w.Z);
            float speed = flat.Length(), limit = 0.8f * MathF.Max(fallSpeed, 0f);
            if (speed > limit && speed > 1e-4f) flat *= limit / speed;
            return new Vector3(flat.X, 0f, flat.Y);
        }

        /// <summary>
        /// What the weather has left on the open surfaces round the camera (0..1), for the decal pass (decals_cs.hlsl):
        /// how wet they are (rising in the rain, ~25 s to soak in a storm), how full rain-filled puddles are (filling once
        /// the ground is soaked, ~1.5 minutes in a storm), how much snow lies (~2.5 minutes of a snowfall to cover).
        /// Once the rain stops they dry by evaporation: the sun on the ground and the wind speed it up (open ground ~1.7
        /// minutes at a sunny noon with a breeze, ~5 under overcast, ~10 on a still night; puddles four times as long);
        /// snow melts where it is warmer than the freezing level, faster in sun and rain. Real seconds, not game time.
        /// What falls is split into rain and snow at the ground under the camera, not at the camera: until 2026-10-27 a
        /// camera flown over the freezing level laid snow on ground where it rained. Settings › OverrideWeatherSurfaces
        /// sets them by hand. <see cref="SnowCover"/> is the snow on the ground under the camera, by that place's own
        /// climate (<see cref="SnowCoverAt"/>): the standing snow of a cold land and what the weather laid.
        /// </summary>
        public static float SurfaceWetness { get; private set; }
        public static float PuddleFill { get; private set; }
        public static float SnowCover { get; private set; }

        /// <summary>The wind near the ground (m/s) at which it starts to lift lying snow, and at which it lifts all it can.</summary>
        public const float DriftFrom = 4f, DriftFull = 14f;

        /// <summary>
        /// Blowing snow: how much lying snow the wind lifts and drives along round the camera, 0..1: the snow cover under
        /// the camera (<see cref="SnowCover"/>) × the wind near the ground (<see cref="Wind.Local"/>) from
        /// <see cref="DriftFrom"/> to <see cref="DriftFull"/> m/s, smoothly. Snow need not be falling: a gale over old snow is a
        /// ground blizzard. The fog volume draws it as a haze near the ground (volumetric_fog_cs.hlsl), the particles'
        /// SnowEdge shape as plumes off the edges the wind blows over (an EnvironmentController's PlumeEmitter). Streamers
        /// painted on the snow were tried and dropped: on the surface they read as paint. Docs: atmospheric_effects/weather.md §3.
        /// </summary>
        public static float SnowDrift
        {
            get
            {
                var w = Wind.Local;
                float speed = MathF.Sqrt(w.X * w.X + w.Z * w.Z);
                float t = Math.Clamp((speed - DriftFrom) / (DriftFull - DriftFrom), 0f, 1f);
                return Math.Clamp(SnowCover, 0f, 1f) * t * t * (3f - 2f * t);
            }
        }

        /// <summary>
        /// How much snow has fallen on the ground under the camera since start, 1 per FallenSeconds of the heaviest snow
        /// (what laid SnowCover 0 → 1 until the cover was sped up); only grows. A footprint keeps the value it was made at,
        /// and fills with what falls after it (decals_cs.hlsl: Print).
        /// </summary>
        public static float SnowFallen { get; private set; }

        /// <summary>
        /// The way the wind laid the snow that lies (xz, unit): the steady wind's (<see cref="Wind.Current"/>) while no snow
        /// lies, held while it does, since lying snow does not turn with the wind. The drifts on the ice run along it
        /// (water.fx).
        /// </summary>
        public static Vector2 SnowLaidAlong { get; private set; }

        /// <summary>
        /// One step of a water's ice (0..1, WaterBody.Ice: water.fx draws it, its collider carries the walker) at the height
        /// of its surface, once per weather update (<see cref="UpdatedTick"/>): it grows while more than half of what falls
        /// there would be snow, from open water to the deepest still water frozen over in <see cref="FreezeSeconds"/>, and
        /// thaws where it is warmer, faster in sun and rain. Where it is enough for a place depends on the water there
        /// (<see cref="IceThickness"/>): shallow before deep, still before flowing. Each water by its own height: until
        /// 2026-10-27 one ice for all of them grew while it froze at the camera, and the editor's camera over 3350 m froze
        /// every lake on a Clear Day ("lakes shouldnt take the temperature from the camera position", user).
        /// </summary>
        public static float StepIce(float ice, Vector3 place, bool first = false)
        {
            // By the climate of its own place (ClimateMap): a lake in a cold land freezes while the camera stands in a
            // warm one. Where it freezes the ice stands at its climate's StandingIce (1 by default: frozen over, as a
            // winter always froze it), and what the weather has laid of fresh snow freezes the rest, as it lies on top
            // of the standing snow (SnowLying). With every cold land's waters at 1 they were shut for good ("now all the
            // lakes in dwarf biome are frozen by default", user, 2026-11-29): a climate with less keeps its lakes open
            // in the middle and its rivers in their current until a snowfall, and they open again as that settles.
            // A water's first step finds it as the cold has left it, since a land that is always cold did not start to
            // freeze when the scene loaded
            float share = SnowShareAt(place.Y, FreezingLevelAt(place));
            float target = 0f;
            if (share > 0.5f)
            {
                float standing = ClimateMap.StandingIceAt(place);
                target = standing + (1f - standing) * _snow;
            }
            if (first) return target;
            if (ice < target) return MathF.Min(ice + _dt / FreezeSeconds, target);
            // Down: a thaw where it is warm, faster in sun and rain; where it freezes only back to what stands
            float thawing = share < 0.5f ? (1f + 3f * Precipitation * (1f - share) + 2f * _sun) / ThawSeconds : 1f / ThawSeconds;
            return MathF.Max(ice - thawing * _dt, target);
        }

        /// <summary>The ice a water shows: its own, or Settings › OverrideIce while OverrideWeatherSurfaces is on.</summary>
        public static float ShownIce(float ice)
        {
            var settings = Engine.Settings;
            return settings != null && settings.OverrideWeatherSurfaces ? Math.Clamp(settings.OverrideIce, 0f, 1f) : ice;
        }

        /// <summary>Engine.TickCount of the last weather update: a water steps its ice once per update.</summary>
        public static int UpdatedTick => _updatedTick;

        /// <summary>
        /// The steps in which what follows a water's ice slowly takes it (its ice collider, WaterBody): not every frame.
        /// While it freezes, a step every FreezeSeconds × IceStep = 12 s.
        /// </summary>
        public const float IceStep = 0.05f;

        /// <summary>
        /// How thick the ice is (0..1; 0 = open water) at a place <paramref name="shore"/> of the way from the shore to the
        /// middle of its water (WaterBody's shore field: 0 at the shore, 1 the farthest from it) whose current runs at
        /// <paramref name="speed"/> m/s, at the ice amount <paramref name="ice"/>: one sheet growing out from the shore, the
        /// middle of a lake frozen over at 0.75; a current holds it off, slowing to nothing toward the banks, so a river
        /// freezes from its banks in and a fast one keeps an open channel. The sheet's edge is thin over 0.1 of the ice.
        /// water.fx WaterIceThickness is the same, with a jagged edge. Ice of <see cref="WalkableIce"/> or more carries a
        /// walker.
        /// </summary>
        public static float IceThickness(float ice, float shore, float speed) =>
            Math.Clamp((ice - IceNeeded(shore, speed)) / IceEdge, 0f, 1f);

        public const float WalkableIce = 0.6f;

        /// <summary>
        /// The ice level from which a place carries a walker (<see cref="IceThickness"/> reaches <see cref="WalkableIce"/>):
        /// fixed per place, so WaterBody works out its collider for every ice level once.
        /// </summary>
        public static float IceHoldsFrom(float shore, float speed) => IceNeeded(shore, speed) + IceEdge * WalkableIce;

        // The ice level at which the sheet reaches a place, and how much more it takes there to grow to its full thickness
        private static float IceNeeded(float shore, float speed) =>
            0.15f + 0.6f * shore + 0.4f * Math.Clamp(speed * shore / 2.5f, 0f, 1f);
        private const float IceEdge = 0.1f;

        // Seconds of the heaviest rain or snow to soak the ground, fill the puddles, cover it. Until 2026-10-24 60, 300 and
        // 600: a storm took minutes to make puddles and a snowfall a quarter of an hour to whiten the land ("nobody wants
        // to wait that long in a game", user). Drying, draining and melting kept their pace; footprints fill by
        // FallenSeconds, the cover's old pace, so they last as long as before
        private const float SoakSeconds = 15f, DrySeconds = 600f;
        private const float FillSeconds = 60f, DrainSeconds = 2400f;
        private const float CoverSeconds = 90f, MeltSeconds = 1200f, FallenSeconds = 600f;
        // Seconds a full fresh cover takes to settle into the standing snow once it stops falling
        private const float SettleSeconds = 1800f;
        // Seconds of frost to freeze the deepest still water over (1200 until 2026-10-24, sped up with the above), a third
        // slower than the snow covers the land: at 180 a lake was frozen and white before the land around it ("should be
        // in sync or a bit delayed", user). In the Snowfall preset a lake's edge starts at ~35 s, its middle is frozen
        // over at ~3.4 minutes, the land white at ~2.7. The thaw kept its pace
        private const float FreezeSeconds = 240f, ThawSeconds = 1800f;
        private const float SunLux = 60000f;    // lux of sun on level ground that counts as 1 (a clear noon gives ~1.4)
        private static float _wetness, _puddles, _snow;     // the weather's own, kept while the override is on
        private static float _sun, _dt;                     // the last update's, for the waters' ice steps
        private static float _ground, _groundShare;         // the ground under the camera, the snow share there

        /// <summary>The precipitation map (Texture2D RG16F: rate, hail; 0 = none yet) and the world xz of its corner.</summary>
        public static uint MapIndex => _mapValid ? _map!.BindlessIndex : 0u;
        public static Vector2 MapOrigin { get; private set; }

        private static RenderTexture2D? _map;
        private static ResourceStates _mapState = ResourceStates.Common;
        private static bool _mapValid;
        private static GraphicsBuffer? _probe;
        private static readonly GraphicsBuffer?[] _readback = new GraphicsBuffer?[FrameCount];
        private static readonly bool[] _written = new bool[FrameCount];
        private static int _kMap = -1, _kProbe = -1;
        private static Vector2 _originRelative;         // the map's corner relative to the camera (m)
        private static Vector4 _column;                 // at the camera: rate, hail, the column's cloud depth (m), its top (m)
        private static float _targetHail;
        private static int _updatedTick = -1;
        private static double _gustClock;

        /// <summary>
        /// Once per tick (Clouds.PrepareFrame, after the rain shafts are placed): read what the probe found a few frames
        /// ago, ease the camera's weather toward it, split it by the freezing level, and set the gusts.
        /// </summary>
        public static void Update(Vector3 cameraPos, bool cloudsActive)
        {
            if (_updatedTick == Engine.TickCount) return;
            // The sun on the ground as the sky lit it last frame: through the air and the clouds round the camera
            Step(cameraPos, cloudsActive, Daylight.SunIlluminance() * Daylight.SunHeight() / SunLux);
        }

        /// <summary>
        /// Once per tick on a dedicated server (Graphics.UnseenWorldSystem), which prepares no clouds for a view and has no
        /// camera: the weather at <paramref name="place"/> (<see cref="Place"/>) as a client without volumetric clouds has
        /// it, the deck's rule over the clouds as a whole (Clouds.Settings: the climate's weather there, as
        /// EnvironmentController blended it and the sky handed it on), split by the freezing level at the place's ground,
        /// with the sun on that ground under a clear sky. What the waters' ice steps by (<see cref="StepIce"/> once per
        /// update, <see cref="UpdatedTick"/>): until 2026-12-04 nothing stepped the weather on a server, so no lake froze
        /// or thawed there.
        /// </summary>
        public static void UpdateWithoutView(Vector3 place)
        {
            if (_updatedTick == Engine.TickCount) return;
            Step(place, cloudsActive: false, ClearSunOnGround(GroundUnder(place)));
        }

        /// <summary>
        /// Where the weather of the moment is taken: the main camera on a client. A dedicated server has none, so the first
        /// viewer (Vicinity.Viewers: every player is one), else the world's origin. Only what is one number for the world
        /// is this place's (what falls and has lain of late, the gusts, the sky's blend of the climates); what is by place
        /// stays by place: each water's cold (its climate's freezing level and standing ice), the snow that stands, the
        /// wind each ship sails by.
        /// </summary>
        public static Vector3 Place
        {
            get
            {
                if (Engine.IsClient) return Components.Camera.Main?.Position ?? Vector3.Zero;
                var viewers = Base.Vicinity.Viewers;
                for (int i = 0; i < viewers.Count; i++)
                    if (viewers[i] is { IsDestroyed: false } viewer) return viewer.WorldPosition;
                return Vector3.Zero;
            }
        }

        // The sun on level ground at a height under a clear sky, as Step counts it (1 = SunLux): the sun's light through the
        // air on its way down (the atmosphere's CPU copy of its transmittance) at its height in the sky. No clouds' shade,
        // which only a view's clouds measure
        private static float ClearSunOnGround(float ground)
        {
            var toSun = Components.SkyboxRenderer.CurrentSunDirection;
            if (toSun.Y <= 0f) return 0f;
            var lux = Atmosphere.Settings.SunIlluminance * Atmosphere.TransmittanceToLight(ground, toSun);
            return (0.2126f * lux.X + 0.7152f * lux.Y + 0.0722f * lux.Z) * toSun.Y / SunLux;
        }

        private static unsafe void Step(Vector3 cameraPos, bool cloudsActive, float sunOnGround)
        {
            _updatedTick = Engine.TickCount;
            float dt = Math.Clamp((float)Base.Time.Delta, 0f, 0.1f);
            var s = Clouds.Settings;

            // The map's window: snapped to its texels in world space so a camera move does not shimmer its edges
            var corner = new Vector2(
                MathF.Floor(cameraPos.X / MapTexel) * MapTexel - MapTexels / 2 * MapTexel,
                MathF.Floor(cameraPos.Z / MapTexel) * MapTexel - MapTexels / 2 * MapTexel);
            MapOrigin = corner;
            _originRelative = corner - new Vector2(cameraPos.X, cameraPos.Z);

            float target;
            if (cloudsActive)
            {
                int slot = Engine.FrameIndex % FrameCount;
                if (_written[slot] && _readback[slot] != null)
                {
                    var found = _readback[slot]!.ReadPtr<Vector4>();
                    _column = found[0];
                    Clouds.AtCamera = Math.Clamp(found[1].X, 0f, 1f);
                    Clouds.RoundCamera = Math.Clamp(found[1].Y, 0f, 1f);
                    Clouds.ShadeAtCamera = Math.Clamp(found[1].Z, 0f, 1f);
                }
                target = _column.X;
                _targetHail = _column.Y;
            }
            else
            {
                _mapValid = false;
                Clouds.AtCamera = Clouds.RoundCamera = Clouds.ShadeAtCamera = 0f;
                // The preset's deck as a whole: as deep as its coverage fills it, its top the layer's
                float depth = s.Enabled ? s.Thickness * SmoothStep(0.6f, 0.95f, s.Coverage) : 0f;
                target = DeckRate(depth, s.Base + s.Thickness, s.FreezingLevel);
                _targetHail = 0f;
                _column = new Vector4(target, 0f, depth, s.Base + s.Thickness);
            }

            // A downpour, a blizzard or hail only while a storm breaks (Storm): between storms no more than moderate
            float storm = Math.Clamp(Storm, 0f, 1f);
            target = MathF.Min(target, BetweenStorms + (1f - BetweenStorms) * storm);
            _targetHail *= storm;

            float ease = 1f - MathF.Exp(-dt / EaseSeconds);
            Precipitation += (target - Precipitation) * ease;
            Hail += (_targetHail - Hail) * ease;
            if (Precipitation < 1e-4f) Precipitation = 0f;
            if (Hail < 1e-4f) Hail = 0f;

            // Snow above the freezing level, rain under its melting layer, sleet (both) in between
            SnowShare = SnowShareAt(cameraPos.Y);
            Snow = Precipitation * SnowShare;
            Rain = Precipitation * (1f - SnowShare);
            Hail *= 1f - SnowShare;
            float haze = RainHazeKm * MathF.Pow(Rain, 0.63f) + SnowHazeKm * MathF.Pow(Snow, 0.63f) + HailHazeKm * Hail;
            HazeKm = MathF.Round(haze * 50f) / 50f;

            // What it leaves on the ground: rain soaks it and fills puddles once soaked; dry weather evaporates it, the faster
            // the more sun reaches the ground (its light, the clouds' shade included) and the stronger the wind (the two
            // terms of evaporation, crudely); snow builds a cover where it is cold enough and melts where it is not (sun and
            // rain melt it faster). Before 2026-10-22 evening drying took a fixed 15 minutes, puddles 40, whatever the
            // weather: a sunny noon after a storm stayed soaked (user: "the ground now seems to stay wet forever"). All by
            // what reaches the ground under the camera, rain or snow as it is there; the waters' ice by their own heights
            // (StepIce, from WaterBody)
            _ground = GroundUnder(cameraPos);
            var groundPlace = new Vector3(cameraPos.X, _ground, cameraPos.Z);
            float freezingHere = FreezingLevelAt(groundPlace);
            _groundShare = SnowShareAt(_ground, freezingHere);
            float rain = Precipitation * (1f - _groundShare), snow = Precipitation * _groundShare;
            float sun = Math.Clamp(sunOnGround, 0f, 1.5f);
            _sun = sun;
            _dt = dt;
            float evaporation = (1f + 3f * sun + 0.2f * MathF.Min(Wind.Strength, 15f)) * (1f - MathF.Min(rain * 5f, 1f));
            float wetting = rain / SoakSeconds, drying = evaporation / DrySeconds;
            _wetness = Math.Clamp(_wetness + (wetting - drying) * dt, 0f, 1f);
            float filling = _wetness > 0.6f ? rain / FillSeconds : 0f, draining = evaporation / DrainSeconds;
            _puddles = Math.Clamp(_puddles + (filling - draining) * dt, 0f, 1f);
            float covering = snow / CoverSeconds;
            SnowFallen += snow / FallenSeconds * dt;
            float melting = _groundShare < 0.5f ? (1f + 3f * rain + 2f * sun) / MeltSeconds : 0f;
            // Fresh snow settles once the fall stops: what it laid sinks back into the snow that stands by the cold
            // (SnowLying: StandsAt where it freezes), so the next fall shows again. Until 2026-11-29 it stayed for as long
            // as it froze
            float settling = (1f - MathF.Min(snow * 5f, 1f)) / SettleSeconds;
            _snow = Math.Clamp(_snow + (covering - melting - settling) * dt, 0f, 1f);
            var settings = Engine.Settings;
            bool standingOnly = StandingOnly;
            bool manual = settings != null && settings.OverrideWeatherSurfaces && !standingOnly;
            SurfaceWetness = standingOnly ? 0f : manual ? Math.Clamp(settings!.OverrideWetness, 0f, 1f) : _wetness;
            PuddleFill = standingOnly ? 0f : manual ? Math.Clamp(settings!.OverridePuddleFill, 0f, 1f) : _puddles;
            // The snow by place: what was laid, and the standing snow of wherever it is cold (SnowLying). The camera's
            // ground has SnowCover; the shaders make every place's own from SnowLaid (climate.hlsli)
            SnowUniform = manual;
            SnowLaid = standingOnly ? 0f : manual ? Math.Clamp(settings!.OverrideSnowCover, 0f, 1f) : _snow;
            SnowCover = manual ? SnowLaid
                               : SnowLying(_ground, PatchedLevelAt(groundPlace), SnowLaid, ClimateMap.StandingAt(groundPlace));
            SnowAnywhere = SnowLaid > 0.001f
                           || (!manual && ClimateMap.CoolestNow - PatchLevel < HighestGround() + LingersUnder);
            // Taken while no snow lies, then held: the ice's drifts followed the gusty wind near the ground, turned about
            // the world's origin, and slid to and fro across Lake Mere, 2 km out, with every gust (user, 2026-10-24)
            if (SnowCover < 0.005f || SnowLaidAlong == Vector2.Zero)
            {
                var current = Wind.Current;
                var laid = new Vector2(current.X, current.Z);
                SnowLaidAlong = laid.LengthSquared() > 1e-6f ? Vector2.Normalize(laid) : new Vector2(1f, 0f);
            }

            // Dust: the land's, lifted by the wind near the ground where it is dry (nothing in the map's bake, which shows
            // the land at rest). The colour in 1/64 steps, so crossing a land's edge remakes the atmosphere's tables a few
            // times, not every frame
            float land = ClimateMap.DustAt(groundPlace, out var dustColour);
            DustColor = new Vector3(MathF.Round(dustColour.X * 64f), MathF.Round(dustColour.Y * 64f),
                                    MathF.Round(dustColour.Z * 64f)) / 64f;
            var nearGround = Wind.Local;
            float nearSpeed = MathF.Sqrt(nearGround.X * nearGround.X + nearGround.Z * nearGround.Z);
            float lift = SmoothStep(DustFrom, DustFull, nearSpeed);
            float dry = (1f - SurfaceWetness) * (1f - Math.Clamp(SnowCover, 0f, 1f)) * (1f - MathF.Min(Precipitation * 4f, 1f));
            // Only land gives dust up: none over the open sea, whatever the wind there (Climate.SeaWindiness)
            float ashore = 1f - Components.OceanRenderer.OpenSeaAround(groundPlace.X, groundPlace.Z);
            DustLift = standingOnly ? 0f : land * lift * dry * ashore * storm;
            // Between storms a windy day's light stream of sand along the ground, never more than a storm's
            DustStream = standingOnly ? 0f : land * dry * ashore * StreamShare * SmoothStep(StreamFrom, StreamFull, nearSpeed);
            _dustAir += (DustLift - _dustAir) * (1f - MathF.Exp(-dt / DustEaseSeconds));
            if (_dustAir < 1e-4f) _dustAir = 0f;
            DustHazeKm = MathF.Round(DustStormKm * _dustAir * _dustAir * 50f) / 50f;

            // The wind: a storm's outflow, and gusts on the steady wind that grow with the rain (gust factor ~1.2 in fair
            // weather, ~1.6 in a downpour); a little sideways too, so a gust does not only push along one line
            _gustClock += dt;
            var outflow = cloudsActive ? Clouds.StormOutflow(cameraPos.Y) : Vector2.Zero;
            var steady = Wind.Current;
            var mean = new Vector2(steady.X, steady.Z) + outflow;
            float speed = mean.Length();
            var along = speed > 1e-3f ? mean / speed : Vector2.UnitX;
            var side = new Vector2(-along.Y, along.X);
            // A storm's squall along the wind, its gusts with it (Settings › Wind's override keeps the wind it sets)
            var squall = along * (settings != null && settings.OverrideWind ? 0f : MathF.Max(Squall, 0f));
            speed += squall.Length();
            float gustiness = 0.2f + 0.4f * MathF.Min(Precipitation, 1f);
            float surge = (float)(0.7 * Noise(_gustClock / 4.0) + 0.3 * Noise(_gustClock / 1.3 + 17.0)) * 2f;
            float sway = (float)Noise(_gustClock / 6.0 + 41.0);
            Wind.Gust = outflow + squall + along * (speed * gustiness * surge) + side * (speed * 0.15f * sway);
        }

        // The ground under the camera: the terrain's height there, or the camera's own where it is lower (a cave, a cellar)
        // or no terrain lies under it
        private static float GroundUnder(Vector3 cameraPos)
        {
            foreach (var terrain in Base.ComponentCache<Components.TerrainRenderer>.All)
            {
                var asset = terrain.Enabled ? terrain.Terrain : null;
                if (asset == null || terrain.Transform == null) continue;
                var local = cameraPos - terrain.Transform.Position;
                if (local.X < 0f || local.Z < 0f || local.X >= asset.TerrainSize.X || local.Z >= asset.TerrainSize.Y) continue;
                return MathF.Min(cameraPos.Y, terrain.GetHeight(cameraPos));
            }
            return cameraPos.Y;
        }

        // The highest any terrain's ground can be (its height range's top): over it no standing snow is looked for.
        // Without a terrain the camera's own height and a mountain's more
        private static float HighestGround()
        {
            float top = float.MinValue;
            foreach (var terrain in Base.ComponentCache<Components.TerrainRenderer>.All)
            {
                var asset = terrain.Enabled ? terrain.Terrain : null;
                if (asset == null || terrain.Transform == null) continue;
                top = MathF.Max(top, terrain.Transform.Position.Y + asset.MaxHeight);
            }
            return top > float.MinValue ? top : _ground + 3000f;
        }

        /// <summary>The deck's rule, as clouds_cs.hlsl PrecipitationAt applies it to a column: deep enough, and its top in
        /// the ice (over the freezing level by <see cref="IceLift"/>, the Bergeron process).</summary>
        internal static float DeckRate(float depth, float top, float freezingLevel)
            => Math.Clamp((top - freezingLevel - IceLift) / IceRange, 0f, 1f)
             * Math.Clamp((depth - DepthMin) / (DepthFull - DepthMin), 0f, 1f);

        /// <summary>
        /// Once per frame (Clouds.Render, after the bake): the map round the camera and the probe at the camera, then the
        /// probe's copy for the CPU. The scene constants (CloudParamsIdx) are bound for compute.
        /// </summary>
        public static void Render(ID3D12GraphicsCommandList list)
        {
            var cs = Clouds.Shader;
            EnsureResources(cs);
            var shaderRead = ResourceStates.NonPixelShaderResource | ResourceStates.PixelShaderResource;
            PixMarker.Begin(list, "Precipitation");

            if (_mapState != ResourceStates.UnorderedAccess)
            {
                list.ResourceBarrierTransition(_map!.Native, _mapState, ResourceStates.UnorderedAccess);
                _mapState = ResourceStates.UnorderedAccess;
            }
            SetConstants(cs, _kMap);
            SetConstants(cs, _kProbe);
            cs.Dispatch(_kMap, list, MapTexels / 8, MapTexels / 8, 1);
            list.ResourceBarrierTransition(_map!.Native, ResourceStates.UnorderedAccess, shaderRead);
            _mapState = shaderRead;
            _mapValid = true;

            _probe!.Transition(list, ResourceStates.UnorderedAccess);
            cs.Dispatch(_kProbe, list, 1, 1, 1);
            _probe.Transition(list, ResourceStates.CopySource);
            int slot = Engine.FrameIndex % FrameCount;
            list.CopyBufferRegion(_readback[slot]!.Native, 0, _probe.Native, 0, 32);
            _written[slot] = true;
            PixMarker.End(list);
        }

        private static void SetConstants(ComputeShader cs, int kernel)
        {
            cs.SetPushConstant(kernel, "TargetUAV", _map!.UavIndex);
            cs.SetPushConstant(kernel, "TargetWidth", MapTexels);
            cs.SetPushConstant(kernel, "PrecipProbeUAV", _probe!.UavIndex);
            cs.SetPushConstant(kernel, "PrecipOriginXBits", BitConverter.SingleToUInt32Bits(_originRelative.X));
            cs.SetPushConstant(kernel, "PrecipOriginZBits", BitConverter.SingleToUInt32Bits(_originRelative.Y));
            cs.SetPushConstant(kernel, "PrecipTexelBits", BitConverter.SingleToUInt32Bits(MapTexel));
        }

        private static void EnsureResources(ComputeShader cs)
        {
            if (_map != null) return;
            _kMap = cs.FindKernel("CSPrecipitation");
            _kProbe = cs.FindKernel("CSPrecipitationProbe");
            _map = new RenderTexture2D(Engine.Device, MapTexels, MapTexels, Format.R16G16_Float, randomWrite: true);
            _probe = GraphicsBuffer.CreateStructured<Vector4>(2, srv: false, uav: true);
            for (int i = 0; i < FrameCount; i++)
                _readback[i] = GraphicsBuffer.CreateReadback<Vector4>(2);
        }

        // Smooth value noise, -0.5..0.5
        private static double Noise(double x)
        {
            double i = Math.Floor(x), f = x - i;
            double u = f * f * (3.0 - 2.0 * f);
            return Lattice(i) + (Lattice(i + 1.0) - Lattice(i)) * u;
        }

        private static double Lattice(double i)
        {
            ulong h = unchecked((ulong)(long)i * 0x9E3779B97F4A7C15UL);
            h ^= h >> 29; h = unchecked(h * 0xBF58476D1CE4E5B9UL); h ^= h >> 32;
            return (h & 0xFFFFFF) / (double)0xFFFFFF - 0.5;
        }

        private static float SmoothStep(float a, float b, float x)
        {
            float t = Math.Clamp((x - a) / (b - a), 0f, 1f);
            return t * t * (3f - 2f * t);
        }

        /// <summary>For engine_stats.</summary>
        public static object Describe() => new
        {
            precipitation = Precipitation,
            rain = Rain,
            snow = Snow,
            hail = Hail,
            snowShare = SnowShare,
            hazeKm = HazeKm,        // the falling rain and snow's extinction per km (visibility 3.9 / it)
            // What the near emitters make of a heavy fall, which the far layers copy: drops per m³, fall speed (m/s)
            rainFall = new[] { RainDensity, RainFallSpeed },
            snowFall = new[] { SnowDensity, SnowFallSpeed },
            // By what reaches the ground under the camera (its height, the snow share there); each water's ice is its own
            // (WaterBody.Ice)
            // snowCover: on the ground under the camera, by its place's climate; snowLaid: what the weather laid of late;
            // snowAnywhere: some place may hold snow now (the decal pass's weather runs for it)
            surfaces = new { ground = _ground, groundSnowShare = _groundShare, wetness = SurfaceWetness, puddleFill = PuddleFill,
                             snowCover = SnowCover, snowLaid = SnowLaid, snowAnywhere = SnowAnywhere, snowFallen = SnowFallen },
            // What the probe measured at the camera (not eased): the rate, hail, the cloud column's depth and top (m)
            column = new { rate = _column.X, hail = _column.Y, depth = _column.Z, top = _column.W },
            cloudAtCamera = new { here = Clouds.AtCamera, around = Clouds.RoundCamera, shade = Clouds.ShadeAtCamera },
            freezingLevel = Clouds.Settings.FreezingLevel,
            bodies = BodyWeather.Describe(),    // the weather on characters and what they carry
            gust = new[] { Wind.Gust.X, Wind.Gust.Y },
            wind = new[] { Wind.Local.X, Wind.Local.Z },
            mapOrigin = new[] { MapOrigin.X, MapOrigin.Y },
        };
    }
}
