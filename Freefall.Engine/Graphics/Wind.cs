using System;
using System.Numerics;

namespace Freefall.Graphics
{
    /// <summary>
    /// The wind vegetation sways in, the weather's particles drift in and the clouds are carried by. Grass cards, blade
    /// clumps, flowers and trees read it from the scene constants (WindDirection, WindStrength, WindPhase, WindOffset in
    /// common.fx). Its direction is never authored (user, 2026-10-19): it wanders with the game time
    /// (<see cref="Base.GameClock"/>, <see cref="GeneratedHeading"/>), turned by the climate's weather systems
    /// (<see cref="Turn"/>: it backs as a low comes and veers as it goes), the same for the clouds and the ground. Its
    /// speed is the weather's: EnvironmentController sets <see cref="Speed"/> from the climate (which raises and drops it
    /// by itself, apart from the sky) or from a preset that overrides it; without one it is a light breeze. The sea trails
    /// it (<see cref="SeaState"/>). Settings › Wind can override it for tuning.
    /// </summary>
    public static class Wind
    {
        /// <summary>The breeze when no EnvironmentController sets the wind (m/s).</summary>
        public const float DefaultSpeed = 3.58f;

        /// <summary>The weather's wind speed (m/s).</summary>
        public static float Speed = DefaultSpeed;

        /// <summary>
        /// The climate's turn of the heading (radians), on top of <see cref="GeneratedHeading"/>: its weather systems'
        /// veer (Assets.Climate). EnvironmentController sets it every frame, 0 without a climate.
        /// </summary>
        public static float Turn;

        /// <summary>Where the wind blows this frame (xz, unit), smooth: the clouds drift with it.</summary>
        public static Vector2 GeneratedDirection { get; private set; } = Vector2.Normalize(new Vector2(2f, 1f));

        // The direction the ground's wind uses: the generated one in whole degrees, so the ocean's wind sea (whose initial
        // spectrum is rebuilt when the wind changes) is rebuilt once a degree, not every frame. Its speed in steps for the
        // same reason: a change of weather turns it for many minutes
        private static Vector2 _steppedDirection = GeneratedDirection;
        private const float SpeedStep = 0.25f;

        /// <summary>World-space wind velocity (m/s); only its horizontal part is used.</summary>
        public static Vector3 Velocity => new Vector3(_steppedDirection.X, 0f, _steppedDirection.Y) * (MathF.Round(Speed / SpeedStep) * SpeedStep);

        /// <summary>The wind in effect: Settings › Wind override when it is on, else <see cref="Velocity"/>.</summary>
        public static Vector3 Current
        {
            get
            {
                var settings = Engine.Settings;
                if (settings == null || !settings.OverrideWind) return Velocity;
                float rad = settings.OverrideWindDirection * (MathF.PI / 180f);       // 0 = +x, 90 = +z
                return new Vector3(MathF.Cos(rad), 0f, MathF.Sin(rad)) * settings.OverrideWindStrength;
            }
        }

        /// <summary>
        /// What the weather adds to the steady wind near the ground (xz, m/s): a storm's outflow and the gusts
        /// (<see cref="Weather"/>). Vegetation and the weather's particles take it (<see cref="Local"/>); the ocean's wind
        /// sea keeps the steady wind (<see cref="Current"/>): a sea does not follow a gust, and its spectrum is rebuilt
        /// whenever its wind changes.
        /// </summary>
        public static Vector2 Gust;

        /// <summary>The wind near the ground with its gusts: <see cref="Current"/> plus <see cref="Gust"/> (no gusts while
        /// the Settings › Wind override is on: tuning wants the wind it sets).</summary>
        public static Vector3 Local
        {
            get
            {
                var v = Current;
                var settings = Engine.Settings;
                if (settings != null && settings.OverrideWind) return v;
                return new Vector3(v.X + Gust.X, 0f, v.Z + Gust.Y);
            }
        }

        /// <summary>The speed of <see cref="Local"/> (m/s).</summary>
        public static float LocalStrength
        {
            get
            {
                var v = Local;
                return MathF.Sqrt(v.X * v.X + v.Z * v.Z);
            }
        }

        /// <summary>Horizontal unit vector <see cref="Local"/> blows towards; zero in a calm.</summary>
        public static Vector3 LocalDirection
        {
            get
            {
                var v = Local;
                float s = MathF.Sqrt(v.X * v.X + v.Z * v.Z);
                return s > 1e-3f ? new Vector3(v.X / s, 0f, v.Z / s) : Vector3.Zero;
            }
        }

        // ── The wind by place ──
        //
        // Everything above is the wind at the camera. Until 2026-11-30 it was the wind everywhere: every ship, the player's
        // and the NPC captains', sailed in the wind of the camera's land (a ship off the Storm Isle in the fens' wind while
        // the player stood in the fens), and a land's wind could not be calmed without becalming its sea. A place's wind is
        // the camera's, as much windier or calmer as the climates there and the open sea round it make it: the same
        // heading everywhere (the world's weather systems turn it), so at the camera it is the camera's to the last digit
        // whatever a held preset, a zone or a running change makes of it there.

        // The climates' winds this frame over the land and over the sea (m/s), in ClimateMap.Climates' order ([0] the
        // world's), and what they make at the camera; none while no climate drives the weather
        private static float[] _landWinds = new float[1], _seaWinds = new float[1];
        private static int _places;
        private static float _cameraPlaceWind = 1f;
        private static Vector3 _camera;
        // The camera's gusts and a storm's outflow are known only round it: all of them within GustNear (m), none past
        // GustFar, where a place has its steady wind
        private const float GustNear = 400f, GustFar = 1500f;
        // The most a place's wind may be (m/s): a climate's own cap
        private const float MostAtPlace = 28f;

        /// <summary>
        /// The climates' winds at this game time over the land and over the open sea (m/s), in
        /// <see cref="ClimateMap.Climates"/>' order ([0] the world's; one entry without a map), and where the camera is.
        /// EnvironmentController, every frame it drives the weather from a climate.
        /// </summary>
        public static void SetPlaces(ReadOnlySpan<float> land, ReadOnlySpan<float> sea, Vector3 camera)
        {
            int count = Math.Min(land.Length, sea.Length);
            if (count == 0)
            {
                ClearPlaces();
                return;
            }
            if (_landWinds.Length < count)
            {
                _landWinds = new float[count];
                _seaWinds = new float[count];
            }
            land[..count].CopyTo(_landWinds);
            sea[..count].CopyTo(_seaWinds);
            _camera = camera;
            _places = count;
            _cameraPlaceWind = PlaceWind(camera);
        }

        /// <summary>No climate drives the weather: every place has the camera's wind.</summary>
        public static void ClearPlaces() => _places = 0;

        /// <summary>
        /// The steady wind at a place (xz, m/s): <see cref="Current"/>, as much windier or calmer as the climates there
        /// (<see cref="ClimateMap"/>) and the open sea round it (Components.OceanRenderer.OpenSeaAround: each climate's
        /// <see cref="Assets.Climate.SeaWindiness"/> out on the water) make it than the camera's place. What a ship sails
        /// by. The camera's own wherever no climate drives the weather or Settings › Wind overrides it.
        /// </summary>
        public static Vector3 At(Vector3 place) => Current * Ratio(place);

        /// <summary>
        /// <see cref="At"/> with the gusts and a storm's outflow (<see cref="Gust"/>, as much stronger as the place's wind),
        /// which are known only round the camera: all of them within 400 m of it, none past 1.5 km. What a ship's sails
        /// fill with; <see cref="Local"/> at the camera.
        /// </summary>
        public static Vector3 LocalAt(Vector3 place)
        {
            var settings = Engine.Settings;
            if (settings != null && settings.OverrideWind) return Current;
            float ratio = Ratio(place);
            var v = Current * ratio;
            float dx = place.X - _camera.X, dz = place.Z - _camera.Z;
            float near = _places == 0 ? 1f
                : 1f - SmoothStep(GustNear * GustNear, GustFar * GustFar, dx * dx + dz * dz);
            float gust = ratio * near;
            return new Vector3(v.X + Gust.X * gust, 0f, v.Z + Gust.Y * gust);
        }

        // How much windier a place is than the camera's: the climates' winds there over the camera's, kept under the cap
        private static float Ratio(Vector3 place)
        {
            if (_places == 0) return 1f;
            var settings = Engine.Settings;
            if (settings != null && settings.OverrideWind) return 1f;
            float ratio = PlaceWind(place) / MathF.Max(_cameraPlaceWind, 0.2f);
            float speed = Speed;
            return speed * ratio > MostAtPlace ? MostAtPlace / MathF.Max(speed, 1e-3f) : ratio;
        }

        // The climates' wind at a place: each one's, from its land's to its sea's by the open sea round it, by their shares
        private static float PlaceWind(Vector3 place)
        {
            int count = _places;
            float sea = Components.OceanRenderer.OpenSeaAround(place.X, place.Z);
            float wind = _landWinds[0] + (_seaWinds[0] - _landWinds[0]) * sea;
            if (count <= 1) return wind;
            Span<float> shares = stackalloc float[count];
            if (ClimateMap.SharesAt(place, shares) != count) return wind;
            float sum = 0f, blend = 0f;
            for (int k = 0; k < count; k++)
            {
                float share = shares[k];
                if (share <= 0f) continue;
                sum += share;
                blend += share * (_landWinds[k] + (_seaWinds[k] - _landWinds[k]) * sea);
            }
            return sum > 1e-4f ? blend / sum : wind;
        }

        private static float SmoothStep(float a, float b, float x)
        {
            float t = Math.Clamp((x - a) / (b - a), 0f, 1f);
            return t * t * (3f - 2f * t);
        }

        /// <summary>
        /// The wind's heading (radians, 0 = +x, π/2 = +z) at a game time: two smooth noises of the time, one turning it
        /// round over days, one swinging it by tens of degrees over a few hours. At hour 0 it starts near today's old
        /// fixed heading (2, 1). The same time gives the same wind everywhere (a reload, another machine).
        /// </summary>
        public static double GeneratedHeading(double gameHours)
            => 0.4636 + 2.6 * Noise(gameHours / 30.0) + 0.5 * Noise(gameHours / 5.0 + 37.0);

        // Smooth value noise, -1..1, 0 at x = 0
        private static double Noise(double x)
        {
            double i = Math.Floor(x), f = x - i;
            double u = f * f * (3.0 - 2.0 * f);
            return Lattice(i) + (Lattice(i + 1.0) - Lattice(i)) * u - Lattice(0.0);
        }

        private static double Lattice(double i)
        {
            ulong h = unchecked((ulong)(long)i * 0x9E3779B97F4A7C15UL);
            h ^= h >> 29; h = unchecked(h * 0xBF58476D1CE4E5B9UL); h ^= h >> 32;
            return (h & 0xFFFFFF) / (double)0xFFFFFF - 0.5;
        }

        /// <summary>
        /// Phase of the sway and flutter: the integral of their speed, which rises with the wind, so a change of
        /// strength never makes the vegetation jump.
        /// </summary>
        public static float Phase { get; private set; }

        /// <summary>
        /// How far the air has moved (m, horizontal), wrapped every <see cref="OffsetPeriod"/>: the gust pattern
        /// (GustPattern in common.fx) scrolls by it, so gusts roll downwind and a turning wind only turns where the
        /// pattern goes. A wave over dot(position, direction) instead raced through hundreds of radians whenever a
        /// preset transition turned the wind, ~1800 m from the origin on Eldermoor.
        /// </summary>
        public static Vector2 Offset { get; private set; }

        /// <summary>The gust noise repeats every this many metres (its lattices wrap), so the offset's wrap is invisible.</summary>
        public const float OffsetPeriod = 200f;

        public static float Strength
        {
            get
            {
                var v = Current;
                return MathF.Sqrt(v.X * v.X + v.Z * v.Z);
            }
        }

        /// <summary>Horizontal unit vector the wind blows towards; zero in a calm.</summary>
        public static Vector3 Direction
        {
            get
            {
                var v = Current;
                float s = MathF.Sqrt(v.X * v.X + v.Z * v.Z);
                return s > 1e-3f ? new Vector3(v.X / s, 0f, v.Z / s) : Vector3.Zero;
            }
        }

        /// <summary>Once per frame (Engine.Tick).</summary>
        public static void Advance(float delta)
        {
            double heading = GeneratedHeading(Base.GameClock.Hours) + Turn;
            GeneratedDirection = new Vector2((float)Math.Cos(heading), (float)Math.Sin(heading));
            double stepped = Math.Round(heading * (180.0 / Math.PI)) * (Math.PI / 180.0);
            _steppedDirection = new Vector2((float)Math.Cos(stepped), (float)Math.Sin(stepped));

            // The vegetation's sway and gust pattern follow the wind with its gusts
            var v = Local;
            Phase += delta * (0.8f + 0.12f * LocalStrength);
            if (Phase > 10000f) Phase -= 10000f * MathF.Floor(Phase / 10000f);   // keep float precision; the waves don't line up at the wrap, which is rare and brief

            var o = Offset + new Vector2(v.X, v.Z) * delta;
            Offset = new Vector2(o.X - OffsetPeriod * MathF.Floor(o.X / OffsetPeriod), o.Y - OffsetPeriod * MathF.Floor(o.Y / OffsetPeriod));
        }
    }
}
