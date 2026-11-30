using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Numerics;
using Freefall.Assets;
using Freefall.Base;
using Freefall.Components;
using Vortice.DXGI;

namespace Freefall.Graphics
{
    /// <summary>
    /// Which climate rules where: the biomes' climates (<see cref="Biome.Climate"/>) laid over the terrain by their
    /// <see cref="BiomeStamp"/>s, as a map of <see cref="Texels"/>² over the terrain (64 m a texel at 16 km). Until
    /// 2026-11-29 a world had one climate and the snow lay by one number for the whole map (Weather.SnowCover): a snowy
    /// highland beside a desert could not be.
    ///
    /// Per texel it holds each climate's share (the world's climate, EnvironmentController.Climate, wherever no biome
    /// names one): the stamps in bake order, each laying its biome's climate over what lies under it, full inside its
    /// outline and fading over <see cref="Biome.ClimateFade"/> metres to either side of a line a quarter of that past
    /// where its paint is at half strength (Radius + half the Falloff outside the outline), the line pushed about by a
    /// slow noise so it is no offset copy of the outline. A Global stamp's climate lies everywhere (its filter is not
    /// asked).
    ///
    /// From the shares:
    ///   • the sky at the camera: <see cref="SharesAt"/>, by which EnvironmentController blends the climates' weather
    ///   • the freezing level at any place: every climate's is linear in the season and the spell, which are the
    ///     world's (Climate.FreezingLevelIn), so the shares' blend of the climates' winter and summer levels and spell
    ///     ranges is kept per texel, in arrays for the CPU (<see cref="FreezingLevelAt"/>: the waters' ice, Weather) and
    ///     in an RGBA16F texture for the shaders (climate.hlsli: <see cref="Srv"/>, <see cref="Rect"/>, <see cref="Now"/>:
    ///     the decal pass's snow, the grass it buries, the snow on the ice). <see cref="Now"/> carries the season, the
    ///     spell and what a held preset or a WeatherZone moves the camera's freezing level by, which moves every place's.
    /// Without a map (no biome names a climate, or the sky is not driven) every place has the camera's freezing level
    /// (Clouds.Settings.FreezingLevel), as before.
    ///
    /// Made again when a biome stamp, its spline, a Biome or a Climate changes or a scene has loaded (they say so:
    /// EngineMsg.StampChanged / SplineChanged, AssetDirty / AssetReloaded, SceneManager.Ready), on the main thread, at
    /// most every <see cref="RebakeSeconds"/> while something is dragged. Docs: atmospheric_effects/weather.md §6c.
    /// </summary>
    public static class ClimateMap
    {
        public const int Texels = 256;
        private const float RebakeSeconds = 0.3f;
        // The slow noise on a climate's edge: its cells' size (m) and how far it moves the line, as a share of the fade
        private const float WobbleMetres = 700f, WobbleShare = 0.35f;
        // How far past the paint's half-strength line a climate's fade is centred, as a share of the fade
        private const float ReachShare = 0.25f;

        // One bake: never changed once handed out, so workers read it without a lock (the waters' ice steps)
        private sealed class Field
        {
            public Vector2 Origin, Size;                // the terrain's rectangle in world xz
            public Climate[] Climates = [];             // [0] the world's
            public float[][] Shares = [];               // per climate, Texels² (they sum to 1 in every texel)
            public float[] Winter = [], Summer = [], Spells = [];   // the shares' blend of the climates' numbers
            public float[] Standing = [];               // ... and of how much snow stands (Climate.StandingSnow)
            public float[] Ice = [];                    // ... and of how frozen the waters stand (Climate.StandingIce)
            public float[] Dust = [];                   // ... and of how readily the wind lifts dust (Climate.Dust)
            public Vector3[] DustColor = [];            // the dust's colour, its lands' by their share of the dust
            public float MinWinter, MinSummer, MaxSpells;
        }

        // A stamp's shape, taken on the main thread
        private struct Shape
        {
            public int Climate;         // index into the climates
            public bool Global;
            public Vector2[]? Line;     // the spline in world xz (null: a circle round Centre)
            public bool Closed;
            public Vector2 Centre;
            public float Edge;          // metres outside the shape where its paint is at half strength
            public float Fade;
            public int Seed;
        }

        private static volatile Field? _field;
        private static Texture? _texture;
        private static Climate? _world;
        private static TerrainRenderer? _terrain;
        private static bool _dirty = true, _listening;
        private static double _bakedAt = double.NegativeInfinity;
        private static float _season = 1f, _spell, _shift;
        private static float _cameraLevel;
        private static bool _driven;
        private static float _bakeMs;
        private static int _bakes;

        /// <summary>
        /// The sky's driver has given this scene's climate its time (<see cref="SetNow"/> since the last scene load):
        /// what takes a first look at the cold (a water's ice, as the cold has left it) waits for it, since until then
        /// the freezing level is the last scene's.
        /// </summary>
        public static bool Settled => _driven;

        // Without a map: the camera's freezing level, as the sky's driver gave it this frame (the clouds' copy of it is a
        // frame older), or the clouds' when nothing drives the sky
        private static float Uniform => _driven ? _cameraLevel : Clouds.Settings.FreezingLevel;

        /// <summary>A map is made: some biome on the terrain names a climate.</summary>
        public static bool Active => _field != null;

        /// <summary>The climates it holds; [0] is the world's. Empty without a map.</summary>
        public static IReadOnlyList<Climate> Climates => _field?.Climates ?? [];

        /// <summary>
        /// The map for the shaders (Texture2D RGBA16F: winter level, summer level, spell range, and 1 + the cover the snow
        /// stands at; 0 = none).
        /// </summary>
        public static uint Srv => _field != null && _texture != null ? _texture.BindlessIndex : 0u;

        /// <summary>
        /// The map's rectangle: its corner's world x and z, and 1 / its size each way. Without a map its x is 1 + the cover
        /// the snow stands at everywhere (the world's climate's StandingSnow), which the shaders then take from here
        /// (climate.hlsli ClimateStandsAt): the rectangle has nothing else to say then.
        /// </summary>
        public static Vector4 Rect
        {
            get
            {
                var f = _field;
                return f == null ? new Vector4(1f + UniformStanding, 0f, 1f, 1f)
                                 : new Vector4(f.Origin.X, f.Origin.Y, 1f / f.Size.X, 1f / f.Size.Y);
            }
        }

        // Without a map: the cover the snow stands at, the world's climate's (Weather.StandsAt when nothing drives the sky)
        private static float UniformStanding => _world != null ? _world.StandingSnow : Weather.StandsAt;

        /// <summary>
        /// The cover the standing snow reaches at a place (0..1): its climates' StandingSnow by their shares; without a
        /// map the world's climate's. Any thread.
        /// </summary>
        public static float StandingAt(Vector3 place)
        {
            var f = _field;
            if (f == null) return UniformStanding;
            Texel(f, place, out int i00, out int i10, out int i01, out int i11, out float fx, out float fz);
            return Bilinear(f.Standing[i00], f.Standing[i10], f.Standing[i01], f.Standing[i11], fx, fz);
        }

        /// <summary>
        /// How frozen a water stands at a place where it freezes (0..1): its climates' StandingIce by their shares; without
        /// a map the world's climate's, and 1 when nothing drives the sky. Any thread.
        /// </summary>
        public static float StandingIceAt(Vector3 place)
        {
            var f = _field;
            if (f == null) return _world != null ? _world.StandingIce : 1f;
            Texel(f, place, out int i00, out int i10, out int i01, out int i11, out float fx, out float fz);
            return Bilinear(f.Ice[i00], f.Ice[i10], f.Ice[i01], f.Ice[i11], fx, fz);
        }

        /// <summary>
        /// How readily the wind lifts the ground into dust at a place (0..1: Climate.Dust by the climates' shares) and the
        /// dust's colour there; without a map the world's climate's, and none when nothing drives the sky. Any thread.
        /// </summary>
        public static float DustAt(Vector3 place, out Vector3 colour)
        {
            var f = _field;
            if (f == null)
            {
                colour = _world != null ? _world.DustColor.ToVector3() : new Vector3(0.92f, 0.84f, 0.72f);
                return _world != null ? _world.Dust : 0f;
            }
            Texel(f, place, out int i00, out int i10, out int i01, out int i11, out float fx, out float fz);
            colour = Vector3.Lerp(Vector3.Lerp(f.DustColor[i00], f.DustColor[i10], fx),
                                  Vector3.Lerp(f.DustColor[i01], f.DustColor[i11], fx), fz);
            return Bilinear(f.Dust[i00], f.Dust[i10], f.Dust[i01], f.Dust[i11], fx, fz);
        }

        /// <summary>
        /// Counts the times the map was made (or found not needed): what holds a state the map decides can tell that it
        /// changed. In the editor a water takes its ice anew then, so a climate's numbers show as they are turned.
        /// </summary>
        public static int Generation => _bakes;

        /// <summary>
        /// With a map: the season as a share (0 the depth of winter … 1 the height of summer), the spell (−1 … +1) and
        /// the metres a held preset or a zone moves the freezing level by. Without one: 0, 0 and the freezing level itself
        /// (climate.hlsli ClimateFreezingLevel reads both the same way).
        /// </summary>
        public static Vector3 Now => _field != null ? new Vector3(_season, _spell, _shift) : new Vector3(0f, 0f, Uniform);

        /// <summary>
        /// The lowest freezing level any place can have now (m; a bound from below): where it is over the highest ground
        /// no snow stands anywhere, and what applies the snow can rest.
        /// </summary>
        public static float CoolestNow
        {
            get
            {
                var f = _field;
                if (f == null) return Uniform;
                return f.MinWinter + (f.MinSummer - f.MinWinter) * _season - f.MaxSpells * MathF.Abs(_spell) + _shift;
            }
        }

        /// <summary>
        /// Once a frame from the sky's driver (EnvironmentController), with the world's climate (null: it holds a preset
        /// without one, so there is no map): the map made again if something it is made of has said it changed.
        /// </summary>
        public static void Update(Climate? world)
        {
            if (!_listening)
            {
                _listening = true;
                MessageDispatcher.AddListener(EngineMsg.StampChanged, OnStampChanged);
                MessageDispatcher.AddListener(EngineMsg.SplineChanged, OnSplineChanged);
                MessageDispatcher.AddListener("AssetDirty", OnAssetChanged);
                MessageDispatcher.AddListener("AssetReloaded", OnAssetChanged);
                SceneManager.LoadStarted += _ => Drop();
                SceneManager.Ready += _ => _dirty = true;
            }
            if (world != _world)
            {
                _world = world;
                _dirty = true;
            }
            // The terrain it was made over went (a scene closed without a load)
            if (_terrain != null && (_terrain.Entity == null || !_terrain.Enabled))
                _dirty = true;
            if (!_dirty || Time.TotalTime - _bakedAt < RebakeSeconds) return;
            _dirty = false;
            _bakedAt = Time.TotalTime;
            Bake(world);
        }

        /// <summary>
        /// Each frame from the sky's driver, after <see cref="Update"/>: the season (0 winter … 1 summer), the spell
        /// (−1 … +1), the metres a held preset or a zone moves the freezing level by, and the freezing level at the
        /// camera as it is shown (every place's, without a map).
        /// </summary>
        public static void SetNow(float seasonShare, float spell, float shift, float cameraLevel)
        {
            _season = seasonShare;
            _spell = spell;
            _shift = shift;
            _cameraLevel = cameraLevel;
            _driven = true;
        }

        /// <summary>The sky is no longer driven: every place has the clouds' freezing level again.</summary>
        public static void Release()
        {
            if (_world == null && _field == null && !_driven) return;
            _world = null;
            Drop();
        }

        private static void Drop()
        {
            _driven = false;
            _field = null;
            _terrain = null;
            _dirty = true;
            _bakedAt = double.NegativeInfinity;
            Engine.Device?.DeferDispose(_texture);
            _texture = null;
        }

        private static void OnStampChanged(Message msg)
        {
            if (msg.Data is BiomeStamp || msg.Data is not TerrainStamp) _dirty = true;
        }

        private static void OnSplineChanged(Message msg)
        {
            if (msg.Data is Spline spline && spline.Entity?.GetComponent<BiomeStamp>() != null) _dirty = true;
        }

        private static void OnAssetChanged(Message msg)
        {
            if (msg.Data is Biome or Climate) _dirty = true;
        }

        // ── Reading it ──

        /// <summary>
        /// The climates' shares at a place, into <paramref name="shares"/> by <see cref="Climates"/>' order ([0] the
        /// world's): how many were written (0 without a map). Outside the terrain its edge's.
        /// </summary>
        public static int SharesAt(Vector3 place, Span<float> shares)
        {
            var f = _field;
            if (f == null) return 0;
            Texel(f, place, out int i00, out int i10, out int i01, out int i11, out float fx, out float fz);
            int count = Math.Min(shares.Length, f.Shares.Length);
            for (int k = 0; k < count; k++)
            {
                var s = f.Shares[k];
                shares[k] = Bilinear(s[i00], s[i10], s[i01], s[i11], fx, fz);
            }
            return count;
        }

        /// <summary>
        /// The freezing level at a place (m above sea level): its climates' by their shares, in the world's season and
        /// spell, moved by what a held preset or a zone moves the camera's. Without a map the camera's. Any thread.
        /// </summary>
        public static float FreezingLevelAt(Vector3 place)
        {
            var f = _field;
            if (f == null) return Uniform;
            Texel(f, place, out int i00, out int i10, out int i01, out int i11, out float fx, out float fz);
            float winter = Bilinear(f.Winter[i00], f.Winter[i10], f.Winter[i01], f.Winter[i11], fx, fz);
            float summer = Bilinear(f.Summer[i00], f.Summer[i10], f.Summer[i01], f.Summer[i11], fx, fz);
            float spells = Bilinear(f.Spells[i00], f.Spells[i10], f.Spells[i01], f.Spells[i11], fx, fz);
            return winter + (summer - winter) * _season + spells * _spell + _shift;
        }

        // The four texels round a place and its share between them, as the shaders' clamped linear sampler takes them
        private static void Texel(Field f, Vector3 place, out int i00, out int i10, out int i01, out int i11, out float fx, out float fz)
        {
            float u = (place.X - f.Origin.X) / f.Size.X * Texels - 0.5f;
            float v = (place.Z - f.Origin.Y) / f.Size.Y * Texels - 0.5f;
            u = Math.Clamp(u, 0f, Texels - 1f);
            v = Math.Clamp(v, 0f, Texels - 1f);
            int x0 = Math.Min((int)u, Texels - 2), z0 = Math.Min((int)v, Texels - 2);
            fx = u - x0;
            fz = v - z0;
            i00 = z0 * Texels + x0;
            i10 = i00 + 1;
            i01 = i00 + Texels;
            i11 = i01 + 1;
        }

        private static float Bilinear(float a, float b, float c, float d, float fx, float fz)
        {
            float top = a + (b - a) * fx, bottom = c + (d - c) * fx;
            return top + (bottom - top) * fz;
        }

        // ── Making it ──

        private static void Bake(Climate? world)
        {
            var clock = Stopwatch.StartNew();
            TerrainRenderer? terrain = null;
            foreach (var t in ComponentCache<TerrainRenderer>.All)
                if (t.Enabled && t.Terrain != null && t.Transform != null) { terrain = t; break; }

            var stamps = new List<BiomeStamp>();
            if (terrain != null && world != null)
                foreach (var stamp in ComponentCache<BiomeStamp>.All)
                    if (stamp.Biome?.Climate != null && stamp.AppliesTo(terrain))
                        stamps.Add(stamp);
            _terrain = terrain;
            if (terrain == null || world == null || stamps.Count == 0)
            {
                // No biome names a climate: the world's everywhere, no map
                if (_field != null)
                {
                    _field = null;
                    Engine.Device?.DeferDispose(_texture);
                    _texture = null;
                }
                _bakes++;
                return;
            }
            stamps.Sort(TerrainStamp.CompareBakeOrder);

            var climates = new List<Climate> { world };
            var shapes = new List<Shape>(stamps.Count);
            foreach (var stamp in stamps)
            {
                var biome = stamp.Biome;
                int index = climates.IndexOf(biome.Climate);
                if (index < 0)
                {
                    index = climates.Count;
                    climates.Add(biome.Climate);
                }
                float fade = MathF.Max(biome.ClimateFade, 1f);
                var shape = new Shape
                {
                    Climate = index,
                    Global = stamp.IsGlobal,
                    // The paint's half-strength line, and a quarter of the fade past it: a cold land's snow gives out
                    // while its climate still has half its say (Weather.SnowLying), so with the fade centred on the
                    // paint's line the last of it lay well inside the biome's own ground and never on its neighbour's
                    Edge = stamp.Radius + 0.5f * stamp.Falloff + ReachShare * fade,
                    Fade = fade,
                    Seed = stamp.NoiseSeed,
                };
                var centre = stamp.Transform?.WorldPosition ?? Vector3.Zero;
                shape.Centre = new Vector2(centre.X, centre.Z);
                var spline = stamp.IsGlobal ? null : stamp.GetSpline();
                if (spline != null)
                {
                    // Twice the spline's own segments: its outline as the paint has it, to within a texel by far
                    int samples = Math.Clamp(spline.TotalSegments * 2, 64, 2048);
                    shape.Closed = spline.Closed;
                    int count = spline.Closed ? samples : samples + 1;
                    shape.Line = new Vector2[count];
                    for (int i = 0; i < count; i++)
                    {
                        var p = spline.GetWorldPoint((float)i / samples);
                        shape.Line[i] = new Vector2(p.X, p.Z);
                    }
                }
                shapes.Add(shape);
            }

            var origin = terrain.Transform!.WorldPosition;
            var field = Make(new Vector2(origin.X, origin.Z), terrain.Terrain!.TerrainSize, climates.ToArray(), shapes);

            // The shaders' copy: winter level, summer level, spell range as halves (4 m steps at these heights)
            var bytes = new byte[Texels * Texels * 8];
            for (int i = 0, o = 0; i < Texels * Texels; i++, o += 8)
            {
                WriteHalf(bytes, o, field.Winter[i]);
                WriteHalf(bytes, o + 2, field.Summer[i]);
                WriteHalf(bytes, o + 4, field.Spells[i]);
                // 1 + the cover: 0 is a map from a build before the channel was written (the shaders then take their own)
                WriteHalf(bytes, o + 6, 1f + field.Standing[i]);
            }
            Engine.Device?.DeferDispose(_texture);
            _texture = Texture.CreateFromData(Engine.Device, Texels, Texels, bytes, Format.R16G16B16A16_Float);
            _field = field;
            _bakeMs = (float)clock.Elapsed.TotalMilliseconds;
            _bakes++;
        }

        private static void WriteHalf(byte[] bytes, int at, float value)
        {
            ushort bits = BitConverter.HalfToUInt16Bits((Half)value);
            bytes[at] = (byte)bits;
            bytes[at + 1] = (byte)(bits >> 8);
        }

        // The shares per texel from the shapes in bake order, and the climates' numbers blended by them. No engine
        // objects but the Climate assets' numbers
        private static Field Make(Vector2 origin, Vector2 size, Climate[] climates, List<Shape> shapes)
        {
            const int n = Texels, count = n * n;
            float cellX = size.X / n, cellZ = size.Y / n, cell = 0.5f * (cellX + cellZ);
            var shares = new float[climates.Length][];
            for (int k = 0; k < shares.Length; k++) shares[k] = new float[count];
            Array.Fill(shares[0], 1f);

            var inside = new bool[count];
            var outward = new float[count];
            var inward = new float[count];
            foreach (var shape in shapes)
            {
                if (shape.Global)
                {
                    for (int k = 0; k < shares.Length; k++) Array.Fill(shares[k], k == shape.Climate ? 1f : 0f);
                    continue;
                }

                bool area = shape.Line != null && shape.Closed;
                if (shape.Line != null)
                {
                    Array.Clear(inside);
                    if (area) Fill(shape.Line, origin, cellX, cellZ, inside);
                    else Trace(shape.Line, origin, cellX, cellZ, inside);
                    Chamfer(inside, true, outward);
                    if (area) Chamfer(inside, false, inward);
                }

                float wobble = WobbleShare * shape.Fade;
                var mine = shares[shape.Climate];
                for (int z = 0, i = 0; z < n; z++)
                {
                    float wz = origin.Y + (z + 0.5f) * cellZ;
                    for (int x = 0; x < n; x++, i++)
                    {
                        float wx = origin.X + (x + 0.5f) * cellX;
                        // Metres outside the shape (inside a closed one: negative, as deep as the place lies in it)
                        float d;
                        if (shape.Line == null)
                            d = Vector2.Distance(new Vector2(wx, wz), shape.Centre);
                        else if (inside[i])
                            d = area ? -(inward[i] - 0.5f) * cell : 0f;
                        else
                            d = (outward[i] - 0.5f) * cell;
                        float e = d - shape.Edge + wobble * Noise(wx / WobbleMetres, wz / WobbleMetres, shape.Seed);
                        float w = 1f - SmoothStep(-shape.Fade, shape.Fade, e);
                        if (w <= 0f) continue;
                        float keep = 1f - w;
                        for (int k = 0; k < shares.Length; k++) shares[k][i] *= keep;
                        mine[i] += w;
                    }
                }
            }

            var field = new Field
            {
                Origin = origin, Size = size, Climates = climates, Shares = shares,
                Winter = new float[count], Summer = new float[count], Spells = new float[count], Standing = new float[count],
                Ice = new float[count], Dust = new float[count], DustColor = new Vector3[count],
                MinWinter = float.MaxValue, MinSummer = float.MaxValue,
            };
            for (int i = 0; i < count; i++)
            {
                float winter = 0f, summer = 0f, spells = 0f, standing = 0f, ice = 0f, dust = 0f;
                var dustColour = Vector3.Zero;
                for (int k = 0; k < climates.Length; k++)
                {
                    float share = shares[k][i];
                    if (share <= 0f) continue;
                    winter += share * climates[k].FreezingLevel.X;
                    summer += share * climates[k].FreezingLevel.Y;
                    spells += share * climates[k].Spells;
                    standing += share * climates[k].StandingSnow;
                    ice += share * climates[k].StandingIce;
                    dust += share * climates[k].Dust;
                    dustColour += share * climates[k].Dust * climates[k].DustColor.ToVector3();
                }
                field.Standing[i] = standing;
                field.Ice[i] = ice;
                field.Dust[i] = dust;
                // The colour of the dust that is there: a land that lifts none does not grey its neighbour's
                field.DustColor[i] = dust > 1e-4f ? dustColour / dust : new Vector3(0.92f, 0.84f, 0.72f);
                field.Winter[i] = winter;
                field.Summer[i] = summer;
                field.Spells[i] = spells;
                field.MinWinter = MathF.Min(field.MinWinter, winter);
                field.MinSummer = MathF.Min(field.MinSummer, summer);
                field.MaxSpells = MathF.Max(field.MaxSpells, spells);
            }
            return field;
        }

        // The texels whose centre lies inside a closed outline (even-odd, a row at a time)
        private static void Fill(Vector2[] line, Vector2 origin, float cellX, float cellZ, bool[] inside)
        {
            const int n = Texels;
            var crossings = new List<float>(64);
            for (int z = 0; z < n; z++)
            {
                float wz = origin.Y + (z + 0.5f) * cellZ;
                crossings.Clear();
                var prev = line[^1];
                for (int i = 0; i < line.Length; i++)
                {
                    var cur = line[i];
                    if ((cur.Y > wz) != (prev.Y > wz))
                        crossings.Add((prev.X - cur.X) * (wz - cur.Y) / (prev.Y - cur.Y) + cur.X);
                    prev = cur;
                }
                if (crossings.Count < 2) continue;
                crossings.Sort();
                for (int c = 0; c + 1 < crossings.Count; c += 2)
                {
                    // Texel centres between the two crossings
                    int from = Math.Max((int)MathF.Ceiling((crossings[c] - origin.X) / cellX - 0.5f), 0);
                    int to = Math.Min((int)MathF.Floor((crossings[c + 1] - origin.X) / cellX - 0.5f), n - 1);
                    for (int x = from; x <= to; x++) inside[z * n + x] = true;
                }
            }
        }

        // The texels an open line passes through
        private static void Trace(Vector2[] line, Vector2 origin, float cellX, float cellZ, bool[] inside)
        {
            const int n = Texels;
            float step = 0.5f * MathF.Min(cellX, cellZ);
            for (int i = 0; i + 1 < line.Length; i++)
            {
                var a = line[i];
                var b = line[i + 1];
                int steps = Math.Max(1, (int)MathF.Ceiling(Vector2.Distance(a, b) / step));
                for (int s = 0; s <= steps; s++)
                {
                    var p = Vector2.Lerp(a, b, (float)s / steps);
                    int x = (int)MathF.Floor((p.X - origin.X) / cellX), z = (int)MathF.Floor((p.Y - origin.Y) / cellZ);
                    if (x >= 0 && z >= 0 && x < n && z < n) inside[z * n + x] = true;
                }
            }
        }

        // Each texel's distance in texels to the nearest one that is (toSet) or is not in the set: two passes, 1 and √2
        private static void Chamfer(bool[] set, bool toSet, float[] dist)
        {
            const int n = Texels;
            const float far = 1e9f, diagonal = 1.41421356f;
            for (int i = 0; i < dist.Length; i++) dist[i] = set[i] == toSet ? 0f : far;
            for (int z = 0; z < n; z++)
                for (int x = 0; x < n; x++)
                {
                    int i = z * n + x;
                    float d = dist[i];
                    if (d == 0f) continue;
                    if (x > 0) d = MathF.Min(d, dist[i - 1] + 1f);
                    if (z > 0)
                    {
                        d = MathF.Min(d, dist[i - n] + 1f);
                        if (x > 0) d = MathF.Min(d, dist[i - n - 1] + diagonal);
                        if (x < n - 1) d = MathF.Min(d, dist[i - n + 1] + diagonal);
                    }
                    dist[i] = d;
                }
            for (int z = n - 1; z >= 0; z--)
                for (int x = n - 1; x >= 0; x--)
                {
                    int i = z * n + x;
                    float d = dist[i];
                    if (d == 0f) continue;
                    if (x < n - 1) d = MathF.Min(d, dist[i + 1] + 1f);
                    if (z < n - 1)
                    {
                        d = MathF.Min(d, dist[i + n] + 1f);
                        if (x < n - 1) d = MathF.Min(d, dist[i + n + 1] + diagonal);
                        if (x > 0) d = MathF.Min(d, dist[i + n - 1] + diagonal);
                    }
                    dist[i] = d;
                }
        }

        // Smooth value noise over the plane, −1..1
        private static float Noise(float x, float z, int seed)
        {
            float fx = MathF.Floor(x), fz = MathF.Floor(z);
            int ix = (int)fx, iz = (int)fz;
            float tx = x - fx, tz = z - fz;
            tx = tx * tx * (3f - 2f * tx);
            tz = tz * tz * (3f - 2f * tz);
            float a = Lattice(ix, iz, seed), b = Lattice(ix + 1, iz, seed);
            float c = Lattice(ix, iz + 1, seed), d = Lattice(ix + 1, iz + 1, seed);
            return Bilinear(a, b, c, d, tx, tz);
        }

        private static float Lattice(int x, int z, int seed)
        {
            uint h = unchecked((uint)x * 0x9E3779B1u ^ (uint)z * 0x85EBCA77u ^ (uint)seed * 0xC2B2AE3Du);
            h ^= h >> 15; h = unchecked(h * 0x2C1B3C6Du); h ^= h >> 12; h = unchecked(h * 0x297A2D39u); h ^= h >> 15;
            return (h & 0xFFFFFF) / (float)0xFFFFFF * 2f - 1f;
        }

        private static float SmoothStep(float a, float b, float x)
        {
            float t = Math.Clamp((x - a) / (b - a), 0f, 1f);
            return t * t * (3f - 2f * t);
        }

        /// <summary>For engine_stats: the climates, their shares at a place, and the freezing level there.</summary>
        public static object Describe(Vector3 place)
        {
            var f = _field;
            if (f == null) return new { active = false, freezingLevel = Uniform };
            Span<float> shares = stackalloc float[Math.Min(f.Climates.Length, 32)];
            int count = SharesAt(place, shares);
            var here = new List<object>();
            for (int k = 0; k < count; k++)
                if (shares[k] > 0.001f) here.Add(new { climate = f.Climates[k]?.Name, share = shares[k] });
            var names = new List<string?>();
            foreach (var c in f.Climates) names.Add(c?.Name);
            return new
            {
                active = true,
                climates = names,
                here,
                freezingLevel = FreezingLevelAt(place),
                standingSnow = StandingAt(place),   // the cover the snow stands at there, where it is cold enough
                standingIce = StandingIceAt(place), // and how frozen a water stands there
                dust = DustAt(place, out _),        // and how readily the wind lifts dust there
                coolest = CoolestNow,           // the lowest freezing level anywhere now (a bound)
                season = _season, spell = _spell, shift = _shift,
                bakeMs = _bakeMs, bakes = _bakes,
            };
        }
    }
}
