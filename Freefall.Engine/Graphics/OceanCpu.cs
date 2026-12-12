using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Threading;
using Freefall.Assets;

namespace Freefall.Graphics
{
    /// <summary>
    /// The sea on the CPU, for a dedicated server (<see cref="Engine.IsClient"/> false), where no view draws it and no GPU
    /// is needed: the initial spectrum from the same 512² seeds as <c>ocean_spectrum.hlsl</c>, sized per band after each
    /// rebuild from the largest wavenumber radius that actually holds waves above the 4.25 m ripple floor (8× oversampled:
    /// 256², 128², 128² on the defaults, the 17 m ripple band dropped), evolved only at non-zero modes, transformed by a
    /// cache-blocked SIMD inverse FFT, and sampled by <c>underwater_cs.hlsl</c>'s <c>CSProbe</c> / <c>ocean_surf.hlsli</c>'s
    /// <c>OceanSurfaceDisplacement</c> directly over <see cref="TerrainPages"/>, the CPU's <see cref="ShoreWarp.Result"/> and
    /// <see cref="RiverMouths.WavesLeftAt"/>. Any thread may sample the latest stepped sea lock-free.
    /// </summary>
    public sealed class OceanCpu
    {
        public const int FullN = OceanFFT.N; // 512: must match ocean_spectrum.hlsl for identical PRNG seeds and texel phase

        // Wavenumber ceiling for CPU probes: 8π / 17 rad/m (wavelengths > 4.25 m, the boundary where the 64 m wind band
        // hands off to the 17 m camera-ripple band). Keeps 100 % of the swell, 250 m and 64 m wind bands while dropping
        // sub-4.25 m ripples (~3–6 cm RMS, filtered out by hull smoothing and the 0.35 m probe baseline).
        public const float MaxProbeK = 8.0f * MathF.PI / 17.0f;

        private const int StripCols = 16;      // 16 columns × 256 rows × 16 B = 64 KB: fits in L1/L2 cache during vertical FFT
        private const float ProbeStep = 0.35f; // CSProbe's e = 0.35 m
        private const float SurgeRise = 0.38f;
        private const float SwashDepth = 0.6f;
        private const float SwashRunup = 0.35f;
        private const float SwashDrawdown = 0.3f;

        private static readonly float[] BandAngles = { 0.0f, 0.297f, 0.645f, 0.925f, 1.17f, 1.42f, 1.73f, 2.05f };
        private static readonly Vector2[] BandCosSin = BuildBandCosSin();

        private static Vector2[] BuildBandCosSin()
        {
            var table = new Vector2[BandAngles.Length];
            for (int i = 0; i < BandAngles.Length; i++)
            {
                (float s, float c) = MathF.SinCos(BandAngles[i]);
                table[i] = new Vector2(c, s);
            }
            return table;
        }

        private struct ModePair
        {
            public int PosIndex; // (my + M/2) * M + (mx + M/2)
            public int NegIndex; // (-my + M/2) * M + (-mx + M/2), or -1 when self-conjugate ((0,0))
            public float H0X, H0Y;
            public float H0ConjX, H0ConjY;
            public float OmegaQ; // quantized dispersion (rad/s)
            public float KxNorm, KyNorm;
        }

        private sealed class BandPlan
        {
            public int Size;              // M (0 when the band holds no waves above the ripple floor, else 32..512)
            public int LogSize;
            public int MaxCoord;          // largest |mx| or |my| of an active mode in this band
            public float TileScale;       // 1 / LengthScale
            public float HalfTexelOffset; // 0.5f * M / FullN: aligns cell j to GPU texel j * (512 / M), i.e. uv - 0.5/512
            public int MinRow, MaxRow;
            public ModePair[] Pairs = Array.Empty<ModePair>();
            public int ActiveCells;
            public int[] BitRev = Array.Empty<int>();
            public Vector2[] Twiddles = Array.Empty<Vector2>(); // packed by stage: offset = (1 << step) - 1
            public Vector4[] Work = Array.Empty<Vector4>();     // M * M scratch (only rows MinRow..MaxRow touched)
            public Vector4[] Strip = Array.Empty<Vector4>();    // M * StripCols L1/L2 scratch for vertical FFT
        }

        /// <summary>
        /// An immutable tick's stepped displacement tiles and shore parameters, replaced whole on the main thread and read
        /// lock-free by <see cref="Components.Water.SurfaceAt"/> from any worker thread.
        /// </summary>
        private sealed class Snapshot
        {
            public readonly int BandCount;
            public readonly int[] Sizes;
            public readonly float[] TileScales;
            public readonly float[] HalfTexelOffsets;
            public readonly Vector3[][] Tiles;
            public float OceanPlaneY;
            public float Choppiness;
            public float ShoreDepth;
            public float ShoreMinWave;
            public float ShoreSurge;
            public float MaxSurfaceY;
            public TerrainPages? TerrainPages;
            public float MaxTerrainHeight;
            public float TerrainBaseY;
            public Vector2 TerrainOrigin;
            public Vector2 TerrainSize;
            public ShoreWarp.Result? ShoreWarp;
            public bool DisableShoreWarp;
            public bool DisableRiverMouths;

            public Snapshot(BandPlan[] plans)
            {
                BandCount = plans.Length;
                Sizes = new int[BandCount];
                TileScales = new float[BandCount];
                HalfTexelOffsets = new float[BandCount];
                Tiles = new Vector3[BandCount][];
                for (int i = 0; i < BandCount; i++)
                {
                    int m = plans[i].Size;
                    Sizes[i] = m;
                    TileScales[i] = plans[i].TileScale;
                    HalfTexelOffsets[i] = plans[i].HalfTexelOffset;
                    Tiles[i] = m > 0 ? new Vector3[m * m] : Array.Empty<Vector3>();
                }
            }
        }

        public struct ShoreParams
        {
            public float OceanPlaneY;
            public float ShoreDepth;
            public float ShoreMinWave;
            public float ShoreSurge;
            public TerrainPages? TerrainPages;
            public float MaxTerrainHeight;
            public float TerrainBaseY;
            public Vector2 TerrainOrigin;
            public Vector2 TerrainSize;
            public ShoreWarp.Result? ShoreWarp;
            public bool DisableShoreWarp;
            public bool DisableRiverMouths;
        }

        /// <summary>
        /// One build of the initial spectrum: the bands' plans and the snapshots they are stepped into. Made whole by
        /// <see cref="Build"/> (on a worker, but for the first) and never changed after: Step swaps a new one in.
        /// </summary>
        private sealed class Spectrum
        {
            public BandPlan[] Plans = Array.Empty<BandPlan>();
            public Snapshot[] Ring = Array.Empty<Snapshot>();
            public int[] BandSizes = Array.Empty<int>();
            public float[] BandMax = Array.Empty<float>();
            public int ActiveModes;
            public double BuildMs;
        }

        // The parameters the next build reads. Their arrays are replaced, never written, so a build on a worker reads a
        // set that stays whole (RequestSpectrumReinit)
        private OceanFFT.OceanParams _params;
        private readonly float _maxK;
        private Spectrum? _spectrum;            // stepped by the main thread
        private Spectrum? _built;               // a worker's build, taken by the next Step
        private int _building;                  // 1 while a worker builds
        private int _ringSlot;
        private Snapshot? _published;
        private bool _spectrumDirty = true;
        private ShoreWarp.Result? _cachedWarpRef;
        private float _cachedMaxWarpAmp = 1f;

        // The bands' step on ParallelWork.For: the body is kept in a field and reads the step's inputs from these, so a
        // tick allocates nothing
        private readonly Action<int> _bandBody;
        private Spectrum? _stepSpectrum;
        private Snapshot? _stepSnapshot;
        private float _stepTime;
        private Vector2 _stepLambda;

        /// <summary>Total active Fourier cells across all bands in the current spectrum.</summary>
        public int ActiveModeCount => _spectrum?.ActiveModes ?? 0;

        /// <summary>Per-band FFT grid sizes chosen at the last spectrum build (0 = skipped).</summary>
        public ReadOnlySpan<int> BandSizes => _spectrum?.BandSizes ?? Array.Empty<int>();

        /// <summary>Duration of the last per-tick spectrum evolution + IFFTs (milliseconds), with the build when the first
        /// one ran in it.</summary>
        public double LastStepMs { get; private set; }

        /// <summary>How long the spectrum in use took to build (milliseconds, on a worker but for the first).</summary>
        public double LastBuildMs => _spectrum?.BuildMs ?? 0;

        /// <summary>Strict upper bound on any wave crest's world Y in the latest stepped tick.</summary>
        public float MaxSurfaceY => Volatile.Read(ref _published)?.MaxSurfaceY ?? float.NegativeInfinity;

        public bool HasSnapshot => Volatile.Read(ref _published) != null;

        public OceanCpu(OceanFFT.OceanParams oceanParams, float maxK = MaxProbeK)
        {
            _params = oceanParams;
            _params.Spectrums = (OceanFFT.SpectrumParameters[])oceanParams.Spectrums.Clone();
            _params.LengthScales = (uint[])oceanParams.LengthScales.Clone();
            _maxK = maxK;
            _bandBody = StepBand;
        }

        /// <summary>
        /// New spectrum parameters: the next Step starts a build on a worker and goes on stepping the sea it has until the
        /// build is done (6–28 ms; the wind the sea follows steps by 0.25 m/s, so it comes now and then).
        /// </summary>
        public void RequestSpectrumReinit(ReadOnlySpan<OceanFFT.SpectrumParameters> spectrums, ReadOnlySpan<uint> lengthScales, float depth)
        {
            _params.Spectrums = spectrums.ToArray();
            _params.LengthScales = lengthScales.ToArray();
            _params.Depth = depth;
            _spectrumDirty = true;
        }

        /// <summary>
        /// Step the sea to <paramref name="frameTime"/> on the main thread and publish a snapshot for lock-free sampling.
        /// The first call builds the spectrum in place; later rebuilds run on a worker and are taken up when done.
        /// </summary>
        public void Step(float frameTime, Vector2 lambda, in ShoreParams shore)
        {
            long t0 = System.Diagnostics.Stopwatch.GetTimestamp();

            if (Interlocked.Exchange(ref _built, null) is { } fresh)
            {
                _spectrum = fresh;
                _ringSlot = 0;
            }
            if (_spectrum == null)
            {
                _spectrumDirty = false;
                _spectrum = Build(_params, _maxK);
            }
            else if (_spectrumDirty && Interlocked.CompareExchange(ref _building, 1, 0) == 0)
            {
                _spectrumDirty = false;
                var p = _params;
                float maxK = _maxK;
                System.Threading.Tasks.Task.Run(() =>
                {
                    try { Volatile.Write(ref _built, Build(p, maxK)); }
                    catch (Exception e) { Debug.LogError("[Ocean]", $"The server's sea: a spectrum build failed: {e}"); }
                    finally { Volatile.Write(ref _building, 0); }
                });
            }

            var spectrum = _spectrum;
            _ringSlot = (_ringSlot + 1) % spectrum.Ring.Length;
            var snap = spectrum.Ring[_ringSlot];

            if (!ReferenceEquals(shore.ShoreWarp, _cachedWarpRef))
            {
                _cachedWarpRef = shore.ShoreWarp;
                _cachedMaxWarpAmp = MeasureMaxWarpAmp(shore.ShoreWarp);
            }

            var plans = spectrum.Plans;
            int bandCount = plans.Length;
            var bandMax = spectrum.BandMax;
            _stepSpectrum = spectrum;
            _stepSnapshot = snap;
            _stepTime = frameTime;
            _stepLambda = lambda;
            if (bandCount > 1)
                ParallelWork.For(bandCount, _bandBody);
            else if (bandCount == 1)
                StepBand(0);
            _stepSpectrum = null;
            _stepSnapshot = null;

            float maxWaveHeight = 0f;
            for (int b = 0; b < bandCount; b++)
            {
                if (plans[b].Size == 0) continue;
                bool warped = !shore.DisableShoreWarp && shore.ShoreWarp != null && FindWarpSlice(shore.ShoreWarp, b) >= 0;
                maxWaveHeight += bandMax[b] * (warped ? _cachedMaxWarpAmp : 1f);
            }

            if (!shore.DisableShoreWarp && shore.ShoreWarp != null)
                maxWaveHeight = MathF.Max(maxWaveHeight, shore.ShoreSurge);

            snap.OceanPlaneY = shore.OceanPlaneY;
            snap.Choppiness = lambda.X;
            snap.ShoreDepth = shore.ShoreDepth;
            snap.ShoreMinWave = shore.ShoreMinWave;
            snap.ShoreSurge = shore.ShoreSurge;
            snap.MaxSurfaceY = shore.OceanPlaneY + maxWaveHeight + 0.1f;
            snap.TerrainPages = shore.TerrainPages;
            snap.MaxTerrainHeight = shore.MaxTerrainHeight;
            snap.TerrainBaseY = shore.TerrainBaseY;
            snap.TerrainOrigin = shore.TerrainOrigin;
            snap.TerrainSize = shore.TerrainSize;
            snap.ShoreWarp = shore.ShoreWarp;
            snap.DisableShoreWarp = shore.DisableShoreWarp;
            snap.DisableRiverMouths = shore.DisableRiverMouths;

            Volatile.Write(ref _published, snap);
            LastStepMs = System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
        }

        // One band's evolve and inverse FFT into this step's snapshot (ParallelWork.For's body, kept in _bandBody)
        private void StepBand(int b)
        {
            var spectrum = _stepSpectrum!;
            var plan = spectrum.Plans[b];
            spectrum.BandMax[b] = plan.Size > 0 ? EvolveAndFft(plan, _stepSnapshot!.Tiles[b], _stepTime, _stepLambda) : 0f;
        }

        /// <summary>
        /// Evaluate the sea's height and slope at <paramref name="xz"/> (matching <c>CSProbe</c>). Safe from any thread.
        /// </summary>
        public bool TrySample(Vector2 xz, out float height, out Vector2 slope)
        {
            var snap = Volatile.Read(ref _published);
            if (snap == null)
            {
                height = 0f;
                slope = Vector2.Zero;
                return false;
            }

            bool hasMouths = !snap.DisableRiverMouths && IsNearAnyRiverMouth(xz);
            height = SeaHeight(snap, xz, hasMouths, out Vector2 convergedDxz);
            float hx = SeaHeightWarm(snap, new Vector2(xz.X + ProbeStep, xz.Y), convergedDxz, hasMouths);
            float hz = SeaHeightWarm(snap, new Vector2(xz.X, xz.Y + ProbeStep), convergedDxz, hasMouths);
            slope = new Vector2((hx - height) / ProbeStep, (hz - height) / ProbeStep);
            return true;
        }

        /// <summary>Read raw displacement of band <paramref name="band"/> at grid cell <c>(x, z)</c>, for GPU parity tests.</summary>
        internal Vector3 GetBandTexel(int band, int x, int z, out int size)
        {
            var snap = Volatile.Read(ref _published)!;
            size = snap.Sizes[band];
            return size > 0 ? snap.Tiles[band][z * size + x] : Vector3.Zero;
        }

        // ═══════════════════════════════════════════════════════════════════════
        // Spectrum initialization & dynamic grid sizing (ocean_spectrum.hlsl)
        // ═══════════════════════════════════════════════════════════════════════

        private static Spectrum Build(OceanFFT.OceanParams _params, float _maxK)
        {
            long started = System.Diagnostics.Stopwatch.GetTimestamp();
            int numBands = _params.LengthScales.Length;
            float halfFull = FullN * 0.5f;
            float highCutoff = MathF.Min(_params.HighCutoff, _maxK);

            int scanHalf = 0;
            for (int b = 0; b < numBands; b++)
            {
                var s0 = _params.Spectrums[b * 2];
                var s1 = _params.Spectrums[b * 2 + 1];
                float bandHigh = 0f;
                if (s0.Scale > 0f && s0.LowCutoff < highCutoff) bandHigh = MathF.Min(highCutoff, s0.HighCutoff);
                if (s1.Scale > 0f && s1.LowCutoff < highCutoff) bandHigh = MathF.Max(bandHigh, MathF.Min(highCutoff, s1.HighCutoff));
                if (bandHigh <= 0f) continue;

                float deltaK = 2.0f * MathF.PI / _params.LengthScales[b];
                int r = (int)MathF.Ceiling(bandHigh / deltaK);
                if (r > scanHalf) scanHalf = r;
            }
            scanHalf = Math.Min(scanHalf, FullN / 2);

            int win = scanHalf * 2 + 1;
            var h0Grid = win > 1 ? new Vector2[numBands * win * win] : Array.Empty<Vector2>();
            var bandEnergy = new double[numBands];

            if (scanHalf > 0)
            {
                for (int my = -scanHalf; my <= scanHalf; my++)
                {
                    int origY = FullN / 2 + my;
                    if (origY >= FullN) continue;
                    for (int mx = -scanHalf; mx <= scanHalf; mx++)
                    {
                        int origX = FullN / 2 + mx;
                        if (origX >= FullN) continue;

                        uint seed = (uint)origX + (uint)(FullN * origY) + (uint)FullN + (uint)_params.Seed;
                        int cellIdx = (my + scanHalf) * win + (mx + scanHalf);

                        for (int b = 0; b < numBands; b++)
                        {
                            float deltaK = 2.0f * MathF.PI / _params.LengthScales[b];
                            Vector2 k = new Vector2(origX - halfFull, origY - halfFull) * deltaK;
                            float kLength = k.Length();

                            seed = (uint)((float)seed + (b + Hash(seed) * 10.0f));
                            float u1 = Hash(seed);
                            float u2 = Hash(seed * 2u);
                            float u3 = Hash(seed * 3u);
                            float u4 = Hash(seed * 4u);

                            // Strict < highCutoff matches InLayer (kLength < spectrum.highCutoff), so the 17 m band's
                            // LowCutoff == 8π/17 boundary modes are not included twice.
                            if (_params.LowCutoff <= kLength && kLength < highCutoff && kLength <= _params.HighCutoff)
                            {
                                float kAngle = MathF.Atan2(k.Y, k.X);
                                float omega = Dispersion(kLength, _params.Gravity, _params.Depth);
                                float dOmegadk = DispersionDerivative(kLength, _params.Gravity, _params.Depth);

                                var s0 = _params.Spectrums[b * 2];
                                float spec = Jonswap(omega, s0, _params.Gravity, _params.Depth)
                                           * DirectionSpectrum(kAngle, omega, s0)
                                           * ShortWavesFade(kLength, s0)
                                           * InLayer(kLength, s0);

                                var s1 = _params.Spectrums[b * 2 + 1];
                                if (s1.Scale > 0f)
                                {
                                    spec += Jonswap(omega, s1, _params.Gravity, _params.Depth)
                                          * DirectionSpectrum(kAngle, omega, s1)
                                          * ShortWavesFade(kLength, s1)
                                          * InLayer(kLength, s1);
                                }

                                if (spec > 0f)
                                {
                                    float g1y = MathF.Sqrt(-2.0f * MathF.Log(MathF.Max(u1, 1e-38f))) * MathF.Sin(2.0f * MathF.PI * u2);
                                    float g2x = MathF.Sqrt(-2.0f * MathF.Log(MathF.Max(u3, 1e-38f))) * MathF.Cos(2.0f * MathF.PI * u4);
                                    float amp = 0.5f * MathF.Sqrt(spec * MathF.Abs(dOmegadk) / kLength * deltaK * deltaK);
                                    var h0 = new Vector2(g2x * amp, g1y * amp);
                                    h0Grid[b * win * win + cellIdx] = h0;
                                    bandEnergy[b] += (double)h0.X * h0.X + (double)h0.Y * h0.Y;
                                }
                            }
                        }
                    }
                }
            }

            var _plans = new BandPlan[numBands];
            var _bandSizes = new int[numBands];

            float w0 = 2.0f * MathF.PI / _params.RepeatTime;
            int totalActive = 0;
            var pairsScratch = new List<ModePair>(1024);
            var ringEnergy = scanHalf > 0 ? new double[scanHalf + 1] : Array.Empty<double>();

            for (int b = 0; b < numBands; b++)
            {
                var s0 = _params.Spectrums[b * 2];
                var s1 = _params.Spectrums[b * 2 + 1];
                bool hasExplicitCutoff = (s0.Scale <= 0f || s0.HighCutoff < 1000.0f)
                                      && (s1.Scale <= 0f || s1.HighCutoff < 1000.0f);

                int maxCoord = 0;
                if (scanHalf > 0 && bandEnergy[b] > 1e-10)
                {
                    Array.Clear(ringEnergy, 0, ringEnergy.Length);
                    int bandOffset = b * win * win;
                    for (int my = -scanHalf; my <= scanHalf; my++)
                    {
                        for (int mx = -scanHalf; mx <= scanHalf; mx++)
                        {
                            Vector2 h0 = h0Grid[bandOffset + (my + scanHalf) * win + (mx + scanHalf)];
                            if (h0 == Vector2.Zero) continue;
                            int ring = Math.Max(Math.Abs(mx), Math.Abs(my));
                            ringEnergy[ring] += (double)h0.X * h0.X + (double)h0.Y * h0.Y;
                        }
                    }

                    if (hasExplicitCutoff)
                    {
                        // Swell and FollowWind bands already have exact wavenumber cutoffs: keep 100 % of their modes.
                        for (int r = scanHalf; r >= 1; r--)
                        {
                            if (ringEnergy[r] > 0.0) { maxCoord = r; break; }
                        }
                    }
                    else
                    {
                        // Authored bands without FollowWind have HighCutoff = float.MaxValue: find the radius holding
                        // 99.8 % of the band's wave variance so sub-cm JONSWAP tails don't force a 512² grid.
                        double target = bandEnergy[b] * 0.998;
                        double accum = 0.0;
                        for (int r = 0; r <= scanHalf; r++)
                        {
                            if (ringEnergy[r] <= 0.0) continue;
                            maxCoord = r;
                            accum += ringEnergy[r];
                            if (accum >= target) break;
                        }
                    }
                }

                // Size the FFT grid at 8× the active coordinate radius (~8+ samples across the band's shortest wave):
                // e.g. maxCoord 30 -> 256², maxCoord 15 -> 128², empty (17 m band) -> 0.
                int m = maxCoord == 0 ? 0 : Math.Clamp((int)BitOperations.RoundUpToPowerOf2((uint)Math.Max(maxCoord * 8, 32)), 32, FullN);
                _bandSizes[b] = m;

                _plans[b] = CreateBandPlan(m, _params.LengthScales[b]);

                var plan = _plans[b];
                plan.MaxCoord = maxCoord;
                if (m == 0)
                {
                    plan.Pairs = Array.Empty<ModePair>();
                    plan.ActiveCells = 0;
                    plan.MinRow = 0;
                    plan.MaxRow = -1;
                    continue;
                }

                // Fold conjugate partners (+mx, +my) and (-mx, -my) into a single ModePair: h(x) is real, so
                // htilde(-k) = conj(htilde(+k)) and dx/dz(-k) = conj(dx/dz(+k)), halving per-tick SinCos calls.
                int halfM = m / 2;
                int keepRadius = Math.Min(halfM - 1, maxCoord);
                float deltaK = 2.0f * MathF.PI / _params.LengthScales[b];
                int bOff = b * win * win;
                pairsScratch.Clear();
                int minRow = m, maxRow = -1;
                int activeCells = 0;

                for (int my = 0; my <= keepRadius; my++)
                {
                    int mxStart = my == 0 ? 0 : -keepRadius;
                    for (int mx = mxStart; mx <= keepRadius; mx++)
                    {
                        Vector2 h0 = h0Grid[bOff + (my + scanHalf) * win + (mx + scanHalf)];
                        Vector2 h0Neg = h0Grid[bOff + (-my + scanHalf) * win + (-mx + scanHalf)];
                        if (h0 == Vector2.Zero && h0Neg == Vector2.Zero)
                            continue;

                        Vector2 k = new Vector2(mx, my) * deltaK;
                        float kMag = k.Length();
                        float kMagRcp = kMag < 0.0001f ? 1.0f : 1.0f / kMag;
                        float omegaQ = MathF.Floor(Dispersion(kMag, _params.Gravity, _params.Depth) / w0) * w0;

                        int posRow = my + halfM;
                        int negRow = -my + halfM;
                        int posIdx = posRow * m + (mx + halfM);
                        bool selfConj = mx == 0 && my == 0;
                        int negIdx = selfConj ? -1 : negRow * m + (-mx + halfM);

                        pairsScratch.Add(new ModePair
                        {
                            PosIndex = posIdx,
                            NegIndex = negIdx,
                            H0X = h0.X,
                            H0Y = h0.Y,
                            H0ConjX = h0Neg.X,
                            H0ConjY = -h0Neg.Y,
                            OmegaQ = omegaQ,
                            KxNorm = k.X * kMagRcp,
                            KyNorm = k.Y * kMagRcp,
                        });

                        if (posRow < minRow) minRow = posRow;
                        if (posRow > maxRow) maxRow = posRow;
                        if (!selfConj)
                        {
                            if (negRow < minRow) minRow = negRow;
                            if (negRow > maxRow) maxRow = negRow;
                            activeCells += 2;
                        }
                        else activeCells += 1;
                    }
                }

                plan.Pairs = pairsScratch.ToArray();
                plan.ActiveCells = activeCells;
                plan.MinRow = minRow;
                plan.MaxRow = maxRow;
                totalActive += activeCells;
            }

            // Three snapshots in turn: a reader on a worker may still hold the one published a tick before
            var snapshots = new Snapshot[3];
            for (int i = 0; i < snapshots.Length; i++)
                snapshots[i] = new Snapshot(_plans);

            return new Spectrum
            {
                Plans = _plans,
                Ring = snapshots,
                BandSizes = _bandSizes,
                BandMax = new float[numBands],
                ActiveModes = totalActive,
                BuildMs = System.Diagnostics.Stopwatch.GetElapsedTime(started).TotalMilliseconds,
            };
        }

        private static BandPlan CreateBandPlan(int m, uint lengthScale)
        {
            if (m == 0)
            {
                return new BandPlan
                {
                    Size = 0,
                    TileScale = 1.0f / lengthScale,
                };
            }

            int logM = BitOperations.Log2((uint)m);
            var bitRev = new int[m];
            for (int i = 0; i < m; i++)
            {
                int rev = 0;
                for (int bit = 0; bit < logM; bit++)
                    rev = (rev << 1) | ((i >> bit) & 1);
                bitRev[i] = rev;
            }

            var twiddles = new Vector2[m - 1];
            for (int s = 0; s < logM; s++)
            {
                int half = 1 << s;
                int len = half << 1;
                int baseOff = half - 1;
                for (int k = 0; k < half; k++)
                {
                    float angle = 2.0f * MathF.PI * k / len;
                    (float sin, float cos) = MathF.SinCos(angle);
                    twiddles[baseOff + k] = new Vector2(cos, sin);
                }
            }

            return new BandPlan
            {
                Size = m,
                LogSize = logM,
                TileScale = 1.0f / lengthScale,
                HalfTexelOffset = 0.5f * m / FullN,
                BitRev = bitRev,
                Twiddles = twiddles,
                Work = new Vector4[m * m],
                Strip = new Vector4[m * StripCols],
            };
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static float Hash(uint n)
        {
            n = (n << 13) ^ n;
            n = n * (n * n * 15731u + 0x789221u) + unchecked((uint)0x1376312589UL);
            return (n & 0x7fffffffu) / (float)0x7fffffffu;
        }

        private static float Dispersion(float kMag, float gravity, float depth) =>
            MathF.Sqrt(gravity * kMag * MathF.Tanh(MathF.Min(kMag * depth, 20.0f)));

        private static float DispersionDerivative(float kMag, float gravity, float depth)
        {
            float kd = MathF.Min(kMag * depth, 20.0f);
            float th = MathF.Tanh(kd);
            float ch = MathF.Cosh(kd);
            return gravity * (depth * kMag / (ch * ch) + th) / Dispersion(kMag, gravity, depth) * 0.5f;
        }

        private static float TmaCorrection(float omega, float depth, float gravity)
        {
            float omegaH = omega * MathF.Sqrt(depth / gravity);
            if (omegaH <= 1.0f) return 0.5f * omegaH * omegaH;
            if (omegaH < 2.0f) return 1.0f - 0.5f * (2.0f - omegaH) * (2.0f - omegaH);
            return 1.0f;
        }

        private static float Jonswap(float omega, in OceanFFT.SpectrumParameters s, float gravity, float depth)
        {
            float sigma = omega <= s.PeakOmega ? 0.07f : 0.09f;
            float r = MathF.Exp(-(omega - s.PeakOmega) * (omega - s.PeakOmega) / (2.0f * sigma * sigma * s.PeakOmega * s.PeakOmega));
            float oneOverOmega = 1.0f / omega;
            float oneOverOmega2 = oneOverOmega * oneOverOmega;
            float peakOverOmega = s.PeakOmega * oneOverOmega;
            float peakOverOmega2 = peakOverOmega * peakOverOmega;
            return s.Scale * TmaCorrection(omega, depth, gravity)
                * s.Alpha * gravity * gravity
                * (oneOverOmega2 * oneOverOmega2 * oneOverOmega)
                * MathF.Exp(-1.25f * peakOverOmega2 * peakOverOmega2)
                * MathF.Pow(MathF.Abs(s.Gamma), r);
        }

        private static float ShortWavesFade(float kLength, in OceanFFT.SpectrumParameters s) =>
            MathF.Exp(-s.ShortWavesFade * s.ShortWavesFade * kLength * kLength);

        private static float InLayer(float kLength, in OceanFFT.SpectrumParameters s) =>
            kLength >= s.LowCutoff && kLength < s.HighCutoff ? 1.0f : 0.0f;

        private static float NormalizationFactor(float s)
        {
            float s2 = s * s, s3 = s2 * s, s4 = s3 * s;
            if (s < 5.0f)
                return -0.000564f * s4 + 0.00776f * s3 - 0.044f * s2 + 0.192f * s + 0.163f;
            return -4.80e-08f * s4 + 1.07e-05f * s3 - 9.53e-04f * s2 + 5.90e-02f * s + 3.93e-01f;
        }

        private static float SpreadPower(float omega, float peakOmega) =>
            omega > peakOmega
                ? 9.77f * MathF.Pow(MathF.Abs(omega / peakOmega), -2.5f)
                : 6.97f * MathF.Pow(MathF.Abs(omega / peakOmega), 5.0f);

        private static float DirectionSpectrum(float theta, float omega, in OceanFFT.SpectrumParameters s)
        {
            float sp = SpreadPower(omega, s.PeakOmega)
                     + 16.0f * MathF.Tanh(MathF.Min(omega / s.PeakOmega, 20.0f)) * s.Swell * s.Swell;
            float delta = theta - s.Angle;
            float c = MathF.Cos(delta);
            float cosinePower = c > 0.0f ? (2.0f / MathF.PI) * c * c : 0.0f;
            float cosine2s = NormalizationFactor(sp) * MathF.Pow(MathF.Abs(MathF.Cos(0.5f * delta)), 2.0f * sp);
            return cosinePower + (cosine2s - cosinePower) * s.SpreadBlend;
        }

        // ═══════════════════════════════════════════════════════════════════════
        // Per-tick sparse time evolution + L1/L2-blocked AVX2 2D inverse FFT
        // ═══════════════════════════════════════════════════════════════════════

        private static unsafe float EvolveAndFft(BandPlan plan, Vector3[] outTile, float frameTime, Vector2 lambda)
        {
            int m = plan.Size;
            var pairs = plan.Pairs;
            if (m == 0 || pairs.Length == 0)
            {
                if (outTile.Length > 0) Array.Clear(outTile, 0, outTile.Length);
                return 0f;
            }

            int minRow = plan.MinRow;
            int maxRow = plan.MaxRow;
            int activeRows = maxRow - minRow + 1;
            var work = plan.Work;

            // Only clear the active row band [MinRow..MaxRow]: Vertical FFT works in an L1 strip buffer so empty rows stay untouched.
            Array.Clear(work, minRow * m, activeRows * m);

            for (int idx = 0; idx < pairs.Length; idx++)
            {
                ref readonly var pair = ref pairs[idx];
                (float expY, float expX) = MathF.SinCos(-pair.OmegaQ * frameTime);

                // htilde(+k) = ComplexMult(h0, exp) + ComplexMult(h0conj, conj(exp))
                float htX = (pair.H0X * expX - pair.H0Y * expY) + (pair.H0ConjX * expX + pair.H0ConjY * expY);
                float htY = (pair.H0X * expY + pair.H0Y * expX) + (-pair.H0ConjX * expY + pair.H0ConjY * expX);

                // ih = (-htY, htX); dx(+k) = ih * KxNorm, dz(+k) = ih * KyNorm
                float dxX = -htY * pair.KxNorm, dxY = htX * pair.KxNorm;
                float dzX = -htY * pair.KyNorm, dzY = htX * pair.KyNorm;

                work[pair.PosIndex] = new Vector4(dxX - dzY, dxY + dzX, htX, htY);

                // At -k: htilde(-k) = conj(htilde(+k)) = (htX, -htY), and dx(-k) = conj(dx(+k)) = (dxX, -dxY), dz(-k) = (dzX, -dzY)
                if (pair.NegIndex >= 0)
                    work[pair.NegIndex] = new Vector4(dxX + dzY, -dxY + dzX, htX, -htY);
            }

            fixed (Vector4* pWork = work)
            fixed (Vector4* pStrip = plan.Strip)
            fixed (int* pBitRev = plan.BitRev)
            fixed (Vector2* pTwiddles = plan.Twiddles)
            fixed (Vector3* pOut = outTile)
            {
                int logM = plan.LogSize;

                // 1. Horizontal 1D IFFT on non-empty rows only
                for (int r = minRow; r <= maxRow; r++)
                    Fft1DRow(pWork + r * m, m, pBitRev, pTwiddles, logM);

                // 2. Vertical 1D IFFT in L1/L2-resident 16-column strips (64 KB at M=256), bit-reversed on load from
                //    [MinRow..MaxRow] and assembled directly into outTile with (-1)^(x+y) and choppiness.
                float maxAbsY = 0f;
                float lx = lambda.X, lz = lambda.Y;

                for (int xBase = 0; xBase < m; xBase += StripCols)
                {
                    for (int y = 0; y < m; y++)
                    {
                        int srcRow = pBitRev[y];
                        Vector4* dst = pStrip + y * StripCols;
                        if (srcRow >= minRow && srcRow <= maxRow)
                        {
                            Vector4* src = pWork + srcRow * m + xBase;
                            for (int c = 0; c < StripCols; c += 2)
                                Vector256.Load((float*)(src + c)).Store((float*)(dst + c));
                        }
                        else
                        {
                            for (int c = 0; c < StripCols; c += 2)
                                Vector256<float>.Zero.Store((float*)(dst + c));
                        }
                    }

                    FftVerticalStrip(pStrip, m, pTwiddles, logM);

                    for (int y = 0; y < m; y++)
                    {
                        Vector4* rowIn = pStrip + y * StripCols;
                        Vector3* rowOut = pOut + y * m + xBase;
                        float sign = ((xBase + y) & 1) == 0 ? 1.0f : -1.0f;
                        for (int c = 0; c < StripCols; c++)
                        {
                            Vector4 v = rowIn[c];
                            float dy = v.Z * sign;
                            float absY = MathF.Abs(dy);
                            if (absY > maxAbsY) maxAbsY = absY;
                            rowOut[c] = new Vector3(lx * v.X * sign, dy, lz * v.Y * sign);
                            sign = -sign;
                        }
                    }
                }

                return maxAbsY;
            }
        }

        private static unsafe void Fft1DRow(Vector4* row, int m, int* bitRev, Vector2* twiddles, int logM)
        {
            for (int i = 0; i < m; i++)
            {
                int j = bitRev[i];
                if (j > i)
                {
                    Vector4 tmp = row[i];
                    row[i] = row[j];
                    row[j] = tmp;
                }
            }

            bool hasAvx = Avx.IsSupported;
            Vector128<int> swap128 = Vector128.Create(1, 0, 3, 2);

            // Stage 0 (half = 1, twiddle = (1, 0)): pure add/sub
            if (hasAvx && m >= 4)
            {
                // Swap pairs via 128-bit add/sub (each butterfly spans 2 adjacent Vector4s)
                for (int b = 0; b < m; b += 2)
                {
                    Vector128<float> u = Vector128.Load((float*)(row + b));
                    Vector128<float> v = Vector128.Load((float*)(row + b + 1));
                    (u + v).Store((float*)(row + b));
                    (u - v).Store((float*)(row + b + 1));
                }

                for (int s = 1; s < logM; s++)
                {
                    int half = 1 << s;
                    int len = half << 1;
                    Vector2* twStage = twiddles + (half - 1);

                    for (int b = 0; b < m; b += len)
                    {
                        Vector4* uPtr = row + b;
                        Vector4* vPtr = uPtr + half;
                        for (int k = 0; k < half; k += 2)
                        {
                            Vector2 tw0 = twStage[k];
                            Vector2 tw1 = twStage[k + 1];
                            Vector256<float> twX = Vector256.Create(tw0.X, tw0.X, tw0.X, tw0.X, tw1.X, tw1.X, tw1.X, tw1.X);
                            Vector256<float> twY = Vector256.Create(-tw0.Y, tw0.Y, -tw0.Y, tw0.Y, -tw1.Y, tw1.Y, -tw1.Y, tw1.Y);

                            Vector256<float> u = Vector256.Load((float*)(uPtr + k));
                            Vector256<float> raw = Vector256.Load((float*)(vPtr + k));
                            Vector256<float> swapped = Avx.Permute(raw, 0b10_11_00_01);
                            Vector256<float> v = Fma.IsSupported
                                ? Fma.MultiplyAdd(raw, twX, swapped * twY)
                                : raw * twX + swapped * twY;

                            (u + v).Store((float*)(uPtr + k));
                            (u - v).Store((float*)(vPtr + k));
                        }
                    }
                }
                return;
            }

            for (int b = 0; b < m; b += 2)
            {
                Vector128<float> u = Vector128.Load((float*)(row + b));
                Vector128<float> v = Vector128.Load((float*)(row + b + 1));
                (u + v).Store((float*)(row + b));
                (u - v).Store((float*)(row + b + 1));
            }

            for (int s = 1; s < logM; s++)
            {
                int half = 1 << s;
                int len = half << 1;
                Vector2* twStage = twiddles + (half - 1);

                for (int b = 0; b < m; b += len)
                {
                    Vector4* uPtr = row + b;
                    Vector4* vPtr = uPtr + half;
                    for (int k = 0; k < half; k++)
                    {
                        Vector2 tw = twStage[k];
                        Vector128<float> twX = Vector128.Create(tw.X);
                        Vector128<float> twY = Vector128.Create(-tw.Y, tw.Y, -tw.Y, tw.Y);

                        Vector128<float> u = Vector128.Load((float*)(uPtr + k));
                        Vector128<float> raw = Vector128.Load((float*)(vPtr + k));
                        Vector128<float> swapped = Vector128.Shuffle(raw, swap128);
                        Vector128<float> v = raw * twX + swapped * twY;

                        (u + v).Store((float*)(uPtr + k));
                        (u - v).Store((float*)(vPtr + k));
                    }
                }
            }
        }

        private static unsafe void FftVerticalStrip(Vector4* strip, int m, Vector2* twiddles, int logM)
        {
            bool hasAvx = Avx.IsSupported;
            Vector128<int> swap128 = Vector128.Create(1, 0, 3, 2);

            for (int s = 0; s < logM; s++)
            {
                int half = 1 << s;
                int len = half << 1;
                Vector2* twStage = twiddles + (half - 1);

                for (int b = 0; b < m; b += len)
                {
                    for (int k = 0; k < half; k++)
                    {
                        Vector2 tw = twStage[k];
                        Vector4* rowU = strip + (b + k) * StripCols;
                        Vector4* rowV = strip + (b + half + k) * StripCols;

                        if (hasAvx)
                        {
                            Vector256<float> twX = Vector256.Create(tw.X);
                            Vector256<float> twY = Vector256.Create(-tw.Y, tw.Y, -tw.Y, tw.Y, -tw.Y, tw.Y, -tw.Y, tw.Y);

                            for (int c = 0; c < StripCols; c += 2)
                            {
                                Vector256<float> u = Vector256.Load((float*)(rowU + c));
                                Vector256<float> raw = Vector256.Load((float*)(rowV + c));
                                Vector256<float> swapped = Avx.Permute(raw, 0b10_11_00_01);
                                Vector256<float> v = Fma.IsSupported
                                    ? Fma.MultiplyAdd(raw, twX, swapped * twY)
                                    : raw * twX + swapped * twY;

                                (u + v).Store((float*)(rowU + c));
                                (u - v).Store((float*)(rowV + c));
                            }
                        }
                        else
                        {
                            Vector128<float> twX = Vector128.Create(tw.X);
                            Vector128<float> twY = Vector128.Create(-tw.Y, tw.Y, -tw.Y, tw.Y);

                            for (int c = 0; c < StripCols; c++)
                            {
                                Vector128<float> u = Vector128.Load((float*)(rowU + c));
                                Vector128<float> raw = Vector128.Load((float*)(rowV + c));
                                Vector128<float> swapped = Vector128.Shuffle(raw, swap128);
                                Vector128<float> v = raw * twX + swapped * twY;

                                (u + v).Store((float*)(rowU + c));
                                (u - v).Store((float*)(rowV + c));
                            }
                        }
                    }
                }
            }
        }

        // ═══════════════════════════════════════════════════════════════════════
        // Probe evaluation (exact match to underwater_cs.hlsl + ocean_surf.hlsli)
        // ═══════════════════════════════════════════════════════════════════════

        private struct SurfWave
        {
            public Vector2 Envelope;
            public Vector2 Phase;
            public float Hollow;
        }

        private static bool IsNearAnyRiverMouth(Vector2 xz)
        {
            var all = RiverMouths.All;
            if (all.Length == 0) return false;
            const float margin = 20.0f; // covers max horizontal choppy displacement + 0.35 m probe step
            for (int i = 0; i < all.Length; i++)
            {
                var m = all[i];
                float reach = m.Blend + m.HalfWidth + margin;
                if (Vector2.DistanceSquared(xz, m.Centre) <= reach * reach)
                    return true;
            }
            return false;
        }

        private static float SeaHeight(Snapshot snap, Vector2 xz, bool hasMouths, out Vector2 convergedDxz)
        {
            Vector2 p = xz;
            Vector2 dxz = SampleHorizontalDisplacement(snap, p, hasMouths);
            p = xz - dxz;
            convergedDxz = SampleHorizontalDisplacement(snap, p, hasMouths);
            p = xz - convergedDxz;
            return snap.OceanPlaneY + SampleVerticalHeightAt(snap, p, hasMouths);
        }

        private static float SeaHeightWarm(Snapshot snap, Vector2 xz, Vector2 initialDxz, bool hasMouths)
        {
            // At +0.35 m, starting from the centre's converged horizontal offset lands within centimetres of the fixed
            // point on the first guess; one refinement step settles it identically to two steps from zero.
            Vector2 p = xz - initialDxz;
            Vector2 dxz = SampleHorizontalDisplacement(snap, p, hasMouths);
            p = xz - dxz;
            return snap.OceanPlaneY + SampleVerticalHeightAt(snap, p, hasMouths);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void EvalShore(Snapshot snap, Vector2 worldXZ, out bool hasTerrain, out float waveAtten, out float shoreDepth, out float waterDepth, out Vector2 surfUV)
        {
            waveAtten = 1.0f;
            shoreDepth = 1e4f;
            waterDepth = 1e4f;
            surfUV = new Vector2(0.5f);
            hasTerrain = snap.TerrainPages is { HasHeights: true } pages && pages.Resolution >= 2;
            if (!hasTerrain) return;

            pages = snap.TerrainPages!;
            Vector2 terrainUV = (worldXZ - snap.TerrainOrigin) / snap.TerrainSize;
            Vector2 clampedUV = Vector2.Clamp(terrainUV, new Vector2(0.002f), new Vector2(0.998f));
            surfUV = clampedUV;
            float outside = ((terrainUV - clampedUV) * snap.TerrainSize).Length();
            if (outside < 150.0f)
            {
                float cells = pages.Resolution - 1;
                float h = pages.Height01(clampedUV.X * cells, clampedUV.Y * cells);
                float terrainWorldY = snap.TerrainBaseY + h * snap.MaxTerrainHeight;
                waterDepth = snap.OceanPlaneY - terrainWorldY;
                float shoreAtten = Lerp(snap.ShoreMinWave, 1.0f, SmoothStep(0.0f, snap.ShoreDepth, waterDepth));
                float open = SmoothStep(0.0f, 150.0f, outside);
                waveAtten = Lerp(shoreAtten, 1.0f, open);
                shoreDepth = MathF.Max(waterDepth, 0.0f) + open * 1e4f;
            }
        }

        private static Vector2 SampleHorizontalDisplacement(Snapshot snap, Vector2 worldXZ, bool hasMouths)
        {
            EvalShore(snap, worldXZ, out bool hasTerrain, out float waveAtten, out float shoreDepth, out _, out Vector2 surfUV);
            var warp = !snap.DisableShoreWarp && hasTerrain ? snap.ShoreWarp : null;
            Vector2 totalXZ = Vector2.Zero;

            for (int i = 0; i < snap.BandCount; i++)
            {
                int m = snap.Sizes[i];
                if (m == 0) continue;

                Vector2 p = worldXZ;
                float amp;
                Vector2 turn = new Vector2(1.0f, 0.0f);
                int slice = warp != null ? FindWarpSlice(warp, i) : -1;

                if (slice >= 0)
                    SampleBandWarp(warp!, slice, worldXZ, surfUV, out p, out amp, out _, out turn, out _);
                else
                    amp = Lerp(waveAtten, 1.0f, Math.Clamp(shoreDepth * snap.TileScales[i] * 8.0f, 0.0f, 1.0f));

                Vector2 cs = BandCosSin[i & 7];
                Vector2 uv = new Vector2(p.X * cs.X - p.Y * cs.Y, p.X * cs.Y + p.Y * cs.X) * snap.TileScales[i];
                Vector3 d = SampleTileBilinear(snap.Tiles[i], m, uv, snap.HalfTexelOffsets[i]);
                Vector2 dxz = new Vector2(d.X * cs.X + d.Z * cs.Y, -d.X * cs.Y + d.Z * cs.X);
                dxz = new Vector2(dxz.X * turn.X - dxz.Y * turn.Y, dxz.X * turn.Y + dxz.Y * turn.X);
                totalXZ += dxz * amp;
            }

            if (warp != null && warp.Bands.Length > 0 && shoreDepth < 1e3f)
            {
                float sideways = totalXZ.Length();
                float sideScale = MathF.Min(1.0f, MathF.Max(shoreDepth, 0.05f) / MathF.Max(sideways, 1e-4f));
                totalXZ *= sideScale;
            }

            if (hasMouths)
                totalXZ *= RiverMouths.WavesLeftAt(worldXZ.X, worldXZ.Y);

            return totalXZ;
        }

        private static float SampleVerticalHeightAt(Snapshot snap, Vector2 worldXZ, bool hasMouths)
        {
            EvalShore(snap, worldXZ, out bool hasTerrain, out float waveAtten, out float shoreDepth, out float waterDepth, out Vector2 surfUV);
            var warp = !snap.DisableShoreWarp && hasTerrain ? snap.ShoreWarp : null;
            SurfWave surf = default;
            float totalY = 0f;

            for (int i = 0; i < snap.BandCount; i++)
            {
                int m = snap.Sizes[i];
                if (m == 0) continue;

                Vector2 p = worldXZ;
                float amp;
                Vector2 turn = new Vector2(1.0f, 0.0f);
                Vector2 heading = new Vector2(1.0f, 0.0f);
                int slice = warp != null ? FindWarpSlice(warp, i) : -1;

                if (slice >= 0)
                {
                    SampleBandWarp(warp!, slice, worldXZ, surfUV, out p, out amp, out float hollow, out turn, out heading);
                    if (hollow > surf.Hollow) surf.Hollow = hollow;
                }
                else
                {
                    amp = Lerp(waveAtten, 1.0f, Math.Clamp(shoreDepth * snap.TileScales[i] * 8.0f, 0.0f, 1.0f));
                }

                Vector2 cs = BandCosSin[i & 7];
                Vector2 uv = new Vector2(p.X * cs.X - p.Y * cs.Y, p.X * cs.Y + p.Y * cs.X) * snap.TileScales[i];
                Vector3 d = SampleTileBicubic(snap.Tiles[i], m, uv, snap.HalfTexelOffsets[i]);

                if (slice >= 0)
                {
                    Vector2 dxz = new Vector2(d.X * cs.X + d.Z * cs.Y, -d.X * cs.Y + d.Z * cs.X);
                    dxz = new Vector2(dxz.X * turn.X - dxz.Y * turn.Y, dxz.X * turn.Y + dxz.Y * turn.X);
                    AddSurfWave(ref surf, snap.Choppiness, new Vector3(dxz.X, d.Y, dxz.Y) * amp, heading, slice);
                }

                totalY += d.Y * amp;
            }

            if (warp != null && warp.Bands.Length > 0 && shoreDepth < 1e3f)
            {
                float lim = (totalY > 0.0f ? 0.6f : 0.8f) * MathF.Max(shoreDepth, 0.02f);
                totalY = lim * MathF.Tanh(totalY / lim);

                float swashZone = 1.0f - SmoothStep(0.0f, SwashDepth, waterDepth);
                float level = SwashLevel(in surf, snap.ShoreSurge);
                if (waterDepth < 0.0f)
                {
                    float sand = -waterDepth;
                    float ridge = sand + surf.Hollow;
                    float inHollow = SmoothStep(0.02f, 0.1f, surf.Hollow);
                    float topped = SmoothStep(ridge - 0.05f, ridge + 0.05f, level);
                    level = Lerp(level, sand - 0.3f, inHollow * (1.0f - topped));
                }
                totalY = Lerp(totalY, level, swashZone);
            }

            if (hasMouths)
                totalY *= RiverMouths.WavesLeftAt(worldXZ.X, worldXZ.Y);

            return totalY;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int FindWarpSlice(ShoreWarp.Result warp, int band)
        {
            var bands = warp.Bands;
            for (int s = 0; s < bands.Length && s < ShoreWarp.MaxBands; s++)
                if (bands[s].Index == band) return s;
            return -1;
        }

        private static float MeasureMaxWarpAmp(ShoreWarp.Result? warp)
        {
            if (warp == null || warp.Bands.Length == 0 || warp.Warp.Length == 0) return 1f;
            float max = 1f;
            int count = warp.Size * warp.Size;
            int slices = Math.Min(warp.Bands.Length, ShoreWarp.MaxBands);
            var arr = warp.Warp;
            for (int s = 0; s < slices; s++)
            {
                int o = s * count * 4;
                for (int i = 0; i < count; i++)
                {
                    float a = arr[o + i * 4 + 2];
                    if (a > max) max = a;
                }
            }
            return max;
        }

        private static void SampleBandWarp(ShoreWarp.Result warp, int slice, Vector2 worldXZ, Vector2 terrainUV,
            out Vector2 u, out float amp, out float hollow, out Vector2 turn, out Vector2 heading)
        {
            int n = warp.Size;
            float fx = Math.Clamp(terrainUV.X, 0.0f, 1.0f) * (n - 1);
            float fz = Math.Clamp(terrainUV.Y, 0.0f, 1.0f) * (n - 1);
            int x0 = Math.Min((int)fx, n - 2);
            int z0 = Math.Min((int)fz, n - 2);
            float tx = fx - x0, tz = fz - z0;

            int sliceBase = slice * n * n * 4;
            int i00 = sliceBase + (z0 * n + x0) * 4;
            int i10 = i00 + 4;
            int i01 = i00 + n * 4;
            int i11 = i01 + 4;

            float w00 = (1.0f - tx) * (1.0f - tz);
            float w10 = tx * (1.0f - tz);
            float w01 = (1.0f - tx) * tz;
            float w11 = tx * tz;

            var wArr = warp.Warp;
            float dux = wArr[i00] * w00 + wArr[i10] * w10 + wArr[i01] * w01 + wArr[i11] * w11;
            float duz = wArr[i00 + 1] * w00 + wArr[i10 + 1] * w10 + wArr[i01 + 1] * w01 + wArr[i11 + 1] * w11;
            amp = wArr[i00 + 2] * w00 + wArr[i10 + 2] * w10 + wArr[i01 + 2] * w01 + wArr[i11 + 2] * w11;
            hollow = wArr[i00 + 3] * w00 + wArr[i10 + 3] * w10 + wArr[i01 + 3] * w01 + wArr[i11 + 3] * w11;
            u = worldXZ + new Vector2(dux, duz);

            var jArr = warp.Jacobian;
            float j0 = (float)jArr[i00] * w00 + (float)jArr[i10] * w10 + (float)jArr[i01] * w01 + (float)jArr[i11] * w11;
            float j1 = (float)jArr[i00 + 1] * w00 + (float)jArr[i10 + 1] * w10 + (float)jArr[i01 + 1] * w01 + (float)jArr[i11 + 1] * w11;
            float j2 = (float)jArr[i00 + 2] * w00 + (float)jArr[i10 + 2] * w10 + (float)jArr[i01 + 2] * w01 + (float)jArr[i11 + 2] * w11;
            float j3 = (float)jArr[i00 + 3] * w00 + (float)jArr[i10 + 3] * w10 + (float)jArr[i01 + 3] * w01 + (float)jArr[i11 + 3] * w11;

            Vector2 d = warp.Bands[slice].Direction;
            // HLSL mul(d, float2x2(j0, j1, j2, j3)) = J^T * d
            Vector2 r = new Vector2(d.X * j0 + d.Y * j2, d.X * j1 + d.Y * j3);
            float rInv = 1.0f / MathF.Sqrt(MathF.Max(r.X * r.X + r.Y * r.Y, 1e-12f));
            r *= rInv;
            turn = new Vector2(d.X * r.X + d.Y * r.Y, d.X * r.Y - d.Y * r.X);
            heading = r;
        }

        private static void AddSurfWave(ref SurfWave s, float choppiness, Vector3 d, Vector2 heading, int slice)
        {
            float quadrature = -(d.X * heading.X + d.Z * heading.Y) / MathF.Max(choppiness, 0.05f);
            float envelope = MathF.Sqrt(d.Y * d.Y + quadrature * quadrature);
            float phase = MathF.Atan2(quadrature, d.Y);
            if (slice == 0) { s.Envelope.X = envelope; s.Phase.X = phase; }
            else { s.Envelope.Y = envelope; s.Phase.Y = phase; }
        }

        private static float SwashRise(float phase)
        {
            float cycle = Frac(1.0f - phase / (2.0f * MathF.PI));
            return cycle < SurgeRise ? SmoothStep(0.0f, SurgeRise, cycle) : 1.0f - SmoothStep(SurgeRise, 1.0f, cycle);
        }

        private static float SwashLevel(in SurfWave s, float maxRunUp)
        {
            float e2 = s.Envelope.X * s.Envelope.X + s.Envelope.Y * s.Envelope.Y;
            float denom = MathF.Max(e2, 1e-8f);
            float shareX = (s.Envelope.X * s.Envelope.X) / denom;
            float shareY = (s.Envelope.Y * s.Envelope.Y) / denom;
            float rise = SwashRise(s.Phase.X) * shareX + SwashRise(s.Phase.Y) * shareY;
            float runUp = MathF.Min(SwashRunup * 2.0f * MathF.Sqrt(e2), maxRunUp);
            return Lerp(-SwashDrawdown * runUp, runUp, rise);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector3 SampleTileBilinear(Vector3[] tile, int m, Vector2 uv, float halfTexelOffset)
        {
            int mask = m - 1;
            float fx = uv.X * m - halfTexelOffset;
            float fz = uv.Y * m - halfTexelOffset;
            int ix = (int)MathF.Floor(fx);
            int iz = (int)MathF.Floor(fz);
            float tx = fx - ix;
            float tz = fz - iz;

            int x0 = ix & mask, x1 = (ix + 1) & mask;
            int r0 = (iz & mask) * m;
            int r1 = ((iz + 1) & mask) * m;

            Vector3 a = tile[r0 + x0] + (tile[r0 + x1] - tile[r0 + x0]) * tx;
            Vector3 b = tile[r1 + x0] + (tile[r1 + x1] - tile[r1 + x0]) * tx;
            return a + (b - a) * tz;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector3 SampleTileBicubic(Vector3[] tile, int m, Vector2 uv, float halfTexelOffset)
        {
            int mask = m - 1;
            float fx = uv.X * m - halfTexelOffset;
            float fz = uv.Y * m - halfTexelOffset;
            int ix = (int)MathF.Floor(fx);
            int iz = (int)MathF.Floor(fz);
            float tx = fx - ix;
            float tz = fz - iz;

            CatmullRomWeights(tx, out float wx0, out float wx1, out float wx2, out float wx3);
            CatmullRomWeights(tz, out float wz0, out float wz1, out float wz2, out float wz3);

            int x0 = (ix - 1) & mask, x1 = ix & mask, x2 = (ix + 1) & mask, x3 = (ix + 2) & mask;
            int r0 = ((iz - 1) & mask) * m;
            int r1 = (iz & mask) * m;
            int r2 = ((iz + 1) & mask) * m;
            int r3 = ((iz + 2) & mask) * m;

            Vector3 row0 = tile[r0 + x0] * wx0 + tile[r0 + x1] * wx1 + tile[r0 + x2] * wx2 + tile[r0 + x3] * wx3;
            Vector3 row1 = tile[r1 + x0] * wx0 + tile[r1 + x1] * wx1 + tile[r1 + x2] * wx2 + tile[r1 + x3] * wx3;
            Vector3 row2 = tile[r2 + x0] * wx0 + tile[r2 + x1] * wx1 + tile[r2 + x2] * wx2 + tile[r2 + x3] * wx3;
            Vector3 row3 = tile[r3 + x0] * wx0 + tile[r3 + x1] * wx1 + tile[r3 + x2] * wx2 + tile[r3 + x3] * wx3;
            return row0 * wz0 + row1 * wz1 + row2 * wz2 + row3 * wz3;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void CatmullRomWeights(float t, out float w0, out float w1, out float w2, out float w3)
        {
            float t2 = t * t, t3 = t2 * t;
            w0 = 0.5f * (-t3 + 2.0f * t2 - t);
            w1 = 0.5f * (3.0f * t3 - 5.0f * t2 + 2.0f);
            w2 = 0.5f * (-3.0f * t3 + 4.0f * t2 + t);
            w3 = 0.5f * (t3 - t2);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static float Lerp(float a, float b, float t) => a + (b - a) * t;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static float Frac(float x) => x - MathF.Floor(x);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static float SmoothStep(float edge0, float edge1, float x)
        {
            float t = Math.Clamp((x - edge0) / MathF.Max(edge1 - edge0, 1e-6f), 0.0f, 1.0f);
            return t * t * (3.0f - 2.0f * t);
        }
    }
}
