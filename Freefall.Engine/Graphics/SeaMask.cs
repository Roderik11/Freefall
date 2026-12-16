using System;
using Freefall.Base;
using Vortice.Direct3D12;
using Vortice.DXGI;

namespace Freefall.Graphics
{
    /// <summary>
    /// Where the open sea is. The ocean is one endless plane at its entity's height, so without this it showed
    /// wherever the ground dips below that level: in a lake bed dug deeper than the sea, in a hall under a hill.
    /// The mask floods the terrain's heights from its border across every sample below sea level. What the flood
    /// reaches is sea; the rest (land, and low ground enclosed by higher ground) is not, and the ocean draws nothing
    /// there (ocean.fx OutsideSea). Past the terrain it is all sea.
    ///
    /// Decided by the ground seen from above: a cave under a hill is never sea, a tunnel under the seabed still is
    /// (the plane above it is hidden by its ceiling unless the tunnel reaches up through sea level).
    ///
    /// OceanRenderer builds it on a worker from the CPU height field whenever the terrain's heights are read back
    /// (EngineMsg.TerrainHeightsChanged) or the sea level moves, and uploads it here: R8, laid out like the heightmap.
    /// </summary>
    public sealed class SeaMask : IDisposable
    {
        /// <summary>
        /// How far the sea reaches up the land past the still waterline (m), at most: over land up to
        /// <see cref="BeachReachHeight"/> above the sea. Waves and the swash run up the beach above sea level, and a mask
        /// that ended short of them cut them off along a hard line (the surf's swash runs 15–20 m up a flat beach: the
        /// reach was a flat 8 m until 2026-10-19). Never crosses into enclosed low ground.
        /// </summary>
        public const float BeachReach = 60f;

        /// <summary>How high above the still sea the beach reach goes (m): no swash wets the land higher than this.</summary>
        public const float BeachReachHeight = 2.5f;

        /// <summary>Most cells along a side: a 4097² heightmap is flooded at every second sample (2 m on a 4 km terrain).</summary>
        public const int MaxSize = 2049;

        /// <summary>
        /// A river that meets the sea (Graphics.RiverMouth), for the flood: its mouth's line and its course up from it.
        /// The sea ends at the line: its course is closed to the flood however deep its bed lies (a river's bed may lie
        /// under sea level right up from its mouth; the sea took it for an inlet and drew itself up the river, over and
        /// under the river's own water), and its mouth is sea, wherever the flood itself got to (a narrow channel across
        /// a beach falls between the mask's cells).
        /// </summary>
        public struct River
        {
            public System.Numerics.Vector2 Centre, Seaward;
            public float HalfWidth;
            public System.Numerics.Vector2[] Course;    // world xz, the mouth first
            public float[] HalfWidths;
        }

        /// <summary>A flooded mask, ready to upload: Size² bytes, row-major (row = terrain Z), 255 = sea.</summary>
        public sealed class Result
        {
            public byte[] Cells = Array.Empty<byte>();
            public int Size;
            public float SeaLevel;
            public float SeaShare;          // of the terrain's cells, incl. the beaches
            public double Milliseconds;     // the flood
            public uint[]? Reach;           // where the sea's quadtree finds sea, coarse (OceanQuadtree.BuildReach); built with it
            public float[]? Open;           // how much open sea lies round each place, OpenTexels² (MeasureOpen); built with it
            public float[]? Shallowest;     // the shallowest sea a wave could break in, SurfTexels² (MeasureSurf); built with it
        }

        /// <summary>Texels a side of <see cref="Result.Shallowest"/>: 62.5 m at 16 km.</summary>
        public const int SurfTexels = 256;

        /// <summary>The least depth the surf stands in (m): ShoreAt's first test in the surf's spawn, ocean_surf.hlsli
        /// SURF_FOAM_END.x. Shallower water is the swash, up the beach.</summary>
        public const float SurfFoamStart = 0.3f;

        /// <summary>
        /// Where the surf could stand (<see cref="Result.Shallowest"/>): per texel the shallowest of its sea cells that are at
        /// least <see cref="SurfFoamStart"/> deep, in metres; +∞ where it has none (land, deep sea, a lake bed or a hall below
        /// sea level that the sea does not reach). What tells the surf's lips and its spray whether any of it can be near the
        /// camera (OceanRenderer.SurfNear): a texel whose shallowest sea is too deep for any wave to break has none. The
        /// worker that built the mask, before it is handed out; the heights it was built from.
        /// </summary>
        public static void MeasureSurf(Result mask, Assets.TerrainPages heights, float seaLevel01, float maxHeight)
        {
            int size = mask.Size, n = SurfTexels;
            if (size < 2 || mask.Cells.Length < size * size || heights.Resolution < 2) return;
            int step = Math.Max(1, (heights.Resolution - 1) / (size - 1));     // as Build took the heights
            var shallowest = new float[n * n];
            Array.Fill(shallowest, float.PositiveInfinity);
            var column = new int[size];
            for (int i = 0; i < size; i++) column[i] = Math.Min(n - 1, i * n / (size - 1));
            for (int j = 0; j < size; j++)
            {
                int row = j * size, texelRow = column[j] * n;
                for (int i = 0; i < size; i++)
                {
                    if (mask.Cells[row + i] < 128) continue;
                    float depth = (seaLevel01 - heights.Sample01(i * step, j * step)) * maxHeight;
                    if (depth < SurfFoamStart) continue;
                    ref float least = ref shallowest[texelRow + column[i]];
                    if (depth < least) least = depth;
                }
            }
            mask.Shallowest = shallowest;
        }

        /// <summary>Texels a side of the open sea round a place (<see cref="Result.Open"/>): 125 m at 16 km.</summary>
        public const int OpenTexels = 128;

        /// <summary>
        /// How far round a place the open sea is taken in (m): the wind gets up over the water within about a kilometre
        /// of a shore, so the wind at a place turns from the land's to the sea's (Climate.SeaWindiness) as a ship stands
        /// out: half way at the waterline of a straight coast, all of it some 750 m out.
        /// </summary>
        public const float OpenRadius = 750f;

        /// <summary>
        /// Measure how much of the ground round each place is open sea, 0..1 (<see cref="Result.Open"/>): each texel's
        /// share of sea cells, averaged over a box <see cref="OpenRadius"/> each way; past the terrain all sea. The
        /// worker that built the mask, before it is handed out.
        /// </summary>
        public static void MeasureOpen(Result mask, float terrainMetres)
        {
            int size = mask.Size, n = OpenTexels;
            if (size < 2 || mask.Cells.Length < size * size || terrainMetres <= 0f) return;

            // Each texel's share of the mask's cells that are sea
            var sea = new int[n * n];
            var all = new int[n * n];
            for (int j = 0; j < size; j++)
            {
                int row = j * size, texelRow = Math.Min(n - 1, j * n / (size - 1)) * n;
                for (int i = 0; i < size; i++)
                {
                    int g = texelRow + Math.Min(n - 1, i * n / (size - 1));
                    all[g]++;
                    if (mask.Cells[row + i] >= 128) sea[g]++;
                }
            }
            var share = new float[n * n];
            for (int g = 0; g < share.Length; g++) share[g] = all[g] > 0 ? (float)sea[g] / all[g] : 1f;

            // Averaged over the box round it, along x then along z
            int r = Math.Max(1, (int)MathF.Round(OpenRadius * n / terrainMetres));
            float k = 1f / (2 * r + 1);
            var along = new float[n * n];
            var open = new float[n * n];
            for (int z = 0; z < n; z++)
            for (int x = 0; x < n; x++)
            {
                float sum = 0f;
                for (int d = -r; d <= r; d++)
                {
                    int xi = x + d;
                    sum += xi < 0 || xi >= n ? 1f : share[z * n + xi];
                }
                along[z * n + x] = sum * k;
            }
            for (int z = 0; z < n; z++)
            for (int x = 0; x < n; x++)
            {
                float sum = 0f;
                for (int d = -r; d <= r; d++)
                {
                    int zi = z + d;
                    sum += zi < 0 || zi >= n ? 1f : along[zi * n + x];
                }
                open[z * n + x] = sum * k;
            }
            mask.Open = open;
        }

        private ID3D12Resource? _texture;
        private uint _srv;
        private int _size;

        /// <summary>Bindless SRV of the mask; 0 until the first upload (the ocean then draws everywhere).</summary>
        public uint Srv => _srv;

        /// <summary>
        /// Flood the terrain's heights (the CPU store: values 0..1 of the terrain's MaxHeight) from its border across every
        /// sample below <paramref name="seaLevel01"/>, then let the sea reach up the land (<see cref="BeachReach"/>,
        /// <see cref="BeachReachHeight"/>). <paramref name="sampleSpacing"/> is the distance between two height samples
        /// (m). Any thread: a store is never changed.
        /// </summary>
        public static Result Build(Assets.TerrainPages heights, float seaLevel01, float sampleSpacing, float seaLevel, float maxHeight)
            => Build(heights, seaLevel01, sampleSpacing, seaLevel, maxHeight, null, default);

        /// <summary>
        /// As above, with the rivers that meet the sea (<see cref="River"/>); <paramref name="origin"/> is the terrain's
        /// corner in the world (xz), for where they lie on the mask.
        /// </summary>
        public static Result Build(Assets.TerrainPages heights, float seaLevel01, float sampleSpacing, float seaLevel, float maxHeight,
                                   River[]? rivers, System.Numerics.Vector2 origin)
        {
            long start = System.Diagnostics.Stopwatch.GetTimestamp();
            int res = heights.Resolution;
            int step = 1;
            while ((res - 1) / step + 1 > MaxSize) step *= 2;
            int size = (res - 1) / step + 1;
            int count = size * size;

            // The flood's scratch in native memory (NativeGrid): 24 MiB of large objects per flood of a 2049² mask as
            // arrays (ram.md). The cells are the result
            using var below = new NativeGrid<bool>(count);
            for (int z = 0; z < size; z++)
            for (int x = 0; x < size; x++)
                below[z * size + x] = heights.Sample01(x * step, z * step) < seaLevel01;

            var cells = new byte[count];
            using var queue = new NativeGrid<int>(count);
            int head = 0, tail = 0;

            // The rivers that meet the sea: their courses closed, from a cell and a half up from the mouth's line (the
            // ocean cuts itself at the line per pixel, and the mask's round edge must lie past it) and as far to either
            // side of the water (two cells touching at a corner must not let the flood round it)
            using var closed = new NativeGrid<bool>(rivers is { Length: > 0 } ? count : 0);
            float cell = Math.Max(sampleSpacing * step, 0.01f);
            if (rivers is { Length: > 0 })
            {
                float margin = 1.5f * cell, open = 1.5f * cell;
                foreach (var river in rivers)
                {
                    // Never at the mouth itself or seaward of it: the course is closed as a band round each of its
                    // segments, and a band's round end reaches as far past the mouth's line as the river is wide (the
                    // Great River's: a dry patch 100 m out into the sea, the first time this ran)
                    float near = 3f * (river.HalfWidth + margin);
                    float along = 0f;
                    for (int k = 0; k + 1 < river.Course.Length; k++)
                    {
                        var a = river.Course[k];
                        var b = river.Course[k + 1];
                        var ab = b - a;
                        float length = ab.Length();
                        if (length < 1e-4f) continue;
                        float around = MathF.Max(river.HalfWidths[k], river.HalfWidths[k + 1]) + margin;
                        int x0 = Math.Max(0, (int)MathF.Floor((MathF.Min(a.X, b.X) - around - origin.X) / cell));
                        int x1 = Math.Min(size - 1, (int)MathF.Ceiling((MathF.Max(a.X, b.X) + around - origin.X) / cell));
                        int z0 = Math.Max(0, (int)MathF.Floor((MathF.Min(a.Y, b.Y) - around - origin.Y) / cell));
                        int z1 = Math.Min(size - 1, (int)MathF.Ceiling((MathF.Max(a.Y, b.Y) + around - origin.Y) / cell));
                        for (int z = z0; z <= z1; z++)
                        for (int x = x0; x <= x1; x++)
                        {
                            var p = new System.Numerics.Vector2(origin.X + x * cell, origin.Y + z * cell);
                            float t = Math.Clamp(System.Numerics.Vector2.Dot(p - a, ab) / (length * length), 0f, 1f);
                            if (along + t * length < open) continue;
                            if (System.Numerics.Vector2.DistanceSquared(p, a + ab * t) > around * around) continue;
                            var q = p - river.Centre;
                            if (System.Numerics.Vector2.Dot(q, river.Seaward) > -open && q.LengthSquared() < near * near) continue;
                            below[z * size + x] = false;
                            closed[z * size + x] = true;
                        }
                        along += length;
                    }
                }
                // Their mouths are sea: from the closed course's end to a cell past the line, as wide as the river
                foreach (var river in rivers)
                {
                    var across = new System.Numerics.Vector2(-river.Seaward.Y, river.Seaward.X);
                    float wide = MathF.Max(river.HalfWidth, 0.75f * cell);
                    float around = wide + open + cell;
                    int x0 = Math.Max(0, (int)MathF.Floor((river.Centre.X - around - origin.X) / cell));
                    int x1 = Math.Min(size - 1, (int)MathF.Ceiling((river.Centre.X + around - origin.X) / cell));
                    int z0 = Math.Max(0, (int)MathF.Floor((river.Centre.Y - around - origin.Y) / cell));
                    int z1 = Math.Min(size - 1, (int)MathF.Ceiling((river.Centre.Y + around - origin.Y) / cell));
                    for (int z = z0; z <= z1; z++)
                    for (int x = x0; x <= x1; x++)
                    {
                        var q = new System.Numerics.Vector2(origin.X + x * cell, origin.Y + z * cell) - river.Centre;
                        float d = System.Numerics.Vector2.Dot(q, river.Seaward);
                        if (d < -open || d > cell || MathF.Abs(System.Numerics.Vector2.Dot(q, across)) > wide) continue;
                        int i = z * size + x;
                        if (closed[i]) continue;        // another river's course
                        below[i] = true;
                        if (cells[i] != 0) continue;
                        cells[i] = 255;
                        queue[tail++] = i;
                    }
                }
            }

            // The open sea comes in from beyond the terrain: every border cell below sea level is sea
            void Seed(int i)
            {
                if (!below[i] || cells[i] != 0) return;
                cells[i] = 255;
                queue[tail++] = i;
            }
            for (int k = 0; k < size; k++)
            {
                Seed(k);
                Seed((size - 1) * size + k);
                Seed(k * size);
                Seed(k * size + size - 1);
            }

            // Flood across low ground (4-connected: two cells touching at a corner do not let the sea through)
            while (head < tail)
            {
                int i = queue[head++];
                int x = i % size, z = i / size;
                if (x > 0) Flood(i - 1);
                if (x < size - 1) Flood(i + 1);
                if (z > 0) Flood(i - size);
                if (z < size - 1) Flood(i + size);
            }
            void Flood(int n)
            {
                if (cells[n] != 0 || !below[n]) return;
                cells[n] = 255;
                queue[tail++] = n;
            }

            // Up the beaches: land within BeachReach of the sea and lower than BeachReachHeight over it, never into low
            // ground the sea did not reach
            int reach = Math.Clamp((int)MathF.Ceiling(BeachReach / Math.Max(sampleSpacing * step, 0.01f)), 1, 255);
            float reachTop01 = seaLevel01 + BeachReachHeight / Math.Max(maxHeight, 0.001f);
            using var distance = new NativeGrid<byte>(count);
            head = 0;
            tail = 0;
            for (int i = 0; i < count; i++)
                if (cells[i] != 0) queue[tail++] = i;
            while (head < tail)
            {
                int i = queue[head++];
                int d = distance[i];
                if (d >= reach) continue;
                int x = i % size, z = i / size;
                for (int dz = -1; dz <= 1; dz++)
                for (int dx = -1; dx <= 1; dx++)
                {
                    int nx = x + dx, nz = z + dz;
                    if ((dx | dz) == 0 || nx < 0 || nz < 0 || nx >= size || nz >= size) continue;
                    int n = nz * size + nx;
                    if (cells[n] != 0 || below[n] || heights.Sample01(nx * step, nz * step) > reachTop01) continue;
                    if (closed.Length > 0 && closed[n]) continue;   // not up a river that meets the sea
                    cells[n] = 255;
                    distance[n] = (byte)(d + 1);
                    queue[tail++] = n;
                }
            }

            return new Result
            {
                Cells = cells, Size = size, SeaLevel = seaLevel,
                SeaShare = (float)tail / count,
                Milliseconds = System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalMilliseconds,
            };
        }

        /// <summary>Copy a built mask into the texture (made anew when its size changed). Main thread; the copy runs
        /// at the start of the next frame's opaque pass, before the forward pass draws the sea.</summary>
        public unsafe void Upload(Result mask)
        {
            var device = Engine.Device;
            int size = mask.Size;

            if (_texture == null || _size != size)
            {
                device.DeferDispose(_texture);
                if (_srv != 0) device.DeferReleaseBindlessIndex(_srv);

                _texture = device.CreateTexture2D(Format.R8_UNorm, size, size, 1, 1, ResourceFlags.None, ResourceStates.Common);
                _srv = device.AllocateBindlessIndex();
                device.NativeDevice.CreateShaderResourceView(_texture,
                    new ShaderResourceViewDescription
                    {
                        Format = Format.R8_UNorm,
                        ViewDimension = ShaderResourceViewDimension.Texture2D,
                        Shader4ComponentMapping = ShaderComponentMapping.Default,
                        Texture2D = new Texture2DShaderResourceView { MostDetailedMip = 0, MipLevels = 1 }
                    }, device.GetCpuHandle(_srv));
                _size = size;
            }

            int rowPitch = (size + 255) & ~255;
            var upload = device.CreateCommittedResource(
                new HeapProperties(HeapType.Upload), HeapFlags.None,
                ResourceDescription.Buffer((ulong)(rowPitch * size)), ResourceStates.GenericRead, null);

            void* data;
            upload.Map(0, null, &data);
            fixed (byte* src = mask.Cells)
                for (int z = 0; z < size; z++)
                    Buffer.MemoryCopy(src + (long)z * size, (byte*)data + (long)z * rowPitch, size, size);
            upload.Unmap(0);

            var footprint = new PlacedSubresourceFootPrint
            {
                Offset = 0,
                Footprint = new SubresourceFootPrint(Format.R8_UNorm, (uint)size, (uint)size, 1, (uint)rowPitch)
            };
            var tex = _texture;
            CommandBuffer.Enqueue(RenderPass.Opaque, list =>
            {
                list.ResourceBarrierTransition(tex, ResourceStates.Common, ResourceStates.CopyDest);
                list.CopyTextureRegion(new TextureCopyLocation(tex, 0), 0, 0, 0, new TextureCopyLocation(upload, footprint));
                list.ResourceBarrierTransition(tex, ResourceStates.CopyDest, ResourceStates.Common);
            });
            device.DeferDispose(upload);   // until the frames that copy from it are done

            Debug.LogAlways($"[SeaMask] {size}² cells at sea level {mask.SeaLevel:0.##} m: {mask.SeaShare:P1} sea (beaches included), flooded in {mask.Milliseconds:0} ms");
        }

        public void Dispose()
        {
            var device = Engine.Device;
            device.DeferDispose(_texture);
            if (_srv != 0) device.DeferReleaseBindlessIndex(_srv);
            _texture = null;
            _srv = 0;
        }
    }
}
