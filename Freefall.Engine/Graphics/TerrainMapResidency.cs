using System;
using System.Collections.Generic;
using System.Numerics;

namespace Freefall.Graphics
{
    /// <summary>
    /// A terrain map kept as pages of <see cref="TerrainMapResidency.PageTexels"/> texels a side in a pool (the paint,
    /// <see cref="PaintPool"/>; the decoration control, <see cref="DecoPool"/>): which page is in which slot, the border
    /// round each page, and the resource whose replacement means a new, empty pool.
    /// </summary>
    public interface IPagedMap
    {
        PageSlots Slots { get; }
        /// <summary>The pool's texture: another object means the pool was made again and holds nothing yet.</summary>
        object? Resource { get; }
        /// <summary>Texels round a page.</summary>
        int Border { get; }
    }

    /// <summary>
    /// Which pages of a paged terrain map (<see cref="IPagedMap"/>: the paint, TERRAIN_PAGES_PLAN.md 5b; the decoration
    /// control, 5c) its pool holds and which to bake this frame: N pages a side per level round the camera
    /// (<c>EngineSettings.TerrainPaintPages</c>, <c>TerrainDecoPages</c>), every page of the levels that have fewer; a page
    /// is let go half a page beyond its window. Pages are baked on arrival from the stamps, the coarsest and nearest first,
    /// a budget a frame; a page arrives over a coarser one already baked, so the ground is never without the map once the
    /// first fill is done. Pages over an edit (or new heights) are dirty and bake again: in the level 0 window at once, so
    /// an edit shows as it is dragged, the rest within the budget. With N = 0 every level 0 page is resident (the whole
    /// map at full detail).
    /// </summary>
    public sealed class TerrainMapResidency
    {
        /// <summary>Texels a page holds a side, at every level and for every map.</summary>
        public const int PageTexels = 256;

        private readonly IPagedMap _pool;
        private readonly HashSet<(int level, int px, int py)> _dirty = new();
        // Dirty, but not from an edit (a decoration page whose paint arrived under it): baked in the frames' budget, never
        // at once. Until 2026-12-04 those went the edits' way, up to four whole pages a frame outside the budget, which
        // made a flight's worst decoration frames (78 ms of GPU on TestWorld)
        private readonly HashSet<(int level, int px, int py)> _dirtyLater = new();
        // Per level, the GPU milliseconds a slot row of a page took lately (the slices' timestamps, Report); NaN until one
        private double[] _levelMsPerRow = Array.Empty<double>();

        /// <summary>Dirty pages of the level 0 window baked whole in the frame they turned dirty, at most (Update).</summary>
        private const int DirtyAtOnce = 4;
        private readonly List<PageBake> _bakes = new();
        private readonly List<(float key, int level, int px, int py)> _candidates = new();
        private object? _poolTexture;
        private Vector2 _chosenAt = new(float.NaN);
        private int _chosenSide = -1;

        public TerrainMapResidency(IPagedMap pool) => _pool = pool;

        public IPagedMap Pool => _pool;

        /// <summary>Pages waiting for a slot or a bake after the last <see cref="Update"/>.</summary>
        public int Waiting { get; private set; }

        /// <summary>Pages baked last frame.</summary>
        public int BakedLastFrame { get; private set; }

        /// <summary>Level 0 pages a side for a map of this many texels.</summary>
        public static int PagesAcrossFor(int texels) => Math.Max(1, (texels + PageTexels - 1) / PageTexels);

        /// <summary>
        /// Page slots the windows can hold for a map of this many texels and N pages a side per level: 0 when N is 0 or
        /// the level 0 window would take every level 0 page anyway (every page resident).
        /// </summary>
        public static int CapacityFor(int texels, int pagesPerSide)
        {
            if (pagesPerSide <= 0 || texels <= 0) return 0;
            int across = PagesAcrossFor(texels);
            int side = pagesPerSide + 1;   // half a page of hysteresis each side
            if (side >= across) return 0;
            int levels = PageSlots.LevelsFor(across), total = 0;
            for (int l = 0; l < levels; l++)
            {
                int n = PageSlots.PagesAcrossAt(across, l);
                int s = Math.Min(side, n);
                total += s * s;
            }
            return total;
        }

        // The camera's distance to a page's square, in level 0 texels, along the farther axis (0 inside it)
        private static float Distance(Vector2 c, int px, int py, float m)
        {
            float dx = MathF.Max(0f, MathF.Max(px * m - c.X, c.X - (px + 1) * m));
            float dy = MathF.Max(0f, MathF.Max(py * m - c.Y, c.Y - (py + 1) * m));
            return MathF.Max(dx, dy);
        }

        /// <summary>The map changed over these level 0 texels (x0, z0 inclusive, x1, z1 exclusive; terrain UV × texels): the
        /// resident pages over them, at every level from <paramref name="minLevel"/> to <paramref name="maxLevel"/>, bake
        /// again. <paramref name="edit"/>: an edit, whose near pages bake at once so it shows as it is dragged; otherwise
        /// they go in hand and bake within the frames' budget.</summary>
        public void MarkDirty(int x0, int z0, int x1, int z1, int minLevel = 0, int maxLevel = int.MaxValue, bool edit = true)
        {
            var dirty = edit ? _dirty : _dirtyLater;
            var slots = _pool.Slots;
            if (_pool.Resource == null) return;
            for (int l = minLevel; l < slots.Levels && l <= maxLevel; l++)
            {
                int n = slots.PagesAcrossAt(l), span = PageTexels << l, border = _pool.Border << l;
                int px0 = Math.Clamp((x0 - border) / span, 0, n - 1), px1 = Math.Clamp((x1 + border) / span, 0, n - 1);
                int pz0 = Math.Clamp((z0 - border) / span, 0, n - 1), pz1 = Math.Clamp((z1 + border) / span, 0, n - 1);
                for (int py = pz0; py <= pz1; py++)
                    for (int px = px0; px <= px1; px++)
                        if (slots.SlotOf(l, px, py) >= 0) dirty.Add((l, px, py));
            }
        }

        /// <summary>
        /// A slice's GPU time (PageBakeTimer, its list run): the page's own cost per row while it is in hand, and its
        /// level's, for the time budget of the next frames' slices.
        /// </summary>
        public void Report(int level, int px, int py, int slot, int rows, double ms)
        {
            if (rows <= 0 || ms <= 0 || level < 0 || level > 31) return;
            if (_levelMsPerRow.Length <= level)
            {
                int had = _levelMsPerRow.Length;
                Array.Resize(ref _levelMsPerRow, level + 1);
                for (int l = had; l <= level; l++) _levelMsPerRow[l] = double.NaN;
            }
            double perRow = ms / rows;
            double was = _levelMsPerRow[level];
            _levelMsPerRow[level] = double.IsNaN(was) ? perRow : was * 0.7 + perRow * 0.3;
            for (int i = 0; i < _inHand.Count; i++)
            {
                var p = _inHand[i];
                if (p.Level == level && p.Px == px && p.Py == py && p.Slot == slot)
                    _inHand[i] = p with { MsPerRow = perRow };
            }
        }

        // The GPU milliseconds a slot row of this level is expected to take, NaN when none has been timed yet
        private double LevelMsPerRow(int level) => level < _levelMsPerRow.Length ? _levelMsPerRow[level] : double.NaN;

        /// <summary>Every resident page bakes again (a palette change, every stamp, new heights everywhere).</summary>
        public void MarkAllDirty()
        {
            var slots = _pool.Slots;
            if (_pool.Resource == null) return;
            for (int l = 0; l < slots.Levels; l++)
            {
                int n = slots.PagesAcrossAt(l);
                for (int py = 0; py < n; py++)
                    for (int px = 0; px < n; px++)
                        if (slots.SlotOf(l, px, py) >= 0) _dirty.Add((l, px, py));
            }
        }

        /// <summary>
        /// This frame's work: pages beyond their window let go, wanted ones given slots, and the rows of pages to bake
        /// (arrivals and dirty ones), at most <paramref name="budget"/> level 0 pages' worth of samples: a coarser page
        /// samples each texel 16 times and is baked over several frames, its slot hidden from the page table until its
        /// last rows (the coarser page over it shows meanwhile). Pages in hand go on first; a new pool fills within the
        /// budget too, coarsest first, so the top page is there within its first frames. Main thread.
        /// <paramref name="camera"/>: the camera in level 0 texels (terrain UV × texels).
        /// <paramref name="msBudget"/>: the GPU milliseconds the frame's slices may take, by what slices of the same page
        /// and level took lately (<see cref="Report"/>); 0 = rows only. A slice is at least 8 rows (the kernels' groups),
        /// and a page nothing of its level has been timed for yet is tried with 8 rows, alone. Until 2026-12-04 the budget
        /// was rows only, and a row of a coarse page over a river cost ten times one in open country: slices of 13-77 ms in
        /// one frame on a TestWorld flight.
        /// </summary>
        public IReadOnlyList<PageBake> Update(Vector2 camera, int pagesPerSide, float budget, float msBudget = 0f)
        {
            _bakes.Clear();
            var slots = _pool.Slots;
            if (_pool.Resource == null) return _bakes;
            int slotTexels = PageTexels + 2 * _pool.Border;
            bool fresh = !ReferenceEquals(_poolTexture, _pool.Resource);
            if (fresh)
            {
                _poolTexture = _pool.Resource;
                _dirty.Clear();
                _dirtyLater.Clear();
                _inHand.Clear();
                _chosenAt = new Vector2(float.NaN);
            }

            if (slots.AllResident)
            {
                // Every level 0 page: those never baked, then the dirty ones, all at once
                _dirty.UnionWith(_dirtyLater);
                _dirtyLater.Clear();
                int n = slots.PagesAcross;
                for (int py = 0; py < n; py++)
                    for (int px = 0; px < n; px++)
                    {
                        int slot = slots.SlotOf(0, px, py);
                        if (!slots.Written(slot) || _dirty.Remove((0, px, py))) _bakes.Add(new PageBake(0, px, py, slot, 0, slotTexels, true));
                    }
                _dirty.Clear();
                Waiting = 0;
                BakedLastFrame = _bakes.Count;
                return _bakes;
            }

            // The frame's samples, in level 0 rows (a level 0 page's row samples its slot's texels once, a coarser one's 16
            // times). A new pool used to bake every page it wanted in one frame: on a 16 km terrain whose biome outlines
            // were walked per rule, a coarse paint page was ~40 ms of GPU, and a window of them (~120 at 2 px a metre)
            // several seconds in one command list, past Windows' 2 s timeout (TestWorld, 2026-11-08). Whole pages a frame
            // after that still stalled a flight: one coarse paint page was 4-7 ms of GPU, four of them 16-25 ms
            double rows = Math.Max(budget, 0.05f) * slotTexels;
            // And the frame's GPU time, by what slices took lately (Report)
            double ms = msBudget > 0f ? msBudget : double.PositiveInfinity;

            int h = (pagesPerSide - 1) / 2;
            float near = (h + 0.5f) * PageTexels;

            // Dirty pages: those in the level 0 window bake whole at once (an edit shows as it is dragged); the rest go in
            // hand from their first row, nearest first, behind what is in hand already. A page in hand that turns dirty
            // starts again.
            if (_dirty.Count > 0)
            {
                for (int i = 0; i < _inHand.Count; i++)
                    if (_dirty.Remove((_inHand[i].Level, _inHand[i].Px, _inHand[i].Py)))
                        _inHand[i] = _inHand[i] with { NextRow = 0 };

                _candidates.Clear();
                foreach (var (l, px, py) in _dirty)
                    _candidates.Add((Distance(camera, px, py, PageTexels << l) - l * 1e7f, l, px, py));
                _candidates.Sort((a, b) => a.key.CompareTo(b.key));
                // At once, but no more than DirtyAtOnce of them a frame, the nearest first: a stamp being dragged
                // dirties a page or four. A change all over the map dirtied every page of the window in one frame
                // (a builder laying two more stamps on each of TestWorld's 55 lakes and along its 32 rivers in one
                // call): one lake's band alone was a 90 ms frame, and all of them in one command list ran past
                // Windows' 2 s timeout, the device was removed and the editor went down (2026-11-26). The rest go in
                // hand like the pages beyond the window and show within a few frames. The first always goes at once,
                // the others while the frame's time lasts
                int atOnce = 0;
                double level0 = LevelMsPerRow(0);
                foreach (var (key, l, px, py) in _candidates)
                {
                    int slot = slots.SlotOf(l, px, py);
                    if (slot < 0) continue;
                    if (l == 0 && key <= near && atOnce < DirtyAtOnce && (atOnce == 0 || ms > 0))
                    {
                        _bakes.Add(new PageBake(0, px, py, slot, 0, slotTexels, true));
                        rows -= slotTexels;
                        if (!double.IsNaN(level0)) ms -= level0 * slotTexels;
                        atOnce++;
                    }
                    else _inHand.Add(new InHand(l, px, py, slot, 0));
                }
                _dirty.Clear();
            }

            // Dirty pages that are no edit: in hand from their first row, nearest first, behind what is in hand
            if (_dirtyLater.Count > 0)
            {
                for (int i = 0; i < _inHand.Count; i++)
                    if (_dirtyLater.Remove((_inHand[i].Level, _inHand[i].Px, _inHand[i].Py)))
                        _inHand[i] = _inHand[i] with { NextRow = 0 };
                _candidates.Clear();
                foreach (var (l, px, py) in _dirtyLater)
                    _candidates.Add((Distance(camera, px, py, PageTexels << l) - l * 1e7f, l, px, py));
                _candidates.Sort((a, b) => a.key.CompareTo(b.key));
                foreach (var (_, l, px, py) in _candidates)
                {
                    int slot = slots.SlotOf(l, px, py);
                    if (slot >= 0) _inHand.Add(new InHand(l, px, py, slot, 0));
                }
                _dirtyLater.Clear();
            }

            // Pages in hand go on where they stopped
            BakeInHand(ref rows, ref ms, slotTexels);

            // The windows: what left them let go, what came into them given (hidden) slots and baked within what is left
            if (fresh || Waiting > 0 || pagesPerSide != _chosenSide || !(Vector2.DistanceSquared(camera, _chosenAt) < 32f * 32f))
            {
                Choose(camera, h, ref rows, ref ms, slotTexels);
                _chosenAt = camera;
                _chosenSide = pagesPerSide;
            }

            BakedLastFrame = 0;
            foreach (var b in _bakes) if (b.Last) BakedLastFrame++;
            return _bakes;
        }

        /// <summary>Pages in hand: their slots taken, rows still to bake from NextRow on (a new one hidden until done).</summary>
        public int InHandCount => _inHand.Count;

        // A page being baked over several frames: its slot, the row to go on from, and what a row of it took on the GPU
        // (its last slice's, Report; NaN until one is timed)
        private readonly record struct InHand(int Level, int Px, int Py, int Slot, int NextRow, double MsPerRow = double.NaN);
        private readonly List<InHand> _inHand = new();

        // A page in hand's first slices go by rows (its own time is not known before then) and no more than these, so a
        // page heavier than its level's others does not take a whole frame before it has been timed
        private const int UntimedRows = 16;

        // Bake rows of the pages in hand, first in first, while the frame's samples and time last; a page whose last rows go
        // out is shown (a dirty one already is)
        private void BakeInHand(ref double rows, ref double ms, int slotTexels)
        {
            var slots = _pool.Slots;
            int i = 0;
            while (i < _inHand.Count && rows > 0 && ms > 0)
            {
                var p = _inHand[i];
                if (slots.SlotOf(p.Level, p.Px, p.Py) != p.Slot) { _inHand.RemoveAt(i); continue; }   // let go meanwhile
                int perRow = p.Level == 0 ? 1 : 16;
                int remaining = slotTexels - p.NextRow;
                // What a row costs: the page's own, else its level's lately (NaN: nothing of the level timed yet)
                double cost = !double.IsNaN(p.MsPerRow) ? p.MsPerRow : LevelMsPerRow(p.Level);
                // Whole groups of 8 rows (the kernels' thread groups), at least one. The page over the whole map goes whole:
                // until it shows, a new pool has nothing under the ground anywhere
                int take;
                if (p.Level == slots.Levels - 1) take = remaining;
                else
                {
                    take = (int)Math.Min(remaining, Math.Max(8.0, Math.Floor(rows / perRow / 8) * 8));
                    if (!double.IsNaN(cost) && !double.IsPositiveInfinity(ms))
                        take = Math.Min(take, (int)Math.Min(remaining, Math.Max(8.0, Math.Floor(ms / cost / 8) * 8)));
                    if (double.IsNaN(p.MsPerRow) && p.Level > 0 && !double.IsPositiveInfinity(ms))
                        take = Math.Min(take, double.IsNaN(cost) ? 8 : UntimedRows);
                }
                bool last = p.NextRow + take >= slotTexels;
                _bakes.Add(new PageBake(p.Level, p.Px, p.Py, p.Slot, p.NextRow, take, last));
                rows -= (double)take * perRow;
                // Untimed at its level: tried alone this frame
                ms = double.IsNaN(cost) ? (double.IsPositiveInfinity(ms) ? ms : 0) : ms - take * cost;
                if (last)
                {
                    slots.Show(p.Slot);
                    _inHand.RemoveAt(i);
                }
                else
                {
                    _inHand[i] = p with { NextRow = p.NextRow + take };
                    i++;
                }
            }
        }

        // Let go of what is beyond its window, then give slots to the wanted pages not resident, coarsest and nearest first,
        // while the frame's samples last: each goes in hand, hidden, and bakes what it can of them now
        private void Choose(Vector2 camera, int h, ref double rows, ref double ms, int slotTexels)
        {
            var slots = _pool.Slots;
            for (int l = 0; l < slots.Levels; l++)
            {
                int n = slots.PagesAcrossAt(l);
                float m = PageTexels << l, keep = (h + 0.5f) * m;
                for (int py = 0; py < n; py++)
                    for (int px = 0; px < n; px++)
                        if (slots.SlotOf(l, px, py) >= 0 && Distance(camera, px, py, m) > keep)
                        {
                            slots.Remove(l, px, py);
                            _dirty.Remove((l, px, py));
                            _dirtyLater.Remove((l, px, py));
                        }
            }
            _inHand.RemoveAll(p => slots.SlotOf(p.Level, p.Px, p.Py) != p.Slot);

            _candidates.Clear();
            for (int l = slots.Levels - 1; l >= 0; l--)
            {
                int n = slots.PagesAcrossAt(l);
                float m = PageTexels << l, want = h * m;
                for (int py = 0; py < n; py++)
                    for (int px = 0; px < n; px++)
                    {
                        if (slots.SlotOf(l, px, py) >= 0) continue;
                        float d = Distance(camera, px, py, m);
                        if (d > want) continue;
                        _candidates.Add((l * -1e7f + d, l, px, py));
                    }
            }
            Waiting = _candidates.Count;
            if (_candidates.Count == 0) return;
            _candidates.Sort((a, b) => a.key.CompareTo(b.key));
            foreach (var (_, l, px, py) in _candidates)
            {
                if (rows <= 0 || ms <= 0) break;
                int slot = slots.Add(l, px, py, shown: false);
                if (slot < 0) break;
                _inHand.Add(new InHand(l, px, py, slot, 0));
                Waiting--;
                BakeInHand(ref rows, ref ms, slotTexels);
            }
        }
    }

    /// <summary>
    /// Rows of one page to bake this frame into its slot: <see cref="Rows"/> of the slot's texel rows from
    /// <see cref="Row0"/> (border included); <see cref="Last"/> when they finish the page.
    /// </summary>
    public readonly record struct PageBake(int Level, int Px, int Py, int Slot, int Row0, int Rows, bool Last);
}
