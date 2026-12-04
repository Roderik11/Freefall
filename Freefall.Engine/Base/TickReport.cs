using System;
using System.Collections.Generic;
using System.Text;

namespace Freefall.Base
{
    /// <summary>
    /// A dedicated server's ticks in its log, section by section from the profiler's main-thread tree: every
    /// <see cref="ReportEvery"/> seconds the sections that took the most since the last report (on average and in the
    /// worst tick), and at once the sections of a tick that took longer than <see cref="SlowTickMs"/>. A server has no
    /// profiler window, and its status line gives only the whole tick: this says where it goes (SERVER_PLAN.md "Server
    /// health"). Like every system it runs only once a scene is loaded.
    ///
    /// A tick's time here is the sum of the engine tick's top-level sections, without the sleep to the next tick (the
    /// profiler's frame runs from one tick's end to the next's, sleep included).
    /// </summary>
    [ServerOnly]
    public sealed class TickReport : EntitySystem
    {
        /// <summary>Seconds between two reports; 0 = none.</summary>
        public static double ReportEvery = 10.0;

        /// <summary>A tick that took at least this many milliseconds is reported at once, at most once a second.</summary>
        public static double SlowTickMs = 100.0;

        // How deep into the tree, and how many sections a report names
        private const int Depth = 5, Lines = 24;

        private long _reportedTo = -1;      // the last tick the last report covered (Profiler.FrameCount - 1 then)
        private double _sinceReport, _sinceSlow = double.MaxValue;
        private int _slowTicks, _gcTicks;
        private float _worstTick;
        private readonly List<(string Path, float Avg, float Max, float Items)> _rows = new();
        private readonly StringBuilder _text = new();

        public override void Update()
        {
            long last = Profiler.FrameCount - 1;   // the tick before this one, which the profiler has closed
            if (last < 0) return;
            if (_reportedTo < 0) _reportedTo = last - 1;   // from the last tick of the load on: not the load's own ticks
            _sinceReport += Time.RealDelta;
            _sinceSlow += Time.RealDelta;

            float tick = TickMs(last);
            _worstTick = MathF.Max(_worstTick, tick);
            if (Profiler.FrameCollections(last) != 0) _gcTicks++;
            if (tick >= SlowTickMs)
            {
                _slowTicks++;
                if (_sinceSlow >= 1.0)
                {
                    _sinceSlow = 0;
                    Debug.LogAlways(SlowTick(last, tick));
                }
            }

            if (ReportEvery > 0 && _sinceReport >= ReportEvery)
            {
                int ticks = (int)Math.Min(last - _reportedTo, Profiler.HistoryLength);
                if (ticks > 0) Debug.LogAlways(Report(ticks));
                _reportedTo = last;
                _sinceReport = 0;
                _slowTicks = _gcTicks = 0;
                _worstTick = 0;
            }
        }

        // The time of a tick in its top-level sections
        private static float TickMs(long frame)
        {
            float ms = 0f;
            var sections = Profiler.Root.Children;
            for (int i = 0; i < sections.Count; i++) ms += sections[i].Sample(frame).Ms;
            return ms;
        }

        // The sections of one slow tick, as a tree: those that took at least a twentieth of it, or 2 ms
        private string SlowTick(long frame, float tick)
        {
            _text.Clear();
            int gc = Profiler.FrameCollections(frame);
            _text.Append("[Ticks] Slow tick: ").Append(tick.ToString("0.0")).Append(" ms")
                 .Append(gc != 0 ? $" (a garbage collection, generations 0b{Convert.ToString(gc, 2)})" : "");
            float floor = MathF.Max(tick / 20f, 2f);
            var sections = Profiler.Root.Children;
            for (int i = 0; i < sections.Count; i++) Tree(sections[i], frame, floor, 1);
            return _text.ToString();
        }

        private void Tree(ProfilerNode node, long frame, float floor, int depth)
        {
            var sample = node.Sample(frame);
            if (sample.Ms < floor || depth > 8) return;
            _text.Append('\n').Append(' ', depth * 2).Append(node.Name).Append("  ").Append(sample.Ms.ToString("0.0")).Append(" ms");
            if (sample.Items > 0) _text.Append(", ").Append(sample.Items).Append(" items");
            if (sample.Calls > 1) _text.Append(", ").Append(sample.Calls).Append(" calls");
            var children = node.Children;
            for (int i = 0; i < children.Count; i++) Tree(children[i], frame, floor, depth + 1);
        }

        // The sections that took the most over the last ticks, on average, with their worst tick
        private string Report(int ticks)
        {
            _rows.Clear();
            var sections = Profiler.Root.Children;
            float sum = 0f;
            for (int i = 0; i < sections.Count; i++)
            {
                sum += sections[i].Stats(ticks).AvgMs;
                Collect(sections[i], ticks, "", 1);
            }
            _rows.Sort((a, b) => b.Avg.CompareTo(a.Avg));

            _text.Clear();
            _text.Append("[Ticks] ").Append(ticks).Append(" ticks: ").Append(sum.ToString("0.00")).Append(" ms avg, ")
                 .Append(_worstTick.ToString("0.0")).Append(" ms worst, ").Append(_slowTicks).Append(" over ")
                 .Append(SlowTickMs.ToString("0")).Append(" ms, ").Append(_gcTicks).Append(" with a collection. Sections (avg / worst ms):");
            for (int i = 0; i < _rows.Count && i < Lines; i++)
            {
                var (path, avg, max, items) = _rows[i];
                _text.Append("\n  ").Append(path).Append("  ").Append(avg.ToString("0.000")).Append(" / ").Append(max.ToString("0.0"));
                if (items > 0) _text.Append("  (").Append(items.ToString("0")).Append(" items)");
            }
            return _text.ToString();
        }

        private void Collect(ProfilerNode node, int ticks, string parent, int depth)
        {
            var stats = node.Stats(ticks);
            if (stats.AvgMs < 0.02f && stats.MaxMs < 5f) return;
            string path = parent.Length == 0 ? node.Name : parent + " > " + node.Name;
            _rows.Add((path, stats.AvgMs, stats.MaxMs, stats.AvgItems));
            if (depth >= Depth) return;
            var children = node.Children;
            for (int i = 0; i < children.Count; i++) Collect(children[i], ticks, path, depth + 1);
        }
    }
}
