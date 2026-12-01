using System;
using System.Collections.Generic;
using Freefall.Base;
using Freefall.Components;
using Freefall.Graph;

namespace Freefall.PCG
{
    /// <summary>
    /// The area samplers of the generators about to run, worked out side by side on the workers before their graphs run.
    ///
    /// A graph's pure nodes run on workers in waves (NodeGraph.Execute), but one generator runs at a time, so a wave
    /// lasts as long as its longest node: in a build's load of TestWorld (2026-12-01) the waves took 11.0 s for 20.4 s
    /// of work, 16.3 s of it SplineSampler, with eight cores to spare. A rock dress has one sampler and nothing beside
    /// it. An area's points (and its rows) hang on the outline, the sampler's settings and the node's seed alone, so
    /// they can be worked out before the generator's turn: here for the next <see cref="Chunk"/> generators of the
    /// order at once, while the main thread waits as it does for a wave. PCGComponent hands each result to its node
    /// for that run (SplineSampler.Ahead) if the outline, the settings and the seed are still what was sampled; else
    /// the node samples as before. What comes out is what the node would have worked out: the scene is the same.
    ///
    /// Main thread only (the sampling itself is on the workers).
    /// </summary>
    internal static class PCGAhead
    {
        /// <summary>Generators looked ahead at a time.</summary>
        internal const int Chunk = 64;

        private struct Job
        {
            public PCGComponent Component;
            public SplineSampler Node;
            public Spline Spline;
            public int Seed;
            public ulong Stamp;
            public SamplePointSet? Result;
            public long Ticks;
        }

        private static Job[] s_jobs = new Job[256];
        private static int s_jobCount;
        private static readonly Dictionary<(PCGComponent, int), (SamplePointSet Set, ulong Stamp)> s_ready = new();
        private static readonly HashSet<PCGComponent> s_covered = new();
        private static readonly Action<int> s_work = Work;
        private static readonly List<Node> s_statNodes = new();
        private static long[] s_statTicks = new long[256];
        private static readonly ProfilerMarker s_marker = ProfilerMarker.Get("Graph nodes on workers");

        /// <summary>The generator was among those last looked ahead at (whether or not it had anything to sample).</summary>
        internal static bool Covers(PCGComponent component) => s_covered.Contains(component);

        /// <summary>
        /// Samples the areas of these generators, the next of the order, side by side. Back when all are done. What
        /// was worked out for an earlier lot and not taken is let go.
        /// </summary>
        internal static void Prepare(List<PCGComponent> next)
        {
            Clear();
            foreach (var component in next)
                s_covered.Add(component);
            if (!(Engine.Settings?.PcgSamplersAhead ?? true)) return;

            s_jobCount = 0;
            foreach (var component in next)
            {
                var graph = component.Graph;
                if (component.IsDestroyed || graph == null || component.Entity == null) continue;
                Spline? spline = null;
                bool looked = false;
                foreach (var node in graph.Nodes)
                {
                    if (node is not SplineSampler { WorksAhead: true } sampler) continue;
                    if (!looked)
                    {
                        spline = component.Entity.GetComponentInChildren<Spline>();
                        looked = true;
                    }
                    if (spline == null || !spline.Closed || spline.Points.Count < 3) break;

                    if (s_jobCount == s_jobs.Length) Array.Resize(ref s_jobs, s_jobCount * 2);
                    int seed = graph.SeedFor(node, component.Seed);
                    s_jobs[s_jobCount++] = new Job
                    {
                        Component = component, Node = sampler, Spline = spline, Seed = seed,
                        Stamp = StampOf(sampler, spline, seed),
                    };
                }
            }
            // One alone gains nothing here: its node samples it in its graph's wave
            if (s_jobCount < 2)
            {
                Array.Clear(s_jobs, 0, s_jobCount);
                s_jobCount = 0;
                return;
            }

            long start = System.Diagnostics.Stopwatch.GetTimestamp();
            using (s_marker.Auto(s_jobCount))
                ParallelWork.For(s_jobCount, s_work);
            long wall = System.Diagnostics.Stopwatch.GetTimestamp() - start;

            // Into the load report's figures for the nodes on workers, as one wave
            s_statNodes.Clear();
            if (s_statTicks.Length < s_jobCount) s_statTicks = new long[s_jobs.Length];
            for (int i = 0; i < s_jobCount; i++)
            {
                ref var job = ref s_jobs[i];
                s_statNodes.Add(job.Node);
                s_statTicks[i] = job.Ticks;
                if (job.Result != null)
                    s_ready[(job.Component, job.Node.ID)] = (job.Result, job.Stamp);
            }
            NodeGraph.WorkerStats.Wave(s_statNodes, s_statTicks, wall);
            s_statNodes.Clear();
            Array.Clear(s_jobs, 0, s_jobCount);
            s_jobCount = 0;
        }

        private static void Work(int index)
        {
            ref var job = ref s_jobs[index];
            long start = System.Diagnostics.Stopwatch.GetTimestamp();
            // A sampler that throws is left to its graph's run, which reports it as it always did
            try { job.Result = job.Node.Sample(job.Spline, job.Seed); }
            catch (Exception) { job.Result = null; }
            job.Ticks = System.Diagnostics.Stopwatch.GetTimestamp() - start;
        }

        /// <summary>
        /// What was sampled ahead for this node of the generator's run, if its outline, settings and seed are still
        /// those; null: the node samples. Each result is handed out once.
        /// </summary>
        internal static SamplePointSet? Take(PCGComponent component, SplineSampler node, Spline spline, int seed)
        {
            if (s_ready.Count == 0) return null;
            if (!s_ready.Remove((component, node.ID), out var entry)) return null;
            return entry.Stamp == StampOf(node, spline, seed) ? entry.Set : null;
        }

        /// <summary>Lets go of what was worked out and not taken.</summary>
        internal static void Clear()
        {
            s_ready.Clear();
            s_covered.Clear();
        }

        // Everything an area's or a row's sampling reads: the seed, the sampler's settings, the outline (FNV-1a)
        private static ulong StampOf(SplineSampler node, Spline spline, int seed)
        {
            ulong hash = 14695981039346656037UL;
            hash = Mix(hash, seed);
            hash = Mix(hash, (int)node.Mode);
            hash = Mix(hash, BitConverter.SingleToInt32Bits(node.Spacing));
            hash = Mix(hash, BitConverter.SingleToInt32Bits(node.EdgeInset));
            hash = Mix(hash, node.OrientOutward ? 1 : 0);
            hash = Mix(hash, spline.Closed ? 1 : 0);
            var points = spline.Points;
            hash = Mix(hash, points.Count);
            for (int i = 0; i < points.Count; i++)
            {
                var p = points[i];
                hash = Mix(hash, BitConverter.SingleToInt32Bits(p.X));
                hash = Mix(hash, BitConverter.SingleToInt32Bits(p.Y));
                hash = Mix(hash, BitConverter.SingleToInt32Bits(p.Z));
            }
            return hash;
        }

        private static ulong Mix(ulong hash, int value) => (hash ^ (uint)value) * 1099511628211UL;
    }
}
