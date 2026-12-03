using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using Freefall.Assets;
using Freefall.Base;

namespace Freefall.Graph
{

    [Serializable]
    public class NodeGraph : Asset, IRebuildAfterLoad
    {
        public List<Node> Nodes = new List<Node>();
        public List<Connection> Connections = new List<Connection>();

        private readonly Dictionary<int, Node> hashedNodes = new Dictionary<int, Node>();
        private int nodeIDcounter;

        /// <summary>
        /// Master seed for deterministic graph execution.
        /// Each node receives a derived seed based on this + its ID.
        /// </summary>
        public int Seed = 42;

        public NodeGraph()
        {

        }

        public void AddNode(Node node)
        {
            node.ID = Interlocked.Increment(ref nodeIDcounter);
            node.CreatePorts(this);
            Nodes.Add(node);
            hashedNodes.Add(node.ID, node);
        }

        public void RemoveNode(Node node)
        {
            foreach(var port in node.Ports)
                ClearConnections(port);
            Nodes.Remove(node);
            hashedNodes.Remove(node.ID);
        }

        private Connection GetConnection(Port a, Port b)
        {
            foreach (var connection in Connections)
            {
                bool check1 = connection.FromNodeID == a.Node.ID && connection.ToNodeID == b.Node.ID;
                bool check2 = connection.FromFieldHash == a.FieldHash && connection.ToFieldHash == b.FieldHash;
                if (check1 && check2) return connection;

                bool check3 = connection.FromNodeID == b.Node.ID && connection.ToNodeID == a.Node.ID;
                bool check4 = connection.FromFieldHash == b.FieldHash && connection.ToFieldHash == a.FieldHash;
                if (check3 && check4) return connection;
            }

            return null;
        }

        /// <summary>
        /// Returns the port connected to the given input port (the source/upstream port).
        /// Returns null if the port is unconnected.
        /// </summary>
        public Port GetConnectedPort(Port port)
        {
            foreach (var connection in Connections)
            {
                if (connection.PortA == port) return connection.PortB;
                if (connection.PortB == port) return connection.PortA;
            }

            return null;
        }

        public bool IsConnected(Port port)
        {
            foreach (var connection in Connections)
            {
                if(connection.PortA == port) return true;
                if(connection.PortB == port) return true;
            }

            return false;
        }

        public bool IsConnected(Port a, Port b) => GetConnection(a, b) != null;

        public bool CanConnect(Port a, Port b)
        {
            if (a == b) return false;
            if (a.Node == b.Node) return false;
            if (a.Type == b.Type) return false;
            if (a.Graph != b.Graph) return false;
            if (a.Field.Type != b.Field.Type) return false;
            if (IsConnected(a, b)) return false;

            return true;
        }

        public void ClearConnections(params Port[] ports)
        {
            foreach (Port port in ports)
            {
                Connections.RemoveAll((x) => x.FromNodeID == port.Node.ID && x.FromFieldHash == port.FieldHash);
                Connections.RemoveAll((x) => x.ToNodeID == port.Node.ID && x.ToFieldHash == port.FieldHash);
            }
        }

        public void AddConnection(Port a, Port b)
        {
            if (a.ConnectionType == ConnectionType.Single)
                ClearConnections(a);

            if (b.ConnectionType == ConnectionType.Single)
                ClearConnections(b);

            Connections.Add(new Connection
            {
                PortA = a,
                PortB = b,
                FromNodeID = a.Node.ID,
                FromFieldHash = a.FieldHash,
                ToNodeID = b.Node.ID,
                ToFieldHash = b.FieldHash
            });
        }

        public void RemoveConnection(Port a, Port b)
        {
            var found = GetConnection(a, b);
            if (found != null)
                Connections.Remove(found);
        }

        /// <summary>
        /// Execute the graph: clear caches, assign deterministic seeds,
        /// topologically sort, then Process() each node in order.
        /// </summary>
        /// <summary>Nodes that threw in any graph's run since the process started: a run that adds to it is not kept by
        /// <see cref="Freefall.PCG.PCGCache"/> (what threw may have been passing, an asset not there yet).</summary>
        public static int Failures => System.Threading.Volatile.Read(ref s_failures);
        private static int s_failures;

        public void Execute(int seedOffset = 0)
        {
            // 1. Clear all caches
            foreach (var node in Nodes)
                node.ClearCache();

            // 2. Assign deterministic per-node seeds
            foreach (var node in Nodes)
                node.Seed = SeedFor(node, seedOffset);

            // 3. Sort and execute
            var sorted = TopologicalSort();
            bool anyParallel = false;
            foreach (var node in sorted)
                if (node is IParallelNode) { anyParallel = true; break; }

            if (!anyParallel)
            {
                foreach (var node in sorted)
                    Run(node);
                return;
            }

            // Nodes marked IParallelNode (pure: their inputs, their own settings, read-only scene data) are worked out on
            // workers, every one whose inputs are ready at once, in waves; the others run here, one by one in the sorted
            // order, each after the waves that make its inputs. What each node puts out depends only on its inputs and its
            // seed, and the nodes that touch the scene (spawning, project nodes) keep their order among themselves, so the
            // result is the one a run in the sorted order gives. A wood's sixteen samplers and their filters run side by
            // side instead of one after another (TestWorld, 2026-11-27).
            var upstream = new Dictionary<Node, List<Node>>();
            foreach (var connection in Connections)
            {
                if (connection.PortA == null || connection.PortB == null) continue;
                bool aIsOutput = connection.PortA.Type == Port.InOut.Output;
                var source = aIsOutput ? connection.PortA.Node : connection.PortB.Node;
                var sink = aIsOutput ? connection.PortB.Node : connection.PortA.Node;
                if (!upstream.TryGetValue(sink, out var list)) upstream[sink] = list = new List<Node>();
                list.Add(source);
            }

            var done = new HashSet<Node>();
            var pending = new List<Node>();
            foreach (var node in sorted)
                if (node is IParallelNode) pending.Add(node);
            var wave = new List<Node>();
            var waveTicks = new long[Math.Max(1, pending.Count)];
            Action<int> body = i =>
            {
                long start = System.Diagnostics.Stopwatch.GetTimestamp();
                Run(wave[i], profile: false);
                waveTicks[i] = System.Diagnostics.Stopwatch.GetTimestamp() - start;
            };

            bool Ready(Node node)
            {
                if (!upstream.TryGetValue(node, out var ups)) return true;
                foreach (var up in ups)
                    if (!done.Contains(up)) return false;
                return true;
            }

            // Every pending parallel node whose inputs are done, side by side; false when none was ready
            bool RunWave()
            {
                wave.Clear();
                for (int i = 0; i < pending.Count; i++)
                    if (Ready(pending[i])) wave.Add(pending[i]);
                if (wave.Count == 0) return false;
                pending.RemoveAll(wave.Contains);
                long start = System.Diagnostics.Stopwatch.GetTimestamp();
                using (_parallelMarker.Auto(wave.Count))
                    Freefall.ParallelWork.For(wave.Count, body);
                WorkerStats.Wave(wave, waveTicks, System.Diagnostics.Stopwatch.GetTimestamp() - start);
                foreach (var node in wave) done.Add(node);
                return true;
            }

            foreach (var node in sorted)
            {
                if (node is IParallelNode) continue;
                while (!Ready(node) && RunWave()) { }
                Run(node);
                done.Add(node);
            }
            while (RunWave()) { }
        }

        /// <summary>The seed <see cref="Execute"/> gives a node for a seed offset (a PCG component's Seed).</summary>
        internal int SeedFor(Node node, int seedOffset)
            => HashCombine(seedOffset == 0 ? Seed : HashCombine(Seed, seedOffset), node.ID);

        private static readonly ProfilerMarker _parallelMarker = ProfilerMarker.Get("Graph nodes on workers");

        /// <summary>
        /// What the nodes run on workers (IParallelNode) cost since the last <see cref="Take"/>, for a scene load's report:
        /// their wall time, the time in each node type's Process summed over the threads, and each wave's longest node
        /// summed (the least the waves could take with threads to spare). Wall near that sum: the longest nodes are the
        /// limit; wall well above it: threads were short. Main thread.
        /// </summary>
        public static class WorkerStats
        {
            private static readonly Dictionary<string, long> s_byType = new();
            private static long s_wall, s_longest, s_waves;

            internal static void Wave(List<Node> wave, long[] ticks, long wall)
            {
                long longest = 0;
                for (int i = 0; i < wave.Count; i++)
                {
                    longest = Math.Max(longest, ticks[i]);
                    string type = wave[i].GetType().Name;
                    s_byType[type] = s_byType.GetValueOrDefault(type) + ticks[i];
                }
                s_wall += wall;
                s_longest += longest;
                s_waves++;
            }

            /// <summary>The figures so far in ms (wall, longest per wave summed, waves, work by type), then starts over.</summary>
            public static (double WallMs, double LongestMs, long Waves, Dictionary<string, double> WorkMs) Take()
            {
                double ms(long t) => t * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
                var byType = new Dictionary<string, double>();
                foreach (var (type, t) in s_byType) byType[type] = ms(t);
                var result = (ms(s_wall), ms(s_longest), s_waves, byType);
                s_byType.Clear();
                s_wall = s_longest = s_waves = 0;
                return result;
            }
        }

        private static void Run(Node node, bool profile = true)
        {
            try
            {
                if (!profile)
                {
                    node.Process();
                    return;
                }
                // One profiler section per node type (interned by name, so no Type is held)
                using var _ = ProfilerMarker.Get(node.GetType().Name).Auto();
                node.Process();
            }
            catch (Exception e)
            {
                System.Threading.Interlocked.Increment(ref s_failures);
                Debug.Log($"[Graph] Node {node.GetType().Name} (ID:{node.ID}) failed: {e.Message}");
            }
        }

        /// <summary>
        /// Kahn's algorithm for topological sorting.
        /// Determines execution order based on connection dependencies.
        /// </summary>
        public List<Node> TopologicalSort()
        {
            // Build adjacency: for each connection, the node with the Output port
            // feeds into the node with the Input port.
            var inDegree = new Dictionary<int, int>();
            var adjacency = new Dictionary<int, List<int>>();

            foreach (var node in Nodes)
            {
                inDegree[node.ID] = 0;
                adjacency[node.ID] = new List<int>();
            }

            foreach (var connection in Connections)
            {
                if (connection.PortA == null || connection.PortB == null) continue;

                // Determine which node is the source (output) and which is the sink (input)
                int sourceID, sinkID;
                if (connection.PortA.Type == Port.InOut.Output)
                {
                    sourceID = connection.PortA.Node.ID;
                    sinkID = connection.PortB.Node.ID;
                }
                else
                {
                    sourceID = connection.PortB.Node.ID;
                    sinkID = connection.PortA.Node.ID;
                }

                adjacency[sourceID].Add(sinkID);
                inDegree[sinkID]++;
            }

            // Enqueue all nodes with no incoming edges
            var queue = new Queue<int>();
            foreach (var kvp in inDegree)
            {
                if (kvp.Value == 0)
                    queue.Enqueue(kvp.Key);
            }

            var sorted = new List<Node>();
            while (queue.Count > 0)
            {
                var id = queue.Dequeue();
                sorted.Add(hashedNodes[id]);

                foreach (var neighbor in adjacency[id])
                {
                    inDegree[neighbor]--;
                    if (inDegree[neighbor] == 0)
                        queue.Enqueue(neighbor);
                }
            }

            if (sorted.Count != Nodes.Count)
                Debug.Log("[Graph] Warning: cycle detected, some nodes were skipped.");

            return sorted;
        }

        private static int HashCombine(int h1, int h2)
        {
            return h1 ^ (h2 + unchecked((int)0x9e3779b9) + (h1 << 6) + (h1 >> 2));
        }

        /// <summary>
        /// Rebuild runtime state after deserialization.
        /// Recreates ports, hashed node lookup, and connection port references.
        /// Must be called after loading from YAML.
        /// </summary>
        public void RebuildAfterLoad()
        {
            hashedNodes.Clear();

            int max = 0;
            foreach (var node in Nodes)
            {
                node.CreatePorts(this);
                hashedNodes[node.ID] = node;
                max = Math.Max(max, node.ID);
            }

            nodeIDcounter = max;

            foreach (var connection in Connections)
            {
                if (hashedNodes.TryGetValue(connection.FromNodeID, out var fromNode))
                    connection.PortA = fromNode.GetPort(connection.FromFieldHash);
                if (hashedNodes.TryGetValue(connection.ToNodeID, out var toNode))
                    connection.PortB = toNode.GetPort(connection.ToFieldHash);
            }

            // Prune connections with unresolvable ports (e.g. stale hashes from old format)
            int removed = Connections.RemoveAll(c => c.PortA == null || c.PortB == null);
            if (removed > 0)
                Debug.Log($"[Graph] RebuildAfterLoad: pruned {removed} stale connection(s)");
        }
    }
}
