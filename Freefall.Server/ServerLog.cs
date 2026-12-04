namespace Freefall.Server
{
    /// <summary>
    /// The server's log: server.log in the user folder (the run before kept as server-prev.log) or the file --log names,
    /// the server's own lines also on stdout, and the last <see cref="Keep"/> lines in memory with a sequence number each for
    /// the admin host (the log tail over REST and MCP, and live over the WebSocket through <see cref="Line"/>).
    /// </summary>
    static class ServerLog
    {
        /// <summary>Lines kept in memory for the log tail.</summary>
        public const int Keep = 5000;

        public readonly record struct Entry(long Seq, DateTime Time, string Text);

        /// <summary>
        /// A line was written: its entry, under the log's lock, so listeners see lines in order. Listeners must not block
        /// (the admin host queues it for each WebSocket client).
        /// </summary>
        public static event Action<Entry>? Line;

        public static string? FilePath { get; private set; }

        /// <summary>The folder the log is in: the audit log goes beside it.</summary>
        public static string Folder => Path.GetDirectoryName(FilePath) ?? Program.UserFolder;

        private static readonly object gate = new();
        private static readonly Entry[] ring = new Entry[Keep];
        private static long next;
        private static StreamWriter? file;

        /// <param name="path">The file --log named, or null for server.log in the user folder.</param>
        public static void Start(string? path, string userFolder)
        {
            FilePath = path ?? Path.Combine(userFolder, "server.log");
            try
            {
                Directory.CreateDirectory(Path.GetDirectoryName(FilePath)!);
                if (path == null && File.Exists(FilePath)) File.Copy(FilePath, Path.Combine(userFolder, "server-prev.log"), overwrite: true);
                file = new StreamWriter(FilePath, append: false) { AutoFlush = true };
            }
            catch (Exception) { file = null; }
        }

        public static void Write(string line, bool console)
        {
            lock (gate)
            {
                if (console) Console.WriteLine(line);
                file?.WriteLine(line);
                var entry = new Entry(next, DateTime.UtcNow, line);
                ring[next % Keep] = entry;
                next++;
                Line?.Invoke(entry);
            }
        }

        /// <summary>
        /// The newest lines, oldest first: 'count' of them, 'offset' newest ones skipped (to page back); or, with 'after',
        /// the first 'count' lines after that sequence number (to follow the log by polling without losing any).
        /// </summary>
        public static (List<Entry> Lines, long Total) Tail(int count, int offset = 0, long after = -1)
        {
            count = Math.Max(0, count);
            lock (gate)
            {
                long oldest = Math.Max(0, next - Keep);
                long start, end;
                if (after >= 0)
                {
                    start = Math.Max(oldest, after + 1);
                    end = Math.Min(next, start + count);
                }
                else
                {
                    end = Math.Max(oldest, next - Math.Max(0, offset));
                    start = Math.Max(oldest, end - count);
                }
                var lines = new List<Entry>((int)Math.Max(0, end - start));
                for (long s = start; s < end; s++)
                    lines.Add(ring[s % Keep]);
                return (lines, next);
            }
        }

        public static void Close()
        {
            lock (gate)
            {
                file?.Dispose();
                file = null;
            }
        }
    }
}
