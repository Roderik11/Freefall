using System.Diagnostics;
using System.Globalization;
using System.Text;
using Dapper;
using Freefall.Net;
using Microsoft.Data.Sqlite;

namespace Freefall.Server.Storage
{
    /// <summary>
    /// The server's database (SERVER_PLAN.md step 7): SQLite in world.db through Microsoft.Data.Sqlite and Dapper, here in
    /// Freefall.Server only. Accounts (a name tied to the key on a player's PC), characters (game code's document) and items
    /// (one row each, with one place). The numbered scripts in Storage/Sql run at start-up past the file's
    /// <c>PRAGMA user_version</c>; the file is in WAL mode, so reads go on while the writer writes.
    ///
    /// Game code sees it as <see cref="IGameStore"/> (<see cref="GameStore.Current"/>): <see cref="Save"/> only queues the
    /// newest state per account; a writer thread of its own writes everything queued every <see cref="WriteEvery"/> and at
    /// <see cref="Dispose"/>, all in one transaction, each character in a savepoint of its own so one bad character never
    /// holds back the others. Never on the tick thread; what fails is logged and never reaches the tick.
    /// </summary>
    public sealed class WorldStore : IGameStore, IDisposable
    {
        /// <summary>How often the writer writes what was queued.</summary>
        public static readonly TimeSpan WriteEvery = TimeSpan.FromSeconds(5);

        /// <summary>Item ids reserved at a time: an id reserved is never handed out again, even if the server stops before using it.</summary>
        public const long ItemIdBlock = 10_000;

        /// <summary>A name's longest (the engine cuts what a player gives to this).</summary>
        public const int NameMaxLength = 32;

        public string FilePath { get; }

        /// <summary>The schema's version (the last script run).</summary>
        public int SchemaVersion { get; private set; }

        private readonly string _connectionString;

        // The queue: the newest state per account, and the batch the writer is writing (Load reads both before the file)
        private readonly object _queueLock = new();
        private Dictionary<long, StoredCharacter> _pending = new();
        private Dictionary<long, StoredCharacter>? _writing;

        private readonly Thread _writer;
        private readonly AutoResetEvent _wake = new(false);
        private volatile bool _stopping, _closed;

        // Item ids: handed out from memory, reserved in the file a block at a time
        private readonly object _idLock = new();
        private long _nextItemId, _itemIdCeiling;

        // What the writer did, for the log and the admin host
        private long _snapshots, _charactersWritten, _itemsWritten, _itemsDeleted, _failures;
        private double _lastWriteMs, _slowestWriteMs;
        private DateTime? _lastWriteUtc;
        private (int Snapshots, int Characters, int Items, int Deleted, double SlowestMs) _sinceLog;
        private long _loggedAt;

        private WorldStore(string path)
        {
            FilePath = path;
            _connectionString = new SqliteConnectionStringBuilder
            {
                DataSource = path,
                Mode = SqliteOpenMode.ReadWriteCreate,
                Cache = SqliteCacheMode.Private,
                Pooling = true,
                ForeignKeys = true,
                DefaultTimeout = 30,
            }.ToString();
            _writer = new Thread(WriterLoop) { Name = "Store writer", IsBackground = true };
        }

        /// <summary>Open (or make) the store at <paramref name="path"/>, bring its schema up to date and start its writer. Throws if it cannot.</summary>
        public static WorldStore Open(string path)
        {
            var watch = Stopwatch.StartNew();
            path = Path.GetFullPath(path);
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            var store = new WorldStore(path);
            using (var c = store.Connect())
            {
                // WAL: readers (a login, a load, the admin page) never wait for the writer, and the writer never for them
                var mode = c.ExecuteScalar<string>("PRAGMA journal_mode=WAL;");
                if (!string.Equals(mode, "wal", StringComparison.OrdinalIgnoreCase))
                    Program.Log($"[Store] {path}: the journal mode is {mode}, not WAL");
                store.Migrate(c);
                store.ReserveItemIds(c, first: true);
                var (accounts, characters, items) = (c.ExecuteScalar<long>("SELECT COUNT(*) FROM accounts"),
                    c.ExecuteScalar<long>("SELECT COUNT(*) FROM characters"), c.ExecuteScalar<long>("SELECT COUNT(*) FROM items"));
                Program.Log($"[Store] {path}: schema {store.SchemaVersion}, {accounts:N0} accounts, {characters:N0} characters, {items:N0} items; " +
                            $"next item id {store._nextItemId:N0} ({watch.Elapsed.TotalMilliseconds:0} ms)");
            }
            store._writer.Start();
            return store;
        }

        private SqliteConnection Connect()
        {
            var c = new SqliteConnection(_connectionString);
            c.Open();
            return c;
        }

        // ── The schema: numbered scripts past PRAGMA user_version ──

        private void Migrate(SqliteConnection c)
        {
            int version = c.ExecuteScalar<int>("PRAGMA user_version;");
            var assembly = typeof(WorldStore).Assembly;
            const string prefix = "Freefall.Server.Storage.Sql.";
            var scripts = assembly.GetManifestResourceNames()
                .Where(n => n.StartsWith(prefix, StringComparison.Ordinal) && n.EndsWith(".sql", StringComparison.OrdinalIgnoreCase))
                .Select(n => (Name: n, Number: int.TryParse(n.AsSpan(prefix.Length, 3), out int number) ? number : -1))
                .Where(s => s.Number > 0)
                .OrderBy(s => s.Number)
                .ToList();
            if (scripts.Count > 0 && version > scripts[^1].Number)
                throw new InvalidDataException($"{FilePath} is schema {version}, newer than this server's {scripts[^1].Number}: a newer server made it");
            foreach (var (name, number) in scripts)
            {
                if (number <= version) continue;
                string sql;
                using (var stream = assembly.GetManifestResourceStream(name)!)
                using (var reader = new StreamReader(stream, Encoding.UTF8))
                    sql = reader.ReadToEnd();
                using var tx = c.BeginTransaction();
                c.Execute(sql, transaction: tx);
                c.Execute($"PRAGMA user_version = {number};", transaction: tx);
                tx.Commit();
                Program.Log($"[Store] Schema {number}: {name[prefix.Length..]}");
                version = number;
            }
            SchemaVersion = version;
        }

        // ── Accounts ──

        private sealed class AccountRow
        {
            public long Id { get; set; }
            public string Name { get; set; } = "";
            public string KeyHash { get; set; } = "";
        }

        private static string NameKey(string name) => name.Normalize(NormalizationForm.FormC).ToUpperInvariant();

        private static string Now() => DateTime.UtcNow.ToString("yyyy-MM-dd'T'HH:mm:ss.fff'Z'", CultureInfo.InvariantCulture);

        /// <summary>
        /// <see cref="Freefall.Net.Net.Authenticate"/>: on a worker. A new name makes an account tied to the key; a known name
        /// lets in only the key it was made with. Returns the account's id or a refusal for the player.
        /// </summary>
        public (long Account, string? Refusal) Authenticate(string name, string key)
        {
            name = name.Trim();
            if (name.Length == 0 || name.Length > NameMaxLength || name.Any(char.IsControl))
                return (0, $"'{name}' cannot be a player's name: 1 to {NameMaxLength} characters, none of them control characters");
            if (key.Length < 16 || key.Length > 256)
                return (0, "This game sent no account key: update the game");

            var watch = Stopwatch.StartNew();
            string nameKey = NameKey(name);
            using var c = Connect();
            const string byName = "SELECT id, name, key_hash AS KeyHash FROM accounts WHERE name_key = @nameKey";
            var row = c.QueryFirstOrDefault<AccountRow>(byName, new { nameKey });
            if (row == null)
            {
                string hash = KeyHash.Make(key), now = Now();
                try
                {
                    long id = c.ExecuteScalar<long>(
                        "INSERT INTO accounts (name, name_key, key_hash, created, last_seen) VALUES (@name, @nameKey, @hash, @now, @now); " +
                        "SELECT last_insert_rowid();", new { name, nameKey, hash, now });
                    Program.Log($"[Store] New account {id}: {name} ({watch.Elapsed.TotalMilliseconds:0} ms)");
                    return (id, null);
                }
                catch (SqliteException e) when (e.SqliteErrorCode == 19)
                {
                    // The same name made by another connection a moment ago: checked against that one's key
                    row = c.QueryFirstOrDefault<AccountRow>(byName, new { nameKey });
                    if (row == null) throw;
                }
            }
            if (!KeyHash.Verify(key, row.KeyHash))
            {
                Program.Log($"[Store] {name}: the key is not account {row.Id}'s ({row.Name}): refused");
                return (0, $"The name {row.Name} belongs to another player");
            }
            c.Execute("UPDATE accounts SET last_seen = @now WHERE id = @id", new { now = Now(), id = row.Id });
            Program.Log($"[Store] {name} is account {row.Id} ({watch.Elapsed.TotalMilliseconds:0} ms)");
            return (row.Id, null);
        }

        /// <summary>One account as the admin host lists it.</summary>
        public sealed record AccountInfo(long Id, string Name, string Created, string LastSeen, string? SavedAt, long Items);

        /// <summary>The accounts, oldest first (any thread: a connection of its own).</summary>
        public List<AccountInfo> Accounts(int limit = 1000)
        {
            using var c = Connect();
            return c.Query<(long Id, string Name, string Created, string LastSeen, string? SavedAt, long Items)>(
                    "SELECT a.id, a.name, a.created, a.last_seen, ch.saved_at, " +
                    "(SELECT COUNT(*) FROM items i WHERE i.account = a.id) " +
                    "FROM accounts a LEFT JOIN characters ch ON ch.account = a.id ORDER BY a.id LIMIT @limit", new { limit })
                .Select(r => new AccountInfo(r.Id, r.Name, r.Created, r.LastSeen, r.SavedAt, r.Items))
                .ToList();
        }

        /// <summary>The writer's numbers, for the admin host.</summary>
        public object Describe()
        {
            int pending;
            lock (_queueLock) pending = _pending.Count;
            return new
            {
                file = FilePath,
                schema = SchemaVersion,
                writeEverySeconds = WriteEvery.TotalSeconds,
                pending,
                snapshots = Interlocked.Read(ref _snapshots),
                charactersWritten = Interlocked.Read(ref _charactersWritten),
                itemsWritten = Interlocked.Read(ref _itemsWritten),
                itemsDeleted = Interlocked.Read(ref _itemsDeleted),
                failures = Interlocked.Read(ref _failures),
                lastWriteMs = Math.Round(_lastWriteMs, 2),
                slowestWriteMs = Math.Round(_slowestWriteMs, 2),
                lastWriteUtc = _lastWriteUtc,
                nextItemId = Interlocked.Read(ref _nextItemId),
            };
        }

        // ── IGameStore ──

        public long NewItemId()
        {
            lock (_idLock)
            {
                // The writer reserves the next block long before this one runs out; this is the fallback (a burst)
                if (_nextItemId >= _itemIdCeiling)
                {
                    using var c = Connect();
                    ReserveItemIds(c, first: false);
                }
                return _nextItemId++;
            }
        }

        // Under _idLock (or before the writer starts): the next block, written before any id of it is handed out
        private void ReserveItemIds(SqliteConnection c, bool first)
        {
            if (first)
            {
                long counter = c.ExecuteScalar<long>("SELECT value FROM counters WHERE name = 'item'");
                long highest = c.ExecuteScalar<long?>("SELECT MAX(id) FROM items") ?? 0;
                _nextItemId = _itemIdCeiling = Math.Max(Math.Max(counter, highest + 1), 1);
            }
            long ceiling = _itemIdCeiling + ItemIdBlock;
            c.Execute("UPDATE counters SET value = @ceiling WHERE name = 'item'", new { ceiling });
            _itemIdCeiling = ceiling;
        }

        public StoredCharacter? Load(long account)
        {
            lock (_queueLock)
            {
                // Not yet written: what was queued is the character as it is
                if (_pending.TryGetValue(account, out var queued) || (_writing != null && _writing.TryGetValue(account, out queued)))
                    return queued.Clone();
            }
            using var c = Connect();
            var document = c.QueryFirstOrDefault<string>("SELECT document FROM characters WHERE account = @account", new { account });
            if (document == null) return null;
            var character = new StoredCharacter { Document = document };
            foreach (var row in c.Query<ItemRow>("SELECT id, account, place, definition, count, data FROM items WHERE account = @account ORDER BY id", new { account }))
                character.Items.Add(new StoredItem { Id = row.Id, Place = row.Place, Definition = row.Definition, Count = (int)row.Count, Data = row.Data });
            return character;
        }

        public void Save(long account, StoredCharacter character)
        {
            ArgumentNullException.ThrowIfNull(character);
            if (account <= 0)
            {
                Freefall.Debug.LogWarning("[Store]", $"Save for account {account}: no such account, not stored");
                return;
            }
            if (_closed)
            {
                Freefall.Debug.LogWarning("[Store]", $"Save for account {account} after the store closed: not stored");
                return;
            }
            var copy = character.Clone();
            lock (_queueLock) _pending[account] = copy;
        }

        // All under one hold of the queue: the writer takes its batch under the same lock and writes it in one
        // transaction, so the characters of a trade land together or not at all
        public void SaveMany(IReadOnlyList<(long Account, StoredCharacter Character)> characters)
        {
            ArgumentNullException.ThrowIfNull(characters);
            if (_closed)
            {
                Freefall.Debug.LogWarning("[Store]", $"SaveMany of {characters.Count} after the store closed: not stored");
                return;
            }
            var copies = new List<(long, StoredCharacter)>(characters.Count);
            foreach (var (account, character) in characters)
            {
                if (account <= 0 || character == null)
                {
                    Freefall.Debug.LogWarning("[Store]", $"SaveMany: account {account} has no such account or no character, not stored");
                    continue;
                }
                copies.Add((account, character.Clone()));
            }
            lock (_queueLock)
                foreach (var (account, copy) in copies) _pending[account] = copy;
        }

        // ── The writer ──

        private sealed class ItemRow
        {
            public long Id { get; set; }
            public long Account { get; set; }
            public string Place { get; set; } = "";
            public string Definition { get; set; } = "";
            public long Count { get; set; }
            public string Data { get; set; } = "";
        }

        private void WriterLoop()
        {
            SqliteConnection? c = null;
            while (true)
            {
                bool last = _stopping;
                if (!last) _wake.WaitOne(WriteEvery);
                last = _stopping;
                try
                {
                    c ??= OpenWriter();
                    WriteQueued(c);
                    ReserveAhead(c);
                }
                catch (Exception e)
                {
                    Interlocked.Increment(ref _failures);
                    Freefall.Debug.LogWarning("[Store]", $"Writing failed (tried again in {WriteEvery.TotalSeconds:0} s): {e.Message}");
                    c?.Dispose();
                    c = null;
                }
                if (last) break;
            }
            c?.Dispose();
        }

        private SqliteConnection OpenWriter()
        {
            var c = Connect();
            // WAL with NORMAL: a commit is safe from a crash of the process; a power cut may lose the last snapshot or two
            c.Execute("PRAGMA synchronous=NORMAL;");
            return c;
        }

        // The writer: the next block of item ids when half of this one is gone, so NewItemId (main thread) never waits
        private void ReserveAhead(SqliteConnection c)
        {
            lock (_idLock)
            {
                if (_itemIdCeiling - _nextItemId < ItemIdBlock / 2) ReserveItemIds(c, first: false);
            }
        }

        private void WriteQueued(SqliteConnection c)
        {
            Dictionary<long, StoredCharacter> batch;
            lock (_queueLock)
            {
                if (_pending.Count == 0) return;
                batch = _pending;
                _pending = new Dictionary<long, StoredCharacter>();
                _writing = batch;
            }

            var watch = Stopwatch.StartNew();
            int characters = 0, written = 0, deleted = 0;
            try
            {
                string now = Now();
                using var tx = c.BeginTransaction();
                foreach (var (account, character) in batch)
                {
                    tx.Save("one");
                    try
                    {
                        var (w, d) = WriteCharacter(c, tx, account, character, now);
                        tx.Release("one");
                        characters++;
                        written += w;
                        deleted += d;
                    }
                    catch (Exception e)
                    {
                        // This character is left as it was in the file; the others go on. The game saves it again at its next change
                        tx.Rollback("one");
                        tx.Release("one");
                        Interlocked.Increment(ref _failures);
                        Freefall.Debug.LogWarning("[Store]", $"Account {account}'s character was not written: {e.Message}");
                    }
                }
                tx.Commit();
            }
            catch (Exception)
            {
                // Nothing of the batch was written: what was not queued anew since goes back into the queue
                lock (_queueLock)
                {
                    foreach (var (account, character) in batch) _pending.TryAdd(account, character);
                    _writing = null;
                }
                throw;
            }
            lock (_queueLock) _writing = null;

            double ms = watch.Elapsed.TotalMilliseconds;
            Interlocked.Increment(ref _snapshots);
            Interlocked.Add(ref _charactersWritten, characters);
            Interlocked.Add(ref _itemsWritten, written);
            Interlocked.Add(ref _itemsDeleted, deleted);
            _lastWriteMs = ms;
            _slowestWriteMs = Math.Max(_slowestWriteMs, ms);
            _lastWriteUtc = DateTime.UtcNow;
            LogSnapshot(characters, written, deleted, ms);
        }

        // One character in its savepoint: its row, the items that changed (an unchanged row is not written again), and the
        // rows of this account that are no longer among its items deleted
        private static (int Written, int Deleted) WriteCharacter(SqliteConnection c, SqliteTransaction tx, long account, StoredCharacter character, string now)
        {
            c.Execute("INSERT INTO characters (account, document, saved_at) VALUES (@account, @document, @now) " +
                      "ON CONFLICT(account) DO UPDATE SET document = excluded.document, saved_at = excluded.saved_at",
                new { account, document = character.Document ?? "", now }, tx);

            var stored = c.Query<ItemRow>("SELECT id, account, place, definition, count, data FROM items WHERE account = @account", new { account }, tx)
                .ToDictionary(r => r.Id);
            var changed = new List<ItemRow>();
            var keep = new HashSet<long>();
            foreach (var item in character.Items)
            {
                if (item == null) continue;
                if (item.Id <= 0)
                {
                    Freefall.Debug.LogWarning("[Store]", $"Account {account}: an item of {item.Definition} has no id (IGameStore.NewItemId): not stored");
                    continue;
                }
                if (!keep.Add(item.Id))
                {
                    Freefall.Debug.LogWarning("[Store]", $"Account {account}: item {item.Id} is given twice: stored once, at {item.Place}");
                    continue;
                }
                var row = new ItemRow { Id = item.Id, Account = account, Place = item.Place ?? "", Definition = item.Definition ?? "", Count = item.Count, Data = item.Data ?? "" };
                if (stored.TryGetValue(item.Id, out var was) && was.Place == row.Place && was.Definition == row.Definition
                    && was.Count == row.Count && was.Data == row.Data)
                    continue;
                changed.Add(row);
            }
            if (changed.Count > 0)
                c.Execute("INSERT INTO items (id, account, place, definition, count, data) VALUES (@Id, @Account, @Place, @Definition, @Count, @Data) " +
                          "ON CONFLICT(id) DO UPDATE SET account = excluded.account, place = excluded.place, definition = excluded.definition, " +
                          "count = excluded.count, data = excluded.data", changed, tx);

            var gone = stored.Keys.Where(id => !keep.Contains(id)).Select(id => new { id, account }).ToList();
            if (gone.Count > 0)
                c.Execute("DELETE FROM items WHERE id = @id AND account = @account", gone, tx);

            c.Execute("UPDATE accounts SET last_seen = @now WHERE id = @account", new { now, account }, tx);
            return (changed.Count, gone.Count);
        }

        // A line for the first snapshot, then at most one a minute summing those since, and one for any slow one
        private void LogSnapshot(int characters, int written, int deleted, double ms)
        {
            var s = _sinceLog;
            _sinceLog = (s.Snapshots + 1, s.Characters + characters, s.Items + written, s.Deleted + deleted, Math.Max(s.SlowestMs, ms));
            long now = Stopwatch.GetTimestamp();
            bool first = Interlocked.Read(ref _snapshots) == 1;
            if (!first && ms < 250 && Stopwatch.GetElapsedTime(_loggedAt, now).TotalSeconds < 60) return;
            s = _sinceLog;
            Program.Log(s.Snapshots == 1
                ? $"[Store] Wrote {s.Characters} character{(s.Characters == 1 ? "" : "s")}: {s.Items} items written, {s.Deleted} deleted ({s.SlowestMs:0.0} ms)"
                : $"[Store] {s.Snapshots} snapshots since the last line: {s.Characters} characters, {s.Items} items written, {s.Deleted} deleted, slowest {s.SlowestMs:0.0} ms");
            _sinceLog = default;
            _loggedAt = now;
        }

        /// <summary>
        /// The end: everything queued is written (one last snapshot), the log folded into the file, the file closed. Call
        /// after the players have left (Net.Stop), so what game code saves at a leave is in it.
        /// </summary>
        public void Dispose()
        {
            if (_stopping) return;
            _stopping = true;
            _wake.Set();
            if (!_writer.Join(TimeSpan.FromSeconds(60)))
                Program.Log("[Store] The writer did not finish in 60 s: what it was writing may be lost");
            try
            {
                using var c = OpenWriter();
                WriteQueued(c);   // saves that came while the writer finished
                c.Execute("PRAGMA wal_checkpoint(TRUNCATE);");
            }
            catch (Exception e) { Freefall.Debug.LogWarning("[Store]", $"Closing: {e.Message}"); }
            _closed = true;
            SqliteConnection.ClearAllPools();
            Program.Log($"[Store] Closed {Path.GetFileName(FilePath)}: {_snapshots:N0} snapshots, {_charactersWritten:N0} characters, " +
                        $"{_itemsWritten:N0} items written, {_itemsDeleted:N0} deleted, {_failures:N0} failures");
            _wake.Dispose();
        }
    }
}
