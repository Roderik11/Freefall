namespace Freefall.Net
{
    /// <summary>
    /// The server's database as game code sees it (SERVER_PLAN.md step 7): null outside a dedicated server with a store. The
    /// dedicated server sets it at start-up (Freefall.Server's SQLite store, world.db); the engine never touches a database.
    /// </summary>
    public static class GameStore
    {
        public static IGameStore? Current { get; set; }
    }

    /// <summary>
    /// One account's character and its items, kept by the server. An account is a character, for good: the id is
    /// <see cref="NetPlayer.Account"/>.
    /// </summary>
    public interface IGameStore
    {
        /// <summary>A new item id, never handed out before (64-bit, from the store; thread-safe).</summary>
        long NewItemId();

        /// <summary>
        /// The account's character as last saved, or null for a new one. Main thread; reads the database (fast: one row and
        /// its items), or what is queued for it and not yet written. The result is the caller's own copy.
        /// </summary>
        StoredCharacter? Load(long account);

        /// <summary>
        /// The account's character as it is now: written with the next snapshot (every few seconds and at shutdown, all
        /// changed characters in one transaction, on a background thread). Replaces whatever was queued for it. The items
        /// given are all of its items: rows of this account not among them are deleted. The store copies what it is given,
        /// so the caller may go on changing its objects.
        /// </summary>
        void Save(long account, StoredCharacter character);

        /// <summary>
        /// Several characters that must be written together (a trade between two players): queued as one, so the writer's
        /// next snapshot holds all of them or none, and a crash can never keep one side of an exchange without the other.
        /// The default queues them one by one; a store with a background writer overrides it.
        /// </summary>
        void SaveMany(IReadOnlyList<(long Account, StoredCharacter Character)> characters)
        {
            foreach (var (account, character) in characters) Save(account, character);
        }
    }

    /// <summary>A character as stored: the document (game code's format) and its items, one row each.</summary>
    public sealed class StoredCharacter
    {
        /// <summary>The character without its items (game code's format: the PlayerRecord's YAML).</summary>
        public string Document = "";

        public List<StoredItem> Items = new();

        /// <summary>A deep copy: the store keeps its own.</summary>
        public StoredCharacter Clone()
        {
            var copy = new StoredCharacter { Document = Document, Items = new List<StoredItem>(Items.Count) };
            foreach (var item in Items) copy.Items.Add(item.Clone());
            return copy;
        }
    }

    /// <summary>One item: one row with one place.</summary>
    public sealed class StoredItem
    {
        /// <summary><see cref="IGameStore.NewItemId"/>'s; an item without one (0) is not stored.</summary>
        public long Id;

        /// <summary>Where it is: game code's own encoding ("pack:page:x:y", "worn:slotGuid:index", "bank:page:x:y").</summary>
        public string Place = "";

        /// <summary>The ItemDefinition's GUID.</summary>
        public string Definition = "";

        public int Count = 1;

        /// <summary>The rest of the ItemInstance (rolls, affixes, rarity, durability, mount/ship health) as YAML.</summary>
        public string Data = "";

        public StoredItem Clone() => new() { Id = Id, Place = Place, Definition = Definition, Count = Count, Data = Data };
    }
}
