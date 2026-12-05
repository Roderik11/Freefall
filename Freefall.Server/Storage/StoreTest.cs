using System.Text;
using Freefall.Net;

namespace Freefall.Server.Storage
{
    /// <summary>
    /// <c>--net-test store[:chars]</c>: the store and the welcome tried with a stand-in character per account, before the
    /// game's scripts keep real ones (and in a build whose scripts do not yet). Each welcome loads the account's character
    /// and sends its document, padded with lines of mixed-width text to <see cref="WelcomeChars"/> chars (a long welcome);
    /// each join changes it and saves it: the first visit gets three items, every later one has its first item deleted,
    /// the next one moved and a new one added, and the document counts the visits. Every step goes into the log as
    /// "[StoreTest]" lines, so a restart of the server shows what it read back. Game code that sets
    /// <see cref="Net.Welcoming"/> itself replaces this one's.
    /// </summary>
    static class StoreTest
    {
        public static bool Enabled;

        /// <summary>The welcome's data padded to this many chars (0: the document alone).</summary>
        public static int WelcomeChars;

        public static void Start()
        {
            Program.Log($"[StoreTest] On: a stand-in character per account{(WelcomeChars > 0 ? $", welcomes padded to {WelcomeChars:N0} chars" : "")}");
            Net.Net.Welcoming = Welcoming;
            Net.Net.PlayerJoined += Joined;
        }

        private static string? Welcoming(NetPlayer player)
        {
            var character = GameStore.Current?.Load(player.Account);
            Program.Log($"[StoreTest] Welcoming {player} (account {player.Account}): " +
                        (character == null ? "a new character" : $"'{character.Document}', items {Describe(character)}"));
            var data = new StringBuilder(character?.Document ?? "new");
            // Lines with two- and three-byte UTF-8 chars, so a long welcome crosses the 64 KB string header in bytes
            int line = 0;
            while (data.Length < WelcomeChars)
                data.Append($"\n- line {line++}: Ærendil's blade, 鋼の剣, ø");
            if (WelcomeChars > 0) data.Length = WelcomeChars;
            Program.Log($"[StoreTest] Welcome data for {player}: {data.Length:N0} chars, {Encoding.UTF8.GetByteCount(data.ToString()):N0} UTF-8 bytes");
            return data.ToString();
        }

        private static void Joined(NetPlayer player)
        {
            if (GameStore.Current is not { } store || player.Account == 0) return;
            var character = store.Load(player.Account) ?? new StoredCharacter();
            int visit = character.Document.StartsWith("visit ") && int.TryParse(character.Document[6..], out int v) ? v + 1 : 1;
            string changes;
            if (character.Items.Count == 0)
            {
                character.Items.Add(Item(store, "pack:0:0:0", "sword-guid", 1, "rarity: 2\nrolls: [0.31, 0.87]"));
                character.Items.Add(Item(store, "worn:bow-slot:0", "bow-guid", 1, "rarity: 1\ndurability: 0.9"));
                character.Items.Add(Item(store, "bank:0:3:4", "arrow-guid", 40, ""));
                changes = "three items made";
            }
            else
            {
                var deleted = character.Items[0];
                character.Items.RemoveAt(0);
                if (character.Items.Count > 0) character.Items[0].Place = $"pack:0:{visit}:{visit}";
                character.Items.Add(Item(store, $"pack:1:{visit}:0", $"gift-{visit}-guid", visit, $"visit: {visit}"));
                changes = $"item {deleted.Id} deleted, {(character.Items.Count > 1 ? $"item {character.Items[0].Id} moved, " : "")}item {character.Items[^1].Id} made";
            }
            character.Document = $"visit {visit}";
            store.Save(player.Account, character);
            Program.Log($"[StoreTest] {player} (account {player.Account}) saved '{character.Document}': {changes}; items {Describe(character)}");
        }

        private static StoredItem Item(IGameStore store, string place, string definition, int count, string data)
            => new() { Id = store.NewItemId(), Place = place, Definition = definition, Count = count, Data = data };

        private static string Describe(StoredCharacter character)
            => "[" + string.Join(", ", character.Items.Select(i => $"{i.Id} {i.Definition} x{i.Count} at {i.Place}")) + "]";
    }
}
