using System.ComponentModel;
using Freefall.Commands;

namespace Freefall.Server.Admin
{
    /// <summary>
    /// The store's accounts as the admin host shows them (GET /api/server/accounts, MCP account_list, the page's table): id,
    /// name, created, last seen, when its character was last saved, its items, and whether it is on (from the status
    /// snapshot's players). Read from world.db on the thread pool with a connection of its own (WAL: it never waits for the
    /// writer), so a page that asks queues nothing on the tick.
    /// </summary>
    [CommandRoute("GET", "/api/server/accounts")]
    [Description("The store's accounts (one account = one character): id, name, created and last seen (UTC), when its character was last saved, its item count, online (joined or joining, with its player id). 'limit' (1000). Also the store: its file, schema, the writer's snapshots, characters and items written and deleted, failures, the last write's ms, what is queued.")]
    public sealed class AccountsCommand : Command, IAsyncCommand
    {
        public override CommandResult Execute(CommandContext context) => ExecuteAsync(context).Result;

        public Task<CommandResult> ExecuteAsync(CommandContext context)
        {
            if (Program.Store is not { } store)
                return Task.FromResult(CommandResult.Json(new { store = (object?)null, accounts = Array.Empty<AccountStatus>(),
                    note = "No store (--db none): players play as account 0 and nothing of a character is kept" }));
            int limit = context.Query.TryGetValue("limit", out var l) && int.TryParse(l, out var lv) ? Math.Clamp(lv, 1, 100_000) : 1000;
            return Task.Run(() =>
            {
                try
                {
                    // Who is on, by account (a refused second session never gets its account, so one player per account)
                    var on = new Dictionary<long, PlayerStatus>();
                    foreach (var p in ServerState.Snapshot?.Players ?? new List<PlayerStatus>())
                        if (p.Account != 0) on.TryAdd(p.Account, p);
                    var accounts = store.Accounts(limit).Select(a => new AccountStatus(a.Id, a.Name, a.Created, a.LastSeen, a.SavedAt, a.Items,
                        on.TryGetValue(a.Id, out var p) ? p.State : null, on.TryGetValue(a.Id, out p) ? p.Id : null)).ToList();
                    return CommandResult.Json(new { store = store.Describe(), count = accounts.Count, online = on.Count, accounts });
                }
                catch (Exception e)
                {
                    return CommandResult.Error(500, $"Reading the accounts failed: {e.Message}");
                }
            });
        }
    }

    /// <summary>An account: <see cref="Online"/> is its player's state (joined, joining) or null when it is not on.</summary>
    public sealed record AccountStatus(long Id, string Name, string Created, string LastSeen, string? SavedAt, long Items,
        string? Online, int? PlayerId);
}
