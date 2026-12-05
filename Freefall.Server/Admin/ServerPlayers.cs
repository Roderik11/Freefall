using System.Text.Json;
using Freefall.Net;

namespace Freefall.Server.Admin
{
    /// <summary>
    /// The players as the admin host shows them (GET /api/server/players, MCP player_list, the page's table): who joined and
    /// who is still joining, their account, from where, their round trip, loss and bytes. Read from the status snapshot (main thread, a few
    /// times a second), so a page that polls queues nothing on the tick. Joins and leaves go into the server's log (the
    /// engine's [Net] lines) and to the page's WebSocket as they happen.
    /// </summary>
    static class ServerPlayers
    {
        private static readonly JsonSerializerOptions Json = new() { PropertyNamingPolicy = JsonNamingPolicy.CamelCase };

        /// <summary>After Net.Listen: the page hears of every join and leave.</summary>
        public static void Watch()
        {
            Net.Net.PlayerJoined += player => Tell("joined", player);
            Net.Net.PlayerLeft += player => Tell("left", player);
        }

        private static void Tell(string what, NetPlayer player)
        {
            var status = Describe(player, joined: what == "joined");
            ServerState.Publish();
            if (Program.Host is { } host && host.Sockets.Count > 0)
                host.Sockets.Broadcast(JsonSerializer.Serialize(new { type = "player", @event = what, player = status }, Json));
        }

        /// <summary>The players now, joined ones first (main thread: the snapshot).</summary>
        public static List<PlayerStatus> Describe()
        {
            var list = new List<PlayerStatus>(Net.Net.Players.Count + Net.Net.Joining.Count);
            foreach (var player in Net.Net.Players) list.Add(Describe(player, joined: true));
            foreach (var player in Net.Net.Joining) list.Add(Describe(player, joined: false));
            return list;
        }

        private static PlayerStatus Describe(NetPlayer p, bool joined) => new(
            p.Id, p.Name, joined ? "joined" : "joining", p.EndPoint, Math.Round(p.RoundTripMs, 1), Math.Round(p.LossPercent, 2),
            p.BytesIn, p.BytesOut, p.PacketsIn, p.PacketsOut,
            joined ? p.JoinedUtc : null,
            joined ? Math.Round((DateTime.UtcNow - p.JoinedUtc).TotalSeconds, 1) : null,
            p.Account);
    }

    /// <summary>A player as the admin host shows it; <see cref="Account"/> is its account in the store (0: none, or not yet checked).</summary>
    public sealed record PlayerStatus(int Id, string Name, string State, string? EndPoint, double RoundTripMs, double LossPercent,
        long BytesIn, long BytesOut, long PacketsIn, long PacketsOut, DateTime? JoinedUtc, double? Seconds, long Account);
}
