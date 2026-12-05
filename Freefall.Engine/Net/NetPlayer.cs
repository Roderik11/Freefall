using LiteNetLib;

namespace Freefall.Net
{
    /// <summary>
    /// A connected player. On the server: every connection that finished joining (its scene loaded, its world fingerprint
    /// checked). On a client: every other player the server announced, and the client's own (<see cref="Net.Local"/>).
    /// </summary>
    public sealed class NetPlayer
    {
        internal NetPlayer(int id, string name, bool isLocal, NetPeer? peer)
        {
            Id = id;
            Name = name;
            IsLocal = isLocal;
            Peer = peer;
            if (peer != null) EndPoint = peer.ToString();
        }

        /// <summary>Given by the server, never 0.</summary>
        public int Id { get; }

        public string Name { get; }

        /// <summary>
        /// The account's id in the server's store (one account = one character). Server: every joined player's (and a
        /// joining one's once its key was checked); client: its own (<see cref="Net.Local"/>) after the welcome, 0 for the
        /// others. 0 where there is no store (the editor, a server started without one: <see cref="Net.Authenticate"/> unset).
        /// </summary>
        public long Account { get; internal set; }

        /// <summary>A client's own player.</summary>
        public bool IsLocal { get; }

        /// <summary>Game code's: the player's body (a RemotePlayer component), say.</summary>
        public object? Tag { get; set; }

        /// <summary>
        /// The round trip to this player in ms as LiteNetLib measures it (its pings): on the server for every player; on a
        /// client for its own player (to the server), 0 for the others.
        /// </summary>
        public float RoundTripMs => Peer?.RoundTripTime ?? 0f;

        // ── Server only: the connection, for the admin page ──

        /// <summary>The remote address and port (server), or the server's (a client's own player).</summary>
        public string? EndPoint { get; }

        /// <summary>When the player finished joining (UTC).</summary>
        public DateTime JoinedUtc { get; internal set; }

        /// <summary>Bytes and packets received from and sent to this player since it connected.</summary>
        public long BytesIn => Peer?.Statistics.BytesReceived ?? 0;
        public long BytesOut => Peer?.Statistics.BytesSent ?? 0;
        public long PacketsIn => Peer?.Statistics.PacketsReceived ?? 0;
        public long PacketsOut => Peer?.Statistics.PacketsSent ?? 0;

        /// <summary>Packets lost on the way to this player (sent again by the reliable channels), as a share of those sent, in percent.</summary>
        public float LossPercent => Peer?.Statistics.PacketLossPercent ?? 0f;

        /// <summary>The connection (server: this player's; a client's own player: the server's). Null for the others on a client.</summary>
        internal NetPeer? Peer;

        /// <summary>Server: the connection finished joining (until then only the engine's join messages are taken from it).</summary>
        internal bool Joined;

        /// <summary>Server: when it connected (a Stopwatch timestamp), for how long a join took.</summary>
        internal long ConnectedAt;

        /// <summary>Server: its account key was checked (<see cref="Net.Authenticate"/>), or there is nothing to check.</summary>
        internal bool Authenticated;

        /// <summary>Server: its welcome went out for the scene the server runs now (cleared when the server loads another).</summary>
        internal bool Welcomed;

        public override string ToString() => $"#{Id} {Name}";
    }
}
