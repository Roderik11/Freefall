using System.Diagnostics;
using System.Net;
using System.Net.Sockets;
using Freefall.Base;
using Freefall.World;
using LiteNetLib;

namespace Freefall.Net
{
    /// <summary>
    /// The game's network (SERVER_PLAN.md step 4; .agent/knowledge/networking/transport.md): one LiteNetLib NetManager per
    /// process, a dedicated server listening (<see cref="Listen"/>) or a client of one (<see cref="Connect"/>). Polled at the
    /// start of <see cref="Engine.Tick"/>, also while a scene loads (systems do not update then, and a client's load takes
    /// about 35 s), and what was sent goes out at the end of the tick. LiteNetLib's own thread keeps the connection
    /// (acks, pings, resends) while the main thread is busy, so a long tick does not time a client out.
    ///
    /// Messages are structs that write and read themselves (<see cref="INetMessage"/>), registered under an id: the engine
    /// keeps 0..99, game code uses 100 and up. Handlers run on the main thread in Engine.Tick, before the update.
    ///
    /// The join (engine): Hello (protocol, build version, name: the connection request's data) → Welcome (player id, the
    /// server's scene, the game hour, the sea) → the client loads that scene → Ready (its world fingerprint) → the server
    /// checks it and raises <see cref="PlayerJoined"/>, tells the others and tells the newcomer about everyone. A wrong
    /// protocol or build version is refused at the connect, a wrong fingerprint at Ready, with a reason the client logs.
    /// The world's shared numbers (the clock, the sea, each water's ice) are kept in step by <see cref="NetWorld"/>.
    ///
    /// Main thread only: one writer serves every send.
    /// </summary>
    public static class Net
    {
        /// <summary>The engine's join and world messages; a client and server of different protocols are refused at the connect.</summary>
        public const int ProtocolVersion = 1;

        /// <summary>UDP port of the game's traffic (the admin host is TCP 21730, localhost only).</summary>
        public const int DefaultPort = 21740;

        /// <summary>The first message id game code may register; the engine keeps those below.</summary>
        public const ushort FirstGameId = 100;

        private const string ConnectKey = "Freefall";

        // ── The engine's messages (ids 0..99) ──
        internal const ushort MsgWelcome = 2, MsgReady = 3, MsgJoined = 4, MsgPlayerJoined = 5, MsgPlayerLeft = 6;
        internal const ushort MsgClock = 10, MsgSea = 11, MsgIce = 12;

        public static NetRole Role { get; private set; }

        /// <summary>A client joined: the server's welcome has arrived (it may still be loading the server's scene).</summary>
        public static bool IsConnected { get; private set; }

        /// <summary>A client: the server let it in (its world fingerprint was taken); false again when the connection ends.</summary>
        public static bool HasJoined { get; private set; }

        /// <summary>A client's own player, after the welcome.</summary>
        public static NetPlayer? Local { get; private set; }

        /// <summary>Server: the players who joined. Client: the other players the server announced.</summary>
        public static IReadOnlyList<NetPlayer> Players => _players;

        /// <summary>Server: connections that are still joining (loading the scene, or waiting for the server's).</summary>
        public static IReadOnlyList<NetPlayer> Joining => _pending;

        /// <summary>
        /// <see cref="Engine.TickCount"/> on the server; on a client the server's tick as last heard (the clock message,
        /// every 10 s), advanced locally by the server's tick rate and half the round trip.
        /// </summary>
        public static int Tick
        {
            get
            {
                if (Role != NetRole.Client) return Engine.TickCount;
                if (_heardTickAt == 0) return 0;
                double seconds = Stopwatch.GetElapsedTime(_heardTickAt).TotalSeconds + (Local?.RoundTripMs ?? 0f) * 0.0005;
                return _heardTick + (int)(seconds * TickRate);
            }
        }

        /// <summary>
        /// Ticks a second: on the server the host's loop sets it (Freefall.Server's --tick, 60); on a client it is the server's,
        /// as its welcome and clock messages say.
        /// </summary>
        public static float TickRate { get; set; } = 60f;

        /// <summary>Server: a connection finished joining (its scene loaded, fingerprint checked). Client: another player appeared.</summary>
        public static event Action<NetPlayer>? PlayerJoined;

        /// <summary>Server: a connection that had joined left or was dropped. Client: another player left.</summary>
        public static event Action<NetPlayer>? PlayerLeft;

        /// <summary>Client: the server's scene began to load after the welcome (the host shows it as it would its own first load).</summary>
        public static event Action<SceneLoad>? JoinLoadStarted;

        /// <summary>Client: the connection ended, and why (refused, timed out, the server closed). Main thread.</summary>
        public static event Action<string>? Disconnected;

        /// <summary>Client: why the last connection ended or was refused; null while connected or never connected.</summary>
        public static string? DisconnectReason { get; private set; }

        /// <summary>
        /// Server: a client whose world fingerprint differs from the server's is refused (true), or let in with a warning in
        /// the log (false).
        /// </summary>
        public static bool RefuseWrongFingerprint { get; set; } = true;

        /// <summary>Server: the world fingerprint of the scene it runs, taken when the scene was ready.</summary>
        public static SceneFingerprint.World? ServerFingerprint { get; private set; }

        /// <summary>
        /// Client, for tests of the refusals: "protocol" claims another protocol, "build" another build version, "fingerprint"
        /// another world. Set before <see cref="Connect"/> (the player's --net-test).
        /// </summary>
        public static string? TestMismatch { get; set; }

        /// <summary>The UDP port it listens on (server) or its own (client); 0 when not running.</summary>
        public static int Port => _manager?.LocalPort ?? 0;

        private static NetManager? _manager;
        private static readonly Listener _listener = new();
        private static readonly NetWriter _writer = new();
        private static readonly NetReader _reader = new();
        private static readonly List<NetPlayer> _players = new();
        private static readonly List<NetPlayer> _pending = new();
        private static Handler?[] _handlers = new Handler?[128];
        private static HashSet<ushort>? _warned;
        private static int _nextPlayerId = 1;

        // Client
        private static NetPeer? _server;
        private static string _name = "";
        private static string? _serverEndPoint;
        private static int _heardTick;
        private static long _heardTickAt;

        // ── Registration and sending ──

        private abstract class Handler
        {
            public Type Type = null!;
            public abstract void Invoke(NetPlayer? from, NetReader reader);
        }

        private sealed class Handler<T> : Handler where T : struct, INetMessage
        {
            public Action<NetPlayer?, T> Action = null!;

            public override void Invoke(NetPlayer? from, NetReader reader)
            {
                var message = default(T);
                message.Read(reader);
                Action(from, message);
            }
        }

        // A message type's id and delivery, set by Register: what a send of it needs
        private static class Kind<T> where T : struct, INetMessage
        {
            public static bool Registered;
            public static ushort Id;
            public static DeliveryMethod Method;
        }

        /// <summary>
        /// Message ids: the engine keeps 0..99, game code uses 100 and up. Register once (a system's Initialize), on every
        /// side that sends or receives it: a send looks up the id and channel here. The handler runs on the main thread, in
        /// Engine.Tick, before the update. <c>from</c> is the sender on the server, null on a client (everything a client
        /// receives comes from the server). On the server a game message from a connection that has not finished joining is
        /// dropped. Registering an id again replaces its handler (a script reload).
        /// </summary>
        public static void Register<T>(ushort id, NetChannel channel, Action<NetPlayer?, T> handler) where T : struct, INetMessage
        {
            ArgumentNullException.ThrowIfNull(handler);
            if (id < FirstGameId && typeof(T).Assembly != typeof(Net).Assembly)
                throw new ArgumentOutOfRangeException(nameof(id), $"Message ids below {FirstGameId} are the engine's ({typeof(T).Name} asked for {id})");
            Bind(id, channel, handler);
        }

        private static void Bind<T>(ushort id, NetChannel channel, Action<NetPlayer?, T> handler) where T : struct, INetMessage
        {
            if (id >= _handlers.Length) Array.Resize(ref _handlers, Math.Max(id + 1, _handlers.Length * 2));
            if (_handlers[id] is { } existing && existing.Type.FullName != typeof(T).FullName)
                Debug.LogWarning("[Net]", $"Message id {id} was {existing.Type.Name}, now {typeof(T).Name}: two message types share an id");
            _handlers[id] = new Handler<T> { Type = typeof(T), Action = handler };
            Kind<T>.Id = id;
            Kind<T>.Method = Method(channel);
            Kind<T>.Registered = true;
        }

        private static DeliveryMethod Method(NetChannel channel) => channel switch
        {
            NetChannel.Unreliable => DeliveryMethod.Unreliable,
            NetChannel.Sequenced => DeliveryMethod.Sequenced,
            NetChannel.ReliableUnordered => DeliveryMethod.ReliableUnordered,
            _ => DeliveryMethod.ReliableOrdered,
        };

        // The shared writer with the message's id and body; false (and a warning once) for a type nobody registered
        private static bool Write<T>(in T message, out DeliveryMethod method) where T : struct, INetMessage
        {
            method = Kind<T>.Method;
            if (!Kind<T>.Registered)
            {
                WarnOnce(ushort.MaxValue, $"{typeof(T).Name} is sent but was never registered (Net.Register): dropped");
                return false;
            }
            _writer.Reset();
            _writer.Put(Kind<T>.Id);
            message.Write(_writer);
            return true;
        }

        /// <summary>Client: a message to the server. Nothing happens unless connected.</summary>
        public static void SendToServer<T>(in T message) where T : struct, INetMessage
        {
            if (_server == null || Role != NetRole.Client) return;
            if (Write(in message, out var method)) _server.Send(_writer.Data, 0, method);
        }

        /// <summary>Server: a message to one player.</summary>
        public static void Send<T>(NetPlayer to, in T message) where T : struct, INetMessage
        {
            if (to?.Peer == null || Role != NetRole.Server) return;
            if (Write(in message, out var method)) to.Peer.Send(_writer.Data, 0, method);
        }

        /// <summary>Server: a message to every player who joined, but <paramref name="except"/>.</summary>
        public static void SendToAll<T>(in T message, NetPlayer? except = null) where T : struct, INetMessage
        {
            if (Role != NetRole.Server || _players.Count == 0) return;
            if (!Write(in message, out var method)) return;
            foreach (var player in _players)
                if (player != except) player.Peer?.Send(_writer.Data, 0, method);
        }

        // ── Starting ──

        /// <summary>
        /// Server: listen for players on this UDP port (all addresses). The process must be a dedicated server
        /// (<see cref="Engine.InitializeServer"/>). False when the port is taken.
        /// </summary>
        public static bool Listen(int port = DefaultPort)
        {
            if (_manager != null) throw new InvalidOperationException("The network is started already");
            Role = NetRole.Server;
            _manager = NewManager();
            if (!_manager.Start(port))
            {
                Debug.LogError("[Net]", $"Could not listen on UDP port {port} (taken by another server?)");
                _manager = null;
                Role = NetRole.Offline;
                return false;
            }
            RegisterEngineMessages();
            SceneManager.LoadStarted += OnServerLoadStarted;
            SceneManager.Ready += OnServerLoadReady;
            if (SceneManager.Current != null && !SceneManager.IsLoading) TakeServerFingerprint();
            Debug.LogAlways($"[Net] Listening on UDP {_manager.LocalPort} (protocol {ProtocolVersion}, build {Engine.BuildVersion ?? "none"})");
            return true;
        }

        /// <summary>
        /// Client: join the server at <paramref name="host"/>:<paramref name="port"/> as <paramref name="name"/>. Call before the
        /// first scene is read: this makes the process a client of a server (<see cref="Engine.SetRoles"/>: IsServer false), and
        /// the engine loads the server's scene itself once the welcome arrives (<see cref="JoinLoadStarted"/>), then reports its
        /// world fingerprint. <paramref name="latencyMs"/> and <paramref name="lossPercent"/> put a slow, lossy line between it and
        /// the server for tests (<see cref="NetSimRelay"/>: the round trip grows by the latency, and that share of the datagrams
        /// is lost each way).
        /// </summary>
        public static void Connect(string host, int port, string name, int latencyMs = 0, int lossPercent = 0)
        {
            if (_manager != null) throw new InvalidOperationException("The network is started already");
            Role = NetRole.Client;
            Engine.SetRoles(client: true, server: false);
            _name = string.IsNullOrWhiteSpace(name) ? "Player" : name.Trim();
            _manager = NewManager();
            _manager.Start();
            RegisterEngineMessages();

            _serverEndPoint = $"{host}:{port}";
            string toHost = host;
            int toPort = port;
            if (latencyMs > 0 || lossPercent > 0)
            {
                var address = Dns.GetHostAddresses(host).FirstOrDefault(a => a.AddressFamily == AddressFamily.InterNetwork)
                              ?? throw new ArgumentException($"No IPv4 address for {host}");
                _relay = new NetSimRelay(new IPEndPoint(address, port), latencyMs, lossPercent);
                (toHost, toPort) = ("127.0.0.1", _relay.Port);
            }

            // Hello: the connection request's data, so a wrong protocol or build is refused before anything else is sent
            _writer.Reset();
            _writer.Put(ConnectKey);
            _writer.Put(TestMismatch == "protocol" ? -ProtocolVersion : ProtocolVersion);
            _writer.Put(TestMismatch == "build" ? (Engine.BuildVersion ?? "") + "-test" : Engine.BuildVersion ?? "");
            _writer.Put(_name);
            _server = _manager.Connect(toHost, toPort, _writer.Data);
            Debug.LogAlways($"[Net] Connecting to {_serverEndPoint} as {_name} (protocol {ProtocolVersion}, build {Engine.BuildVersion ?? "none"}" +
                            (_relay != null ? $", through a simulated line: +{latencyMs} ms round trip, {lossPercent} % lost each way (relay on UDP {_relay.Port})" : "") +
                            (TestMismatch != null ? $", test mismatch '{TestMismatch}'" : "") + ")");
        }

        private static NetSimRelay? _relay;

        /// <summary>
        /// Close the connections (a client says goodbye, a server tells everyone) and stop. The hosts call it at exit; a
        /// client stopped is a game played alone again (Offline, both roles) and may Connect anew.
        /// </summary>
        public static void Stop()
        {
            if (_manager == null) return;
            try { _manager.Stop(true); }
            catch (Exception e) { Debug.LogWarning("[Net]", $"Stopping: {e.Message}"); }
            _manager = null;
            if (_relay != null)
            {
                var (dropped, passed) = _relay.Counts;
                Debug.LogAlways($"[Net] The simulated line passed {passed:N0} datagrams and lost {dropped:N0}");
                _relay.Dispose();
                _relay = null;
            }
            if (Role == NetRole.Server)
            {
                SceneManager.LoadStarted -= OnServerLoadStarted;
                SceneManager.Ready -= OnServerLoadReady;
            }
            Debug.LogAlways($"[Net] Stopped ({_players.Count} players)");
            _players.Clear();
            _pending.Clear();
            _server = null;
            IsConnected = false;
            HasJoined = false;
            Local = null;

            // A client is a game played alone again (both roles), so it may try to join anew: a join from the main menu
            // that was refused or found no server goes back to the menu
            if (Role == NetRole.Client)
            {
                Role = NetRole.Offline;
                Engine.SetRoles(client: true, server: true);
            }
        }

        private static NetManager NewManager() => new(_listener)
        {
            // LiteNetLib's thread keeps the connection while the main thread is busy (a client's load, a long tick):
            // a peer quiet for this long is gone
            DisconnectTimeout = 10000,
            EnableStatistics = true,
            AutoRecycle = false,
            UnsyncedEvents = false,
            IPv6Enabled = false,
        };

        // ── Every tick ──

        private static readonly ProfilerMarker _pollMarker = ProfilerMarker.Get("Net poll");
        private static readonly ProfilerMarker _flushMarker = ProfilerMarker.Get("Net send");

        /// <summary>Engine.Tick, first thing (also during a load): what arrived, handled in order; a client's clock and sea steered.</summary>
        internal static void Poll()
        {
            if (_manager == null) return;
            using (_pollMarker.Auto())
            {
                _manager.PollEvents();
                if (Role == NetRole.Client) NetWorld.ClientTick();
            }
        }

        /// <summary>Engine.Tick, last thing: the server's world numbers, then everything sent this tick goes out now.</summary>
        internal static void Flush()
        {
            if (_manager == null) return;
            using (_flushMarker.Auto())
            {
                if (Role == NetRole.Server && _players.Count > 0) NetWorld.ServerTick();
                _manager.TriggerUpdate();
            }
        }

        // ── The listener (main thread: PollEvents) ──

        private sealed class Listener : INetEventListener
        {
            public void OnConnectionRequest(ConnectionRequest request) => Net.OnConnectionRequest(request);
            public void OnPeerConnected(NetPeer peer) => Net.OnPeerConnected(peer);
            public void OnPeerDisconnected(NetPeer peer, DisconnectInfo info) => Net.OnPeerDisconnected(peer, info);
            public void OnNetworkReceive(NetPeer peer, NetPacketReader reader, byte channel, DeliveryMethod method) => Net.OnReceive(peer, reader);
            public void OnNetworkError(IPEndPoint endPoint, SocketError socketError)
                => Debug.LogWarning("[Net]", $"Socket error {socketError} with {endPoint}");
            public void OnNetworkReceiveUnconnected(IPEndPoint endPoint, NetPacketReader reader, UnconnectedMessageType type) => reader.Recycle();
            public void OnNetworkLatencyUpdate(NetPeer peer, int latency) { }
            public void OnMessageDelivered(NetPeer peer, object userData) { }
            public void OnNtpResponse(LiteNetLib.Utils.NtpPacket packet) { }
            public void OnPeerAddressChanged(NetPeer peer, IPEndPoint previousAddress) { }
        }

        private static void OnReceive(NetPeer peer, NetPacketReader packet)
        {
            ushort id = 0;
            try
            {
                if (packet.AvailableBytes < 2) return;
                id = packet.GetUShort();
                var handler = id < _handlers.Length ? _handlers[id] : null;
                if (handler == null)
                {
                    WarnOnce(id, $"A message with id {id} arrived that nothing registered: dropped");
                    return;
                }
                NetPlayer? from = null;
                if (Role == NetRole.Server)
                {
                    from = peer.Tag as NetPlayer;
                    // Until it has joined, a connection may only speak the join
                    if (from == null || (!from.Joined && id >= FirstGameId)) return;
                }
                _reader.Data = packet;
                handler.Invoke(from, _reader);
            }
            catch (Exception e)
            {
                WarnOnce(id, $"Message {id} ({(id < _handlers.Length ? _handlers[id]?.Type.Name : null)}) from {peer}: {e}");
            }
            finally
            {
                packet.Recycle();
            }
        }

        private static void WarnOnce(ushort id, string message)
        {
            _warned ??= new HashSet<ushort>();
            if (_warned.Add(id)) Debug.LogWarning("[Net]", message);
        }

        // ── Server: the join ──

        private static void OnConnectionRequest(ConnectionRequest request)
        {
            if (Role != NetRole.Server)
            {
                request.Reject();
                return;
            }
            string key, build, name;
            int protocol;
            try
            {
                key = request.Data.GetString();
                protocol = request.Data.GetInt();
                build = request.Data.GetString();
                name = request.Data.GetString();
            }
            catch (Exception)
            {
                request.Reject();
                return;
            }
            if (key != ConnectKey)
            {
                request.Reject();
                return;
            }
            name = string.IsNullOrWhiteSpace(name) ? "Player" : name.Trim();
            if (name.Length > 32) name = name[..32];
            string? refusal = null;
            if (protocol != ProtocolVersion)
                refusal = $"The server speaks protocol {ProtocolVersion}, this game {protocol}: update the game";
            else if (build != (Engine.BuildVersion ?? ""))
                refusal = $"The server runs build {Engine.BuildVersion ?? "(none)"}, this game is build {(build.Length > 0 ? build : "(none)")}: update the game";
            if (refusal != null)
            {
                Debug.LogAlways($"[Net] Refused {name} from {request.RemoteEndPoint}: {refusal}");
                request.Reject(Reason(refusal));
                return;
            }

            var peer = request.Accept();
            var player = new NetPlayer(_nextPlayerId++, name, false, peer) { ConnectedAt = Stopwatch.GetTimestamp() };
            peer.Tag = player;
            _pending.Add(player);
            Debug.LogAlways($"[Net] {name} connecting from {peer} as #{player.Id} (build {(build.Length > 0 ? build : "none")})");
        }

        private static byte[] Reason(string text)
        {
            var writer = new LiteNetLib.Utils.NetDataWriter();
            writer.Put(text);
            return writer.CopyData();
        }

        private static void OnPeerConnected(NetPeer peer)
        {
            if (Role == NetRole.Client)
            {
                Debug.LogAlways($"[Net] Connected to {peer} (round trip {peer.RoundTripTime} ms): waiting for the welcome");
                return;
            }
            if (peer.Tag is NetPlayer player && ServerReady) Welcome(player);
            // else: welcomed when the server's scene is ready (OnServerLoadReady)
        }

        private static bool ServerReady => SceneManager.Current != null && !SceneManager.IsLoading && ServerFingerprint != null;

        private static void Welcome(NetPlayer player)
        {
            var scene = SceneManager.Current!;
            var welcome = new WelcomeMessage
            {
                PlayerId = player.Id,
                SceneGuid = scene.Guid ?? "",
                SceneName = scene.Name ?? "",
                Tick = Engine.TickCount,
                TickRate = TickRate,
            };
            NetWorld.ReadState(ref welcome.World);
            Send(player, welcome);
            Debug.LogAlways($"[Net] Welcomed {player}: {scene.Name}, game hour {GameClock.TimeOfDay:0.00} of day {GameClock.Day}");
        }

        private static void OnServerLoadStarted(SceneLoad load)
        {
            ServerFingerprint = null;
            // Players in the old world cannot stay: they join again into the new one
            foreach (var player in _players.ToArray())
                player.Peer?.Disconnect(Reason($"The server is loading another scene ({load.Name}): connect again when it is ready"));
        }

        private static void OnServerLoadReady(SceneLoad load)
        {
            if (load.Error != null) return;
            TakeServerFingerprint();
            foreach (var player in _pending)
                if (player.Peer is { ConnectionState: ConnectionState.Connected }) Welcome(player);
        }

        private static void TakeServerFingerprint()
        {
            var watch = Stopwatch.StartNew();
            ServerFingerprint = SceneFingerprint.OfWorld();
            Debug.LogAlways($"[Net] World fingerprint of {SceneManager.Current?.Name}: {ServerFingerprint} ({watch.Elapsed.TotalMilliseconds:0} ms)");
        }

        private static void OnReady(NetPlayer? from, ReadyMessage ready)
        {
            if (Role != NetRole.Server || from == null || from.Joined || ServerFingerprint is not { } mine) return;
            var theirs = ready.World;
            if (TestMismatch == "fingerprint") theirs.Total ^= 1;
            double joinSeconds = Stopwatch.GetElapsedTime(from.ConnectedAt).TotalSeconds;
            if (theirs.Total != mine.Total)
            {
                string differs = mine.Differences(theirs);
                if (RefuseWrongFingerprint)
                {
                    Debug.LogAlways($"[Net] Refused {from}: its world differs from the server's ({differs})");
                    from.Peer?.Disconnect(Reason($"This game's world differs from the server's ({differs}): the same build should load the same world"));
                    return;
                }
                Debug.LogWarning("[Net]", $"{from}'s world differs from the server's ({differs}): let in (RefuseWrongFingerprint is off)");
            }

            _pending.Remove(from);
            from.Joined = true;
            from.JoinedUtc = DateTime.UtcNow;
            _players.Add(from);

            // The newcomer first hears of everyone already here, then that it is in; the others hear of it
            foreach (var other in _players)
                if (other != from) Send(from, new PlayerJoinedMessage { Id = other.Id, Name = other.Name });
            Send(from, new JoinedMessage { Players = _players.Count });
            SendToAll(new PlayerJoinedMessage { Id = from.Id, Name = from.Name }, except: from);
            var (waters, frozen) = NetWorld.SendIceTable(from);
            Debug.LogAlways($"[Net] {from} joined from {from.EndPoint} after {joinSeconds:0.0} s, world fingerprint " +
                            $"{(theirs.Total == mine.Total ? "equal" : "different")}, sent the ice of {waters} waters ({frozen} with ice) " +
                            $"({_players.Count} players)");
            Raise(PlayerJoined, from);
        }

        // ── Client: the join ──

        private static void OnWelcome(NetPlayer? _, WelcomeMessage welcome)
        {
            if (Role != NetRole.Client) return;
            Local = new NetPlayer(welcome.PlayerId, _name, true, _server);
            IsConnected = true;
            DisconnectReason = null;
            TickRate = welcome.TickRate > 0 ? welcome.TickRate : 60f;
            _heardTick = welcome.Tick;
            _heardTickAt = Stopwatch.GetTimestamp();
            NetWorld.Welcomed(welcome.World);

            var scene = Engine.Assets.LoadByGuid<Freefall.Assets.SceneAsset>(welcome.SceneGuid);
            Debug.LogAlways($"[Net] Welcome as #{welcome.PlayerId} {_name}: the server runs {welcome.SceneName} ({welcome.SceneGuid}), " +
                            $"game hour {welcome.World.Hours % 24.0:0.00}, tick {welcome.Tick} at {welcome.TickRate:0} Hz");
            if (scene == null)
            {
                Leave($"The server's scene {welcome.SceneName} ({welcome.SceneGuid}) is not in this game's packs");
                return;
            }
            var load = SceneManager.LoadAsync(scene);
            load.Completed += OnJoinLoadDone;
            Raise(JoinLoadStarted, load);
        }

        private static void OnJoinLoadDone(SceneLoad load)
        {
            if (load.Superseded || Role != NetRole.Client || _server == null) return;
            if (load.Error != null)
            {
                Leave($"The server's scene failed to load here: {load.Error.Message}");
                return;
            }
            NetWorld.Loaded();
            var watch = Stopwatch.StartNew();
            var world = SceneFingerprint.OfWorld();
            Debug.LogAlways($"[Net] {load.Name} loaded in {load.Seconds:0.0} s; world fingerprint {world} ({watch.Elapsed.TotalMilliseconds:0} ms): ready");
            if (TestMismatch == "fingerprint") world.Total ^= 0x5A5A;
            SendToServer(new ReadyMessage { World = world });
        }

        private static void OnJoined(NetPlayer? _, JoinedMessage joined)
        {
            if (Role != NetRole.Client) return;
            HasJoined = true;
            Debug.LogAlways($"[Net] Joined: {joined.Players} player{(joined.Players == 1 ? "" : "s")} on the server");
        }

        private static void OnPlayerJoined(NetPlayer? _, PlayerJoinedMessage message)
        {
            if (Role != NetRole.Client || message.Id == Local?.Id) return;
            foreach (var p in _players) if (p.Id == message.Id) return;
            var player = new NetPlayer(message.Id, message.Name, false, null) { Joined = true, JoinedUtc = DateTime.UtcNow };
            _players.Add(player);
            Debug.LogAlways($"[Net] {player} is here");
            Raise(PlayerJoined, player);
        }

        private static void OnPlayerLeft(NetPlayer? _, PlayerLeftMessage message)
        {
            if (Role != NetRole.Client) return;
            for (int i = 0; i < _players.Count; i++)
            {
                if (_players[i].Id != message.Id) continue;
                var player = _players[i];
                _players.RemoveAt(i);
                Debug.LogAlways($"[Net] {player} left");
                Raise(PlayerLeft, player);
                return;
            }
        }

        // A client gives up on its own: tells the server why, and ends as a disconnect does
        private static void Leave(string reason)
        {
            Debug.LogAlways($"[Net] Leaving: {reason}");
            _server?.Disconnect(Reason(reason));
            Disconnect(reason);
        }

        // ── Both: a connection ended ──

        private static void OnPeerDisconnected(NetPeer peer, DisconnectInfo info)
        {
            string reason = info.Reason switch
            {
                LiteNetLib.DisconnectReason.Timeout => "timed out",
                LiteNetLib.DisconnectReason.RemoteConnectionClose => "closed",
                LiteNetLib.DisconnectReason.ConnectionRejected => "refused",
                LiteNetLib.DisconnectReason.DisconnectPeerCalled => "dropped",
                _ => info.Reason.ToString(),
            };
            if (info.AdditionalData is { AvailableBytes: > 0 } data)
            {
                try { reason += ": " + data.GetString(); }
                catch (Exception) { }
            }

            if (Role == NetRole.Client)
            {
                if (peer == _server) Disconnect(info.Reason == LiteNetLib.DisconnectReason.ConnectionFailed
                    ? $"could not reach the server at {_serverEndPoint}" : $"the server {reason}");
                return;
            }

            if (peer.Tag is not NetPlayer player) return;
            if (player.Joined && _players.Remove(player))
            {
                Debug.LogAlways($"[Net] {player} left ({reason}) after {(DateTime.UtcNow - player.JoinedUtc).TotalSeconds:0} s; " +
                                $"{player.BytesIn / 1024.0:0.#} KiB in, {player.BytesOut / 1024.0:0.#} KiB out ({_players.Count} players)");
                SendToAll(new PlayerLeftMessage { Id = player.Id });
                Raise(PlayerLeft, player);
            }
            else if (_pending.Remove(player))
                Debug.LogAlways($"[Net] {player} left before it had joined ({reason})");
            player.Peer = null;
        }

        private static void Disconnect(string reason)
        {
            if (_server == null && !IsConnected) return;
            DisconnectReason = reason;
            Debug.LogAlways($"[Net] Disconnected: {reason}");
            _server = null;
            IsConnected = false;
            HasJoined = false;
            var others = _players.ToArray();
            _players.Clear();
            foreach (var player in others) Raise(PlayerLeft, player);
            if (Local != null) Local.Peer = null;
            NetWorld.Disconnected();
            Raise(Disconnected, reason);
        }

        // Game code's handlers: one that throws is logged and the others still run
        private static void Raise<T>(Action<T>? handlers, T value)
        {
            if (handlers == null) return;
            foreach (Action<T> handler in handlers.GetInvocationList())
            {
                try { handler(value); }
                catch (Exception e) { Debug.LogError("[Net]", $"{handler.Method.DeclaringType?.Name}.{handler.Method.Name} threw: {e}"); }
            }
        }

        // ── The engine's messages ──

        private static bool _engineRegistered;

        private static void RegisterEngineMessages()
        {
            if (_engineRegistered) return;
            _engineRegistered = true;
            Bind<WelcomeMessage>(MsgWelcome, NetChannel.ReliableOrdered, OnWelcome);
            Bind<ReadyMessage>(MsgReady, NetChannel.ReliableOrdered, OnReady);
            Bind<JoinedMessage>(MsgJoined, NetChannel.ReliableOrdered, OnJoined);
            Bind<PlayerJoinedMessage>(MsgPlayerJoined, NetChannel.ReliableOrdered, OnPlayerJoined);
            Bind<PlayerLeftMessage>(MsgPlayerLeft, NetChannel.ReliableOrdered, OnPlayerLeft);
            NetWorld.Register();
        }

        internal static void BindEngine<T>(ushort id, NetChannel channel, Action<NetPlayer?, T> handler) where T : struct, INetMessage
            => Bind(id, channel, handler);

        /// <summary>Client: the server's tick as a clock message said it (NetWorld).</summary>
        internal static void HeardTick(int tick, float rate)
        {
            _heardTick = tick;
            _heardTickAt = Stopwatch.GetTimestamp();
            if (rate > 0) TickRate = rate;
        }

        internal struct WelcomeMessage : INetMessage
        {
            public int PlayerId;
            public string SceneGuid, SceneName;
            public int Tick;
            public float TickRate;
            public NetWorld.State World;

            public void Write(NetWriter w)
            {
                w.Put(PlayerId);
                w.Put(SceneGuid);
                w.Put(SceneName);
                w.Put(Tick);
                w.Put(TickRate);
                World.Write(w);
            }

            public void Read(NetReader r)
            {
                PlayerId = r.GetInt();
                SceneGuid = r.GetString();
                SceneName = r.GetString();
                Tick = r.GetInt();
                TickRate = r.GetFloat();
                World.Read(r);
            }
        }

        internal struct ReadyMessage : INetMessage
        {
            public SceneFingerprint.World World;
            public void Write(NetWriter w) => World.Write(w);
            public void Read(NetReader r) => World = SceneFingerprint.World.Read(r);
        }

        internal struct JoinedMessage : INetMessage
        {
            public int Players;
            public void Write(NetWriter w) => w.Put(Players);
            public void Read(NetReader r) => Players = r.GetInt();
        }

        internal struct PlayerJoinedMessage : INetMessage
        {
            public int Id;
            public string Name;

            public void Write(NetWriter w)
            {
                w.Put(Id);
                w.Put(Name);
            }

            public void Read(NetReader r)
            {
                Id = r.GetInt();
                Name = r.GetString();
            }
        }

        internal struct PlayerLeftMessage : INetMessage
        {
            public int Id;
            public void Write(NetWriter w) => w.Put(Id);
            public void Read(NetReader r) => Id = r.GetInt();
        }
    }
}
