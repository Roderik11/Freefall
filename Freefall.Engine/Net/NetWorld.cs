using System.Diagnostics;
using Freefall.Base;
using Freefall.Components;
using Freefall.Graphics;

namespace Freefall.Net
{
    /// <summary>
    /// The world's shared numbers, kept in step from the server (SERVER_PLAN.md 4c): the game hour, the sea's wave time and
    /// state, each water's ice. Everything else of the world either is the same bytes on both sides (terrain, placements,
    /// the PCG cache: the world fingerprint checks it) or follows from these (the weather is a function of the game hour).
    ///   • The clock: in the welcome and then every 10 s, and at once when the server's is set, stopped, started or paced
    ///     anew (an admin's /api/server/clock). A client takes the server's hour once its scene is loaded (its WorldClock
    ///     set the scene's own as it loaded), then steers by rate (<see cref="GameClock.RateScale"/>) and jumps only
    ///     forward, never back: a backward jump makes every NPC plan its day again. A set on the server it follows either way.
    ///   • The sea: its wave time with the clock (a client slews towards it, and jumps when more than a second off); its
    ///     state (<see cref="SeaState"/>: the wind that raised it, its heading, the swell) in the welcome and whenever its
    ///     steps change, held on the client over its own weather, since ships float on the server's sea.
    ///   • The ice: each water by <see cref="WaterBody.NetId"/>, all of them to a newcomer and then those that moved by
    ///     <see cref="IceStep"/> since they were sent, at the server's weather updates. A client's water holds the server's.
    /// </summary>
    internal static class NetWorld
    {
        /// <summary>Seconds between clock messages.</summary>
        public const double ClockEvery = 10.0;

        /// <summary>How far a water's ice moves before it is sent again (240 s freeze a water over: about 1.2 s of freezing).</summary>
        public const float IceStep = 0.005f;

        /// <summary>A client behind the server by more game time than this many real seconds jumps forward instead of catching up.</summary>
        private const double JumpAheadSeconds = 60.0;

        /// <summary>A client closes its clock's error over about this many seconds (by rate).</summary>
        private const double SteerSeconds = 10.0;

        /// <summary>Entries in one ice message: one packet, never fragmented.</summary>
        private const int IcePerMessage = 100;

        /// <summary>What the welcome and the clock message carry of the world.</summary>
        internal struct State
        {
            public double Hours;
            public int Jumps;           // the server's GameClock.Jumps: a jump there (an admin set the time) is followed here
            public bool Running;
            public float Rate;          // game seconds per second
            public bool HasWave;
            public double WaveTime;     // a double: as a float, hours in it rounded every tick by milliseconds, and the client snapped back every few seconds
            public SeaValues Sea;

            public void Write(NetWriter w)
            {
                w.Put(Hours);
                w.Put(Jumps);
                w.Put(Running);
                w.Put(Rate);
                w.Put(HasWave);
                w.Put(WaveTime);
                Sea.Write(w);
            }

            public void Read(NetReader r)
            {
                Hours = r.GetDouble();
                Jumps = r.GetInt();
                Running = r.GetBool();
                Rate = r.GetFloat();
                HasWave = r.GetBool();
                WaveTime = r.GetDouble();
                Sea.Read(r);
            }
        }

        internal struct SeaValues : IEquatable<SeaValues>
        {
            public bool Driven;
            public float Wind, Heading, Swell, SwellTurn;

            public void Write(NetWriter w)
            {
                w.Put(Driven);
                w.Put(Wind);
                w.Put(Heading);
                w.Put(Swell);
                w.Put(SwellTurn);
            }

            public void Read(NetReader r)
            {
                Driven = r.GetBool();
                Wind = r.GetFloat();
                Heading = r.GetFloat();
                Swell = r.GetFloat();
                SwellTurn = r.GetFloat();
            }

            public bool Equals(SeaValues o) => Driven == o.Driven && Wind == o.Wind && Heading == o.Heading && Swell == o.Swell && SwellTurn == o.SwellTurn;
            public override bool Equals(object? obj) => obj is SeaValues o && Equals(o);
            public override int GetHashCode() => HashCode.Combine(Driven, Wind, Heading, Swell, SwellTurn);

            public static SeaValues Now()
            {
                SeaState.Read(out bool driven, out float wind, out float heading, out float swell, out float turn);
                return new SeaValues { Driven = driven, Wind = wind, Heading = heading, Swell = swell, SwellTurn = turn };
            }

            public override string ToString() => Driven
                ? $"wind {Wind:0.##} m/s at {Heading * (180f / MathF.PI):0}°, swell {Swell:0.##} turned {SwellTurn * (180f / MathF.PI):0}°"
                : "following the wind";
        }

        private struct ClockMessage : INetMessage
        {
            public int Tick;
            public float TickRate;
            public State World;

            public void Write(NetWriter w)
            {
                w.Put(Tick);
                w.Put(TickRate);
                World.Write(w);
            }

            public void Read(NetReader r)
            {
                Tick = r.GetInt();
                TickRate = r.GetFloat();
                World.Read(r);
            }
        }

        private struct SeaMessage : INetMessage
        {
            public SeaValues Sea;
            public void Write(NetWriter w) => Sea.Write(w);
            public void Read(NetReader r) => Sea.Read(r);
        }

        // An ice message writes from the server's batch and reads into the client's: entries of (water id, ice)
        private struct IceMessage : INetMessage
        {
            public int Start, Count;

            public void Write(NetWriter w)
            {
                w.Put((ushort)Count);
                for (int i = Start; i < Start + Count; i++)
                {
                    w.Put(_iceBatch[i].Id);
                    w.Put(_iceBatch[i].Ice);
                }
            }

            public void Read(NetReader r)
            {
                Count = r.GetUShort();
                _iceReceived.Clear();
                for (int i = 0; i < Count; i++)
                    _iceReceived.Add((r.GetULong(), r.GetFloat()));
            }
        }

        private static readonly List<(ulong Id, float Ice)> _iceBatch = new();
        private static readonly List<(ulong Id, float Ice)> _iceReceived = new();

        public static void Register()
        {
            // The clock is the latest state: one lost is replaced 10 s later
            Net.BindEngine<ClockMessage>(Net.MsgClock, NetChannel.Sequenced, OnClock);
            Net.BindEngine<SeaMessage>(Net.MsgSea, NetChannel.ReliableOrdered, OnSea);
            Net.BindEngine<IceMessage>(Net.MsgIce, NetChannel.ReliableOrdered, OnIce);
        }

        // ── Server ──

        private static long _clockSentAt;
        private static int _clockSentJumps;
        private static bool _clockSentRunning;
        private static float _clockSentRate;
        private static SeaValues _seaSent;
        private static bool _seaSentOnce;
        private static int _iceTick = -1;
        private static readonly Dictionary<ulong, float> _iceSent = new();

        /// <summary>The world as the welcome and the clock message carry it.</summary>
        public static void ReadState(ref State state)
        {
            state.Hours = GameClock.Hours;
            state.Jumps = GameClock.Jumps;
            state.Running = GameClock.Running;
            state.Rate = GameClock.GameSecondsPerSecond;
            var ocean = Ocean();
            state.HasWave = ocean != null;
            state.WaveTime = ocean?.WaveTime ?? 0.0;
            state.Sea = SeaValues.Now();
        }

        private static OceanRenderer? Ocean()
        {
            var all = ComponentCache<OceanRenderer>.All;
            return all.Count > 0 ? all[0] : null;
        }

        /// <summary>
        /// Net.Flush on the server while players are in: the clock every 10 s and at once when it was set, stopped, started
        /// or paced anew; the sea when it changed; the ice when it moved.
        /// </summary>
        public static void ServerTick()
        {
            if (SceneManager.IsLoading) return;
            long now = Stopwatch.GetTimestamp();
            bool clockChanged = GameClock.Jumps != _clockSentJumps || GameClock.Running != _clockSentRunning
                                || GameClock.GameSecondsPerSecond != _clockSentRate;
            bool due = _clockSentAt == 0 || Stopwatch.GetElapsedTime(_clockSentAt, now).TotalSeconds >= ClockEvery;
            if (due || clockChanged)
            {
                // Said only when the change sends it early (with no players in, nothing is sent and the welcome carries it)
                if (!due)
                    Debug.LogAlways($"[Net] The clock was set: day {GameClock.Day}, hour {GameClock.TimeOfDay:0.000}, " +
                                    $"{(GameClock.Running ? $"running at {GameClock.GameSecondsPerSecond:0.#} game s/s" : "stopped")}: sent at once");
                _clockSentAt = now;
                var clock = new ClockMessage { Tick = Engine.TickCount, TickRate = Net.TickRate };
                ReadState(ref clock.World);
                _clockSentJumps = clock.World.Jumps;
                _clockSentRunning = clock.World.Running;
                _clockSentRate = clock.World.Rate;
                Net.SendToAll(clock);
            }

            var sea = SeaValues.Now();
            if (!_seaSentOnce || !sea.Equals(_seaSent))
            {
                if (_seaSentOnce) Debug.LogAlways($"[Net] The sea changed: {sea}");
                _seaSent = sea;
                _seaSentOnce = true;
                Net.SendToAll(new SeaMessage { Sea = sea });
            }

            // The ice steps once per weather update (Weather.UpdatedTick): only then is there anything to look at
            if (_iceTick != Weather.UpdatedTick)
            {
                _iceTick = Weather.UpdatedTick;
                _iceBatch.Clear();
                foreach (var water in ComponentCache<WaterBody>.All)
                {
                    ulong id = water.NetId;
                    float ice = water.RawIce;
                    if (_iceSent.TryGetValue(id, out float sent)
                        && MathF.Abs(ice - sent) < IceStep && !(ice != sent && (ice == 0f || ice == 1f)))
                        continue;
                    _iceSent[id] = ice;
                    _iceBatch.Add((id, ice));
                }
                SendIceBatch(null);
            }
        }

        /// <summary>A player joined: every water's ice as the server has it now. Returns how many waters and how many have ice.</summary>
        public static (int Waters, int Frozen) SendIceTable(NetPlayer player)
        {
            _iceBatch.Clear();
            int frozen = 0;
            foreach (var water in ComponentCache<WaterBody>.All)
            {
                _iceBatch.Add((water.NetId, water.RawIce));
                if (water.RawIce > 0f) frozen++;
            }
            SendIceBatch(player);
            return (_iceBatch.Count, frozen);
        }

        private static void SendIceBatch(NetPlayer? to)
        {
            for (int start = 0; start < _iceBatch.Count; start += IcePerMessage)
            {
                var message = new IceMessage { Start = start, Count = Math.Min(IcePerMessage, _iceBatch.Count - start) };
                if (to != null) Net.Send(to, message);
                else Net.SendToAll(message);
            }
        }

        // ── Client ──

        private static State _server;
        private static long _serverAt;         // when _server was heard (Stopwatch), less half the round trip
        private static bool _known, _steering;
        private static readonly Dictionary<ulong, float> _ice = new();
        private static bool _iceDirty;
        private static int _watersSeen = -1;
        private static int _clockJumps, _waveJumps, _clocksHeard;

        private static void Heard(in State state)
        {
            _server = state;
            // The message left the server half a round trip ago
            double half = (Net.Local?.RoundTripMs ?? 0f) * 0.0005;
            _serverAt = Stopwatch.GetTimestamp() - (long)(half * Stopwatch.Frequency);
            _known = true;
        }

        // The server's game hours and wave time now, by what was last heard
        private static double ServerHoursNow(double since) => _server.Running ? _server.Hours + since * _server.Rate / 3600.0 : _server.Hours;

        /// <summary>The welcome: the server's numbers, kept until the scene is loaded; the sea at once.</summary>
        public static void Welcomed(in State state)
        {
            Heard(state);
            SeaState.HoldFromServer(state.Sea.Driven, state.Sea.Wind, state.Sea.Heading, state.Sea.Swell, state.Sea.SwellTurn);
            Debug.LogAlways($"[Net] The server's sea: {state.Sea}{(state.HasWave ? $", wave time {state.WaveTime:0.0}" : "")}");
        }

        /// <summary>The server's scene is loaded here: its clock is the server's from now on (the one jump at the join).</summary>
        public static void Loaded()
        {
            if (!_known) return;
            double since = Stopwatch.GetElapsedTime(_serverAt).TotalSeconds;
            GameClock.Running = _server.Running;
            GameClock.GameSecondsPerSecond = _server.Rate;
            GameClock.Hours = ServerHoursNow(since);
            GameClock.RateScale = 1.0;
            _steering = true;
            _iceDirty = true;
            Debug.LogAlways($"[Net] The clock set to the server's: day {GameClock.Day}, hour {GameClock.TimeOfDay:0.000}" +
                            $" ({(_server.Running ? $"running at {_server.Rate:0.#} game s/s" : "held")})");
        }

        private static void OnClock(NetPlayer? _, ClockMessage message)
        {
            if (Net.Role != NetRole.Client) return;
            int serverJumps = _server.Jumps;
            Net.HeardTick(message.Tick, message.TickRate);
            Heard(message.World);
            if (!_steering) return;
            GameClock.Running = message.World.Running;
            GameClock.GameSecondsPerSecond = message.World.Rate;

            // The server's clock was set (an admin, a held hour moved): its people start their day over there as well,
            // so here the hour follows it either way. Likewise a held clock simply shows the server's hour
            if (message.World.Jumps != serverJumps || !message.World.Running)
            {
                if (GameClock.Hours != _server.Hours)
                {
                    Debug.LogAlways($"[Net] The server's clock was set: hour {_server.Hours % 24.0:0.000} of day {(int)(_server.Hours / 24.0)}");
                    GameClock.Hours = ServerHoursNow(Stopwatch.GetElapsedTime(_serverAt).TotalSeconds);
                }
                GameClock.RateScale = 1.0;
            }

            // How far off this client was when the server's time arrived: the first few, then once a minute
            if (++_clocksHeard <= 3 || _clocksHeard % 6 == 0)
            {
                var (clock, wave, clockJumps, waveJumps) = Error();
                Debug.LogAlways($"[Net] Clock heard (tick {message.Tick}): off the server's by {clock:+0.000;-0.000} s, running at " +
                                $"{GameClock.RateScale:0.000}; waves off by {wave:+0.000;-0.000} s; {clockJumps} clock and {waveJumps} wave jumps; " +
                                $"game hour {GameClock.TimeOfDay:0.000}, clock jumps counted {GameClock.Jumps}");
            }
        }

        private static void OnSea(NetPlayer? _, SeaMessage message)
        {
            if (Net.Role != NetRole.Client) return;
            _server.Sea = message.Sea;
            SeaState.HoldFromServer(message.Sea.Driven, message.Sea.Wind, message.Sea.Heading, message.Sea.Swell, message.Sea.SwellTurn);
            Debug.LogAlways($"[Net] The server's sea: {message.Sea}");
        }

        private static void OnIce(NetPlayer? _, IceMessage message)
        {
            if (Net.Role != NetRole.Client) return;
            foreach (var (id, ice) in _iceReceived) _ice[id] = ice;
            _iceDirty = true;
            if (_iceMessages++ == 0)
            {
                int frozen = 0, found = 0;
                foreach (var (_, ice) in _iceReceived) if (ice > 0f) frozen++;
                foreach (var water in ComponentCache<WaterBody>.All) if (_ice.ContainsKey(water.NetId)) found++;
                Debug.LogAlways($"[Net] The server's ice: {_iceReceived.Count} waters, {frozen} with ice; {found} of the " +
                                $"{ComponentCache<WaterBody>.All.Count} waters here found by their id");
            }
        }

        private static int _iceMessages;

        /// <summary>Net.Poll on a client, every tick: the clock's rate and the waves steered to the server's, its ice applied.</summary>
        public static void ClientTick()
        {
            if (!_steering || SceneManager.IsLoading) return;
            double since = Stopwatch.GetElapsedTime(_serverAt).TotalSeconds;

            // The clock: the error in real seconds of game time, closed by rate over SteerSeconds; held still while ahead
            // by more than that; a jump forward only when far behind. Never back
            if (_server.Running && _server.Rate > 0f)
            {
                double error = (ServerHoursNow(since) - GameClock.Hours) * 3600.0 / _server.Rate;
                if (error > JumpAheadSeconds)
                {
                    GameClock.Hours = ServerHoursNow(since);
                    GameClock.RateScale = 1.0;
                    _clockJumps++;
                    Debug.LogAlways($"[Net] The clock was {error:0.0} s behind the server's: jumped forward ({_clockJumps} jumps)");
                }
                else
                    GameClock.RateScale = Math.Clamp(1.0 + error / SteerSeconds, 0.0, 2.0);
            }
            else
                GameClock.RateScale = 1.0;

            // The waves: slewed toward the server's, set when more than a second off
            if (_server.HasWave && Ocean() is { } ocean)
            {
                double target = _server.WaveTime + since * ocean.WaveSpeed;
                double error = target - ocean.WaveTime;
                if (Math.Abs(error) > 1.0)
                {
                    ocean.WaveTime = target;
                    _waveJumps++;
                    if (_waveJumps <= 3 || _waveJumps % 100 == 0)
                        Debug.LogAlways($"[Net] The waves set to the server's: {error:+0.00;-0.00} s off ({_waveJumps} times)");
                }
                else
                    ocean.WaveTime += error * Math.Min(1.0, Time.Delta * 0.5);
            }

            // The ice: whenever the server sent some, or waters came (a near cell's copies)
            var waters = ComponentCache<WaterBody>.All;
            if (_iceDirty || waters.Count != _watersSeen)
            {
                _iceDirty = false;
                _watersSeen = waters.Count;
                foreach (var water in waters)
                    if (_ice.TryGetValue(water.NetId, out float ice)) water.SetServerIce(ice);
            }
        }

        /// <summary>The connection is gone: this process's own weather and clock take over again, from where they are.</summary>
        public static void Disconnected()
        {
            _steering = false;
            _known = false;
            GameClock.RateScale = 1.0;
            SeaState.ReleaseServer();
            foreach (var water in ComponentCache<WaterBody>.All) water.ReleaseServerIce();
            _ice.Clear();
        }

        /// <summary>For the log and engine_stats: how far this client's clock and waves are from the server's now.</summary>
        public static (double ClockSeconds, float WaveSeconds, int ClockJumps, int WaveJumps) Error()
        {
            if (!_steering) return default;
            double since = Stopwatch.GetElapsedTime(_serverAt).TotalSeconds;
            double clock = _server.Running && _server.Rate > 0f ? (ServerHoursNow(since) - GameClock.Hours) * 3600.0 / _server.Rate : 0.0;
            float wave = _server.HasWave && Ocean() is { } ocean ? (float)(_server.WaveTime + since * ocean.WaveSpeed - ocean.WaveTime) : 0f;
            return (clock, wave, _clockJumps, _waveJumps);
        }
    }
}
