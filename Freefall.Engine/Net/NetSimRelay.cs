using System.Collections.Concurrent;
using System.Diagnostics;
using System.Net;
using System.Net.Sockets;

namespace Freefall.Net
{
    /// <summary>
    /// A slow, lossy line for tests (<see cref="Net.Connect"/> with a latency or a loss; the player's --netsim): a UDP relay
    /// in the client's process between the game and the server, which holds every datagram half the latency in each
    /// direction and drops the given share of them, each way. Everything goes through it, LiteNetLib's acks, pings and
    /// resends too, so the round trip the server measures grows by the latency and the reliable channels resend what was
    /// lost. LiteNetLib's own simulation (SimulateLatency, SimulatePacketLoss) is compiled out of its Release package:
    /// set, it did nothing (2026-12-04: a client at "100 ms" measured 1 ms). Test only: it copies every datagram.
    /// </summary>
    internal sealed class NetSimRelay : IDisposable
    {
        private readonly UdpClient _game;      // on loopback: the game's connection is made to it
        private readonly UdpClient _server;    // to the server
        private readonly long _delay;          // Stopwatch ticks each way
        private readonly int _lossPercent;
        private readonly ConcurrentQueue<(long Due, byte[] Data)> _up = new(), _down = new();
        private IPEndPoint? _gameEndPoint;
        private volatile bool _running = true;
        private readonly Thread[] _threads;
        private long _dropped, _passed;

        /// <summary>The loopback port the game connects to instead of the server.</summary>
        public int Port { get; }

        public NetSimRelay(IPEndPoint server, int latencyMs, int lossPercent)
        {
            _delay = (long)(Math.Max(0, latencyMs) * 0.5 * Stopwatch.Frequency / 1000.0);
            _lossPercent = Math.Clamp(lossPercent, 0, 100);
            _game = new UdpClient(new IPEndPoint(IPAddress.Loopback, 0));
            _server = new UdpClient(AddressFamily.InterNetwork);
            _server.Connect(server);
            IgnoreConnectionReset(_game);
            IgnoreConnectionReset(_server);
            Port = ((IPEndPoint)_game.Client.LocalEndPoint!).Port;
            _threads = new[]
            {
                new Thread(() => Receive(_game, _up, fromGame: true)) { IsBackground = true, Name = "Net sim: from the game" },
                new Thread(() => Receive(_server, _down, fromGame: false)) { IsBackground = true, Name = "Net sim: from the server" },
                new Thread(Pump) { IsBackground = true, Name = "Net sim: on the line" },
            };
            foreach (var thread in _threads) thread.Start();
        }

        /// <summary>Datagrams dropped and passed so far.</summary>
        public (long Dropped, long Passed) Counts => (Interlocked.Read(ref _dropped), Interlocked.Read(ref _passed));

        // Windows reports an ICMP "port unreachable" for an earlier send as an error on the next receive: not a reason to stop
        private static void IgnoreConnectionReset(UdpClient client)
        {
            const int SIO_UDP_CONNRESET = -1744830452;
            try { client.Client.IOControl(SIO_UDP_CONNRESET, new byte[] { 0 }, null); }
            catch (Exception) { }
        }

        private void Receive(UdpClient from, ConcurrentQueue<(long, byte[])> queue, bool fromGame)
        {
            var random = new Random();
            while (_running)
            {
                try
                {
                    var any = new IPEndPoint(IPAddress.Any, 0);
                    var data = from.Receive(ref any);
                    if (fromGame) _gameEndPoint = any;
                    if (_lossPercent > 0 && random.Next(100) < _lossPercent)
                    {
                        Interlocked.Increment(ref _dropped);
                        continue;
                    }
                    queue.Enqueue((Stopwatch.GetTimestamp() + _delay, data));
                }
                catch (SocketException) { }
                catch (ObjectDisposedException) { return; }
            }
        }

        // Each direction's delay is the same for every datagram, so each queue is in the order they fall due
        private void Pump()
        {
            while (_running)
            {
                long now = Stopwatch.GetTimestamp();
                try
                {
                    while (_up.TryPeek(out var up) && up.Due <= now && _up.TryDequeue(out up))
                    {
                        _server.Send(up.Data, up.Data.Length);
                        Interlocked.Increment(ref _passed);
                    }
                    while (_down.TryPeek(out var down) && down.Due <= now && _down.TryDequeue(out down))
                    {
                        if (_gameEndPoint is { } game) _game.Send(down.Data, down.Data.Length, game);
                        Interlocked.Increment(ref _passed);
                    }
                }
                catch (SocketException) { }
                catch (ObjectDisposedException) { return; }
                Thread.Sleep(1);
            }
        }

        public void Dispose()
        {
            // What is on the line still arrives (the goodbye that tells the server this client left), for up to half a second
            var until = Stopwatch.GetTimestamp() + Stopwatch.Frequency / 2;
            while ((!_up.IsEmpty || !_down.IsEmpty) && Stopwatch.GetTimestamp() < until) Thread.Sleep(5);
            _running = false;
            _game.Dispose();
            _server.Dispose();
        }
    }
}
