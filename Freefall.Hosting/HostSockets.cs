using System.Collections.Concurrent;
using System.Net.WebSockets;
using System.Text;
using System.Threading.Channels;
using Microsoft.AspNetCore.Http;

namespace Freefall.Hosting
{
    /// <summary>
    /// The clients of the host's /ws. The owner broadcasts text (JSON) from any thread; each client has a queue of its own
    /// and a loop that sends it, so a slow page never holds up the tick, it only loses its oldest messages.
    /// </summary>
    public sealed class HostSockets
    {
        /// <summary>How many messages a client may have waiting before the oldest go.</summary>
        public const int QueueLength = 2000;

        private readonly ConcurrentDictionary<int, Client> _clients = new();
        private readonly CancellationTokenSource _closing = new();
        private int _nextId;

        public int Count => _clients.Count;

        /// <summary>
        /// A client connected (on its request's thread, after it joined the broadcasts): the place to send it a backlog.
        /// Broadcasts may reach it first, so whatever is sent should let the page order it (a sequence number).
        /// </summary>
        public event Action<Client>? Opened;

        /// <summary>Queue a message for every client. Any thread; never blocks.</summary>
        public void Broadcast(string text)
        {
            foreach (var client in _clients.Values)
                client.Send(text);
        }

        internal void CloseAll() => _closing.Cancel();

        internal async Task AcceptAsync(HttpContext ctx)
        {
            if (!ctx.WebSockets.IsWebSocketRequest)
            {
                ctx.Response.StatusCode = StatusCodes.Status400BadRequest;
                return;
            }

            using var socket = await ctx.WebSockets.AcceptWebSocketAsync();
            using var stop = CancellationTokenSource.CreateLinkedTokenSource(_closing.Token, ctx.RequestAborted);
            var client = new Client(Interlocked.Increment(ref _nextId), CommandHost.Caller?.ToString());
            _clients[client.Id] = client;
            try
            {
                try { Opened?.Invoke(client); }
                catch (Exception ex) { Debug.LogWarning("CommandServer", $"WebSocket Opened handler: {ex.Message}"); }

                var sending = SendLoop(socket, client, stop.Token);
                var buffer = new byte[1024];
                while (socket.State == WebSocketState.Open && !stop.IsCancellationRequested)
                {
                    // Clients send nothing yet; reading is how a close from the page is noticed
                    var received = await socket.ReceiveAsync(buffer, stop.Token);
                    if (received.MessageType == WebSocketMessageType.Close) break;
                }
                stop.Cancel();
                await sending;
                if (socket.State is WebSocketState.Open or WebSocketState.CloseReceived)
                    await socket.CloseOutputAsync(WebSocketCloseStatus.NormalClosure, null, CancellationToken.None);
            }
            catch (OperationCanceledException) { }
            catch (WebSocketException) { }
            finally
            {
                _clients.TryRemove(client.Id, out _);
                client.Complete();
            }
        }

        private static async Task SendLoop(WebSocket socket, Client client, CancellationToken stop)
        {
            try
            {
                await foreach (var text in client.Queue.Reader.ReadAllAsync(stop))
                    await socket.SendAsync(Encoding.UTF8.GetBytes(text), WebSocketMessageType.Text, true, stop);
            }
            catch (OperationCanceledException) { }
            catch (WebSocketException) { }
        }

        /// <summary>One connected page.</summary>
        public sealed class Client
        {
            public int Id { get; }

            /// <summary>Who connected ("127.0.0.1:53211 ws").</summary>
            public string? Caller { get; }

            internal readonly Channel<string> Queue = Channel.CreateBounded<string>(
                new BoundedChannelOptions(QueueLength) { FullMode = BoundedChannelFullMode.DropOldest, SingleReader = true });

            internal Client(int id, string? caller)
            {
                Id = id;
                Caller = caller;
            }

            /// <summary>Queue a message for this client alone. Any thread; never blocks.</summary>
            public void Send(string text) => Queue.Writer.TryWrite(text);

            internal void Complete() => Queue.Writer.TryComplete();
        }
    }
}
