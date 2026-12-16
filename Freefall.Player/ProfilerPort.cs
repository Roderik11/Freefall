using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using Freefall.Components;

namespace Freefall.Player
{
    /// <summary>
    /// <c>--profiler [port]</c>: the game's own profiler on localhost, so a build is measured as the editor and the server
    /// are (port 21735 by default). <c>GET /api/debug/profiler?frames=&amp;minMs=&amp;slowest=&amp;frame=</c> answers with
    /// <see cref="ProfilerReport"/>, the format of the editor's and the server's route of that name; <c>GET /api/debug/camera</c>
    /// with the main camera's place and facing and the window's size, to keep with a reading. Loopback only, one request a
    /// connection, answered on a thread of its own: the profiler's history is read off the main thread, as the editor's REST
    /// reads it. Nothing listens unless the switch is given.
    /// </summary>
    static class ProfilerPort
    {
        public const int DefaultPort = 21735;

        static TcpListener? listener;
        static Func<(int Width, int Height)> windowSize = () => (0, 0);

        static readonly JsonSerializerOptions json = new()
        {
            NumberHandling = JsonNumberHandling.AllowNamedFloatingPointLiterals,
        };

        /// <summary>Listens on 127.0.0.1:<paramref name="port"/>; false (and why in <paramref name="error"/>) when the port is taken.</summary>
        public static bool Start(int port, Func<(int Width, int Height)> size, out string? error)
        {
            windowSize = size;
            try
            {
                listener = new TcpListener(IPAddress.Loopback, port);
                listener.Start();
            }
            catch (SocketException ex)
            {
                listener = null;
                error = ex.Message;
                return false;
            }
            new Thread(Serve) { IsBackground = true, Name = "Profiler port" }.Start();
            error = null;
            return true;
        }

        static void Serve()
        {
            while (true)
            {
                TcpClient client;
                try { client = listener!.AcceptTcpClient(); }
                catch (Exception) { return; }   // stopped with the process
                try
                {
                    using (client) Answer(client);
                }
                catch (Exception) { }   // the asker went away mid-answer: nothing to tell
            }
        }

        static void Answer(TcpClient client)
        {
            client.ReceiveTimeout = 5000;
            using var stream = client.GetStream();
            using var reader = new StreamReader(stream, Encoding.ASCII, false, 1024, leaveOpen: true);
            var request = reader.ReadLine() ?? "";
            while (!string.IsNullOrEmpty(reader.ReadLine())) { }   // the headers: nothing in them is needed

            var parts = request.Split(' ');
            var target = parts.Length > 1 ? parts[1] : "/";
            int q = target.IndexOf('?');
            var path = q >= 0 ? target[..q] : target;
            var query = Query(q >= 0 ? target[(q + 1)..] : "");

            object? body = path switch
            {
                "/api/debug/profiler" => ProfilerReport.Build(query),
                "/api/debug/camera" => CameraNow(),
                _ => null,
            };
            int status = body == null ? 404 : 200;
            var bytes = JsonSerializer.SerializeToUtf8Bytes(body ?? new { error = $"no route {path}" }, json);
            var head = Encoding.ASCII.GetBytes(
                $"HTTP/1.1 {status} {(status == 200 ? "OK" : "Not Found")}\r\nContent-Type: application/json\r\n" +
                $"Content-Length: {bytes.Length}\r\nConnection: close\r\n\r\n");
            stream.Write(head);
            stream.Write(bytes);
        }

        static object CameraNow()
        {
            var camera = Camera.Main;
            var (width, height) = windowSize();
            if (camera == null) return new { camera = (object?)null, width, height };
            var p = camera.Position;
            var f = camera.Forward;
            return new
            {
                position = new { x = Math.Round(p.X, 2), y = Math.Round(p.Y, 2), z = Math.Round(p.Z, 2) },
                forward = new { x = Math.Round(f.X, 3), y = Math.Round(f.Y, 3), z = Math.Round(f.Z, 3) },
                width,
                height,
            };
        }

        static Dictionary<string, string> Query(string text)
        {
            var result = new Dictionary<string, string>();
            foreach (var pair in text.Split('&', StringSplitOptions.RemoveEmptyEntries))
            {
                int eq = pair.IndexOf('=');
                if (eq < 0) result[Uri.UnescapeDataString(pair)] = "";
                else result[Uri.UnescapeDataString(pair[..eq])] = Uri.UnescapeDataString(pair[(eq + 1)..]);
            }
            return result;
        }
    }
}
