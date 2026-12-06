using System.ComponentModel;
using System.Globalization;
using System.Text.Json;
using Freefall.Base;
using Freefall.Commands;

namespace Freefall.Server.Admin
{
    // The game time on a server, for its admin: read it, set the hour or the day, stop or start it, pace it. The engine
    // sends a set clock to every player at once (NetWorld.ServerTick) and each client takes the server's hour, back or
    // forward; the weather, the sky and the NPCs' days follow from the hour on both sides. Docs: networking/server_admin.md
    // "The clock".

    [CommandRoute("GET", "/api/server/clock")]
    [Description("The game time: day, hour (0..24), hours since day 0, whether it runs and how fast (game seconds per real second).")]
    public sealed class ClockCommand : Command
    {
        public override CommandResult Execute(CommandContext context) => CommandResult.Json(ServerClock.Now());
    }

    [CommandRoute("POST", "/api/server/clock")]
    [Description("Set the game time: {\"hour\": 21.5 or \"21:30\", \"day\": 12, \"running\": false, \"rate\": 3.6}, any of them. " +
                 "An hour alone sets that hour of today, as the Dev tab's slider does (earlier hours go back); a day moves the " +
                 "calendar (moons and the climate's weather go with it). 'running' false stops the clock at its hour, 'rate' " +
                 "paces it (game seconds per real second: 1 = real time, 60 = an hour a minute). Every player's clock follows at once.")]
    public sealed class SetClockCommand : Command
    {
        public override CommandResult Execute(CommandContext context)
        {
            JsonDocument body;
            try { body = context.ParseBody(); }
            catch (JsonException ex) { return CommandResult.BadRequest($"The body is not JSON: {ex.Message}"); }
            using (body)
            {
                var root = body.RootElement;
                if (root.ValueKind != JsonValueKind.Object) return CommandResult.BadRequest("The body is not a JSON object");

                double? hour = null;
                if (ServerClock.Has(root, "hour", out var h))
                {
                    if (!ServerClock.TryHour(h, out var hv))
                        return CommandResult.BadRequest("'hour' is a number from 0 to under 24 (21.5) or a time of day as text (\"21:30\")");
                    hour = hv;
                }
                int? day = null;
                if (ServerClock.Has(root, "day", out var d))
                {
                    if (d.ValueKind != JsonValueKind.Number || !d.TryGetInt32(out var dv) || dv < 0)
                        return CommandResult.BadRequest("'day' is a whole number, 0 or more");
                    day = dv;
                }
                bool? running = null;
                if (ServerClock.Has(root, "running", out var r))
                {
                    if (r.ValueKind != JsonValueKind.True && r.ValueKind != JsonValueKind.False)
                        return CommandResult.BadRequest("'running' is true or false");
                    running = r.GetBoolean();
                }
                float? rate = null;
                if (ServerClock.Has(root, "rate", out var p))
                {
                    if (p.ValueKind != JsonValueKind.Number || !p.TryGetSingle(out var pv) || !(pv > 0f) || pv > 86400f)
                        return CommandResult.BadRequest("'rate' is game seconds per real second, above 0 and at most 86400");
                    rate = pv;
                }
                if (hour == null && day == null && running == null && rate == null)
                    return CommandResult.BadRequest("Give 'hour', 'day', 'running' or 'rate' (GET /api/server/clock reads it)");

                var before = ServerClock.Now();
                if (rate is { } paced) GameClock.GameSecondsPerSecond = paced;
                if (running is { } runs) GameClock.Running = runs;
                // One set of the hours, so the clock counts one jump whatever was given
                if (hour != null || day != null)
                    GameClock.Hours = (day ?? GameClock.Day) * 24.0 + (hour ?? GameClock.TimeOfDay);

                var after = ServerClock.Now();
                Program.Log($"[Server] The clock set: {ServerClock.Describe(before)} -> {ServerClock.Describe(after)} " +
                            $"(admin: {context.Caller ?? "internal"})");
                ServerState.Publish();
                return CommandResult.Json(new { said = $"The clock is now {ServerClock.Describe(after)}", clock = after });
            }
        }
    }

    /// <summary>The game time as the admin host shows it (the status, GET and POST /api/server/clock).</summary>
    public sealed record ClockStatus(int Day, double Hour, string Time, double Hours, bool Running, double Rate);

    static class ServerClock
    {
        public static ClockStatus Now()
        {
            double hour = GameClock.TimeOfDay;
            return new ClockStatus(GameClock.Day, Math.Round(hour, 4), Clock(hour), Math.Round(GameClock.Hours, 4),
                                   GameClock.Running, Math.Round(GameClock.GameSecondsPerSecond, 3));
        }

        /// <summary>An hour of the day as hh:mm.</summary>
        public static string Clock(double hour)
        {
            int minutes = (int)Math.Floor(hour * 60.0 + 1e-6);
            return $"{minutes / 60 % 24:00}:{minutes % 60:00}";
        }

        public static string Describe(ClockStatus c)
            => $"day {c.Day} {c.Time} ({(c.Running ? $"running at {c.Rate:0.###} game s/s" : "stopped")})";

        /// <summary>A member that is there and not null (MCP sends the arguments it was not given as null).</summary>
        public static bool Has(JsonElement body, string name, out JsonElement value)
            => body.TryGetProperty(name, out value) && value.ValueKind != JsonValueKind.Null;

        /// <summary>An hour as a number (21.5) or as text: "21:30", "21", "21.5".</summary>
        public static bool TryHour(JsonElement value, out double hour)
        {
            hour = double.NaN;
            if (value.ValueKind == JsonValueKind.Number) value.TryGetDouble(out hour);
            else if (value.ValueKind == JsonValueKind.String && value.GetString() is { } text)
            {
                text = text.Trim();
                int colon = text.IndexOf(':');
                if (colon < 0)
                    double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out hour);
                else if (int.TryParse(text[..colon], NumberStyles.None, CultureInfo.InvariantCulture, out int h)
                         && int.TryParse(text[(colon + 1)..], NumberStyles.None, CultureInfo.InvariantCulture, out int m)
                         && m is >= 0 and < 60)
                    hour = h + m / 60.0;
            }
            return hour is >= 0.0 and < 24.0;
        }
    }
}
