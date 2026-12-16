using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text;
using System.Text.Json;

namespace Freefall
{
    /// <summary>
    /// An <see cref="EngineSettings"/> property that is not the project's: a debug switch or override, or a choice of
    /// whoever sits at the machine (the window's sync, the upscaler, the quality a game's options set). The editor keeps
    /// it in its own preferences; a build never gets it and starts from the code's default. Every setting without this
    /// is the project's (<see cref="ProjectSettings"/>): what the editor shows is what a build ships.
    /// </summary>
    [AttributeUsage(AttributeTargets.Property)]
    public sealed class LocalSettingAttribute : Attribute { }

    /// <summary>
    /// The engine settings a project owns: every <see cref="EngineSettings"/> property without
    /// <see cref="LocalSettingAttribute"/>, kept in ProjectSettings.json in the project's root. The editor reads the
    /// file when it opens the project and writes it when a setting changes; Publish puts the values into the build's
    /// manifest (PackManifest.EngineSettings) and <see cref="Engine.OpenGame"/> applies them, in a game and on a
    /// server alike, before the player's options. Until 2026-12-16 the editor kept all settings in its own preferences
    /// and a build ran on the code's defaults, so a look tuned in the editor never shipped.
    /// </summary>
    public static class ProjectSettings
    {
        public const string FileName = "ProjectSettings.json";
        private const string Section = "EngineSettings";

        /// <summary>
        /// The settings as the project has them, local ones at the code's defaults: what a game starts from before the
        /// player's options, and what those count from (a quality level's top, brightness 0). A copy: changing it
        /// changes nothing. The code's defaults while no project or game is open.
        /// </summary>
        public static EngineSettings Base { get; private set; } = new();

        /// <summary>The project's values as last read or written (name, invariant text); null before a project or game is open.</summary>
        public static IReadOnlyDictionary<string, string> Saved => _saved;
        private static Dictionary<string, string> _saved;

        /// <summary>Whether the editor has opened a project's settings in this run.</summary>
        public static bool Opened { get; private set; }

        /// <summary>
        /// Whether code holds <see cref="Engine.Settings"/> changed for its own work (EngineSettings.Borrow, until its
        /// Restore): they are not the user's then, and nothing stores them.
        /// </summary>
        public static bool Held => Engine.Settings.Borrowed;

        private static bool Kept(PropertyInfo p) =>
            p.CanRead && p.CanWrite &&
            (p.PropertyType == typeof(bool) || p.PropertyType == typeof(int) || p.PropertyType == typeof(float) || p.PropertyType.IsEnum);

        /// <summary>Whether a setting stays with the machine (<see cref="LocalSettingAttribute"/>).</summary>
        public static bool IsLocal(PropertyInfo property) => property.IsDefined(typeof(LocalSettingAttribute), false);

        /// <summary>The settings that are stored, in the order they are declared: the project's, or the local ones.</summary>
        public static IEnumerable<PropertyInfo> Properties(bool local) =>
            typeof(EngineSettings).GetProperties(BindingFlags.Public | BindingFlags.Instance)
                .Where(p => Kept(p) && IsLocal(p) == local);

        private static string Text(object value) => Convert.ToString(value, CultureInfo.InvariantCulture);

        /// <summary>The project's settings of <paramref name="settings"/> as name and invariant text.</summary>
        public static Dictionary<string, string> Capture(EngineSettings settings)
        {
            var values = new Dictionary<string, string>();
            foreach (var p in Properties(local: false))
                values[p.Name] = Text(p.GetValue(settings));
            return values;
        }

        /// <summary>
        /// Sets the project's settings that <paramref name="values"/> names; a local setting or a name the engine no
        /// longer has is left alone, a value it cannot read keeps what is there. Main thread when
        /// <paramref name="settings"/> is <see cref="Engine.Settings"/> (some remake render targets).
        /// </summary>
        public static void Apply(EngineSettings settings, IReadOnlyDictionary<string, string> values)
        {
            if (values == null) return;
            foreach (var p in Properties(local: false))
            {
                if (!values.TryGetValue(p.Name, out var text)) continue;
                try
                {
                    object value = p.PropertyType.IsEnum
                        ? Enum.Parse(p.PropertyType, text, ignoreCase: true)
                        : Convert.ChangeType(text, p.PropertyType, CultureInfo.InvariantCulture);
                    p.SetValue(settings, value);
                }
                catch (Exception e)
                {
                    Debug.LogWarning("ProjectSettings", $"{p.Name}: cannot read '{text}' ({e.GetBaseException().Message}); kept {Text(p.GetValue(settings))}");
                }
            }
        }

        /// <summary>The settings that differ from the code's defaults, as "Name: value (default d)" lines: for a publish report.</summary>
        public static List<string> DifferFromDefaults(IReadOnlyDictionary<string, string> values)
        {
            var lines = new List<string>();
            if (values == null) return lines;
            var defaults = Capture(new EngineSettings());
            foreach (var p in Properties(local: false))
                if (values.TryGetValue(p.Name, out var text) && defaults.TryGetValue(p.Name, out var d) && !Same(p, text, d))
                    lines.Add($"{p.Name}: {text} (engine default {d})");
            return lines;
        }

        // "True" and "true", "0.5" and "0.50" are the same value
        private static bool Same(PropertyInfo p, string a, string b)
        {
            if (string.Equals(a, b, StringComparison.OrdinalIgnoreCase)) return true;
            if (p.PropertyType == typeof(float) &&
                float.TryParse(a, NumberStyles.Float, CultureInfo.InvariantCulture, out var x) &&
                float.TryParse(b, NumberStyles.Float, CultureInfo.InvariantCulture, out var y))
                return x == y;
            return false;
        }

        private static bool Same(IReadOnlyDictionary<string, string> a, IReadOnlyDictionary<string, string> b)
        {
            if (a == null || b == null || a.Count != b.Count) return false;
            foreach (var p in Properties(local: false))
            {
                bool hasA = a.TryGetValue(p.Name, out var x), hasB = b.TryGetValue(p.Name, out var y);
                if (hasA != hasB || (hasA && !Same(p, x, y))) return false;
            }
            return true;
        }

        private static void SetBase(IReadOnlyDictionary<string, string> values)
        {
            var settings = new EngineSettings();
            Apply(settings, values);
            Base = settings;
        }

        // ── The file ──

        private static string PathIn(string projectRoot) => Path.Combine(projectRoot, FileName);

        /// <summary>The values in a project's file, or null when it has none (or one that cannot be read, which is logged).</summary>
        public static Dictionary<string, string> Read(string projectRoot)
        {
            string path = PathIn(projectRoot);
            if (!File.Exists(path)) return null;
            try
            {
                using var doc = JsonDocument.Parse(File.ReadAllText(path));
                if (!doc.RootElement.TryGetProperty(Section, out var section) || section.ValueKind != JsonValueKind.Object)
                    return new Dictionary<string, string>();
                var values = new Dictionary<string, string>();
                foreach (var entry in section.EnumerateObject())
                    values[entry.Name] = entry.Value.ValueKind switch
                    {
                        JsonValueKind.String => entry.Value.GetString(),
                        JsonValueKind.True => bool.TrueString,
                        JsonValueKind.False => bool.FalseString,
                        _ => entry.Value.GetRawText(),
                    };
                return values;
            }
            catch (Exception e)
            {
                Debug.LogError("ProjectSettings", $"{path} cannot be read ({e.Message}): the engine's settings stay as they are");
                return null;
            }
        }

        // Typed values in declaration order, so a change shows as one line in a diff
        private static void Write(string projectRoot, EngineSettings settings)
        {
            using var stream = new MemoryStream();
            using (var json = new Utf8JsonWriter(stream, new JsonWriterOptions { Indented = true }))
            {
                json.WriteStartObject();
                json.WriteStartObject(Section);
                foreach (var p in Properties(local: false))
                {
                    object value = p.GetValue(settings);
                    switch (value)
                    {
                        case bool b: json.WriteBoolean(p.Name, b); break;
                        case int i: json.WriteNumber(p.Name, i); break;
                        case float f: json.WriteNumber(p.Name, f); break;
                        default: json.WriteString(p.Name, value.ToString()); break;
                    }
                }
                json.WriteEndObject();
                json.WriteEndObject();
            }
            File.WriteAllText(PathIn(projectRoot), Encoding.UTF8.GetString(stream.ToArray()) + Environment.NewLine);
        }

        // ── The editor ──

        /// <summary>
        /// The editor, once <see cref="Engine.OpenProject"/> is through, on the main thread: the project's file applied
        /// to <see cref="Engine.Settings"/>. A project without one gets it written from the settings as they are (the
        /// editor's own, as it kept them before projects had the file). Returns false when the file was made here.
        /// </summary>
        public static bool OpenInEditor()
        {
            string root = Engine.Project?.RootDirectory;
            if (root == null) return true;

            var values = Read(root);
            bool had = values != null;
            if (had) Apply(Engine.Settings, values);
            else
            {
                try
                {
                    Write(root, Engine.Settings);
                    Debug.LogAlways($"[ProjectSettings] {FileName} written from this editor's settings: the project had none");
                }
                catch (Exception e) { Debug.LogError("ProjectSettings", $"{PathIn(root)} cannot be written: {e.Message}"); }
                values = Capture(Engine.Settings);
            }

            _saved = values;
            SetBase(values);
            Opened = true;
            return had;
        }

        /// <summary>
        /// The editor, after a setting changed: the project's file written again when a project setting differs from
        /// what it holds. Not while code holds the settings changed for its own work (EngineSettings.Borrow: a game
        /// played in the editor, whose options change them until Stop puts them back; a map bake). Main thread. True
        /// when the file was written.
        /// </summary>
        public static bool Save()
        {
            string root = Engine.Project?.RootDirectory;
            if (root == null || !Opened || !Engine.IsEditor || Engine.Settings.Borrowed) return false;

            var values = Capture(Engine.Settings);
            if (Same(values, _saved)) return false;
            try { Write(root, Engine.Settings); }
            catch (Exception e)
            {
                Debug.LogError("ProjectSettings", $"{PathIn(root)} cannot be written: {e.Message}");
                return false;
            }
            _saved = values;
            SetBase(values);
            return true;
        }

        // ── A build ──

        /// <summary>A published game or server at <see cref="Engine.OpenGame"/>: the manifest's values applied; a build from before they were written (null) runs on the code's defaults.</summary>
        internal static void OpenGame(Dictionary<string, string> values)
        {
            Apply(Engine.Settings, values);
            _saved = values;
            SetBase(values);
            if (values != null)
            {
                var differ = DifferFromDefaults(values);
                Debug.LogAlways($"[ProjectSettings] {values.Count} project settings from the build, {differ.Count} unlike the engine's defaults" +
                                (differ.Count > 0 ? ": " + string.Join("; ", differ) : ""));
            }
            else
                Debug.LogAlways("[ProjectSettings] This build carries no project settings: the engine's defaults");
        }
    }
}
