using System.Collections;
using System.Text;
using Freefall.Assets;
using Freefall.Reflection;

namespace Freefall.Editor.Publishing
{
    /// <summary>
    /// Which GUIDs a YAML artifact (scene, prefab, .asset) names only under members marked [NotInBuild], so the scan
    /// leaves them out (DependencyScanner). A walk over its lines keeps a stack of where each line sits: the type a
    /// mapping opens ("HeightStamp:" a document's component at the left margin, "- RiverRecipe:" a list's item, a
    /// member's own type for a nested object or a list's elements) and the member a value sits under ("Heightmap: guid",
    /// "Brushes:" with its "- guid" items below). A member is marked when the Reflector's mapping of the type around it
    /// says so, and everything under a marked member is marked too. A GUID the artifact also names anywhere else is not
    /// returned: it is followed as before. A type or member the walk does not know counts as not marked, so the scan
    /// packs too much rather than too little.
    /// </summary>
    sealed class NotInBuildMembers
    {
        readonly Dictionary<string, Type?> _types = new(StringComparer.Ordinal);
        readonly Dictionary<(Type, string), (bool Marked, Type? Inner)> _members = new();

        readonly record struct Frame(int Column, Type? Type, bool Marked);

        /// <summary>The GUIDs (lower case) these bytes name only under marked members.</summary>
        public HashSet<string> Under(byte[] bytes)
        {
            var under = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            var elsewhere = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            var stack = new List<Frame>();
            var text = Encoding.UTF8.GetString(bytes);

            int pos = 0;
            while (pos < text.Length)
            {
                int end = text.IndexOf('\n', pos);
                if (end < 0) end = text.Length;
                var line = text.AsSpan(pos, end - pos).TrimEnd('\r');
                pos = end + 1;

                int column = 0;
                while (column < line.Length && line[column] == ' ') column++;
                var rest = line[column..];
                if (rest.IsEmpty) continue;
                if (rest.StartsWith("---")) { stack.Clear(); continue; }   // a document of its own

                // A list's item: its content stands two columns in
                bool item = rest[0] == '-' && (rest.Length == 1 || rest[1] == ' ');
                if (item)
                {
                    column += 2;
                    rest = rest.Length > 2 ? rest[2..] : ReadOnlySpan<char>.Empty;
                }

                // Whatever opened at this column or deeper is closed
                while (stack.Count > 0 && stack[^1].Column >= column) stack.RemoveAt(stack.Count - 1);
                bool outerMarked = stack.Count > 0 && stack[^1].Marked;

                bool marked = outerMarked;
                int colon = KeyEnd(rest);
                if (colon > 0)
                {
                    var key = rest[..colon].Trim().ToString();
                    bool opens = rest[(colon + 1)..].Trim().IsEmpty;
                    // "HeightStamp:" at the margin, "- RiverRecipe:" as an item: a type's mapping
                    var type = opens && (column == 0 || item) ? TypeOf(key) : null;
                    if (type != null)
                        stack.Add(new Frame(column, type, outerMarked));
                    else
                    {
                        var owner = Owner(stack);
                        var (isMarked, inner) = owner != null ? Member(owner, key) : (false, null);
                        marked = outerMarked || isMarked;
                        stack.Add(new Frame(column, opens ? inner : null, marked));
                    }
                }

                foreach (var token in Tokens(line))
                    (marked ? under : elsewhere).Add(token);
            }

            under.ExceptWith(elsewhere);
            return under;
        }

        // The type the innermost mapping belongs to
        static Type? Owner(List<Frame> stack)
        {
            for (int i = stack.Count - 1; i >= 0; i--)
                if (stack[i].Type != null) return stack[i].Type;
            return null;
        }

        // Whether a type's member is marked, and the type a mapping under it belongs to (a nested object's, a list's elements')
        (bool, Type?) Member(Type owner, string key)
        {
            if (_members.TryGetValue((owner, key), out var known)) return known;
            (bool, Type?) result = (false, null);
            if (Reflector.GetMapping(owner).TryGetValue(key, out var field))
            {
                var t = field.Type;
                Type? inner = null;
                if (typeof(IList).IsAssignableFrom(t))
                    inner = t.IsArray ? t.GetElementType() : t.IsGenericType ? t.GetGenericArguments()[0] : null;
                else if (t.IsClass && t != typeof(string))
                    inner = t;
                if (inner != null && (typeof(Asset).IsAssignableFrom(inner) || inner == typeof(string) || inner.IsPrimitive))
                    inner = null;
                result = (field.NotInBuild, inner);
            }
            _members[(owner, key)] = result;
            return result;
        }

        // A key that names a type ("HeightStamp", "Freefall.Assets.DecoratorVariant"), or null
        Type? TypeOf(string key)
        {
            if (_types.TryGetValue(key, out var known)) return known;
            Type? type = null;
            if (key.Length > 0 && char.IsUpper(key[0]) && key.All(c => char.IsLetterOrDigit(c) || c is '.' or '_' or '+' or '`'))
                type = Reflector.GetType(key)
                    ?? (key.Contains('.') ? Reflector.GetType("Freefall." + key) : Reflector.FindTypeBySimpleName(key));
            _types[key] = type;
            return type;
        }

        // Where a line's key ends: the first ':' followed by a space or the line's end, outside quotes and brackets
        static int KeyEnd(ReadOnlySpan<char> rest)
        {
            if (rest.IsEmpty || rest[0] is '"' or '\'' or '[' or '{') return -1;
            for (int i = 0; i < rest.Length; i++)
            {
                char c = rest[i];
                if (c is '"' or '\'' or '[' or '{') return -1;
                if (c == ':' && (i + 1 == rest.Length || rest[i + 1] == ' ')) return i;
            }
            return -1;
        }

        // Every run of exactly 32 hex digits in a line
        static IEnumerable<string> Tokens(ReadOnlySpan<char> line)
        {
            List<string>? found = null;
            int start = -1;
            for (int i = 0; i <= line.Length; i++)
            {
                bool hex = i < line.Length && Uri.IsHexDigit(line[i]);
                if (hex)
                {
                    if (start < 0) start = i;
                    continue;
                }
                if (start >= 0 && i - start == 32)
                    (found ??= new List<string>()).Add(line.Slice(start, 32).ToString().ToLowerInvariant());
                start = -1;
            }
            return found ?? (IEnumerable<string>)Array.Empty<string>();
        }
    }
}
