#nullable disable
using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.ComponentModel;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text.RegularExpressions;
using System.Xml.Linq;
using Freefall.Assets;
using Freefall.Base;
using Freefall.Reflection;
using Component = Freefall.Base.Component;

namespace Freefall.Editor.Commands
{
    /// <summary>
    /// GET /api/component/docs?types=A,B — what each member of a component (or asset) type means: its type, enum values,
    /// default, range, header, and the text of its [Description] or its XML doc summary; its buttons. Without types:
    /// the component and asset type names with their first sentence, filtered by ?search=.
    /// So an agent reads what a field does from the code itself, not from notes that drift.
    /// </summary>
    [CommandRoute("GET", "/api/component/docs")]
    public class ComponentDocsCommand : EditorCommand
    {
        public override CommandResult Execute(CommandContext context)
        {
            var qs = CommandHelpers.ParseQueryString(context.Path);
            qs.TryGetValue("types", out var typesArg);
            qs.TryGetValue("search", out var search);

            if (string.IsNullOrWhiteSpace(typesArg))
            {
                var all = Reflector.GetTypes<Component>().Concat(Reflector.GetTypes<Asset>())
                    .Where(t => !t.IsAbstract && t.IsPublic)
                    .Where(t => string.IsNullOrEmpty(search) || t.Name.Contains(search, StringComparison.OrdinalIgnoreCase)
                                || (TypeSummary(t)?.Contains(search, StringComparison.OrdinalIgnoreCase) ?? false))
                    .GroupBy(t => t.Name).Select(g => g.First())
                    .OrderBy(t => t.Name)
                    .Select(t => new
                    {
                        type = t.Name,
                        kind = typeof(Component).IsAssignableFrom(t) ? "component" : "asset",
                        from = Origin(t),
                        summary = FirstSentence(TypeSummary(t)),
                    }).ToArray();
                return CommandResult.Json(new { count = all.Length, types = all, hint = "Pass types=A,B for each member's meaning." });
            }

            var docs = new List<object>();
            foreach (var name in typesArg.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
            {
                var t = CommandHelpers.FindComponentType(name) ?? FindAssetType(name);
                if (t == null) { docs.Add(new { type = name, error = "No component or asset type of that name" }); continue; }
                docs.Add(Describe(t));
            }
            return CommandResult.Json(new { types = docs });
        }

        static Type FindAssetType(string name)
        {
            var t = Reflector.FindTypeBySimpleName(name);
            if (t != null && typeof(Asset).IsAssignableFrom(t)) return t;
            return Reflector.GetTypes<Asset>().FirstOrDefault(a => string.Equals(a.Name, name, StringComparison.OrdinalIgnoreCase));
        }

        static string Origin(Type t) => t.Assembly == typeof(Component).Assembly ? "engine" : t.Assembly.GetName().Name;

        static object Describe(Type t)
        {
            object sample = null;
            try { sample = Activator.CreateInstance(t); } catch { }

            var chain = new List<string>();
            for (var b = t.BaseType; b != null && b != typeof(object) && b != typeof(Component) && b != typeof(Asset); b = b.BaseType)
                chain.Add(b.Name);

            var members = new List<object>();
            foreach (var m in Members(t))
            {
                var mt = m is FieldInfo f ? f.FieldType : ((PropertyInfo)m).PropertyType;
                object def = null;
                if (sample != null)
                {
                    try { def = CommandHelpers.SerializeValue(m is FieldInfo ff ? ff.GetValue(sample) : ((PropertyInfo)m).GetValue(sample)); }
                    catch { }
                }
                var range = m.GetCustomAttribute<ValueRangeAttribute>();
                var under = Nullable.GetUnderlyingType(mt) ?? mt;
                members.Add(new
                {
                    name = m.Name,
                    type = TypeName(mt),
                    values = under.IsEnum ? Enum.GetNames(under).Select(n => EnumValue(under, n)).ToArray() : null,
                    @default = def,
                    range = range != null ? new[] { range.Min, range.Max } : null,
                    header = m.GetCustomAttribute<CategoryAttribute>()?.Category,
                    declaredOn = m.DeclaringType != t ? m.DeclaringType?.Name : null,
                    means = MemberText(m),
                });
            }

            var buttons = t.GetMethods(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance)
                .Where(mi => mi.GetCustomAttribute<ButtonAttribute>() != null && mi.GetParameters().Length == 0)
                .Select(mi => new
                {
                    method = mi.Name,
                    text = mi.GetCustomAttribute<ButtonAttribute>()!.Text,
                    means = mi.GetCustomAttribute<DescriptionAttribute>()?.Description is { } d ? Clean(d) : XmlDocs.Summary(mi),
                }).ToArray();

            return new
            {
                type = t.Name,
                kind = typeof(Component).IsAssignableFrom(t) ? "component" : "asset",
                from = Origin(t),
                bases = chain,
                summary = TypeSummary(t),
                members,
                buttons,
            };
        }

        /// <summary>What an author sets: public fields and settable properties, not hidden from the inspector, not the
        /// base Component's bookkeeping.</summary>
        static IEnumerable<MemberInfo> Members(Type t)
        {
            var skip = new HashSet<string> { "Id", "UID", "Entity", "Transform", "IsDestroyed", "IsAwake" };
            var list = new List<MemberInfo>();
            foreach (var f in t.GetFields(BindingFlags.Public | BindingFlags.Instance))
                if (!f.IsInitOnly && Visible(f) && !skip.Contains(f.Name)) list.Add(f);
            foreach (var p in t.GetProperties(BindingFlags.Public | BindingFlags.Instance))
                if (p.CanWrite && p.SetMethod?.IsPublic == true && p.GetIndexParameters().Length == 0 && Visible(p) && !skip.Contains(p.Name))
                    list.Add(p);
            // base members first, in declaration order as reflection gives them
            return list.OrderBy(m => Depth(m.DeclaringType!, t)).ThenBy(m => m.MetadataToken);
        }

        static int Depth(Type declaring, Type t)
        {
            int d = 0;
            for (var b = t; b != null && b != declaring; b = b.BaseType) d++;
            return -d;
        }

        static bool Visible(MemberInfo m) =>
            m.GetCustomAttribute<BrowsableAttribute>()?.Browsable != false
            && m.GetCustomAttributes().All(a => a.GetType().Name is not ("DontSerializeAttribute" or "HideInInspectorAttribute"));

        static string MemberText(MemberInfo m) =>
            m.GetCustomAttribute<DescriptionAttribute>()?.Description is { Length: > 0 } d ? Clean(d) : XmlDocs.Summary(m);

        static string TypeSummary(Type t) =>
            t.GetCustomAttribute<DescriptionAttribute>()?.Description is { Length: > 0 } d ? Clean(d) : XmlDocs.Summary(t);

        static string EnumValue(Type e, string n)
        {
            var fi = e.GetField(n);
            var text = fi == null ? null : MemberText(fi);
            return string.IsNullOrEmpty(text) ? n : $"{n}: {text}";
        }

        static string TypeName(Type t)
        {
            if (Nullable.GetUnderlyingType(t) is { } u) return TypeName(u) + "?";
            if (!t.IsGenericType) return t.Name;
            return t.Name[..t.Name.IndexOf('`')] + "<" + string.Join(", ", t.GetGenericArguments().Select(TypeName)) + ">";
        }

        static string FirstSentence(string s)
        {
            if (string.IsNullOrEmpty(s)) return null;
            int i = s.IndexOf(". ", StringComparison.Ordinal);
            return i > 0 ? s[..(i + 1)] : s;
        }

        static string Clean(string s) => Regex.Replace(s, @"\s+", " ").Trim();
    }

    /// <summary>
    /// The XML doc summaries of an assembly, read from the .xml file the compiler wrote beside it
    /// (GenerateDocumentationFile), or null when there is none (the project's scripts: they use [Description]).
    /// </summary>
    static class XmlDocs
    {
        static readonly ConcurrentDictionary<Assembly, Dictionary<string, string>> s_byAssembly = new();

        public static string Summary(MemberInfo m)
        {
            var type = m as Type ?? m.DeclaringType;
            if (type == null) return null;
            var docs = s_byAssembly.GetOrAdd(type.Assembly, Load);
            if (docs == null) return null;
            string key = m switch
            {
                Type t => "T:" + Full(t),
                FieldInfo f => "F:" + Full(f.DeclaringType) + "." + f.Name,
                PropertyInfo p => "P:" + Full(p.DeclaringType) + "." + p.Name,
                MethodInfo mi => "M:" + Full(mi.DeclaringType) + "." + mi.Name,
                _ => null,
            };
            return key != null && docs.TryGetValue(key, out var s) ? s : null;
        }

        static string Full(Type t) => (t.FullName ?? t.Name).Replace('+', '.');

        static Dictionary<string, string> Load(Assembly a)
        {
            try
            {
                if (string.IsNullOrEmpty(a.Location)) return null;
                var path = Path.ChangeExtension(a.Location, ".xml");
                if (!File.Exists(path)) return null;
                var map = new Dictionary<string, string>();
                foreach (var member in XDocument.Load(path).Descendants("member"))
                {
                    var name = (string)member.Attribute("name");
                    var summary = member.Element("summary");
                    if (name == null || summary == null) continue;
                    map[name] = Text(summary);
                }
                return map;
            }
            catch { return null; }
        }

        /// <summary>A summary as plain text: a cref as its last name, code as it is, whitespace folded.</summary>
        static string Text(XElement e)
        {
            var sb = new System.Text.StringBuilder();
            foreach (var n in e.Nodes())
            {
                if (n is XText tx) sb.Append(tx.Value);
                else if (n is XElement x)
                {
                    var cref = (string)x.Attribute("cref") ?? (string)x.Attribute("langword") ?? (string)x.Attribute("name");
                    if (x.Name.LocalName is "see" or "seealso" or "paramref" or "typeparamref" && cref != null && !x.Nodes().Any())
                        sb.Append(cref.Contains(':') ? cref[(cref.IndexOf(':') + 1)..].Split('(')[0].Split('.').Last() : cref);
                    else sb.Append(Text(x));
                }
            }
            return Regex.Replace(sb.ToString(), @"\s+", " ").Trim();
        }
    }
}
