using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Freefall.Base;

namespace Freefall.Editor
{
    /// <summary>
    /// Which script types a hot reload changed (<see cref="ScriptReload"/>), from the source alone: each top-level type's
    /// tokens (comments and layout aside) are hashed and compared with the build before, and the identifiers each one
    /// uses are kept. A type is changed when its own source is, or when it uses a changed type that is not a component
    /// (its name, or a member of a changed static class: extension methods), and so on round. A changed component does
    /// not change those that use it: it rebuilds itself and tells them through its own messages, so editing a street
    /// does not re-dress the world's rock (the rock dresser names every built kind it keeps off). Over-reaching is safe
    /// (a type rebuilt for nothing); a use it misses (reflection, a type known only through an interface) leaves output
    /// built by old code until that thing is built again. <see cref="ScriptReload.Everything"/> switches it off.
    /// </summary>
    internal static class ScriptChanges
    {
        internal sealed class TypeFacts
        {
            public string Hash = "";
            public readonly HashSet<string> Uses = new(StringComparer.Ordinal);
            public readonly HashSet<string> Offers = new(StringComparer.Ordinal);
        }

        private static Dictionary<string, TypeFacts>? s_last;

        /// <summary>The last comparison in words, for the reload's log line.</summary>
        internal static string Summary { get; private set; } = "";

        /// <summary>Every top-level type of the build by full name (namespace, name, `arity), partial parts together.
        /// Thread-agnostic: runs on the compile worker.</summary>
        internal static Dictionary<string, TypeFacts> FactsOf(IEnumerable<SyntaxTree> trees)
        {
            var facts = new Dictionary<string, TypeFacts>(StringComparer.Ordinal);
            var text = new Dictionary<string, StringBuilder>(StringComparer.Ordinal);
            foreach (var tree in trees.OrderBy(t => t.FilePath, StringComparer.Ordinal))
            {
                var root = tree.GetRoot();
                foreach (var node in root.DescendantNodes(n => n is CompilationUnitSyntax || n is BaseNamespaceDeclarationSyntax))
                {
                    SyntaxToken id;
                    int arity = 0;
                    switch (node)
                    {
                        case TypeDeclarationSyntax t: id = t.Identifier; arity = t.TypeParameterList?.Parameters.Count ?? 0; break;
                        case EnumDeclarationSyntax e: id = e.Identifier; break;
                        case DelegateDeclarationSyntax d: id = d.Identifier; arity = d.TypeParameterList?.Parameters.Count ?? 0; break;
                        default: continue;
                    }
                    string key = NamespaceOf(node) + id.Text + (arity > 0 ? "`" + arity : "");
                    if (!facts.TryGetValue(key, out var f))
                    {
                        facts[key] = f = new TypeFacts();
                        text[key] = new StringBuilder();
                    }
                    f.Offers.Add(id.Text);
                    if (node is ClassDeclarationSyntax c && c.Modifiers.Any(m => m.IsKind(SyntaxKind.StaticKeyword)))
                        foreach (var member in c.Members)
                            foreach (var name in MemberNames(member)) f.Offers.Add(name);
                    var sb = text[key];
                    foreach (var token in node.DescendantTokens())
                    {
                        sb.Append(token.Text).Append(' ');
                        if (token.IsKind(SyntaxKind.IdentifierToken)) f.Uses.Add(token.Text);
                    }
                }
            }
            using var sha = SHA1.Create();
            foreach (var (key, sb) in text)
                facts[key].Hash = Convert.ToHexString(sha.ComputeHash(Encoding.UTF8.GetBytes(sb.ToString())));
            return facts;
        }

        private static string NamespaceOf(SyntaxNode node)
        {
            var parts = new List<string>();
            for (var n = node.Parent; n != null; n = n.Parent)
                if (n is BaseNamespaceDeclarationSyntax ns) parts.Insert(0, ns.Name.ToString());
            return parts.Count == 0 ? "" : string.Join(".", parts) + ".";
        }

        private static IEnumerable<string> MemberNames(MemberDeclarationSyntax member)
        {
            switch (member)
            {
                case MethodDeclarationSyntax m: yield return m.Identifier.Text; break;
                case PropertyDeclarationSyntax p: yield return p.Identifier.Text; break;
                case FieldDeclarationSyntax f: foreach (var v in f.Declaration.Variables) yield return v.Identifier.Text; break;
                case EventFieldDeclarationSyntax e: foreach (var v in e.Declaration.Variables) yield return v.Identifier.Text; break;
                case BaseTypeDeclarationSyntax t: yield return t.Identifier.Text; break;
            }
        }

        /// <summary>The changed types of a new build against the last one committed; null = everything (no comparison:
        /// the first build). <paramref name="oldAssemblies"/> (still loaded) tell which types are components.</summary>
        internal static HashSet<string>? Compare(Dictionary<string, TypeFacts>? now, ICollection<Assembly> oldAssemblies)
        {
            if (now == null || s_last == null)
            {
                Summary = "everything (no build to compare with)";
                return null;
            }
            var last = s_last;
            var own = now.Where(kv => !last.TryGetValue(kv.Key, out var o) || o.Hash != kv.Value.Hash).Select(kv => kv.Key).ToList();
            var gone = last.Keys.Where(k => !now.ContainsKey(k)).ToList();

            bool IsComponent(string key)
            {
                foreach (var a in oldAssemblies)
                    if (a.GetType(key, false) is { } t) return typeof(Component).IsAssignableFrom(t);
                return false;
            }

            var changed = new HashSet<string>(own, StringComparer.Ordinal);
            var offered = new HashSet<string>(StringComparer.Ordinal);
            void Offer(string key, TypeFacts f)
            {
                if (!IsComponent(key)) offered.UnionWith(f.Offers);
            }
            foreach (var k in own) Offer(k, now[k]);
            foreach (var k in gone) Offer(k, last[k]);
            var via = new List<string>();
            for (bool grew = offered.Count > 0; grew;)
            {
                grew = false;
                foreach (var (k, f) in now)
                {
                    if (changed.Contains(k) || !f.Uses.Overlaps(offered)) continue;
                    changed.Add(k);
                    via.Add(k);
                    Offer(k, f);
                    grew = true;
                }
            }
            Summary = (own.Count == 0 ? "nothing" : Short(own))
                      + (gone.Count > 0 ? $"; gone: {Short(gone)}" : "")
                      + (via.Count > 0 ? $"; and {via.Count} that use them: {Short(via)}" : "");
            return changed;
        }

        /// <summary>The build is in: the next reload compares with it.</summary>
        internal static void Commit(Dictionary<string, TypeFacts>? now)
        {
            if (now != null)
            {
                s_last = now;
                lock (s_versions) s_versions.Clear();
            }
        }

        // By module and name, never the Type: a script type held here would keep its assembly from unloading after a reload
        private static readonly Dictionary<(Guid, string), string?> s_versions = new();
        private static (Guid, string) KeyOf(Type type) => (type.Module.ModuleVersionId, type.FullName ?? type.Name);

        /// <summary>
        /// A script type's version for <see cref="Freefall.PCG.PCGCache"/>: its own source and that of every type whose change
        /// would count as its change in <see cref="Compare"/> (what it uses that is not a component, and so on round), so a
        /// generator kept from an earlier load is made again exactly when a reload would make it again. Null when the build
        /// kept no sources (a release build) or the type is not one of them.
        /// </summary>
        internal static string? VersionOf(Type type)
        {
            var last = s_last;
            if (last == null) return null;
            lock (s_versions)
                if (s_versions.TryGetValue(KeyOf(type), out var known)) return known;

            var top = type;
            while (top.DeclaringType != null) top = top.DeclaringType;
            string key = top.FullName ?? top.Name;
            string? version = null;
            if (last.TryGetValue(key, out var own))
            {
                var assembly = type.Assembly;
                var included = new SortedSet<string>(StringComparer.Ordinal) { key };
                var frontier = new Stack<string>();
                frontier.Push(key);
                while (frontier.Count > 0)
                {
                    var uses = last[frontier.Pop()].Uses;
                    foreach (var (k, f) in last)
                    {
                        if (included.Contains(k) || !uses.Overlaps(f.Offers)) continue;
                        if (assembly.GetType(k, false) is { } t && typeof(Component).IsAssignableFrom(t)) continue;
                        included.Add(k);
                        frontier.Push(k);
                    }
                }
                var text = new StringBuilder();
                foreach (var k in included) text.Append(k).Append('=').Append(last[k].Hash).Append(';');
                using var sha = SHA1.Create();
                version = Convert.ToHexString(sha.ComputeHash(Encoding.UTF8.GetBytes(text.ToString())));
            }
            lock (s_versions) s_versions[KeyOf(type)] = version;
            return version;
        }

        private static string Short(IEnumerable<string> keys)
        {
            var names = keys.Select(k => k.Contains('.') ? k.Substring(k.LastIndexOf('.') + 1) : k).ToList();
            return names.Count <= 8 ? string.Join(", ", names) : string.Join(", ", names.Take(8)) + $" (+{names.Count - 8})";
        }
    }
}
