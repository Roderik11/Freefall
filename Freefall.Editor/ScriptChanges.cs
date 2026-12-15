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
    /// Which script types a hot reload changed (<see cref="ScriptReload"/>): each top-level type's tokens (comments and
    /// layout aside) are hashed and compared with the build before, and the project types each one uses are kept, as the
    /// compiler binds its names. A type is changed when its own source is, or when it uses a changed type that is neither a
    /// component nor a system, and so on round. A changed component does not change those that use it: it rebuilds itself
    /// and tells them through its own messages, so editing a street does not re-dress the world's rock (the rock dresser
    /// names every built kind it keeps off). Nor does a changed system (<see cref="EntitySystem"/>): it is the game's
    /// machinery, made again at the reload, and what names it calls it while the game runs, not to build anything. Over-reaching is safe (a type rebuilt for nothing); a use it misses (reflection, a type
    /// known only through an interface or a value never named) leaves output built by old code until that thing is built
    /// again. <see cref="ScriptReload.Everything"/> switches it off.
    /// <para>Systems spread until 2026-12-13: an edit of the kraken's sea system (KrakenSea) changed 242 types, through
    /// CannonSystem, ArrowSystem and the spells to the items and work places a town plan names, so every town's plan and
    /// every monster camp counted as changed. The PCG cache keys a generator by the code of what stands round it, and the
    /// next save dropped the 210 generators round the towns and camps; a publish soon after ran them in the game.</para>
    /// <para>Until 2026-12-06 the uses were the identifiers in a type's text, matched by name against the names other
    /// types offer, a static class offering every member it has (for extension methods). WorldMapBake has members named
    /// Add, Floor, Place and Run, so every script calling a list's Add used it; through such names and same-named members
    /// (a river's Banks and the player's Banks) a script's version held 314 of the project's 508 non-component types, and
    /// one edit of the world map's bake made every node and builder script change: the next TestWorld load ran all 2,076
    /// generators, and every script save re-dressed the world's rock in the open editor.</para>
    /// </summary>
    internal static class ScriptChanges
    {
        internal sealed class TypeFacts
        {
            public string Hash = "";
            /// <summary>The project's top-level types it uses (keys of <see cref="FactsOf"/>), never itself.</summary>
            public readonly HashSet<string> Uses = new(StringComparer.Ordinal);
        }

        /// <summary>How long the last build's uses took to resolve, for the reload's log line.</summary>
        internal static double FactsMs { get; private set; }

        private static Dictionary<string, TypeFacts>? s_last;

        /// <summary>The last comparison in words, for the reload's log line.</summary>
        internal static string Summary { get; private set; } = "";

        /// <summary>Every top-level type of the build by full name (namespace, name, `arity), partial parts together: its
        /// tokens' hash, and the project types its names bind to in <paramref name="compilation"/>. Thread-agnostic: runs on
        /// the compile worker, the binding on all cores (TestWorld's ~670 types: well under a second).</summary>
        internal static Dictionary<string, TypeFacts> FactsOf(IReadOnlyList<SyntaxTree> trees, Compilation compilation)
        {
            var sw = System.Diagnostics.Stopwatch.StartNew();
            var facts = new Dictionary<string, TypeFacts>(StringComparer.Ordinal);
            var text = new Dictionary<string, StringBuilder>(StringComparer.Ordinal);
            var parts = new List<(SyntaxTree Tree, string Key, SyntaxNode Node)>();
            // The names a use of another project type can go by: every type declared in the scripts (nested ones too, and an
            // attribute's without its suffix) and every extension method, which is called without its class's name
            var names = new HashSet<string>(StringComparer.Ordinal) { "var" };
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
                    if (!facts.ContainsKey(key))
                    {
                        facts[key] = new TypeFacts();
                        text[key] = new StringBuilder();
                    }
                    parts.Add((tree, key, node));
                    var sb = text[key];
                    foreach (var token in node.DescendantTokens()) sb.Append(token.Text).Append(' ');
                    foreach (var inner in node.DescendantNodesAndSelf())
                    {
                        switch (inner)
                        {
                            case BaseTypeDeclarationSyntax bt: AddName(names, bt.Identifier.Text); break;
                            case DelegateDeclarationSyntax dd: AddName(names, dd.Identifier.Text); break;
                            case MethodDeclarationSyntax m when m.ParameterList.Parameters.Count > 0
                                && m.ParameterList.Parameters[0].Modifiers.Any(x => x.IsKind(SyntaxKind.ThisKeyword)):
                                names.Add(m.Identifier.Text);
                                break;
                        }
                    }
                }
            }
            using (var sha = SHA1.Create())
                foreach (var (key, sb) in text)
                    facts[key].Hash = Convert.ToHexString(sha.ComputeHash(Encoding.UTF8.GetBytes(sb.ToString())));

            // What each part's names bind to, a tree per worker (a compilation and its semantic models answer from any thread)
            var own = compilation.Assembly;
            var byTree = parts.GroupBy(p => p.Tree).ToList();
            var found = new List<(string Key, HashSet<string> Uses)>[byTree.Count];
            System.Threading.Tasks.Parallel.For(0, byTree.Count, i =>
            {
                var tree = byTree[i].Key;
                var model = compilation.GetSemanticModel(tree);
                var list = found[i] = new List<(string, HashSet<string>)>();
                // `using static X;` and `using A = X;` stand outside the types: what they name counts for every type of the file
                var fileUses = new HashSet<string>(StringComparer.Ordinal);
                foreach (var u in tree.GetRoot().DescendantNodes().OfType<UsingDirectiveSyntax>())
                    if ((u.StaticKeyword.IsKind(SyntaxKind.StaticKeyword) || u.Alias != null) && u.NamespaceOrType is { } target
                        && TopKey(model.GetSymbolInfo(target).Symbol, own) is { } k)
                        fileUses.Add(k);
                foreach (var (_, key, node) in byTree[i])
                {
                    var uses = new HashSet<string>(fileUses, StringComparer.Ordinal);
                    foreach (var name in node.DescendantNodes().OfType<SimpleNameSyntax>())
                    {
                        if (!names.Contains(name.Identifier.Text)) continue;
                        var info = model.GetSymbolInfo(name);
                        var symbol = info.Symbol ?? (info.CandidateSymbols.Length > 0 ? info.CandidateSymbols[0] : null);
                        if (TopKey(symbol, own) is { } k) uses.Add(k);
                    }
                    uses.Remove(key);
                    list.Add((key, uses));
                }
            });
            foreach (var list in found)
                foreach (var (key, uses) in list)
                    facts[key].Uses.UnionWith(uses);
            FactsMs = sw.Elapsed.TotalMilliseconds;
            return facts;
        }

        private static void AddName(HashSet<string> names, string name)
        {
            names.Add(name);
            if (name.Length > 9 && name.EndsWith("Attribute", StringComparison.Ordinal)) names.Add(name[..^9]);
        }

        // The top-level script type a symbol is or belongs to (an extension method called on a value: the class it is
        // declared in), in FactsOf's key; null for anything outside the scripts
        private static string? TopKey(ISymbol? symbol, IAssemblySymbol own)
        {
            if (symbol is IAliasSymbol alias) symbol = alias.Target;
            while (symbol is IArrayTypeSymbol array) symbol = array.ElementType;
            if (symbol is IMethodSymbol { ReducedFrom: { } from }) symbol = from;
            var type = symbol as INamedTypeSymbol ?? symbol?.ContainingType;
            if (type == null) return null;
            if (type is { IsGenericType: true, IsDefinition: false }) type = type.OriginalDefinition;
            while (type.ContainingType != null) type = type.ContainingType;
            if (!SymbolEqualityComparer.Default.Equals(type.ContainingAssembly, own)) return null;
            var ns = type.ContainingNamespace is { IsGlobalNamespace: false } n ? n.ToDisplayString() + "." : "";
            return ns + type.Name + (type.Arity > 0 ? "`" + type.Arity : "");
        }

        private static string NamespaceOf(SyntaxNode node)
        {
            var parts = new List<string>();
            for (var n = node.Parent; n != null; n = n.Parent)
                if (n is BaseNamespaceDeclarationSyntax ns) parts.Insert(0, ns.Name.ToString());
            return parts.Count == 0 ? "" : string.Join(".", parts) + ".";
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

            bool Stops(string key)
            {
                foreach (var a in oldAssemblies)
                    if (a.GetType(key, false) is { } t) return StopsSpread(t);
                return false;
            }

            var changed = new HashSet<string>(own, StringComparer.Ordinal);
            // Changed types that change those that use them: all but components and systems
            var spreading = new HashSet<string>(StringComparer.Ordinal);
            foreach (var k in own.Concat(gone))
                if (!Stops(k)) spreading.Add(k);
            var via = new List<string>();
            for (bool grew = spreading.Count > 0; grew;)
            {
                grew = false;
                foreach (var (k, f) in now)
                {
                    if (changed.Contains(k) || !f.Uses.Overlaps(spreading)) continue;
                    changed.Add(k);
                    via.Add(k);
                    if (!Stops(k)) spreading.Add(k);
                    grew = true;
                }
            }
            Summary = (own.Count == 0 ? "nothing" : Short(own))
                      + (gone.Count > 0 ? $"; gone: {Short(gone)}" : "")
                      + (via.Count > 0 ? $"; and {via.Count} that use them: {Short(via)}" : "");
            return changed;
        }

        /// <summary>A component, a system or the game's machinery (<see cref="GameLogicAttribute"/>): changed, it changes none
        /// of the types that use it.</summary>
        internal static bool StopsSpread(Type t) => typeof(Component).IsAssignableFrom(t) || typeof(EntitySystem).IsAssignableFrom(t)
                                                    || t.IsDefined(typeof(GameLogicAttribute), true);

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
        /// generator kept from an earlier load is made again exactly when a reload would make it again (components and
        /// systems stop it, as there). Null when the build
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
                    foreach (var k in last[frontier.Pop()].Uses)
                    {
                        if (included.Contains(k) || !last.ContainsKey(k)) continue;
                        if (assembly.GetType(k, false) is { } t && StopsSpread(t)) continue;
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

        /// <summary>The committed build's widest versions, for the reload's log line: how many types the most far-reaching
        /// scripts' versions hold, and the build's mean. A version holding hundreds is a use that reaches too far.</summary>
        internal static string Widest(IReadOnlyList<Assembly> assemblies, int count = 3)
        {
            var last = s_last;
            if (last == null || assemblies.Count == 0) return "";
            bool Stops(string key)
            {
                foreach (var a in assemblies)
                    if (a.GetType(key, false) is { } t) return StopsSpread(t);
                return false;
            }
            var components = new HashSet<string>(last.Keys.Where(Stops), StringComparer.Ordinal);
            var sizes = new List<(string Key, int Size)>(last.Count);
            var included = new HashSet<string>(StringComparer.Ordinal);
            var frontier = new Stack<string>();
            foreach (var key in last.Keys)
            {
                included.Clear();
                included.Add(key);
                frontier.Push(key);
                while (frontier.Count > 0)
                    foreach (var k in last[frontier.Pop()].Uses)
                        if (!components.Contains(k) && last.ContainsKey(k) && included.Add(k)) frontier.Push(k);
                sizes.Add((key, included.Count));
            }
            sizes.Sort((a, b) => b.Size.CompareTo(a.Size));
            double mean = sizes.Average(s => s.Size);
            return $"versions hold {mean:F1} types on average, at most " +
                   string.Join(", ", sizes.Take(count).Select(s => $"{Short(new[] { s.Key })} {s.Size}"));
        }

        private static string Short(IEnumerable<string> keys)
        {
            var names = keys.Select(k => k.Contains('.') ? k.Substring(k.LastIndexOf('.') + 1) : k).ToList();
            return names.Count <= 8 ? string.Join(", ", names) : string.Join(", ", names.Take(8)) + $" (+{names.Count - 8})";
        }
    }
}
