using System.Text;
using Freefall.Assets;
using Freefall.Assets.Packers;
using Freefall.Reflection;

namespace Freefall.Editor.Publishing
{
    /// <summary>
    /// What a dedicated server never reads of a YAML artifact (scene, prefab, .asset): the documents between its "---"
    /// lines whose type is [ClientOnly]. The server's deserializer skips such a document before its constructor and before
    /// any asset it names is loaded (YAMLSerializer.DeserializeAll asks Engine.RunsHere; prefab templates replay only what
    /// that parse kept), so a server build does not follow the GUIDs only those documents name (DependencyScanner with
    /// <see cref="BuildTarget.Server"/>). A document's type is its first line at the margin ("ParticleEmitter:"), resolved
    /// as the deserializer resolves it, with the project's script types registered, and asked about directly: Engine.RunsHere
    /// answers for the process asking, and the editor runs everything. A type that does not resolve counts as needed, so the
    /// build packs too much rather than too little. One instance per scan; not thread-safe.
    /// </summary>
    public sealed class ClientOnlyBlocks
    {
        readonly Func<Type, bool> _clientOnly;
        readonly Dictionary<string, bool> _byName = new(StringComparer.Ordinal);

        /// <summary>The documents left out so far, by their type's name: the report lists them.</summary>
        public readonly Dictionary<string, int> Skipped = new(StringComparer.Ordinal);

        /// <param name="clientOnly">Which types a server does without: <see cref="IsClientOnly"/> unless given (a stand-in
        /// for the attribute measures a server build before the types are marked).</param>
        public ClientOnlyBlocks(Func<Type, bool>? clientOnly = null) => _clientOnly = clientOnly ?? IsClientOnly;

        /// <summary>The attribute itself, inherited as the deserializer reads it.</summary>
        public static bool IsClientOnly(Type type) => type.IsDefined(typeof(ClientOnlyAttribute), true);

        /// <summary>
        /// The GUIDs (lower case) an artifact names only inside client-only documents. <paramref name="dataType"/> says where
        /// its YAML starts after the packer's header; for a type it does not know, the whole file is read as text.
        /// </summary>
        public HashSet<string> Under(byte[] bytes, string dataType)
        {
            var under = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            var elsewhere = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            var (start, length) = Yaml(bytes, dataType);
            var text = Encoding.UTF8.GetString(bytes, start, length);

            bool typed = false, skip = false;
            int pos = 0;
            while (pos < text.Length)
            {
                int end = text.IndexOf('\n', pos);
                if (end < 0) end = text.Length;
                var line = text.AsSpan(pos, end - pos).TrimEnd('\r').TrimStart('﻿');
                pos = end + 1;

                if (line.StartsWith("---"))
                {
                    typed = skip = false;
                    continue;
                }
                // A document's type: its first key at the margin with nothing after it ("Entity: ", "ParticleEmitter:")
                if (!typed && line.Length > 0 && line[0] != ' ' && line[0] != '-')
                {
                    int colon = line.IndexOf(':');
                    if (colon > 0 && line[(colon + 1)..].Trim().IsEmpty)
                    {
                        typed = true;
                        var name = line[..colon].Trim().ToString();
                        skip = ClientOnly(name);
                        if (skip) Skipped[name] = Skipped.TryGetValue(name, out var n) ? n + 1 : 1;
                        continue;
                    }
                }

                foreach (var token in Tokens(line))
                    (skip ? under : elsewhere).Add(token);
            }

            under.ExceptWith(elsewhere);
            return under;
        }

        // Whether a document of this type name is left out on a server
        bool ClientOnly(string name)
        {
            if (_byName.TryGetValue(name, out var known)) return known;
            var type = Resolve(name);
            return _byName[name] = type != null && _clientOnly(type);
        }

        /// <summary>
        /// A document's type name to its type as YAMLSerializer.ExpandTypeName and Reflector.GetType find it: as written when
        /// it is a Freefall full name, else under Freefall., else as written (a project type in its own namespace, a nested
        /// class), else by its simple name in any registered assembly.
        /// </summary>
        public static Type? Resolve(string name)
        {
            if (name.StartsWith('!')) name = name[1..];
            if (name.Length == 0 || !name.All(c => char.IsLetterOrDigit(c) || c is '.' or '_' or '+' or '`')) return null;
            if (name.StartsWith("Freefall.", StringComparison.Ordinal)) return Reflector.GetType(name);
            return Reflector.GetType("Freefall." + name) ?? Reflector.GetType(name) ?? Reflector.FindTypeBySimpleName(name);
        }

        // Where the YAML lies in a Cache artifact: after the packer's version, an asset definition's type name and the length
        static (int Start, int Length) Yaml(byte[] bytes, string dataType)
        {
            if (dataType is not (nameof(SceneData) or nameof(PrefabData) or nameof(AssetDefinitionData))) return (0, bytes.Length);
            try
            {
                using var reader = new BinaryReader(new MemoryStream(bytes, writable: false), Encoding.UTF8);
                reader.ReadInt32();   // the packer's version
                if (dataType == nameof(AssetDefinitionData)) reader.ReadString();
                int length = reader.ReadInt32();
                int start = (int)reader.BaseStream.Position;
                if (length >= 0 && start + length <= bytes.Length) return (start, length);
            }
            catch (EndOfStreamException) { }
            return (0, bytes.Length);
        }

        // Every run of exactly 32 hex digits in a line, lower case
        static List<string> Tokens(ReadOnlySpan<char> line)
        {
            var found = new List<string>();
            int start = -1;
            for (int i = 0; i <= line.Length; i++)
            {
                if (i < line.Length && Uri.IsHexDigit(line[i]))
                {
                    if (start < 0) start = i;
                    continue;
                }
                if (start >= 0 && i - start == 32)
                    found.Add(line.Slice(start, 32).ToString().ToLowerInvariant());
                start = -1;
            }
            return found;
        }
    }
}
