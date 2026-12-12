using System;
using System.Buffers;
using System.Collections;
using System.ComponentModel;
using System.Numerics;
using System.Text;
using Freefall.Assets;
using Freefall.Base;
using Freefall.Reflection;
using LiteYaml;
using LiteYaml.Emitter;
using LiteYaml.Parser;

namespace Freefall.Serialization
{
    /// <summary>
    /// YAML serializer/deserializer for components and entities.
    /// Handles field-by-field serialization with type converters,
    /// asset references as GUIDs, enum-as-int, [DefaultValue] skip,
    /// [Serializable] nested objects, and list serialization.
    /// </summary>
    public partial class YAMLSerializer
    {
        /// <summary>
        /// When true, asset references create stub objects with GUID only (no LoadByGuid).
        /// Used during cache file deserialization to prevent recursive loading.
        /// </summary>
        public bool DeferAssetLoading { get; set; }
        public bool DuplicateMode { get; set; }
        public Dictionary<ulong, ulong> DuplicateUidMap { get; } = new();
        private static readonly Dictionary<string, IYAMLConverter> _converters = new();
        internal static Dictionary<string, IYAMLConverter> Converters => _converters;

        private ArrayBufferWriter<byte> _bufferWriter;

        // ── Deferred Asset Reference Collection ──
        // Collected during deserialization; resolved in batch via ResolveDeferredReferences.

        public struct DeferredAssetRef
        {
            public object Parent;     // object that owns the field/list
            public Field Field;       // null for list elements
            public int ListIndex;     // index in list (-1 for direct fields)
            public string Guid;
            public Type AssetType;
        }

        public struct DeferredUniqueIdRef
        {
            public object Parent;
            public Field Field;
            public ulong UID;
        }

        internal List<DeferredAssetRef> DeferredRefs { get; } = new();
        internal List<DeferredUniqueIdRef> DeferredUniqueIdRefs { get; } = new();

        /// <summary>
        /// Deserialize YAML and return both the result object and any
        /// deferred asset reference stubs that were collected.
        /// </summary>
        public object Deserialize(string yaml, out List<DeferredAssetRef> stubs)
        {
            DeferredRefs.Clear();
            var result = Deserialize(yaml);
            stubs = new List<DeferredAssetRef>(DeferredRefs);
            DeferredRefs.Clear();
            return result;
        }

        static YAMLSerializer()
        {
            _converters.Add(typeof(int).FullName!, new IntYAMLConverter());
            _converters.Add(typeof(float).FullName!, new FloatYAMLConverter());
            _converters.Add(typeof(double).FullName!, new DoubleYAMLConverter());
            _converters.Add(typeof(bool).FullName!, new BoolYAMLConverter());
            _converters.Add(typeof(string).FullName!, new StringYAMLConverter());
            _converters.Add(typeof(Vector2).FullName!, new Vector2YAMLConverter());
            _converters.Add(typeof(Vector3).FullName!, new Vector3YAMLConverter());
            _converters.Add(typeof(Vector4).FullName!, new Vector4YAMLConverter());
            _converters.Add(typeof(Quaternion).FullName!, new QuaternionYAMLConverter());
            _converters.Add(typeof(Vortice.Mathematics.Color3).FullName!, new Color3YAMLConverter());
            _converters.Add(typeof(Vortice.Mathematics.Int4).FullName!, new Int4YAMLConverter());
            _converters.Add(typeof(ulong).FullName!, new ULongYAMLConverter());
            _converters.Add(typeof(long).FullName!, new LongYAMLConverter());
            _converters.Add(typeof(uint).FullName!, new UIntYAMLConverter());
        }

        /// <summary>
        /// Register a custom converter for a specific type.
        /// </summary>
        public static void RegisterConverter<T>(IYAMLConverter converter)
        {
            _converters[typeof(T).FullName!] = converter;
        }

        // ── Emitter lifecycle ─────────────────────────────────────

        /// <summary>
        /// Begin a new YAML emission buffer. Use for multi-document scene files.
        /// </summary>
        public Utf8YamlEmitter Begin(YamlEmitterOptions? options = null)
        {
            _bufferWriter = new ArrayBufferWriter<byte>(256);
            return new Utf8YamlEmitter(_bufferWriter, options);
        }

        /// <summary>
        /// Get the final YAML string from the emission buffer.
        /// </summary>
        public string ToString(in Utf8YamlEmitter emitter)
            => Encoding.UTF8.GetString(_bufferWriter.WrittenSpan);

        // ── Serialize ─────────────────────────────────────────────

        /// <summary>
        /// Serialize a single object to a standalone YAML string.
        /// Output: { TypeName: { field1: val, ... } }
        /// </summary>
        public string Serialize(object obj, YamlEmitterOptions? options = null)
        {
            if (obj == null) return null;

            var bufferWriter = new ArrayBufferWriter<byte>(256);
            var emitter = new Utf8YamlEmitter(bufferWriter, options);

            Serialize(obj, ref emitter);

            return Encoding.UTF8.GetString(bufferWriter.WrittenSpan);
        }

        /// <summary>
        /// Serialize an object into an existing emitter (for multi-doc scenes).
        /// Writes: { ShortTypeName: { fields... } }
        /// </summary>
        public void Serialize(object obj, ref Utf8YamlEmitter emitter)
        {
            if (obj == null) return;

            var type = obj.GetType();
            var typeName = ShortenTypeName(type.FullName!);

            emitter.BeginMapping();
            emitter.WriteString(typeName);
            SerializeObject(obj, ref emitter);
            emitter.EndMapping();
        }

        private void SerializeObject(object obj, ref Utf8YamlEmitter emitter)
        {
            if (obj == null)
            {
                emitter.WriteNull();
                return;
            }

            var type = obj.GetType();
            var mapping = Reflector.GetMapping(type);

            emitter.BeginMapping();
            foreach (var field in mapping)
                SerializeField(field, obj, ref emitter);
            emitter.EndMapping();
        }

        private void SerializeField(Field field, object parent, ref Utf8YamlEmitter emitter)
        {
            if (!field.CanWrite) return;
            if (field.Ignored) return;

            var value = field.GetValue(parent);
            if (value == null) return;

            var valueType = value.GetType();

            // ── IUniqueId reference → UID ──
            if (typeof(IUniqueId).IsAssignableFrom(field.Type))
            {
                if (value is IUniqueId component)
                {
                    emitter.WriteString(field.Name);
                    var bytes = Encoding.UTF8.GetBytes(component.UID.ToString());
                    emitter.WriteScalar(bytes);
                }
                return;
            }

            // ── Asset reference → GUID ──
            if (typeof(Asset).IsAssignableFrom(field.Type))
            {
                // Runtime-generated meshes (RuntimeMesh, NavMesh debug) have a GUID but no asset file: writing them
                // only produced "Cannot resolve GUID" warnings on load. Their generators rebuild them anyway.
                if (value is Asset asset && !string.IsNullOrEmpty(asset.Guid) && value is not Freefall.Graphics.Mesh { IsDynamic: true })
                {
                    emitter.WriteString(field.Name);
                    emitter.WriteString(asset.Guid);
                }
                return;
            }

            // ── List/Array ──
            if (typeof(IList).IsAssignableFrom(field.Type))
            {
                SerializeList(field, value as IList, ref emitter);
                return;
            }

            // ── Converter (primitives, vectors, etc.) ──
            if (_converters.TryGetValue(field.Type.FullName!, out var converter))
            {
                var defaultValue = field.GetAttribute<DefaultValueAttribute>();
                if (defaultValue == null || !Equals(value, defaultValue.Value))
                {
                    WriteFieldName(field, valueType, ref emitter);
                    converter.Write(value, ref emitter);
                }
                return;
            }

            // ── Enum → int (of any underlying type: an enum of bytes does not unbox as an int) ──
            if (field.Type.IsEnum)
            {
                var defaultValue = field.GetAttribute<DefaultValueAttribute>();
                if (defaultValue == null || !Equals(value, defaultValue.Value))
                {
                    WriteFieldName(field, valueType, ref emitter);
                    emitter.WriteInt32(Convert.ToInt32(value));
                }
                return;
            }

            // ── Nested [Serializable] object ──
            if (field.Type.HasAttribute<SerializableAttribute>(true))
            {
                WriteFieldName(field, valueType, ref emitter);
                SerializeObject(value, ref emitter);
                return;
            }
        }

        private void SerializeList(Field field, IList list, ref Utf8YamlEmitter emitter)
        {
            if (list == null || list.Count == 0) return;

            // Skip multidimensional arrays
            if (field.Type.IsArray && field.Type.GetArrayRank() > 1)
                return;

            var eltype = GetElementType(field.Type);
            if (eltype == null) return;

            // ── IUniqueId reference → UID ──
            if (typeof(IUniqueId).IsAssignableFrom(eltype))
            {
                emitter.WriteString(field.Name);
                emitter.BeginSequence();
                for (int i = 0; i < list.Count; i++)
                {
                    var item = list[i] as IUniqueId;
                    emitter.WriteString(item?.UID.ToString() ?? "");
                }
                emitter.EndSequence();
                return;
            }

            // List of assets → list of GUIDs
            if (typeof(Asset).IsAssignableFrom(eltype))
            {
                emitter.WriteString(field.Name);
                emitter.BeginSequence();
                for (int i = 0; i < list.Count; i++)
                {
                    var asset = list[i] as Asset;
                    emitter.WriteString(asset?.Guid ?? "");
                }
                emitter.EndSequence();
                return;
            }

            // List of primitives/converters
            if (_converters.TryGetValue(eltype.FullName!, out var converter))
            {
                emitter.WriteString(field.Name);
                emitter.BeginSequence();
                for (int i = 0; i < list.Count; i++)
                    converter.Write(list[i], ref emitter);
                emitter.EndSequence();
                return;
            }

            // List of enums → ints, as a single enum is written (any underlying type)
            if (eltype.IsEnum)
            {
                emitter.WriteString(field.Name);
                emitter.BeginSequence();
                for (int i = 0; i < list.Count; i++)
                    emitter.WriteInt32(Convert.ToInt32(list[i]));
                emitter.EndSequence();
                return;
            }

            // List of [Serializable] objects
            if (Reflector.GetAttribute<SerializableAttribute>(eltype) != null)
            {
                emitter.WriteString(field.Name);
                emitter.BeginSequence();
                for (int i = 0; i < list.Count; i++)
                {
                    SerializeElement(eltype, list[i], ref emitter);
                }
                emitter.EndSequence();
                return;
            }
        }

        private void SerializeElement(Type baseType, object element, ref Utf8YamlEmitter emitter)
        {
            if (element == null)
            {
                emitter.WriteNull();
                return;
            }

            var valueType = element.GetType();
            var mapping = Reflector.GetMapping(valueType);

            emitter.BeginMapping();
            emitter.WriteString(valueType.FullName!);
            emitter.BeginMapping();
            foreach (var field in mapping)
                SerializeField(field, element, ref emitter);
            emitter.EndMapping();
            emitter.EndMapping();
        }

        // ── Deserialize ───────────────────────────────────────────

        /// <summary>
        /// Deserialize a YAML string to a specific type T.
        /// Expects format: { TypeName: { fields... } }
        /// </summary>
        public T Deserialize<T>(string text)
        {
            var bytes = Encoding.UTF8.GetBytes(text);
            var parser = YamlParser.FromBytes(bytes);

            var type = typeof(T);
            var fields = Reflector.GetMapping(type);
            var instance = Activator.CreateInstance<T>();

            parser.SkipAfter(ParseEventType.DocumentStart);
            parser.SkipAfter(ParseEventType.MappingStart);
            parser.ReadScalarAsString(); // type name

            while (!parser.End)
                ReadNext(ref parser, instance, fields);

            return instance;
        }

        /// <summary>
        /// Deserialize a YAML string to an object, using the embedded type name.
        /// </summary>
        public object Deserialize(string text)
        {
            var bytes = Encoding.UTF8.GetBytes(text);
            var parser = YamlParser.FromBytes(bytes);

            parser.SkipAfter(ParseEventType.DocumentStart);
            parser.SkipAfter(ParseEventType.MappingStart);
            var typeName = parser.ReadScalarAsString();
            var fullName = ExpandTypeName(typeName);
            var type = Reflector.GetType(fullName);

            if (type == null)
            {
                Debug.LogWarning("YAMLSerializer", $"Deserialize: cannot resolve type '{typeName}' (expanded: '{fullName}')");
                return null;
            }

            var fields = Reflector.GetMapping(type);
            var instance = Activator.CreateInstance(type);

            while (parser.CurrentEventType != ParseEventType.MappingEnd && !parser.End)
                ReadNext(ref parser, instance, fields);

            return instance;
        }

        /// <summary>
        /// Read a { TypeName: { fields... } } document into an existing instance, matching members by name against
        /// the instance's own type (the embedded type name is ignored). Unknown members are skipped. Asset and
        /// Entity/Component references are left as stubs in DeferredRefs / DeferredUniqueIdRefs for the caller.
        /// Used by script hot-reload to move a component's data onto the reloaded type.
        /// </summary>
        public void Populate(string text, object instance)
        {
            var bytes = Encoding.UTF8.GetBytes(text);
            var parser = YamlParser.FromBytes(bytes);

            parser.SkipAfter(ParseEventType.DocumentStart);
            parser.SkipAfter(ParseEventType.MappingStart);
            parser.ReadScalarAsString(); // type name

            var fields = Reflector.GetMapping(instance.GetType());
            while (parser.CurrentEventType != ParseEventType.MappingEnd && !parser.End)
                ReadNext(ref parser, instance, fields);
        }

        /// <summary>
        /// Deserialize a multi-document YAML stream (e.g. a .scene file).
        /// Single-pass parsing using LiteYaml's native multi-document support.
        /// </summary>
        public List<object> DeserializeAll(byte[] bytes)
        {
            // Strip BOM if present
            if (bytes.Length >= 3 && bytes[0] == 0xEF && bytes[1] == 0xBB && bytes[2] == 0xBF)
            {
                var trimmed = new byte[bytes.Length - 3];
                Array.Copy(bytes, 3, trimmed, 0, trimmed.Length);
                bytes = trimmed;
            }

            var parser = YamlParser.FromBytes(bytes);
            var results = new List<object>();

            while (!parser.End)
            {
                // Skip to the next document start
                if (parser.CurrentEventType == ParseEventType.StreamStart)
                {
                    parser.Read();
                    continue;
                }

                if (parser.CurrentEventType == ParseEventType.StreamEnd)
                    break;

                if (parser.CurrentEventType == ParseEventType.DocumentStart)
                {
                    parser.Read(); // consume DocumentStart

                    if (parser.CurrentEventType == ParseEventType.MappingStart)
                    {
                        try
                        {
                            parser.Read(); // consume MappingStart
                            var typeName = parser.ReadScalarAsString();
                            var fullName = ExpandTypeName(typeName);
                            var type = Reflector.GetType(fullName);

                            if (type == null)
                            {
                                Debug.LogWarning("YAMLSerializer",
                                    $"DeserializeAll: cannot resolve type '{typeName}' (expanded: '{fullName}')");
                                // Skip rest of this document
                                SkipToDocumentEnd(ref parser);
                                continue;
                            }

                            // Not in this process (a [ClientOnly] component on a dedicated server): skipped before its
                            // constructor and before any of its asset references is stubbed or loaded. A recording replays
                            // only what the parse kept, so prefab templates leave it out too.
                            if (!Engine.RunsHere(type))
                            {
                                // Said, for PrefabShapes: what a client places live is placed live here too (a type a
                                // record stands for, as a lit window, leaves a record a record)
                                if (!World.PrefabShapes.IsRecordType(type))
                                {
                                    t_skipped ??= type.Name;
                                    if (_recording != null) _recording.Skipped ??= type.Name;
                                }
                                // and the entity it belongs to notes it (Entity.LeftOut): generation that asks whether
                                // something is there must come out as on a client
                                if (typeof(Freefall.Base.Component).IsAssignableFrom(type))
                                {
                                    results.Add(new LeftOutComponent(type));
                                    _recording?.Documents.Add(new Recipe { LeftOut = type });
                                }
                                SkipToDocumentEnd(ref parser);
                                continue;
                            }

                            var fields = Reflector.GetMapping(type);
                            var instance = Activator.CreateInstance(type);
                            Track(instance);

                            while (parser.CurrentEventType != ParseEventType.MappingEnd && !parser.End)
                                ReadNext(ref parser, instance, fields);

                            if (parser.CurrentEventType == ParseEventType.MappingEnd)
                                parser.Read(); // consume MappingEnd

                            results.Add(instance);
                            if (RecipeOf(instance) is { } recipe) _recording!.Documents.Add(recipe);
                        }
                        catch (Exception ex)
                        {
                            Debug.LogWarning("YAMLSerializer",
                                $"DeserializeAll doc #{results.Count}: {ex.GetType().Name}: {ex.Message}");
                            SkipToDocumentEnd(ref parser);
                            if (_recording != null) _recording.Failed = true;
                        }
                    }
                    else
                    {
                        // Empty document or unexpected structure, skip
                        SkipToDocumentEnd(ref parser);
                    }
                    continue;
                }

                // Skip anything else (DocumentEnd, etc.)
                parser.Read();
            }

            return results;
        }

        private static void SkipToDocumentEnd(ref YamlParser parser)
        {
            while (!parser.End &&
                   parser.CurrentEventType != ParseEventType.DocumentStart &&
                   parser.CurrentEventType != ParseEventType.StreamEnd)
            {
                parser.Read();
            }
        }

        private object DeserializeNested(ref YamlParser parser, Type type)
        {
            if (parser.TryGetCurrentTag(out var tag))
            {
                var typename = ExpandTypeName(tag.ToString());
                type = Reflector.GetType(typename);
            }

            if (type == null)
            {
                parser.SkipCurrentNode();
                return null;
            }

            var fields = Reflector.GetMapping(type);
            // Defer instantiation — type may be abstract, resolved by type discriminator below
            object value = type.IsAbstract || type.IsInterface ? null : Activator.CreateInstance(type);
            Track(value);

            while (parser.CurrentEventType != ParseEventType.MappingEnd)
            {
                if (parser.CurrentEventType == ParseEventType.MappingStart)
                {
                    parser.Read(); // consume MappingStart
                    continue;
                }

                if (parser.CurrentEventType == ParseEventType.Scalar)
                {
                    // Peek at the key — could be a type discriminator or a field name
                    var key = parser.ReadScalarAsString();

                    // Type discriminator: "Freefall.Assets.MeshElement" followed by inner mapping. Script types in
                    // the global namespace have no dot ("TfRect"): a key that is no field of the type, names a type
                    // assignable to it and opens a mapping is a discriminator too, or the element's fields would be
                    // skipped (it would load as a default object).
                    //
                    // A full name is one with a dot or a '+': a nested class of a script type in the global namespace
                    // is written "MountKind+Leap", which is neither a dotted name nor any type's simple name ("Leap"):
                    // read as an unknown field, the element came back as a default object, every value zero (a mount
                    // kind's leap profiles, lost on every load of the asset; 2026-11-29). No field name holds a '+'.
                    bool fullName = key != null && (key.Contains('.') || key.Contains('+'));
                    bool bareDiscriminator = key != null && !fullName && !fields.TryGetValue(key, out _)
                        && parser.CurrentEventType == ParseEventType.MappingStart
                        && (key == type.Name || Reflector.FindTypeBySimpleName(key) is { } bare && type.IsAssignableFrom(bare));
                    if (key != null && (fullName || bareDiscriminator))
                    {
                        var resolvedType = fullName ? Reflector.GetType(key)
                                         : key == type.Name ? type : Reflector.FindTypeBySimpleName(key);
                        if (resolvedType != null && type.IsAssignableFrom(resolvedType))
                        {
                            type = resolvedType;
                            fields = Reflector.GetMapping(type);
                            value = Activator.CreateInstance(type);
                            Track(value);
                        }

                        // Read the inner mapping containing the actual fields
                        if (parser.CurrentEventType == ParseEventType.MappingStart)
                        {
                            parser.Read(); // consume MappingStart
                            while (parser.CurrentEventType != ParseEventType.MappingEnd)
                                ReadNext(ref parser, value, fields);
                            parser.Read(); // consume MappingEnd
                        }
                        else
                        {
                            parser.SkipCurrentNode();
                        }
                        continue;
                    }

                    // Lazy instantiation for non-discriminated concrete types
                    if (value == null)
                    {
                        value = Activator.CreateInstance(type);
                        Track(value);
                    }

                    // Regular field name — process value using ReadNode logic
                    if (key != null && fields.TryGetValue(key, out var field))
                    {
                        ReadNodeValue(ref parser, value, field);
                    }
                    else
                    {
                        parser.SkipCurrentNode();
                    }
                    continue;
                }

                // Fallback
                if (value == null)
                {
                    value = Activator.CreateInstance(type);
                    Track(value);
                }
                ReadNext(ref parser, value, fields);
            }

            return value;
        }

        private void ReadNext(ref YamlParser parser, object instance, Mapping fields)
        {
            switch (parser.CurrentEventType)
            {
                case ParseEventType.MappingStart:
                    parser.Read();
                    ReadNode(ref parser, instance, fields);
                    break;
                case ParseEventType.MappingEnd:
                    parser.Read();
                    break;
                case ParseEventType.SequenceEnd:
                    parser.Read();
                    break;
                case ParseEventType.Scalar:
                    ReadNode(ref parser, instance, fields);
                    break;
                case ParseEventType.DocumentStart:
                    parser.SkipAfter(ParseEventType.DocumentStart);
                    break;
                default:
                    parser.Read();
                    break;
            }
        }

        private void ReadNode(ref YamlParser parser, object parent, Mapping fields)
        {
            // Empty mapping: { } — nothing to read
            if (parser.CurrentEventType == ParseEventType.MappingEnd)
            {
                parser.Read();
                return;
            }

            if (parser.CurrentEventType != ParseEventType.Scalar)
            {
                parser.SkipCurrentNode();
                return;
            }

            var key = parser.ReadScalarAsString();

            if (!fields.TryGetValue(key, out var field))
            {
                parser.SkipCurrentNode();
                return;
            }

            ReadNodeValue(ref parser, parent, field);
        }

        /// <summary>
        /// Read and set a field value — key already consumed, parser is at the value token.
        /// </summary>
        private void ReadNodeValue(ref YamlParser parser, object parent, Field field)
        {
            // Never written ([DontSerialize], [NonSerialized]), so never read either: a file saved before the member was
            // marked keeps the old value (the ocean's WaveTime, saved with every scene until 2026-12-12, started every
            // server and client hours in)
            if (field.Ignored)
            {
                parser.SkipCurrentNode();
                return;
            }

            // Only the editor works with it (NotInBuild): a published game holds none of what it names, so it stays as
            // the type made it, and nothing is looked for
            if (field.NotInBuild && !Engine.HostedByEditor)
            {
                parser.SkipCurrentNode();
                return;
            }

            var type = field.Type;
            if (parser.TryGetCurrentTag(out var tag))
            {
                var typename = ExpandTypeName(tag.ToString());
                var resolved = Reflector.GetType(typename);
                if (resolved != null) type = resolved;
            }

            if (type == null)
            {
                parser.SkipCurrentNode();
                return;
            }

            // ── Converter (primitives, vectors, etc.) ──
            if (_converters.TryGetValue(field.Type.FullName!, out var converter))
            {
                if (DuplicateMode && field.Name == "UID" && parent is IUniqueId uniqueObj)
                {
                    var oldUidValue = converter.Read(ref parser);
                    if (oldUidValue is ulong oldUid && oldUid != 0)
                    {
                        DuplicateUidMap[oldUid] = uniqueObj.UID;
                        Record(parent, new Op { Kind = OpKind.DuplicateUid, Field = field, Value = oldUid });
                    }
                }
                else
                {
                    var value = converter.Read(ref parser);
                    field.SetValue(parent, value);
                    RecordSet(parent, field, value);
                }
                return;
            }

            // ── Enum: its number as written (a name in a hand-written file too), as the enum itself: an enum of bytes
            // takes no boxed int ──
            if (field.Type.IsEnum)
            {
                object value = ReadEnum(ref parser, field.Type);
                if (value == null) return;
                field.SetValue(parent, value);
                RecordSet(parent, field, value);
                return;
            }

            // ── List/Array ──
            if (typeof(IList).IsAssignableFrom(field.Type))
            {
                DeserializeList(ref parser, parent, field, type);
                return;
            }

            // ── IUniqueId reference (Entity/Component) → deferred UID ──
            if (typeof(IUniqueId).IsAssignableFrom(field.Type))
            {
                if (parser.CurrentEventType == ParseEventType.Scalar)
                {
                    var uidStr = parser.ReadScalarAsString();
                    if (ulong.TryParse(uidStr, out var uid) && uid != 0)
                    {
                        DeferredUniqueIdRefs.Add(new DeferredUniqueIdRef
                        {
                            Parent = parent,
                            Field = field,
                            UID = uid,
                        });
                        Record(parent, new Op { Kind = OpKind.UidRef, Field = field, Value = uid });
                    }
                }
                else
                {
                    parser.SkipCurrentNode();
                }
                return;
            }

            // ── Asset reference (GUID string or {guid: xxx}) ──
            if (typeof(Asset).IsAssignableFrom(field.Type))
            {
                string guidValue = null;

                if (parser.CurrentEventType == ParseEventType.Scalar)
                {
                    guidValue = parser.ReadScalarAsString();
                }
                else if (parser.CurrentEventType == ParseEventType.MappingStart)
                {
                    parser.Read();
                    while (parser.CurrentEventType != ParseEventType.MappingEnd && !parser.End)
                    {
                        var flowKey = parser.ReadScalarAsString();
                        if (flowKey == "guid")
                            guidValue = parser.ReadScalarAsString()?.Trim();
                        else
                            parser.SkipCurrentNode();
                    }
                    parser.Read();
                }
                else
                {
                    parser.SkipCurrentNode();
                    return;
                }

                if (string.IsNullOrEmpty(guidValue))
                    return;

                // An asset type this process never loads ([ClientOnly] on a dedicated server: textures, sounds): no stub,
                // nothing to resolve, the field reads null (a server build does not even hold the asset)
                if (!Engine.RunsHere(field.Type))
                    return;

                // Always create stub + collect deferred reference
                try
                {
                    var stub = (Asset)Activator.CreateInstance(field.Type);
                    stub.Guid = guidValue;
                    field.SetValue(parent, stub);

                    DeferredRefs.Add(new DeferredAssetRef
                    {
                        Parent = parent,
                        Field = field,
                        ListIndex = -1,
                        Guid = guidValue,
                        AssetType = field.Type
                    });
                    Record(parent, new Op { Kind = OpKind.AssetStub, Field = field, Value = guidValue, Type = field.Type });
                }
                catch { }

                return;
            }

            // ── Nested [Serializable] ──
            if (field.Type.HasAttribute<SerializableAttribute>(true))
            {
                var value = DeserializeNested(ref parser, field.Type);
                field.SetValue(parent, value);
                if (RecipeOf(value) is { } nested)
                    Record(parent, new Op { Kind = OpKind.Nested, Field = field, Nested = nested });
                return;
            }

            // ── Unhandled ──
            parser.SkipCurrentNode();
        }

        private void DeserializeList(ref YamlParser parser, object parent, Field field, Type type)
        {
            var eltype = GetElementType(field.Type);
            if (eltype == null)
            {
                parser.SkipCurrentNode();
                return;
            }

            // Primitive/converter lists, and enum lists (ints as written; a name is read too)
            _converters.TryGetValue(eltype.FullName!, out var conv);
            if (conv != null || eltype.IsEnum)
            {
                parser.Read(); // SequenceStart

                // Arrays don't support IList.Clear()/Add(), use temp list
                var temp = new List<object>();
                while (parser.CurrentEventType != ParseEventType.SequenceEnd)
                {
                    if (conv != null)
                        temp.Add(conv.Read(ref parser));
                    else if (ReadEnum(ref parser, eltype) is { } member)
                        temp.Add(member);
                }

                parser.Read(); // consume SequenceEnd

                if (field.Type.IsArray)
                {
                    var arr = Array.CreateInstance(eltype, temp.Count);
                    for (int i = 0; i < temp.Count; i++)
                        arr.SetValue(Convert.ChangeType(temp[i], eltype), i);
                    field.SetValue(parent, arr);
                    Record(parent, new Op { Kind = OpKind.PrimitiveArray, Field = field, Type = eltype, Values = temp.ToArray() });
                }
                else
                {
                    var list = (field.GetValue(parent) ?? Activator.CreateInstance(type)) as IList;
                    list!.Clear();
                    foreach (var v in temp) list.Add(v);
                    field.SetValue(parent, list);
                    Record(parent, new Op { Kind = OpKind.PrimitiveList, Field = field, Type = type, Values = temp.ToArray() });
                }
                if (_recording != null && temp.Exists(v => v != null && v is not string && !v.GetType().IsValueType))
                    _recording.Failed = true;
                return;
            }

            // Complex type lists
            if (parser.CurrentEventType != ParseEventType.SequenceStart)
            {
                parser.SkipCurrentNode();
                return;
            }

            var newlist = (field.GetValue(parent) ?? Activator.CreateInstance(type)) as IList;
            newlist!.Clear();
            var items = _recording != null ? new List<object>() : null;   // what the replay adds, element by element

            parser.Read(); // consume SequenceStart

            while (parser.CurrentEventType != ParseEventType.SequenceEnd && !parser.End)
            {
                if (parser.CurrentEventType == ParseEventType.MappingStart)
                {
                    var deserialized = DeserializeNested(ref parser, eltype);
                    if (deserialized != null)
                    {
                        newlist!.Add(deserialized);
                        if (items != null && RecipeOf(deserialized) is { } recipe) items.Add(recipe);
                    }
                }
                else if (parser.CurrentEventType == ParseEventType.Scalar)
                {
                    var scalarValue = parser.ReadScalarAsString();

                    // Asset reference in a list (e.g. List<Texture> with bare GUIDs)
                    if (typeof(Asset).IsAssignableFrom(eltype) && !string.IsNullOrEmpty(scalarValue))
                    {
                        bool isGuid = scalarValue.Length == 32 &&
                            System.Text.RegularExpressions.Regex.IsMatch(scalarValue, "^[0-9a-fA-F]+$");

                        if (isGuid)
                        {
                            // Never loaded in this process (see the single reference): left out of the list, which
                            // code checks by its Count, where a null element would be taken for a take to play
                            if (!Engine.RunsHere(eltype))
                                continue;

                            // Always create stub + collect deferred reference
                            var stub = (Asset)Activator.CreateInstance(eltype);
                            stub.Guid = scalarValue;
                            int idx = newlist!.Count;
                            newlist.Add(stub);

                            DeferredRefs.Add(new DeferredAssetRef
                            {
                                Parent = newlist,
                                Field = null,
                                ListIndex = idx,
                                Guid = scalarValue,
                                AssetType = eltype
                            });
                            items?.Add(new AssetItem(eltype, scalarValue));
                            continue;
                        }
                    }

                    // Polymorphic: scalar is a type name tag, followed by a mapping
                    var fullName = ExpandTypeName(scalarValue);
                    var serializedType = Reflector.GetType(fullName);

                    if (serializedType != null && eltype.IsAssignableFrom(serializedType))
                    {
                        var deserialized = DeserializeNested(ref parser, serializedType);
                        if (deserialized != null)
                        {
                            newlist!.Add(deserialized);
                            if (items != null && RecipeOf(deserialized) is { } recipe) items.Add(recipe);
                        }
                    }
                }
                else
                {
                    parser.Read(); // skip unexpected events
                }
            }

            parser.Read(); // consume SequenceEnd

            field.SetValue(parent, newlist);
            if (items != null)
                Record(parent, new Op { Kind = OpKind.List, Field = field, Type = type, Items = items });
        }

        // ── Helpers ───────────────────────────────────────────────

        /// <summary>An enum list's element: its number, or its name in a hand-written file; null (left out) when neither.</summary>
        private static object ReadEnum(ref YamlParser parser, Type type)
        {
            var text = parser.ReadScalarAsString();
            if (int.TryParse(text, out var number)) return Enum.ToObject(type, number);
            return Enum.TryParse(type, text, true, out var named) ? named : null;
        }

        private void WriteFieldName(Field field, Type valueType, ref Utf8YamlEmitter emitter)
        {
            emitter.WriteString(field.Name);

            // Tag polymorphic fields so deserializer knows the concrete type
            if (valueType != field.Type)
            {
                var shortName = ShortenTypeName(valueType.FullName!);
                emitter.SetTag($"!{shortName}");
            }
        }

        private static Type GetElementType(Type listType)
        {
            if (listType.HasElementType)
                return listType.GetElementType();
            if (listType.GenericTypeArguments.Length > 0)
                return listType.GenericTypeArguments[0];
            if (listType.BaseType?.GenericTypeArguments.Length > 0)
                return listType.BaseType.GenericTypeArguments[0];
            return null;
        }

        /// <summary>
        /// Strip all namespace parts for Freefall types, keeping just the class name.
        /// "Freefall.Graphics.StaticMesh" → "StaticMesh"
        /// </summary>
        private static string ShortenTypeName(string fullName)
        {
            if (fullName.StartsWith("Freefall."))
            {
                var lastDot = fullName.LastIndexOf('.');
                return lastDot >= 0 ? fullName[(lastDot + 1)..] : fullName;
            }
            return fullName;
        }

        /// <summary>
        /// Expand a shortened type name back to full.
        /// "Components.Transform" → "Freefall.Components.Transform"
        /// </summary>
        private static string ExpandTypeName(string name)
        {
            if (name.StartsWith("!"))
                name = name.Substring(1);

            // Already fully qualified
            if (name.StartsWith("Freefall."))
                return name;

            // "Components.Transform" → try "Freefall.Components.Transform"
            var fqn = "Freefall." + name;
            if (Reflector.GetType(fqn) != null)
                return fqn;

            // A full name outside Freefall's namespaces, as the writer left it: a project type in its own namespace, or a
            // nested class ("WorkNode+State", a world cells record's kept state)
            if (Reflector.GetType(name) != null)
                return name;

            // Simple name like "StaticMesh" → scan all assemblies
            var type = Reflector.FindTypeBySimpleName(name);
            if (type != null)
                return type.FullName!;

            return fqn; // fallback
        }
    }
}
