using System;
using System.Numerics;
using System.Collections.Generic;
using Freefall.Assets;
using Vortice.Direct3D12;
using Vortice.Direct3D12.Shader;
using Vortice.DXGI;
using Vortice.Mathematics;

namespace Freefall.Graphics
{
    /// <summary>
    /// Material texture indices + scalar properties for bindless lookup — matches HLSL MaterialData (96 bytes)
    /// </summary>
    public struct MaterialData
    {
        public uint AlbedoIdx;
        public uint NormalIdx;
        public uint RoughnessIdx;
        public uint MetallicIdx;
        public uint EmissiveIdx;
        public uint AOIdx;
        public uint DetailNormalIdx;
        public uint DetailMaskIdx;
        public Vector2 DetailTiling;
        public Vector2 DetailOffset;
        public Vector3 EmissiveColor;
        public float EmissiveIntensity;
        public Vector3 Tint;            // multiplies the albedo map (Material "Tint", default white)
        public uint SettingsBufferIdx;  // the raw buffer of every material's effect settings (Material.SettingsStride bytes at its MaterialID); was padding
        public float BlendRadius;       // Material "BlendRadius": the mesh blending's reach from a seam (MeshBlendPass), 0 = never
        public Vector3 MaterialPad;

        /// <summary>
        /// Texture slot names derived from this struct's fields (strips "Idx" suffix).
        /// E.g. "AlbedoIdx" → "Albedo", "NormalIdx" → "Normal", etc.
        /// </summary>
        public static readonly string[] TextureSlotNames =
            typeof(MaterialData).GetFields()
                .Where(f => f.Name.EndsWith("Idx"))
                .Select(f => f.Name[..^3])
                .ToArray();
    }

    /// <summary>
    /// Base class for material scalar properties exposed in the inspector.
    /// Same pattern as TextureEffectParameter — the inspector reads the Value property.
    /// </summary>
    public abstract class MaterialProperty
    {
        public string Name { get; set; }
        public Material Material { get; set; }
        public abstract Type ValueType { get; }

        /// <summary>What it does (an effect's "-- text" after its default); null for none.</summary>
        public string? Description { get; set; }

        /// <summary>The range of a number the inspector shows as a slider (an effect's "[min, max]"); null for a plain field.</summary>
        public System.Numerics.Vector2? Range { get; set; }

        /// <summary>Take the value of a property of the same type (a clone, or the same setting before a rebuild).</summary>
        public abstract void CopyFrom(MaterialProperty other);

        /// <summary>
        /// Parse a string value and set this property. Used by MaterialLoader.
        /// </summary>
        public abstract bool TryParseAndSet(string text);

        /// <summary>
        /// Format this property's current value as a YAML-compatible string.
        /// Returns null if the value is at its default.
        /// </summary>
        public abstract string FormatValue();

        /// <summary>
        /// Restore the default value. Used when a hot-reloaded definition no longer sets this property.
        /// </summary>
        public abstract void ResetToDefault();
    }

    /// <summary>
    /// Typed material property. Setter calls back to Material to update MaterialData on GPU.
    /// </summary>
    public class MaterialProperty<T> : MaterialProperty where T : struct
    {
        private T _value;
        private T _defaultValue;
        private Action<Material, T> _apply;

        public override Type ValueType => typeof(T);

        public T Value
        {
            get => _value;
            set
            {
                _value = value;
                _apply?.Invoke(Material, value);
            }
        }

        public MaterialProperty(string name, Material mat, T defaultValue, Action<Material, T> apply)
        {
            Name = name;
            Material = mat;
            _value = defaultValue;
            _defaultValue = defaultValue;
            _apply = apply;
        }

        public override bool TryParseAndSet(string text)
        {
            if (!Serialization.YAMLConverterHelper.TryParse<T>(text, out var result))
                return false;
            Value = result;
            return true;
        }

        public override string FormatValue()
        {
            if (EqualityComparer<T>.Default.Equals(_value, _defaultValue))
                return null;
            return Serialization.YAMLConverterHelper.Format(_value);
        }

        public override void ResetToDefault() => Value = _defaultValue;

        public override void CopyFrom(MaterialProperty other)
        {
            if (other is MaterialProperty<T> same) Value = same.Value;
        }
    }

    
    /// <summary>
    /// Maps a shader pass to a RenderPass enum (Apex pattern)
    /// </summary>
    /// <summary>A material property that names an asset (saved as its GUID, shown as an asset field).</summary>
    public class MaterialAssetProperty<T> : MaterialProperty where T : Asset
    {
        private T? _value;
        private readonly Action<Material, T?> _apply;

        public override Type ValueType => typeof(T);

        public T? Value
        {
            get => _value;
            set
            {
                if (ReferenceEquals(_value, value)) return;
                _value = value;
                _apply?.Invoke(Material, value);
            }
        }

        public MaterialAssetProperty(string name, Material mat, Action<Material, T?> apply)
        {
            Name = name;
            Material = mat;
            _apply = apply;
        }

        public override bool TryParseAndSet(string text)
        {
            text = text?.Trim() ?? "";
            if (text.Length == 0) { Value = null; return true; }
            var asset = Engine.Assets.LoadByGuid<T>(text);
            if (asset == null) return false;
            Value = asset;
            return true;
        }

        public override string FormatValue() => _value != null && !string.IsNullOrEmpty(_value.Guid) ? _value.Guid : null!;

        public override void ResetToDefault() => Value = null;

        public override void CopyFrom(MaterialProperty other)
        {
            if (other is MaterialAssetProperty<T> same) Value = same.Value;
        }
    }

    public class ShaderPass
    {
        /// <summary>A pass whose name is no RenderPass (e.g. the terrain's "DepthPrepass"): selected by name only.</summary>
        public const RenderPass NamedOnly = (RenderPass)(-1);

        public RenderPass RenderPass;
        public EffectPass EffectPass = null!;
        public int Index;
    }

    /// <summary>
    /// Parses technique passes and maps them to RenderPass enum by name (Apex pattern)
    /// </summary>
    public class SubShader
    {
        public List<ShaderPass> ShaderPasses = new();

        public SubShader(EffectTechnique technique)
        {
            for (int i = 0; i < technique.Passes.Count; i++)
            {
                var pass = technique.Passes[i];
                // An unknown name used to parse to default(RenderPass) = Shadow, and got the shadow PSO overrides.
                // "<Pass>_<variant>" (Shadow_Holes) is a variant of that pass: it gets the pass' PSO state, and only a
                // renderer that asks for it by name draws with it (SetPass(RenderPass) finds the plain one first).
                var passName = pass.Name;
                int variant = passName.IndexOf('_');
                if (variant > 0) passName = passName[..variant];
                if (!Enum.TryParse<RenderPass>(passName, out var type))
                    type = ShaderPass.NamedOnly;

                ShaderPasses.Add(new ShaderPass
                {
                    EffectPass = pass,
                    RenderPass = type,
                    Index = i
                });
            }
        }
    }

    [CreateAsset("Material")]
    public partial class Material : Asset, IDisposable
    {
        // The pipeline states are the effect's, one per pass (EffectPipelines: every material of an effect draws with
        // the same ones, made once on a worker). Only a material made from a pipeline state of its own has one here.
        private PipelineState? _customPipeline;
        private bool _isFullscreenPass = false; // Skip wireframe for post-process passes

        /// <summary>While set, <see cref="Apply(ID3D12GraphicsCommandList, GraphicsDevice, MaterialBlock?)"/> binds a
        /// Shadow pass's sky capture variant (SkyCapture.Render sets it around its draws).</summary>
        internal static bool SkyCaptureRaster;

        private static readonly RasterizerDescription SkyCaptureRasterizer = new(CullMode.None, FillMode.Solid)
        {
            DepthBias = 0,
            SlopeScaledDepthBias = 1.0f,
            DepthBiasClamp = 0.0005f,   // of the capture's depth range (~300-450 m): at most ~0.2 m
        };
        private Dictionary<string, ConstantBuffer> _constantBuffers = new();
        private Dictionary<string, Texture> _textures = new();
        private List<TextureEffectParameter> _textureParameters = new();
        private List<MaterialProperty> _materialProperties = new();
        // The effect's own settings (Effect.MaterialParams), writing into this material's block of the settings buffer
        private readonly List<MaterialProperty> _effectProperties = new();
        // Its texture settings (TextureRef): slots like the MaterialData ones, writing the texture's bindless index
        private readonly List<TextureEffectParameter> _effectTextureParameters = new();
        private readonly Dictionary<string, MaterialParamDesc> _effectTextureSettings = new();

        // An effect that declares settings ("//=" in its struct Settings) reads those, not MaterialData
        private bool HasOwnSettings => _effect?.MaterialParams.Count > 0;
        
        /// <summary>
        /// Read-only access to texture bindings (slot name → Texture).
        /// Used by MaterialSerializer for YAML serialization.
        /// </summary>
        public IReadOnlyDictionary<string, Texture> Textures => _textures;
        
        /// <summary>
        /// Texture parameters for inspector binding, writing back through SetTexture(). Normally the MaterialData
        /// slots (Albedo, Normal, ...); for an effect that declares its own settings, its texture settings
        /// (<c>TextureRef Name; //= Gray</c>), which write the texture's bindless index into the settings block.
        /// </summary>
        public IReadOnlyList<TextureEffectParameter> TextureParameters => HasOwnSettings ? _effectTextureParameters : _textureParameters;
        
        /// <summary>
        /// Scalar material properties for inspector binding and the .mat "Parameters". Normally the MaterialData
        /// ones (Tint, emissive, detail), each writing to MaterialData on change. An effect that declares its own
        /// settings ("//=" in its struct Settings, Effect.MaterialParams) gets those instead: it does not read
        /// MaterialData; its settings are written into the material's block of the settings buffer (WriteSetting).
        /// </summary>
        public IReadOnlyList<MaterialProperty> MaterialProperties => HasOwnSettings ? _effectProperties : _materialProperties;

        /// <summary>A material property by name, or null.</summary>
        public MaterialProperty? GetProperty(string name)
        {
            foreach (var p in MaterialProperties)
                if (p.Name == name) return p;
            return null;
        }

        /// <summary>
        /// Set a material property by name (an effect setting or a MaterialData one). False if there is none of
        /// that name and type. This changes the material for everything drawn with it; a value for one object
        /// is per-object data (the effect's struct Instance, PersistentRenderer.SetInstance).
        /// </summary>
        public bool SetProperty<T>(string name, T value) where T : struct
        {
            if (GetProperty(name) is not MaterialProperty<T> p) return false;
            p.Value = value;
            return true;
        }
        
        // Material ID indirection system
        public int MaterialID { get; private set; }
        private static int _nextMaterialID = 0;
        private static List<MaterialData> _allMaterials = new();
        private static readonly Lock _materialIdLock = new();
        private static ID3D12Resource? _materialsBuffer;
        private static IntPtr _materialsBufferPtr;
        private static bool _materialsBufferDirty = true;
        
        // SubShaders parsed from Effect techniques (Apex pattern)
        private readonly List<SubShader> _subShaders = new();
        
        public PipelineState? PipelineState
        {
            get
            {
                if (_customPipeline != null) return _customPipeline;
                var set = _effect?.Pipelines.Ready;
                if (set == null || set.Solid.Length == 0) return null;
                return set.Solid[(uint)Pass < (uint)set.Solid.Length ? Pass : 0];
            }
        }
        public IEnumerable<ConstantBuffer> ConstantBuffers => _constantBuffers.Values;
        private Effect _effect;
        public Effect Effect
        {
            get => _effect;
            set
            {
                // During construction or plain assignment: just set reference
                if (!_built)
                {
                    _effect = value;
                    return;
                }
                // Live swap: rebuild PSOs
                if (value != null && value != _effect)
                    SetEffect(value);
            }
        }

        // Set once constructed: assigning Effect then swaps it (SetEffect). Not "has pipeline states": a material
        // of a project effect that does not compile has none, and must still be able to change to another effect.
        private bool _built;
        
        // Pass/Technique selection (Apex pattern)
        public int Pass { get; set; } = 0;
        public int Technique { get; set; } = 0;
        
        public List<ShaderPass> GetPasses() => _subShaders.Count > Technique ? _subShaders[Technique].ShaderPasses : new();

        /// <summary>True if the active pass has Hull+Domain shaders (requires patch topology).</summary>
        public bool HasTessellation
        {
            get
            {
                var passes = GetPasses();
                if (Pass < passes.Count)
                    return passes[Pass].EffectPass.HullShader != null;
                return false;
            }
        }
        
        /// <summary>
        /// Set active pass by RenderPass enum (Apex pattern)
        /// </summary>
        public void SetPass(RenderPass pass)
        {
            int i = 0;
            foreach (var p in GetPasses())
            {
                if (p.RenderPass == pass)
                {
                    Pass = i;
                    return;
                }
                i++;
            }
        }

        /// <summary>
        /// Set active pass by name (for non-enum passes like "ShadowSinglePass")
        /// </summary>
        public void SetPass(string name)
        {
            int i = 0;
            foreach (var p in GetPasses())
            {
                if (p.EffectPass.Name == name)
                {
                    Pass = i;
                    return;
                }
                i++;
            }
        }
        
        public RenderPass GetPass(int index) => GetPasses()[index].RenderPass;
        
        /// <summary>
        /// Check if material has a specific render pass defined
        /// </summary>
        public bool HasPass(RenderPass pass)
        {
            foreach (var p in GetPasses())
            {
                if (p.RenderPass == pass) return true;
            }
            return false;
        }

        /// <summary>
        /// Whether the effect's pass for <paramref name="pass"/> tests depth: what draws over everything (a gizmo's Forward
        /// pass) does not, and the Hi-Z culling a pass's frustum may carry must not hide it (CommandBuffer.Execute).
        /// </summary>
        public bool TestsDepth(RenderPass pass)
        {
            foreach (var p in GetPasses())
            {
                if (p.RenderPass != pass) continue;
                var state = p.EffectPass.RenderState ?? _effect?.RenderState;
                return state == null || (state.DepthTest && state.DepthFunc != "Always");
            }
            return true;
        }

        /// <summary>Whether the effect has a pass of this name (named passes, e.g. "DepthPrepass").</summary>
        public bool HasPass(string name)
        {
            foreach (var p in GetPasses())
            {
                if (p.EffectPass.Name == name) return true;
            }
            return false;
        }
        
        private Dictionary<string, int> _textureSlots = new();

        /// <summary>
        /// Parameterless constructor for deferred asset stub creation.
        /// Stubs only carry a GUID for later resolution — they are never used for rendering.
        /// </summary>
        public Material() { }

        public Material(Effect effect) : this(effect, Freefall.Engine.Device) { }

        public Material(Effect effect, GraphicsDevice device)
        {
            // Assign unique MaterialID (only once per Material lifetime)
            lock (_materialIdLock)
            {
                MaterialID = _nextMaterialID++;
                _allMaterials.Add(new MaterialData
                {
                    EmissiveColor = Vector3.One,
                    EmissiveIntensity = DefaultEmissiveNits,
                    Tint = Vector3.One,
                    SettingsBufferIdx = _settingsBufferBindlessIndex,
                });
                _materialsBufferDirty = true;
            }
            
            InitMaterialProperties();
            InitFromEffect(effect, device);
            InitEffectProperties();

            lock (_liveMaterials) _liveMaterials.Add(new WeakReference<Material>(this));
            _built = true;
        }

        /// <summary>
        /// The effect's own settings as material properties. Settings that keep their name and type keep
        /// their value when the effect changes or is recompiled; new ones start at their default.
        /// </summary>
        private void InitEffectProperties()
        {
            var before = new Dictionary<string, MaterialProperty>();
            foreach (var p in _effectProperties) before[p.Name] = p;
            _effectProperties.Clear();
            _effectTextureParameters.Clear();
            _effectTextureSettings.Clear();
            if (_effect == null) return;

            foreach (var desc in _effect.MaterialParams)
            {
                string name = desc.Name;
                int at = desc.Offset;

                // A texture: a slot (saved under Textures:, like the MaterialData ones) whose bindless index goes
                // into the block; the default texture until one is set
                if (desc.IsTexture)
                {
                    _effectTextureSettings[name] = desc;
                    _textures.TryGetValue(name, out var assigned);
                    WriteSetting(at, SettingIndex(desc, assigned));
                    var slot = new TextureEffectParameter { Name = name, Material = this };
                    slot.Value = assigned;    // its setter calls SetTexture, which is fine: the setting is known
                    _effectTextureParameters.Add(slot);
                    continue;
                }

                MaterialProperty? prop = desc.Type switch
                {
                    "float" => new MaterialProperty<float>(name, this, desc.At(0),
                        (m, v) => m.WriteSetting(at, v)),
                    "float2" => new MaterialProperty<Vector2>(name, this, new Vector2(desc.At(0), desc.At(1)),
                        (m, v) => m.WriteSetting(at, v)),
                    "float4" => new MaterialProperty<Vector4>(name, this, new Vector4(desc.At(0), desc.At(1), desc.At(2), desc.At(3)),
                        (m, v) => m.WriteSetting(at, v)),
                    "float3" when desc.IsColor => new MaterialProperty<Color3>(name, this, new Color3(desc.At(0, 1f), desc.At(1, 1f), desc.At(2, 1f)),
                        (m, v) => m.WriteSetting(at, v.ToVector3())),
                    "float3" => new MaterialProperty<Vector3>(name, this, new Vector3(desc.At(0), desc.At(1), desc.At(2)),
                        (m, v) => m.WriteSetting(at, v)),
                    "int" => new MaterialProperty<int>(name, this, (int)desc.At(0),
                        (m, v) => m.WriteSetting(at, v)),
                    "uint" => new MaterialProperty<int>(name, this, (int)desc.At(0),
                        (m, v) => m.WriteSetting(at, (uint)Math.Max(v, 0))),
                    "bool" => new MaterialProperty<bool>(name, this, desc.At(0) != 0f,
                        (m, v) => m.WriteSetting(at, v ? 1u : 0u)),   // an HLSL bool is 4 bytes
                    _ => null,
                };
                if (prop == null) continue;

                prop.Description = desc.Description;
                if (desc.Min is float lo && desc.Max is float hi) prop.Range = new Vector2(lo, hi);
                prop.ResetToDefault();                                    // writes the default into the cbuffer
                if (before.TryGetValue(name, out var old)) prop.CopyFrom(old);
                _effectProperties.Add(prop);
            }
            // Not the effect's: the mesh blending's, which every material has (BlendProperty)
            if (HasOwnSettings && !_effectProperties.Exists(p => p.Name == "BlendRadius"))
                _effectProperties.Add(BlendProperty);
            if (HasOwnSettings && !_effectProperties.Exists(p => p.Name == "Decorator"))
            {
                _effectProperties.Add(DecoratorProperty);
                _effectProperties.Add(DecoratorCoverageProperty);
            }
        }

        // ── Effect settings on the GPU ──
        // Every material's effect settings (Effect.MaterialParams) sit in one raw buffer, SettingsStride bytes at
        // MaterialID * SettingsStride, which shaders load by the instance's MaterialID (MaterialData.SettingsBufferIdx
        // names the buffer). Not a per-material constant buffer: draws are batched by effect (BatchKey), and a batch
        // binds the constant buffers of the first material it met, so every other material would draw with its
        // settings (found 2026-10-16: every bindstone tube drew with one material's noise and pulse).
        public const int SettingsStride = 256;
        private static byte[] _settingsData = new byte[SettingsStride * 64];
        private static bool _settingsDirty = true;
        private static ID3D12Resource? _settingsBuffer;
        private static IntPtr _settingsBufferPtr;
        private static uint _settingsBufferBindlessIndex;
        private static int _settingsBufferCapacity;

        // An effect setting into this material's block of the settings buffer
        private unsafe void WriteSetting<T>(int offset, T value) where T : unmanaged
        {
            if (offset < 0 || offset + sizeof(T) > SettingsStride) return;
            lock (_materialIdLock)
            {
                int at = MaterialID * SettingsStride + offset;
                if (at + sizeof(T) > _settingsData.Length)
                    Array.Resize(ref _settingsData, Math.Max(_settingsData.Length * 2, (MaterialID + 1) * SettingsStride));
                System.Runtime.InteropServices.MemoryMarshal.Write(_settingsData.AsSpan(at), in value);
                _settingsDirty = true;
            }
        }

        // The settings buffer: grown with the materials buffer, uploaded when a setting changed. Its bindless index
        // never changes once made; every MaterialData carries it.
        private static void BindSettingsBuffer(GraphicsDevice device, int capacity)
        {
            bool fixIndices = false;
            if (_settingsBuffer == null || capacity > _settingsBufferCapacity)
            {
                int bytes = capacity * SettingsStride;
                if (_settingsBuffer != null) device.DeferDispose(_settingsBuffer);
                _settingsBuffer = device.CreateCommittedResource(
                    new HeapProperties(HeapType.Upload),
                    HeapFlags.None,
                    ResourceDescription.Buffer((ulong)bytes),
                    ResourceStates.GenericRead);
                unsafe
                {
                    void* ptr;
                    _settingsBuffer.Map(0, null, &ptr);
                    _settingsBufferPtr = (IntPtr)ptr;
                }
                if (_settingsBufferBindlessIndex == 0)
                {
                    _settingsBufferBindlessIndex = device.AllocateBindlessIndex();
                    fixIndices = true;
                }
                device.CreateRawBufferSRV(_settingsBuffer, (uint)(bytes / 4), _settingsBufferBindlessIndex);
                _settingsBufferCapacity = capacity;
                _settingsDirty = true;
            }

            lock (_materialIdLock)
            {
                if (fixIndices)
                {
                    var all = System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_allMaterials);
                    for (int i = 0; i < all.Length; i++) all[i].SettingsBufferIdx = _settingsBufferBindlessIndex;
                    _materialsBufferDirty = true;
                }
                if (_settingsDirty)
                {
                    int count = Math.Min(_settingsData.Length, _settingsBufferCapacity * SettingsStride);
                    unsafe
                    {
                        fixed (byte* src = _settingsData)
                            Buffer.MemoryCopy(src, (void*)_settingsBufferPtr, _settingsBufferCapacity * SettingsStride, count);
                    }
                    _settingsDirty = false;
                }
            }
        }
        
        private void InitMaterialProperties()
        {
            _materialProperties.Clear();
            // Colour-matches a texture to the scene without editing the file: a pack's grey-teal leaves pulled to
            // green, a too-bright bark darkened (like TerrainLayer.Tint). Unity packs often got this from _Color.
            _materialProperties.Add(new MaterialProperty<Color3>("Tint", this, new Color3(1f, 1f, 1f),
                (m, v) => m.UpdateMaterialScalar((ref MaterialData d) => d.Tint = v.ToVector3())));
            _materialProperties.Add(new MaterialProperty<Color3>("EmissiveColor", this, new Color3(),
                (m, v) => m.UpdateMaterialScalar((ref MaterialData d) => d.EmissiveColor = v.ToVector3())));
            // Luminance of the emissive map's white in nits (cd/m²); light sources seen directly are pre-exposed by
            // Atmosphere.EmissiveExposure (gbuffer.fx). A lit window ~5-50, lantern glass ~15000, coals ~25000
            _materialProperties.Add(new MaterialProperty<float>("EmissiveIntensity", this, DefaultEmissiveNits,
                (m, v) => m.SetEmissiveIntensity(v)));
            // Lamp glass: glows only while lamps are lit (Daylight.Lamps), like a PointLight.OnlyWhenDark
            _materialProperties.Add(new MaterialProperty<bool>("EmissiveWhenDark", this, false,
                (m, v) => m.SetEmissiveWhenDark(v)));
            _materialProperties.Add(new MaterialProperty<Vector2>("DetailTiling", this, Vector2.Zero,
                (m, v) => m.UpdateMaterialScalar((ref MaterialData d) => d.DetailTiling = v)));
            _materialProperties.Add(new MaterialProperty<Vector2>("DetailOffset", this, Vector2.Zero,
                (m, v) => m.UpdateMaterialScalar((ref MaterialData d) => d.DetailOffset = v)));
            _materialProperties.Add(BlendProperty);
            _materialProperties.Add(DecoratorProperty);
            _materialProperties.Add(DecoratorCoverageProperty);
        }

        private float _blendRadius;
        private static int s_blendingMaterials;
        private MaterialProperty<float>? _blendProperty;

        // Mesh blending (MeshBlendPass): every material has it, whatever its effect, since no shader of the material reads
        // it: listed after an effect's own settings too (InitEffectProperties), so the .mat, the inspector and the editor's
        // commands reach it either way. One object kept across rebuilds, so its value stays
        private MaterialProperty<float> BlendProperty => _blendProperty ??= new MaterialProperty<float>("BlendRadius", this, 0f, (m, v) =>
        {
            float radius = Math.Max(0f, v);
            if ((radius > 0f) != (m._blendRadius > 0f))
                System.Threading.Interlocked.Add(ref s_blendingMaterials, radius > 0f ? 1 : -1);
            m._blendRadius = radius;
            m.UpdateMaterialScalar((ref MaterialData d) => d.BlendRadius = radius);
        })
        {
            Description = "Metres from where this mesh cuts into the ground or another mesh over which it takes on that surface's look (albedo, normal, roughness, AO), so the cut reads as a soft join. Against a surface without one (the terrain) it takes all of that look at the seam; two that both have one meet half way. 0 = a hard cut",
            Range = new Vector2(0f, 4f),
        };

        /// <summary>
        /// The mesh blending's reach from a seam (metres; the "BlendRadius" property, MeshBlendPass). 0 = this material's
        /// surfaces keep a hard cut where they meet others.
        /// </summary>
        public float BlendRadius
        {
            get => _blendRadius;
            set => BlendProperty.Value = value;
        }

        // Decorators on materials (DecoSurfaceMap): every material has the two, whatever its effect, as BlendRadius.
        private TerrainDecorator? _decorator;
        private float _decoratorCoverage = 1f;
        private static int s_decoratedMaterials;
        private static readonly HashSet<Material> s_decorated = new();
        private MaterialAssetProperty<TerrainDecorator>? _decoratorProperty;
        private MaterialProperty<float>? _decoratorCoverageProperty;

        private MaterialAssetProperty<TerrainDecorator> DecoratorProperty => _decoratorProperty ??= new MaterialAssetProperty<TerrainDecorator>("Decorator", this, (m, v) =>
        {
            m._decorator = v;
            lock (s_decorated)
            {
                if (v != null) s_decorated.Add(m); else s_decorated.Remove(m);
                System.Threading.Volatile.Write(ref s_decoratedMaterials, s_decorated.Count);
            }
            m.UpdateDecoClass();
            // the terrains take it into the decorators they render (TerrainRenderer.RefreshDecoratorPalette)
            DecoratorsChanged?.Invoke();
        })
        {
            Description = "A terrain decorator (grass, flowers, pebbles) that grows on every surface drawn with this material, as it grows on the terrain where a stamp puts it: a lawn that is a mesh. The surface is found from straight above round the camera (25 cm), so it grows on what faces up, one layer deep. Empty = nothing grows",
        };

        private MaterialProperty<float> DecoratorCoverageProperty => _decoratorCoverageProperty ??= new MaterialProperty<float>("DecoratorCoverage", this, 1f, (m, v) =>
            { m._decoratorCoverage = Math.Clamp(v, 0f, 1f); if (m._decorator != null) m.UpdateDecoClass(); })
        {
            Description = "How densely the Decorator grows on this material's surfaces: 1 = as on terrain a stamp covers in full; density falls with the cube of it, as a stamp's coverage does",
            Range = new Vector2(0f, 1f),
        };

        // A decorated material's draws carry one of four bits (DrawBucket.DecoSurfaceBits), a bit per decorator and
        // coverage: draws are batched by effect, so the decoration surface map cannot pick a material's batches and
        // has the cull keep a bit's instances instead. A class stays once given (draws already staged carry its bit).
        private static readonly (TerrainDecorator decorator, uint cover)[] s_decoClasses = new (TerrainDecorator, uint)[4];
        private static int s_decoClassCount;
        private uint _decoSurfaceBit;

        /// <summary>The bit this material's draws carry for the decoration surface map (0 = it grows nothing).</summary>
        public uint DecoSurfaceBit => _decoSurfaceBit;

        /// <summary>The decorator and coverage (0..255) of a class of decorated materials, bit 0x01000000 &lt;&lt; index; null past the last.</summary>
        public static (TerrainDecorator decorator, uint cover)? DecoClass(int index)
        {
            lock (s_decorated) return index < s_decoClassCount ? s_decoClasses[index] : null;
        }

        private void UpdateDecoClass()
        {
            uint bit = 0;
            if (_decorator != null)
            {
                uint cover = (uint)Math.Clamp((int)MathF.Round(_decoratorCoverage * 255f), 0, 255);
                lock (s_decorated)
                {
                    int at = -1;
                    for (int i = 0; i < s_decoClassCount; i++)
                        if (ReferenceEquals(s_decoClasses[i].decorator, _decorator) && s_decoClasses[i].cover == cover) at = i;
                    if (at < 0 && s_decoClassCount < s_decoClasses.Length)
                    {
                        at = s_decoClassCount++;
                        s_decoClasses[at] = (_decorator, cover);
                    }
                    if (at >= 0) bit = 0x01000000u << at;
                    else Debug.LogWarning("Material", $"'{Name}': its Decorator is not grown: {s_decoClasses.Length} different pairs of decorator and coverage are in use already");
                }
            }
            if (bit == _decoSurfaceBit) return;
            _decoSurfaceBit = bit;
            EffectChanged?.Invoke(this);        // draws staged with the old bit are staged again
        }

        /// <summary>The terrain decorator that grows on this material's surfaces (the "Decorator" property), or none.</summary>
        public TerrainDecorator? Decorator
        {
            get => _decorator;
            set => DecoratorProperty.Value = value;
        }

        /// <summary>How densely <see cref="Decorator"/> grows (0..1, the "DecoratorCoverage" property).</summary>
        public float DecoratorCoverage
        {
            get => _decoratorCoverage;
            set => DecoratorCoverageProperty.Value = value;
        }

        /// <summary>How many materials have a <see cref="Decorator"/>: the decoration surface map is not drawn while none has.</summary>
        public static int DecoratedMaterials => System.Threading.Volatile.Read(ref s_decoratedMaterials);

        /// <summary>The decorators the materials name (a copy), for the terrains' decorator palettes.</summary>
        public static List<TerrainDecorator> MaterialDecorators()
        {
            var o = new List<TerrainDecorator>();
            lock (s_decorated)
                foreach (var m in s_decorated)
                    if (m._decorator != null && !o.Contains(m._decorator)) o.Add(m._decorator);
            return o;
        }

        /// <summary>A material took, changed or dropped its <see cref="Decorator"/>. May come from a loading thread.</summary>
        public static event Action? DecoratorsChanged;

        /// <summary>How many materials have a <see cref="BlendRadius"/>: the mesh blending is skipped while none has.</summary>
        public static int BlendingMaterials => System.Threading.Volatile.Read(ref s_blendingMaterials);

        /// <summary>
        /// Raised after a material's effect was swapped. Persistent (GPU-resident) draws live in
        /// batches keyed by effect and pass, so renderers using the material re-register.
        /// </summary>
        public static event Action<Material>? EffectChanged;

        /// <summary>
        /// Change the Effect on an existing material at runtime.
        /// Disposes old PSOs/CBs and rebuilds with the new Effect.
        /// Preserves existing texture bindings.
        /// </summary>
        public void SetEffect(Effect effect)
        {
            if (effect == null || effect == Effect) return;

            // Release the old GPU state deferred, as RebuildFromEffect does: frames in flight may still use it. The
            // pipeline states are the effects' (EffectPipelines)
            var device = Freefall.Engine.Device;
            foreach (var cb in _constantBuffers.Values) device.DeferDispose(cb);
            _constantBuffers.Clear();
            _subShaders.Clear();
            _textureParameters.Clear();
            _textureSlots.Clear();
            _bindlessIndices.Clear();

            // Preserve existing textures — they'll be re-bound after init (the ones held stay held: SetTexture syncs)
            Dictionary<string, Texture> savedTextures;
            lock (OnDemandTextures.Sync)
            {
                savedTextures = new Dictionary<string, Texture>(_textures);
                _textures.Clear();
            }

            InitFromEffect(effect, Freefall.Engine.Device);
            InitEffectProperties();

            // Re-apply saved textures
            foreach (var (slot, tex) in savedTextures)
                SetTexture(slot, tex);
            lock (OnDemandTextures.Sync) SyncHeldTextures();

            EffectChanged?.Invoke(this);

            //Debug.Log($"[Material] Switched '{Name}' to effect '{effect.Name}'");
        }

        // Every effect-based material, so shader hot reload can rebuild their pipeline states
        private static readonly List<WeakReference<Material>> _liveMaterials = new();

        /// <summary>
        /// Rebuild every live material using <paramref name="effect"/> (any instance of its Key: an engine effect's
        /// name, a project effect's GUID) after it was recompiled (ShaderHotReload, EffectLoader). Main thread,
        /// between frames. Returns the count.
        /// </summary>
        internal static int RebuildForEffect(Effect effect)
        {
            var targets = new List<Material>();
            lock (_liveMaterials)
            {
                for (int i = _liveMaterials.Count - 1; i >= 0; i--)
                {
                    if (!_liveMaterials[i].TryGetTarget(out var m)) { _liveMaterials.RemoveAt(i); continue; }
                    if (m._effect != null && m._effect.Key == effect.Key) targets.Add(m);
                }
            }

            foreach (var m in targets)
                m.RebuildFromEffect();
            return targets.Count;
        }

        /// <summary>
        /// Same as SetEffect for an effect whose shaders changed underneath it: new constant buffers (the
        /// effect made its new pipeline states itself, EffectPipelines), keeping textures, bindless indices and
        /// the values already written to the buffers. Old GPU objects may still be referenced by frames in
        /// flight, so they are released deferred.
        /// </summary>
        private void RebuildFromEffect()
        {
            var device = Freefall.Engine.Device;
            var effect = _effect;

            var oldBuffers = new Dictionary<string, ConstantBuffer>(_constantBuffers);

            _constantBuffers.Clear();
            _subShaders.Clear();
            _textureParameters.Clear();
            _textureSlots.Clear();

            InitFromEffect(effect, device);

            foreach (var (name, cb) in _constantBuffers)
            {
                if (oldBuffers.TryGetValue(name, out var oldCb))
                    cb.CopyValuesFrom(oldCb);
            }
            foreach (var cb in oldBuffers.Values) device.DeferDispose(cb);

            // The settings may have changed with the source; known ones keep their values (written again
            // into the new buffer, whose layout may differ from the old one's)
            InitEffectProperties();

            EffectChanged?.Invoke(this);
        }

        /// <summary>
        /// Core initialization: build PSOs, SubShaders, CBs from an Effect.
        /// </summary>
        /// <summary>
        /// Blend "NoColor": every render target bound but none written, for a depth-only pass drawn with the G-buffer
        /// targets still bound (the terrain's depth prepass; the targets' formats must still match the bound ones).
        /// </summary>
        private static BlendDescription NoColorWrites()
        {
            var desc = new BlendDescription { AlphaToCoverageEnable = false, IndependentBlendEnable = false };
            desc.RenderTarget[0] = new RenderTargetBlendDescription
            {
                BlendEnable = false,
                SourceBlend = Blend.One,
                DestinationBlend = Blend.Zero,
                BlendOperation = BlendOperation.Add,
                SourceBlendAlpha = Blend.One,
                DestinationBlendAlpha = Blend.Zero,
                BlendOperationAlpha = BlendOperation.Add,
                RenderTargetWriteMask = ColorWriteEnable.None
            };
            return desc;
        }

        // The deferred renderer's targets, in the order it binds them (DeferredRenderer.CreateRenderTextures):
        // 3-7 = the G-buffer (Albedo, Normals, Data, DepthGBuffer, EntityId, Height, Motion; always all seven bound, a
        // shader with fewer outputs gets no writes to the rest; Motion only from an effect that says MotionVectors=true),
        // 2 = the forward pass (Composite +
        // EntityId), 1 = Composite (forward and post-process passes) or Albedo (transparent G-buffer pass): both
        // R16G16B16A16_Float. A pipeline's formats must match the bound targets'. Until 2026-10-17 the count of 1 and
        // 2 declared R8G8B8A8_UNorm and EntityId R32_Float while the targets are float16 and R32_UInt (undefined in
        // D3D12, reported only by the debug layer). A shader drawing into another target names its format
        // (RenderTargetFormat, e.g. the editor previews' 8-bit thumbnails).
        private static readonly Format[] GBufferFormats =
        {
            Format.R16G16B16A16_Float, Format.R16G16B16A16_SNorm, Format.R8G8B8A8_UNorm,
            Format.R32_Float, Format.R32_UInt, Format.R16G16_Float, Format.R16G16_Float,
        };

        /// <summary>The G-buffer's motion target (DeferredRenderer.Motion): written only by effects with MotionVectors=true.</summary>
        internal const int MotionTarget = 6;

        /// <summary>
        /// The blend state fitted to the bound targets:
        /// - blending off on integer targets (EntityId, R32_UInt): D3D12 rejects a pipeline that blends into one
        ///   (E_INVALIDARG), and Vortice's BlendDescription constructors enable blending on every target, Opaque's
        ///   One/Zero included, so an id is written as it is;
        /// - no writes to the targets past the shader's own count (<paramref name="written"/>): a G-buffer shader with 4
        ///   outputs (grass, the sky) is drawn with all six G-buffer targets bound, so its pipeline names all six.
        /// The other targets keep the blend as it was (each its own copy of target 0's when it was shared).
        /// - the G-buffer's motion target (<see cref="MotionTarget"/>) written, unblended, when the effect says
        ///   MotionVectors=true (<paramref name="motion"/>), whatever its count: grass writes four targets and motion.
        /// </summary>
        private static BlendDescription FitBlendToTargets(BlendDescription blend, Format[] formats, int written, bool motion = false)
        {
            motion &= formats.Length > MotionTarget && ReferenceEquals(formats, GBufferFormats);
            bool integer = false;
            foreach (var f in formats) integer |= IsIntegerFormat(f);
            if (!integer && written >= formats.Length) return blend;

            if (!blend.IndependentBlendEnable)
            {
                var shared = blend.RenderTarget[0];
                for (int i = 1; i < 8; i++)
                    blend.RenderTarget[i] = shared;
                blend.IndependentBlendEnable = true;
            }
            for (int i = 0; i < formats.Length && i < 8; i++)
            {
                var rt = blend.RenderTarget[i];
                if (IsIntegerFormat(formats[i]))
                {
                    rt.BlendEnable = false;
                    rt.LogicOpEnable = false;
                }
                if (motion && i == MotionTarget)
                {
                    rt.BlendEnable = false;
                    rt.LogicOpEnable = false;
                    rt.RenderTargetWriteMask = ColorWriteEnable.All;
                }
                else if (i >= written)
                    rt.RenderTargetWriteMask = ColorWriteEnable.None;
                blend.RenderTarget[i] = rt;
            }
            return blend;
        }

        private static bool IsIntegerFormat(Format f) => f is Format.R32_UInt or Format.R32_SInt or Format.R16_UInt
            or Format.R16_SInt or Format.R8_UInt or Format.R8_SInt or Format.R32G32_UInt or Format.R16G16_UInt
            or Format.R8G8B8A8_UInt or Format.R32G32B32A32_UInt or Format.R16G16B16A16_UInt;

        /// <summary>
        /// Blend "OIT": every target added, colour and alpha (OrderIndependentTransparency's accumulation and moments
        /// targets). Not "Additive": its two-blend constructor is not documented to add the alpha too.
        /// </summary>
        private static BlendDescription AccumulateAll() => new(Blend.One, Blend.One, Blend.One, Blend.One);

        /// <summary>
        /// Blend "OIT" into RenderTargetFormat "OIT": the two accumulation targets added, the reactive mask (the third,
        /// oit.hlsli OITReactive) kept at the largest value written.
        /// </summary>
        private static BlendDescription AccumulateWithReactive()
        {
            var blend = AccumulateAll();
            blend.IndependentBlendEnable = true;
            var reactive = blend.RenderTarget[OITReactiveTarget];
            reactive.BlendOperation = BlendOperation.Max;
            reactive.BlendOperationAlpha = BlendOperation.Max;
            blend.RenderTarget[OITReactiveTarget] = reactive;
            return blend;
        }

        /// <summary>The OIT accumulation's reactive mask target (oit.hlsli OITTargets.Reactive).</summary>
        private const int OITReactiveTarget = 2;

        /// <summary>Blend "Premultiplied": the colour as given plus what its alpha lets through of what is there (vfx_volume.fx).</summary>
        private static BlendDescription Premultiplied() => new(Blend.One, Blend.InverseSourceAlpha, Blend.One, Blend.InverseSourceAlpha);

        private static Format[] TargetFormats(int count, string? overrideFormat)
        {
            // The order-independent transparency's targets (OrderIndependentTransparency, oit.hlsli)
            if (overrideFormat == "OIT")
                return new[] { Format.R16G16B16A16_Float, Format.R16G16B16A16_Float, Format.R8_UNorm };
            if (overrideFormat == "OITMoments")
                return new[] { Format.R32_Float, Format.R32G32B32A32_Float };
            if (overrideFormat != null && count <= 1 && Enum.TryParse<Format>(overrideFormat, true, out var single))
                return new[] { single };
            return count switch
            {
                >= 3 => GBufferFormats,     // the G-buffer pass always binds all six (FitBlendToTargets masks the rest)
                2 => new[] { Format.R16G16B16A16_Float, Format.R32_UInt },
                _ => new[] { Format.R16G16B16A16_Float },
            };
        }

        private void InitFromEffect(Effect effect, GraphicsDevice device)
        {
            //Debug.Log($"[Material] Creating Material for Effect: {effect.Name}");
            _effect = effect;   // not the property: during SetEffect it would swap again
            
            // Populate SubShaders from Effect techniques (Apex pattern)
            foreach (var technique in effect.Techniques)
                _subShaders.Add(new SubShader(technique));
            
            // Create texture parameters for each MaterialData slot
            foreach (var slotName in MaterialData.TextureSlotNames)
            {
                _textures.TryGetValue(slotName, out var tex);
                _textureParameters.Add(new TextureEffectParameter
                {
                    Name = slotName,
                    Material = this,
                    Value = tex
                });
            }

            // A project effect whose first compile failed has no techniques: no pipeline states, no passes, so no
            // draws. Its settings still load and save; it is built when the effect compiles (RebuildForEffect).
            if (effect.Techniques.Count == 0 || effect.Techniques[0].Passes.Count == 0)
                return;

            // The pipeline states are the effect's (EffectPipelines, made on a worker when it was compiled): what a
            // material makes is its constant buffers, from the first pass' reflection
            var first = effect.Techniques[0].Passes[0];
            if (first.VertexShader?.Reflection != null) CreateConstantBuffers(device, first.VertexShader.Reflection);
            if (first.PixelShader?.Reflection != null) CreateConstantBuffers(device, first.PixelShader.Reflection);
            if (first.HullShader?.Reflection != null) CreateConstantBuffers(device, first.HullShader.Reflection);
            if (first.DomainShader?.Reflection != null) CreateConstantBuffers(device, first.DomainShader.Reflection);
            if (first.MeshShader?.Reflection != null) CreateConstantBuffers(device, first.MeshShader.Reflection);
            if (first.AmplificationShader?.Reflection != null) CreateConstantBuffers(device, first.AmplificationShader.Reflection);

            // Detect fullscreen passes (no depth = post-process, don't wireframe)
            _isFullscreenPass = !effect.RenderState.DepthTest && !effect.RenderState.DepthWrite;
        }

        /// <summary>
        /// The pipeline states of <paramref name="technique"/>'s passes under <paramref name="renderState"/>: what every
        /// material of an effect draws with (<see cref="EffectPipelines"/>, which calls this on a worker; the device
        /// makes pipeline states on any thread). A pass whose pipeline state cannot be made gets none (logged) and
        /// draws nothing.
        /// </summary>
        internal static EffectPipelines.Set BuildPipelines(EffectTechnique technique, ShaderRenderState renderState,
            BlendState effectBlend, GraphicsDevice device, string? name)
        {
            var subShader = new SubShader(technique);
            var set = new EffectPipelines.Set(technique.Passes.Count);

            // Render target formats from shader metadata: the deferred renderer's targets for that count
            Format[] rtvFormats = TargetFormats(renderState.RenderTargetCount, renderState.RenderTargetFormat);


            // In bindless, we use the Global Root Signature from the device
            var rootSignature = device.GlobalRootSignature;

            // Input Layout (Bindless = Empty)
            // We fetch vertices manually in VS using SV_VertexID

            // Rasterizer State — use CullMode from shader metadata (FXParser defaults to "Back")
            var cullMode = renderState.CullMode switch
            {
                "None" => CullMode.None,
                "Front" => CullMode.Front,
                _ => CullMode.Back
            };
            var rasterizerDesc = new RasterizerDescription(cullMode, FillMode.Solid);

            // Blend State - use shader metadata, fall back to Effect's property
            BlendDescription blendDesc = renderState.BlendMode switch
            {
                "Additive" => new BlendDescription(Blend.One, Blend.One),
                "AlphaBlend" => BlendDescription.AlphaBlend,
                "Premultiplied" => Premultiplied(),
                _ => effectBlend == BlendState.Additive
                    ? new BlendDescription(Blend.One, Blend.One)
                    : effectBlend == BlendState.AlphaBlend
                        ? BlendDescription.AlphaBlend 
                        : BlendDescription.Opaque
            };

            DepthStencilDescription depthDesc;
            Format depthFormat;
            
            // Parse DepthFunc from shader metadata (default: GreaterEqual for reverse depth)
            var parsedDepthFunc = renderState.DepthFunc switch
            {
                "Less" => ComparisonFunction.Less,
                "LessEqual" => ComparisonFunction.LessEqual,
                "Greater" => ComparisonFunction.Greater,
                "GreaterEqual" => ComparisonFunction.GreaterEqual,
                "Equal" => ComparisonFunction.Equal,
                "Always" => ComparisonFunction.Always,
                "Never" => ComparisonFunction.Never,
                _ => ComparisonFunction.GreaterEqual // Reverse depth default
            };
            
            if (!renderState.DepthTest && !renderState.DepthWrite)
            {
                // No depth (fullscreen quads, post-process)
                depthDesc = DepthStencilDescription.None;
                depthFormat = Format.Unknown;
            }
            else if (!renderState.DepthWrite)
            {
                // Read only (skybox, transparent)
                depthDesc = new DepthStencilDescription
                {
                    DepthEnable = true,
                    DepthWriteMask = DepthWriteMask.Zero,
                    DepthFunc = parsedDepthFunc,
                    StencilEnable = false
                };
                depthFormat = Format.D32_Float;
            }
            else
            {
                // Full depth (standard geometry) — reverse depth: GreaterEqual
                depthDesc = new DepthStencilDescription
                {
                    DepthEnable = true,
                    DepthWriteMask = DepthWriteMask.All,
                    DepthFunc = parsedDepthFunc,
                    StencilEnable = false
                };
                depthFormat = Format.D32_Float;
            }


            var psoDescBase = new GraphicsPipelineStateDescription()
            {
                RootSignature = rootSignature,
                InputLayout = default, 
                RasterizerState = rasterizerDesc,
                BlendState = blendDesc,
                DepthStencilState = depthDesc,
                PrimitiveTopologyType = PrimitiveTopologyType.Triangle,
                RenderTargetFormats = rtvFormats,
                DepthStencilFormat = depthFormat,
                SampleDescription = new SampleDescription(1, 0),
                SampleMask = uint.MaxValue,
                Flags = PipelineStateFlags.None
            };

            // Create PSO for each pass (Apex multi-pass pattern for shadow maps, etc.)
            for (int passIndex = 0; passIndex < technique.Passes.Count; passIndex++)
            {
                var currentPass = technique.Passes[passIndex];
                string passName = $"{name} {currentPass.Name}";

                // Shadow pass overrides (shared by both traditional and mesh shader paths)
                var passType = subShader.ShaderPasses[passIndex].RenderPass;
                var passRtvFormats = rtvFormats;
                int passWritten = currentPass.RenderState?.RenderTargetCount ?? renderState.RenderTargetCount;   // outputs the shader writes
                var passDepthFormat = depthFormat;
                var passDepthDesc = depthDesc;
                var passRasterDesc = rasterizerDesc;
                // The G-buffer's motion target, written by the effect's own colour passes (not a depth-only one)
                bool passMotion = renderState.MotionVectors && currentPass.RenderState?.BlendMode != "NoColor";

                // Per-pass render state override (from SetRenderState() in pass block)
                var passRS = currentPass.RenderState;
                if (passRS != null)
                {
                    // Resolve RT formats for this pass
                    passRtvFormats = TargetFormats(passRS.RenderTargetCount, passRS.RenderTargetFormat);
                    // The OIT accumulation's effects name its two colour targets; OITTargets writes the reactive mask too
                    if (passRS.RenderTargetFormat == "OIT")
                        passWritten = Math.Max(passWritten, passRtvFormats.Length);

                    // Per-pass DepthFunc override (e.g. preview shaders use LessEqual vs reverse depth)
                    var passDepthFunc = parsedDepthFunc;
                    if (passRS.DepthFunc != null)
                    {
                        passDepthFunc = passRS.DepthFunc switch
                        {
                            "Less" => ComparisonFunction.Less,
                            "LessEqual" => ComparisonFunction.LessEqual,
                            "Greater" => ComparisonFunction.Greater,
                            "GreaterEqual" => ComparisonFunction.GreaterEqual,
                            "Equal" => ComparisonFunction.Equal,
                            "Always" => ComparisonFunction.Always,
                            "Never" => ComparisonFunction.Never,
                            _ => parsedDepthFunc
                        };
                    }

                    // Resolve depth stencil for this pass
                    if (!passRS.DepthTest && !passRS.DepthWrite)
                    {
                        passDepthDesc = DepthStencilDescription.None;
                        passDepthFormat = Format.Unknown;
                    }
                    else if (!passRS.DepthWrite)
                    {
                        passDepthDesc = new DepthStencilDescription
                        {
                            DepthEnable = true,
                            DepthWriteMask = DepthWriteMask.Zero,
                            DepthFunc = passDepthFunc,
                            StencilEnable = false
                        };
                        passDepthFormat = Format.D32_Float;
                    }
                    else
                    {
                        passDepthDesc = new DepthStencilDescription
                        {
                            DepthEnable = true,
                            DepthWriteMask = DepthWriteMask.All,
                            DepthFunc = passDepthFunc,
                            StencilEnable = false
                        };
                        passDepthFormat = Format.D32_Float;
                    }
                }

                // Per-pass blend state override
                var passBlendDesc = blendDesc;
                if (passRS != null && passRS.BlendMode != "Opaque")
                {
                    passBlendDesc = passRS.BlendMode switch
                    {
                        "Additive" => new BlendDescription(Blend.One, Blend.One),
                        "AlphaBlend" => BlendDescription.AlphaBlend,
                        "Premultiplied" => Premultiplied(),
                        "NoColor" => NoColorWrites(),
                        "OIT" => passRS.RenderTargetFormat == "OIT" ? AccumulateWithReactive() : AccumulateAll(),
                        _ => blendDesc
                    };
                }

                if (passType == RenderPass.Shadow || passType == RenderPass.LocalShadow)
                {
                    passRtvFormats = Array.Empty<Format>();
                    passDepthFormat = Format.D32_Float;
                    passDepthDesc = new DepthStencilDescription
                    {
                        DepthEnable = true,
                        DepthWriteMask = DepthWriteMask.All,
                        DepthFunc = ComparisonFunction.LessEqual,
                        StencilEnable = false
                    };
                    var shadowRaster = new RasterizerDescription(CullMode.None, FillMode.Solid);
                    if (currentPass.RasterBias)   // off: its pixel shader sets its depth and its bias (EffectPass.RasterBias)
                    {
                        shadowRaster.DepthBias = 100;
                        shadowRaster.SlopeScaledDepthBias = 3.0f;
                    }
                    shadowRaster.DepthBiasClamp = 0.0f;
                    passRasterDesc = shadowRaster;
                }
                
                if (currentPass.IsMeshShaderPass)
                {
                    // Mesh shader pipeline: AS → MS → PS (no vertex/geometry/tessellation shaders)
                    var meshPsoDesc = new PipelineState.MeshShaderPSODescription
                    {
                        AmplificationShader = currentPass.AmplificationShader?.Bytecode ?? default,
                        MeshShader = currentPass.MeshShader!.Bytecode,
                        PixelShader = currentPass.PixelShader?.Bytecode ?? default,
                        RasterizerState = passRasterDesc,
                        BlendState = FitBlendToTargets(passBlendDesc, passRtvFormats, passWritten, passMotion),
                        DepthStencilState = passDepthDesc,
                        RenderTargetFormats = passRtvFormats,
                        DepthStencilFormat = passDepthFormat,
                        SampleDescription = new SampleDescription(1, 0),
                        SampleMask = uint.MaxValue,
                    };
                    
                    set.Solid[passIndex] = MakePipeline(passName, () => new PipelineState(device, rootSignature, meshPsoDesc, passName));

                    // Wireframe variant for mesh shaders (the editor's view; made when first drawn)
                    var meshWireDesc = new PipelineState.MeshShaderPSODescription
                    {
                        AmplificationShader = meshPsoDesc.AmplificationShader,
                        MeshShader = meshPsoDesc.MeshShader,
                        PixelShader = meshPsoDesc.PixelShader,
                        RasterizerState = new RasterizerDescription(CullMode.None, FillMode.Wireframe),
                        BlendState = meshPsoDesc.BlendState,
                        DepthStencilState = meshPsoDesc.DepthStencilState,
                        RenderTargetFormats = meshPsoDesc.RenderTargetFormats,
                        DepthStencilFormat = meshPsoDesc.DepthStencilFormat,
                        SampleDescription = meshPsoDesc.SampleDescription,
                        SampleMask = meshPsoDesc.SampleMask,
                    };
                    set.MakeWireframe[passIndex] = () => new PipelineState(device, rootSignature, meshWireDesc, passName + " wireframe");
                }
                else
                {
                    // Traditional pipeline: VS → [HS → DS →] [GS →] PS. A description of its own per pass: Vortice's is a
                    // class, and one shared by the passes carried a tessellated pass' Patch topology into the next
                    var psoDesc = CopyDescription(psoDescBase);
                    psoDesc.VertexShader = currentPass.VertexShader?.Bytecode ?? default;
                    psoDesc.PixelShader = currentPass.PixelShader?.Bytecode ?? default;
                    psoDesc.HullShader = currentPass.HullShader?.Bytecode ?? default;
                    psoDesc.DomainShader = currentPass.DomainShader?.Bytecode ?? default;
                    
                    if (currentPass.HullShader != null)
                        psoDesc.PrimitiveTopologyType = PrimitiveTopologyType.Patch;
                    
                    // Apply per-pass render state overrides (from SetRenderState() or Shadow defaults)
                    psoDesc.RenderTargetFormats = passRtvFormats;
                    psoDesc.DepthStencilFormat = passDepthFormat;
                    psoDesc.DepthStencilState = passDepthDesc;
                    psoDesc.RasterizerState = passRasterDesc;
                    psoDesc.BlendState = FitBlendToTargets(passBlendDesc, passRtvFormats, passWritten, passMotion);
                    
                    set.Solid[passIndex] = MakePipeline(passName, () => new PipelineState(device, rootSignature, psoDesc, passName));

                    // The Shadow pass drawn into the sky captures (SkyCapture.cs): the same shaders with a small, clamped
                    // slope bias. The shadows' bias (3 × the depth slope, unclamped) pushes a wall seen edge-on from a low
                    // sky direction metres back, and the room behind it would see the sky through it. Its own description:
                    // a capture PSO made from one the wireframe variant had rewritten drew in wireframe (empty maps at
                    // 19 ms a group)
                    if (passType == RenderPass.Shadow)
                    {
                        var captureDesc = CopyDescription(psoDesc);
                        captureDesc.RasterizerState = SkyCaptureRasterizer;
                        set.Capture[passIndex] = MakePipeline(passName + " sky capture",
                            () => new PipelineState(device, device.GlobalRootSignature, captureDesc, passName + " sky capture"));
                    }

                    // The editor's wireframe view: made when first drawn
                    var wireDesc = CopyDescription(psoDesc);
                    wireDesc.RasterizerState = new RasterizerDescription(CullMode.None, FillMode.Wireframe);
                    set.MakeWireframe[passIndex] = () => new PipelineState(device, rootSignature, wireDesc, passName + " wireframe");
                }
            }

            return set;
        }

        // One pass' pipeline state; a pass whose state the device refuses draws nothing, the others still do
        private static PipelineState? MakePipeline(string name, Func<PipelineState> make)
        {
            try
            {
                return make();
            }
            catch (Exception ex)
            {
                Debug.LogError("Material", $"{name}: pipeline state not made (0x{ex.HResult:X8}), the pass draws nothing: {ex.Message}");
                return null;
            }
        }

        private static GraphicsPipelineStateDescription CopyDescription(GraphicsPipelineStateDescription d) => new()
        {
            RootSignature = d.RootSignature,
            InputLayout = d.InputLayout,
            VertexShader = d.VertexShader,
            PixelShader = d.PixelShader,
            HullShader = d.HullShader,
            DomainShader = d.DomainShader,
            GeometryShader = d.GeometryShader,
            RasterizerState = d.RasterizerState,
            BlendState = d.BlendState,
            DepthStencilState = d.DepthStencilState,
            PrimitiveTopologyType = d.PrimitiveTopologyType,
            RenderTargetFormats = d.RenderTargetFormats,
            DepthStencilFormat = d.DepthStencilFormat,
            SampleDescription = d.SampleDescription,
            SampleMask = d.SampleMask,
            Flags = d.Flags,
        };

        public Material(PipelineState pipelineState, Shader vertexShader, Shader pixelShader, GraphicsDevice device)
        {
            _customPipeline = pipelineState; // Custom PSO provided for pass 0

            // Reflect and Create Constant Buffers
            if (vertexShader.Reflection != null)
                CreateConstantBuffers(device, vertexShader.Reflection);
            
            if (pixelShader.Reflection != null)
                CreateConstantBuffers(device, pixelShader.Reflection);
            _built = true;
        }
        
        private void CreateConstantBuffers(GraphicsDevice device, ID3D12ShaderReflection reflection)
        {
            for (uint i = 0; i < reflection.Description.ConstantBuffers; i++)
            {
                var buffer = reflection.GetConstantBufferByIndex(i);
                var desc = buffer.Description;
                
                if (!_constantBuffers.ContainsKey(desc.Name))
                {
                    var cb = new ConstantBuffer(device, buffer);
                    
                    // Assign slot based on name (matches root signature layout)
                    cb.Slot = desc.Name switch
                    {
                        "SceneConstants" => 1,
                        "ObjectConstants" => 2,
                        "PreviewConstants" => 2,
                        "terrain" => 2,
                        "landscape" => 2,
                        "tiling" => 3,
                        _ => -1 // Not bound automatically (e.g. PushConstants)
                    };
                    
                    _constantBuffers.Add(desc.Name, cb);
                }
                else
                {
                    // Merge variables from additional shader stages.
                    // DXC optimizes out unused variables per-stage, so the DS may
                    // reference cbuffer members (e.g., MaxHeight) that the VS doesn't.
                    _constantBuffers[desc.Name].MergeVariables(buffer);
                }
            }

            for (uint i = 0; i < reflection.Description.BoundResources; i++)
            {
                var desc = reflection.GetResourceBindingDescription(i);
                if (desc.Type == Vortice.Direct3D.ShaderInputType.Texture || 
                    desc.Type == Vortice.Direct3D.ShaderInputType.Structured ||
                    desc.Type == Vortice.Direct3D.ShaderInputType.ByteAddress)
                {
                    _textureSlots[desc.Name] = (int)desc.BindPoint;
                }
            }
        }


        public void SetParameter<T>(string name, T value) where T : unmanaged
        {
            foreach (var cb in _constantBuffers.Values)
                cb.SetParameter(name, value);
        }

        public void SetParameter<T>(string name, T[] values) where T : unmanaged
        {
            foreach (var cb in _constantBuffers.Values)
            {
                cb.SetParameterArray(name, values);
            }
        }

        public void SetTexture(string name, Texture texture)
        {
            if (texture == null) return;
            // An on-demand texture binds once it is held and arrived, a fallback until then (Material.OnDemand.cs)
            lock (OnDemandTextures.Sync)
            {
                _textures[name] = texture;
                SyncHeldTextures();
                UpdateMaterialData(name, SlotIndex(name, texture));
                if (_effectTextureSettings.TryGetValue(name, out var setting))
                    WriteSetting(setting.Offset, SettingIndex(setting, texture));
            }

            // Keep TextureEffectParameter in sync (for inspector display)
            foreach (var tp in _textureParameters)
            {
                if (tp.Name == name) { tp.Value = texture; break; }
            }
            foreach (var tp in _effectTextureParameters)
            {
                if (tp.Name == name) { tp.Value = texture; break; }
            }
        }

        /// <summary>
        /// Remove a texture binding (hot reload of a definition that dropped the slot).
        /// </summary>
        public void ClearTexture(string name)
        {
            lock (OnDemandTextures.Sync)
            {
                if (!_textures.Remove(name)) return;
                SyncHeldTextures();
                UpdateMaterialData(name, 0);
                if (_effectTextureSettings.TryGetValue(name, out var setting))
                    WriteSetting(setting.Offset, setting.DefaultTextureAsset?.BindlessIndex ?? 0u);
            }

            foreach (var tp in _textureParameters)
            {
                if (tp.Name == name) { tp.Value = null; break; }
            }
            foreach (var tp in _effectTextureParameters)
            {
                if (tp.Name == name) { tp.Value = null; break; }
            }
        }

        private Dictionary<string, uint> _bindlessIndices = new();

        public void SetTextureIndex(string name, uint index)
        {
            _bindlessIndices[name] = index;
        }
        
        /// <summary>
        /// Set detail map tiling scale (uniform).
        /// </summary>
        public void SetDetailTiling(float tiling)
        {
            var v = new Vector2(tiling, tiling);
            UpdateMaterialScalar((ref MaterialData d) => d.DetailTiling = v);
        }
        
        /// <summary>
        /// Set emissive color tint.
        /// </summary>
        public void SetEmissiveColor(Vector3 color)
        {
            UpdateMaterialScalar((ref MaterialData d) => d.EmissiveColor = color);
        }
        
        /// <summary>
        /// Set emissive intensity multiplier.
        /// </summary>
        public void SetEmissiveIntensity(float intensity)
        {
            _emissiveIntensity = intensity;
            ApplyEmissiveIntensity();
        }

        private float _emissiveIntensity = DefaultEmissiveNits;

        /// <summary>EmissiveIntensity when a material sets none: 1 in the older units with the composition's ×2 (25200 nits).</summary>
        public const float DefaultEmissiveNits = 25000f;
        private bool _emissiveWhenDark;

        // Materials whose glow follows Daylight.Lamps; rewritten only when the lamps change (while they fade)
        private static readonly List<WeakReference<Material>> _lampMaterials = new();
        private static bool _lampsHooked;

        private void SetEmissiveWhenDark(bool whenDark)
        {
            _emissiveWhenDark = whenDark;
            lock (_lampMaterials)
            {
                _lampMaterials.RemoveAll(r => !r.TryGetTarget(out var m) || m == this);
                if (whenDark)
                    _lampMaterials.Add(new WeakReference<Material>(this));
                if (!_lampsHooked)
                {
                    _lampsHooked = true;
                    Daylight.LampsChanged += ApplyLamps;
                }
            }
            ApplyEmissiveIntensity();
        }

        private static void ApplyLamps()
        {
            lock (_lampMaterials)
            {
                foreach (var reference in _lampMaterials)
                    if (reference.TryGetTarget(out var material))
                        material.ApplyEmissiveIntensity();
            }
        }

        private void ApplyEmissiveIntensity()
        {
            float intensity = _emissiveIntensity * (_emissiveWhenDark ? Daylight.Lamps : 1f);
            UpdateMaterialScalar((ref MaterialData d) => d.EmissiveIntensity = intensity);
        }
        
        private delegate void MaterialDataMutator(ref MaterialData data);
        
        /// <summary>
        /// Generic helper to mutate a single field in this material's MaterialData entry.
        /// </summary>
        private void UpdateMaterialScalar(MaterialDataMutator mutator)
        {
            lock (_materialIdLock)
            {
                if (MaterialID < 0 || MaterialID >= _allMaterials.Count) return;
                var data = _allMaterials[MaterialID];
                mutator(ref data);
                _allMaterials[MaterialID] = data;
                _materialsBufferDirty = true;
            }
        }
        
        /// <summary>
        /// Update this material's data in the global MaterialsBuffer when textures change
        /// </summary>
        private void UpdateMaterialData(string name, uint bindlessIdx)
        {
            lock (_materialIdLock)
            {
                if (MaterialID < 0 || MaterialID >= _allMaterials.Count) return;
                
                var data = _allMaterials[MaterialID];
                switch (name)
                {
                    case "Albedo":
                    case "AlbedoTex":
                        data.AlbedoIdx = bindlessIdx;
                        break;
                    case "Normal":
                    case "NormalTex":
                        data.NormalIdx = bindlessIdx;
                        break;
                    case "Roughness":
                        data.RoughnessIdx = bindlessIdx;
                        break;
                    case "Metallic":
                        data.MetallicIdx = bindlessIdx;
                        break;
                    case "Emissive":
                        data.EmissiveIdx = bindlessIdx;
                        break;
                    case "AO":
                        data.AOIdx = bindlessIdx;
                        break;
                    case "DetailNormal":
                        data.DetailNormalIdx = bindlessIdx;
                        break;
                    case "DetailMask":
                        data.DetailMaskIdx = bindlessIdx;
                        break;
                }
                _allMaterials[MaterialID] = data;
                _materialsBufferDirty = true;
            }
        }



        public void Apply(CommandList commandList, GraphicsDevice device, MaterialBlock? block = null)
        {
             Apply(commandList.Native, device, block);
        }

        public void Apply(ID3D12GraphicsCommandList commandList, GraphicsDevice device, MaterialBlock? block = null)
        {
            // Apply Material Block Overrides if present
            block?.Apply(this);

            // Drawn by whoever applies it: its on-demand textures are held while it keeps being applied
            Touch();

            // Bind Pipeline - the effect's for the selected pass (pass 0 for one it does not have), its wireframe
            // variant if enabled (the solid one until that is made), its sky capture variant while capturing
            var pso = _customPipeline;
            if (pso == null && _effect?.Pipelines.Ready is { } set && set.Solid.Length > 0)
            {
                bool hasPass = (uint)Pass < (uint)set.Solid.Length;
                pso = set.Solid[hasPass ? Pass : 0];
                if (hasPass && Engine.Settings.Wireframe && !_isFullscreenPass)
                    pso = set.WireframeFor(Pass) ?? pso;
                if (hasPass && SkyCaptureRaster && set.Capture[Pass] is { } capturePso)
                    pso = capturePso;
            }
            if (pso?.Native == null) return; // Device lost, or the pass has none: nothing drawn
            commandList.SetPipelineState(pso.Native);
            commandList.SetGraphicsRootSignature(device.GlobalRootSignature);

            // Apply MaterialBlock and commit all constant buffers (Apex pattern)
            var effectBlock = Effect!.GetMaterialBlock();
            foreach (var cb in _constantBuffers.Values)
            {
                if (cb.Slot >= 0)
                {
                    // 1. Apply global MasterEffect parameters (CameraInverse, etc.)
                    effectBlock.Apply(cb);
                    // 2. Apply per-draw overrides AFTER MasterEffect (Cascades, LightSpaces, etc.)
                    //    This ensures per-draw values take priority over global defaults
                    block?.Apply(cb);
                    cb.Commit();
                    commandList.SetGraphicsRootConstantBufferView((uint)cb.Slot, cb.GpuAddress);
                }
            }

            // Keep block applied to Material for property access
            block?.Apply(this);

            // Data-driven push constants from shader resource bindings
            // Iterate bindings parsed from shader #define patterns
            foreach (var binding in Effect.ResourceBindings)
            {
                uint index = 0;
                
                // Try explicit bindless indices first (set via SetTextureIndex)
                if (_bindlessIndices.TryGetValue(binding.Name, out var bindlessIdx))
                {
                    index = bindlessIdx;
                }
                // Then try textures (set via SetTexture)
                else if (_textures.TryGetValue(binding.Name, out var tex))
                {
                    index = SlotIndex(binding.Name, tex);
                }
                
                commandList.SetGraphicsRoot32BitConstant(0, index, (uint)binding.Slot);
            }
            
            // Slot 14: Materials buffer bindless index (for GET_MATERIAL macro)
            // Slots 2-13 are used by mesh rendering, so Materials uses 14 to avoid collision
            commandList.SetGraphicsRoot32BitConstant(0, _materialsBufferBindlessIndex, 14);
            
            // NOTE: SetDescriptorHeaps is now called ONCE per frame in RenderView.Prepare
            // Calling it here per-draw was extremely expensive
        }
        
        /// <summary>
        /// Bind the shared MaterialsBuffer to root slot. Call once per frame after materials are set up.
        /// Returns the bindless index for the Materials buffer (to be set as push constant slot 10).
        /// </summary>
        private static uint _materialsBufferBindlessIndex = 0;
        private static int _materialsBufferCapacity = 0;
        
        public static uint BindMaterialsBuffer(ID3D12GraphicsCommandList commandList, GraphicsDevice device)
        {
            int materialCount;
            bool dirty;
            bool needsRecreate;
            lock (_materialIdLock)
            {
                materialCount = _allMaterials.Count;
                dirty = _materialsBufferDirty;
                needsRecreate = _materialsBuffer == null || materialCount > _materialsBufferCapacity;
            }
            
            if (materialCount == 0) return 0;
            
            int bufferSize = materialCount * System.Runtime.InteropServices.Marshal.SizeOf<MaterialData>();
            
            if (needsRecreate)
            {
                // Use power of 2 growth strategy for capacity
                int newCapacity = Math.Max(32, materialCount);
                newCapacity = (int)Math.Pow(2, Math.Ceiling(Math.Log2(newCapacity)));
                
                int newBufferSize = newCapacity * System.Runtime.InteropServices.Marshal.SizeOf<MaterialData>();

                // Frames in flight still read the old buffer through the slot they recorded: released deferred,
                // and the new buffer gets a slot of its own. Disposed at once and its slot rewritten in place, a
                // material count passing a power of two (a scene load, materials made on a shader hot reload)
                // removed the device (DXGI_ERROR_DEVICE_HUNG, 2026-10-19)
                if (_materialsBuffer != null) device.DeferDispose(_materialsBuffer);
                if (_materialsBufferBindlessIndex != 0) device.DeferReleaseBindlessIndex(_materialsBufferBindlessIndex);
                _materialsBufferBindlessIndex = 0;
                _materialsBuffer = device.CreateCommittedResource(
                    new HeapProperties(HeapType.Upload),
                    HeapFlags.None,
                    ResourceDescription.Buffer((ulong)newBufferSize),
                    ResourceStates.GenericRead);
                
                _materialsBufferCapacity = newCapacity;
                
                unsafe
                {
                    void* ptr;
                    _materialsBuffer.Map(0, null, &ptr);
                    _materialsBufferPtr = (IntPtr)ptr;
                }
                
                // Allocate bindless index and create SRV for materials buffer
                if (_materialsBufferBindlessIndex == 0)
                {
                    _materialsBufferBindlessIndex = device.AllocateBindlessIndex();
                }
                device.CreateStructuredBufferSRV(
                    _materialsBuffer,
                    (uint)newCapacity,
                    (uint)System.Runtime.InteropServices.Marshal.SizeOf<MaterialData>(),
                    _materialsBufferBindlessIndex);
                    
                // Force data update after recreate
                dirty = true;
            }

            // The effect settings beside it, at the same capacity; making that buffer the first time gives every
            // MaterialData its index, so the materials are uploaded again
            BindSettingsBuffer(device, _materialsBufferCapacity);
            lock (_materialIdLock) dirty |= _materialsBufferDirty;

            // Update buffer data only when dirty — zero-alloc via CollectionsMarshal.AsSpan
            if (dirty)
            {
                lock (_materialIdLock)
                {
                    var span = System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_allMaterials);
                    var bytes = System.Runtime.InteropServices.MemoryMarshal.AsBytes(span);
                    unsafe
                    {
                        fixed (byte* src = bytes)
                        {
                            Buffer.MemoryCopy(src, (void*)_materialsBufferPtr, bufferSize, bufferSize);
                        }
                    }
                    _materialsBufferDirty = false;
                }
            }
            
            return _materialsBufferBindlessIndex;
        }
        
        /// <summary>
        /// Get the bindless index for the Materials buffer (for push constant slot 10).
        /// </summary>
        public static uint MaterialsBufferIndex => _materialsBufferBindlessIndex;

        public void Dispose()
        {
            // Frames in flight may still draw with these buffers: release them when those frames are done
            var device = Freefall.Engine.Device;
            foreach (var cb in _constantBuffers.Values)
            {
                if (device != null) device.DeferDispose(cb);
                else cb.Dispose();
            }
            _constantBuffers.Clear();
            if (_decorator != null) Decorator = null;     // out of the decorated materials
        }
        

    }

    public interface IParameterTarget
    {
        void SetParameter<T>(string name, T value) where T : unmanaged;
        void SetTexture(string name, Texture texture);
    }
    
    // Extensions to make Material implement IParameterTarget explicitly or implicitly
    // Since Material already has SetParameter/SetTexture, we can align it easily.
    
    public abstract class ParameterValue
    {
        public string Name = string.Empty;
        /// <summary>
        /// Push constant slot for per-instance GPU buffer binding.
        /// -1 = not yet resolved. Resolved automatically at enqueue time from shader resource bindings.
        /// </summary>
        public int PushConstantSlot = -1;
        public abstract void SetToTarget(Material target);
        public abstract void SetToTarget(ConstantBuffer cb);
        public ParameterValue Copy() => (ParameterValue)MemberwiseClone();

        /// <summary>Copy raw bytes of the value into dest at the given offset. Returns bytes written.</summary>
        public virtual int CopyToStaging(byte[] dest, int offset) => 0;
        /// <summary>Number of array elements (for ArrayParameterValue). 0 for scalars/textures.</summary>
        public virtual int GetElementCount() => 0;
        /// <summary>Byte stride per array element. 0 for scalars/textures.</summary>
        public virtual int GetElementStride() => 0;
    }

    public sealed class ParameterValue<T> : ParameterValue where T : unmanaged
    {
        public T Value;
        public override void SetToTarget(Material target) => target.SetParameter(Name, Value);
        public override void SetToTarget(ConstantBuffer cb) => cb.SetParameter(Name, Value);
        
        public override int GetElementCount() => 1;
        public override int GetElementStride() => System.Runtime.InteropServices.Marshal.SizeOf<T>();
        public override int CopyToStaging(byte[] dest, int offset)
        {
            int size = System.Runtime.InteropServices.Marshal.SizeOf<T>();
            unsafe
            {
                fixed (T* ptr = &Value)
                {
                    System.Runtime.InteropServices.Marshal.Copy((IntPtr)ptr, dest, offset, size);
                }
            }
            return size;
        }
    }
    
    // For object types like Texture (not unmanaged)
    public sealed class TextureParameterValue : ParameterValue
    {
        public Texture Value = null!;
        public override void SetToTarget(Material target) => target.SetTexture(Name, Value);
        public override void SetToTarget(ConstantBuffer cb) { } // Textures don't apply to CBs
    }
    
    // For array types like Matrix4x4[], Vector4[]
    public sealed class ArrayParameterValue<T> : ParameterValue where T : unmanaged
    {
        public T[] Value = null!;
        public override void SetToTarget(Material target) { } // Arrays don't apply to materials directly
        public override void SetToTarget(ConstantBuffer cb) => cb.SetParameterArray(Name, Value);
        
        public override int GetElementCount() => Value?.Length ?? 0;
        public override int GetElementStride() => System.Runtime.InteropServices.Marshal.SizeOf<T>();
        public override int CopyToStaging(byte[] dest, int offset)
        {
            if (Value == null || Value.Length == 0) return 0;
            var bytes = System.Runtime.InteropServices.MemoryMarshal.AsBytes(Value.AsSpan());
            bytes.CopyTo(dest.AsSpan(offset));
            return bytes.Length;
        }
    }

    public class MaterialBlock
    {
        private Dictionary<int, ParameterValue> _parameters = new();

        public Dictionary<int, ParameterValue> Parameters => _parameters;

        /// <summary>
        /// Raised by every Set*/Clear. Persistent (GPU-resident) draws copy the values once at
        /// registration; their renderer subscribes to copy them again. Mutating a value in place
        /// (through Parameters, or by writing into an array passed to SetParameterArray) does not raise it.
        /// </summary>
        public event Action? Changed;

        public void Clear()
        {
            _parameters.Clear();
            Changed?.Invoke();
        }

        /// <summary>Takes a copy of every value of <paramref name="other"/> (arrays stay shared, as SetParameterArray keeps them).</summary>
        public void CopyFrom(MaterialBlock other)
        {
            foreach (var (hash, param) in other._parameters)
                _parameters[hash] = param.Copy();
        }

        public void SetParameter<T>(string name, T value) where T : unmanaged
        {
            SetParameterCore(name, value);
            Changed?.Invoke();
        }

        private void SetParameterCore<T>(string name, T value) where T : unmanaged
        {
            int hash = name.GetHashCode();
            if (!_parameters.TryGetValue(hash, out var param))
            {
                param = new ParameterValue<T> { Name = name, Value = value };
                _parameters.Add(hash, param);
            }
            else if (param is ParameterValue<T> typedParam)
            {
                typedParam.Value = value;
            }
        }

        public void SetTexture(string name, Texture value)
        {
            // No Changed: textures are not staged per instance
            int hash = name.GetHashCode();
            if (!_parameters.TryGetValue(hash, out var param))
            {
                param = new TextureParameterValue { Name = name, Value = value };
                _parameters.Add(hash, param);
            }
            else if (param is TextureParameterValue typedParam)
            {
                typedParam.Value = value;
            }
        }
        
        // Support for unmanaged array types like Matrix4x4[], Vector4[]
        public void SetParameterArray<T>(string name, T[] value) where T : unmanaged
        {
            int hash = name.GetHashCode();
            if (!_parameters.TryGetValue(hash, out var param))
            {
                param = new ArrayParameterValue<T> { Name = name, Value = value };
                _parameters.Add(hash, param);
            }
            else if (param is ArrayParameterValue<T> typedParam)
            {
                typedParam.Value = value;
            }
            Changed?.Invoke();
        }
        
        public T? GetValue<T>(string name)
        {
            return GetValue<T>(name.GetHashCode());
        }
        
        public T? GetValue<T>(int hash)
        {
            if (_parameters.TryGetValue(hash, out var param))
            {
                // Use reflection to get the Value field
                var valueField = param.GetType().GetField("Value");
                if (valueField != null)
                {
                    var value = valueField.GetValue(param);
                    if (value is T result)
                        return result;
                }
            }
            return default;
        }
        
        public T[]? GetArrayValue<T>(int hash) where T : unmanaged
        {
            if (_parameters.TryGetValue(hash, out var param) && param is ArrayParameterValue<T> typed)
                return typed.Value;
            return null;
        }
        
        public bool TryGetParameter<T>(string name, out T value) where T : unmanaged
        {
            int hash = name.GetHashCode();
            if (_parameters.TryGetValue(hash, out var param) && param is ParameterValue<T> typedParam)
            {
                value = typedParam.Value;
                return true;
            }
            value = default;
            return false;
        }

        public void Apply(Material target)
        {
            foreach (var param in _parameters.Values)
                param.SetToTarget(target);
        }
        
        /// <summary>
        /// Apply all parameters to a ConstantBuffer (Apex pattern)
        /// </summary>
        public void Apply(ConstantBuffer cb)
        {
            foreach (var param in _parameters.Values)
                param.SetToTarget(cb);
        }
    }
}
