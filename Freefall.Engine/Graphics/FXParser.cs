using System;
using System.Collections.Generic;
using System.Text.RegularExpressions;

namespace Freefall.Graphics
{
    public class EffectTechniqueDescription
    {
        public string Name { get; set; } = string.Empty;
        public List<EffectPassDescription> Passes { get; set; } = new List<EffectPassDescription>();
    }

    public class EffectPassDescription
    {
        public string Name { get; set; } = string.Empty;
        public string? RasterizerState { get; set; }
        public string? VertexShaderProfile { get; set; }
        public string? VertexShaderEntry { get; set; }
        public string? PixelShaderProfile { get; set; }
        public string? PixelShaderEntry { get; set; }
        public string? GeometryShaderProfile { get; set; }
        public string? GeometryShaderEntry { get; set; }
        public string? HullShaderProfile { get; set; }
        public string? HullShaderEntry { get; set; }
        public string? DomainShaderProfile { get; set; }
        public string? DomainShaderEntry { get; set; }
        public string? MeshShaderProfile { get; set; }
        public string? MeshShaderEntry { get; set; }
        public string? AmplificationShaderProfile { get; set; }
        public string? AmplificationShaderEntry { get; set; }
        
        // Per-pass render state overrides (null = use global @RenderState default)
        public int? RenderTargetCount { get; set; }
        public bool? DepthTest { get; set; }
        public bool? DepthWrite { get; set; }
        public string? DepthFunc { get; set; }
        public string? BlendMode { get; set; }
        public string? RenderTargetFormat { get; set; }

        /// <summary>SetRenderState(RasterBias=false): a shadow pass without the rasterizer's depth bias (EffectPass.RasterBias).</summary>
        public bool? RasterBias { get; set; }
    }

    public static class FXParser
    {
        public static List<EffectTechniqueDescription> ParseFx(string content)
        {
            var techniques = new List<EffectTechniqueDescription>();

            // Technique pattern with balancing groups for nested braces
            // Matches: technique11 Name { ... }
            string techniquePattern = @"technique11\s+(\w+)\s*\{((?>[^{}]+|(?<o>{)|(?<-o>}))*(?(o)(?!)))\}";
            
            // Pass pattern
            // Matches: pass Name { ... }
            string passPattern = @"pass\s+(\w+)\s*{(.*?)}";

            foreach (Match techMatch in Regex.Matches(content, techniquePattern, RegexOptions.Singleline))
            {
                var technique = new EffectTechniqueDescription
                {
                    Name = techMatch.Groups[1].Value.Trim()
                };

                // Extract pass blocks within the technique
                string techBody = techMatch.Groups[2].Value;
                foreach (Match passMatch in Regex.Matches(techBody, passPattern, RegexOptions.Singleline))
                {
                    var pass = new EffectPassDescription
                    {
                        Name = passMatch.Groups[1].Value.Trim()
                    };

                    // Parse pass body for states and shaders
                    string passBody = passMatch.Groups[2].Value;

                    // Helper to parse shader compilation: SetVertexShader(CompileShader(vs_5_0, VS()))
                    void ParseShader(string shaderType, Action<string, string> setProfileAndEntry)
                    {
                        // Regex to match: SetVertexShader(CompileShader(profile, entry()))
                        // Note: entry() might have arguments or not, usually VS() or VS(inputs)
                        // We are looking for the function name before the parenthesis
                        string pattern = $@"Set{shaderType}\s*\(\s*CompileShader\s*\(\s*(\w+)\s*,\s*(\w+)\s*\(.*?\)\s*\)\s*\)";
                        
                        var match = Regex.Match(passBody, pattern, RegexOptions.Singleline);
                        if (match.Success)
                        {
                            string profile = match.Groups[1].Value.Trim();
                            string entry = match.Groups[2].Value.Trim();
                            setProfileAndEntry(profile, entry);
                        }
                    }

                    ParseShader("VertexShader", (p, e) => { pass.VertexShaderProfile = p; pass.VertexShaderEntry = e; });
                    ParseShader("PixelShader", (p, e) => { pass.PixelShaderProfile = p; pass.PixelShaderEntry = e; });
                    ParseShader("GeometryShader", (p, e) => { pass.GeometryShaderProfile = p; pass.GeometryShaderEntry = e; });
                    ParseShader("HullShader", (p, e) => { pass.HullShaderProfile = p; pass.HullShaderEntry = e; });
                    ParseShader("DomainShader", (p, e) => { pass.DomainShaderProfile = p; pass.DomainShaderEntry = e; });
                    ParseShader("MeshShader", (p, e) => { pass.MeshShaderProfile = p; pass.MeshShaderEntry = e; });
                    ParseShader("AmplificationShader", (p, e) => { pass.AmplificationShaderProfile = p; pass.AmplificationShaderEntry = e; });

                    // RasterizerState
                    var rasterMatch = Regex.Match(passBody, @"SetRasterizerState\s*\(\s*(\w+)\s*\)");
                    if (rasterMatch.Success)
                    {
                        pass.RasterizerState = rasterMatch.Groups[1].Value.Trim();
                    }

                    // Per-pass render state: SetRenderState(Key=Value, ...)
                    var renderStateMatch = Regex.Match(passBody, @"SetRenderState\s*\(([^)]+)\)");
                    if (renderStateMatch.Success)
                    {
                        foreach (var pair in renderStateMatch.Groups[1].Value.Split(','))
                        {
                            var kv = pair.Split('=');
                            if (kv.Length == 2)
                            {
                                string key = kv[0].Trim();
                                string value = kv[1].Trim();
                                switch (key)
                                {
                                    case "RenderTargets": pass.RenderTargetCount = int.Parse(value); break;
                                    case "DepthTest": pass.DepthTest = bool.Parse(value); break;
                                    case "DepthWrite": pass.DepthWrite = bool.Parse(value); break;
                                    case "DepthFunc": pass.DepthFunc = value; break;
                                    case "Blend": pass.BlendMode = value; break;
                                    case "RenderTargetFormat": pass.RenderTargetFormat = value; break;
                                    case "RasterBias": pass.RasterBias = bool.Parse(value); break;
                                }
                            }
                        }
                    }

                    technique.Passes.Add(pass);
                }

                techniques.Add(technique);
            }

            return techniques;
        }
        
        /// <summary>
        /// Parse push constant resource bindings from shader source.
        /// Extracts #define XxxIdx GET_INDEX(N) patterns.
        /// </summary>
        public static List<ShaderResourceBinding> ParseResourceBindings(string content)
        {
            var bindings = new List<ShaderResourceBinding>();
            
            // Pattern: #define AlbedoIdx GET_INDEX(0)          // Optional comment
            // Captures: (1) DefineName, (2) Slot, (3) Optional comment
            string pattern = @"#define\s+(\w+Idx)\s+GET_INDEX\((\d+)\)(?:\s*//\s*(.*))?";
            
            foreach (Match match in Regex.Matches(content, pattern))
            {
                string defineName = match.Groups[1].Value;
                int slot = int.Parse(match.Groups[2].Value);
                string? comment = match.Groups[3].Success ? match.Groups[3].Value.Trim() : null;
                
                // Derive semantic name by stripping "Idx" suffix
                // "AlbedoIdx" -> "Albedo", "LightBufferIdx" -> "LightBuffer"
                string name = defineName;
                if (name.EndsWith("Idx"))
                    name = name.Substring(0, name.Length - 3);
                
                bindings.Add(new ShaderResourceBinding
                {
                    Name = name,
                    Slot = slot,
                    DefineName = defineName,
                    Comment = comment
                });
            }
            
            return bindings;
        }

        // A material setting: "<type> <Name>; //= <default>", e.g. "float Intensity; //= 2" or
        // "float3 Color; //= 0.62, 0.78, 1". Text after the default, set off by " -- ", is its description.
        // A TextureRef (common.fx: a uint, the texture's bindless index) names its default texture: "//= Gray".
        private static readonly Regex MaterialParamLine = new(
            @"^\s*(float|float2|float3|float4|int|uint|bool|TextureRef)\s+(\w+)\s*;\s*//=\s*([^\r\n]*?)\s*(?:--\s*([^\r\n]*?)\s*)?$",
            RegexOptions.Multiline);

        /// <summary>
        /// The settings an effect declares for its materials: the members of its <c>struct Settings</c> marked with
        /// a default after <c>//=</c>, optionally followed by a range "[min, max]" (a slider). Each becomes a
        /// material property (inspector, .mat "Parameters") that writes into the material's block of the
        /// settings buffer (Material.SettingsStride bytes at its MaterialID), which the shader loads by the
        /// instance's MaterialID. Not a cbuffer: draws are batched by effect, so a per-material constant buffer
        /// would always be the batch's first material's. Members are packed tightly in declaration order, so
        /// every member must be marked. A float3 whose name ends in "Color" is a colour (Color3, the picker).
        /// </summary>
        public static List<MaterialParamDesc> ParseMaterialParams(string content) => ParseStructParams(content, "Settings");

        /// <summary>
        /// The values an effect takes per object: the members of its <c>struct Instance</c>, in the same "//=" form as
        /// <c>struct Settings</c>. A renderer holds them (PersistentRenderer.Instance, shown in its inspector) and
        /// they go into its slot of the instance data buffer (InstanceData, InstanceData.Stride bytes), which the
        /// shader loads by the draw's InstanceDescriptor.CustomDataIdx. Packed tightly in declaration order.
        /// </summary>
        public static List<MaterialParamDesc> ParseInstanceParams(string content) => ParseStructParams(content, "Instance");

        // The "//=" members of the struct of this name: a declaration at the start of a line, the whole word.
        // Not anywhere in the text: common.fx (included into every effect) declares InstanceDescriptor, and a
        // comment naming "struct Instance" there was taken for the declaration (no members found, every vfx
        // draw read zeros: 2026-10-17).
        private static List<MaterialParamDesc> ParseStructParams(string content, string structName)
        {
            var list = new List<MaterialParamDesc>();
            var head = Regex.Match(content, @"^[ \t]*struct\s+" + structName + @"\b", RegexOptions.Multiline);
            if (!head.Success) return list;
            int start = head.Index;
            int offset = 0;
            int open = content.IndexOf('{', start);
            int close = open < 0 ? -1 : content.IndexOf('}', open);
            if (open < 0 || close < 0) return list;

            string body = content.Substring(open + 1, close - open - 1);
            foreach (Match m in MaterialParamLine.Matches(body))
            {
                // An optional range after the default, "[min, max]": the inspector shows a slider
                string text = m.Groups[3].Value;
                float? min = null, max = null;
                var range = Regex.Match(text, @"\[\s*([^,\]]+)\s*,\s*([^\]]+)\]");
                if (range.Success)
                {
                    var inv = System.Globalization.CultureInfo.InvariantCulture;
                    if (float.TryParse(range.Groups[1].Value.Trim(), System.Globalization.NumberStyles.Float, inv, out var lo) &&
                        float.TryParse(range.Groups[2].Value.Trim(), System.Globalization.NumberStyles.Float, inv, out var hi))
                    {
                        min = lo;
                        max = hi;
                    }
                    text = text.Remove(range.Index, range.Length);
                }

                var values = new List<float>();
                foreach (var part in text.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
                {
                    if (float.TryParse(part, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var v))
                        values.Add(v);
                    else if (bool.TryParse(part, out var b))
                        values.Add(b ? 1f : 0f);
                }
                // Tightly packed, in declaration order: how ByteAddressBuffer.Load<Settings> reads the struct
                string type = m.Groups[1].Value;
                int size = type switch { "float2" => 8, "float3" => 12, "float4" => 16, _ => 4 };
                list.Add(new MaterialParamDesc
                {
                    Type = type,
                    Name = m.Groups[2].Value,
                    Default = values.ToArray(),
                    DefaultTexture = type == "TextureRef" && text.Trim().Length > 0 ? text.Trim() : null,
                    Description = m.Groups[4].Success ? m.Groups[4].Value : null,
                    Min = min,
                    Max = max,
                    Offset = offset,
                });
                offset += size;
            }
            return list;
        }

        /// <summary>
        /// Parse render state metadata from shader source.
        /// Extracts // @RenderState(key=value, ...) comments.
        /// Example: // @RenderState(RenderTargets=3, DepthWrite=false)
        /// </summary>
        public static ShaderRenderState ParseRenderState(string content)
        {
            var state = new ShaderRenderState();
            
            // Pattern: // @RenderState(key=value, key=value, ...), the comment starting its line. Not anywhere in the
            // text: the content holds the includes before the effect's own line, and lod_fade.hlsli once quoted one in
            // a comment, which every effect then took for its render state (2026-10-23: the sky drew black).
            string pattern = @"^[ \t]*//\s*@RenderState\s*\(([^)]+)\)";

            var match = Regex.Match(content, pattern, RegexOptions.Multiline);
            if (match.Success)
            {
                string args = match.Groups[1].Value;
                
                // Parse key=value pairs
                foreach (var pair in args.Split(','))
                {
                    var kv = pair.Split('=');
                    if (kv.Length == 2)
                    {
                        string key = kv[0].Trim();
                        string value = kv[1].Trim();
                        
                        switch (key)
                        {
                            case "RenderTargets":
                                state.RenderTargetCount = int.Parse(value);
                                break;
                            case "DepthWrite":
                                state.DepthWrite = bool.Parse(value);
                                break;
                            case "DepthTest":
                                state.DepthTest = bool.Parse(value);
                                break;
                            case "Blend":
                                state.BlendMode = value;
                                break;
                            case "CullMode":
                                state.CullMode = value;  // "None", "Front", "Back"
                                break;
                            case "DepthFunc":
                                state.DepthFunc = value;  // "Less", "LessEqual", "Greater", "GreaterEqual", etc.
                                break;
                            case "RenderTargetFormat":
                                state.RenderTargetFormat = value;  // DXGI_FORMAT name, e.g. "R16G16B16A16_Float"
                                break;
                            case "LodFade":
                                state.LodFade = bool.Parse(value);
                                break;
                            case "MotionVectors":
                                state.MotionVectors = bool.Parse(value);
                                break;
                            case "Far":
                                state.Far = value;   // "Shell", "Cards", "Foliage"
                                break;
                        }
                    }
                }
            }
            
            return state;
        }
    }
    
    /// <summary>
    /// Parse compute shader kernel declarations from HLSL source.
    /// Extracts #pragma kernel CSEntryPoint patterns (Unity convention).
    /// </summary>
    public static class KernelParser
    {
        public static List<string> ParseKernels(string content)
        {
            var kernels = new List<string>();
            string pattern = @"#pragma\s+kernel\s+(\w+)";
            foreach (Match match in Regex.Matches(content, pattern))
            {
                kernels.Add(match.Groups[1].Value);
            }
            return kernels;
        }
    }
    
    /// <summary>
    /// A setting an effect declares for its materials (FXParser.ParseMaterialParams), or a value it takes per object
    /// (FXParser.ParseInstanceParams).
    /// </summary>
    public class MaterialParamDesc
    {
        public string Name = "";
        /// <summary>HLSL type: float, float2, float3, float4, int, uint, bool or TextureRef (a texture's bindless index).</summary>
        public string Type = "";
        /// <summary>A TextureRef's default: an engine texture named after "//=" (White, Black, Gray, FlatNormal); null = White.</summary>
        public string? DefaultTexture;
        public float[] Default = Array.Empty<float>();
        public string? Description;
        /// <summary>"[min, max]" after the default: shown as a slider in the inspector.</summary>
        public float? Min, Max;
        /// <summary>Byte offset in the material's settings block or the object's instance slot (tight packing, declaration order).</summary>
        public int Offset;

        /// <summary>A float3 named "...Color": shown with the colour picker.</summary>
        public bool IsColor => Type == "float3" && Name.EndsWith("Color", StringComparison.Ordinal);

        public float At(int i, float fallback = 0f) => i < Default.Length ? Default[i] : fallback;

        /// <summary>A texture setting (TextureRef): shown as a texture slot, its bindless index written as a uint.</summary>
        public bool IsTexture => Type == "TextureRef";

        /// <summary>The engine texture a TextureRef uses while none is assigned, so the shader never reads descriptor 0.</summary>
        public Texture DefaultTextureAsset => (DefaultTexture ?? "White").ToLowerInvariant() switch
        {
            "black" => Freefall.Assets.InternalAssets.Black,
            "gray" or "grey" => Freefall.Assets.InternalAssets.Gray,
            "flatnormal" or "normal" => Freefall.Assets.InternalAssets.FlatNormal,
            _ => Freefall.Assets.InternalAssets.White,
        };
    }

    /// <summary>
    /// Render state configuration parsed from shader source.
    /// </summary>
    public class ShaderRenderState
    {
        /// <summary>Number of render targets (1 = standard, 3 = GBuffer)</summary>
        public int RenderTargetCount { get; set; } = 1;
        
        /// <summary>Whether depth writes are enabled</summary>
        public bool DepthWrite { get; set; } = true;
        
        /// <summary>Whether depth testing is enabled</summary>
        public bool DepthTest { get; set; } = true;
        
        /// <summary>Blend mode: "Opaque", "Additive", "AlphaBlend", "Premultiplied"</summary>
        public string BlendMode { get; set; } = "Opaque";
        
        /// <summary>Cull mode: "None", "Front", "Back" (default: Back)</summary>
        public string CullMode { get; set; } = "Back";
        
        /// <summary>Depth comparison function: "Less", "LessEqual", "Greater", "GreaterEqual" (default: GreaterEqual for reverse depth)</summary>
        public string DepthFunc { get; set; } = "GreaterEqual";
        
        /// <summary>Single render target format override: "R16G16B16A16_Float" etc. Null = use default.</summary>
        public string? RenderTargetFormat { get; set; }

        /// <summary>
        /// The effect crossfades its instances between LODs (InstanceBatch, lod_fade.hlsli): its vertex shaders read the
        /// camera's draw-list entries with DrawEntryIndex and pass DrawEntryFade on, its pixel shaders call LodFadeClip.
        /// Without it the instances switch at once.
        /// </summary>
        public bool LodFade { get; set; }

        /// <summary>
        /// The effect's G-buffer passes write their surface's own motion into the motion target (SV_Target6, last
        /// frame's UV minus this frame's, without jitter: motion_cs.hlsl), for surfaces that move on their own (moved
        /// entities, posed characters, plants in the wind). Without it the pixels get the camera's motion alone,
        /// which is right for everything that stands still. Depth-only passes (Blend=NoColor) never write it.
        /// </summary>
        public bool MotionVectors { get; set; }

        /// <summary>
        /// What the effect's surfaces are to the far forms (the world cells' FarForm.Auto, the impostors), declared as
        /// Far=... in its render state: "Shell" a closed shell turned any way, a rock (Auto gives it an impostor seen
        /// from every side); "Cards" a tree's crossed cards (a far form of their own, never part of an impostor; a prefab
        /// with them stands upright); "Foliage" a plant's leaves (Auto gives a bush an impostor seen from above). None:
        /// neither, and Auto gives nothing. Until 2026-12-01 these were read from the effects' names ("CliffRock",
        /// "crossmesh", "foliage"), and a rock drawn with any other effect (Highpoly Forehead's LayeredRock) was not one.
        /// </summary>
        public string? Far { get; set; }
    }
}
