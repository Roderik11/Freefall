using System.IO;
using Freefall.Graphics;
using Vortice.DXGI;

namespace Freefall.Assets
{
    /// <summary>
    /// Engine-internal default textures and materials.
    /// Loads real DDS fallback textures so every MaterialData slot
    /// points at something valid. Mirrors Spark.InternalAssets.
    ///
    /// All internal assets have deterministic stable GUIDs so .asset files
    /// can reference them (e.g. a Material .asset referencing DefaultEffect).
    /// </summary>
    public static class InternalAssets
    {
        private static readonly string ResourcesPath = Path.Combine(AppContext.BaseDirectory, "Resources");

        // ── Stable GUIDs (hardcoded, never change) ──
        public static class Guids
        {
            // textures
            public const string White           = "00000000000000000000000000000001";
            public const string FlatNormal      = "00000000000000000000000000000002";
            public const string DefaultDiffuse  = "00000000000000000000000000000003";
            public const string DefaultNormal   = "00000000000000000000000000000004";
            public const string DefaultSpecular = "00000000000000000000000000000005";
            public const string Black           = "00000000000000000000000000000006";
            public const string Gray            = "000000000000000000000000000000026";

            // texture arrays
            public const string WhiteArray      = "00000000000000000000000000000007";
            public const string FlatNormalArray = "00000000000000000000000000000008";
            public const string BlackArray      = "00000000000000000000000000000009";
            
            // effects
            public const string DefaultEffect   = "00000000000000000000000000000010";
            public const string TerrainEffect   = "00000000000000000000000000000011";
            public const string DecoratorEffect  = "00000000000000000000000000000012";
            public const string FoliageEffect    = "00000000000000000000000000000013";
            public const string TrunkEffect      = "00000000000000000000000000000014";
            public const string SkyboxEffect     = "00000000000000000000000000000015";
            public const string TransparentEffect   = "00000000000000000000000000000016";
            public const string SkinnedEffect = "00000000000000000000000000000017";
            public const string CrossmeshEffect = "00000000000000000000000000000018";
            public const string WaterEffect = "00000000000000000000000000000019";
            public const string VfxEffect = "0000000000000000000000000000001a";   // vfx.fx: glowing meshes (beams, lasers, spells)
            public const string DecalEffect = "0000000000000000000000000000001b"; // decal.fx: decal materials (DecalPass applies them)
            public const string VfxVolumeEffect = "0000000000000000000000000000001c"; // vfx_volume.fx: fire, smoke and vapour as a volume in a sphere
            public const string VfxLayersEffect = "0000000000000000000000000000001d"; // vfx_layers.fx: fire, magic and smoke from layered textures on a mesh
            public const string VfxDistortEffect = "0000000000000000000000000000001e"; // vfx_distort.fx: a mesh that bends the picture behind it

            // materials
            public const string DefaultMaterial = "00000000000000000000000000000020";
            public const string TerrainMaterial = "00000000000000000000000000000021";
            public const string DecoratorMaterial = "00000000000000000000000000000022";
            public const string FoliageMaterial = "00000000000000000000000000000023";
            public const string TrunkMaterial = "00000000000000000000000000000024";
            public const string SkyboxMaterial = "00000000000000000000000000000025";
            public const string CrossmeshMaterial = "00000000000000000000000000000027";
            public const string WaterMaterial = "00000000000000000000000000000028";

            // meshes
            public const string SphereMesh = "000000000000000000000000000001000";
            public const string CubeMesh = "000000000000000000000000000001001";
            public const string TubeMesh = "000000000000000000000000000001002";
            public const string ConeMesh = "000000000000000000000000000001003";

        }

        // --- Utility textures (procedural) ---
        public static Texture Black { get; private set; }
        public static Texture White { get; private set; }
        public static Texture Gray { get; private set; }
        public static Texture FlatNormal { get; private set; }

        /// <summary>
        /// What a material's albedo binds while its texture's copy is on its way (Texture.OnDemand): dark grey (0.2 linear)
        /// with no alpha, so an opaque surface shows grey and an alpha-tested one (people, leaves) nothing yet.
        /// </summary>
        public static Texture Pending { get; private set; }

        public static Texture BlackArray { get; private set; }
        public static Texture WhiteArray { get; private set; }
        public static Texture FlatNormalArray { get; private set; }

        /// <summary>
        /// 64 × 64 blue noise (R8, void and cluster: every 16th of the range equally often, spread as evenly as can be),
        /// tiled over the screen by pixel: the LOD crossfade's dither (common.fx LodFadeClip, SceneConstants.BlueNoiseIdx).
        /// Null when the file is missing; the dither then falls back to interleaved gradient noise.
        /// </summary>
        public static Texture? BlueNoise { get; private set; }

        /// <summary>SMAA's area table: 160 × 560 RG8, as the reference ships it (MIT, Jimenez et al.; smaa_cs.hlsl).</summary>
        public static Texture? SmaaArea { get; private set; }

        /// <summary>SMAA's search table: 64 × 16 R8, as the reference ships it.</summary>
        public static Texture? SmaaSearch { get; private set; }

        // --- Default textures (loaded from DDS) ---
        public static Texture DefaultDiffuse { get; private set; }
        public static Texture DefaultNormal { get; private set; }
        public static Texture DefaultSpecular { get; private set; }

        // --- Default effect + material ---
        public static Effect DefaultEffect { get; private set; }
        public static Effect TerrainEffect { get; private set; }
        public static Effect DecoratorEffect { get; private set; }
        public static Effect FoliageEffect { get; private set; }
        public static Effect TrunkEffect { get; private set; }
        public static Effect SkyboxEffect { get; private set; }
        public static Effect TransparentEffect { get; private set; }
        public static Effect SkinnedEffect { get; private set; }
        public static Effect CrossmeshEffect { get; private set; }
        /// <summary>Lakes and rivers (water.fx). Drawn by the WaterBody component, which supplies its per-instance data.</summary>
        public static Effect WaterEffect { get; private set; }
        public static Effect VfxEffect { get; private set; }
        /// <summary>Fire, smoke and glowing vapour marched through the ball a SphereMesh covers (vfx_volume.fx).</summary>
        public static Effect VfxVolumeEffect { get; private set; }
        /// <summary>Fire, magic and smoke from scrolled, multiplied, eroded textures on a mesh, coloured by a gradient map (vfx_layers.fx).</summary>
        public static Effect VfxLayersEffect { get; private set; }
        /// <summary>A mesh that bends the picture behind it and shows nothing of itself: shock shells, hot air (vfx_distort.fx, ScreenDistortion).</summary>
        public static Effect VfxDistortEffect { get; private set; }
        /// <summary>Decal materials (decal.fx): their settings; the decal pass applies them (Components.Decal).</summary>
        public static Effect DecalEffect { get; private set; }

        // Default materials mirror the default effects, with basic textures assigned where appropriate.

        public static Material DefaultMaterial { get; private set; }
        public static Material TerrainMaterial { get; private set; }
        public static Material DecoratorMaterial { get; private set; }
        public static Material FoliageMaterial { get; private set; }
        public static Material TrunkMaterial { get; private set; }
        public static Material SkyboxMaterial { get; private set; }
        public static Material CrossmeshMaterial { get; private set; }
        public static Material WaterMaterial { get; private set; }


        // default meshes

        public static Mesh SphereMesh { get; private set; }
        public static Mesh CubeMesh { get; private set; }

        /// <summary>
        /// An open tube for effects (vfx.fx): radius 1, from y 0 to 1, 16 sides, 512 rings along it so a pulse can
        /// bend it. Scale its entity to size it (x = z = radius, y = length): non-uniform scale keeps the side
        /// normals level, which pushes and widening along them rely on. U once round, V from the foot to the head.
        /// </summary>
        public static Mesh TubeMesh { get; private set; }

        /// <summary>The same as a cone: radius 1 at y 0 narrowing to a point at y 1 (a jet, a flame, a spike).</summary>
        public static Mesh ConeMesh { get; private set; }

        public static void Initialize(GraphicsDevice device)
        {
            // --- Procedural utility textures (4x4, R8G8B8A8_UNorm) ---

            // Solid white
            byte[] white = new byte[4 * 4 * 4];
            for (int i = 0; i < white.Length; i++) white[i] = 255;
            White = Texture.CreateFromData(device, 4, 4, white, Format.R8G8B8A8_UNorm);
            White.Name = "White";

            // Solid black
            byte[] black = new byte[4 * 4 * 4];
            for (int i = 0; i < black.Length; i += 4)
            {
                black[i] = 0; black[i + 1] = 0; black[i + 2] = 0; black[i + 3] = 255;
            }
            Black = Texture.CreateFromData(device, 4, 4, black, Format.R8G8B8A8_UNorm);
            Black.Name = "Black";

            // Gray
            byte[] gray = new byte[4 * 4 * 4];
            for (int i = 0; i < gray.Length; i += 4)
            {
                gray[i] = 128; gray[i + 1] = 128; gray[i + 2] = 128; gray[i + 3] = 255;
            }
            Gray = Texture.CreateFromData(device, 4, 4, gray, Format.R8G8B8A8_UNorm);
            Gray.Name = "Gray";

            // Flat normal map (tangent-space up: 128,128,255)
            byte[] normal = new byte[4 * 4 * 4];
            for (int i = 0; i < normal.Length; i += 4)
            {
                normal[i]     = 128;
                normal[i + 1] = 128;
                normal[i + 2] = 255;
                normal[i + 3] = 255;
            }
            FlatNormal = Texture.CreateFromData(device, 4, 4, normal, Format.R8G8B8A8_UNorm);
            FlatNormal.Name = "FlatNormal";

            // Pending: a material texture's stand-in until its copy arrives (Material.OnDemand.cs)
            byte[] pending = new byte[4 * 4 * 4];
            for (int i = 0; i < pending.Length; i += 4)
            {
                pending[i] = 51; pending[i + 1] = 51; pending[i + 2] = 51; pending[i + 3] = 0;
            }
            Pending = Texture.CreateFromData(device, 4, 4, pending, Format.R8G8B8A8_UNorm);
            Pending.Name = "Pending";

            // Arrays
            WhiteArray = Texture.CreateTexture2DArray(device, new[] { White });
            WhiteArray.Name = "WhiteArray";
            BlackArray = Texture.CreateTexture2DArray(device, new[] { Black });
            BlackArray.Name = "BlackArray";
            FlatNormalArray = Texture.CreateTexture2DArray(device, new[] { FlatNormal });
            FlatNormalArray.Name = "FlatNormalArray";

            // The renderer's own tables: a dedicated server has no renderer (they stay null there)
            if (Engine.IsClient)
            {
                var blueNoisePath = Path.Combine(ResourcesPath, "blue_noise_64.r8");
                if (EngineFiles.Exists(blueNoisePath))
                {
                    BlueNoise = Texture.CreateFromData(device, 64, 64, EngineFiles.ReadAllBytes(blueNoisePath), Format.R8_UNorm);
                    BlueNoise.Name = "BlueNoise";
                }

                SmaaArea = Texture.CreateFromData(device, 160, 560, EngineFiles.ReadAllBytes(Path.Combine(ResourcesPath, "smaa_area.rg8")), Format.R8G8_UNorm);
                SmaaArea.Name = "SmaaArea";
                SmaaSearch = Texture.CreateFromData(device, 64, 16, EngineFiles.ReadAllBytes(Path.Combine(ResourcesPath, "smaa_search.r8")), Format.R8_UNorm);
                SmaaSearch.Name = "SmaaSearch";
            }

            // --- Default textures from DDS ---
            DefaultDiffuse  = new Texture(device, Path.Combine(ResourcesPath, "default_albedo_map.dds"));
            DefaultDiffuse.Name = "DefaultDiffuse";
            DefaultNormal   = new Texture(device, Path.Combine(ResourcesPath, "default_normal_map.dds"));
            DefaultNormal.Name = "DefaultNormal";
            DefaultSpecular = new Texture(device, Path.Combine(ResourcesPath, "default_specular_map.dds"));
            DefaultSpecular.Name = "DefaultSpecular";

            // --- Default effect + material ---
            DefaultEffect = new Effect("gbuffer");
            TerrainEffect = new Effect("gputerrain");
            DecoratorEffect = new Effect("grass");
            FoliageEffect = new Effect("gbuffer_foliage");
            TrunkEffect = new Effect("gbuffer_trunk");
            SkyboxEffect = new Effect("mesh_skybox");
            TransparentEffect = new Effect("gbuffer_transparent");
            SkinnedEffect = new Effect("gbuffer_skinned");
            CrossmeshEffect = new Effect("gbuffer_crossmesh");
            WaterEffect = new Effect("water");
            VfxEffect = new Effect("vfx");
            VfxVolumeEffect = new Effect("vfx_volume");
            VfxLayersEffect = new Effect("vfx_layers");
            VfxDistortEffect = new Effect("vfx_distort");
            DecalEffect = new Effect("decal");

            DefaultMaterial = new Material(DefaultEffect);
            DefaultMaterial.Name = "DefaultMaterial";
            DefaultMaterial.SetTexture("AlbedoTex", DefaultDiffuse);
            DefaultMaterial.SetTexture("NormalTex", DefaultNormal);
            DecoratorMaterial = new Material(DecoratorEffect);
            DecoratorMaterial.Name = "DecoratorMaterial";
            TerrainMaterial = new Material(TerrainEffect);
            TerrainMaterial.Name = "TerrainMaterial";
            FoliageMaterial = new Material(FoliageEffect);
            FoliageMaterial.Name = "FoliageMaterial";
            TrunkMaterial = new Material(TrunkEffect);
            TrunkMaterial.Name = "TrunkMaterial";
            SkyboxMaterial = new Material(SkyboxEffect);
            SkyboxMaterial.Name = "SkyboxMaterial";
            CrossmeshMaterial = new Material(CrossmeshEffect);
            CrossmeshMaterial.Name = "CrossmeshMaterial";
            WaterMaterial = new Material(WaterEffect);
            WaterMaterial.Name = "WaterMaterial";
           

            SphereMesh = Mesh.CreateSphere(device, 0.5f, 16, 16);
            SphereMesh.Name = "SphereMesh";
            SphereMesh.Guid = Guids.SphereMesh;

            CubeMesh = Mesh.CreateCube(device, 1.0f);
            CubeMesh.Name = "CubeMesh";
            CubeMesh.Guid = Guids.CubeMesh;

            TubeMesh = Mesh.CreateTube(device, 1f, 1f, 1f, 16, 512);
            TubeMesh.Name = "VfxTube";
            TubeMesh.Guid = Guids.TubeMesh;

            ConeMesh = Mesh.CreateTube(device, 1f, 0f, 1f, 16, 128);
            ConeMesh.Name = "VfxCone";
            ConeMesh.Guid = Guids.ConeMesh;
        }

        /// <summary>
        /// Register all internal assets with stable GUIDs into the AssetManager.
        /// Call after Initialize() and after AssetManager is created.
        /// Makes internal assets discoverable via LoadByGuid&lt;T&gt;().
        /// </summary>
        public static void Register(AssetManager manager)
        {
            manager.RegisterAsset(Guids.White, White);
            manager.RegisterAsset(Guids.Black, Black);
            manager.RegisterAsset(Guids.Gray, Gray);
            manager.RegisterAsset(Guids.FlatNormal, FlatNormal);
            manager.RegisterAsset(Guids.WhiteArray, WhiteArray);
            manager.RegisterAsset(Guids.BlackArray, BlackArray);
            manager.RegisterAsset(Guids.FlatNormalArray, FlatNormalArray);

            manager.RegisterAsset(Guids.DefaultDiffuse, DefaultDiffuse);
            manager.RegisterAsset(Guids.DefaultNormal, DefaultNormal);
            manager.RegisterAsset(Guids.DefaultSpecular, DefaultSpecular);

            manager.RegisterAsset(Guids.DefaultEffect, DefaultEffect);
            manager.RegisterAsset(Guids.TerrainEffect, TerrainEffect);
            manager.RegisterAsset(Guids.DecoratorEffect, DecoratorEffect);
            manager.RegisterAsset(Guids.FoliageEffect, FoliageEffect);
            manager.RegisterAsset(Guids.TrunkEffect, TrunkEffect);
            manager.RegisterAsset(Guids.SkyboxEffect, SkyboxEffect);
            manager.RegisterAsset(Guids.TransparentEffect, TransparentEffect);
            manager.RegisterAsset(Guids.SkinnedEffect, SkinnedEffect);
            manager.RegisterAsset(Guids.CrossmeshEffect, CrossmeshEffect);
            manager.RegisterAsset(Guids.WaterEffect, WaterEffect);
            manager.RegisterAsset(Guids.VfxEffect, VfxEffect);
            manager.RegisterAsset(Guids.VfxVolumeEffect, VfxVolumeEffect);
            manager.RegisterAsset(Guids.VfxLayersEffect, VfxLayersEffect);
            manager.RegisterAsset(Guids.VfxDistortEffect, VfxDistortEffect);
            manager.RegisterAsset(Guids.DecalEffect, DecalEffect);

            manager.RegisterAsset(Guids.DefaultMaterial, DefaultMaterial);
            manager.RegisterAsset(Guids.DecoratorMaterial, DecoratorMaterial);
            manager.RegisterAsset(Guids.TerrainMaterial, TerrainMaterial);
            manager.RegisterAsset(Guids.FoliageMaterial, FoliageMaterial);
            manager.RegisterAsset(Guids.TrunkMaterial, TrunkMaterial);
            manager.RegisterAsset(Guids.SkyboxMaterial, SkyboxMaterial);
            manager.RegisterAsset(Guids.CrossmeshMaterial, CrossmeshMaterial);
            manager.RegisterAsset(Guids.WaterMaterial, WaterMaterial);

            manager.RegisterAsset(Guids.SphereMesh, SphereMesh);
            manager.RegisterAsset(Guids.CubeMesh, CubeMesh);
            manager.RegisterAsset(Guids.TubeMesh, TubeMesh);
            manager.RegisterAsset(Guids.ConeMesh, ConeMesh);
        }
    }
}
