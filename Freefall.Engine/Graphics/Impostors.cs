using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using Freefall.Assets;
using Freefall.World;
using Vortice.Direct3D12;
using Vortice.DXGI;
using Vortice.Mathematics;

namespace Freefall.Graphics
{
    /// <summary>
    /// A prefab as pictures: what it looks like from <see cref="Frames"/> × <see cref="Frames"/> directions, each a tile
    /// of two atlases (colour and coverage; normal, depth and occlusion), and where those pictures lie in the prefab's
    /// space. Far away one quad shows the three views nearest the camera's (gbuffer_impostor.fx, impostor.hlsli), drawn
    /// by the far forest (<see cref="FarForest.Kind.Of"/>). Made by <see cref="Impostors.Of"/>.
    /// </summary>
    public sealed class Impostor
    {
        public string Name = "";

        /// <summary>gbuffer_impostor with the two atlases: Albedo = colour, Normal = shape.</summary>
        public Material Material = null!;
        public Texture Colour = null!, Shape = null!;

        /// <summary>Views a side of the atlas, and a view's texels a side.</summary>
        public int Frames, Tile;

        /// <summary>Views of the upper half only: it stands upright and only turns about up (a tree). Else the whole
        /// sphere: it may be turned any way (a rock).</summary>
        public bool Hemi;

        /// <summary>A plant: lit as vegetation, tinted per placement (common.fx TreeTint).</summary>
        public bool Vegetation;

        /// <summary>A plant whose leaf cards carry the tree generators' shade levels (Mesh.PartFlags, MeshFlags.ShadeLevels):
        /// its snow comes from its occlusion as its leaves' does from their level (gbuffer_impostor.fx, common.fx
        /// ImpostorSnowShade), not from the cover map, which does not hold the far forest. Its occlusion bakes no sky
        /// share (Atlases.BakeOcclusion).</summary>
        public bool ShadeLevels;

        /// <summary>The window every view was taken in, in the prefab's space: its middle, half its width and height,
        /// and how far the surface may stand off the picture plane either way.</summary>
        public Vector3 Centre;
        public float HalfWidth, HalfHeight, Depth;

        /// <summary>The farthest any of it is from <see cref="Centre"/>.</summary>
        public float Radius;

        /// <summary>
        /// One that is turned freely (a rock): half its vertices' box about <see cref="Centre"/>, a texel of a view
        /// wider. The far forest draws it on the sides of that box that face the viewer (<see cref="Boxed"/>), not on
        /// a quad as wide as its bounding sphere: a rock of 58 x 27 x 12 m fills 37 % of that square from the front
        /// and 8 % from its end, and every pixel of the quad paid the whole walk through the views.
        /// </summary>
        public Vector3 BoxHalf;

        /// <summary>Drawn in its box (<see cref="BoxHalf"/>): what is turned freely. A plant's window is as wide as
        /// it reaches about its upright line already, and a box round it would show more of itself than that quad.</summary>
        public bool Boxed => !Hemi && BoxHalf.X > 0f && BoxHalf.Y > 0f && BoxHalf.Z > 0f;

        /// <summary>What its surface gives the G-buffer where the atlases hold nothing: the roughness (Data.r), and the
        /// metal share (Data.g), for a plant its translucency (Normal.a) instead.</summary>
        public Vector2 Surface;

        public long VramBytes;
        public double CaptureMs;

        /// <summary>Its atlases are block-compressed (read from the cache, or swapped in once a capture's were).</summary>
        public bool Compressed;

        /// <summary>
        /// Where it takes its mesh's place: HandTerm x the placement's scale x LODScale x sqrt(FoVFactor) metres from
        /// the camera, as the mesh's LOD chain measures (cull_instances.hlsl). The far forest shows it from there by each
        /// placement's own distance, and the mesh's draws stop there (<see cref="Mesh.ImpostorTerm"/>), so whatever LODs
        /// would start further out are never drawn. It is <see cref="SharpTerm"/>, or where the mesh's cards would
        /// start if that is nearer (a tree: its cards never show).
        /// </summary>
        public float HandTerm => CardsTerm > 0f ? MathF.Min(CardsTerm, SharpTerm) : SharpTerm;

        /// <summary>
        /// Where it is as sharp as the mesh would be: a texel of a view covers <see cref="Impostors.Magnify"/> pixels
        /// of the main view. A view's window of 2 x HalfHeight metres has Tile texels and is 2 x HalfHeight x scale x
        /// (lines / 2) x P22 / distance pixels high, and sqrt(FoVFactor) is P22, so in the LOD chain's units it is
        /// HalfHeight x lines / (Tile x Magnify x LODScale): the field of view cancels, the view's lines and LODScale
        /// do not (<see cref="Impostors.SharpLines"/>). A larger tile takes over nearer, for four times the memory.
        /// </summary>
        public float SharpTerm => MathF.Max(HalfWidth, HalfHeight) * Impostors.SharpLines / (Tile * MathF.Max(Impostors.Magnify, 0.25f));

        /// <summary>Above 0: where its mesh's last LOD, the cards of a tree, would start (in the LOD chain's units).</summary>
        public float CardsTerm;

        /// <summary>
        /// Metres its mesh's instances are wanted to, for a placement of scale 1: where it takes over in the view the
        /// world cells' rings are made for (<see cref="Impostors.SetReference"/>), with <see cref="Impostors.RingRoom"/>
        /// to spare. The world cells keep a placement's instances that far (WorldCells.RingOf) and the far forest shows
        /// the impostor from there whatever the view now (far_forest.hlsli RingTerm), so the two never leave a gap.
        /// </summary>
        public float RingTerm
        {
            get
            {
                float sharp = MathF.Max(HalfWidth, HalfHeight) * Impostors.RingLines / (Tile * MathF.Max(Impostors.Magnify, 0.25f));
                return (CardsTerm > 0f ? MathF.Min(CardsTerm, sharp) : sharp) * Impostors.RingLodFactor * Impostors.RingRoom;
            }
        }
        internal int Holds;

        /// <summary>What it was captured from and how, as its cache file is named; null when it cannot be cached.</summary>
        internal string? CacheKey;
        internal bool Gone;          // its atlases were let go

        /// <summary>The meshes it was captured from, each with the smallest scale it sits at under the prefab's root:
        /// one of them built again makes it stale, and each stops drawing where it takes over.</summary>
        internal readonly Dictionary<Mesh, float> Meshes = new();
    }

    /// <summary>
    /// Makes impostors (<see cref="Impostor"/>): draws a prefab's finest LOD with its own materials' G-buffer passes from
    /// each direction, orthographic, into a small G-buffer of its own, on a command list of its own outside the frame
    /// (as <see cref="IconRenderer"/> draws icons), and builds the atlases from what came back. So an impostor holds what
    /// the prefab's own shaders write, whatever they are, and its quad writes the same into the frame's G-buffer.
    ///
    /// <para>Each view has scene constants of its own, bound in place of the material's: the frame's values with this
    /// view's camera, no wind, no far tier and <c>CaptureNeutral</c> set, so nothing of one placement (its tint) or of
    /// one moment goes into the picture. The prefab stands at the origin, unturned.</para>
    ///
    /// Main thread, not while the frame is being recorded. A capture takes a few hundred milliseconds; the atlases are
    /// uncompressed for now (two RGBA8 textures with mips).
    /// </summary>
    public static partial class Impostors
    {
        /// <summary>Views a side.</summary>
        public static int Frames = 8;

        /// <summary>Views a side of what is turned freely: the whole sphere, so more of them than an upright thing's
        /// half, or neighbouring views stand so far apart that a rock's depth read from them is metres off.</summary>
        public static int FreeFrames = 12;

        /// <summary>How far a view may be stretched on the screen: an impostor takes its mesh's place from where a
        /// texel of its picture covers this many pixels (<see cref="Impostor.SharpTerm"/>;
        /// EngineSettings.ImpostorTexelPixels).</summary>
        public static float Magnify => Engine.Settings?.ImpostorTexelPixels ?? 1.5f;

        /// <summary>The main view's lines (the height its G-buffer is drawn at) over LODScale: what
        /// <see cref="Impostor.SharpTerm"/> is worked out with. Kept by <see cref="TrackView"/>, once a frame.</summary>
        public static float SharpLines { get; private set; } = 1080f;

        /// <summary>The view the world cells' rings are made for: its <see cref="SharpLines"/> and its LODScale x
        /// sqrt(FoVFactor), as they were at the last <see cref="SetReference"/>.</summary>
        public static float RingLines { get; private set; } = 1080f;
        public static float RingLodFactor { get; private set; } = 2.4142f;

        /// <summary>An impostor of something smaller than this (its radius: a bush, a small rock) leaves the far forest
        /// where its mesh would have been too small on the screen to draw (Mesh.LODCullScreenSize), dithering out. A
        /// tree or a large rock stays until it is a pixel or two: those are what a far hillside is made of. Without it
        /// TestWorld's 1.2 million bushes would be quads of two pixels out to two kilometres.</summary>
        public const float SmallRadius = 4f;

        /// <summary>How much of its baked sky share (Atlases.BakeOcclusion) a plant's occlusion takes; a solid takes all.
        /// Baked into the atlas: a change needs <c>CacheVersion</c> raised.</summary>
        public const float PlantSkyShare = 0.25f;

        /// <summary>How much further than its impostor takes over a placement's instances are kept
        /// (<see cref="Impostor.RingTerm"/>): room for the GPU's hysteresis and for a view that is larger or zoomed in
        /// by up to half again, before the impostor shows softer than asked. Costs instances that draw nothing.</summary>
        public const float RingRoom = 1.35f;

        /// <summary>A view's texels a side: of an upright one (a tree or a bush) and of one turned freely (a rock). With
        /// <see cref="Magnify"/> it is how large on the screen the thing is where its impostor takes over: 1.5 x the
        /// tile in pixels.</summary>
        public static int UprightTile = 128, FreeTile = 64;

        /// <summary>Samples per texel along each axis: a view is drawn this much larger and averaged down.</summary>
        public static int Supersample = 3;

        /// <summary>Texels the colour and shape spread into the empty texels round the covered ones, so a filtered edge
        /// never mixes in black.</summary>
        public static int Dilate = 6;

        /// <summary>Coverage a texel needs to show (gbuffer_impostor.fx clips below it); the mips keep the share of
        /// texels over it.</summary>
        public const float CoverageCut = 0.4f;

        private const int BlockBytes = 1024;   // one view's scene constants

        private static readonly Dictionary<(Prefab, MaterialSwap?), Impostor?> s_made = new();

        // The same impostors by what they were captured from (Impostor.CacheKey): a material swap is made anew with
        // every scene load, so the pair above would not find them again and each load kept the last one's atlases
        private static readonly Dictionary<string, Impostor> s_byKey = new();

        // Impostors of one mesh as a renderer draws it (OfMesh), by the mesh and its materials
        private static readonly Dictionary<string, Impostor?> s_ofMesh = new();
        private static Mesh? s_quad;
        private static ID3D12CommandAllocator? s_allocator;
        private static ID3D12GraphicsCommandList? s_cmd;
        private static bool s_warnedPass;

        // A capture that came to nothing for what may be the moment's reasons (its meshes' vertices not in memory, its
        // draws without a pipeline state, nothing covered): why, for the capture in progress; and how often each
        // prefab's has. TestWorld's Pine_C got no impostor in every load that captured afresh, without a word, and its
        // 8,280 trees no far form; captured by hand a minute later it was there (2026-11-28).
        private static string? s_nothing;
        private static int s_drawsSkipped;
        private static readonly Dictionary<(Prefab, MaterialSwap?), int> s_tries = new();
        private const int MaxTries = 4;

        /// <summary>Impostors made so far, and the video memory their atlases take.</summary>
        public static int Count => All().Count;
        public static long VramBytes { get { long n = 0; foreach (var i in All()) n += i.VramBytes; return n; } }

        // Every impostor there is, each once (a prefab's and its one mesh's are the same; a material swap made anew
        // finds the one of the last load)
        private static HashSet<Impostor> All()
        {
            var all = new HashSet<Impostor>();
            foreach (var i in s_made.Values) if (i != null) all.Add(i);
            foreach (var i in s_ofMesh.Values) if (i != null) all.Add(i);
            foreach (var i in s_byKey.Values) all.Add(i);
            return all;
        }
        public static double CaptureMsTotal { get; private set; }

        /// <summary>The quad every impostor is drawn with: corners at ±1 in X and Y.</summary>
        public static Mesh Quad => s_quad ??= MakeQuad();

        private static Mesh MakeQuad()
        {
            var data = new MeshData
            {
                Positions = new[] { new Vector3(-1, -1, 0), new Vector3(1, -1, 0), new Vector3(1, 1, 0), new Vector3(-1, 1, 0) },
                Normals = new[] { Vector3.UnitZ, Vector3.UnitZ, Vector3.UnitZ, Vector3.UnitZ },
                UVs = new[] { new Vector2(0, 1), new Vector2(1, 1), new Vector2(1, 0), new Vector2(0, 0) },
                Indices = new uint[] { 0, 1, 2, 0, 2, 3 },
                Tangents = null!,
                PushNormals = Array.Empty<Vector3>(),
                BoundingBox = new BoundingBox(new Vector3(-1, -1, 0), new Vector3(1, 1, 0)),
            };
            var mesh = new Mesh(Engine.Device, data) { Name = "Impostor quad" };
            mesh.Guid = Guid.NewGuid().ToString("N");
            mesh.MeshParts.Add(new MeshPart
            {
                Name = "quad", BaseIndex = 0, NumIndices = 6, MaterialSlot = 0,
                BoundingBox = data.BoundingBox, BoundingSphere = new Vector4(0, 0, 0, 1.5f),
            });
            mesh.ComputeNonLodPartIndices();
            return mesh;
        }

        /// <summary>
        /// What a boxed impostor is drawn with (<see cref="Impostor.Boxed"/>): three quads, one for each axis of its
        /// box, corners at ±1 in X and Y and the axis in Z (0, 1, 2). The vertex shader puts each on the side of the box
        /// across its axis that faces the viewer (gbuffer_impostor.fx BoxCorner): the three sides of a box anyone sees.
        /// </summary>
        public static Mesh Box => s_box ??= MakeBox();
        private static Mesh? s_box;

        private static Mesh MakeBox()
        {
            var positions = new Vector3[12];
            var normals = new Vector3[12];
            var uvs = new Vector2[12];
            var indices = new uint[18];
            for (int axis = 0; axis < 3; axis++)
            {
                int v = axis * 4;
                positions[v] = new Vector3(-1, -1, axis); positions[v + 1] = new Vector3(1, -1, axis);
                positions[v + 2] = new Vector3(1, 1, axis); positions[v + 3] = new Vector3(-1, 1, axis);
                uvs[v] = new Vector2(0, 1); uvs[v + 1] = new Vector2(1, 1); uvs[v + 2] = new Vector2(1, 0); uvs[v + 3] = new Vector2(0, 0);
                for (int i = 0; i < 4; i++) normals[v + i] = Vector3.UnitZ;
                int n = axis * 6;
                indices[n] = (uint)v; indices[n + 1] = (uint)v + 1; indices[n + 2] = (uint)v + 2;
                indices[n + 3] = (uint)v; indices[n + 4] = (uint)v + 2; indices[n + 5] = (uint)v + 3;
            }
            var data = new MeshData
            {
                Positions = positions, Normals = normals, UVs = uvs, Indices = indices,
                Tangents = null!,
                PushNormals = Array.Empty<Vector3>(),
                BoundingBox = new BoundingBox(new Vector3(-1, -1, 0), new Vector3(1, 1, 2)),
            };
            var mesh = new Mesh(Engine.Device, data) { Name = "Impostor box" };
            mesh.Guid = Guid.NewGuid().ToString("N");
            mesh.MeshParts.Add(new MeshPart
            {
                Name = "box", BaseIndex = 0, NumIndices = 18, MaterialSlot = 0,
                BoundingBox = data.BoundingBox, BoundingSphere = new Vector4(0, 0, 1, 2f),
            });
            mesh.ComputeNonLodPartIndices();
            return mesh;
        }

        /// <summary>
        /// The prefab's impostor, drawn with <paramref name="swap"/>'s materials in place of its own; captured at the
        /// first ask and kept. Null when it draws nothing a G-buffer takes, or the capture failed.
        /// </summary>
        public static Impostor? Of(Prefab prefab, MaterialSwap? swap = null)
        {
            if (prefab == null) return null;
            if (s_made.TryGetValue((prefab, swap), out var made)) return made;
            Impostor? impostor = null;
            s_nothing = null;
            try { impostor = Capture(prefab, swap); }
            catch (Exception ex) { s_nothing = $"the capture threw: {ex}"; }
            if (impostor == null && s_nothing != null)
            {
                // Not kept while tries are left: the next ask tries again (WorldCells asks again by itself, MayYetCome)
                int tries = s_tries.GetValueOrDefault((prefab, swap)) + 1;
                s_tries[(prefab, swap)] = tries;
                bool again = tries < MaxTries;
                Debug.LogWarning("Impostors", $"'{prefab.Name}': no impostor, {s_nothing} (try {tries} of {MaxTries}{(again ? ", asked again shortly" : ": given up")})");
                if (again) return null;
            }
            else s_tries.Remove((prefab, swap));
            s_made[(prefab, swap)] = impostor;
            if (impostor?.CacheKey != null) s_byKey[impostor.CacheKey] = impostor;
            return impostor;
        }

        /// <summary>The prefab's impostor was asked for, came to nothing and is not given up yet: whoever was left
        /// without it asks again a little later.</summary>
        public static bool MayYetCome(Prefab prefab, MaterialSwap? swap = null)
            => prefab != null && !s_made.ContainsKey((prefab, swap)) && s_tries.ContainsKey((prefab, swap));

        /// <summary>While set to a folder that exists, each capture leaves its atlases there as PNGs
        /// (&lt;name&gt;_colour, _shape, _occlusion), to look at.</summary>
        public static string? DumpFolder;

        /// <summary>The prefab's impostors go (with any materials); the next ask captures again. What still draws with
        /// one keeps it until its owner's far form is made again.</summary>
        public static void Forget(Prefab prefab)
        {
            foreach (var key in s_tries.Keys.Where(k => k.Item1 == prefab).ToArray()) s_tries.Remove(key);
            foreach (var key in s_made.Keys.Where(k => k.Item1 == prefab).ToArray())
            {
                if (s_made[key]?.CacheKey is { } cacheKey) s_byKey.Remove(cacheKey);
                s_made.Remove(key);
            }
        }

        /// <summary>
        /// The impostor of one mesh as a renderer draws it (its materials by slot), for what is no record of the world
        /// cells (World.LooseTrees). Null when none of it is drawn into the G-buffer, or the capture fails.
        /// </summary>
        public static Impostor? OfMesh(Mesh mesh, Func<int, Material?> materialOf)
        {
            if (mesh == null || mesh.MeshParts.Count == 0) return null;
            var id = new System.Text.StringBuilder(mesh.Guid ?? "").Append('#').Append(mesh.GetInstanceId());
            foreach (int head in mesh.DrawPartIndices)
                if (head < mesh.MeshParts.Count) id.Append('|').Append(materialOf(mesh.MeshParts[head].MaterialSlot)?.MaterialID ?? -1);
            string known = id.ToString();
            if (s_ofMesh.TryGetValue(known, out var made) && made is not { Gone: true }) return made;

            var draws = new List<Piece>();
            var materials = new List<Material>();
            bool vegetation = false, upright = false, shadeLevels = false;
            IEnumerable<int> finest = mesh.LODs.Count > 0
                ? mesh.LODs[0].MeshPartIndices.Concat(mesh.NonLodPartIndices ?? Array.Empty<int>())
                : Enumerable.Range(0, mesh.MeshParts.Count);
            foreach (int part in finest)
            {
                if (part < 0 || part >= mesh.MeshParts.Count) continue;
                var meshPart = mesh.MeshParts[part];
                if (!meshPart.Enabled || meshPart.NumIndices <= 0) continue;
                var material = materialOf(meshPart.MaterialSlot);
                if (material == null || material.MaterialID < 0) continue;
                string effect = material.Effect?.Name ?? "";
                if (effect.Contains("crossmesh", StringComparison.OrdinalIgnoreCase) || !HasPass(material, "Opaque")) continue;
                int slot = materials.IndexOf(material);
                if (slot < 0) { slot = materials.Count; materials.Add(material); }
                draws.Add(new Piece(mesh, part, material, Matrix4x4.Identity, slot));
                if (effect.Contains("foliage", StringComparison.OrdinalIgnoreCase))
                {
                    vegetation = true;
                    if (SnowByLevels(mesh, part, material)) shadeLevels = true;
                }
            }
            // A tree (a chain of it is cards): it stands upright, and its cards never show: where they would start (as
            // PrefabShapes.Renderer.CoarseTerm)
            static bool IsCards(Material? m) => (m?.Effect?.Name ?? "").Contains("crossmesh", StringComparison.OrdinalIgnoreCase);
            foreach (int head in mesh.DrawPartIndices)
                if (head < mesh.MeshParts.Count && IsCards(materialOf(mesh.MeshParts[head].MaterialSlot))) upright = true;
            float cardsTerm = 0f;
            if (mesh.LODs.Count > 1 && mesh.LODs[^1] is { } coarsest && coarsest.ScreenSize > 0f && coarsest.ScreenSize < float.MaxValue
                && coarsest.MeshPartIndices.Any(p => p >= 0 && p < mesh.MeshParts.Count && IsCards(materialOf(mesh.MeshParts[p].MaterialSlot))))
            {
                var box = mesh.BoundingBox;
                cardsTerm = Vector3.Distance(box.Max, (box.Min + box.Max) * 0.5f) * mesh.LODBias / coarsest.ScreenSize;
            }
            if (draws.Count == 0 || string.IsNullOrEmpty(mesh.Guid))
            {
                s_ofMesh[known] = null;
                return null;
            }

            Impostor? impostor;
            try { impostor = CaptureFrom(mesh.Name ?? "", mesh.Guid, draws, materials, vegetation, upright, cardsTerm, shadeLevels); }
            catch (Exception ex)
            {
                Debug.LogWarning("Impostors", $"'{mesh.Name}': capture failed: {ex}");
                return null;
            }
            s_ofMesh[known] = impostor;
            if (impostor?.CacheKey != null) s_byKey[impostor.CacheKey] = impostor;
            return impostor;
        }

        /// <summary>The far forest draws with it (counted): its meshes' draws that have a tree of the far forest stop
        /// where it takes over from now on (<see cref="Mesh.ImpostorTerm"/>), and whatever else draws those meshes as
        /// an entity gets a tree of its own (World.LooseTrees).</summary>
        internal static void Hold(Impostor impostor)
        {
            if (impostor.Holds++ > 0) return;
            foreach (var (mesh, scale) in impostor.Meshes)
                if (mesh.HoldImpostor(impostor, scale, true)) World.LooseTrees.MeshHeld(mesh);
        }

        /// <summary>
        /// Where the impostors take over changed (the view's lines, LODScale, <see cref="Magnify"/>): the meshes they
        /// stand in for and the far forest's kinds take the new distance together, so neither leaves a gap.
        /// <paramref name="rings"/>: the world cells' rings are made again too, for the view as it is now
        /// (<see cref="SetReference"/>; every owner's cells are made again: a second or two in a large scene). A ring
        /// that is not is only where a placement's instances end: past it the impostor shows whatever the view.
        /// </summary>
        public static void TermsChanged(bool rings)
        {
            if (rings) SetReference();
            foreach (var impostor in All())
                if (impostor.Holds > 0)
                    foreach (var mesh in impostor.Meshes.Keys) mesh.RefreshImpostorTerm();
            World.WorldCells.Forest.DescribeAgain();
            if (rings) World.WorldCells.FarFormsChanged();
        }

        /// <summary>
        /// <see cref="FarTier.HeldOffWithin"/> came on or went: every mesh an impostor stands in for writes its LOD entries
        /// again, with no hand-over while it is on (MeshRegistry.BuildLodEntry), so its draws reach any distance as the
        /// far tier's hold-off promises; with it off they stop at the hand-over again.
        /// </summary>
        public static void CutsChanged()
        {
            foreach (var impostor in All())
                if (impostor.Holds > 0)
                    foreach (var mesh in impostor.Meshes.Keys) mesh.RefreshImpostorTerm(force: true);
        }

        /// <summary>The view as it is now becomes the one the world cells' rings are made for (<see cref="RingLines"/>,
        /// <see cref="RingLodFactor"/>). Whoever calls it has every owner's rings made again, or none are made yet (a
        /// scene's load is starting).</summary>
        public static void SetReference()
        {
            var camera = Components.Camera.Main;
            if (camera?.Target == null) return;
            float scale = MathF.Max(Engine.Settings.LODScale, 0.01f);
            RingLines = MathF.Max(camera.Target.Height, 16) / scale;
            RingLodFactor = scale * MathF.Sqrt(camera.FoVFactor > 0f ? camera.FoVFactor : 5.8284f);
            s_referenceSet = true;
            s_offFrames = 0;
        }

        private static bool s_referenceSet;
        private static int s_offFrames;

        // Frames the view must stay a fifth off the one the rings were made for before they are made again: a window
        // dragged to another size, an options menu's slider on its way
        private const int OffFrames = 120;

        /// <summary>
        /// The main view's lines over LODScale, once a frame (from <see cref="Pump"/>): what the hand-over distances
        /// are worked out with. They are in the mesh registry and the far forest's kinds, which the GPU reads, so a
        /// change (the view resized, another render scale or upscaler mode, LODScale) is written there when it is seen:
        /// a comparison of two numbers a frame, since no one event says all of those.
        /// </summary>
        private static void TrackView()
        {
            var camera = Components.Camera.Main;
            if (camera?.Target == null) return;
            float lines = MathF.Max(camera.Target.Height, 16) / MathF.Max(Engine.Settings.LODScale, 0.01f);
            if (MathF.Abs(lines - SharpLines) > 0.01f * SharpLines)
            {
                SharpLines = lines;
                TermsChanged(rings: false);
            }

            // The rings were made for another view (its lines or LODScale; a zoom is a moment, and RingRoom is for it):
            // made again once it has stayed
            if (!s_referenceSet)
            {
                bool any = Count > 0;
                SetReference();
                if (any) TermsChanged(rings: true);
            }
            else if (MathF.Abs(lines - RingLines) > 0.2f * RingLines)
            {
                if (++s_offFrames >= OffFrames) TermsChanged(rings: true);
            }
            else s_offFrames = 0;
        }

        internal static void Release(Impostor impostor)
        {
            if (--impostor.Holds > 0) return;
            foreach (var (mesh, scale) in impostor.Meshes) mesh.HoldImpostor(impostor, scale, false);
            // Nothing draws with it any more (its last owner went, a scene was left): its atlases go. Asked for again,
            // it is read from the cache in a few milliseconds.
            Drop(impostor);
        }

        // Out of the lists: nobody is handed it again
        private static void Unlist(Impostor impostor)
        {
            foreach (var pair in s_made.Where(p => ReferenceEquals(p.Value, impostor)).Select(p => p.Key).ToArray()) s_made.Remove(pair);
            foreach (var id in s_ofMesh.Where(p => ReferenceEquals(p.Value, impostor)).Select(p => p.Key).ToArray()) s_ofMesh.Remove(id);
            if (impostor.CacheKey != null && s_byKey.TryGetValue(impostor.CacheKey, out var kept) && ReferenceEquals(kept, impostor))
                s_byKey.Remove(impostor.CacheKey);
        }

        // Out of the lists, its atlases let go (once)
        private static void Drop(Impostor impostor)
        {
            Unlist(impostor);
            if (impostor.Gone) return;
            impostor.Gone = true;
            Engine.Device?.DeferDispose(impostor.Colour);
            Engine.Device?.DeferDispose(impostor.Shape);
        }

        /// <summary>Every impostor goes; the next ask captures again (a changed prefab, changed settings here).</summary>
        public static void Forget()
        {
            foreach (var i in All())
                if (i.Holds <= 0) Drop(i);   // one the far forest still draws with goes when it lets go
            s_made.Clear();
            s_byKey.Clear();
            s_ofMesh.Clear();
            s_tries.Clear();
        }

        // ── Directions and picture planes: impostor.hlsli's, to the letter ──

        private static Vector3 SphereDecode(Vector2 uv)
        {
            var e = uv * 2f - Vector2.One;
            var d = new Vector3(e.X, 1f - MathF.Abs(e.X) - MathF.Abs(e.Y), e.Y);
            float t = Math.Clamp(-d.Y, 0f, 1f);
            d.X += d.X >= 0f ? -t : t;
            d.Z += d.Z >= 0f ? -t : t;
            return Vector3.Normalize(d);
        }

        // A surface's normal as its view holds it (impostor.hlsli ImpostorNormalDecode): in the view's own frame (right,
        // up, towards the viewer), where what the view shows faces the viewer, as a half sphere folded onto the square.
        // No seam lies inside it, so neighbouring texels and the mips may be averaged; a whole sphere in the prefab's
        // space, as it was at first, folds the downward normals onto the square's edges, where a filtered texel came
        // out pointing up and the crowns were lit flat.
        private static Vector2 ViewNormalEncode(Vector3 normal, Vector3 right, Vector3 up, Vector3 toViewer)
        {
            var n = new Vector3(Vector3.Dot(normal, right), Vector3.Dot(normal, up), MathF.Max(Vector3.Dot(normal, toViewer), 0f));
            float sum = MathF.Abs(n.X) + MathF.Abs(n.Y) + n.Z;
            if (sum < 1e-6f) return new Vector2(0.5f);
            var p = new Vector2(n.X, n.Y) / sum;
            return new Vector2(p.X + p.Y, p.X - p.Y) * 0.5f + new Vector2(0.5f);
        }

        // In the view's frame: x right, y up, z towards the viewer
        private static Vector3 ViewNormalDecode(Vector2 rg)
        {
            var e = rg * 2f - Vector2.One;
            var p = new Vector2(e.X + e.Y, e.X - e.Y) * 0.5f;
            return Vector3.Normalize(new Vector3(p.X, p.Y, MathF.Max(1f - MathF.Abs(p.X) - MathF.Abs(p.Y), 0f)));
        }

        // A view's texels a side by how large the thing is. The tile is how large on the screen the thing is where its
        // impostor takes over (Magnify x the tile in pixels), so a smaller tile hands over later and leaves more of the
        // mesh's LODs in use. A plant is never under half the full tile: a bush of 3.6 m with 64 texels takes over about
        // 50 m off (1080 lines, 45 degrees), where its mesh would go to an eighth of its leaves, each three times the
        // size; with 32 it was 100 m, past two more of those LODs (the user: "bad LODs (geometry clumps)").
        private static int TileFor(bool upright, float radius)
        {
            int full = upright ? UprightTile : FreeTile;
            float large = upright ? 6f : 3f;    // a tree stands 12 m and more; a rock of the kits is 6 m and more across
            if (upright) return radius >= large ? full : Math.Max(full / 2, 16);
            return radius >= large ? full : radius >= large * 0.4f ? Math.Max(full / 2, 16) : Math.Max(full / 4, 16);
        }

        private static Vector3 HemiDecode(Vector2 uv)
        {
            var e = uv * 2f - Vector2.One;
            var p = new Vector2(e.X + e.Y, e.X - e.Y) * 0.5f;
            return Vector3.Normalize(new Vector3(p.X, MathF.Max(1f - MathF.Abs(p.X) - MathF.Abs(p.Y), 0f), p.Y));
        }

        private static Vector3 FrameDirection(int fx, int fy, int frames, bool hemi)
        {
            var uv = new Vector2(fx, fy) / MathF.Max(frames - 1, 1);
            return hemi ? HemiDecode(uv) : SphereDecode(uv);
        }

        private static void FrameAxes(Vector3 d, out Vector3 right, out Vector3 up)
        {
            var r = new Vector3(-d.Z, 0f, d.X);
            float l2 = r.LengthSquared();
            right = l2 > 1e-8f ? r / MathF.Sqrt(l2) : Vector3.UnitX;
            up = Vector3.Cross(-d, right);
        }

        // ── The capture ──

        // One mesh part of the prefab's finest LOD, where it sits under the root, and the material it is drawn with
        private readonly record struct Piece(Mesh Mesh, int Part, Material Material, Matrix4x4 World, int MaterialSlot);

        private static Impostor? Capture(Prefab prefab, MaterialSwap? swap)
        {
            var watch = Stopwatch.StartNew();
            var device = Engine.Device;
            if (device == null || device.IsDeviceLost) return null;

            // What it draws: every enabled renderer's chain heads (its finest LOD, and the parts outside the chains)
            var draws = new List<Piece>();
            var materials = new List<Material>();
            bool vegetation = false, upright = false, shadeLevels = false;
            float cardsTerm = 0f;
            foreach (var rd in PrefabShapes.RenderersOf(prefab))
            {
                if (!rd.Enabled || rd.Mesh == null) continue;
                // Its materials by slot, from the chains the renderer registers
                var bySlot = new Dictionary<int, Material>();
                foreach (var (head, chainMaterial) in rd.Chains)
                    if (head >= 0 && head < rd.Mesh.MeshParts.Count) bySlot[rd.Mesh.MeshParts[head].MaterialSlot] = chainMaterial;
                // The finest LOD's parts and the parts in no LOD. Not the chains' heads: a chain that only starts at a
                // coarser LOD has its first part there, and a tree's crossmesh is such a chain. Drawn with LOD0 it put
                // the two crossed cards into every view of the first atlases (the user saw the cross through the crowns).
                IEnumerable<int> finest = rd.Mesh.LODs.Count > 0
                    ? rd.Mesh.LODs[0].MeshPartIndices.Concat(rd.Mesh.NonLodPartIndices ?? Array.Empty<int>())
                    : Enumerable.Range(0, rd.Mesh.MeshParts.Count);
                foreach (int part in finest)
                {
                    if (part < 0 || part >= rd.Mesh.MeshParts.Count) continue;
                    var meshPart = rd.Mesh.MeshParts[part];
                    if (!meshPart.Enabled || meshPart.NumIndices <= 0) continue;
                    if (!bySlot.TryGetValue(meshPart.MaterialSlot, out var own)) continue;
                    var material = swap?.Map(own) ?? own;
                    if (material == null || material.MaterialID < 0) continue;
                    // Cards are a far form of their own, never part of what an impostor shows
                    if ((material.Effect?.Name ?? "").Contains("crossmesh", StringComparison.OrdinalIgnoreCase)) continue;
                    if (!HasPass(material, "Opaque"))
                    {
                        if (!s_warnedPass) Debug.LogWarning("Impostors", $"'{prefab.Name}': a part's material '{material.Effect?.Name}' has no Opaque pass and is left out of impostors");
                        s_warnedPass = true;
                        continue;
                    }
                    int slot = materials.IndexOf(material);
                    if (slot < 0) { slot = materials.Count; materials.Add(material); }
                    draws.Add(new Piece(rd.Mesh, part, material, rd.ToRoot, slot));
                    string effect = material.Effect?.Name ?? "";
                    if (effect.Contains("foliage", StringComparison.OrdinalIgnoreCase))
                    {
                        vegetation = true;
                        if (SnowByLevels(rd.Mesh, part, material)) shadeLevels = true;
                    }
                }
                // A tree, in leaf or bare (a snag): it has a crossmesh, so it stands upright and only turns about up
                foreach (var (_, chainMaterial) in rd.Chains)
                    if ((chainMaterial.Effect?.Name ?? "").Contains("crossmesh", StringComparison.OrdinalIgnoreCase)) upright = true;
                // Where its last LOD, the cards, would start: the impostor takes over no later than there
                if (rd.CoarseCards) cardsTerm = MathF.Max(cardsTerm, rd.CoarseTerm);
            }
            if (draws.Count == 0)
            {
                // Nothing of it a G-buffer takes (no part with a material that has an Opaque pass: a decal, a ground
                // patch): no impostor, and no asking again. Said once, since a generator asked for one (Far = Impostor).
                Debug.Log("Impostors", $"'{prefab.Name}': no impostor, none of its parts is drawn into the G-buffer");
                return null;
            }

            // One mesh under the root, unmoved: the same pictures as that mesh's own impostor (OfMesh), so named by it
            string source = prefab.Guid;
            var all = PrefabShapes.RenderersOf(prefab);
            if (all.Length == 1 && all[0].ToRoot.IsIdentity && !string.IsNullOrEmpty(all[0].Mesh?.Guid)) source = all[0].Mesh.Guid;
            return CaptureFrom(prefab.Name ?? "", source, draws, materials, vegetation, upright, cardsTerm, shadeLevels);
        }

        // A foliage part whose snow its leaves' levels decide, as gbuffer_foliage.fx has it: its cards carry levels and its
        // material has a normal map (foliage without one is lit as a fake volume and keeps the cover map's snow). A bush
        // with levels but no normal map was flagged at first, and its impostor lost the sky share that keeps bushes from
        // coming out pale beside their meshes (2026-11-30)
        private static bool SnowByLevels(Mesh mesh, int part, Material material)
            => (mesh.PartFlags(part) & MeshRegistry.MeshFlags.ShadeLevels) != 0
               && ((material.Textures.TryGetValue("Normal", out var n) && n != null)
                   || (material.Textures.TryGetValue("NormalTex", out n) && n != null));

        // The capture of what was gathered: bounds, the cache or the views, the atlases
        private static Impostor? CaptureFrom(string name, string sourceGuid, List<Piece> draws, List<Material> materials,
            bool vegetation, bool upright, float cardsTerm, bool shadeLevels)
        {
            var watch = Stopwatch.StartNew();
            var device = Engine.Device;
            if (device == null || device.IsDeviceLost) return null;

            // Its bounds in its own space: the box's middle, and how far its vertices reach from the upright line through
            // it and from it. An upright one's views all have `right` level, so its window is as wide as it reaches
            // sideways and as high as it reaches at all (seen from a height its top and its foot spread out).
            var min = new Vector3(float.MaxValue); var max = new Vector3(float.MinValue);
            VisitVertices(draws, p => { min = Vector3.Min(min, p); max = Vector3.Max(max, p); });
            if (min.X > max.X)
            {
                s_nothing = $"the vertices of its {draws.Count} part(s) are not in memory";
                return null;
            }
            var centre = (min + max) * 0.5f;
            float across2 = 0f, reach2 = 0f;
            VisitVertices(draws, p =>
            {
                var q = p - centre;
                across2 = MathF.Max(across2, q.X * q.X + q.Z * q.Z);
                reach2 = MathF.Max(reach2, q.LengthSquared());
            });
            bool hemi = vegetation || upright;
            float radius = MathF.Max(MathF.Sqrt(reach2), 0.01f);
            int tile = TileFor(hemi, radius);
            int frames = Math.Clamp(hemi ? Frames : FreeFrames, 2, 32);
            float margin = 1f + 2f / tile + 0.02f;   // a texel's border and what the wind's rest pose moves
            float halfWidth = (hemi ? MathF.Max(MathF.Sqrt(across2), 0.01f) : radius) * margin;
            float halfHeight = radius * margin;
            float depth = radius * margin;

            var impostor = new Impostor
            {
                Name = name, Frames = frames, Tile = tile, Hemi = hemi, Vegetation = vegetation, ShadeLevels = shadeLevels,
                Centre = centre, HalfWidth = halfWidth, HalfHeight = halfHeight, Depth = depth, Radius = radius,
                CardsTerm = cardsTerm,
            };
            // Its box, a texel of a view wider all round: a filtered texel at a silhouette's tip covers that much more
            if (!hemi) impostor.BoxHalf = (max - min) * 0.5f + new Vector3(2f * halfWidth / tile);

            foreach (var d in draws)
            {
                float scale = World.PrefabShapes.MaxAxisScale(d.World);
                impostor.Meshes[d.Mesh] = impostor.Meshes.TryGetValue(d.Mesh, out float had) ? MathF.Min(had, scale) : scale;
            }

            // From the cache, if nothing it is captured from was imported since
            string? key = CacheKeyOf(sourceGuid, impostor, materials);
            if (key != null && s_byKey.TryGetValue(key, out var same)) return same;
            impostor.CacheKey = key;
            var stampGuids = key != null ? StampGuidsOf(sourceGuid, draws, materials) : null;
            long stamp = stampGuids != null ? StampOf(stampGuids) : 0;
            if (key != null && TryLoadCached(key, stamp, impostor))
            {
                impostor.CaptureMs = watch.Elapsed.TotalMilliseconds;
                LoadMsTotal += impostor.CaptureMs;
                LoadedFromCache++;
                return impostor;
            }

            var held = new HashSet<Material>(materials);
            OnDemandTextures.HoldNow(held);
            // Never with a texture that has not arrived: its material draws the pending one in its place (grey, no
            // alpha: wood without bark, no leaves at all), and the picture would go into the cache as it is. Asked
            // again shortly instead (Of's tries).
            foreach (var m in held)
                foreach (var texture in m.Textures.Values)
                    if (texture is { OnDemand: true, Arrived: false, DemandFailed: false })
                    {
                        s_nothing = $"its texture '{texture.Name}' is not on the GPU yet";
                        foreach (var h in held) h.Release();
                        return null;
                    }
            Atlases atlases;
            s_drawsSkipped = 0;
            try { atlases = DrawViews(device, impostor, draws, materials); }
            finally { foreach (var m in held) m.Release(); }
            if (atlases.Covered == 0)
            {
                s_nothing = $"its {draws.Count} part(s) covered nothing in {frames * frames} views ({s_drawsSkipped} draws had no pipeline state)";
                return null;
            }

            atlases.Finish(impostor);
            impostor.Colour = Texture.CreateAsync(device, atlases.Data(atlases.Colour, Format.R8G8B8A8_UNorm_SRgb, $"impostor:{impostor.Name}:colour"));
            impostor.Shape = Texture.CreateAsync(device, atlases.Data(atlases.Shape, Format.R8G8B8A8_UNorm, $"impostor:{impostor.Name}:shape"));
            impostor.VramBytes = 2L * atlases.Colour.Sum(m => (long)m.Length);
            impostor.Material = new Material(new Effect("gbuffer_impostor"));
            impostor.Material.SetTexture("Albedo", impostor.Colour);
            impostor.Material.SetTexture("Normal", impostor.Shape);
            if (key != null)
                QueueCompression(impostor, key, stamp, atlases.Colour, atlases.Shape, atlases.Size,
                    new CacheInputs(sourceGuid, materials.Select(m => m.Guid).ToArray(), stampGuids!.ToArray()));
            // A published game has no texconv and should not need one: what it captures itself was not in its packs
            if (!Engine.HostedByEditor)
                Debug.LogWarning("Impostors", $"'{name}' is not in the game's packs: captured at run time, uncompressed " +
                    $"({impostor.VramBytes / 1048576.0:0.0} MiB, {watch.Elapsed.TotalMilliseconds:0} ms). Load its scene in the editor before publishing.");
            impostor.CaptureMs = watch.Elapsed.TotalMilliseconds;
            CaptureMsTotal += impostor.CaptureMs;
            int ss = Math.Clamp(Supersample, 1, 6);
            double share = atlases.Covered / ((double)frames * frames * tile * tile * ss * ss);
            Debug.LogAlways($"[Impostors] '{impostor.Name}': {frames}x{frames} views of {tile} texels ({(hemi ? "upper half" : "whole sphere")}), " +
                $"{draws.Count} parts, window {2 * halfWidth:0.0} x {2 * halfHeight:0.0} m, {share:P0} covered, " +
                $"{impostor.VramBytes / 1048576.0:0.0} MiB, {impostor.CaptureMs:0} ms");

            // For looking at an atlas (the editor's /api/impostor/capture): its finest level as two pictures, the colour
            // with its coverage as alpha, and the shape's normal and depth (red, green; blue) without its occlusion
            if (DumpFolder is { Length: > 0 } dump && System.IO.Directory.Exists(dump))
            {
                string safe = string.Concat(impostor.Name.Select(ch => char.IsLetterOrDigit(ch) || ch == '_' ? ch : '_'));
                TextureReadback.SavePng(System.IO.Path.Combine(dump, $"{safe}_colour.png"), atlases.Colour[0], atlases.Size, atlases.Size);
                var shape = (byte[])atlases.Shape[0].Clone();
                var occlusion = new byte[shape.Length];
                for (int i = 0; i < shape.Length; i += 4)
                {
                    occlusion[i] = occlusion[i + 1] = occlusion[i + 2] = shape[i + 3];
                    occlusion[i + 3] = shape[i + 3] = 255;
                }
                TextureReadback.SavePng(System.IO.Path.Combine(dump, $"{safe}_shape.png"), shape, atlases.Size, atlases.Size);
                TextureReadback.SavePng(System.IO.Path.Combine(dump, $"{safe}_occlusion.png"), occlusion, atlases.Size, atlases.Size);
            }
            return impostor;
        }

        private static bool HasPass(Material material, string name)
        {
            foreach (var p in material.GetPasses())
                if (p.EffectPass.Name == name) return true;
            return false;
        }

        // Every vertex its parts draw, in the prefab's space (the CPU's copy; a mesh without one gives its part's box)
        private static void VisitVertices(List<Piece> draws, Action<Vector3> visit)
        {
            foreach (var d in draws)
            {
                var part = d.Mesh.MeshParts[d.Part];
                var positions = d.Mesh.Positions;
                var indices = d.Mesh.CpuIndices;
                if (positions != null && indices != null)
                {
                    int end = Math.Min(part.BaseIndex + part.NumIndices, indices.Length);
                    for (int i = part.BaseIndex; i < end; i++)
                    {
                        int v = (int)indices[i] + part.BaseVertex;
                        if ((uint)v < (uint)positions.Length) visit(Vector3.Transform(positions[v], d.World));
                    }
                }
                else
                {
                    var box = part.BoundingBox;
                    for (int i = 0; i < 8; i++)
                        visit(Vector3.Transform(new Vector3((i & 1) != 0 ? box.Max.X : box.Min.X, (i & 2) != 0 ? box.Max.Y : box.Min.Y, (i & 4) != 0 ? box.Max.Z : box.Min.Z), d.World));
                }
            }
        }

        // Draws every view and gathers it into the atlases' finest level
        private static unsafe Atlases DrawViews(GraphicsDevice device, Impostor imp, List<Piece> draws, List<Material> materials)
        {
            int ss = Math.Clamp(Supersample, 1, 6);
            int size = imp.Tile * ss;
            var atlases = new Atlases(imp.Frames, imp.Tile, imp.Depth);

            // The G-buffer the views are drawn into, kept from capture to capture (the device has few target descriptors)
            var set = TargetSet.Of(device, size);
            var targets = set.Targets;
            var depthTarget = set.Depth;
            var readbacks = set.Readbacks;
            var pitch = set.Pitch;
            GraphicsBuffer? descriptors = null, sorted = null, transforms = null;
            ID3D12Resource? blocks = null;
            try
            {
                var handles = new CpuDescriptorHandle[targets.Length];
                for (int i = 0; i < targets.Length; i++) handles[i] = targets[i].RtvHandle;

                // What comes back: albedo, normal, data and the depth buffer (orthographic and reversed: 1 nearest, 0 nothing)
                var sources = new ID3D12Resource[] { targets[0].Native, targets[1].Native, targets[2].Native, depthTarget.Native };

                // One instance per draw: its descriptor, its place in the draw order and its matrix (transposed, as
                // TransformBuffer keeps them)
                descriptors = GraphicsBuffer.CreateUpload<InstanceDescriptor>(draws.Count, mapped: true);
                sorted = GraphicsBuffer.CreateUpload<uint>(draws.Count, mapped: true);
                transforms = GraphicsBuffer.CreateUpload<Matrix4x4>(draws.Count, mapped: true);
                var dp = descriptors.WritePtr<InstanceDescriptor>();
                var sp = sorted.WritePtr<uint>();
                var tp = transforms.WritePtr<Matrix4x4>();
                for (int i = 0; i < draws.Count; i++)
                {
                    var d = draws[i];
                    if (d.Mesh.GetMeshPartId(d.Part) < 0) d.Mesh.RegisterMeshParts();
                    dp[i] = new InstanceDescriptor
                    {
                        TransformSlot = (uint)i,
                        MaterialId = (uint)d.Material.MaterialID,
                        CustomDataIdx = (uint)Math.Max(d.Material.Effect?.DefaultInstanceSlot ?? 0, 0),
                        MeshPartIdx = (uint)d.Part & 0xFFu,
                    };
                    sp[i] = (uint)i;
                    tp[i] = Matrix4x4.Transpose(d.World);
                }
                MeshRegistry.Upload(device);

                // A view's scene constants per material, bound in place of the material's own
                blocks = device.CreateUploadBuffer(materials.Count * BlockBytes);
                void* mapped;
                blocks.Map(0, null, &mapped);
                var blockBytes = new Span<byte>(mapped, materials.Count * BlockBytes);
                blockBytes.Clear();

                s_allocator ??= device.NativeDevice.CreateCommandAllocator(CommandListType.Direct);
                if (s_cmd == null)
                {
                    s_cmd = device.NativeDevice.CreateCommandList<ID3D12GraphicsCommandList>(0, CommandListType.Direct, s_allocator);
                    s_cmd.Close();
                }
                var cmd = s_cmd;
                StreamingManager.Instance?.Flush();
                device.WaitForCopyQueue();

                bool first = true;
                for (int fy = 0; fy < imp.Frames; fy++)
                for (int fx = 0; fx < imp.Frames; fx++)
                {
                    var dir = FrameDirection(fx, fy, imp.Frames, imp.Hemi);
                    FrameAxes(dir, out var right, out var up);
                    var forward = -dir;
                    var c = imp.Centre;
                    var view = new Matrix4x4(
                        right.X, up.X, forward.X, 0,
                        right.Y, up.Y, forward.Y, 0,
                        right.Z, up.Z, forward.Z, 0,
                        -Vector3.Dot(c, right), -Vector3.Dot(c, up), -Vector3.Dot(c, forward), 1);
                    // Orthographic, reversed: the picture plane through the centre at depth 0.5, ±Depth to 1 and 0
                    var projection = new Matrix4x4(
                        1f / imp.HalfWidth, 0, 0, 0,
                        0, 1f / imp.HalfHeight, 0, 0,
                        0, 0, -0.5f / imp.Depth, 0,
                        0, 0, 0.5f, 1);

                    s_allocator.Reset();
                    cmd.Reset(s_allocator);
                    cmd.SetDescriptorHeaps(1, new[] { device.SrvHeap });
                    uint materialsIdx = Material.BindMaterialsBuffer(cmd, device);
                    if (first && !set.Drawn)
                    {
                        // They stay targets from here on (nothing else reads them)
                        foreach (var t in targets) cmd.ResourceBarrierTransition(t.Native, ResourceStates.Common, ResourceStates.RenderTarget);
                        cmd.ResourceBarrierTransition(depthTarget.Native, ResourceStates.Common, ResourceStates.DepthWrite);
                        set.Drawn = true;
                    }
                    first = false;
                    cmd.OMSetRenderTargets(handles, depthTarget.DsvHandle);
                    cmd.RSSetViewport(new Viewport(0, 0, size, size, 0f, 1f));
                    cmd.RSSetScissorRect(new RectI(0, 0, size, size));
                    foreach (var h in handles) cmd.ClearRenderTargetView(h, new Color4(0f, 0f, 0f, 0f));
                    cmd.ClearDepthStencilView(depthTarget.DsvHandle, ClearFlags.Depth, 0f, 0);
                    cmd.IASetPrimitiveTopology(Vortice.Direct3D.PrimitiveTopology.TriangleList);

                    for (int i = 0; i < draws.Count; i++)
                    {
                        var d = draws[i];
                        var material = d.Material;
                        material.SetPass("Opaque");
                        if (material.PipelineState == null) { s_drawsSkipped++; continue; }
                        material.Apply(cmd, device);

                        // The frame's scene constants as this material has them, with this view's camera
                        var block = blockBytes.Slice(d.MaterialSlot * BlockBytes, BlockBytes);
                        var scene = material.ConstantBuffers.FirstOrDefault(cb => cb.Name == "SceneConstants");
                        if (scene != null)
                        {
                            var values = scene.Values;
                            values.Slice(0, Math.Min(values.Length, BlockBytes)).CopyTo(block);
                            WriteView(scene, block, view, projection, c + dir * (4f * imp.Depth), size);
                            cmd.SetGraphicsRootConstantBufferView(1, blocks.GPUVirtualAddress + (ulong)(d.MaterialSlot * BlockBytes));
                        }

                        var part = d.Mesh.MeshParts[d.Part];
                        Set(2, (uint)Math.Max(d.Mesh.GetMeshPartId(d.Part), 0));
                        Set(3, (uint)i);
                        Set(4, descriptors.SrvIndex);
                        Set(5, sorted.SrvIndex);
                        Set(6, MeshRegistry.SrvIndex);
                        Set(7, materialsIdx);
                        Set(8, transforms.SrvIndex);
                        Set(16, 0);
                        Set(17, 0);
                        cmd.DrawInstanced((uint)part.NumIndices, 1, 0, 0);
                    }

                    for (int i = 0; i < 4; i++)
                    {
                        var state = i == 3 ? ResourceStates.DepthWrite : ResourceStates.RenderTarget;
                        cmd.ResourceBarrierTransition(sources[i], state, ResourceStates.CopySource);
                        var footprint = new PlacedSubresourceFootPrint
                        {
                            Offset = 0,
                            Footprint = new SubresourceFootPrint(sources[i].Description.Format, (uint)size, (uint)size, 1, pitch[i]),
                        };
                        cmd.CopyTextureRegion(new TextureCopyLocation(readbacks[i]!, footprint), 0, 0, 0, new TextureCopyLocation(sources[i], 0), null);
                        cmd.ResourceBarrierTransition(sources[i], ResourceStates.CopySource, state);
                    }
                    cmd.Close();
                    device.SubmitAndWait(cmd);
                    if (device.IsDeviceLost) return atlases;

                    void* albedo, normal, data, depthPixels;
                    readbacks[0]!.Map(0, null, &albedo);
                    readbacks[1]!.Map(0, null, &normal);
                    readbacks[2]!.Map(0, null, &data);
                    readbacks[3]!.Map(0, null, &depthPixels);
                    atlases.Gather(fx, fy, ss, right, up, dir, (byte*)albedo, pitch[0], (byte*)normal, pitch[1], (byte*)data, pitch[2], (byte*)depthPixels, pitch[3]);
                    for (int i = 0; i < 4; i++) readbacks[i]!.Unmap(0);

                    void Set(uint slot, uint value) => cmd.SetGraphicsRoot32BitConstant(0, value, slot);
                }

                blocks.Unmap(0);
            }
            finally
            {
                // Every list that named them has run (SubmitAndWait); they go with the frames in flight all the same
                device.DeferDispose(descriptors);
                device.DeferDispose(sorted);
                device.DeferDispose(transforms);
                device.DeferDispose(blocks);
            }
            return atlases;
        }

        // A G-buffer of a size with its depth buffer and what its views are copied back into: one per size, kept
        private sealed class TargetSet
        {
            public RenderTexture2D[] Targets = Array.Empty<RenderTexture2D>();
            public DepthTexture2D Depth = null!;
            public ID3D12Resource[] Readbacks = Array.Empty<ID3D12Resource>();
            public uint[] Pitch = new uint[4];
            public bool Drawn;      // its textures are in the states the views leave them in

            private static readonly Dictionary<int, TargetSet> s_sets = new();

            public static TargetSet Of(GraphicsDevice device, int size)
            {
                if (s_sets.TryGetValue(size, out var set)) return set;
                // Material.GBufferFormats' order: every G-buffer pipeline names all seven
                var formats = new[]
                {
                    Format.R16G16B16A16_Float, Format.R16G16B16A16_SNorm, Format.R8G8B8A8_UNorm, Format.R32_Float,
                    Format.R32_UInt, Format.R16G16_Float, Format.R16G16_Float,
                };
                set = new TargetSet { Targets = new RenderTexture2D[formats.Length], Readbacks = new ID3D12Resource[4] };
                for (int i = 0; i < formats.Length; i++) set.Targets[i] = new RenderTexture2D(device, size, size, formats[i]);
                set.Depth = new DepthTexture2D(size, size, Format.D32_Float, true);
                int[] texelBytes = { 8, 8, 4, 4 };   // albedo, normal, data, depth
                for (int i = 0; i < 4; i++)
                {
                    set.Pitch[i] = (uint)((size * texelBytes[i] + 255) & ~255);
                    set.Readbacks[i] = device.NativeDevice.CreateCommittedResource(new HeapProperties(HeapType.Readback), HeapFlags.None,
                        ResourceDescription.Buffer((ulong)set.Pitch[i] * (uint)size), ResourceStates.CopyDest);
                }
                s_sets[size] = set;
                return set;
            }
        }

        // This view's camera into a copy of the scene constants: no wind, no far tier, nothing of one placement
        private static void WriteView(ConstantBuffer scene, Span<byte> block, Matrix4x4 view, Matrix4x4 projection, Vector3 eye, int size)
        {
            var viewProjection = view * projection;
            Matrix4x4.Invert(view, out var viewInverse);
            Matrix4x4.Invert(viewProjection, out var cameraInverse);
            // What takes positions relative to the camera: the same view-projection, moved back by the eye
            var relative = Matrix4x4.CreateTranslation(eye) * viewProjection;
            Put(scene, block, "View", view);
            Put(scene, block, "Projection", projection);
            Put(scene, block, "ViewProjection", viewProjection);
            Put(scene, block, "ViewInverse", viewInverse);
            Put(scene, block, "CameraInverse", cameraInverse);
            Put(scene, block, "CameraRelativeVP", relative);
            Put(scene, block, "CamPos", eye);
            Put(scene, block, "ViewportSize", new Vector2(size, size));
            Put(scene, block, "PickPixel", new Vector2(-1e6f, -1e6f));
            Put(scene, block, "WindDirection", Vector3.Zero);
            Put(scene, block, "WindStrength", 0f);
            Put(scene, block, "WindPhase", 0f);
            Put(scene, block, "WindOffset", Vector2.Zero);
            Put(scene, block, "PrevWindDirection", Vector3.Zero);
            Put(scene, block, "PrevWindStrength", 0f);
            Put(scene, block, "PrevWindPhase", 0f);
            Put(scene, block, "PrevWindOffset", Vector2.Zero);
            Put(scene, block, "FarTierBand", 0f);
            // Motion: a still picture (orthographic: w stays 1)
            Put(scene, block, "MotionVP", relative);
            Put(scene, block, "PrevMotionVP", relative);
            Put(scene, block, "PrevCamPos", eye);
            Put(scene, block, "PrevTransformsIdx", 0u);
            Put(scene, block, "CaptureNeutral", 1f);
        }

        private static void Put<T>(ConstantBuffer scene, Span<byte> block, string name, T value) where T : unmanaged
        {
            if (!scene.TryGetOffset(name, out int offset)) return;
            var bytes = MemoryMarshal.AsBytes(MemoryMarshal.CreateSpan(ref value, 1));
            if (offset + bytes.Length <= block.Length) bytes.CopyTo(block.Slice(offset));
        }

        // ── The atlases on the CPU ──

        private sealed class Atlases
        {
            public readonly int Frames, Tile, Size;
            public readonly List<byte[]> Colour = new(), Shape = new();   // by mip: RGBA8, Size >> mip a side
            public long Covered;                                          // samples that hit something
            private readonly bool[] _filled;                              // finest level: a texel some sample covered
            private readonly float[] _height;                             // finest level: metres the surface stands off its view's plane
            private readonly Vector3[] _right, _up, _towards;             // each view's frame
            private readonly float _depth;                                // the views' depth range either way
            private double _rough, _metal, _translucent;
            private long _leaf;                                           // covered samples of plants (the vegetation flag)

            private static readonly byte[] s_toSrgb = MakeToSrgb();
            private static readonly float[] s_toLinear = MakeToLinear();

            public Atlases(int frames, int tile, float depth)
            {
                _depth = depth;
                Frames = frames;
                Tile = tile;
                Size = frames * tile;
                Colour.Add(new byte[Size * Size * 4]);
                Shape.Add(new byte[Size * Size * 4]);
                _filled = new bool[Size * Size];
                _height = new float[Size * Size];
                _right = new Vector3[frames * frames];
                _up = new Vector3[frames * frames];
                _towards = new Vector3[frames * frames];
            }

            private static byte[] MakeToSrgb()
            {
                var lut = new byte[4097];
                for (int i = 0; i < lut.Length; i++)
                {
                    float l = i / 4096f;
                    float s = l <= 0.0031308f ? l * 12.92f : 1.055f * MathF.Pow(l, 1f / 2.4f) - 0.055f;
                    lut[i] = (byte)Math.Clamp((int)MathF.Round(s * 255f), 0, 255);
                }
                return lut;
            }

            private static float[] MakeToLinear()
            {
                var lut = new float[256];
                for (int i = 0; i < 256; i++)
                {
                    float s = i / 255f;
                    lut[i] = s <= 0.04045f ? s / 12.92f : MathF.Pow((s + 0.055f) / 1.055f, 2.4f);
                }
                return lut;
            }

            private static byte ToSrgb(float linear) => s_toSrgb[(int)(Math.Clamp(linear, 0f, 1f) * 4096f + 0.5f)];
            private static byte ToByte(float v) => (byte)Math.Clamp((int)MathF.Round(v * 255f), 0, 255);

            /// <summary>One view's targets, ss × ss samples a texel, into its tile.</summary>
            public unsafe void Gather(int fx, int fy, int ss, Vector3 right, Vector3 up, Vector3 toViewer, byte* albedo, uint albedoPitch, byte* normal, uint normalPitch,
                byte* data, uint dataPitch, byte* depth, uint depthPitch)
            {
                var colour = Colour[0]; var shape = Shape[0];
                int tile = Tile, size = Size;
                _right[fy * Frames + fx] = right; _up[fy * Frames + fx] = up; _towards[fy * Frames + fx] = toViewer;
                long covered = 0, leaf = 0;
                double rough = 0, metal = 0, translucent = 0;
                var sync = new object();
                Parallel.For(0, tile, () => (Covered: 0L, Leaf: 0L, Rough: 0.0, Metal: 0.0, Translucent: 0.0), (ty, _, local) =>
                {
                    for (int tx = 0; tx < tile; tx++)
                    {
                        float r = 0, g = 0, b = 0, nx = 0, ny = 0, nz = 0, d = 0, ao = 0;
                        int n = 0;
                        for (int sy = 0; sy < ss; sy++)
                        {
                            int y = ty * ss + sy;
                            float* depthRow = (float*)(depth + (long)y * depthPitch);
                            Half* albedoRow = (Half*)(albedo + (long)y * albedoPitch);
                            short* normalRow = (short*)(normal + (long)y * normalPitch);
                            byte* dataRow = data + (long)y * dataPitch;
                            for (int sx = 0; sx < ss; sx++)
                            {
                                int x = tx * ss + sx;
                                float z = depthRow[x];
                                if (z <= 0f) continue;
                                n++;
                                r += (float)albedoRow[x * 4]; g += (float)albedoRow[x * 4 + 1]; b += (float)albedoRow[x * 4 + 2];
                                nx += normalRow[x * 4]; ny += normalRow[x * 4 + 1]; nz += normalRow[x * 4 + 2];
                                d += z;
                                ao += dataRow[x * 4 + 2];
                                local.Rough += dataRow[x * 4] / 255.0;
                                local.Metal += dataRow[x * 4 + 1] / 255.0;
                                if (dataRow[x * 4 + 3] < 192)   // the vegetation flag (0.5; everything else writes 1)
                                {
                                    local.Leaf++;
                                    local.Translucent += Math.Clamp(normalRow[x * 4 + 3] / 32767.0, 0.0, 1.0);
                                }
                            }
                        }
                        if (n == 0) continue;
                        local.Covered += n;
                        float inv = 1f / n;
                        int o = ((fy * tile + ty) * size + fx * tile + tx) * 4;
                        colour[o] = ToSrgb(r * inv); colour[o + 1] = ToSrgb(g * inv); colour[o + 2] = ToSrgb(b * inv);
                        colour[o + 3] = ToByte((float)n / (ss * ss));
                        var normalOf = new Vector3(nx, ny, nz);
                        var encoded = ViewNormalEncode(normalOf.LengthSquared() > 1e-6f ? Vector3.Normalize(normalOf) : toViewer, right, up, toViewer);
                        shape[o] = ToByte(encoded.X); shape[o + 1] = ToByte(encoded.Y);
                        shape[o + 2] = ToByte(d * inv);
                        shape[o + 3] = ToByte(ao * inv / 255f);
                        _filled[o / 4] = true;
                        _height[o / 4] = (d * inv * 2f - 1f) * _depth;
                    }
                    return local;
                }, local =>
                {
                    lock (sync)
                    {
                        covered += local.Covered; leaf += local.Leaf;
                        rough += local.Rough; metal += local.Metal; translucent += local.Translucent;
                    }
                });
                Covered += covered;
                _leaf += leaf;
                _rough += rough; _metal += metal; _translucent += translucent;
            }

            /// <summary>What the atlases do not hold, the edges spread into the empty texels, and the mips.</summary>
            public void Finish(Impostor imp)
            {
                imp.Surface = new Vector2(
                    Covered > 0 ? (float)(_rough / Covered) : 0.8f,
                    imp.Vegetation ? (_leaf > 0 ? (float)(_translucent / _leaf) : 0.5f) : (Covered > 0 ? (float)(_metal / Covered) : 0f));
                BakeOcclusion(imp);
                Spread(Impostors.Dilate);
                int mips = Math.Max(1, (int)Math.Log2(Tile) - 2);   // down to a view of 8 texels
                for (int m = 1; m < mips; m++) AddMip();
            }

            // How much of the sky each texel's surface sees, into the occlusion channel. Every view is a depth picture of
            // the whole prefab, so a point seen in one view is looked up in all the others: where another view's surface
            // stands before it, that direction is shut. A plant counts every direction of its views (its upper half: the
            // sky), since leaves take light from both sides; a solid only those its surface faces. This is the shading a
            // crown's inside and a rock's clefts get from the real meshes' depth near by (GTAO, screen-space shadows),
            // which an impostor's smooth depth gives the screen too little of (the user, 2026-11-28: "the impostors
            // need an AO map").
            private void BakeOcclusion(Impostor imp)
            {
                int tile = Tile, size = Size, frames = Frames, views = frames * frames;
                var shape = Shape[0];
                float halfWidth = imp.HalfWidth, halfHeight = imp.HalfHeight;
                // What may stand before a point and still be the point itself: a texel's reach and the depth's steps
                float slack = MathF.Max(3f * MathF.Max(halfWidth, halfHeight) / tile, _depth * 0.03f);
                bool plant = imp.Vegetation;
                var seenShare = new byte[size * size];
                Parallel.For(0, size, y =>
                {
                    int fy = y / tile, ty = y % tile;
                    for (int x = 0; x < size; x++)
                    {
                        int i = y * size + x;
                        if (!_filled[i]) continue;
                        int fx = x / tile, tx = x % tile, k = fy * frames + fx;
                        var rel = _right[k] * (((tx + 0.5f) / tile * 2f - 1f) * halfWidth)
                                + _up[k] * ((1f - (ty + 0.5f) / tile * 2f) * halfHeight)
                                + _towards[k] * _height[i];
                        var local = ViewNormalDecode(new Vector2(shape[i * 4] / 255f, shape[i * 4 + 1] / 255f));
                        var normal = _right[k] * local.X + _up[k] * local.Y + _towards[k] * local.Z;
                        float seen = 0f, total = 0f;
                        for (int j = 0; j < views; j++)
                        {
                            float facing = Vector3.Dot(normal, _towards[j]);
                            float weight = plant ? 0.5f + 0.5f * facing : facing;
                            if (weight <= 0.02f) continue;
                            total += weight;
                            int px = (int)((Vector3.Dot(rel, _right[j]) / halfWidth * 0.5f + 0.5f) * tile);
                            int py = (int)((0.5f - Vector3.Dot(rel, _up[j]) / halfHeight * 0.5f) * tile);
                            if ((uint)px >= (uint)tile || (uint)py >= (uint)tile) { seen += weight; continue; }
                            int other = ((j / frames) * tile + py) * size + (j % frames) * tile + px;
                            if (!_filled[other] || _height[other] <= Vector3.Dot(rel, _towards[j]) + slack) seen += weight;
                        }
                        seenShare[i] = total > 0f ? (byte)Math.Clamp((int)MathF.Round(255f * seen / total), 0, 255) : (byte)255;
                    }
                });
                // A solid takes all of it. A plant takes PlantSkyShare of it, on top of all of what its own shaders wrote
                // (a tree's canopy occlusion, a bush's leaf levels and its dark hull): with all of the sky share the
                // far forest went dark and grey beside the real trees. Until 2026-11-28 the draw took half of the
                // product instead, the plant's own occlusion with it: right on average for the trees, whose shade is
                // in their leaves' colour, and a bush, whose shade is all in this channel, came out pale beside its mesh.
                // A plant with shade levels takes none: its levels are its depth in the crown already, and its snow is
                // read back from this channel as its leaves' level (common.fx ImpostorSnowShade). With the sky share in
                // it a spruce's impostor came out greener than its mesh, its face more than its fringe (2026-11-30)
                int share = plant ? (imp.ShadeLevels ? 0 : (int)MathF.Round(255f * Math.Clamp(PlantSkyShare, 0f, 1f))) : 255;
                for (int i = 0; i < seenShare.Length; i++)
                    if (_filled[i]) shape[i * 4 + 3] = (byte)(shape[i * 4 + 3] * (255 - (255 - seenShare[i]) * share / 255) / 255);
            }

            // Each empty texel next to filled ones takes their mean, a ring a pass, never across a view's edge
            private void Spread(int passes)
            {
                var colour = Colour[0]; var shape = Shape[0];
                int size = Size, tile = Tile;
                var next = new bool[_filled.Length];
                for (int pass = 0; pass < passes; pass++)
                {
                    Array.Copy(_filled, next, _filled.Length);
                    var filled = _filled;
                    Parallel.For(0, size, y =>
                    {
                        int ty = y % tile;
                        Span<int> around = stackalloc int[4];
                        for (int x = 0; x < size; x++)
                        {
                            int i = y * size + x;
                            if (filled[i]) continue;
                            int tx = x % tile, count = 0;
                            if (tx > 0 && filled[i - 1]) around[count++] = i - 1;
                            if (tx < tile - 1 && filled[i + 1]) around[count++] = i + 1;
                            if (ty > 0 && filled[i - size]) around[count++] = i - size;
                            if (ty < tile - 1 && filled[i + size]) around[count++] = i + size;
                            if (count == 0) continue;
                            for (int ch = 0; ch < 4; ch++)
                            {
                                int cSum = 0, sSum = 0;
                                for (int k = 0; k < count; k++) { cSum += colour[around[k] * 4 + ch]; sSum += shape[around[k] * 4 + ch]; }
                                if (ch < 3) colour[i * 4 + ch] = (byte)(cSum / count);   // its coverage stays 0
                                shape[i * 4 + ch] = (byte)(sSum / count);
                            }
                            next[i] = true;
                        }
                    });
                    Array.Copy(next, _filled, next.Length);
                }
            }

            // The next coarser level: each texel the mean of four (they lie in one view: a view's side is a power of
            // two), colour by coverage where there is any, then the coverage scaled so the share of texels that show
            // (over CoverageCut) stays what it is in the finest level
            private void AddMip()
            {
                var fromColour = Colour[^1]; var fromShape = Shape[^1];
                int from = Size >> (Colour.Count - 1), to = from / 2;
                var colour = new byte[to * to * 4]; var shape = new byte[to * to * 4];
                Parallel.For(0, to, y =>
                {
                    Span<int> src = stackalloc int[4];
                    for (int x = 0; x < to; x++)
                    {
                        src[0] = ((y * 2) * from + x * 2) * 4; src[1] = src[0] + 4;
                        src[2] = src[0] + from * 4; src[3] = src[2] + 4;
                        float r = 0, g = 0, b = 0, a = 0, w = 0, d = 0, ao = 0;
                        var n = Vector3.Zero;
                        for (int k = 0; k < 4; k++)
                        {
                            int s = src[k];
                            float alpha = fromColour[s + 3] / 255f;
                            float weight = alpha + 1e-3f;   // empty texels hold spread colour: they count a little
                            r += s_toLinear[fromColour[s]] * weight; g += s_toLinear[fromColour[s + 1]] * weight; b += s_toLinear[fromColour[s + 2]] * weight;
                            n += ViewNormalDecode(new Vector2(fromShape[s] / 255f, fromShape[s + 1] / 255f)) * weight;
                            d += fromShape[s + 2] * weight; ao += fromShape[s + 3] * weight;
                            a += alpha; w += weight;
                        }
                        int o = (y * to + x) * 4;
                        colour[o] = ToSrgb(r / w); colour[o + 1] = ToSrgb(g / w); colour[o + 2] = ToSrgb(b / w);
                        colour[o + 3] = ToByte(a * 0.25f);
                        var e = ViewNormalEncode(n.LengthSquared() > 1e-8f ? Vector3.Normalize(n) : Vector3.UnitZ, Vector3.UnitX, Vector3.UnitY, Vector3.UnitZ);
                        shape[o] = ToByte(e.X); shape[o + 1] = ToByte(e.Y);
                        shape[o + 2] = (byte)Math.Clamp((int)MathF.Round(d / w), 0, 255);
                        shape[o + 3] = (byte)Math.Clamp((int)MathF.Round(ao / w), 0, 255);
                    }
                });

                // Keep the share that shows
                float target = ShareOver(Colour[0], CoverageCut * 255f);
                float lo = 0.25f, hi = 4f;
                for (int i = 0; i < 12; i++)
                {
                    float mid = 0.5f * (lo + hi);
                    if (ShareOver(colour, CoverageCut * 255f / mid) < target) lo = mid; else hi = mid;
                }
                float scale = 0.5f * (lo + hi);
                for (int i = 3; i < colour.Length; i += 4) colour[i] = (byte)Math.Min(255, (int)MathF.Round(colour[i] * scale));
                Colour.Add(colour);
                Shape.Add(shape);
            }

            private static float ShareOver(byte[] colour, float cut)
            {
                long over = 0;
                for (int i = 3; i < colour.Length; i += 4) if (colour[i] >= cut) over++;
                return over / (colour.Length / 4f);
            }

            /// <summary>A level list as one texture's data.</summary>
            public CpuTextureData Data(List<byte[]> levels, Format format, string name)
            {
                int total = 0;
                foreach (var l in levels) total += l.Length;
                var pixels = new byte[total];
                var mips = new MipLayout[levels.Count];
                int offset = 0;
                for (int m = 0; m < levels.Count; m++)
                {
                    int side = Size >> m;
                    levels[m].CopyTo(pixels, offset);
                    mips[m] = new MipLayout { Offset = offset, RowPitch = side * 4, NumRows = side, Width = side, Height = side };
                    offset += levels[m].Length;
                }
                return new CpuTextureData
                {
                    Path = name, PixelData = pixels, Width = Size, Height = Size, MipLevels = levels.Count, ArraySize = 1,
                    Format = format, IsCompressed = false, Mips = mips,
                };
            }
        }
    }
}
