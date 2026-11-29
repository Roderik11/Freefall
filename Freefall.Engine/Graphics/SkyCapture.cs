using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.InteropServices;
using Vortice.Direct3D12;
using Vortice.Mathematics;
using Freefall.Base;
using Freefall.Components;

namespace Freefall.Graphics
{
    /// <summary>
    /// Sky visibility past the meshes (ATMOSPHERE_PLAN stage 4, part 2): the scene's meshes around the camera drawn as
    /// depth maps seen from 16 directions spread over the sky, so a place sees the sky in a direction when nothing in
    /// that direction's map lies between it and the sky. Walls, roofs, tree crowns (with their gaps: the leaves are
    /// alpha-tested) and the cave kit all count; a room is dark but for what its lamps give. A top-down height capture
    /// cannot see walls: a closed room under it was lit like an open hall.
    ///
    /// The maps cover a square of <see cref="Size"/> metres round the camera, from <see cref="Below"/> under to
    /// <see cref="Above"/> over its height, its centre snapped to a <see cref="Step"/> metre grid. A direction is drawn
    /// again when the centre moves to another grid cell or <see cref="Invalidate"/> is called, one per frame (all of them
    /// in one frame cost 2-2.8 ms at Eldermoor) through the sun shadows' machinery: InstanceBatch.CullShadowAll with this
    /// direction as its first view (the other three cull nothing) and the Shadow pass with a small, clamped slope bias
    /// (Material.SkyCaptureRaster). Characters (skinned batches), the terrain and the grass are left out:
    /// sky_visibility.hlsli does the terrain. Shader side: sky_capture.hlsli; sky_visibility_cs.hlsl for the opaque
    /// surfaces, sky_common.fx SkyVisibility for the rest. Docs: physical_atmosphere.md §11.
    ///
    /// A 17th slice looks straight down (<see cref="Shelter"/>, WEATHER_PLAN stage 2): the highest mesh over each place,
    /// where rain and snow stop (roofs, crowns, overhangs). It is not one of the sky's directions (the visibility passes
    /// loop over the first <see cref="ViewCount"/>) and is drawn first when the captures are due.
    /// </summary>
    public static class SkyCapture
    {
        public const int Resolution = 1024;
        public const int ViewCount = 16;            // sky_capture.hlsli SKY_CAPTURE_VIEWS
        public const int ShelterSlice = ViewCount;  // the top-down slice after the sky's directions
        public const int WaterSlice = ViewCount + 1; // the lakes' and rivers' surfaces alone, top-down, drawn with the shelter
        private const int SliceCount = ViewCount + 2;
        private const int DrawnSlices = ViewCount + 1; // what is due when the captures are: the water slice goes with the shelter
        private const int Rings = 4;
        public const float Size = 256f;             // metres the captured square spans
        public const float Step = 32f;              // its centre snaps to this grid
        public const float Below = 48f, Above = 96f; // metres captured under and over the snapped camera height
        private const float HeightStep = 16f;
        private const float MinCasterTexels = 2f;   // smaller casters are left out
        private const int CullViews = 1;            // the cascade culling's view count: this direction
        private const int FrameCount = 3;

        /// <summary>One direction. Must match SkyCaptureView in sky_capture.hlsli (80 bytes).</summary>
        [StructLayout(LayoutKind.Sequential)]
        private struct View
        {
            public Matrix4x4 VP;
            public Vector3 Direction;
            public float Valid;
        }

        private static readonly Vector3[] Directions = MakeDirections();
        private static readonly View[] _views = new View[SliceCount];

        private static DepthTextureArray2D? _depth;
        private static Material? _waterMaterial;    // the lakes' and rivers' surfaces into the top-down slice (water_shelter.fx)
        private static readonly GraphicsBuffer?[] _viewBuffers = new GraphicsBuffer?[FrameCount];
        private static readonly GraphicsBuffer?[] _cullBuffers = new GraphicsBuffer?[FrameCount];
        private static ResourceStates _depthState = ResourceStates.DepthWrite;
        private static readonly List<InstanceBatch> _batches = new();
        private static readonly ProfilerMarker _marker = ProfilerMarker.Get("Sky captures");

        private static Vector3 _centre = new(float.NaN);
        private static int _pending;                // directions still to draw round the current centre (bit per view)
        private static bool _invalid = true;
        private static int _renderedTick = -1;
        private static int _viewsDrawn;             // for the stats
        private static int _lastBatches;

        /// <summary>For engine_stats: whether on, the captured square's centre, the directions still due (bit mask),
        /// the directions drawn since start, the batches the last one drew, the tick it was drawn.</summary>
        public static object Describe() => new
        {
            enabled = Enabled,
            centre = float.IsNaN(_centre.X) ? null : new[] { _centre.X, _centre.Y, _centre.Z },
            pending = _pending,
            viewsDrawn = _viewsDrawn,
            lastBatches = _lastBatches,
            lastTick = _renderedTick,
        };

        /// <summary>Whether the captures are drawn and read (EngineSettings.SkyVisibility and SkyCaptures).</summary>
        public static bool Enabled => Engine.Settings.SkyVisibility && Engine.Settings.SkyCaptures;

        /// <summary>Draw every direction again (a scene was loaded, meshes were placed or moved).</summary>
        public static void Invalidate() => _invalid = true;

        /// <summary>
        /// Draw the top-down slice again, the sky's directions as they are: a lake's or river's surface was built, or the
        /// water went (WaterBody). They are only in that slice.
        /// </summary>
        public static void InvalidateShelter()
        {
            System.Threading.Interlocked.Or(ref _pending, 1 << ShelterSlice);
            ShelterMap.InvalidateWaters();      // the cover map holds the waters' surfaces too
        }

        // Cosine-weighted about the zenith: ring r at sin²(elevation) = (r + 0.5) / Rings (21°, 38°, 52°, 69°), so each
        // direction counts alike for a surface facing up; four azimuths per ring, each ring turned 22.5° on from the last.
        // Drawn in index order: one azimuth of every ring, then the next.
        private static Vector3[] MakeDirections()
        {
            var dirs = new Vector3[SliceCount];
            int perRing = ViewCount / Rings;
            for (int k = 0; k < perRing; k++)
                for (int r = 0; r < Rings; r++)
                {
                    float elevation = MathF.Asin(MathF.Sqrt((r + 0.5f) / Rings));
                    float azimuth = (k * 360f / perRing + r * 22.5f + 11.25f) * MathF.PI / 180f;
                    dirs[k * Rings + r] = new Vector3(
                        MathF.Cos(elevation) * MathF.Sin(azimuth), MathF.Sin(elevation), MathF.Cos(elevation) * MathF.Cos(azimuth));
                }
            dirs[ShelterSlice] = Vector3.UnitY;
            dirs[WaterSlice] = Vector3.UnitY;
            return dirs;
        }

        private static void EnsureResources()
        {
            if (_depth != null) return;
            _depth = new DepthTextureArray2D(Resolution, Resolution, SliceCount);
            _depthState = ResourceStates.DepthWrite;
            for (int i = 0; i < FrameCount; i++)
            {
                _viewBuffers[i] = GraphicsBuffer.CreateUpload<View>(SliceCount, mapped: true);
                _cullBuffers[i] = GraphicsBuffer.CreateUpload<GPUCuller.CascadeData>(CullViews, mapped: true);
            }
            for (int v = 0; v < SliceCount; v++)
                _views[v] = new View { Direction = Directions[v] };
            // Made now: its pipelines are built on a worker before the first top-down slice wants them
            _waterMaterial = new Material(new Effect("water_shelter"));
        }

        /// <summary>
        /// The top-down capture (rain and snow stop under what it holds): world → its clip space (orthographic, looking
        /// down; depth grows downward), the depth array and its slice; Depth 0 until it has been drawn (or when off).
        /// </summary>
        public static (Matrix4x4 VP, uint Depth, uint Slice) Shelter =>
            Enabled && _depth != null && _views[ShelterSlice].Valid > 0f
                ? (_views[ShelterSlice].VP, _depth.BindlessIndex, (uint)ShelterSlice)
                : (Matrix4x4.Identity, 0u, 0u);

        /// <summary>
        /// The slice of the same depth array (and view, <see cref="Shelter"/>'s) that holds the lakes' and rivers' surfaces
        /// alone: where a surface the rain meets is water (the rain's splashes stir the ripples there). 0 until drawn.
        /// </summary>
        public static uint Water =>
            Enabled && _depth != null && _views[WaterSlice].Valid > 0f ? (uint)WaterSlice : 0u;

        /// <summary>
        /// For the atmosphere's parameters (once per frame): this frame's view buffer (written now and again when a
        /// direction is drawn this frame), the depth maps and the direction count; zeros when off.
        /// </summary>
        public static (uint Views, uint Depth, uint Count) PrepareFrame(int slot)
        {
            if (!Enabled)
            {
                _invalid = true;    // the scene may change meanwhile
                return Current = (0, 0, 0);
            }
            EnsureResources();
            WriteViews(slot);
            return Current = (_viewBuffers[slot]!.SrvIndex, _depth!.BindlessIndex, ViewCount);
        }

        /// <summary>What <see cref="PrepareFrame"/> handed on this frame (zeros when off): the views are this frame's once
        /// <see cref="Render"/> has run (PointLightBuffer.UpdateLamps reads them after it).</summary>
        public static (uint Views, uint Depth, uint Count) Current { get; private set; }

        private static unsafe void WriteViews(int slot)
        {
            var dst = _viewBuffers[slot]!.WritePtr<View>();
            for (int v = 0; v < SliceCount; v++)
                dst[v] = _views[v];
        }

        /// <summary>
        /// Draws the next direction that is due, once per frame (the first view drawn this frame). Call after the shadow
        /// passes: it reuses the batches' shadow culling buffers. Leaves render targets and viewport changed when it
        /// returns true (the caller restores them).
        /// </summary>
        public static bool Render(ID3D12GraphicsCommandList list, Camera camera)
        {
            if (!Enabled || _renderedTick == Engine.TickCount || _depth == null)
                return false;
            var culler = CommandBuffer.Culler;
            var all = CommandBuffer.GetAllBatches(RenderPass.Opaque);
            if (culler == null || all == null)
                return false;

            var eye = (Camera.Main ?? camera).Position;
            var centre = new Vector3(MathF.Round(eye.X / Step) * Step, MathF.Round(eye.Y / HeightStep) * HeightStep,
                MathF.Round(eye.Z / Step) * Step);
            if (_invalid || centre != _centre)
            {
                _centre = centre;
                _pending = (1 << DrawnSlices) - 1;
                _invalid = false;
            }
            if (_pending == 0)
                return false;
            _renderedTick = Engine.TickCount;

            // The shelter first: rain falling through a roof shows at once, a sky direction a frame late does not
            int view = (_pending & (1 << ShelterSlice)) != 0 ? ShelterSlice : BitOperations.TrailingZeroCount(_pending);
            _pending &= ~(1 << view);

            _batches.Clear();
            foreach (var batch in all)
                if (batch.Material.HasPass(RenderPass.Shadow) && batch.Key.Effect?.Name != "gbuffer_skinned")
                    _batches.Add(batch);

            using var _ = _marker.Auto();
            PixMarker.Begin(list, "Sky captures");

            // The culling's one view: this direction
            int slot = Engine.FrameIndex % FrameCount;
            var vp = ViewProjection(Directions[view], _centre);
            unsafe
            {
                var cull = _cullBuffers[slot]!.WritePtr<GPUCuller.CascadeData>();
                var data = new GPUCuller.CascadeData();
                data.SetPlanes(new Frustum(vp).GetPlanesAsVector4());
                data.VP = vp;
                data.PrevVP = vp;
                cull[0] = data;
            }
            _views[view] = new View { VP = vp, Direction = Directions[view], Valid = 1 };
            WriteViews(slot);

            if (_depthState != ResourceStates.DepthWrite)
                list.ResourceBarrierTransition(_depth.Native, _depthState, ResourceStates.DepthWrite);
            var dsv = _depth.SliceDsvHandles[view];
            list.RSSetViewport(new Viewport(0, 0, Resolution, Resolution));
            list.RSSetScissorRect(new RectI(0, 0, Resolution, Resolution));
            list.ClearDepthStencilView(dsv, ClearFlags.Depth, 1.0f, 0);

            var cullBuffer = _cullBuffers[slot]!;
            PixMarker.Begin(list, "Culling");
            // What moves (MeshRenderer.InSkyCaptures off: a ship) is left out: kept while the camera stays in its cell, its
            // darkness would stay where it was drawn while the ship sailed out from under it
            InstanceBatch.CullShadowAll(list, _batches, cullBuffer.SrvIndex, cullBuffer.Native.GPUVirtualAddress,
                shadowHiZSrv: 0, culler, cascadeCount: CullViews, minCasterClip: -MinCasterTexels * 2f / Resolution, receiversUav: 0,
                skipBits: DrawBucket.NoSkyCaptureBit);
            PixMarker.End(list);

            // A single-slice DSV: the vertex shader routes the view to array index 0
            list.OMSetRenderTargets(0, (CpuDescriptorHandle[]?)null, false, dsv);
            PixMarker.Begin(list, "Draws");
            Material.SkyCaptureRaster = true;
            try
            {
                foreach (var batch in _batches)
                {
                    batch.Material.SetPass(RenderPass.Shadow);
                    batch.Material.Apply(list, Engine.Device, null);
                    PixMarker.Begin(list, batch.ProfileName);
                    batch.DrawShadowSinglePass(list, cullBuffer.SrvIndex);
                    PixMarker.End(list);
                }
            }
            finally
            {
                Material.SkyCaptureRaster = false;
            }
            PixMarker.End(list);

            // The lakes' and rivers' surfaces, in the top-down slice only: what rain and snow end on and the splashes are
            // born on. Drawn in the forward pass with no Shadow pass, they were never in it, and the weather fell on through
            // them to the bed. Not in the sky's directions: water hides no sky
            if (view == ShelterSlice)
            {
                DrawWaters(list, vp);
                // And alone into the water slice: what tells the particles that a surface the rain meets is water
                var waterDsv = _depth.SliceDsvHandles[WaterSlice];
                list.ClearDepthStencilView(waterDsv, ClearFlags.Depth, 1.0f, 0);
                list.OMSetRenderTargets(0, (CpuDescriptorHandle[]?)null, false, waterDsv);
                DrawWaters(list, vp);
                _views[WaterSlice] = new View { VP = vp, Direction = Vector3.UnitY, Valid = 1 };
            }

            // Read by the sky visibility pass (compute), the forward passes and the particles' vertex shaders
            list.ResourceBarrierTransition(_depth.Native, ResourceStates.DepthWrite, ResourceStates.AllShaderResource);
            _depthState = ResourceStates.AllShaderResource;
            PixMarker.End(list);
            _viewsDrawn++;
            _lastBatches = _batches.Count;
            return true;
        }

        // The lakes' and rivers' surfaces (WaterBody) into the top-down slice, depth only (water_shelter.fx), one draw per
        // surface part with its world matrix times the slice's view-projection in push constants; those whose bounds miss
        // the captured square are left out. The slice's depth target is bound. Nothing when the effect has no pipeline
        private static void DrawWaters(ID3D12GraphicsCommandList list, Matrix4x4 vp) => DrawWaters(list, vp, _centre, Size * 0.5f);

        /// <summary>
        /// As above into any top-down depth target that is bound, for a square of <paramref name="half"/> metres round
        /// <paramref name="centre"/> (the cover map's levels, Graphics.ShelterMap: no snow on a bed under open water).
        /// False: there are waters but the effect's pipeline is not made yet (ask again next frame).
        /// </summary>
        internal static bool DrawWaters(ID3D12GraphicsCommandList list, Matrix4x4 vp, Vector3 centre, float half)
        {
            var waters = ComponentCache<WaterBody>.All;
            if (waters.Count == 0) return true;
            var material = _waterMaterial ??= new Material(new Effect("water_shelter"));
            material.SetPass(RenderPass.Shadow);
            if (material.Effect?.Pipelines.Ready is not { } set || (uint)material.Pass >= (uint)set.Capture.Length
                || set.Capture[material.Pass] == null)
                return false;

            PixMarker.Begin(list, "Water");
            Material.SkyCaptureRaster = true;
            try
            {
                bool applied = false;
                for (int i = 0; i < waters.Count; i++)
                {
                    var water = waters[i];
                    if (water == null || !water.Enabled || water.Transform == null || water.SurfaceMesh is not { } mesh
                        || mesh.PosBufferIndex == 0 || mesh.IndexBufferIndex == 0)
                        continue;
                    var world = water.Transform.WorldMatrix;
                    if (!Reaches(mesh.BoundingBox, world, centre, half)) continue;
                    if (!applied)
                    {
                        material.Apply(list, Engine.Device);
                        list.IASetPrimitiveTopology(Vortice.Direct3D.PrimitiveTopology.TriangleList);
                        applied = true;
                    }
                    var m = world * vp;
                    list.SetGraphicsRoot32BitConstant(0, mesh.PosBufferIndex, 0);
                    list.SetGraphicsRoot32BitConstant(0, mesh.IndexBufferIndex, 1);
                    Row(list, 4, m.M11, m.M12, m.M13, m.M14);
                    Row(list, 8, m.M21, m.M22, m.M23, m.M24);
                    Row(list, 12, m.M31, m.M32, m.M33, m.M34);
                    Row(list, 16, m.M41, m.M42, m.M43, m.M44);
                    for (int p = 0; p < mesh.MeshParts.Count; p++)
                    {
                        var part = mesh.MeshParts[p];
                        if (!part.Enabled || part.NumIndices <= 0) continue;
                        list.SetGraphicsRoot32BitConstant(0, (uint)part.BaseIndex, 2);
                        list.DrawInstanced((uint)part.NumIndices, 1, 0, 0);
                    }
                }
            }
            finally
            {
                Material.SkyCaptureRaster = false;
            }
            PixMarker.End(list);
            return true;

            static void Row(ID3D12GraphicsCommandList list, uint slot, float x, float y, float z, float w)
            {
                list.SetGraphicsRoot32BitConstant(0, BitConverter.SingleToUInt32Bits(x), slot);
                list.SetGraphicsRoot32BitConstant(0, BitConverter.SingleToUInt32Bits(y), slot + 1);
                list.SetGraphicsRoot32BitConstant(0, BitConverter.SingleToUInt32Bits(z), slot + 2);
                list.SetGraphicsRoot32BitConstant(0, BitConverter.SingleToUInt32Bits(w), slot + 3);
            }
        }

        // Whether a mesh's box, placed by `world`, reaches into the captured square round `centre` (xz)
        private static bool Reaches(BoundingBox box, Matrix4x4 world, Vector3 centre, float half)
        {
            float minX = float.MaxValue, maxX = float.MinValue, minZ = float.MaxValue, maxZ = float.MinValue;
            for (int c = 0; c < 8; c++)
            {
                var corner = Vector3.Transform(new Vector3(
                    (c & 1) != 0 ? box.Max.X : box.Min.X, (c & 2) != 0 ? box.Max.Y : box.Min.Y, (c & 4) != 0 ? box.Max.Z : box.Min.Z), world);
                minX = MathF.Min(minX, corner.X); maxX = MathF.Max(maxX, corner.X);
                minZ = MathF.Min(minZ, corner.Z); maxZ = MathF.Max(maxZ, corner.Z);
            }
            return maxX >= centre.X - half && minX <= centre.X + half && maxZ >= centre.Z - half && minZ <= centre.Z + half;
        }

        // Absolute world -> clip of the direction toward the sky `dir`, orthographic, over the captured box round
        // `centre`. Its texel grid is snapped in light space, so the same place lands on the same texels whatever the
        // centre (no shimmer when the square moves).
        private static Matrix4x4 ViewProjection(Vector3 dir, Vector3 centre)
        {
            // Straight down (the shelter) needs another up than the world's
            var rotation = Matrix4x4.CreateLookAtLeftHanded(Vector3.Zero, -dir, dir.Y > 0.99f ? Vector3.UnitZ : Vector3.UnitY);
            float half = Size * 0.5f;
            var min = new Vector3(float.MaxValue);
            var max = new Vector3(float.MinValue);
            for (int c = 0; c < 8; c++)
            {
                var corner = new Vector3(
                    centre.X + ((c & 1) != 0 ? half : -half),
                    centre.Y + ((c & 2) != 0 ? Above : -Below),
                    centre.Z + ((c & 4) != 0 ? half : -half));
                var ls = Vector3.Transform(corner, rotation);
                min = Vector3.Min(min, ls);
                max = Vector3.Max(max, ls);
            }
            // Two texels to spare for the snap
            float texelX = (max.X - min.X) / (Resolution - 2), texelY = (max.Y - min.Y) / (Resolution - 2);
            float left = MathF.Floor(min.X / texelX) * texelX, bottom = MathF.Floor(min.Y / texelY) * texelY;
            var projection = Matrix4x4.CreateOrthographicOffCenterLeftHanded(
                left, left + Resolution * texelX, bottom, bottom + Resolution * texelY, min.Z - 2f, max.Z + 2f);
            return rotation * projection;
        }
    }
}
