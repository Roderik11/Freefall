using System;
using System.Collections.Generic;
using System.Numerics;
using Freefall.Assets;
using Freefall.Base;
using Freefall.Components;
using Vortice.Direct3D12;
using Vortice.DXGI;
using Vortice.Mathematics;

namespace Freefall.Graphics
{
    /// <summary>
    /// Decorators on materials: where meshes drawn with a material that names a <see cref="Material.Decorator"/> lie
    /// round the camera, seen from straight above. One square of <see cref="Size"/> metres at <see cref="Resolution"/>²
    /// texels (25 cm), per texel the surface's height and what grows on it. The terrain's decoration spawn
    /// (grass_compute.hlsl) reads it: where a surface lies, a plant stands on the surface, the surface's decorator is
    /// what grows, and the terrain's own cover under it does not come through. Everything after the spawn (the draws,
    /// wind, shadows, thinning, snow) is the terrain decorators' own, since the plants are in the same buffers.
    ///
    /// <para>Drawn through the sun shadows' machinery as the cover map is (<see cref="ShelterMap"/>): the batches of
    /// each decorator and coverage culled against the square as its one view and drawn into a depth, which a compute
    /// pass turns into the map. Again when the camera has moved <see cref="Step"/> metres and every
    /// <see cref="RedrawTicks"/> frames (a surface may have been rebuilt), and not at all while no material has a
    /// decorator.</para>
    ///
    /// <para>What it does not do: a surface is one height per place (the highest), plants stand upright on it (no
    /// normal is kept), and a cell is culled by the terrain's height under it, so a surface far above the terrain (a
    /// bridge deck) can lose its plants at the screen's edge. ("we need to support decorators on materials", user,
    /// 2026-12-03, for the town's lawn pads, which were a soil border round a core of bare terrain because a mesh
    /// could not grow grass.)</para>
    /// </summary>
    public static class DecoSurfaceMap
    {
        public const int Resolution = 1024;
        public const float Size = 256f;
        /// <summary>The square follows the camera in steps of this many metres.</summary>
        public const float Step = 16f;
        /// <summary>Frames between two draws while the camera stays in its step.</summary>
        public const int RedrawTicks = 30;
        private const float BelowGround = 20f, AboveGround = 120f;
        private const int FrameCount = 3;

        /// <summary>The map as the spawn reads it. Map 0 = none.</summary>
        public struct Data
        {
            public uint Map;        // Texture2D<uint>: (height << 16) | ((slot + 1) << 8) | coverage
            public float Left;      // world x at the square's left edge
            public float Top;       // world z at its top edge (the map's v 0)
            public float Size;
            public float MinY;      // height 0
            public float RangeY;    // height 65535 is MinY + RangeY
        }

        private static Data _current;
        private static RenderTexture2D? _map;
        private static bool _mapReadable;
        private static DepthTextureArray2D? _depth;
        private static ComputeShader? _reduce;
        private static int _kReduce;
        private static readonly GraphicsBuffer?[] _cullBuffers = new GraphicsBuffer?[FrameCount];
        private static Vector2 _centre = new(float.NaN);
        private static int _drawnTick = -100000;
        private static int _drawn, _lastGroups, _lastBatches;
        private static readonly List<InstanceBatch> _batches = new();
        private static readonly uint[] _codes = new uint[4];
        private static readonly ProfilerMarker _marker = ProfilerMarker.Get("Decoration surfaces");

        /// <summary>The map this frame's spawn reads (drawn in an earlier frame). Map 0 while no material has a decorator.</summary>
        public static Data Current => Material.DecoratedMaterials > 0 ? _current : default;

        /// <summary>For engine_stats.</summary>
        public static object Describe() => new
        {
            materials = Material.DecoratedMaterials,
            centre = float.IsNaN(_centre.X) ? null : new[] { _centre.X, _centre.Y },
            size = Size,
            drawn = _drawn,
            decoratorsLastDraw = _lastGroups,
            batchesLastDraw = _lastBatches,
        };

        /// <summary>
        /// Draws the map when it is due. Call after the shadow passes (it reuses the batches' shadow culling buffers).
        /// Leaves render targets and viewport changed when it returns true (the caller restores them).
        /// </summary>
        public static bool Render(ID3D12GraphicsCommandList list, Camera camera)
        {
            if (Material.DecoratedMaterials == 0)
            {
                _current = default;
                _centre = new Vector2(float.NaN);
                return false;
            }
            var culler = CommandBuffer.Culler;
            var all = CommandBuffer.GetAllBatches(RenderPass.Opaque);
            if (culler == null || all == null) return false;

            var eye = ShelterMap.EyeFor(camera);
            var centre = new Vector2(MathF.Round(eye.X / Step) * Step, MathF.Round(eye.Z / Step) * Step);
            if (centre == _centre && Engine.TickCount - _drawnTick < RedrawTicks) return false;

            // The terrain whose spawn reads the map gives the slots (its decorator palette) and the heights drawn
            TerrainRenderer? terrain = null;
            foreach (var t in ComponentCache<TerrainRenderer>.All) { terrain = t; break; }
            if (terrain?.Terrain == null) return false;
            float minY = terrain.Transform.WorldPosition.Y - BelowGround;
            float maxY = terrain.Transform.WorldPosition.Y + terrain.Terrain.MaxHeight + AboveGround;

            // Every batch that can be drawn into a depth: draws are batched by effect, not by material, so what a
            // material grows is a bit on its instances (DrawBucket.DecoSurfaceBits) and the cull keeps a bit's alone
            _batches.Clear();
            foreach (var batch in all)
            {
                if (!batch.Material.HasPass(RenderPass.Shadow)) continue;
                if (batch.Key.Effect?.Name == "gbuffer_skinned") continue;
                _batches.Add(batch);
            }
            int classes = 0;
            for (int i = 0; i < 4; i++)
            {
                _codes[i] = 0;
                if (Material.DecoClass(i) is not { } of) continue;
                int slot = terrain.DecoratorSlotOf(of.decorator);
                if (slot < 0 || of.cover == 0) continue;    // not in the terrain's palette (yet: it takes it at its next bake)
                _codes[i] = ((uint)(slot + 1) << 8) | of.cover;
                classes++;
            }
            int batches = _batches.Count;

            EnsureResources();
            _centre = centre;
            _drawnTick = Engine.TickCount;
            _drawn++;
            _lastGroups = classes;
            _lastBatches = batches;

            using var _ = _marker.Auto();
            PixMarker.Begin(list, "Decoration surfaces");

            // The square, its corner snapped to its texels in world space; looking down: the view's x is the world's x,
            // its y the world's z, its depth the height from the top down (as the cover map)
            float texel = Size / Resolution;
            float left = MathF.Floor((centre.X - Size * 0.5f) / texel) * texel;
            float bottom = MathF.Floor((centre.Y - Size * 0.5f) / texel) * texel;
            var view = Matrix4x4.CreateLookAtLeftHanded(Vector3.Zero, -Vector3.UnitY, Vector3.UnitZ);
            var vp = view * Matrix4x4.CreateOrthographicOffCenterLeftHanded(left, left + Size, bottom, bottom + Size, -maxY, -minY);

            var cullBuffer = _cullBuffers[Engine.FrameIndex % FrameCount]!;
            unsafe
            {
                var data = new GPUCuller.CascadeData();
                data.SetPlanes(new Frustum(vp).GetPlanesAsVector4());
                data.VP = vp;
                data.PrevVP = vp;
                *cullBuffer.WritePtr<GPUCuller.CascadeData>() = data;
            }

            var map = _map!;
            list.ResourceBarrierTransition(map.Native, _mapReadable ? ResourceStates.NonPixelShaderResource : ResourceStates.Common,
                ResourceStates.UnorderedAccess);
            _mapReadable = false;

            bool first = true;
            for (int i = 0; i < 4; i++)
            {
                if (_codes[i] == 0) continue;
                if (!first) list.ResourceBarrier(new ResourceBarrier(new ResourceUnorderedAccessViewBarrier(map.Native)));
                Draw(list, _batches, cullBuffer, culler, DrawBucket.ShadowOnlyBits | (0x01000000u << i));
                Reduce(list, map, _codes[i], first ? 0u : 1u);
                first = false;
            }
            if (first)
            {
                // nothing decorated the terrain knows: the map cleared (an empty draw, reduced)
                Draw(list, null, cullBuffer, culler, 0u);
                Reduce(list, map, 0u, 0u);
            }

            list.ResourceBarrierTransition(map.Native, ResourceStates.UnorderedAccess, ResourceStates.NonPixelShaderResource);
            _mapReadable = true;
            _current = new Data { Map = map.BindlessIndex, Left = left, Top = bottom + Size, Size = Size, MinY = minY, RangeY = maxY - minY };
            PixMarker.End(list);
            return true;
        }

        private static void EnsureResources()
        {
            if (_depth != null) return;
            _depth = new DepthTextureArray2D(Resolution, Resolution, 1);
            _map = new RenderTexture2D(Engine.Device, Resolution, Resolution, Format.R32_UInt, false, true);
            for (int i = 0; i < FrameCount; i++)
                _cullBuffers[i] = GraphicsBuffer.CreateUpload<GPUCuller.CascadeData>(1, mapped: true);
            _reduce = new ComputeShader("deco_surface_cs.hlsl");
            _kReduce = _reduce.FindKernel("CSReduce");
        }

        // The batches drawn straight down into the depth (cleared first)
        private static void Draw(ID3D12GraphicsCommandList list, List<InstanceBatch>? batches, GraphicsBuffer cullBuffer, GPUCuller culler, uint skipBits)
        {
            var dsv = _depth!.SliceDsvHandles[0];
            list.RSSetViewport(new Viewport(0, 0, Resolution, Resolution));
            list.RSSetScissorRect(new RectI(0, 0, Resolution, Resolution));
            list.ClearDepthStencilView(dsv, ClearFlags.Depth, 1.0f, 0);
            if (batches is { Count: > 0 })
            {
                InstanceBatch.CullShadowAll(list, batches, cullBuffer.SrvIndex, cullBuffer.Native.GPUVirtualAddress,
                    shadowHiZSrv: 0, culler, cascadeCount: 1, minCasterClip: 0f, receiversUav: 0, skipBits: skipBits);
                list.OMSetRenderTargets(0, (CpuDescriptorHandle[]?)null, false, dsv);
                Material.SkyCaptureRaster = true;
                try
                {
                    foreach (var batch in batches)
                    {
                        batch.Material.SetPass(RenderPass.Shadow);
                        batch.Material.Apply(list, Engine.Device, null);
                        batch.DrawShadowSinglePass(list, cullBuffer.SrvIndex);
                    }
                }
                finally
                {
                    Material.SkyCaptureRaster = false;
                }
            }
            list.ResourceBarrierTransition(_depth.Native, ResourceStates.DepthWrite, ResourceStates.NonPixelShaderResource);
        }

        private static void Reduce(ID3D12GraphicsCommandList list, RenderTexture2D map, uint code, uint merge)
        {
            var cs = _reduce!;
            list.SetDescriptorHeaps(1, new[] { Engine.Device.SrvHeap });
            list.SetComputeRootSignature(Engine.Device.GlobalRootSignature);
            cs.SetPushConstant("Depth", _depth!.BindlessIndex);
            cs.SetPushConstant("OutputUAV", map.UavIndex);
            cs.SetPushConstant("Code", code);
            cs.SetPushConstant("Merge", merge);
            cs.SetPushConstant("Resolution", (uint)Resolution);
            cs.Dispatch(_kReduce, list, (uint)(Resolution + 7) / 8, (uint)(Resolution + 7) / 8);
            list.ResourceBarrierTransition(_depth.Native, ResourceStates.NonPixelShaderResource, ResourceStates.DepthWrite);
        }
    }
}
