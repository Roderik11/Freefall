using Freefall.Graphics;
using Vortice.Mathematics;
using System.Numerics;
using System;
using Freefall.Base;

namespace Freefall.Components
{
    [Icon("icon_camera.png")]
    [UpdateInEditor]
    [ClientOnly]
    public class Camera : Component, IUpdate
    {
        public static Camera Main { get; private set; }

        public RenderView Target;

        public Matrix4x4 View { get; private set; }
        public Matrix4x4 Projection { get; private set; }

        /// <summary>
        /// <see cref="Projection"/> without <see cref="Jitter"/>: what motion vectors are measured with (both the
        /// frames' jitter left out, as DLSS and FSR take them).
        /// </summary>
        public Matrix4x4 UnjitteredProjection { get; private set; }

        /// <summary>
        /// This frame's sub-pixel offset of the projection in NDC units (2 × pixels / render width, −2 × pixels /
        /// render height), set by the renderer before it draws while a temporal upscaler wants one
        /// (DeferredRenderer.JitterPixels); zero otherwise. Every pass draws and reconstructs with it, so they agree;
        /// only the motion vectors leave it out.
        /// </summary>
        public Vector2 Jitter { get; set; }

        // Position/Forward/Right convenience properties that map to Transform
        public Vector3 Position
        {
            get => Transform?.Position ?? Vector3.Zero;
            set { if (Transform != null) Transform.Position = value; }
        }

        public Vector3 Forward => Transform?.Forward ?? Vector3.UnitZ;
        public Vector3 Right => Transform?.Right ?? Vector3.UnitX;
        public Vector3 Up => Transform?.Up ?? Vector3.UnitY;

        public float FieldOfView { get; set; } = 45f; // In degrees, like Apex

        /// <summary>
        /// Parallel rays: the view is <see cref="OrthographicSize"/> metres high and the same at every depth, and the near
        /// plane may lie behind the camera. For the world map's bake, which reads the G-buffer only: the passes after it
        /// (lighting, ambient occlusion, fog, the depth analysis) take every camera for a perspective one. <see cref="FieldOfView"/>
        /// still sets <see cref="FoVFactor"/>, which the level-of-detail measures read.
        /// </summary>
        [System.ComponentModel.Browsable(false)]
        public bool Orthographic { get; set; }

        /// <summary>How many metres the view is high while <see cref="Orthographic"/>; its width is that × <see cref="AspectRatio"/>.</summary>
        [System.ComponentModel.Browsable(false)]
        public float OrthographicSize { get; set; } = 256f;

        public float AspectRatio { get; set; } = 16.0f / 9.0f;
        public float NearPlane { get; set; } = 0.1f;
        public float FarPlane { get; set; } = 2048f;
        public float FoVFactor { get; private set; }

        public Camera() 
        {
            if (Main == null) Main = this;
        }

        public Camera(RenderView target) : this()
        {
            Target = target;
            if (Target != null)
            {
                Target.OnResized += HandleTargetResize;
                HandleTargetResize();
            }
        }

        public void Activate()
        {
            Main = this;
        }

            
        protected override void Awake()
        {
            if (Main == null) Main = this;
        }

        public override void Destroy()
        {
            if (Target != null)
                Target.OnResized -= HandleTargetResize;

            if (Main == this)
                Main = null;
        }

        private void HandleTargetResize()
        {
            int width = Target.Width;
            int height = Target.Height;
            if (height == 0) height = 1;
            AspectRatio = (float)width / height;
        }

        public void Update()
        {
            // Update Aspect Ratio if Target changes
            if (Target != null && Target.Height != 0)
            {
                float ar = (float)Target.Width / Target.Height;
                if (Math.Abs(ar - AspectRatio) > 0.001f) AspectRatio = ar;
            }
            
            UpdateMatrices();
        }

        private void UpdateMatrices()
        {
            // Use Transform for position and orientation like Apex
            Vector3 position = Position;
            Vector3 forward = Forward;
            Vector3 up = Up;

            // Create view matrix from Transform (like Apex line 53)
            View = Matrix4x4.CreateLookAtLeftHanded(position, position + forward, up);
            
            
            // Create reverse-Z projection matrix (near→1.0, far→0.0)
            // Can't use CreatePerspectiveFieldOfViewLeftHanded — it validates near < far
            float vFOV = FieldOfView * (MathF.PI / 180f);
            var projection = UnjitteredProjection = Orthographic
                ? CreateReverseZOrthographicLH(OrthographicSize * AspectRatio, OrthographicSize, NearPlane, FarPlane)
                : CreateReverseZPerspectiveLH(vFOV, AspectRatio, NearPlane, FarPlane);
            // The sub-pixel offset a temporal upscaler asks for (Jitter, set by the renderer): NDC = x·w / z + M31 in
            // perspective, where w = z; NDC = x + M41 orthographic, where w = 1
            if (Orthographic)
            {
                projection.M41 += Jitter.X;
                projection.M42 += Jitter.Y;
            }
            else
            {
                projection.M31 += Jitter.X;
                projection.M32 += Jitter.Y;
            }
            Projection = projection;

            // radius² / distance² * FoVFactor = squared screen size, where screen size is the bounding
            // sphere diameter as a fraction of viewport height. Kept squared so LOD selection needs no sqrt.
            FoVFactor = 1f / MathF.Tan(vFOV * 0.5f);
            FoVFactor *= FoVFactor;
        }
        
        /// <summary>
        /// The pick hole of the frame about to be drawn, set by the renderer before SetShaderParams
        /// (see DeferredRenderer.RequestPick): the centre of the picked pixel and the bone buffers
        /// of the character that leaves it open. All 0 = none.
        /// </summary>
        internal Vector2 PickHolePixel;
        internal Int4 PickHoleBones;

        /// <summary>
        /// Set shader parameters globally on all effects (Apex pattern).
        /// Called by DeferredRenderer before rendering.
        /// </summary>
        public void SetShaderParams()
        {
            UpdateMatrices();
            var view = View;
            Matrix4x4.Invert(view, out var viewInv);
            var proj = Projection;
            Matrix4x4.Invert(proj, out var projInv);
            var cameraPos = Transform?.Position ?? Vector3.Zero;
            var time = Freefall.Base.Time.TotalTime;

            // The atmosphere's parameters for this frame (sky, sun, fog: atmosphere_common.hlsli); its LUTs are made
            // by DeferredRenderer right after this, before anything is drawn
            uint atmosphereIdx = Graphics.Atmosphere.PrepareFrame(cameraPos.Y);
            uint cloudParamsIdx = Graphics.Clouds.PrepareFrame(cameraPos);
            uint farProfiles = Graphics.FarTier.ProfilesSrv(Engine.Device);
            float exposure = Graphics.Atmosphere.Exposure;
            float emissiveExposure = Graphics.Atmosphere.EmissiveExposure;
            float sunLightScale = Graphics.Atmosphere.SunLightScale;
            // The size of the targets drawn into (SV_Position lookups): the renderer's render size, which is smaller
            // than the view while the scene is scaled up to it (EngineSettings.RenderScale)
            var renderer = Graphics.DeferredRenderer.Current;
            var viewportSize = renderer != null
                ? new Vector2(renderer.RenderWidth, renderer.RenderHeight)
                : new Vector2(Math.Max(Target?.Width ?? 1, 1), Math.Max(Target?.Height ?? 1, 1));

            foreach (var pair in Graphics.Effect.MasterEffects)
            {
                pair.Value.SetParameter("CameraPosition", cameraPos);
                pair.Value.SetParameter("View", view);
                pair.Value.SetParameter("ViewInverse", viewInv);
                pair.Value.SetParameter("Projection", proj);
                pair.Value.SetParameter("ProjectionInverse", projInv);
                pair.Value.SetParameter("ViewProjection", view * proj);
                pair.Value.SetParameter("Time", time);
                float shadowRes = Graphics.DeferredRenderer.Current?.ShadowTextureArray?.Width ?? 2048f;
                pair.Value.SetParameter("ShadowTexelSize", 1.0f / shadowRes);
                pair.Value.SetParameter("FogEnabled", Engine.Settings.Fog ? 1.0f : 0.0f);
                pair.Value.SetParameter("Exposure", exposure);
                pair.Value.SetParameter("EmissiveExposure", emissiveExposure);
                pair.Value.SetParameter("SunLightScale", sunLightScale);
                pair.Value.SetParameter("AtmosphereIdx", atmosphereIdx);
                pair.Value.SetParameter("ViewportSize", viewportSize);
                pair.Value.SetParameter("CamPos", cameraPos);
                pair.Value.SetParameter("InstanceDataIdx", Graphics.InstanceData.BindlessIndex);
                pair.Value.SetParameter("PickPixel", PickHolePixel);
                pair.Value.SetParameter("PickThroughBones", PickHoleBones);
                pair.Value.SetParameter("WindDirection", Graphics.Wind.LocalDirection);
                pair.Value.SetParameter("WindStrength", Graphics.Wind.LocalStrength);
                pair.Value.SetParameter("WindPhase", Graphics.Wind.Phase);
                pair.Value.SetParameter("WindOffset", Graphics.Wind.Offset);

                // Cloud layer — read by the sky dome and by the sun light for cloud shadows
                pair.Value.SetParameter("CloudAlbedo", SkyboxRenderer.CurrentCloudAlbedo);
                pair.Value.SetParameter("CloudCoverage", SkyboxRenderer.CurrentCloudCoverage);
                pair.Value.SetParameter("CloudTime", SkyboxRenderer.CurrentCloudTime);
                pair.Value.SetParameter("CloudAltitude", SkyboxRenderer.CurrentCloudAltitude);
                pair.Value.SetParameter("CloudAltitudeFrom", SkyboxRenderer.CurrentCloudAltitudeFrom);
                pair.Value.SetParameter("CloudAltitudeBlend", SkyboxRenderer.CurrentCloudAltitudeBlend);
                pair.Value.SetParameter("CloudNoiseLUTIdx", SkyboxRenderer.CurrentCloudNoiseLUTIdx);
                pair.Value.SetParameter("CloudParamsIdx", cloudParamsIdx);
                pair.Value.SetParameter("CloudsOn", Graphics.Clouds.Active ? 1u : 0u);
                pair.Value.SetParameter("TerrainIdx", Graphics.Atmosphere.TerrainIdx);
                // The cold by place for any material (climate.hlsli): a rock's moss where summers are mild
                pair.Value.SetParameter("SceneClimateMap", Graphics.ClimateMap.Srv);
                pair.Value.SetParameter("SceneClimateRect", Graphics.ClimateMap.Rect);
                pair.Value.SetParameter("SceneClimateNow", Graphics.ClimateMap.Now);
                // What the weather has laid on top of the climate's standing snow (or a cover set by hand), for a
                // material that must know the snow as the weather pass lays it: the terrain's far grain (gputerrain.fx)
                pair.Value.SetParameter("SceneSnowLaid", new System.Numerics.Vector2(Graphics.Weather.SnowLaid, Graphics.Weather.SnowUniform ? 1f : 0f));
                pair.Value.SetParameter("FarTierFrom", Graphics.FarTier.From);
                pair.Value.SetParameter("FarTierBand", Graphics.FarTier.Band);
                pair.Value.SetParameter("FarTierCell", Graphics.FarTier.CellSize);
                pair.Value.SetParameter("FarTierProfilesIdx", farProfiles);
            }
        }
        
        /// <summary>
        /// Get a standard-Z projection matrix with custom near/far planes.
        /// Used for shadow cascade frustum computation — standard Z is correct here
        /// since we only unproject NDC corners to get world-space frustum geometry.
        /// </summary>
        public Matrix4x4 GetProjectionMatrix(float nearPlane, float farPlane)
        {
            float vFOV = FieldOfView * (MathF.PI / 180f);
            return Matrix4x4.CreatePerspectiveFieldOfViewLeftHanded(vFOV, AspectRatio, nearPlane, farPlane);
        }

        /// <summary>
        /// Build a left-handed perspective projection matrix with reverse-Z (near→1, far→0).
        /// The .NET CreatePerspectiveFieldOfViewLeftHanded validates near &lt; far and rejects swapped values,
        /// so we build the matrix manually.
        /// </summary>
        private static Matrix4x4 CreateReverseZPerspectiveLH(float fovY, float aspect, float near, float far)
        {
            float h = 1.0f / MathF.Tan(fovY * 0.5f);
            float w = h / aspect;

            // Standard LH perspective maps [near,far] → [0,1]:
            //   M33 = far / (far - near),  M43 = -near * far / (far - near)
            // Reverse-Z swaps near↔far in the standard formula:
            //   M33 = near / (near - far)   [negative]
            //   M43 = far * near / (far - near)
            float range = far - near;
            return new Matrix4x4(
                w,    0,    0,    0,
                0,    h,    0,    0,
                0,    0,    near / (near - far),  1,
                0,    0,    far * near / range, 0
            );
        }

        /// <summary>
        /// A left-handed orthographic projection with reverse-Z: view depth <paramref name="near"/> → 1, <paramref name="far"/> → 0,
        /// linear between (z_ndc = (far − z) / (far − near)). <paramref name="near"/> may be negative.
        /// </summary>
        private static Matrix4x4 CreateReverseZOrthographicLH(float width, float height, float near, float far)
        {
            float range = far - near;
            return new Matrix4x4(
                2f / width, 0,           0,              0,
                0,          2f / height, 0,              0,
                0,          0,           -1f / range,    0,
                0,          0,           far / range,    1
            );
        }

        /// <summary>
        /// Get View-Projection matrix for GPU culling.
        /// </summary>
        public Matrix4x4 ViewProjection => View * Projection;

        /// <summary>
        /// Build a world-space ray from the current mouse position through the camera.
        /// Uses Input.MousePosition and Target viewport dimensions.
        /// </summary>
        public Ray MouseRay()
        {
            int vpW = Target?.Width ?? 1;
            int vpH = Target?.Height ?? 1;

            // Mouse position (screen-space, relative to window)
            var mp = Input.MousePosition;

            // Convert to NDC: x ∈ [-1,1], y ∈ [-1,1] (Y flipped: top=-1 in clip space)
            float ndcX = (2f * mp.X / vpW) - 1f;
            float ndcY = 1f - (2f * mp.Y / vpH);

            // Unproject near and far points through inverse ViewProjection
            var vp = View * Projection;
            Matrix4x4.Invert(vp, out var vpInv);

            var nearNdc = new Vector3(ndcX, ndcY, 1f);   // Reverse-Z: near = 1
            var farNdc  = new Vector3(ndcX, ndcY, 0f);   // Reverse-Z: far  = 0

            var nearW = Vector4.Transform(new Vector4(nearNdc, 1f), vpInv);
            var farW  = Vector4.Transform(new Vector4(farNdc, 1f), vpInv);

            var near = new Vector3(nearW.X, nearW.Y, nearW.Z) / nearW.W;
            var far  = new Vector3(farW.X, farW.Y, farW.Z) / farW.W;

            return new Ray(near, Vector3.Normalize(far - near));
        }

        /// <summary>
        /// Reconstruct world position from a viewport pixel and its linear view-space depth.
        /// Uses the same zero-translation inverse VP pattern as the light pass.
        /// </summary>
        public Vector3 UnprojectPixel(int pixelX, int pixelY, float linearDepth, int vpWidth, int vpHeight)
        {
            // Pixel -> NDC (same as MouseRay)
            float ndcX = (2f * pixelX / vpWidth) - 1f;
            float ndcY = 1f - (2f * pixelY / vpHeight);

            // Zero-translation camera-relative VP (matches FillLightBuffer pattern)
            var cvp = Matrix4x4.CreateLookAtLeftHanded(Vector3.Zero, Forward, Up) * Projection;
            Matrix4x4.Invert(cvp, out var cvpInv);

            // Unproject NDC point at z=1 (reverse-Z near) to get camera-relative ray direction
            var clipPoint = new Vector4(ndcX, ndcY, 1f, 1f);
            var viewDir = Vector4.Transform(clipPoint, cvpInv);
            var dir = new Vector3(viewDir.X, viewDir.Y, viewDir.Z) / viewDir.W;

            // Scale by linear depth / length to get camera-relative position, then add camera world pos
            float scale = linearDepth / dir.Length();
            return Position + dir * scale;
        }

        /// <summary>
        /// Get frustum planes for GPU culling.
        /// Returns 6 planes as Vector4 (xyz=normal, w=distance).
        /// </summary>
        public Vector4[] GetFrustumPlanes()
        {
            var frustum = new Graphics.Frustum(ViewProjection);
            return frustum.GetPlanesAsVector4();
        }

        public void Render(Vortice.Direct3D12.ID3D12GraphicsCommandList list)
        {
             if (Target != null && Target.Pipeline != null)
             {
                 Target.Pipeline.Clear(this);
                 Target.Pipeline.Render(this, list);
             }
        }
    }
}


