// The sea's surface and its shading, apart (2026-11-26). What the pixel shader of the sea's surface finds from the waves
// (SeaSurfaceAt in ocean.fx: the bands, the surf's warp, the ripples and ships' waves, the normal and roughness and the
// foam's inputs) is a SeaSurface; ShadeSea turns one into the water's colour (the sun and shadows, the sky's and the
// screen's reflection, the water column, the shallows, crests, foam and the air). The forward pixel shader (ocean.fx PS)
// does both at once. The deferred sea (OceanRenderer.Deferred, Graphics.OceanQuadtree) draws the surface alone into a
// small G-buffer (PS_Surface, SeaGBuffer) and shades it in a compute pass (ocean_shade_cs.hlsl) once per pixel: the
// heavy half then runs once per pixel instead of once per 2 x 2 quad of every small tessellated triangle, in a kernel
// of its own. Docs: .agent/knowledge/ocean_system/overview.md "The deferred sea".
// Needs (included before it): common.fx, sky_common.fx, water_common.fx, ocean_surf.hlsli, ocean_shade.hlsli,
// underwater.hlsli, water_ripples.hlsli, water_hulls.hlsli, water_screen_reflection.hlsli, river_ripples.hlsli.
#ifndef OCEAN_SEA_HLSLI
#define OCEAN_SEA_HLSLI

#include "rain_rings.hlsli"
#define SEA_RAIN_ROUGHNESS 0.02     // the slope variance heavy rain adds under a pixel (water.fx RAIN_ROUGHNESS)

struct SeaSurface
{
    float2 xz;              // the undisplaced position (world xz): the grid point the pixel's water rests on
    float viewDepth;        // the eye's depth of the water (SV_Position.w): the world position is rebuilt from it
    float shoreDepth;       // the DS's still depth for the shore (OceanShore.shoreDepth)
    float3 N;               // the shading normal (y up)
    float alpha;            // its roughness (WaterAlpha of the slopes' variance and the unresolved ripples)
    float H;                // the waves' height over the mean, >= 0 (scatter)
    float3 lookN;           // the screen reflection's look-up normal (the slopes ~4 x 4 pixels wide), y up
    float lookAlpha;        // the roughness of the slopes finer than it
    float crestRise;        // how far the wind sea's crest stands up (crest glow)
    float capFoam;          // the whitecap band's foam (aeration), 0..1
    float whitecap;         // the whitecaps' opacity (OceanWhitecap)
    float surfFoam;         // the surf's white water, the ships' white water in it (SurfWhiteWater, WakeFoamAt)
    float surfTrail;        // how much thinning trail behind the surf's crests (the web)
    float advancing;        // the swash's run-up (SwashAdvancing by the carried bands' shares)
    float fresh;            // how fresh the backwash's film is
    float rise;             // how far the swash has risen
    float2 heading;         // the surf's local heading (SurfHeading)
    float rippleLen;        // the swimmers' and waders' ripples' slope (WaterRipples), its length
    float rippleFoam;       // and the foam they left
    float footprint;        // the undisplaced position's change over a pixel (SurfFoamFootprint)
    float mouth;            // how much of a river's water this is (river_mouths.hlsli)
    uint mouthIdx;          // which mouth
    bool fromBelow;         // the sea seen from under it
};

// The deferred sea's G-buffer (C# OceanQuadtree: SeaTargetFormats, in this order): 44 bytes a pixel, packed by hand.
// Halves (f32tof16) for what the shading reads as a direction or through a steep threshold (the normals, roughness, the
// surf's foam, rise, heading and footprint: the lace's grain), bytes for the smooth weights. Not in it: the shore depth
// (ShadeSea does not read it). The undisplaced xz is kept as the waves' horizontal shift from where the point is drawn,
// in halves (under a millimetre in a calm sea, 8 mm at a 16 m shift); where it is drawn comes from the view depth.
// The view depth is kept here rather than read from the depth buffer: that meant taking the renderer's depth out of
// DepthWrite in the middle of the forward pass and back, 0.1-0.2 ms more in the shading pass, and the kind of depth
// layout change AMD's drivers carry out (rendering_engine stability/amd_close_failure.md). Until 2026-11-27 seven float
// targets of 60 bytes (94 MB at 1.56 M pixels).
//   T0 R32G32B32A32_UINT  flags (bit 0 sea here: cleared to 0 where none, bit 1 from below, bits 2-7 the mouth's index,
//                         RiverMouths.MaxDrawn 64) | mouth << 8 | rippleLen << 16 | rippleFoam << 24; shift.x | shift.y;
//                         N.x | N.z; lookN.x | lookN.z
//   T1 R32G32B32A32_UINT  alpha | lookAlpha; whitecap | surfFoam; surfTrail | rise; footprint | H
//   T2 R32G32_UINT        heading.x | heading.y; crestRise | capFoam << 8 | advancing << 16 | fresh << 24
//   T3 R32_FLOAT          the view depth
struct SeaGBuffer
{
    uint4 T0 : SV_Target0;
    uint4 T1 : SV_Target1;
    uint2 T2 : SV_Target2;
    float T3 : SV_Target3;
};

uint SeaHalves(float a, float b) { return f32tof16(a) | (f32tof16(b) << 16); }
float2 SeaUnhalves(uint v) { return float2(f16tof32(v & 0xFFFFu), f16tof32(v >> 16)); }
uint SeaByte(float v) { return (uint)round(saturate(v) * 255.0); }
float SeaUnbyte(uint v, uint shift) { return ((v >> shift) & 0xFFu) / 255.0; }

// drawnXZ: where the point is drawn (the DS's WorldPos.xz), which the shading pass rebuilds from the depth
SeaGBuffer PackSea(SeaSurface s, float2 drawnXZ)
{
    SeaGBuffer g;
    float2 shift = drawnXZ - s.xz;
    uint flags = 1u | (s.fromBelow ? 2u : 0u) | ((s.mouthIdx & 63u) << 2);
    g.T0 = uint4(flags | (SeaByte(s.mouth) << 8) | (SeaByte(s.rippleLen) << 16) | (SeaByte(s.rippleFoam) << 24),
                 SeaHalves(shift.x, shift.y), SeaHalves(s.N.x, s.N.z), SeaHalves(s.lookN.x, s.lookN.z));
    g.T1 = uint4(SeaHalves(s.alpha, s.lookAlpha), SeaHalves(s.whitecap, s.surfFoam), SeaHalves(s.surfTrail, s.rise),
                 SeaHalves(s.footprint, s.H));
    g.T2 = uint2(SeaHalves(s.heading.x, s.heading.y),
                 SeaByte(s.crestRise) | (SeaByte(s.capFoam) << 8) | (SeaByte(s.advancing) << 16) | (SeaByte(s.fresh) << 24));
    g.T3 = s.viewDepth;
    return g;
}

// Whether a pixel of the G-buffer holds sea (its T0.x)
bool SeaHere(uint t0x) { return (t0x & 1u) != 0u; }

// A normal that points up from its x and z
float3 SeaUpNormal(float x, float z)
{
    return float3(x, sqrt(saturate(1.0 - x * x - z * z)), z);
}

// drawnXZ and viewDepth: where the pixel's water is drawn (rebuilt from the view depth) and the eye's depth of it (T3)
SeaSurface UnpackSea(uint4 t0, uint4 t1, uint2 t2, float2 drawnXZ, float viewDepth)
{
    SeaSurface s;
    s.xz = drawnXZ - SeaUnhalves(t0.y);
    s.viewDepth = viewDepth;
    s.shoreDepth = 0.0;                 // not kept: ShadeSea does not read it
    float2 n = SeaUnhalves(t0.z), look = SeaUnhalves(t0.w);
    s.N = SeaUpNormal(n.x, n.y);
    s.lookN = SeaUpNormal(look.x, look.y);
    float2 alphas = SeaUnhalves(t1.x), foams = SeaUnhalves(t1.y), trailRise = SeaUnhalves(t1.z), footH = SeaUnhalves(t1.w);
    s.alpha = alphas.x;
    s.lookAlpha = alphas.y;
    s.whitecap = foams.x;
    s.surfFoam = foams.y;
    s.surfTrail = trailRise.x;
    s.rise = trailRise.y;
    s.footprint = footH.x;
    s.H = footH.y;
    s.heading = SeaUnhalves(t2.x);
    s.crestRise = SeaUnbyte(t2.y, 0);
    s.capFoam = SeaUnbyte(t2.y, 8);
    s.advancing = SeaUnbyte(t2.y, 16);
    s.fresh = SeaUnbyte(t2.y, 24);
    s.fromBelow = (t0.x & 2u) != 0u;
    s.mouthIdx = (t0.x >> 2) & 63u;
    s.mouth = SeaUnbyte(t0.x, 8);
    s.rippleLen = SeaUnbyte(t0.x, 16);
    s.rippleFoam = SeaUnbyte(t0.x, 24);
    return s;
}

// The water's colour at a pixel of sea (pixel: its centre in the render target's pixels), pre-exposed HDR, the air
// between included. shadowMapIdx: the cascades (the forward pass's ShadowMapIdx)
float3 ShadeSea(OceanData ocean, SeaSurface s, float2 pixel, uint shadowMapIdx)
{
    float3 camPos = ViewInverse[3].xyz;
    float2 screenUV = pixel * ocean.InvViewportSize;
    float3 worldPos = camPos + posFromDepth(screenUV, Projection._33 + Projection._43 / s.viewDepth, CameraInverse).xyz;
    float3 N = s.N;
    float alpha = s.alpha;
    float mouth = s.mouth;
    uint mouthIdx = s.mouthIdx;
    float3 skyAmbientUp = SkyAmbient(float3(0, 1, 0));   // the sky's light on a level surface (the sky probe)

    // How much sky this pixel of sea sees past the terrain (per pixel, as water.fx: per vertex, corners on land darkened the coast).
    // The terrain only: the sky captures' 16 lookups per pixel cost 0.29 ms where the sea fills the view (the coast),
    // and over open water little but a pier stands in the sky's way
    float skyVisible = SkyVisibilityWith(worldPos, float3(0, 1, 0), 1.0);
    [branch]
    if (mouth > 0.0)
        skyVisible = lerp(skyVisible, SkyVisibility(worldPos, float3(0, 1, 0)), mouth);   // the river's: the captures too
    float3 V = normalize(camPos - worldPos);
    float dist = distance(worldPos, camPos);

    // The rain on the sea, as on lakes and rivers (rain_rings.hlsli): rings where the rain field's drops struck near the
    // eye and at hashed places past them, gone where a pixel spans more than a few centimetres or foam lies; and the
    // roughness the pocked water has at any distance. Until 2026-11-28 the sea showed no rain but its splashes
    [branch]
    if (ocean.Rain > 0.001 && !s.fromBelow)
    {
        float fine = 1.0 - smoothstep(0.012, 0.04, s.footprint);
        [branch]
        if (fine > 0.0)
        {
            float2 fromEye = abs(worldPos.xz - camPos.xz);
            float near = ocean.RainImpactsSRV != 0
                ? 1.0 - smoothstep(RAIN_IMPACT_NEAR.x, RAIN_IMPACT_NEAR.y, max(fromEye.x, fromEye.y)) : 0.0;
            float2 rings = 0;
            if (near > 0.0)
                rings = RainImpactRingsAt(worldPos.xz, ocean.RainImpactsSRV, RainImpactsNow(ocean.RainImpactsSRV));
            if (near < 1.0)
                rings = lerp(RainRingsAt(worldPos.xz, ocean.Rain, Time), rings, near);
            rings *= fine * (1.0 - saturate(s.whitecap + s.surfFoam));
            N = normalize(float3(N.x - rings.x * N.y, N.y, N.z - rings.y * N.y));
        }
        alpha = sqrt(alpha * alpha + SEA_RAIN_ROUGHNESS * ocean.Rain);
    }
    float NdotV = saturate(dot(N, V));

    // ── Sun vectors ──
    float3 sunDir = normalize(ocean.SunDirection);
    float3 L = normalize(-sunDir);
    float NdotL = saturate(dot(N, L));
    // The directional light (sun or moon) in the older units, pre-exposed: what a white Lambert surface facing it
    // sends back, as in the deferred light (E / π). The specular BRDF takes the illuminance itself (× π): until
    // 2026-10-17 it got this radiance, and the water's sun was π times weaker than the deferred one.
    float3 sunRadiance = ocean.SunColor * ocean.SunIntensity * SunLightScale;
    sunRadiance *= CloudBeam(OceanSampler, worldPos - camPos, L);     // the clouds' beam: no glint under a deck
    // The cascades, and the terrain's shadow past them (a headland the sun stands behind), as the deferred light has them
    sunRadiance *= min(WaterSunShadow(shadowMapIdx, worldPos - camPos, pixel), TerrainLightShadow(worldPos, L));
    sunRadiance *= TerrainOpen(worldPos, float3(0, 1, 0));   // a sea cave under a hill: no sun, whatever the shadow map holds

    // ── Seen from under the surface (the eye in the sea): Snell's window onto the air above, bent by the waves, and past it
    // the sea below mirrored (underwater.hlsli). The underwater pass fades it over the way through the water to it ──
    if (s.fromBelow)
    {
        float3 above = 0;
        if (ocean.CompositeSRV != 0)
        {
            Texture2D<float4> snapshot = ResourceDescriptorHeap[ocean.CompositeSRV];
            float2 bent = saturate(screenUV - N.xz * 0.06);
            above = snapshot.SampleLevel(AtmosphereLinearClamp, bent, 0).rgb;
        }
        float visibility = ocean.UnderwaterVisibility > 0.0 ? ocean.UnderwaterVisibility : ocean.ShoreFadeDepth;
        float3 seaLight = WaterInscatter(ocean.OceanColor, sunRadiance, saturate(L.y), skyAmbientUp * skyVisible,
                                         0.0, -V, ocean.ShallowColor, visibility);
        return max(WaterUnderside(N, V, above, seaLight), 0.0);
    }

    float H = s.H;

    // ── Base color: dark deep ocean ──
    float depthBlend = saturate(dist / 4000.0);
    float3 baseColor = lerp(ocean.OceanColor, ocean.DeepColor, depthBlend);

    // ── Subsurface scattering ──
    float3 bubbleColor = float3(0.0, 0.008, 0.006);

    float k1 = 0.3 * H * pow(saturate(dot(L, -V)), 4.0)
             * pow(0.5 - 0.5 * dot(L, N), 3.0);
    float k2 = 0.1 * NdotV * NdotV;
    float k3 = 0.08 * NdotL;

    float3 scatter = ((k1 + k2) * baseColor + k3 * baseColor + 0.02 * bubbleColor) * sunRadiance
                   + baseColor * WaterSkyIrradiance(skyAmbientUp * skyVisible) * 0.1;   // light from the sky above, too
    [branch]
    if (mouth > 0.0)
        scatter = lerp(scatter, RiverScatter(RiverMouthAt(ocean.MouthsSRV, mouthIdx).WaterColor, NdotV, NdotL, sunRadiance,
                                             skyAmbientUp * skyVisible), mouth);

    // ── Reflectance, sky reflection and sun glint: shared with lakes and rivers (water_common.fx) ──
    // All from the mean normal and the slope variance under the pixel: no distance ramps.
    float F = WaterSpecularReflectance(NdotV, alpha);
    float3 reflectColor = WaterSkyReflection(V, N, alpha) * skyVisible;   // no sky to mirror under a cliff
    float3 specular = WaterSunSpecular(N, V, L, sunRadiance * 3.14159, alpha);

    // What stands round the sea where it is on the screen, over the sky's reflection, as on lakes and rivers
    // (water_screen_reflection.hlsli): coasts, cliffs, piers and ships. The trace starts at the wave along the mirror ray of
    // the waves' slopes over ~4 × 4 pixels (and the ripples' and the ships' waves), so what it finds tears with the waves;
    // what the snapshot shows under the still sea's level is the seabed, never mirrored. Blurred by the bands' finer slopes
    // alone, as the lakes' (user, 2026-11-13: the shading's Cox-Munk share "overblurred WAY too much")
    if (ocean.NearestDepthSRV != 0)
    {
        WaterScreenInputs screen;
        screen.DepthSRV = ocean.DepthGBufferSRV;
        screen.CompositeSRV = ocean.CompositeSRV;
        screen.NearestDepthSRV = ocean.NearestDepthSRV;
        screen.NearestDepthMips = ocean.ReflectionMips & 0xFF;
        screen.SceneColourSRV = ocean.SceneColourSRV;
        screen.SceneColourMips = (ocean.ReflectionMips >> 8) & 0xFF;
        screen.InvViewportSize = ocean.InvViewportSize;
        float4 scene = WaterScreenReflection(screen, worldPos - camPos, ocean.OceanPlaneY - camPos.y, V, s.lookN,
                                             s.lookAlpha);
        reflectColor = lerp(reflectColor, scene.rgb, scene.a);
    }

    // ── Water column: what is seen through the surface ──
    // pathLen  = distance the view ray travels under water before it hits the scene (depth buffer)
    // bedDepth = vertical water depth right under this pixel (terrain heightmap, view independent)

    // Terrain seabed. Its geometry and heightmap stop at the terrain border while the sea goes on, so
    // everything derived from it is faded out across the border (seabedFade) to avoid a straight seam:
    // show-through over the last 60 m inside, the heightmap depth over the first 150 m outside.
    float terrainDepth = 1000.0;
    float stillDepth = 1000.0;      // depth below the undisturbed sea level (no waves, no surge)
    float seabedFade = 1.0;
    float shallowFade = 0.0;
    float2 terrainSize = float2(ocean.TerrainSizeX, ocean.TerrainSizeZ);
    float2 clampedUV = 0.5;
    if (ocean.TerrainPages != 0)
    {
        float2 terrainUV = (worldPos.xz - float2(ocean.TerrainOriginX, ocean.TerrainOriginZ)) / terrainSize;
        clampedUV = clamp(terrainUV, 0.002, 0.998);
        float outside = length((terrainUV - clampedUV) * terrainSize);
        float2 toBorder = min(clampedUV, 1.0 - clampedUV) * terrainSize;

        seabedFade = smoothstep(0.0, 60.0, min(toBorder.x, toBorder.y));
        if (outside < 150.0)
        {
            float h = OceanTerrainHeight01(ocean.TerrainPages, clampedUV);
            float terrainY = ocean.TerrainBaseY + h * ocean.MaxTerrainHeight;
            terrainDepth = worldPos.y - terrainY;
            stillDepth = ocean.OceanPlaneY - terrainY;
            // The turquoise shelf is wherever the seabed is shallow (no floor rule since 2026-10-19, as in the DS)
            shallowFade = 1.0 - smoothstep(0.0, 150.0, outside);
            // Under the land: where the terrain stands more than 3 m above the still sea (far past any wave's run-up)
            // the sea shows only where the terrain does not cover what is under it, a sea cave under a hill or a
            // terrain hole. That is no beach: read as one, it was a sheet of "shore" foam. Open water there
            if (stillDepth < -3.0)
            {
                terrainDepth = 1000.0;
                stillDepth = 1000.0;
                shallowFade = 0.0;
            }
        }
    }

    // A ship's hull seen through the water fades within a metre of it (water_hulls.hlsli)
    // Toward a river's mouth the water is the river's: its clarity, its tint over the bed, its bending of the view
    float3 shallowColor = ocean.ShallowColor;
    float visibility = ocean.ShoreFadeDepth, refraction = ocean.RefractionStrength, columnFade = seabedFade;
    [branch]
    if (mouth > 0.0)
    {
        RiverMouth river = RiverMouthAt(ocean.MouthsSRV, mouthIdx);
        shallowColor = lerp(shallowColor, river.ShallowColor, mouth);
        visibility = lerp(visibility, river.Visibility, mouth);
        refraction = lerp(refraction, river.RefractionStrength, mouth);
        columnFade = lerp(columnFade, 1.0, mouth);
    }
    float clarity = WaterVisibilityOverHulls(ocean.HullsSRV, ocean.HullCount, ocean.DepthGBufferSRV, OceanSampler,
        screenUV, s.viewDepth, dist, worldPos, V, visibility);
    WaterColumn column = GetWaterColumn(OceanSampler, ocean.DepthGBufferSRV, ocean.CompositeSRV,
        screenUV, s.viewDepth, dist, abs(camPos.y - worldPos.y), N,
        refraction, scatter, shallowColor, clarity, columnFade);
    float3 body = column.body;
    float edgeFade = column.edgeFade;
    float pathLen = column.pathLen;
    float bufDepth = column.bufDepth;

    // Vertical water depth under the pixel: heightmap where there is one, depth buffer otherwise
    float bedDepth = (terrainDepth < 999.0) ? terrainDepth : bufDepth;

    // Light scattered back from a bright shallow bed: the turquoise shelf along the coast
    float3 skyAmbient = skyAmbientUp * skyVisible;
    float shallow = exp(-max(bedDepth, 0.0) / max(0.01, ocean.ShoreFadeDepth)) * saturate(pathLen);
    shallow *= (ocean.TerrainPages != 0) ? shallowFade : 1.0;
    float3 shallowLight = ocean.ShallowColor * (sunRadiance * saturate(L.y) + WaterSkyIrradiance(skyAmbient)) * 0.08 * shallow;
    [branch]
    if (mouth > 0.0)
    {
        RiverMouth river = RiverMouthAt(ocean.MouthsSRV, mouthIdx);
        shallowLight = lerp(shallowLight, RiverShallowLight(river.ShallowColor, river.Visibility, bufDepth, pathLen,
                                                            sunRadiance, saturate(L.y), skyAmbient), mouth);
    }
    body += shallowLight;

    // Light through the crests: a wind wave's crest is a thin wall of water. Sky light (and the sun's, strongest when
    // looking toward it) entering its back and top scatters through it toward the eye, tinted by what ~1.5 m of water
    // lets through (ShallowColor is its per-metre transmittance): the teal glow of a storm sea's crests. It grows with the
    // crest's height above the mean (wind sea only: the long swell is thick) and on faces seen at a slant. Under a storm
    // sky the sun-only term above (k1) left the whole sea a dark sky mirror.
    float crestRise = s.crestRise;
    float slant = 1.0 - NdotV;
    float3 throughCrest = pow(max(ocean.ShallowColor, 0.02), 2.5);
    throughCrest = lerp(dot(throughCrest, float3(0.2126, 0.7152, 0.0722)), throughCrest, 0.7);   // storm water is murky
    float3 crestLight = skyAmbient + sunRadiance * (0.2 + 3.0 * pow(saturate(dot(L, -V)), 4.0));
    body += crestLight * throughCrest * (CREST_GLOW * crestRise * lerp(0.3, 1.0, slant * slant)) * skyVisible * (1.0 - mouth);

    // Under a whitecap the water is full of the air the breaking crest carried down: the bubbles scatter the light
    // back up, pale turquoise water under the foam and behind it that lasts as long as the whitecap band's foam does
    // (its foam is the measure, as for the whitecaps below)
    body += (skyAmbient + sunRadiance * 0.3) * throughCrest * (AERATION * s.capFoam) * skyVisible * (1.0 - mouth);

    // ── Combine lighting ──
    float3 color = (1.0 - F) * body + (specular + F * reflectColor) * edgeFade;
    color = max(0.0, color);

    // ── Foam ──
    // Open water: foam's opacity comes straight from the bands' Jacobian foam, as in the reference implementation (the
    // GarrettGunnell port, 2026-02-28). From 2026-10-04 it went through the shore's coverage path below (eroded by the
    // cells, a soft fill past 150 m), which turned saturated foam into solid white sheets with holes and far foam into
    // blobs (user, 2026-10-18). With a wind sea the coarsest wind band's foam is the mask of where the whitecaps are,
    // and inside it the finer bands' crests, squeezed right now, raise the opacity: the small waves' crests light up
    // in the whitecap and move with it, and as the whitecap fades only they remain, a lace of the sea's own pattern
    // (the user's idea, 2026-10-18). Outside a whitecap they show nothing: on their own the finer bands' foam came up
    // as random blobs where no visible crest is. Without wind bands every band's foam is summed as in the reference.
    // The foam lives in mipmapped textures, so far away it averages out instead of aliasing.
    float t = ocean.WaveTime;
    // The whitecaps and the surf's white water (with the ships' in it): SeaSurfaceAt, from the bands
    float whitecap = s.whitecap;
    float surfTrailWeb = s.surfTrail;
    float surfFoam = s.surfFoam;
    // No web where it thins: the surf's web (and its lumps' streaks, which the same trail value turns on) are drawn out
    // along the surf's heading, and in the open sea that heading is the chop's, turning every metre in a storm. Stretched
    // along it the web's cells lay in whorls of fine lines and pixel grain all over the ships' white water (user,
    // 2026-11-22: "the whitewater in the back looks like swirled pixelnoise"; "there is a local water sim for the ship
    // waves... isnt that drawing something on top": its foam was the input, the web drawn on it the pattern). The lumps
    // erode its thin edges on their own. (Until then: wakeFoam × (1 − smoothstep(0.3, 0.8, wakeFoam)) × 1.5 into the trail.)

    // The waterline: foam gathers where the water meets the sand, a rock or a pier, a ragged band that swells and pinches
    // along the coast; on a beach the swash's edge, crisp as a bore runs up and thinner as it drains. Everything below
    // builds a COVERAGE value, eroded by a cellular foam texture so the edge breaks up into bubbles.
    float coverage = 0.0;
    float foamTex = 0.5;
    float laceTex = 0.5;
    float streakFoam = 0.0;
    SurfFoamMass surfMass = (SurfFoamMass)0;     // the surf's white water as a mass of lumps (ocean_shade.hlsli)
    surfMass.height = 0.5;
    surfMass.cover = saturate((surfFoam * 1.3 - 0.5) * 2.0);
    if (ocean.NoiseSRV != 0)
    {
        Texture2D<float4> noiseTex = ResourceDescriptorHeap[ocean.NoiseSRV];
        float frontBroad = noiseTex.SampleLevel(OceanSampler, worldPos.xz * 0.045 + t * 0.004, 0).r;
        float frontFine = noiseTex.SampleLevel(OceanSampler, worldPos.xz * 0.21 - t * 0.006, 0).a;
        float edgeWidth = lerp(0.4, 2.4, saturate((frontBroad - 0.3) / 0.4)) * lerp(0.7, 1.3, frontFine);

        // The beach's steepness from the heightmap, over a 3 m baseline so it stays smooth: it converts the edge's width
        // along the beach into water depth, so the edge is as wide on a steep shore as on a flat one
        float beachSlope = 0.1;
        float2 downhill = float2(0.0, 1.0);
        float laceDepth = min(bedDepth, bufDepth);
        bool hasBeach = ocean.TerrainPages != 0 && terrainDepth < 999.0;
        if (hasBeach && laceDepth < 1.0)
        {
            float2 slopeStep = 3.0 / terrainSize;
            float2 uphill = float2(
                OceanTerrainHeight01(ocean.TerrainPages, clampedUV + float2(slopeStep.x, 0))
              - OceanTerrainHeight01(ocean.TerrainPages, clampedUV - float2(slopeStep.x, 0)),
                OceanTerrainHeight01(ocean.TerrainPages, clampedUV + float2(0, slopeStep.y))
              - OceanTerrainHeight01(ocean.TerrainPages, clampedUV - float2(0, slopeStep.y)));
            float steepness = length(uphill);
            downhill = -uphill / max(steepness, 1e-6);
            beachSlope = clamp(steepness * ocean.MaxTerrainHeight / 6.0, 0.03, 1.0);
        }
        static const float LaceWidth = 0.45;     // meters along the beach, before the variation (0.7 until 2026-10-19)
        float lace = 1.0 - smoothstep(0.0, min(LaceWidth * edgeWidth * beachSlope, 0.7), laceDepth);

        // On a beach the edge goes by the swash's cycle (the arriving wave's phase, as SwashLevel): crisp on the run-up,
        // thinner while the water drains. Objects standing in deeper water keep their lace.
        if (ocean.ShoreWarpSRV != 0 && hasBeach)
        {
            float onBeach = 1.0 - smoothstep(0.0, 0.5, bedDepth);
            lace *= lerp(1.0, lerp(0.45, 1.0, s.advancing), onBeach);
        }

        // Stays below full coverage so the foam texture always breaks it up
        coverage = saturate(lace * 0.8 * ocean.ShoreFoam);

        // Foam texture: the foam's cells where the surface's water rests (OceanFoamCells)
        float2 foamPos = s.xz;
        float cells2;
        foamTex = OceanFoamCells(noiseTex, foamPos, t, cells2);
        [branch]
        if (surfFoam > 0.001)
            surfMass = SurfFoamLook(noiseTex, foamPos, t, surfFoam, surfTrailWeb, s.heading, dist, s.footprint);

        // The waterline's foam is fine: a ragged line of small bubbles (0.3 to 0.6 m), not the coarse cells above. Cut by
        // those it broke into round clusters along the edge like paw prints (user, 2026-10-19)
        float fine1 = noiseTex.SampleLevel(OceanSampler, foamPos * 1.75 - t * float2(0.013, 0.004), 0).g;
        float fine2 = noiseTex.SampleLevel(OceanSampler, foamPos * 3.7 + t * float2(0.009, 0.011), 0).g;
        laceTex = lerp(saturate((fine1 * 0.55 + fine2 * 0.45 - 0.15) / 0.6), 0.5, saturate(dist / 45.0));

        // The web (FoamWeb): the net of bubble films foam breaks into as it thins, where and when the waves leave thin
        // foam: the film of each wave's backwash draining off the sand, strongest at the top of its run-up and gone by
        // the time the next bore arrives, and the thinning trail behind the surf's broken crests. Its look only is
        // made up; until 2026-10-19 a clock decided when it showed too, and it went with the clock that day. Only near
        // the camera: far away the cells would only alias
        float film = 0.0;
        float rise = 1.0;
        if (ocean.ShoreWarpSRV != 0 && hasBeach)
        {
            film = s.fresh * (1.0 - smoothstep(0.0, max(0.15, ocean.ShoreSurge * 1.5), bedDepth));   // in thin water only
            rise = s.rise;
        }
        float webAmount = max(film, surfTrailWeb) * (1.0 - saturate(dist / 150.0));
        if (webAmount > 0.01)
        {
            // It floats on the water: the backwash's film is carried down the beach as the water drains and back up with
            // the next bore (a bounded shift that follows the swash, so a flow that bends along the coast cannot shear
            // it), the trail's is stretched along the waves' heading
            bool backwash = film >= surfTrailWeb;
            float2 flowDir = backwash ? downhill : s.heading;
            float swashZone = 1.0 - smoothstep(0.0, 2.0 * SWASH_DEPTH, stillDepth);
            float waterTravel = min(2.0 * ocean.ShoreSurge / beachSlope, 8.0) * 0.6 * swashZone;
            float2 webBase = foamPos - flowDir * (backwash ? waterTravel * (1.0 - rise) : 0.0);

            const float webCellSize = 0.95;    // meters across a cell (before stretching and merging)
            const float webStretch = 2.0;      // cells are this much longer along the flow
            const float webRate = 0.9;         // how fast the cell points drift (radians per second of wave time)
            const float webDrop = 0.33;        // a fixed third of the points retired, for uneven cell sizes

            // Bend the space first: a large slow warp squeezes some regions and opens others (uneven cell sizes), a
            // medium one curves the strands, a little fine wobble roughens them
            float2 warpUV = webBase * 0.19;
            float2 bigWarp = float2(noiseTex.SampleLevel(OceanSampler, warpUV * 0.31 + 0.27, 0).r,
                                    noiseTex.SampleLevel(OceanSampler, warpUV * 0.31 + 0.83, 0).r) - 0.5;
            float2 warp = float2(noiseTex.SampleLevel(OceanSampler, warpUV + t * 0.006, 0).r,
                                 noiseTex.SampleLevel(OceanSampler, warpUV + 0.43 - t * 0.005, 0).r) - 0.5;
            float2 wobble = float2(noiseTex.SampleLevel(OceanSampler, warpUV * 2.9 + 0.11, 0).a,
                                   noiseTex.SampleLevel(OceanSampler, warpUV * 2.9 + 0.71, 0).a) - 0.5;
            float2 webPos = webBase + bigWarp * 4.5 + warp * 1.8 + wobble * 0.12;

            // A soft mask, 1 on a strand's centre line, swelling into knots where cells meet (thin hard lines of even
            // brightness read as drawn cracks), with a finer, fainter web inside the cells
            float2 web = FoamWeb(webPos / webCellSize, flowDir, webStretch, t * webRate, webDrop);
            float webLace = saturate(1.0 - web.x / (0.09 + 0.17 * smoothstep(0.4, 0.9, web.y)));
            float2 fine = FoamWeb(webPos / (webCellSize * 0.4) + 17.3, flowDir, webStretch, t * webRate * 1.3, webDrop);
            webLace = max(webLace, saturate(1.0 - fine.x / 0.11) * 0.6 * smoothstep(0.2, 0.55, web.x));

            // Patchy: it thins out and tears open in places instead of covering the water evenly
            float patches = noiseTex.SampleLevel(OceanSampler, webBase * 0.06 - t * 0.004, 0).b;
            webLace *= lerp(0.25, 1.0, smoothstep(0.38, 0.62, patches));

            // Strands are made of bubbles: the fine cells erode the soft mask, so the cores stay solid and the edges
            // break into ragged clusters (cells ~7 cm; flattened before they start to shimmer)
            float bubbles = noiseTex.SampleLevel(OceanSampler, webBase * 1.75 - t * float2(0.013, 0.004), 0).g;
            bubbles = lerp(saturate((bubbles - 0.15) / 0.55), 0.5, saturate(dist / 45.0));
            float webFoam = saturate((webLace * 1.35 - (1.0 - bubbles) * 0.75) * 2.2);

            // Translucent filaments, lightly broken up by the fine cells
            streakFoam = webFoam * webAmount * 0.85 * lerp(0.75, 1.0, cells2) * ocean.ShoreFoam;
        }
    }

    // Thin foam is translucent, thick foam keeps the cell structure as shading.
    // The noise texture has no mips: far away the cells would only alias, so fade to a soft
    // version of the coverage itself.
    float foamFar = saturate(dist / 150.0);
    float foam = saturate((coverage * 1.25 - (1.0 - laceTex)) * 3.0);
    foam = lerp(foam, saturate((coverage - 0.35) * 1.5) * 0.7, foamFar);
    // The surf's white water: a mass of bubbles, eroded more gently than the waterline's thin lace (cut as hard, its
    // edges looked like paper), solid where it is thick; far away as it is (the lace's fade is for thin lines)
    float surfNear = surfMass.cover;
    foam = max(foam, lerp(surfNear, surfFoam, foamFar));
    foam = max(foam, streakFoam * (1.0 - foamFar));   // the web of thinning foam
    foam = max(foam, smoothstep(0.45, 0.9, s.rippleLen) * 0.6 * (1.0 - foamFar));   // churned by strokes (water.fx)
    // What splashes and waders left on the surface (WaterRipples.Foam), broken up by the lace's cells as the waterline's is
    foam = max(foam, saturate((saturate(s.rippleFoam) * 1.25 - (1.0 - laceTex)) * 3.0) * (1.0 - foamFar));
    float thickness = saturate(max(coverage, surfFoam));

    // Always feather the last few centimeters of water: whatever the foam pattern, it must not end
    // in the hard pixel edge where the water surface cuts into the beach.
    float feather = smoothstep(0.0, 0.025, pathLen);
    // The sea's whitecaps, surf and lace die away toward a river's mouth; the river's own foam comes below
    foam *= feather * (1.0 - mouth);
    whitecap *= feather * (1.0 - mouth);
    foamTex = lerp(foamTex, 0.5, foamFar);
    if (foam > 0.001 || whitecap > 0.001)
    {
        float3 skyOnFoam = SkyAmbient(N) * skyVisible;
        color = lerp(color, WaterFoamLit(float3(0.80, 0.80, 0.78), NdotL, sunRadiance, skyOnFoam), whitecap);
        // Thick foam is bright, thinning foam greys as the water shows through its bubbles. Where the surf's white water
        // is the foam, its lumps light it: their tops toward the sun, the shade between them (SurfFoamMass)
        float surfShare = saturate(surfNear * (1.0 - foamFar) / max(foam, 1e-3));
        float3 foamN = normalize(N - float3(surfMass.slope.x, 0.0, surfMass.slope.y) * surfShare);
        float shade = lerp(lerp(0.65, 1.0, foamTex), SurfFoamShade(surfMass, thickness), surfShare);
        float3 foamAlbedo = float3(0.80, 0.80, 0.78) * shade * lerp(0.78, 1.05, thickness);
        color = lerp(color, WaterFoamLit(foamAlbedo, saturate(dot(foamN, L)), sunRadiance, SkyAmbient(foamN) * skyVisible),
                     foam * 0.9);
    }

    // The river's foam toward its mouth, as water.fx has it: along the banks and round what stands in the water, and
    // where the water is churned
    [branch]
    if (mouth > 0.0)
    {
        RiverMouth river = RiverMouthAt(ocean.MouthsSRV, mouthIdx);
        RiverFlow riverFlow = RiverFlowAt(river.Seaward, 0.0, river.FlowSpeed, river.Time, true);
        float riverCover = saturate((1.0 - smoothstep(0.0, 0.12, bufDepth)) * river.EdgeFoam
                                  + smoothstep(0.45, 0.9, s.rippleLen) * 0.6 + s.rippleFoam);
        float riverFoamTex;
        float riverFoam = RiverFoam(ocean.NoiseSRV, OceanSampler, worldPos.xz, riverFlow, true, river.Time, riverCover,
                                    dist, riverFoamTex) * feather;
        if (riverFoam > 0.001)
        {
            float3 riverFoamLit = WaterFoamLit(float3(0.80, 0.80, 0.78) * lerp(0.7, 1.0, riverFoamTex), NdotL, sunRadiance,
                SkyAmbient(N) * skyVisible);
            color = lerp(color, riverFoamLit, riverFoam * 0.9 * mouth);
        }
    }

    // ── The air between the camera and the water (the atmosphere's aerial perspective) ──
    color = ApplyAerialPerspective(color, pixel, s.viewDepth, skyVisible);

    // HDR output — no tonemapping/gamma here.
    // The finalize pass applies ACES + gamma to the entire Composite.

    // EngineSettings.ShowShipWaves: the ships' simulated waves painted over the sea, crests red and troughs blue (full at
    // ±0.3 m), to see the simulation through the sea's own chop
    // and their foam green (full at 1), the calm a hull left in its track yellow (WakeCalmAt, at half its share)
    if (ocean.WakeShow > 0.0)
    {
        float4 wakeShown = WakeAt(ocean, worldPos.xz);
        float3 paint = wakeShown.x > 0.0 ? float3(1.0, 0.15, 0.1) : float3(0.1, 0.3, 1.0);
        float lum = max(dot(color, float3(0.3, 0.6, 0.1)), 0.05) * 3.0;
        color = lerp(color, paint * lum, saturate(abs(wakeShown.x) / 0.3));
        color = lerp(color, float3(0.1, 1.0, 0.2) * lum, saturate(wakeShown.w));
        color = lerp(color, float3(1.0, 0.85, 0.1) * lum, 0.5 * WakeCalmAt(ocean, s.xz));
    }

#if WATER_TRACE_DEBUG
    color = WaterTraceDebug * 0.6;
#endif
    return color;
}

#endif
