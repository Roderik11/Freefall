// A decal material's settings (decal.fx is the effect its .mat names; decals_cs.hlsl reads the block by the decal's
// MaterialId). Packed tightly in declaration order (Material.WriteSetting): every member carries its "//=" default, and
// the block stays within Material.SettingsStride (256 bytes). FXParser reads the struct from decal.fx's text, which
// includes this file.
#ifndef DECAL_SETTINGS_HLSLI
#define DECAL_SETTINGS_HLSLI

struct Settings
{
    TextureRef Albedo;          //= White      -- Colour (rgb) and opacity (a). With RainFilled the opacity is the puddle's depth
    TextureRef Normal;          //= FlatNormal -- Normal map in the decal's frame (its X right, its -Z up the texture)
    TextureRef Mask;            //= White      -- Roughness (r), metal (g), AO (b)
    TextureRef Height;          //= Black      -- Relief (r), 0..1 onto HeightMin..HeightMax, for the screen-space displacement
    float3 Color;               //= 1, 1, 1    -- Multiplies the albedo map
    uint AlbedoMode;            //= 0 [0, 1]   -- 0 Replace (paint over), 1 Darken (multiplies the surface by the colour: grime, soot, damp)
    float AlbedoOpacity;        //= 1 [0, 1]   -- How much of the colour (0 = the surface keeps its own)
    uint NormalMode;            //= 1 [0, 1]   -- 0 Replace (the decal's normal), 1 Detail (adds the decal's tilt: the surface's own detail stays)
    float NormalOpacity;        //= 1 [0, 1]   -- How much of the normal
    float NormalStrength;       //= 1 [0, 4]   -- Steepens or flattens the normal map
    float MaskOpacity;          //= 0 [0, 1]   -- How much of roughness, metal and AO (0 = the surface keeps its own)
    float Roughness;            //= 1 [0, 1]   -- Multiplies the mask's roughness
    float Metal;                //= 1 [0, 1]   -- Multiplies the mask's metal
    uint HeightMode;            //= 0 [0, 1]   -- 0 Add (on top of the surface's relief: a crack), 1 Replace (the surface's relief goes: a puddle flattens the cobbles)
    float HeightOpacity;        //= 0 [0, 1]   -- How much of the relief (0 = none)
    float HeightMin;            //= 0          -- Metres at the height map's 0 (negative: a dent)
    float HeightMax;            //= 0.02       -- Metres at its 1
    float2 AngleFade;           //= 50, 75     -- Degrees between the surface and the projection axis: full up to x, gone at y
    float EdgeFade;             //= 0.15 [0, 0.5] -- Share of the box's height over which it fades out at the top and bottom
    uint AtlasColumns;          //= 1          -- Tiles across the textures (Decal.Variant picks one)
    uint AtlasRows;             //= 1          -- Tiles down
    uint Receivers;             //= 3 [0, 15]  -- What it lands on, a bit each: 1 static meshes, 2 terrain, 4 vegetation, 8 characters
    bool RainFilled;            //= false      -- Puddles: the opacity is the hollow's depth (the middle fills first). Damp first, water once the rain's puddles are a quarter full, its surface level with the shoreline (the height settings and map are not used); drying, the water goes and a damp stain shrinks to the middle
    float Ripples;              //= 0 [0, 2]   -- Puddles: rings where the drops strike, as many as the rain at the camera
    float DentDepth;            //= 0 [0, 0.08] -- Puddles: metres the ground sinks at the deepest, wet or dry (the screen-space displacement, sloped normals): the hollow the rain fills and the snow drifts into
    float3 SiltColor;           //= 0.6, 0.53, 0.44 -- Puddles: the silt and grit the water leaves in the hollow, multiplying the ground (in its joints most, a dusting on the stones)
    float SiltOpacity;          //= 0 [0, 1]   -- Puddles: how much silt covers the hollow's floor (0 = none)
    float SiltRoughness;        //= 0.85 [0, 1] -- Puddles: the dry silt's roughness
    float SiltFlatten;          //= 0.5 [0, 1] -- Puddles: how much the silt evens out the stones in the hollow (fills their joints)
    bool Print;                 //= false      -- Footprints: the opacity is the print's depth; what it does depends on the ground: in snow it presses a dent and packs the snow (thin snow scraped off to the ground), on soft wet ground a dark damp dent, on soft dry ground a shallow dent, on dry stone nothing. The colour and the other maps are not used
    float PrintDepth;           //= 0.03 [0, 0.1] -- Footprints: metres a print sinks in snow at its deepest (half on soft ground without snow)
    float PrintFill;            //= 0.15 [0.01, 1] -- Footprints: covers' worth of fresh snow that fills a print in again (0.15: ~1.5 minutes of heavy snow)
    bool Blood;                 //= false      -- Blood: the opacity is the blood's thickness. It spreads from its thickest part out (SpreadTime), lies on top of the weather (on snow, on wet stone) as a glossy film, level where thick with a meniscus at its edge, the colour (Color) where thick and a stain (ThinColor) where thin, and dries (DryTime): dull, darker, browner, thin parts first
    float3 ThinColor;           //= 0.55, 0.06, 0.05 -- Blood: what a thin film multiplies the surface under it by (a red stain); Color is the blood's own where it is thick
    float SpreadTime;           //= 0.15 [0, 120] -- Blood: seconds to spread to its whole shape, quick at first and slower as it thins (a splat: a fraction of a second; a pool under a body: tens of seconds)
    float ThickAt;              //= 0.35 [0.01, 1] -- Blood: the thickness from which it hides the surface under it
    float DryTime;              //= 900 [1, 7200] -- Blood: seconds until the thickest of it has dried (thin parts sooner)
    float3 DryColor;            //= 0.45, 0.3, 0.27 -- Blood: what drying multiplies its colour by (darker and browner)
    float WetRoughness;         //= 0.06 [0, 1] -- Blood: its roughness while wet
    float DryRoughness;         //= 0.6 [0, 1] -- Blood: its roughness dried
    float Meniscus;             //= 1 [0, 8]   -- Blood: how much its edge tilts the light (the film's rounded rim catching highlights)
    float BloodDepth;           //= 0.002 [0, 0.02] -- Blood: metres it stands at full thickness: the slope of its rim and, with HeightOpacity, the level it fills the ground's relief to
    float SnowFill;             //= 0.1 [0, 1] -- Blood: covers' worth of fresh snow that buries it (0 = never)
    float PlacedAge;            //= 0 [0, 100000] -- Blood: seconds old a placed (not spawned) decal's blood is taken to be: 0 fresh, past DryTime dried
    float SoakedRoughness;      //= 0.45 [0, 1] -- Blood: the least roughness it has on what soaks it up (the terrain, plants): soil does not stay glossy
};

Settings LoadDecalSettings(uint materialsIdx, uint materialId)
{
    StructuredBuffer<MaterialData> materials = ResourceDescriptorHeap[materialsIdx];
    ByteAddressBuffer all = ResourceDescriptorHeap[NonUniformResourceIndex(materials[materialId].SettingsBufferIdx)];
    return all.Load<Settings>(materialId * 256u);
}

#endif
