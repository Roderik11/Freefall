using System.IO;
using Freefall.Animation;
using Freefall.Assets;

namespace Freefall.Assets.Loaders
{
    /// <summary>
    /// Loads Skeleton assets from cache (.skel files).
    /// Unpacks via SkeletonPacker — the unpacked Skeleton
    /// is already the runtime type.
    /// </summary>
    [AssetLoader(typeof(Skeleton))]
    public class SkeletonLoader : IAssetLoader
    {
        private readonly SkeletonPacker _packer = new();

        public Asset Load(string name, AssetManager manager)
        {
            var cachePath = AssetDatabase.ResolveCachePath(name, "Skeleton");
            if (cachePath == null || !Artifacts.Exists(cachePath))
                throw new FileNotFoundException($"Cache file not found for skeleton '{name}'");

            return LoadFromCache(cachePath, name, manager);
        }

        /// <summary>
        /// The skeleton in this cache file. Without it LoadByGuid fell back to Load(name), a lookup by the skeleton's
        /// name, which picks whichever model file's skeleton of that name comes first ("Armature" is common).
        /// </summary>
        public Asset LoadFromCache(string cachePath, string name, AssetManager manager, string sourceGuid = null)
        {
            Skeleton skeleton;
            using (var stream = Artifacts.Open(cachePath))
                skeleton = _packer.Read(stream);

            skeleton.Name = name;
            return skeleton;
        }

        /// <summary>
        /// A reimported skeleton put into the loaded one, so the bones match the reloaded mesh: without it a re-export at
        /// another size or rest pose reloaded the mesh in place and kept the old bones, which skinned the new vertices
        /// round the old joints (the kraken at twice its size, 2026-12-12). The new values go into the existing Bone
        /// objects, which animators, meshes and bone maps hold. A skeleton whose bones changed (other names or count) keeps
        /// its stale instance, since animators size their buffers by it: such a change needs the scene reopened.
        /// </summary>
        public bool Reload(Asset existing, string cachePath, string name, AssetManager manager, string guid)
        {
            if (existing is not Skeleton live) return false;

            Skeleton fresh;
            using (var stream = Artifacts.Open(cachePath))
                fresh = _packer.Read(stream);

            if (fresh.Bones.Length != live.Bones.Length)
            {
                Debug.LogWarning("Skeleton", $"'{name}' reimported with {fresh.Bones.Length} bones in place of {live.Bones.Length}: reopen the scene for the new skeleton");
                return false;
            }
            for (int i = 0; i < live.Bones.Length; i++)
            {
                if (live.Bones[i].Name == fresh.Bones[i].Name && live.Bones[i].Parent == fresh.Bones[i].Parent) continue;
                Debug.LogWarning("Skeleton", $"'{name}' reimported with other bones (#{i} is now '{fresh.Bones[i].Name}'): reopen the scene for the new skeleton");
                return false;
            }

            for (int i = 0; i < live.Bones.Length; i++)
            {
                var to = live.Bones[i];
                var from = fresh.Bones[i];
                to.BindPose = from.BindPose;
                to.BindPoseMatrix = from.BindPoseMatrix;
                to.OffsetMatrix = from.OffsetMatrix;
                to.Correction = from.Correction;
            }
            live.FlipXZ = fresh.FlipXZ;
            return true;
        }
    }
}
