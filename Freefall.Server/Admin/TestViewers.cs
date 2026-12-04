using System.Numerics;
using Freefall.Base;
using Freefall.Components;

namespace Freefall.Server.Admin
{
    /// <summary>
    /// Viewers that stand in for players until clients connect: an entity each, kept through scene loads and never saved,
    /// added to <see cref="Vicinity"/>, which the world cells, the terrain's collision and the NPCs' rings follow. --viewer
    /// places the first; the admin host adds, moves and removes them. Main thread only.
    /// </summary>
    static class TestViewers
    {
        /// <summary>Eye height over the ground for a viewer placed without a height.</summary>
        public const float EyeHeight = 1.8f;

        private sealed class Viewer
        {
            public int Id;
            public string Name = "";
            public Entity Entity = null!;
            /// <summary>Placed without a height: stood on the ground now and after every load.</summary>
            public bool OnGround;
        }

        private static readonly List<Viewer> viewers = new();
        private static int nextId = 1;

        /// <param name="y">Null: on the ground (terrain height + eye height), again after each load.</param>
        public static int Add(string? name, float x, float z, float? y)
        {
            var viewer = new Viewer { Id = nextId++, OnGround = y == null };
            viewer.Name = string.IsNullOrWhiteSpace(name) ? $"Viewer {viewer.Id}" : name.Trim();
            viewer.Entity = new Entity($"Server viewer {viewer.Id}: {viewer.Name}") { Flags = EntityFlags.DontDestroy | EntityFlags.DontSave };
            viewer.Entity.Transform.Position = Place(x, z, y);
            Vicinity.AddViewer(viewer.Entity.Transform);
            viewers.Add(viewer);
            return viewer.Id;
        }

        public static bool Move(int id, float x, float z, float? y)
        {
            var viewer = viewers.FirstOrDefault(v => v.Id == id);
            if (viewer == null) return false;
            viewer.OnGround = y == null;
            viewer.Entity.Transform.Position = Place(x, z, y);
            // The rings are looked at every so often; a moved viewer should not wait for that
            Vicinity.LookSoon();
            return true;
        }

        public static bool Remove(int id)
        {
            var viewer = viewers.FirstOrDefault(v => v.Id == id);
            if (viewer == null) return false;
            Vicinity.RemoveViewer(viewer.Entity.Transform);
            viewer.Entity.Destroy();
            viewers.Remove(viewer);
            return true;
        }

        /// <summary>After a load: viewers placed without a height stand on the new ground.</summary>
        public static void Ground()
        {
            foreach (var viewer in viewers)
            {
                if (!viewer.OnGround) continue;
                var p = viewer.Entity.Transform.Position;
                viewer.Entity.Transform.Position = Place(p.X, p.Z, null);
            }
        }

        public static List<ViewerStatus> Describe()
        {
            var list = new List<ViewerStatus>(viewers.Count);
            foreach (var v in viewers)
            {
                var p = v.Entity.Transform.Position;
                list.Add(new ViewerStatus(v.Id, v.Name, Math.Round(p.X, 2), Math.Round(p.Y, 2), Math.Round(p.Z, 2), v.OnGround));
            }
            return list;
        }

        private static Vector3 Place(float x, float z, float? y)
        {
            if (y is { } height) return new Vector3(x, height, z);
            var terrain = ComponentCache<TerrainRenderer>.All.Count > 0 ? ComponentCache<TerrainRenderer>.All[0] : null;
            return new Vector3(x, terrain != null ? terrain.GetHeight(new Vector3(x, 0f, z)) + EyeHeight : 0f, z);
        }
    }
}
