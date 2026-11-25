using Squid;
using Freefall.UI;

namespace Freefall.Editor
{
    /// <summary>
    /// Plays host to the game's UI (<see cref="GameUI"/>) in play mode: a second Squid desktop laid
    /// over the scene viewport. The editor's desktop updates first; then the game's gets the mouse
    /// if the editor left it to the picture (nothing of the editor's, a menu or a tooltip, is on top
    /// of it there), and the viewport draws it over the picture inside the editor's own draw, so
    /// editor popups stay in front.
    /// </summary>
    internal static class GameUIHost
    {
        /// <summary>The viewport showing the game's picture this frame (the main camera's target).</summary>
        public static InnerViewport? Viewport;

        /// <summary>The mouse is on a control of the game's UI, not on the bare picture.</summary>
        public static bool MouseOverGameUI
        {
            get
            {
                if (!GameUI.Running) return false;
                var hot = GameUI.Desktop.HotControl;
                return hot != null && hot != GameUI.Desktop;
            }
        }

        /// <summary>After the editor's desktop has updated.</summary>
        public static void Update(Desktop editor)
        {
            var view = Viewport;
            if (Engine.IsEditor || view == null || view.Desktop != editor)
            {
                if (GameUI.Running) GameUI.Reset();
                editor.ShowCursor = true;
                return;
            }

            GameUI.Update();

            // The game's desktop over the viewport, in the game UI's units (GameUI.Scale); the editor's are pixels
            var desktop = GameUI.Desktop;
            var at = view.Location;
            var size = view.Size;
            GameUI.Place(at, size);
            Input.LockArea = new Vortice.Mathematics.RectI(at.x, at.y, size.x, size.y);

            // A locked cursor is the game's: nothing of either desktop follows it
            editor.ShowCursor = !Input.IsMouseLocked;

            // A tool holds the game's cursor (MCP play_input): the game's desktop gets that cursor and
            // the tool's buttons, with button states of its own, and the editor's are put back after
            if (Input.SimulatedCursor is { } simulated)
            {
                UpdateSimulated(desktop, simulated);
                return;
            }
            if (_simulating)
            {
                _simulating = false;
                System.Array.Clear(_simulatedButtons);
            }

            // Elsewhere for the game: nothing of its gets hovered or clicked
            bool mouseHere = !Input.IsMouseLocked && editor.HotControl == view;
            var mouse = mouseHere ? GameUI.ToUnits(Gui.MousePosition) : new Point(-100000, -100000);
            UpdateAt(desktop, mouse, mouseHere ? Gui.MouseScroll : 0);
        }

        // The game desktop's button states while a tool drives it
        private static readonly ButtonState[] _simulatedButtons = new ButtonState[5];
        private static readonly ButtonState[] _editorButtons = new ButtonState[5];
        private static bool _simulating;

        // Where the game's desktop had the mouse last frame, in its units (Squid takes the movement from the last
        // position it was given, which is the editor's in its pixels)
        private static Point _gameMouse = new(int.MinValue, int.MinValue);

        /// <summary>
        /// Updates the game's desktop with the mouse at <paramref name="mouse"/> in its units, moved from where it had it
        /// last, and gives the editor's back after. The editor's frame is done with the mouse by now, and the next one sets
        /// it anew.
        /// </summary>
        private static void UpdateAt(Desktop desktop, Point mouse, int scroll)
        {
            var editorMouse = Gui.MousePosition;
            int editorScroll = Gui.MouseScroll;

            if (_gameMouse.x == int.MinValue) _gameMouse = mouse;
            Gui.SetMouse(_gameMouse.x, _gameMouse.y, 0);
            Gui.SetMouse(mouse.x, mouse.y, scroll);
            _gameMouse = mouse;
            desktop.Update();

            Gui.SetMouse(editorMouse.x, editorMouse.y, 0);
            Gui.SetMouse(editorMouse.x, editorMouse.y, editorScroll);
        }

        private static void UpdateSimulated(Desktop desktop, System.Numerics.Vector2 cursor)
        {
            _simulating = true;
            Gui.GetButtonStates(_editorButtons);

            // The tool's cursor is in pixels of the picture
            var here = GameUI.ToUnits(new Point(GameUI.Origin.x + (int)MathF.Round(cursor.X), GameUI.Origin.y + (int)MathF.Round(cursor.Y)));
            Gui.SetButtonStates(_simulatedButtons);
            Gui.SetButtons(Input.IsSimulatedButtonDown(0), Input.IsSimulatedButtonDown(1), Input.IsSimulatedButtonDown(2));
            UpdateAt(desktop, here, Input.SimulatedWheel);
            Gui.GetButtonStates(_simulatedButtons);

            Gui.SetButtonStates(_editorButtons);
        }

        /// <summary>Where a tool's cursor is over the game's UI, in the editor's window, or null (for the cursor mark).</summary>
        public static Point? SimulatedCursorOnDesktop
            => Input.SimulatedCursor is { } c && GameUI.Running
                ? new Point(GameUI.Origin.x + (int)MathF.Round(c.X), GameUI.Origin.y + (int)MathF.Round(c.Y))
                : null;

        /// <summary>Inside the viewport's draw, over the picture.</summary>
        public static void Draw(InnerViewport view)
        {
            if (!GameUI.Running || view != Viewport) return;

            // With the game's mouse in its units, as in its update: what follows the mouse (a lifted item) is drawn there
            var editorMouse = Gui.MousePosition;
            int editorScroll = Gui.MouseScroll;
            if (_gameMouse.x != int.MinValue) Gui.SetMouse(_gameMouse.x, _gameMouse.y, 0);
            try
            {
                GameUI.DrawNested();
            }
            finally
            {
                Gui.SetMouse(editorMouse.x, editorMouse.y, 0);
                Gui.SetMouse(editorMouse.x, editorMouse.y, editorScroll);
            }

            // Where a tool's cursor is, so a screenshot shows what it points at: a small cross
            if (SimulatedCursorOnDesktop is { } c)
            {
                var renderer = Gui.Renderer;
                int white = ColorInt.ARGB(0.9f, 1f, 1f, 1f), dark = ColorInt.ARGB(0.8f, 0f, 0f, 0f);
                renderer.DrawBox(c.x - 7, c.y - 1, 15, 3, dark);
                renderer.DrawBox(c.x - 1, c.y - 7, 3, 15, dark);
                renderer.DrawBox(c.x - 6, c.y, 13, 1, white);
                renderer.DrawBox(c.x, c.y - 6, 1, 13, white);
            }
        }
    }
}
