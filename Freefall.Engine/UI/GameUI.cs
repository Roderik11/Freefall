using System;
using System.Collections.Generic;
using Squid;
using Freefall.Assets;
using Freefall.Graphics;

namespace Freefall.UI
{
    /// <summary>
    /// What a host's Squid renderer does for the game's UI beyond <see cref="ISquidRenderer"/>:
    /// pictures and fonts that come from assets.
    /// </summary>
    public interface IGameUIRenderer
    {
        /// <summary>
        /// Styles name <paramref name="name"/> to draw from this texture, which Squid is told is
        /// <paramref name="scale"/> times its pixel size (texture rects are given in those units).
        /// </summary>
        void InsertTexture(string name, Texture texture, float scale);

        /// <summary>Text drawn with style font <paramref name="name"/> comes from this face at this pixel height.</summary>
        void RegisterFont(string name, Typeface face, int pixelSize);

        /// <summary>
        /// Pixels per unit of the game's UI (<see cref="GameUI.CurrentScale"/>). The fonts given with
        /// <see cref="RegisterFont"/> are rasterized at their size times this and measured in units, wherever they are used.
        /// </summary>
        float Scale { get; set; }

        /// <summary>
        /// From here to <see cref="EndGameUI"/>, what is drawn is in the game UI's units: scaled by <see cref="Scale"/>
        /// from <paramref name="origin"/> (pixels), and clipped to the picture of <paramref name="size"/> pixels there.
        /// </summary>
        void BeginGameUI(Point origin, Point size);

        /// <summary>Back to drawing in pixels.</summary>
        void EndGameUI();
    }

    /// <summary>
    /// The game's UI: one Squid desktop over the game's picture, separate from the editor's (its
    /// own skin, focus and windows). Project scripts put their HUD and windows on it with
    /// <see cref="Add"/>; the host lays it over the picture, feeds it the mouse and draws it (the
    /// editor: over the scene viewport in play mode).
    ///
    /// Escape opens and closes the menu: the windows added with <c>menu: true</c> show, the cursor
    /// is free, and player control is off (scripts check <see cref="MenuOpen"/>). With the menu
    /// closed the cursor is locked to the picture and only the HUD shows.
    ///
    /// The desktop's bottom layer draws <see cref="Overlay"/>'s marks (crosshair, prompts) and, with
    /// <see cref="ShowFps"/>, the frame rate: one desktop and one batch for everything over the
    /// picture. (Two batches a frame garbled each other: the sprite batch holds a frame's sprites.)
    ///
    /// The desktop is laid out in units, <see cref="CurrentScale"/> pixels each (<see cref="Scale"/>, or
    /// Auto by the picture's height): the host places it with <see cref="Place"/>, gives Squid the mouse
    /// through <see cref="ToUnits"/> and draws it with <see cref="Draw"/> / <see cref="DrawNested"/>, and
    /// the renderer maps every rect to pixels and draws the skin's fonts rasterized at their size times
    /// the scale. Positions, sizes, <c>Gui.MousePosition</c> and text sizes all agree in units, so game
    /// code never sees the scale.
    ///
    /// What game code adds goes into a band across the middle of the desktop, <see cref="Width"/> of the picture wide
    /// (all of it by default): on an ultrawide screen a player narrows it, and the HUD and every panel lay out as if the
    /// picture were that narrow, so nothing sits at the far edges. Covers of the whole picture (a fade, a title card) are
    /// added with <c>whole: true</c>; the marks (the crosshair) are the whole picture's too. <see cref="AddOnTop"/> has a
    /// band of its own over everything else, for what must lie over the HUD and its covers (the options' panel), and the
    /// whole picture for a loading screen. The layers, bottom up: the marks, the band, the whole picture's covers, the
    /// top band, the whole picture's top covers.
    /// </summary>
    public static class GameUI
    {
        // The bottom layer: always the desktop's first control, moved with the others to a new desktop.
        // Declared before Desktop: static fields initialize in order, and NewDesktop puts it on.
        private static readonly MarksLayer _marks = new();

        // The band what game code adds lies in (Width), the desktop's second control, over the marks and under every
        // cover. A Frame takes no mouse itself, so what is in it does; what lies beyond its edges is neither drawn nor
        // hit (a side panel slid out). Declared before Desktop, as the marks.
        private static readonly Frame _band = new() { NoEvents = true };

        // The band of AddOnTop: as the band, over the covers and under the top covers (a loading screen)
        private static readonly Frame _topBand = new() { NoEvents = true };

        public static Desktop Desktop { get; private set; } = NewDesktop(null);

        /// <summary>The look of every control on the desktop. Re-applied when the asset is edited.</summary>
        public static UISkin Skin
        {
            get => _skin;
            set
            {
                if (_skin == value) return;
                _skin = value;
                ApplySkin();
            }
        }

        /// <summary>Windows shown, cursor free, player control off.</summary>
        public static bool MenuOpen
        {
            get => _menuOpen;
            set
            {
                if (_menuOpen == value) return;
                _menuOpen = value;
                foreach (var control in _menu)
                    control.Visible = value;
                MenuChanged?.Invoke();
            }
        }

        public static event Action MenuChanged;

        /// <summary>
        /// The menu stays open and Escape does nothing: a main menu, where there is no game to go back to. Whoever sets
        /// it clears it again when it goes (Reset does too).
        /// </summary>
        public static bool MenuAlwaysOpen
        {
            get => _menuAlwaysOpen;
            set
            {
                _menuAlwaysOpen = value;
                if (value) MenuOpen = true;
            }
        }

        private static bool _menuAlwaysOpen;

        /// <summary>True from the first <see cref="Update"/> of a run to <see cref="Reset"/>.</summary>
        public static bool Running { get; private set; }

        /// <summary>Frames per second and milliseconds per frame in the top right corner (the host or game code turns it on).</summary>
        public static bool ShowFps { get; set; }

        /// <summary>
        /// How big the UI draws: pixels per unit, so 1.5 draws every control, font and mark half as big again. Game code
        /// sets it from its options; 0 (the default, and again after <see cref="Reset"/>) is Auto, see
        /// <see cref="AutoScaleHeight"/>. The desktop is laid out in units, so nothing of the game's own changes with it.
        /// </summary>
        public static float Scale { get; set; }

        /// <summary>
        /// The picture height the UI was made for. Auto keeps a scale of 1 up to it and grows with taller pictures in
        /// quarter steps: 1.5 on a 2160 picture against 1440.
        /// </summary>
        public static int AutoScaleHeight { get; set; } = 1440;

        /// <summary>The scale the desktop has this frame: <see cref="Scale"/>, or Auto's for the picture.</summary>
        public static float CurrentScale { get; private set; } = 1f;

        /// <summary>
        /// The share of the picture's width the game's UI lays out in, centred: 1 (the default, and again after
        /// <see cref="Reset"/>) is all of it, down to 0.3. A player on an ultrawide screen narrows it so the HUD and the
        /// panels come in from the far edges, as if the picture were that narrow. Game code sets it from its options.
        /// </summary>
        public static float Width { get; set; } = 1f;

        /// <summary>
        /// The band the game's UI lays out in, in units: <see cref="Width"/> of the picture across, all of its height.
        /// What <see cref="Add"/> puts on lies in it, so HUD code places its controls against this, not the desktop.
        /// </summary>
        public static Point Area => _band.Size;

        /// <summary>Where the picture is in the host's window, in pixels (the desktop's unit 0, 0).</summary>
        public static Point Origin { get; private set; }

        // The picture's size in pixels, which the desktop is clipped to
        private static Point _pixels = new(1280, 720);

        /// <summary>Auto's scale for a picture this many pixels high.</summary>
        public static float AutoScale(int pictureHeight)
        {
            if (AutoScaleHeight <= 0 || pictureHeight <= AutoScaleHeight) return 1f;
            return MathF.Round(pictureHeight / (float)AutoScaleHeight * 4f) / 4f;
        }

        /// <summary>
        /// Once per frame by the host, before the desktop updates: where the picture is in its window and how big, in
        /// pixels. The desktop gets the picture's size in units (rounded up: it covers the picture to the last pixel).
        /// </summary>
        public static void Place(Point origin, Point pixels)
        {
            float scale = Scale > 0f ? Math.Clamp(Scale, 0.25f, 8f) : AutoScale(pixels.y);
            CurrentScale = scale;
            Origin = origin;
            _pixels = pixels;
            if (Gui.Renderer is IGameUIRenderer renderer) renderer.Scale = scale;

            Desktop.Position = new Point();
            Desktop.Size = new Point((int)MathF.Ceiling(pixels.x / scale - 0.001f), (int)MathF.Ceiling(pixels.y / scale - 0.001f));

            // The band: Width of it across, centred
            float width = float.IsFinite(Width) ? Math.Clamp(Width, 0.3f, 1f) : 1f;
            int across = Math.Min(Desktop.Size.x, (int)MathF.Round(Desktop.Size.x * width));
            _band.Position = _topBand.Position = new Point((Desktop.Size.x - across) / 2, 0);
            _band.Size = _topBand.Size = new Point(across, Desktop.Size.y);
        }

        /// <summary>A point in the host's window (pixels) in the desktop's units: the mouse, for <c>Gui.SetMouse</c>.</summary>
        public static Point ToUnits(Point pixel)
            => new((int)MathF.Floor((pixel.x - Origin.x) / CurrentScale), (int)MathF.Floor((pixel.y - Origin.y) / CurrentScale));

        /// <summary>A length or a place in the desktop's units in pixels of the picture (from its top left corner).</summary>
        public static int ToPixels(int units) => (int)MathF.Floor(units * CurrentScale + 0.5f);

        /// <summary>The host draws the desktop with this: its own batch, scaled from <see cref="Origin"/>.</summary>
        public static void Draw()
        {
            var renderer = Gui.Renderer as IGameUIRenderer;
            renderer?.BeginGameUI(Origin, _pixels);
            try { Desktop.Draw(); }
            finally { renderer?.EndGameUI(); }
        }

        /// <summary>The host draws the desktop with this inside its own desktop's draw (the editor's viewport).</summary>
        public static void DrawNested()
        {
            var renderer = Gui.Renderer as IGameUIRenderer;
            renderer?.BeginGameUI(Origin, _pixels);
            try { Desktop.DrawNested(); }
            finally { renderer?.EndGameUI(); }
        }

        private static UISkin _skin;
        private static bool _menuOpen;
        private static readonly List<Control> _menu = new();
        private static bool _listening;

        /// <summary>
        /// Puts a control on the game's UI. A HUD control (a bar, the hotbar) always shows; a menu
        /// control (a window) only while the menu is open. It goes into the band (<see cref="Area"/>, narrowed by
        /// <see cref="Width"/>), its position counted from the band's corner; with <paramref name="whole"/> on the
        /// whole picture instead, over everything in the band: a fade or a title card that covers it all. Whoever adds
        /// it takes it off again in its Destroy, see <see cref="Remove"/>.
        /// </summary>
        public static void Add(Control control, bool menu = false, bool whole = false)
        {
            if (control == null) return;

            if (whole)
                // Under the top band and the top covers, also when added after them (a scene's HUD built while its
                // loading screen shows)
                Desktop.Controls.Insert(UnderTop(Desktop), control);
            else
                _band.Controls.Add(control);

            if (menu)
            {
                _menu.Add(control);
                control.Visible = _menuOpen;
            }
        }

        /// <summary>
        /// Puts a control over every other, also over those added after it with <see cref="Add"/>. Into the top band
        /// (<see cref="Area"/>, narrowed as the band) without <paramref name="whole"/>: a panel that lies over the HUD
        /// (the options); on the whole picture with it, over the top band too: a loading screen, a fade to black. Taken
        /// off with <see cref="Remove"/>.
        /// </summary>
        public static void AddOnTop(Control control, bool whole = true)
        {
            if (control == null) return;
            if (!whole)
            {
                _topBand.Controls.Add(control);
                return;
            }
            Desktop.Controls.Add(control);
            _top.Add(control);
        }

        private static readonly List<Control> _top = new();

        /// <summary>
        /// A point of the desktop (in units, as <c>Gui.MousePosition</c>) lies on the picture itself, clear of every panel
        /// and piece of the HUD: what a drag lets go there falls into the world (ItemUI destroys one of the player's items
        /// there). Layers over the whole picture (the marks, a fade) do not count. The bands are looked into, since they
        /// only hold what game code adds: in a band, or in a layer as large as what holds it, a control smaller than what
        /// holds it is a piece and a control as large is a layer, looked into in turn. A test of the desktop's own controls
        /// alone takes the band for a layer at <see cref="Width"/> 1, finds no panel anywhere, and destroyed every item
        /// moved within the pack in 0.1.62 and 0.1.63.
        /// </summary>
        public static bool OverPicture(Point at)
        {
            var desktop = Desktop;
            if (desktop == null) return false;
            foreach (var control in desktop.Controls)
            {
                if (!control.Visible || !control.Hit(at.x, at.y)) continue;
                if (control == _band || control == _topBand)
                {
                    if (OnPiece(((Frame)control).Controls, at, control.Size)) return false;
                }
                else if (control.Size.x < desktop.Size.x || control.Size.y < desktop.Size.y)
                    return false;
            }
            return true;
        }

        // A visible control under the point that is smaller than what holds it, or such a one inside a frame as large
        private static bool OnPiece(ControlCollection controls, Point at, Point holder)
        {
            foreach (var control in controls)
            {
                if (!control.Visible || !control.Hit(at.x, at.y)) continue;
                if (control.Size.x < holder.x || control.Size.y < holder.y) return true;
                if (control is Frame layer && OnPiece(layer.Controls, at, control.Size)) return true;
            }
            return false;
        }

        // Where a cover of the whole picture goes in: under the top band and the top covers
        private static int UnderTop(Desktop desktop)
        {
            int at = desktop.Controls.Count;
            if (_topBand.Parent == desktop) at = Math.Min(at, desktop.Controls.IndexOf(_topBand));
            if (_top != null)   // null while the statics initialize (NewDesktop for Desktop)
                foreach (var top in _top)
                    if (top.Parent == desktop) at = Math.Min(at, desktop.Controls.IndexOf(top));
            return at;
        }

        /// <summary>
        /// Takes a control off the desktop. The desktop is renewed with the rest of its controls,
        /// because it remembers the control under the mouse, the focused and the last clicked
        /// window in fields nothing else can clear, and a script control left there would keep the
        /// old script assembly loaded after a reload.
        /// </summary>
        public static void Remove(Control control)
        {
            if (control == null) return;
            _menu.Remove(control);
            _top.Remove(control);
            control.Parent = null;
            Desktop = NewDesktop(Desktop);
        }

        /// <summary>
        /// Once per frame by the host while the game runs, before the desktop updates: Escape, and
        /// the cursor lock that goes with a closed menu.
        /// </summary>
        public static void Update()
        {
            if (!Running)
            {
                Running = true;
                if (!_listening)
                {
                    Freefall.Base.MessageDispatcher.AddListener("AssetReloaded", OnAssetReloaded);
                    _listening = true;
                }
            }

            if (MenuAlwaysOpen)
                MenuOpen = true;
            // A text box with the keys (the chat's line) takes its own Escape: it lets the text go without
            // the menu opening or closing under it
            else if (Input.IsKeyPressed(Keys.Escape) && Desktop?.FocusedControl is not Squid.TextBox)
                MenuOpen = !MenuOpen;

            Input.IsMouseLocked = !_menuOpen;
        }

        /// <summary>The game stopped: an empty desktop, menu closed, cursor free.</summary>
        public static void Reset()
        {
            foreach (var control in new List<Control>(Desktop.Controls))
                if (control != _marks && control != _band && control != _topBand) control.Parent = null;
            foreach (var control in new List<Control>(_band.Controls))
                control.Parent = null;
            foreach (var control in new List<Control>(_topBand.Controls))
                control.Parent = null;
            _menu.Clear();
            _top.Clear();
            _menuOpen = false;
            _menuAlwaysOpen = false;
            _skin = null;
            Scale = 0f;
            Width = 1f;
            Desktop = NewDesktop(null);
            Running = false;
            Input.IsMouseLocked = false;
            MenuChanged = null;
        }

        private static Desktop NewDesktop(Desktop old)
        {
            var desktop = new Desktop
            {
                // The host's own desktop draws the cursor over both
                ShowCursor = false,
                Skin = old?.Skin ?? new Skin(),
                Position = old?.Position ?? new Point(),
                Size = old?.Size ?? new Point(1280, 720),
            };
            desktop.TooltipControl.Style = "tooltip";

            if (old != null)
                foreach (var control in new List<Control>(old.Controls))
                    control.Parent = desktop;
            if (_marks.Parent != desktop)
                desktop.Controls.Insert(0, _marks);
            if (_band.Parent != desktop)
                desktop.Controls.Insert(1, _band);
            if (_topBand.Parent != desktop)
            {
                int at = desktop.Controls.Count;
                if (_top != null)   // null while the statics initialize
                    foreach (var top in _top)
                        if (top.Parent == desktop) at = Math.Min(at, desktop.Controls.IndexOf(top));
                desktop.Controls.Insert(at, _topBand);
            }

            return desktop;
        }

        private static void ApplySkin()
        {
            if (_skin == null) return;
            _skin.ApplyTo(Desktop.Skin, Gui.Renderer as IGameUIRenderer);

            // Controls look their style up once, when they join a desktop: a style that is new to
            // the skin reaches them only by joining again
            Desktop = NewDesktop(Desktop);
        }

        /// <summary>
        /// Under every other control: the marks game code asked for this frame, and the frame rate. Takes
        /// no mouse (NoEvents), so the picture under it stays the hot control.
        /// </summary>
        private sealed class MarksLayer : Control
        {
            private readonly System.Diagnostics.Stopwatch _clock = new();
            private int _frames;
            private string _fps = "";

            public MarksLayer()
            {
                Dock = DockStyle.Fill;
                NoEvents = true;
            }

            protected override void DrawStyle(Style style, float opacity)
            {
                Overlay.Draw(Gui.Renderer, Location, Size, opacity);
                if (ShowFps) DrawFps(opacity);
            }

            // Averaged over half a second (a number that changes every frame cannot be read), on a dark box,
            // in the colour of the rate: red under 90, yellow to 120, green above
            private const int FpsFontSize = 24;
            private double _rate;

            private void DrawFps(float opacity)
            {
                // From the first frame drawn: the time before it (loading the scene) is no frame of the game's
                if (!_clock.IsRunning) _clock.Start();
                else _frames++;
                double seconds = _clock.Elapsed.TotalSeconds;
                if (seconds >= 0.5)
                {
                    _rate = _frames / seconds;
                    _fps = $"{_rate:0} fps  {seconds * 1000 / _frames:0.0} ms";
                    _frames = 0;
                    _clock.Restart();
                }
                var renderer = Gui.Renderer;
                var name = _skin?.FontNameAt(renderer as IGameUIRenderer, FpsFontSize);
                int font = name != null ? renderer.GetFont(name) : -1;
                if (_fps.Length == 0 || font < 0) return;

                var extent = renderer.GetTextSize(_fps, font);
                const int pad = 8;
                int x = Location.x + Size.x - extent.x - 16, y = Location.y + 10;
                renderer.DrawBox(x - pad, y - pad / 2, extent.x + 2 * pad, extent.y + pad, ColorInt.ARGB(0.6f * opacity, 0f, 0f, 0f));

                int color = _rate < 90 ? ColorInt.ARGB(opacity, 1f, 0.32f, 0.26f)
                          : _rate <= 120 ? ColorInt.ARGB(opacity, 1f, 0.84f, 0.25f)
                          : ColorInt.ARGB(opacity, 0.4f, 0.92f, 0.4f);
                renderer.DrawText(_fps, x + 1, y + 1, font, ColorInt.ARGB(0.8f * opacity, 0f, 0f, 0f));
                renderer.DrawText(_fps, x, y, font, color);
            }
        }

        private static void OnAssetReloaded(Freefall.Base.Message message)
        {
            if (_skin != null && message.Data is UISkin skin && skin.Guid == _skin.Guid)
            {
                _skin = skin;
                ApplySkin();
            }
        }
    }
}
