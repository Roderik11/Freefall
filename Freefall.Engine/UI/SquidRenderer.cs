using System;
using System.Collections.Generic;
using Vortice.Direct3D12;
using Vortice.Mathematics;
using Freefall;
using Freefall.Graphics;

namespace Freefall.UI
{
    /// <summary>
    /// Squid GUI renderer implementation for Freefall's DX12 bindless engine.
    /// Bridges Squid's draw calls to SpriteBatch + Font. This is what a game draws its UI with: textures and fonts
    /// come from its assets (a UI skin's atlas and Typeface, <see cref="IGameUIRenderer"/>). A name it was not given
    /// goes to <see cref="ResolveTexture"/> / <see cref="ResolveFont"/>, which the editor's renderer overrides with its
    /// own images and fonts; here they warn once and draw nothing (a texture: a white pixel).
    ///
    /// The game UI's scale (<see cref="Scale"/>, <see cref="GameUI.CurrentScale"/>): between <see cref="BeginGameUI"/> and
    /// <see cref="EndGameUI"/> every rect is in its units and goes to pixels edge by edge, and the game's fonts are always
    /// drawn rasterized at their size times the scale and measured in units, so layout gives text the room it takes.
    /// </summary>
    public class SquidRenderer : Squid.ISquidRenderer, IGameUIRenderer, IDisposable
    {
        public SpriteBatch SpriteBatch { get; private set; }

        private int _fontIndex;
        private int _textureIndex;

        private readonly Dictionary<int, Freefall.Graphics.Font> _fonts = new();
        private readonly Dictionary<string, int> _fontLookup = new();
        private readonly Dictionary<int, TextureInfo> _textures = new();
        private readonly Dictionary<string, int> _textureLookup = new();
        private readonly HashSet<string> _missingFonts = new();

        // Command list set during StartBatch for use in EndBatch
        private ID3D12GraphicsCommandList _commandList = null!;
        private int _screenWidth;
        private int _screenHeight;
        private bool _isBatching;

        // The game UI's scale, and between BeginGameUI and EndGameUI where its units go: pixel = origin + unit × scale,
        // clipped to the picture
        private float _scale = 1f;
        private bool _mapped;
        private int _originX, _originY, _clipRight, _clipBottom;

        // The game's fonts (RegisterFont) by id, so they can be rasterized again at their size times the scale, and
        // those rasterizations by id and pixel size
        private readonly Dictionary<int, (Freefall.Assets.Typeface Face, int PixelSize)> _gameFonts = new();
        private readonly Dictionary<(int Font, int Pixels), Freefall.Graphics.Font> _scaledFonts = new();

        /// <summary>
        /// Stores bindless index + dimensions for a loaded texture.
        /// </summary>
        private struct TextureInfo
        {
            public uint BindlessIndex;
            public int Width;
            public int Height;
            public bool Smooth;   // linear sampling: art drawn at another size than painted (game UI)
        }

        public SquidRenderer(GraphicsDevice device)
        {
            SpriteBatch = new SpriteBatch(device);
            Squid.Gui.AlwaysScissor = true;
        }

        /// <summary>
        /// Set the rendering context for the current frame. Call before Gui.Draw().
        /// </summary>
        public void SetContext(ID3D12GraphicsCommandList commandList, int screenWidth, int screenHeight)
        {
            _commandList = commandList;
            _screenWidth = screenWidth;
            _screenHeight = screenHeight;
        }

        public int GetTexture(string name)
        {
            if (_textureLookup.TryGetValue(name, out var id))
                return id;

            var texture = ResolveTexture(name);
            if (texture == null)
            {
                Debug.LogWarning("SquidRenderer", $"Texture not found: {name}");
                // Cache the miss with SpriteBatch's built-in white pixel as fallback
                return AddTexture(name, new TextureInfo { BindlessIndex = SpriteBatch.WhiteTextureIndex, Width = 1, Height = 1 });
            }

            var desc = texture.Native.Description;
            return AddTexture(name, new TextureInfo { BindlessIndex = texture.BindlessIndex, Width = (int)desc.Width, Height = (int)desc.Height });
        }

        /// <summary>A texture asked for by a name it was not given (InsertTexture), or null. The editor loads its images here.</summary>
        protected virtual Texture? ResolveTexture(string name) => null;

        private int AddTexture(string name, TextureInfo info)
        {
            if (_textureLookup.TryGetValue(name, out var index))
            {
                _textures[index] = info;
                return index;
            }
            _textureIndex++;
            _textureLookup.Add(name, _textureIndex);
            _textures.Add(_textureIndex, info);
            return _textureIndex;
        }

        /// <summary>
        /// Insert a pre-loaded texture by name (for programmatic texture injection).
        /// </summary>
        public void InsertTexture(string name, Texture texture)
        {
            var desc = texture.Native.Description;
            AddTexture(name, new TextureInfo { BindlessIndex = texture.BindlessIndex, Width = (int)desc.Width, Height = (int)desc.Height });
        }

        /// <summary>
        /// A texture of the game's UI skin: drawn smoothly, and known to Squid as <paramref name="scale"/>
        /// times its size, so texture rects in those units draw the art at that scale.
        /// </summary>
        public void InsertTexture(string name, Texture texture, float scale)
        {
            var desc = texture.Native.Description;
            AddTexture(name, new TextureInfo
            {
                BindlessIndex = texture.BindlessIndex,
                Width = Math.Max(1, (int)MathF.Round(desc.Width * scale)),
                Height = Math.Max(1, (int)MathF.Round(desc.Height * scale)),
                Smooth = true,
            });
        }

        /// <summary>
        /// Insert a texture by bindless index and dimensions (for RenderTarget injection).
        /// </summary>
        public void InsertTexture(string name, uint bindlessIndex, int width, int height)
        {
            AddTexture(name, new TextureInfo { BindlessIndex = bindlessIndex, Width = width, Height = height });
        }

        /// <summary>
        /// Update an existing texture entry's bindless index and dimensions.
        /// Used when a RenderTarget is resized.
        /// </summary>
        public void UpdateTexture(string name, uint bindlessIndex, int width, int height)
        {
            if (!_textureLookup.TryGetValue(name, out var id))
                return;

            _textures[id] = new TextureInfo { BindlessIndex = bindlessIndex, Width = width, Height = height };
        }

        private readonly Dictionary<string, (Freefall.Assets.Typeface Face, int PixelSize)> _typefaceFonts = new();

        /// <summary>
        /// A font of the game's UI skin: rasterized from the typeface's bytes on first use. A name
        /// already built stays as it is (the name carries face and size).
        /// </summary>
        public void RegisterFont(string name, Freefall.Assets.Typeface face, int pixelSize)
        {
            if (face?.Data == null) return;
            _typefaceFonts[name] = (face, pixelSize);
        }

        public int GetFont(string name)
        {
            if (string.IsNullOrEmpty(name)) return -1;
            if (_fontLookup.TryGetValue(name, out var fontId))
                return fontId;

            if (_typefaceFonts.TryGetValue(name, out var typeface))
            {
                try
                {
                    int id = AddFont(name, RuntimeFont.Build(typeface.Face.Data, typeface.PixelSize, 0));
                    _gameFonts[id] = typeface;
                    return id;
                }
                catch (Exception e)
                {
                    Debug.LogWarning("SquidRenderer", $"Typeface {typeface.Face.Name} could not be read: {e.Message}");
                    _typefaceFonts.Remove(name);
                    return -1;
                }
            }

            var font = ResolveFont(name);
            if (font != null)
                return AddFont(name, font);

            if (_missingFonts.Add(name))
                Debug.LogWarning("SquidRenderer", $"No font '{name}': a game's text comes from its UI skin's Font");
            return -1;
        }

        /// <summary>A font asked for by a name no Typeface was registered under, or null. The editor builds its own fonts here.</summary>
        protected virtual Freefall.Graphics.Font? ResolveFont(string name) => null;

        /// <summary>Whether a font of this name has been built already.</summary>
        protected bool HasFont(string name) => _fontLookup.ContainsKey(name);

        private int AddFont(string name, Freefall.Graphics.Font font)
        {
            _fontIndex++;
            _fontLookup.Add(name, _fontIndex);
            _fonts.Add(_fontIndex, font);
            return _fontIndex;
        }

        public Squid.Point GetTextSize(string text, int font)
        {
            if (string.IsNullOrEmpty(text))
                return new Squid.Point();

            var f = FontToDraw(font);
            if (f == null)
                return new Squid.Point();

            var size = f.GetTextSize(text);
            if (_scale == 1f || !_gameFonts.ContainsKey(font))
                return new Squid.Point(size.X, size.Y);

            // A game font in the game UI's units: what the font it is drawn with covers, rounded up so layout never
            // gives a text less room than it takes
            return new Squid.Point((int)MathF.Ceiling(size.X / _scale - 0.001f), (int)MathF.Ceiling(size.Y / _scale - 0.001f));
        }

        /// <summary>
        /// The font text in <paramref name="font"/> is drawn with: a game font at its size times the game UI's scale
        /// (rasterized on first use), any other as it is. Null for an unknown id.
        /// </summary>
        private Freefall.Graphics.Font? FontToDraw(int font)
        {
            if (!_fonts.TryGetValue(font, out var f)) return null;
            if (_scale == 1f || !_gameFonts.TryGetValue(font, out var source)) return f;

            int pixels = Math.Max(4, (int)MathF.Floor(source.PixelSize * _scale + 0.5f));
            if (pixels == source.PixelSize) return f;
            if (_scaledFonts.TryGetValue((font, pixels), out var scaled)) return scaled;

            try
            {
                scaled = RuntimeFont.Build(source.Face.Data, pixels, 0);
            }
            catch (Exception e)
            {
                // Drawn at its own size from now on (text then runs short of the room it was given, but shows)
                Debug.LogWarning("SquidRenderer", $"Typeface {source.Face.Name} could not be read at {pixels} px: {e.Message}");
                _gameFonts.Remove(font);
                return f;
            }
            _scaledFonts[(font, pixels)] = scaled;
            return scaled;
        }

        /// <inheritdoc/>
        public float Scale
        {
            get => _scale;
            set => _scale = float.IsFinite(value) ? Math.Clamp(value, 0.25f, 8f) : 1f;
        }

        /// <inheritdoc/>
        public void BeginGameUI(Squid.Point origin, Squid.Point size)
        {
            _mapped = true;
            _originX = origin.x;
            _originY = origin.y;
            _clipRight = origin.x + size.x;
            _clipBottom = origin.y + size.y;
        }

        /// <inheritdoc/>
        public void EndGameUI() => _mapped = false;

        // A unit coordinate of the game UI to pixels, half up (round-to-even would make a run of equal steps uneven)
        private int MapX(int x) => _originX + ToPixels(x);
        private int MapY(int y) => _originY + ToPixels(y);

        private int ToPixels(int units) => (int)Math.Clamp(MathF.Floor(units * _scale + 0.5f), -1e9f, 1e9f);

        /// <summary>
        /// A rect of the game UI to pixels. Each edge is rounded on its own, so rects that meet in units meet in pixels
        /// too. With <paramref name="keepThin"/> a thin side (a border, an underline: under 4 units) keeps one thickness
        /// wherever it lies; by its edges alone a 1-unit line would be 1 or 2 pixels by its place at 150 %.
        /// </summary>
        private void Map(ref int x, ref int y, ref int w, ref int h, bool keepThin)
        {
            int x0 = MapX(x), y0 = MapY(y);
            int x1 = MapX(x + w), y1 = MapY(y + h);
            if (keepThin && w > 0 && w < 4) x1 = x0 + Math.Max(1, ToPixels(w));
            if (keepThin && h > 0 && h < 4) y1 = y0 + Math.Max(1, ToPixels(h));
            x = x0; y = y0; w = x1 - x0; h = y1 - y0;
        }

        public Squid.Point GetTextureSize(int texture)
        {
            if (!_textures.TryGetValue(texture, out var info))
                return new Squid.Point();

            return new Squid.Point(info.Width, info.Height);
        }

        public void Scissor(int x, int y, int w, int h)
        {
            if (_mapped)
            {
                // Edges as the rects drawn inside it round theirs, and never past the picture
                int x0 = Math.Max(MapX(x), _originX), y0 = Math.Max(MapY(y), _originY);
                int x1 = Math.Min(MapX(x + w), _clipRight), y1 = Math.Min(MapY(y + h), _clipBottom);
                SpriteBatch.Scissor = new RectI(x0, y0, Math.Max(0, x1 - x0), Math.Max(0, y1 - y0));
                return;
            }

            // RectI ctor is (x, y, width, height); Right/Bottom are computed as X+Width, Y+Height
            SpriteBatch.Scissor = new RectI(x, y, w, h);
        }

        public void DrawBox(int x, int y, int w, int h, int color)
        {
            if (_mapped) Map(ref x, ref y, ref w, ref h, keepThin: true);
            SpriteBatch.Draw(x, y, w, h, new RectF(0, 0, 1, 1), new Color4(color),
                SpriteBatch.WhiteTextureIndex, 1, 1);
        }

        public void DrawText(string text, int x, int y, int font, int color)
        {
            var f = FontToDraw(font);
            if (f == null) return;
            if (_mapped)
            {
                x = MapX(x);
                y = MapY(y);
            }
            f.DrawString(SpriteBatch, text, x, y, color);
        }

        public void DrawTexture(int texture, int x, int y, int w, int h, Squid.Rectangle rect, int color)
        {
            if (_textures.TryGetValue(texture, out var info))
            {
                // Art drawn at another size than its texels is sampled smoothly (nearest would drop or double rows)
                bool smooth = info.Smooth;
                if (_mapped)
                {
                    Map(ref x, ref y, ref w, ref h, keepThin: false);
                    smooth |= _scale != 1f;
                }
                SpriteBatch.Draw(x, y, w, h,
                    new RectF(rect.Left, rect.Top, rect.Width, rect.Height),
                    new Color4(color),
                    info.BindlessIndex, info.Width, info.Height, smooth);
            }
        }

        public void StartBatch()
        {
            if (_isBatching) return;
            SpriteBatch.Begin();
            _isBatching = true;
        }

        public void EndBatch(bool final)
        {
            if (!final) return;

            SpriteBatch.End(_commandList, _screenWidth, _screenHeight);
            _isBatching = false;
        }

        public virtual void Dispose()
        {
            SpriteBatch?.Dispose();
            foreach (var f in _fonts.Values)
                f.Dispose();
            foreach (var f in _scaledFonts.Values)
                f.Dispose();
        }
    }
}
