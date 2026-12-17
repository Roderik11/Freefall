using System;
using System.Collections.Generic;
using System.Numerics;
using System.Threading;
using Freefall.Base;
using Freefall.Graphics;
using Vortice.Mathematics;

namespace Freefall.Components
{
    /// <summary>
    /// Base for renderers whose draws are GPU-resident: there is no per-frame Draw(). The renderer
    /// registers its instance records once (CommandBuffer.AddPersistent) and replaces them only when
    /// something they depend on changes. Culling and LOD selection happen on the GPU.
    ///
    /// Subclasses call Invalidate() from the setters of everything their draws depend on, and
    /// implement AddDraws. Lifecycle, enable/disable, moving between entities, bounds and the
    /// reaction to shared mesh/material changes are handled here.
    ///
    /// See .agent/knowledge/rendering_engine/implementation/gpu_resident_draws.md.
    /// </summary>
    public abstract class PersistentRenderer : Component, IPersistentDrawSource
    {
        [NonSerialized]
        public BoundingSphere BoundingSphere;

        /// <summary>
        /// This object's values for the per-object data its effects declare (their struct Instance, "//=" members):
        /// only the ones set here; every other member keeps the effect's default. Saved with the entity, shown in
        /// the inspector under "Instance". Change them with <see cref="SetInstance(string, Vector4)"/> (cheap
        /// enough for every frame: it rewrites this object's bytes of the instance data buffer and registers
        /// nothing again); assigning the list rewrites them all.
        /// </summary>
        [System.ComponentModel.Browsable(false)]
        public List<InstanceValue> Instance
        {
            get => _instance ??= new List<InstanceValue>();
            set
            {
                // An empty one is none: loading a prefab gives every renderer an empty list
                _instance = value is { Count: > 0 } ? value : null;
                foreach (var (effect, slot) in InstanceSlots)
                    WriteInstanceSlot(effect, slot);
            }
        }

        // Made on first use, like the slots below: most renderers set no value and draw with no effect that declares a
        // struct Instance, and the three containers were ~130 B of every static mesh entity (ram.md)
        private List<InstanceValue>? _instance;

        // A slot of the instance data buffer per effect this renderer draws with (by Effect.Key: Effect objects of
        // one key share their layout; a project effect named like an engine one is another effect), and the ones
        // the current draws use
        private List<(Effect effect, int slot)>? _instanceSlots;
        private HashSet<string>? _instanceSlotsUsed;
        private static readonly List<(Effect effect, int slot)> NoSlots = new(0);   // read only

        private List<(Effect effect, int slot)> InstanceSlots => _instanceSlots ?? NoSlots;

        // A slot someone else owns and writes (a world cells record's: WorldCells.Place with an instance slot), drawn with
        // for the effects that take instance values in place of slots of this renderer's own; 0 = none
        private int _sharedInstanceSlot;

        /// <summary>The slot this renderer draws with that someone else owns and writes (<see cref="ShareInstanceSlot"/>); 0 = none.</summary>
        public int SharedInstanceSlot => _sharedInstanceSlot;

        /// <summary>
        /// Draw with <paramref name="slot"/> for every effect with instance values, in place of slots of its own: the
        /// copy of a world cells record whose instance values its owner keeps and writes (a lit window), so the copy near a
        /// viewer and the record's instances further out show the same. This renderer neither writes nor frees it. 0 = its
        /// own slots again.
        /// </summary>
        internal void ShareInstanceSlot(int slot)
        {
            if (_sharedInstanceSlot == slot) return;
            _sharedInstanceSlot = slot;
            Invalidate();
        }

        /// <summary>The mesh the draws are built from (null = nothing to draw).</summary>
        protected abstract Mesh? RenderMesh { get; }

        /// <summary>
        /// Add this renderer's draws to <paramref name="group"/> with CommandBuffer.AddPersistent.
        /// Called on the main thread with a non-null mesh and a valid transform slot.
        /// </summary>
        protected abstract void AddDraws(DrawGroup group, Mesh mesh, int transformSlot);

        /// <summary>The persistent draws currently registered (null = none).</summary>
        protected DrawGroup? Draws => _registered ? _drawGroup : null;

        /// <summary>
        /// Where the GPU keeps what last frame's culling made of this renderer, for a compute pass that works for it
        /// (ClothSystem): the camera's visibility flags and the sun's cascade masks of the batch its first opaque draw
        /// sits in (InstanceBatch.RecentVerdicts), and its instance there. All 0 when not known: not registered yet, its
        /// batch not culled last tick, or its record newer than that culling.
        /// </summary>
        internal void RecentVerdicts(out uint seenSrv, out uint castsSrv, out uint instance)
        {
            seenSrv = castsSrv = instance = 0;
            var handles = Draws?.Handles;
            if (handles == null) return;
            for (int i = 0; i < handles.Count; i++)
            {
                var handle = handles[i];
                if (handle.Index < 0 || handle.Batch == null) continue;
                if (!handle.Batch.RecentVerdicts(out uint seen, out uint casts, out int count) || handle.Index >= count) continue;
                seenSrv = seen;
                castsSrv = casts;
                instance = (uint)handle.Index;
                return;
            }
        }

        // Kept from one registration to the next (a refresh, a park and back): its removal and the next adds are queued in
        // that order and applied in it (CommandBuffer.FlushPersistent), so reusing it allocates nothing
        private DrawGroup? _drawGroup;
        private bool _registered;
        private bool _parked;
        private bool _live;                   // between Awake and Destroy: only then may draws be registered
        private int _refreshQueued;           // 1 while a RefreshDraws is pending (Interlocked)
        private Transform? _trackedTransform; // the transform UpdateBounds is subscribed to

        // Live renderers, for the rare pushes from shared assets below
        private static readonly HashSet<PersistentRenderer> _liveRenderers = new();
        private static readonly Lock _liveLock = new();

        static PersistentRenderer()
        {
            // Nothing polls the mesh or material per frame, so shared assets push their changes.
            // Both are rare (hot reload, effect swap in the editor), so a sweep over all renderers is fine.
            Mesh.DrawPartsChanged += mesh =>
            {
                lock (_liveLock)
                    foreach (var renderer in _liveRenderers)
                        if (renderer.RenderMesh == mesh) renderer.Invalidate();
            };

            Material.EffectChanged += material =>
            {
                lock (_liveLock)
                    foreach (var renderer in _liveRenderers)
                        renderer.Invalidate();
            };
        }

        protected override void Awake()
        {
            _live = true;
            lock (_liveLock) _liveRenderers.Add(this);
            TrackTransform(Transform);
            UpdateBounds();
            Invalidate();
        }

        // An awake renderer moved to another entity (prefab hydration): its draws reference the old
        // entity's transform slot, so follow the new transform and register again.
        protected internal override void OnAttached()
        {
            if (!_live) return;
            TrackTransform(Transform);
            Invalidate();
        }

        public override void Destroy()
        {
            _live = false;
            lock (_liveLock) _liveRenderers.Remove(this);
            TrackTransform(null);
            Unregister();
            foreach (var (_, slot) in InstanceSlots) InstanceData.Release(slot);
            _instanceSlots?.Clear();
        }

        // ── Per-object data (struct Instance of the effects) ──

        /// <summary>
        /// Sets one of this object's instance values (a member of its effects' struct Instance, by name) and writes
        /// it where its draws read it. Every frame is fine: nothing is registered again. A float uses X, a float2
        /// XY, a float3 or colour XYZ.
        /// </summary>
        public void SetInstance(string name, Vector4 value)
        {
            _instance ??= new List<InstanceValue>();
            int index = IndexOf(_instance, name);
            if (index >= 0) _instance[index].Value = value;
            else _instance.Add(new InstanceValue { Name = name, Value = value });

            foreach (var (effect, slot) in InstanceSlots)
            {
                var member = Member(effect.InstanceParams, name);
                if (member != null) InstanceData.Write(slot, member, value);
            }
        }

        /// <summary>
        /// Writes an instance value where the draws read it without keeping it as the object's own: not saved, but kept
        /// for the running game and written again into every slot made later (a refresh of the draws), until
        /// <see cref="ForgetInstance"/>. For what only the running game knows: a bindless index (ClothSystem's pool)
        /// saved with a scene would name some other resource after the next load. Write it when it changes.
        /// </summary>
        internal void WriteInstance(string name, Vector4 value)
        {
            _runtimeInstance ??= new List<InstanceValue>();
            int index = IndexOf(_runtimeInstance, name);
            if (index >= 0) _runtimeInstance[index].Value = value;
            else _runtimeInstance.Add(new InstanceValue { Name = name, Value = value });

            foreach (var (effect, slot) in InstanceSlots)
            {
                var member = Member(effect.InstanceParams, name);
                if (member != null) InstanceData.Write(slot, member, value);
            }
        }

        /// <summary>Drops a value written by <see cref="WriteInstance"/>: the object's own or the effect's default again.</summary>
        internal void ForgetInstance(string name)
        {
            if (_runtimeInstance == null) return;
            int index = IndexOf(_runtimeInstance, name);
            if (index < 0) return;
            _runtimeInstance.RemoveAt(index);
            foreach (var (effect, slot) in InstanceSlots) WriteInstanceSlot(effect, slot);
        }

        // Values the running game wrote (WriteInstance): never saved
        private List<InstanceValue>? _runtimeInstance;

        private static int IndexOf(List<InstanceValue> values, string name)
        {
            for (int i = 0; i < values.Count; i++)
                if (values[i].Name == name) return i;
            return -1;
        }

        // The member of an effect's struct Instance by name: a loop, where List.Find with a lambda made a closure on every
        // call (every SetInstance: a ship's sails easing their belly and flutter made 1.8 KB a frame, 2026-11-27)
        private static MaterialParamDesc? Member(List<MaterialParamDesc> members, string name)
        {
            for (int i = 0; i < members.Count; i++)
                if (members[i].Name == name) return members[i];
            return null;
        }

        public void SetInstance(string name, float value) => SetInstance(name, new Vector4(value, 0f, 0f, 0f));
        public void SetInstance(string name, Vector2 value) => SetInstance(name, new Vector4(value, 0f, 0f));
        public void SetInstance(string name, Vector3 value) => SetInstance(name, new Vector4(value, 0f));
        public void SetInstance(string name, Color3 value) => SetInstance(name, new Vector4(value.R, value.G, value.B, 0f));

        /// <summary>
        /// This object's value of an instance member: its own if set, else the default of the first of its
        /// effects that declares one. False if none of them does.
        /// </summary>
        public bool TryGetInstance(string name, out Vector4 value)
        {
            int index = _instance == null ? -1 : IndexOf(_instance, name);
            if (index >= 0) { value = _instance![index].Value; return true; }
            foreach (var (effect, _) in InstanceSlots)
            {
                var member = Member(effect.InstanceParams, name);
                if (member != null) { value = InstanceData.DefaultOf(member); return true; }
            }
            value = default;
            return false;
        }

        /// <summary>Drops this object's own value of a member: the effect's default applies again.</summary>
        public void ResetInstance(string name)
        {
            if (_instance == null || _instance.RemoveAll(v => v.Name == name) == 0) return;
            foreach (var (effect, slot) in InstanceSlots) WriteInstanceSlot(effect, slot);
        }

        /// <summary>
        /// The effects whose instance data this renderer's current draws use (for the inspector), each once.
        /// A method, not a property: reflection (entity_get, the serializer) lists public properties.
        /// </summary>
        public List<Effect> GetInstanceEffects()
        {
            var effects = new List<Effect>(InstanceSlots.Count);
            foreach (var (effect, _) in InstanceSlots) effects.Add(effect);
            return effects;
        }

        /// <summary>
        /// The instance slot for a draw with <paramref name="material"/>, for CommandBuffer.AddPersistent: this
        /// renderer's own for the material's effect (made and filled the first time), 0 if the effect declares no
        /// struct Instance. Call from AddDraws.
        /// </summary>
        protected int InstanceSlotFor(Material material)
        {
            var effect = material?.Effect;
            if (effect == null || effect.InstanceParams.Count == 0) return 0;
            if (_sharedInstanceSlot > 0) return _sharedInstanceSlot;   // its owner's; slots of its own stay unused (freed below)

            (_instanceSlotsUsed ??= new HashSet<string>()).Add(effect.Key);
            foreach (var (known, slot) in InstanceSlots)
                if (known.Key == effect.Key) return slot;

            int made = InstanceData.Allocate();
            (_instanceSlots ??= new List<(Effect effect, int slot)>()).Add((effect, made));
            WriteInstanceSlot(effect, made);
            return made;
        }

        // Defaults first, then this object's own values, then the running game's, in the effect's layout
        private void WriteInstanceSlot(Effect effect, int slot)
        {
            InstanceData.WriteDefaults(slot, effect.InstanceParams);
            if (_instance != null)
            {
                foreach (var own in _instance)
                {
                    var member = Member(effect.InstanceParams, own.Name);
                    if (member != null) InstanceData.Write(slot, member, own.Value);
                }
            }
            if (_runtimeInstance == null) return;
            foreach (var runtime in _runtimeInstance)
            {
                var member = Member(effect.InstanceParams, runtime.Name);
                if (member != null) InstanceData.Write(slot, member, runtime.Value);
            }
        }

        protected override void OnEnabledChanged() => Invalidate();

        /// <summary>
        /// Called by the inspector and the editor's set-property commands after any member edit,
        /// including in-place edits of a material list. Code that changes a list's contents on a
        /// live renderer must call it too: there is no per-frame check that would notice.
        /// </summary>
        public override void OnMemberChanged() => Invalidate();

        // Its own bounds only: safe on a worker. The first renderer on a transform takes its slot (Transform.BoundsRenderer),
        // a field instead of a delegate of 64 B per renderer; another one on the same transform subscribes to the event
        private void TrackTransform(Transform? transform)
        {
            if (_trackedTransform == transform) return;
            if (_trackedTransform != null)
            {
                if (_trackedTransform.BoundsRenderer == this) _trackedTransform.BoundsRenderer = null;
                else _trackedTransform.OnChangedInPlace -= UpdateBounds;
            }
            _trackedTransform = transform;
            if (_trackedTransform != null)
            {
                if (_trackedTransform.BoundsRenderer == null) _trackedTransform.BoundsRenderer = this;
                else _trackedTransform.OnChangedInPlace += UpdateBounds;
            }
        }

        /// <summary>
        /// The world bounding sphere of the mesh's box. Runs on every transform change of this renderer or
        /// any parent (a character moving re-runs it for each body part and held item), so it must not
        /// allocate: Vortice's BoundingSphere.CreateFromPoints copies the points into a new array (120 B per
        /// call, ~77 KB per frame with Eldermoor's townsfolk in play mode). The transformed box is centrally
        /// symmetric, so the smallest sphere around its corners is centred on the box centre and reaches
        /// the farthest corner.
        /// </summary>
        internal void UpdateBounds()
        {
            var mesh = RenderMesh;
            if (mesh == null || Transform == null) return;

            var world = mesh.RootRotation * Transform.WorldMatrix;
            var box = mesh.BoundingBox;
            var center = Vector3.Transform((box.Min + box.Max) * 0.5f, world);

            float radiusSquared = 0f;
            for (int i = 0; i < 8; i++)
            {
                var corner = new Vector3((i & 1) != 0 ? box.Max.X : box.Min.X,
                                         (i & 2) != 0 ? box.Max.Y : box.Min.Y,
                                         (i & 4) != 0 ? box.Max.Z : box.Min.Z);
                radiusSquared = MathF.Max(radiusSquared, Vector3.DistanceSquared(Vector3.Transform(corner, world), center));
            }

            BoundingSphere = new BoundingSphere(center, MathF.Sqrt(radiusSquared));
            if (Loose) World.LooseTrees.Moved();
        }

        /// <summary>Outside the world cells with a tree of the far forest of its own (World.LooseTrees): it says when
        /// it moves.</summary>
        internal bool Loose;

        /// <summary>
        /// Its draws keep their whole LOD chain, whoever holds an impostor of its mesh: a world cells' copy of a kind
        /// without an impostor, which has no tree of the far forest to hand over to. Otherwise a MeshRenderer's draws
        /// stop where its mesh's impostor takes over (DrawBucket.ImpostorCutBit, Mesh.ImpostorTerm): a copy's records
        /// have trees of the far forest, and anything else gets one of its own (World.LooseTrees).
        /// </summary>
        internal bool NoImpostorCut
        {
            get => _noImpostorCut;
            set
            {
                if (_noImpostorCut == value) return;
                _noImpostorCut = value;
                Invalidate();
            }
        }
        private bool _noImpostorCut;

        /// <summary>Its draws were registered (true) or taken back (false). Main thread.</summary>
        protected virtual void DrawsChanged(bool drawn) { }

        [System.ComponentModel.Description("Whether it darkens the sky's light under it and shelters from rain and snow " +
                                           "(the sky captures and the shelter map). Those are drawn once and kept while " +
                                           "the camera stays put, so something that moves leaves its darkness where it " +
                                           "was: off for what moves (a ship's hull, rig and sails). Its sun shadows are " +
                                           "not affected; what lies inside it gets the open sky. Under a WeatherFrame its " +
                                           "shelter from rain and snow comes from a cover map of its own, drawn as it goes " +
                                           "out of them. Characters (the skinned effect) are never in them.")]
        public bool InSkyCaptures
        {
            get => _inSkyCaptures;
            set
            {
                if (_inSkyCaptures == value) return;
                _inSkyCaptures = value;
                Invalidate();
                // A WeatherFrame over it draws its own cover map once all of it is out (WeatherFrames)
                if (Transform != null) WeatherFrames.SkyCapturesChanged(Transform.TransformSlot);
            }
        }
        private bool _inSkyCaptures = true;

        /// <summary>
        /// Hangs on a body (a shield, a sword: BodyWeather): out of the sky captures and the cover map, which are kept while
        /// the camera stays in its cell, so it would shelter itself and leave its shape where it was. Runtime only, never saved.
        /// </summary>
        internal bool Carried
        {
            get => _carried;
            set
            {
                if (_carried == value) return;
                _carried = value;
                Invalidate();
            }
        }
        private bool _carried;

        // Drawn by something else for the time being (Cloth's skinned twin of a mesh): no draws of its own. Not saved
        private bool _drawnElsewhere;

        /// <summary>
        /// Something else draws this object for now (Cloth draws a static mesh as a skinned twin it can move): it
        /// registers no draws of its own. Runtime only, never saved; whoever sets it clears it.
        /// </summary>
        internal bool DrawnElsewhere
        {
            get => _drawnElsewhere;
            set
            {
                if (_drawnElsewhere == value) return;
                _drawnElsewhere = value;
                Invalidate();
            }
        }

        /// <summary>
        /// Kept aside for reuse, not drawn (a world cells copy parked while its cell is away, WorldCells): no draws, its
        /// own <see cref="Component.Enabled"/> untouched. Runtime only, never saved.
        /// </summary>
        internal bool Parked
        {
            get => _parked;
            set
            {
                if (_parked == value) return;
                _parked = value;
                Invalidate();
            }
        }

        /// <summary>
        /// Queue a RefreshDraws before the next frame is rendered. Thread-safe and cheap to call
        /// repeatedly: only the first call until the refresh runs queues anything.
        /// </summary>
        public void Invalidate()
        {
            // A dedicated server draws nothing: there a renderer is its mesh and bounds (colliders, PCG and hull shapes read
            // them) and never registers draws. CommandBuffer's queue of renderers to refresh is drained only by a view's
            // render, so on a server it kept every renderer that ever woke (the world cells' near copies come and go)
            if (!Engine.IsClient) return;
            if (Interlocked.Exchange(ref _refreshQueued, 1) == 0)
                CommandBuffer.Invalidate(this);
        }

        /// <summary>
        /// Subscribe to a MaterialBlock's changes (and unsubscribe from the previous one), then invalidate.
        /// For the Params setter of a subclass: the block's values are copied into the draws at registration.
        /// </summary>
        protected void SetParams(ref MaterialBlock? field, MaterialBlock? value)
        {
            if (field == value) return;
            if (field != null) field.Changed -= Invalidate;
            field = value;
            if (field != null) field.Changed += Invalidate;
            Invalidate();
        }

        /// <summary>
        /// Replace the registered draws with ones matching the current state. Main thread,
        /// called by CommandBuffer.RefreshDrawSources.
        /// </summary>
        void IPersistentDrawSource.RefreshDraws()
        {
            Volatile.Write(ref _refreshQueued, 0);

            Unregister();

            var mesh = RenderMesh;
            if (!_live || !Enabled || _drawnElsewhere || _parked || mesh == null || Transform == null) return;

            int slot = Transform.TransformSlot;
            if (slot < 0)
            {
                // TransformBuffer not ready yet: try again next frame
                Invalidate();
                return;
            }

            UpdateBounds();

            var group = _drawGroup ??= new DrawGroup(mesh.DrawPartIndices.Length);
            _instanceSlotsUsed?.Clear();
            AddDraws(group, mesh, slot);
            _registered = true;
            DrawsChanged(true);

            // Slots of effects the draws no longer use go back; the ones in use are rewritten (an effect's layout
            // may have changed: a recompile invalidates every renderer through Material.EffectChanged)
            if (_instanceSlots == null) return;
            for (int i = _instanceSlots.Count - 1; i >= 0; i--)
            {
                var (effect, instanceSlot) = _instanceSlots[i];
                if (_instanceSlotsUsed != null && _instanceSlotsUsed.Contains(effect.Key))
                    WriteInstanceSlot(effect, instanceSlot);
                else
                {
                    InstanceData.Release(instanceSlot);
                    _instanceSlots.RemoveAt(i);
                }
            }
        }

        private void Unregister()
        {
            if (!_registered || _drawGroup == null) return;
            CommandBuffer.RemovePersistent(_drawGroup);
            _registered = false;
            DrawsChanged(false);
        }
    }

    /// <summary>
    /// One of a renderer's own values for its effects' struct Instance (PersistentRenderer.Instance): the member's
    /// name and up to four floats (a float uses X, a float2 XY, a float3 or colour XYZ).
    /// </summary>
    [Serializable]
    public sealed class InstanceValue   // sealed: plain data the asset-stub walk skips (EntitySerializer.PlainData)
    {
        public string Name = "";
        public Vector4 Value;
    }
}
