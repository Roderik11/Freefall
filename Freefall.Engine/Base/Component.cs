using System;
using System.ComponentModel;
using Freefall.Components;
using Freefall.Reflection;

namespace Freefall.Base
{
    public abstract class Component : IInstanceId, IUniqueId
    {
        private bool _awake;
        private bool _early;

        public int Id { get; } = IDGenerator.GetId();

        public ulong UID { get; set; } = IDGenerator.GetUID();

        [Browsable(false)]
        public Entity? Entity { get; internal set; }

        [Browsable(false)]
        public Transform? Transform => Entity?.Transform;

        [DefaultValue(true)]
        [Browsable(false)]
        public bool Enabled
        {
            get => _enabled;
            set
            {
                if (_enabled == value) return;
                _enabled = value;
                try { OnEnabledChanged(); }
                catch (Exception e) { CallbackErrors.Report(this, nameof(OnEnabledChanged), e); }
            }
        }
        private bool _enabled = true;

        /// <summary>
        /// Called when Enabled changes. Components with GPU-resident draws use it to add or remove
        /// them, since nothing polls Enabled per frame for those.
        /// </summary>
        protected virtual void OnEnabledChanged() { }

        /// <summary>
        /// Set by Entity.Destroy / RemoveComponent just before Destroy() is called. A component that
        /// is destroyed in the frame it was added is still in its cache's wake-up list; it must not
        /// get Early()/Awake() after Destroy(), or it would set itself up again (subscribe to events,
        /// register GPU-resident draws) with nothing left to tear it down.
        /// </summary>
        [Browsable(false)]
        public bool IsDestroyed { get; internal set; }

        /// <summary>ComponentCache&lt;T&gt;.Added was raised for this component and Removed is still owed.</summary>
        internal bool Announced;

        /// <summary>
        /// Its Awake has run. A component made in play (a prefab's copy, AddComponent) wakes at the next wake-up step, not
        /// when it is made: what game code sets on it before then is set again by its Awake (a Health's full health).
        /// </summary>
        [Browsable(false)]
        public bool IsAwake => _awake;

        internal void WakeUp()
        {
            if (_awake || IsDestroyed) return;
            _awake = true;
            try { Awake(); }
            catch (Exception e) { CallbackErrors.Report(this, nameof(Awake), e); }
        }

        /// <summary>A script reload kept this component ([KeepOnReload]): it is set up already, so no Early() or Awake().</summary>
        internal void MarkAwake()
        {
            _early = true;
            _awake = true;
        }

        internal void EarlyBird()
        {
            if (_early || IsDestroyed) return;
            _early = true;
            try { Early(); }
            catch (Exception e) { CallbackErrors.Report(this, nameof(Early), e); }
        }

        /// <summary>OnAttached, what it throws reported (<see cref="CallbackErrors"/>).</summary>
        internal void Attached()
        {
            try { OnAttached(); }
            catch (Exception e) { CallbackErrors.Report(this, nameof(OnAttached), e); }
        }

        /// <summary>Destroy, what it throws reported (<see cref="CallbackErrors"/>): the entity's other components still go.</summary>
        internal void Destroyed()
        {
            try { Destroy(); }
            catch (Exception e) { CallbackErrors.Report(this, nameof(Destroy), e); }
        }

        /// <summary>
        /// Called when the component is added to an entity, including when an already-awake
        /// component is moved to another entity (prefab hydration). Awake() only runs once, so
        /// anything tied to the entity or its Transform must be redone here.
        /// </summary>
        protected internal virtual void OnAttached() { }

        protected virtual void Early() { }

        protected virtual void Awake() { }

        public virtual void Destroy() { }

        public virtual void OnMemberChanged() { }
    }
}
