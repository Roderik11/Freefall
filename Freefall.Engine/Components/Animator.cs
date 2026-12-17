using System;
using System.Collections.Generic;
using System.Numerics;
using Freefall.Animation;
using Freefall.Base;
using Freefall.Graphics;

namespace Freefall.Components
{
    public delegate void PostHierarchyHandler(Bone[] skeleton, Matrix4x4[] bones);

    /// <summary>
    /// Controls animation playback for skinned meshes using an animation state machine.
    /// Owns per-Skeleton bone buffers (StreamingBuffer) that are shared across all
    /// SkinnedMeshRenderers on this entity and under it. Each unique Skeleton gets posed once
    /// per pose.
    ///
    /// Updated by <see cref="AnimatorSystem"/>: the state machine every frame while the character
    /// is drawn and by turns when it is not (root motion and events come all at once with the
    /// next step), the pose as often as the character is seen (<see cref="PoseEvery"/>). A
    /// disabled Animator does neither and keeps its pose.
    /// </summary>
    [Icon("icon_animator.png")]
    [MovesItself]
    public class Animator : Component, ISceneGizmo
    {
        /// <summary>The animation state machine (shared definition).</summary>
        public Animation.Animation Animation;

        /// <summary>Per-instance mutable state (time, weights, parameters).</summary>
        public readonly AnimationPlayback Playback = new();

        /// <summary>
        /// How fast this character plays all its clips, and so how fast its root motion carries it
        /// (1 = as made). For a script that paces one character against others: one of a pair
        /// keeping step with the other.
        /// </summary>
        public float Speed = 1f;

        /// <summary>
        /// Characters on the same clips do not move as one: each plays them up to this fraction
        /// faster or slower than <see cref="Speed"/> (0.05: ±5 %), and starts the loop it begins
        /// in at a point of its own, both drawn from its entity (the same every run). 0: all alike,
        /// from the loop's start. Without it, NPCs that came into being or set off on the same
        /// frame walked and idled in step, a group like clones of each other.
        /// </summary>
        public float Variation;

        // Its own share of Variation (-1..1) and the point of the loop it began in, from its entity; whether that is set
        private float _paceShare;
        private bool _scattered;

        /// <summary>What every clip's time goes by: <see cref="Speed"/> with this character's own share of <see cref="Variation"/>.</summary>
        internal float PlaySpeed => Speed * (1f + Variation * _paceShare);

        // 0..1 from the entity's id and a salt, the same every run
        private float Share(ulong salt)
        {
            ulong x = ((Entity?.UID ?? 0) ^ salt) * 0x9E3779B97F4A7C15UL;
            x ^= x >> 31;
            x *= 0xBF58476D1CE4E5B9UL;
            x ^= x >> 29;
            return (x >> 40) / (float)(1UL << 24);
        }

        private Skeleton _retargetSource;

        /// <summary>
        /// The source skeleton that the animation clips were made for.
        /// Set this when the clips come from a different character than the mesh.
        /// </summary>
        public Skeleton RetargetSource
        {
            get => _retargetSource;
            set
            {
                _retargetSource = value;
                _retargetInitialized = false;
            }
        }

        private FingerRetargeting _fingers = FingerRetargeting.KeepShape;

        /// <summary>
        /// How the fingers follow the clips of a <see cref="RetargetSource"/> rig: keeping the
        /// character's own hand shape and bending from there, or pointing where the source's
        /// fingers point. See <see cref="FingerRetargeting"/>.
        /// </summary>
        public FingerRetargeting Fingers
        {
            get => _fingers;
            set
            {
                if (_fingers == value) return;
                _fingers = value;
                _retargetInitialized = false;
            }
        }

        /// <summary>
        /// How much the fingers of a retargeted character follow the clips: 1 = in full, 0 = the
        /// hands stay as the character is bound, which on most rigs is a relaxed open hand.
        /// Clips made for a hand that grips look clenched on a hand that holds nothing.
        /// </summary>
        public float FingerWeight { get; set; } = 1f;

        // FingerWeight × what the graph or its animation set asks for, for the pose being built
        private float _poseFingerWeight = 1f;

        /// <summary>
        /// Replaces the clips of <see cref="Animation"/> state by state (weapon type, character
        /// style) without another graph. Changing it while playing cross-fades to the new clips
        /// at the same point of each cycle. Ignored when the set was made for another graph.
        /// </summary>
        public AnimationSet AnimationSet { get; set; }

        private const float AnimationSetFadeSeconds = 0.2f;
        private bool _animationSetApplied;

        /// <summary>Event fired after hierarchy multiplication — bones are in model space.</summary>
        public event PostHierarchyHandler OnPostHierarchy;

        /// <summary>
        /// Stands the feet on what is under them. Null: they go where the clips have them, and
        /// nothing of it is paid for.
        /// </summary>
        [Freefall.Reflection.DontSerialize]
        public FootPlacement Feet { get; set; }

        /// <summary>
        /// Report each foot coming down as an event named <see cref="AnimationEvent.Footfall"/>,
        /// with the foot as its bone and how hard it lands as its strength. Nobody marks these
        /// on clips: they are found from what each clip does with the feet
        /// (<see cref="AnimationClip.GetFootfalls"/>), the first time the clip is played. Set
        /// by whoever wants them (footstep sounds, dust).
        /// </summary>
        [Freefall.Reflection.DontSerialize]
        public bool FootfallEvents { get; set; }

        // What the last update passed. Filled in that update, which runs in parallel with other
        // Animators', and read afterwards by whoever asks: nothing is called from in there.
        private readonly List<AnimationEventInfo> _events = new();

        // The layer whose state is being updated
        internal AnimationLayer EventLayer;

        // Retargeting
        private BoneMap _boneMap;
        private bool _retargetInitialized;
        private bool _debugLogged;
        private Quaternion[] _srcAnimModelRot;
        private BonePose[] _srcPose; // the layers blended on the source skeleton, per source bone
        private Quaternion[] _retargetedLocalRot;
        private Quaternion[] _retargetedModelRot;

        // Un-retargeted pose: model-space rotations while it is blended (see BlendLayers)
        private Bone[] _poseBones;
        private int _poseBonesRoot = -1;   // their hips, for a clip previewed in place
        private Quaternion[] _poseModelRot;
        private bool _trackPoseModelRot;
        private bool _sourceEvaluated;

        // Parameter name → index lookup, for the graph and the parameter list it was built from: a graph set on a live
        // Animator, or one reloaded or given a parameter in the editor, gets a new one (EnsureParamMap)
        private Dictionary<string, AnimationParameter> _paramMap;
        private Animation.Animation _paramMapGraph;
        private List<AnimationParameter> _paramMapList;
        private int _paramMapCount;

        // Per-Skeleton bones: each unique Skeleton is posed once per pose into its own matrices, and on a client uploaded
        // into its own GPU buffer. Multiple SMRs sharing the same Skeleton share both (no redundant posing).
        private readonly Dictionary<Skeleton, BoneBufferEntry> _boneBuffers = new();

        internal sealed class BoneBufferEntry
        {
            public StreamingBuffer<Matrix4x4>? Buffer;   // null on a server: it draws nothing
            public Matrix4x4[] StagingMatrices;
            public int PosedTick = -1;                   // Engine.TickCount of its last pose: once per skeleton per pose
            public Graphics.BodyWeather.Block? Weather;  // this skeleton's weather in the pool (BodyWeatherSystem), null = none
        }

        protected override void Awake()
        {
        }

        /// <summary>
        /// The name lookup for the graph as it is now. It was built once and kept for good: a graph set on an Animator
        /// that had stepped with another kept the first graph's map, and every parameter only the new graph has was
        /// dropped without a word (HAP's horse graph on Animators that had the Mount graph: "sleep", "slope" and
        /// "fidget4" never arrived, 2026-11-29).
        /// </summary>
        private void EnsureParamMap()
        {
            var graph = Animation;
            if (graph == null) return;
            var list = graph.Parameters;
            if (_paramMap != null && ReferenceEquals(_paramMapGraph, graph) && ReferenceEquals(_paramMapList, list)
                && _paramMapCount == list.Count)
                return;

            var map = new Dictionary<string, AnimationParameter>(list.Count);
            foreach (var p in list)
                map[p.Name] = p;
            _paramMapGraph = graph;
            _paramMapList = list;
            _paramMapCount = list.Count;
            _paramMap = map;
        }

        // --- Parameter API ---

        public float GetParam(string name)
        {
            EnsureParamMap();
            if (_paramMap != null && _paramMap.TryGetValue(name, out var param))
                return Playback.Get(PK.Param(param.Index), param.DefaultValue);
            return 0f;
        }

        public void SetParam(string name, float value)
        {
            EnsureParamMap();
            if (_paramMap != null && _paramMap.TryGetValue(name, out var param))
                Set(param, value);
        }

        // A parameter's new value, and a trigger that goes from 0 to set recorded when asked (RecordTriggers)
        private void Set(AnimationParameter param, float value)
        {
            var key = PK.Param(param.Index);
            if (_recordTriggers && param.IsTrigger && value != 0f && Playback.Get(key, param.DefaultValue) == 0f)
                _firedTriggers!.Add(param.Index);
            Playback.Set(key, value);
        }

        // --- By index: what a proxy of another machine's character mirrors (Freefall.Net) ---

        /// <summary>How many parameters the graph has; an index runs from 0 to this.</summary>
        public int ParameterCount => Animation?.Parameters.Count ?? 0;

        /// <summary>The parameter's name at an index of the graph's list (null outside it).</summary>
        public string? ParameterName(int index)
        {
            var list = Animation?.Parameters;
            return list != null && (uint)index < (uint)list.Count ? list[index].Name : null;
        }

        /// <summary>Whether the parameter at an index is a trigger (set to fire once, taken by the transition it starts).</summary>
        public bool ParameterIsTrigger(int index)
        {
            var list = Animation?.Parameters;
            return list != null && (uint)index < (uint)list.Count && list[index].IsTrigger;
        }

        /// <summary>The parameter's value at an index (its default until something set it; 0 outside the list).</summary>
        public float GetParam(int index)
        {
            var list = Animation?.Parameters;
            return list != null && (uint)index < (uint)list.Count ? Playback.Get(PK.Param(list[index].Index), list[index].DefaultValue) : 0f;
        }

        /// <summary>Set the parameter at an index, as <see cref="SetParam(string, float)"/> does by name.</summary>
        public void SetParam(int index, float value)
        {
            var list = Animation?.Parameters;
            if (list == null || (uint)index >= (uint)list.Count) return;
            Set(list[index], value);
        }

        private bool _recordTriggers;
        private List<int>? _firedTriggers;

        /// <summary>
        /// Keep a list of the triggers set (by name or index) until <see cref="TakeFiredTriggers"/> takes them: what the owner
        /// of a character sends as events, without instrumenting every write in its controller. A trigger counts once, when it
        /// goes from 0 to a value other than 0: set again while it is still pending (a controller that sets it every frame
        /// until a transition takes it) it is not recorded again, since a trigger is a flag and a proxy gains nothing from the
        /// repeats, which would each be a reliable message. Off by default; on, a trigger's set reads its value first and may
        /// append to the list. Turned off, the list is cleared.
        /// </summary>
        public bool RecordTriggers
        {
            get => _recordTriggers;
            set
            {
                _recordTriggers = value;
                if (value) _firedTriggers ??= new List<int>(8);
                else _firedTriggers?.Clear();
            }
        }

        /// <summary>
        /// The triggers set since the last take, in the order they were set (parameter indices of the graph's list; one set
        /// twice is in twice), appended to <paramref name="into"/>; the record starts empty again. Returns how many. Read it
        /// once a frame after the character's writes (it is filled by whatever sets the triggers, on that thread).
        /// </summary>
        public int TakeFiredTriggers(List<int> into)
        {
            if (_firedTriggers == null || _firedTriggers.Count == 0) return 0;
            int count = _firedTriggers.Count;
            into.AddRange(_firedTriggers);
            _firedTriggers.Clear();
            return count;
        }

        /// <summary>What a state's SpeedParameter multiplies its speed by: the parameter's value, 1 for none or one the graph does not have.</summary>
        internal float SpeedFactor(string name)
        {
            if (string.IsNullOrEmpty(name)) return 1f;
            EnsureParamMap();
            if (_paramMap != null && _paramMap.TryGetValue(name, out var param))
                return MathF.Max(0f, Playback.Get(PK.Param(param.Index), param.DefaultValue));
            return 1f;
        }

        internal void ConsumeTrigger(string name)
        {
            EnsureParamMap();
            if (_paramMap != null && _paramMap.TryGetValue(name, out var param) && param.IsTrigger)
                Playback.Set(PK.Param(param.Index), 0);
        }

        // --- Events ---

        /// <summary>
        /// The events the playing states passed in the last update: those marked on their clips
        /// (<see cref="AnimationClip.Events"/>) and, with <see cref="FootfallEvents"/>, the feet
        /// coming down. Read it once per frame from an Update of your own; each event is in it
        /// for one frame. There is no callback on purpose: Animators update in parallel, and
        /// code called from in there could touch nothing safely.
        /// <code>
        /// foreach (ref readonly var e in animator.GetEvents())
        ///     if (e.Name == "hit" &amp;&amp; e.Weight > 0.5f) ...
        /// </code>
        /// </summary>
        public ReadOnlySpan<AnimationEventInfo> GetEvents()
            => System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_events);

        /// <summary>The skeleton the clips are played on: the source skeleton when retargeting.</summary>
        internal bool TryGetClipSkeleton(out Skeleton skeleton)
        {
            skeleton = _boneMap != null ? _boneMap.Source : _poseRootSkeleton;
            return skeleton != null;
        }

        /// <summary>A state passed an event of its clip in this update.</summary>
        internal void ReportEvent(AnimationState state, AnimationClip clip, string name, HumanoidBone? bone, float strength)
        {
            var layer = EventLayer;
            _events.Add(new AnimationEventInfo
            {
                Name = name,
                Bone = bone,
                Strength = strength,
                Weight = layer != null ? ShareOf(layer, bone) : 1f,
                Layer = layer?.Index ?? 0,
                State = state,
                Clip = clip,
            });
        }

        /// <summary>
        /// How much of what the character shows at a bone comes from one layer: its weight and
        /// its mask there, less what the layers above put over it. Without a bone only layers
        /// that take the whole body count as being over it.
        /// </summary>
        private float ShareOf(AnimationLayer layer, HumanoidBone? bone)
        {
            Skeleton skeleton = null;
            int index = -1;
            if (bone.HasValue && TryGetClipSkeleton(out skeleton))
            {
                var humanoid = s_humanoid.GetValue(skeleton, static s => HumanoidTemplate.Detect(s) ?? new Dictionary<HumanoidBone, int>());
                if (!humanoid.TryGetValue(bone.Value, out index)) index = -1;
            }

            float share = layer.GetWeight(this);
            if (layer.Mask != null && index >= 0)
                share *= layer.Mask.GetWeights(skeleton).Weight[index];

            var layers = Animation.Layers;
            for (int i = layer.Index + 1; i < layers.Count && share > 0f; i++)
            {
                var above = layers[i];
                float over = above.GetWeight(this);
                if (over <= 0f) continue;

                // A state that plays nothing lets the layers below through
                var current = above.GetCurrent(Playback);
                if (current == null || !current.Plays(Playback)) continue;

                if (above.Mask != null)
                    over *= index >= 0 ? above.Mask.GetWeights(skeleton).Weight[index] : 0f;
                share *= 1f - over;
            }

            return share;
        }

        // --- State queries ---

        /// <summary>
        /// The name of the state a layer is in (the one a running transition leads to), or null.
        /// For game code that has to know what the character is doing: no movement input while
        /// "Roll" plays, the next hit of a combo only while "Attack1" is under way.
        /// </summary>
        public string GetStateName(int layer = 0)
        {
            var layers = Animation?.Layers;
            if (layers == null || (uint)layer >= (uint)layers.Count) return null;
            return layers[layer].GetCurrent(Playback)?.Name;
        }

        /// <summary>How far the state of a layer is through its clip, 0 to 1 (0 when it plays none).</summary>
        public float GetStateTime(int layer = 0)
        {
            var layers = Animation?.Layers;
            if (layers == null || (uint)layer >= (uint)layers.Count) return 0f;
            return layers[layer].GetCurrent(Playback)?.GetTimeNormalized(Playback) ?? 0f;
        }

        /// <summary>
        /// Where the state of a layer stands in its cycle, 0 to 1 counted from where its clip is
        /// taken up (a blend tree: its heaviest child); negative when it plays nothing. The same
        /// for every clip of a tree, whichever foot each of them begins on.
        /// </summary>
        public float GetStatePhase(int layer = 0)
        {
            var layers = Animation?.Layers;
            if (layers == null || (uint)layer >= (uint)layers.Count) return -1f;
            return layers[layer].GetCurrent(Playback)?.GetPhase(Playback) ?? -1f;
        }

        /// <summary>Whether the state of a layer plays left for right at the moment (<see cref="AnimationState.Mirror"/>).</summary>
        public bool IsStateMirrored(int layer = 0)
        {
            var layers = Animation?.Layers;
            if (layers == null || (uint)layer >= (uint)layers.Count) return false;
            return layers[layer].GetCurrent(Playback)?.IsMirrored(Playback) ?? false;
        }

        // --- Update ---

        /// <summary>
        /// The state machine a frame on, then the pose: what <see cref="AnimatorSystem"/> does for
        /// every Animator (the pose only as often as the character is seen). For a tool that drives
        /// an Animator of its own, on the main thread.
        /// </summary>
        public void Update()
        {
            if (_partsVersion != AnimatorSystem.PartsVersion) FindParts();
            StepDelta = Time.SmoothDelta;
            Step();
            NotePose();
            Pose(1);
        }

        /// <summary>
        /// Seconds the state machine moves on by in this step: a frame's, or the frames since the
        /// last step for a character stepped by turns (AnimatorSystem).
        /// </summary>
        internal float StepDelta = 1f / 60f;

        // Frame time not stepped yet (AnimatorSystem)
        internal float Unstepped;

        /// <summary>
        /// A frame without a step: no root motion and no events, so whoever moves the character by
        /// its root motion or listens to its events gets it all once, with the next step.
        /// </summary>
        internal void Skip()
        {
            _events.Clear();
            RootMotionDelta = Vector3.Zero;
            RootTurnDelta = 0f;
        }

        /// <summary>
        /// How many frames apart the character is posed at the moment: 1 every frame, more the
        /// smaller it is on screen or when it is out of view; 0 not at all (it is too small to be
        /// drawn, or none of its renderers is shown). Set by <see cref="AnimatorSystem"/>.
        /// </summary>
        [Freefall.Reflection.DontSerialize]
        public int PoseEvery { get; internal set; } = 1;

        // The frame of the last pose (Time.FrameCount), -1 before the first; the frames between two poses
        internal long PosedFrame = -1;
        private int _poseGap = 1;

        // What AnimatorSystem keeps of this Animator: its place in the system's list, its turn among those
        // posed at the same rate, whether it is posed this frame, and a sphere round its renderers (the
        // centre in this entity's space, the radius in the world), measured again while one has no mesh
        internal int SystemIndex = -1;
        internal int Stagger;
        internal bool PoseDue;
        internal Vector3 BoundsCenter;
        internal float BoundsRadius;
        internal bool Unmeasured;

        /// <summary>A clip is being shown through <see cref="Preview"/>: posed every frame.</summary>
        internal bool Previewing => _previewClip != null;

        /// <summary>
        /// The state machine on by <see cref="StepDelta"/>: parameters, transitions, the clips'
        /// times, events and root motion.
        /// </summary>
        internal void Step()
        {
            _events.Clear();

            if (Entity == null) return;
            if (Animation == null) return;

            if (!_retargetInitialized)
                InitRetargeting();

            UpdateAnimationSet();

            // A clip being looked at takes the place of the graph for as long as it is asked for
            _previewing = _previewClip != null && Environment.TickCount64 <= _previewUntil;
            if (_previewing)
            {
                RootMotionDelta = Vector3.Zero;
                RootTurnDelta = 0f;
                RootLiftHeight = 0f;
            }
            else
            {
                _previewClip = null;
                if (!_scattered) Scatter();
                UpdateLayers();
                if (!Engine.IsClient) _acting = Acting();
            }
        }

        /// <summary>
        /// The first step: this character's share of <see cref="Variation"/>, and with one, the
        /// loop each layer begins in taken up at a point of its own.
        /// </summary>
        private void Scatter()
        {
            _scattered = true;
            _paceShare = Share(0x5BEEDu) * 2f - 1f;
            if (Variation <= 0f) return;
            for (int i = 0; i < Animation.Layers.Count; i++)
                Animation.Layers[i].GetCurrent(Playback)?.Scatter(Playback, Share(0xF4A5Eu + (ulong)i));
        }

        /// <summary>
        /// The bones of every skeleton among the character's renderers for the state the machine is
        /// in: sampled and blended, each skeleton once, and on a client uploaded. <paramref name="every"/>
        /// is how many frames apart it is posed now: a transition carries the motion the last pose had
        /// only from a pose that recent.
        /// <para>A dedicated server (<see cref="Engine.IsClient"/> false) poses on the CPU alone: the bones
        /// are what blades, arrows and held items read (<see cref="TryGetBoneFrame"/>, the body's parts),
        /// and nothing draws them, so no bone buffer is made and nothing is uploaded.</para>
        /// </summary>
        internal void Pose(int every)
        {
            if (Entity == null || Animation == null) return;

            long frame = Base.Time.FrameCount;
            int tick = Engine.TickCount;
            bool upload = Engine.IsClient;
            _poseGap = Math.Max(every, 1);
            _sourceEvaluated = false;

            for (int i = 0; i < _parts.Count; i++)
            {
                var smr = _parts[i];
                var skeleton = smr.Mesh?.Skeleton;
                if (skeleton == null || smr.IsDestroyed) continue;

                var entry = BonesOf(skeleton, upload);

                // Posed once per unique Skeleton per pose, and uploaded into the slot no frame in flight reads (see
                // StreamingBuffer.BulkWriteNext). Once per tick, not per Engine.FrameIndex: that is the back buffer's
                // index, the same every third frame, so a character posed again three or six frames later (a tier
                // change, from every frame to every fourth) kept its last pose another round.
                if (entry.PosedTick != tick)
                {
                    entry.PosedTick = tick;
                    GetPose(skeleton, entry.StagingMatrices, skinning: entry.Buffer != null);
                    if (entry.Buffer != null)
                    {
                        // The stamp after the bones: this tick, and the slot the last pose went to (last frame's pose
                        // when that was the frame before), for the motion vectors (common.fx PreviousBones)
                        entry.StagingMatrices[^1] = new Matrix4x4
                        {
                            M11 = BitConverter.UInt32BitsToSingle((uint)tick),
                            M12 = BitConverter.UInt32BitsToSingle(entry.Buffer.Written ? entry.Buffer.WrittenSrvIndex : 0u),
                            // ... and where the body's weather is (body_weather.hlsli BodyWeatherBlock)
                            M13 = BitConverter.UInt32BitsToSingle((uint)(entry.Weather?.Offset ?? 0)),
                        };
                        entry.Buffer.BulkWriteNext(entry.StagingMatrices);
                    }
                }

                // The renderer draws with the slot written last until the next pose
                if (entry.Buffer != null) smr.BoneBufferIdx = entry.Buffer.WrittenSrvIndex;
            }

            PosedFrame = frame;
        }

        // --- The character's renderers ---

        // Every SkinnedMeshRenderer on the entity and under it, found again when a renderer was added
        // or removed or anything was re-parented (AnimatorSystem.PartsVersion): not walked per pose.
        private readonly List<SkinnedMeshRenderer> _parts = new();
        private int _partsVersion = -1;

        /// <summary>The renderers this Animator poses, as found last.</summary>
        internal List<SkinnedMeshRenderer> Parts => _parts;

        /// <summary>Whether the renderers may have changed since they were found. Main thread.</summary>
        internal bool PartsChanged => _partsVersion != AnimatorSystem.PartsVersion;

        /// <summary>Find the renderers again. Main thread (it reads the hierarchy).</summary>
        internal void FindParts()
        {
            _parts.Clear();
            _partsVersion = AnimatorSystem.PartsVersion;
            if (Entity != null) CollectParts(Entity.Transform);
        }

        private void CollectParts(Transform parent)
        {
            var smr = parent?.Entity?.GetComponent<SkinnedMeshRenderer>();
            if (smr != null) _parts.Add(smr);

            foreach (Transform child in parent)
                CollectParts(child);
        }

        /// <summary>
        /// Renderers were added under this character just now (it changed clothes): they draw with the last
        /// pose from this frame on. Left alone they would show their bind pose until the next pose, because
        /// the poses come before the scripts. Main thread, outside the AnimatorSystem's update.
        /// </summary>
        public void ShowLastPose()
        {
            // Not through FindParts: the AnimatorSystem still has to see the change and measure them
            _parts.Clear();
            if (Entity != null) CollectParts(Entity.Transform);
            if (PosedFrame < 0) return;

            if (!Engine.IsClient) return;   // a server draws nothing
            for (int i = 0; i < _parts.Count; i++)
            {
                var smr = _parts[i];
                var skeleton = smr.Mesh?.Skeleton;
                if (skeleton != null && !smr.IsDestroyed && BonesOf(skeleton, upload: true).Buffer is { } buffer)
                    smr.BoneBufferIdx = buffer.WrittenSrvIndex;
            }
        }

        // --- Looking at one clip ---

        private AnimationClip _previewClip;
        private float _previewSeconds;
        private long _previewUntil;
        private bool _previewing;
        private bool _previewInPlace;

        /// <summary>
        /// Show one clip at one moment in place of what the graph plays: for an editor that
        /// scrubs through a clip on this character. It lasts <paramref name="holdSeconds"/>
        /// and has to be asked for again to stay (every frame while scrubbing), so a character
        /// is never left frozen by something that stopped asking. The clip shows as it is, with
        /// its travel: a lunge reaches as far as it reaches. With <paramref name="inPlace"/> the
        /// travel over the ground is taken out as a state takes it out, so a looped walk stays
        /// on the spot instead of walking off and jumping back at each loop; the surge of each
        /// stride still shows. The graph stands still meanwhile and no events are reported. Null
        /// ends it at once.
        /// </summary>
        public void Preview(AnimationClip clip, float seconds, float holdSeconds = 0.25f, bool inPlace = false)
        {
            _previewClip = clip;
            _previewSeconds = MathF.Max(0f, seconds);
            _previewUntil = Environment.TickCount64 + (long)(MathF.Max(0f, holdSeconds) * 1000f);
            _previewInPlace = inPlace;
        }

        /// <summary>The clip being shown through <see cref="Preview"/> in the last update, or null.</summary>
        [Freefall.Reflection.DontSerialize]
        public AnimationClip Previewed => _previewing ? _previewClip : null;

        // --- Root motion ---

        /// <summary>
        /// The travel that the playing states with <see cref="AnimationState.RootMotion"/> asked for
        /// in the last update, in this entity's local space: +Z forward, in metres on a character of
        /// scale 1. Zero for states without the flag, which play in place. Over the ground in X and
        /// Z; in Y the rise or fall of a state that has <see cref="AnimationState.RootLift"/> as
        /// well (a leap carried up and down by its clip's arc, as Unity's root motion carries
        /// height), else 0.
        ///
        /// It is not applied here. Whoever moves the character adds it to its own movement, in
        /// full, scaled, or with more on top (a knock-back that carries further than the clip):
        /// <c>move = velocity * dt + Transform.Rotation * animator.RootMotionDelta</c>.
        /// </summary>
        public Vector3 RootMotionDelta { get; private set; }

        /// <summary>
        /// How high the playing states with <see cref="AnimationState.RootLift"/> lift the character
        /// now: their clip's lowest point over where it stands in the bind pose, which the pose has
        /// taken out (metres on a character of scale 1; 0 without such a state). Its change over the
        /// last update is <see cref="RootMotionDelta"/>'s Y for the states with RootMotion too. For
        /// placing what the clips lift alike: a rider whose own clips carry the same leap.
        /// </summary>
        [Freefall.Reflection.DontSerialize]
        public float RootLiftHeight { get; private set; }

        /// <summary>
        /// The turn about the vertical that the playing states with
        /// <see cref="AnimationState.RootTurn"/> asked for in the last update, in radians, positive
        /// like a positive yaw. Applied by whoever turns the character:
        /// <c>Transform.Rotation *= Quaternion.CreateFromAxisAngle(Vector3.UnitY, animator.RootTurnDelta)</c>.
        /// <see cref="RootMotionDelta"/> of the same update is in the heading before this turn.
        /// </summary>
        public float RootTurnDelta { get; private set; }

        /// <summary>
        /// Turns the upper body away from the way the entity faces, on top of whatever the graph
        /// plays: X to the right and Y upwards, in radians, spread over the spine. For a body that
        /// points its weapon where the player looks while its feet stay where they are. Whoever
        /// drives the character sets it every frame (and eases it: it is applied as it is).
        /// </summary>
        [Freefall.Reflection.DontSerialize]
        public Vector2 TorsoAim { get; set; }

        /// <summary>The same for the neck and head, on top of what <see cref="TorsoAim"/> gives them.</summary>
        [Freefall.Reflection.DontSerialize]
        public Vector2 HeadLook { get; set; }

        /// <summary>
        /// The share of <see cref="TorsoAim"/>'s turn to the side that the hips take, 0..1: with
        /// the feet where they are a body turns in the hips as well, not at the waist alone. The
        /// legs keep their place and the spine turns by that much less, so the shoulders point
        /// where they are asked to either way. See <see cref="AnimationLayer.HipsFollow"/> for the
        /// same on a masked layer.
        /// </summary>
        [Freefall.Reflection.DontSerialize]
        public float TorsoAimHips { get; set; }

        /// <summary>The most the hips are turned against the legs by aim and layers together, in radians.</summary>
        private const float MaxHipsTurn = 0.5f;

        // What the masked layers of the pose built last ask the hips to come round by (HipsFollow)
        private float _layerHipsTurn;

        // Per bone of a skeleton, its share of TorsoAim and of HeadLook (0 for all but the spine,
        // the neck and the head), and the bones a turn of the hips involves
        private sealed class AimChain
        {
            public float[] Torso, Head;
            public int Hips = -1, LeftLeg = -1, RightLeg = -1;
        }

        private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<Skeleton, AimChain> s_aimChains = new();

        private static AimChain AimChainOf(Skeleton skeleton) => s_aimChains.GetValue(skeleton, static s =>
        {
            int count = s.Bones.Length;
            var chain = new AimChain { Torso = new float[count], Head = new float[count] };
            var humanoid = HumanoidTemplate.Detect(s);
            if (humanoid == null) return chain;

            // Each bone of a chain turns by an equal part: the turn adds up along it
            static void Share(Dictionary<HumanoidBone, int> humanoid, float[] shares, params HumanoidBone[] bones)
            {
                int found = 0;
                foreach (var bone in bones)
                    if (humanoid.ContainsKey(bone)) found++;
                foreach (var bone in bones)
                    if (humanoid.TryGetValue(bone, out int index)) shares[index] = 1f / found;
            }

            Share(humanoid, chain.Torso, HumanoidBone.Spine, HumanoidBone.Chest, HumanoidBone.UpperChest);
            Share(humanoid, chain.Head, HumanoidBone.Neck, HumanoidBone.Head);

            // The hips can only take a turn where the legs can give it back
            if (humanoid.TryGetValue(HumanoidBone.Hips, out int hips)
                && humanoid.TryGetValue(HumanoidBone.LeftUpperLeg, out int leftLeg)
                && humanoid.TryGetValue(HumanoidBone.RightUpperLeg, out int rightLeg))
            {
                chain.Hips = hips;
                chain.LeftLeg = leftLeg;
                chain.RightLeg = rightLeg;
            }
            return chain;
        });

        /// <summary>
        /// Turn a bone's model matrix about the bone's own place: sideways about the vertical,
        /// then up or down about the axis that lies across the way the body faces by then.
        /// </summary>
        private static void TurnInModelSpace(ref Matrix4x4 model, float yaw, float pitch, float yawSoFar, bool flipXZ)
        {
            var place = model.Translation;
            model.Translation = Vector3.Zero;

            var turn = Quaternion.CreateFromAxisAngle(Vector3.UnitY, yaw);
            if (pitch != 0f)
            {
                // The entity's right is -X in the model space of a skeleton whose mesh is turned round
                var across = Vector3.Transform(flipXZ ? -Vector3.UnitX : Vector3.UnitX,
                    Quaternion.CreateFromAxisAngle(Vector3.UnitY, yawSoFar + yaw));
                turn = Quaternion.CreateFromAxisAngle(across, -pitch) * turn;
            }

            model *= Matrix4x4.CreateFromQuaternion(turn);
            model.Translation = place;
        }

        // ---- Where the bones are: for what hangs on the character ----

        // Model matrices of the character's skeleton as last posed. Kept from the start: the body's parts (hitboxes)
        // are asked for by whatever flies near, and a character asked only then would have none for a pose
        private bool _keepBonePoses = true;
        private Matrix4x4[] _bonePoses;
        private Skeleton _bonePoseSkeleton;

        // The pose before that, and for both where the entity was and when (Time.TotalTime): how fast each part moved.
        // The next pose's are noted on the main thread before the poses (NotePose), for the pose on its worker
        private Matrix4x4[] _previousBonePoses;
        private Matrix4x4 _poseWorld, _previousPoseWorld, _nextPoseWorld;
        private float _poseTime, _previousPoseTime, _nextPoseTime;

        /// <summary>Where the entity is and the time, for the pose about to be made. Main thread.</summary>
        internal void NotePose()
        {
            _nextPoseWorld = Transform.Matrix;
            _nextPoseTime = Base.Time.TotalTime;
        }

        /// <summary>
        /// How fast each part of the body moved between the last two poses, in the world: metres and radians a second.
        /// What a body that falls carries on with (Ragdoll): a runner's trunk goes on forwards, an arm on with its swing.
        /// False without two poses close enough in time (a character not seen for a while).
        /// </summary>
        internal bool TryGetBodyMotion(BodyShape body, Vector3[] linear, Vector3[] angular)
        {
            var now = _bonePoses;
            var before = _previousBonePoses;
            float span = _poseTime - _previousPoseTime;
            int count = body.Parts.Length;
            if (now == null || before == null || before.Length != now.Length || span <= 1e-4f || span > 0.3f
                || linear.Length < count || angular.Length < count)
                return false;

            var then = new Matrix4x4[count];
            var frames = new Matrix4x4[count];
            if (!body.Frames(before, _previousPoseWorld, then) || !body.Frames(now, _poseWorld, frames)) return false;

            for (int i = 0; i < count; i++)
            {
                Matrix4x4.Decompose(then[i], out _, out var turnBefore, out var atBefore);
                Matrix4x4.Decompose(frames[i], out _, out var turn, out var at);
                linear[i] = (at - atBefore) / span;

                // The turn between them, in the world, as an axis times its angle
                var delta = Quaternion.Normalize(turn * Quaternion.Inverse(turnBefore));
                if (delta.W < 0f) delta = Quaternion.Negate(delta);
                float half = MathF.Acos(Math.Clamp(delta.W, -1f, 1f));
                float sin = MathF.Sin(half);
                angular[i] = sin > 1e-5f ? new Vector3(delta.X, delta.Y, delta.Z) / sin * (2f * half / span) : Vector3.Zero;
            }
            return true;
        }

        private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<Skeleton, Dictionary<HumanoidBone, int>> s_humanoid = new();

        /// <summary>
        /// Where a humanoid bone of the character was when it was last posed, in the entity's own
        /// space and without scale: for hanging something on it (a sword in the right hand, a
        /// shield on the left forearm). Put the thing under the character's entity and give it
        /// this as its local transform, with its own offset in front:
        /// <c>local = grip * pose</c>. False until the character has been posed once after the
        /// first call, and for a bone the skeleton does not have.
        /// </summary>
        public bool TryGetBonePose(HumanoidBone bone, out Matrix4x4 pose)
        {
            pose = Matrix4x4.Identity;
            _keepBonePoses = true;

            var skeleton = _bonePoseSkeleton;
            var poses = _bonePoses;
            if (skeleton == null || poses == null) return false;

            var humanoid = s_humanoid.GetValue(skeleton, static s => HumanoidTemplate.Detect(s) ?? new Dictionary<HumanoidBone, int>());
            if (!humanoid.TryGetValue(bone, out int index) || (uint)index >= (uint)poses.Length) return false;

            // The bone's own axes stay as the rig has them (what a grip is measured against); only
            // the model space is turned round to the entity's for a skeleton whose mesh is flipped.
            // (Skinning conjugates instead, F·M·F, because its vertices are flipped as well: that
            // would hand out a frame with X and Z the other way round.)
            var model = poses[index];
            if (skeleton.FlipXZ) model *= Matrix4x4.CreateScale(-1f, 1f, -1f);
            if (!Matrix4x4.Decompose(model, out _, out var rotation, out var position)) return false;

            pose = Matrix4x4.CreateFromQuaternion(rotation) * Matrix4x4.CreateTranslation(position);
            return true;
        }

        /// <summary>
        /// <see cref="TryGetBonePose(HumanoidBone, out Matrix4x4)"/> for a bone by its name, on any rig (a horse's
        /// Spine2, its rein bones): where it was when the character was last posed, in the entity's own space and without
        /// scale. False until posed once after the first call, and for a name the skeleton does not have.
        /// </summary>
        public bool TryGetBonePose(string bone, out Matrix4x4 pose)
        {
            pose = Matrix4x4.Identity;
            _keepBonePoses = true;

            var skeleton = _bonePoseSkeleton;
            var poses = _bonePoses;
            if (skeleton == null || poses == null || string.IsNullOrEmpty(bone)) return false;

            int index = skeleton.FindBone(bone);
            if ((uint)index >= (uint)poses.Length) return false;

            var model = poses[index];
            if (skeleton.FlipXZ) model *= Matrix4x4.CreateScale(-1f, 1f, -1f);
            if (!Matrix4x4.Decompose(model, out _, out var rotation, out var position)) return false;

            pose = Matrix4x4.CreateFromQuaternion(rotation) * Matrix4x4.CreateTranslation(position);
            return true;
        }

        /// <summary>
        /// Where a bone stands in a clip's pose at a moment, as a state plays the clip in place (its travel taken off
        /// the body's hips), in the space <see cref="TryGetBonePose(string, out Matrix4x4)"/> answers in. For a point
        /// fixed to a bone where a pose has the bone: Horse Animset Pro hangs its rider's mount point on the horse's
        /// Spine1 where the bone is at rest, and the point then rides the spine through every clip. False until the
        /// character has been posed once after a call to TryGetBonePose, and for a name its skeleton does not have.
        /// </summary>
        public bool TryGetBonePose(AnimationClip clip, float seconds, string bone, out Matrix4x4 pose)
        {
            pose = Matrix4x4.Identity;
            _keepBonePoses = true;

            var skeleton = _bonePoseSkeleton;
            if (skeleton == null || clip == null || string.IsNullOrEmpty(bone)) return false;
            int index = skeleton.FindBone(bone);
            var bones = skeleton.Bones;
            if ((uint)index >= (uint)bones.Length) return false;
            int root = ReferenceEquals(skeleton, _poseRootSkeleton) ? _poseRootBone : HipsOf(skeleton);

            // Up the bone's own chain into model space
            var model = Matrix4x4.Identity;
            for (int i = index; i >= 0; i = bones[i].Parent)
            {
                var local = bones[i].BindPose;
                if (root >= 0) clip.GetBonePoseInPlace(bones, root, i, seconds, ref local);
                else clip.GetBonePose(bones, i, seconds, ref local);
                model *= Matrix4x4.CreateScale(local.Scale) * Matrix4x4.CreateFromQuaternion(local.Rotation) * Matrix4x4.CreateTranslation(local.Position);
            }

            if (skeleton.FlipXZ) model *= Matrix4x4.CreateScale(-1f, 1f, -1f);
            if (!Matrix4x4.Decompose(model, out _, out var rotation, out var position)) return false;
            pose = Matrix4x4.CreateFromQuaternion(rotation) * Matrix4x4.CreateTranslation(position);
            return true;
        }

        /// <summary>
        /// Where a foot was when the character was last posed, in the entity's own space: the
        /// points under its heel and the ball of the foot, as footfalls measure them, and the
        /// ankle. False until it has been posed once after the first call.
        /// </summary>
        internal bool TryGetSole(bool left, out Vector3 heel, out Vector3 ball, out Vector3 ankle)
        {
            heel = ball = ankle = default;
            _keepBonePoses = true;

            var skeleton = _bonePoseSkeleton;
            var poses = _bonePoses;
            if (skeleton == null || poses == null) return false;

            var legs = LegChain.Of(skeleton);
            if (legs == null) return false;

            var leg = left ? legs.Left : legs.Right;
            ref readonly var foot = ref poses[leg.Foot];
            heel = Vector3.Transform(leg.Sole.Heel, foot);
            ball = Vector3.Transform(leg.Sole.Ball, foot);
            ankle = foot.Translation;

            if (skeleton.FlipXZ)
            {
                heel = new Vector3(-heel.X, heel.Y, -heel.Z);
                ball = new Vector3(-ball.X, ball.Y, -ball.Z);
                ankle = new Vector3(-ankle.X, ankle.Y, -ankle.Z);
            }
            return true;
        }

        /// <summary>
        /// How much each foot is on the ground in the pose just blended: the clips' stance, through
        /// the layers the way their poses go over each other at the foot.
        /// </summary>
        private void ReadStance(Skeleton clipSkeleton, out float left, out float right)
        {
            left = right = 1f;
            var feet = FootBones.Of(clipSkeleton);
            var layers = _pose.Layers;
            for (int i = 0; i < layers.Length; i++)
            {
                ref var layer = ref layers[i];
                if (layer.Weight <= 0f || !layer.Samples.Down(out float l, out float r)) continue;

                float share = layer.Weight * layer.Coverage;
                float leftShare = share, rightShare = share;
                if (layer.MaskWeights != null)
                {
                    leftShare *= feet.LeftFoot >= 0 ? layer.MaskWeights[feet.LeftFoot] : 0f;
                    rightShare *= feet.RightFoot >= 0 ? layer.MaskWeights[feet.RightFoot] : 0f;
                }
                left += (l - left) * leftShare;
                right += (r - right) * rightShare;
            }
        }

        /// <summary>
        /// A humanoid bone as a parent: what to give a thing its own position, rotation and scale
        /// against, as if it were a child of the bone. Put the thing under the character's entity
        /// with <c>local = scale · rotation · position (the thing's own, as a child) × frame</c>.
        ///
        /// The frame is that of the bone on the rig the clips are made for, as an editor shows it
        /// (Unity, for a rig imported from the same file), at the place the character's own bone
        /// is. So the numbers are the ones a child of that bone has in the scene the animations
        /// come from: a sword under the right hand of the kit's mannequin sits on every character
        /// the kit's clips are retargeted to with the transform it has there, whichever way that
        /// character's own bones lie. A character that plays its clips directly has only its own
        /// rig. In the entity's space and without scale; false until the character has been
        /// posed once after the first call, and for a bone the skeleton does not have.
        /// </summary>
        public bool TryGetBoneFrame(HumanoidBone bone, out Matrix4x4 frame)
        {
            frame = Matrix4x4.Identity;
            _keepBonePoses = true;

            var skeleton = _bonePoseSkeleton;
            var poses = _bonePoses;
            if (skeleton == null || poses == null) return false;

            var humanoid = s_humanoid.GetValue(skeleton, static s => HumanoidTemplate.Detect(s) ?? new Dictionary<HumanoidBone, int>());
            if (!humanoid.TryGetValue(bone, out int index) || (uint)index >= (uint)poses.Length) return false;
            if (!Matrix4x4.Decompose(poses[index], out _, out var rotation, out var position)) return false;

            // Retargeted, the bone of the clips' rig lies another way in its own space than the
            // character's does: by what retargeting made of it in the last update. The pose kept
            // may have been turned since (the aim on the spine), which carries over as it is.
            bool rigFlipped = skeleton.FlipXZ;
            var map = _boneMap;
            var made = _retargetedModelRot;
            var given = _srcAnimModelRot;
            if (map != null && ReferenceEquals(map.Target, skeleton) && made != null && given != null && index < made.Length)
            {
                int source = map.TargetToSource[index];
                if (source >= 0 && source < given.Length)
                {
                    rotation = Quaternion.Normalize(rotation * Quaternion.Inverse(made[index]) * given[source]);
                    rigFlipped = map.Source.FlipXZ;
                }
            }

            // A rig imported with its mesh turned round (FlipXZ) has its model space, and each
            // bone's own space, half a turn about the vertical from what an editor shows. The
            // first comes from the skeleton that is posed, the second from the rig of the frame.
            var half = Quaternion.CreateFromAxisAngle(Vector3.UnitY, MathF.PI);
            if (skeleton.FlipXZ)
            {
                rotation = half * rotation;
                position = new Vector3(-position.X, position.Y, -position.Z);
            }
            if (rigFlipped) rotation = rotation * half;

            frame = Matrix4x4.CreateFromQuaternion(Quaternion.Normalize(rotation)) * Matrix4x4.CreateTranslation(position);
            return true;
        }

        // ---- The body: what a blow meets ----

        /// <summary>The ragdoll on the character (Ragdoll), whose bodies the parts' bones follow while it is down.</summary>
        internal Ragdoll Ragdoll;

        // On a dedicated server: until when (Environment.TickCount64, ms) something wants this character's bones as
        // fresh as its distance to the players allows (WantPoses)
        private long _posesWantedUntil = long.MinValue;

        /// <summary>
        /// On a dedicated server, where nothing draws: ask that this character be posed as often as its distance to the
        /// players allows (<see cref="AnimatorSystem.ServerEveryTickWithin"/> and the rest) for the next
        /// <paramref name="seconds"/>. Without it, a character that is not acting is posed only every
        /// <see cref="AnimatorSystem.ServerIdleEvery"/>th tick: its walk and root motion go on, only its bones are older.
        /// A hit test against the body (<see cref="TryGetBodyFrames"/>: arrows, bolts, blades) asks by itself. Any thread.
        /// </summary>
        public void WantPoses(float seconds = 1f)
        {
            long until = Environment.TickCount64 + (long)(seconds * 1000f);
            if (until > _posesWantedUntil) _posesWantedUntil = until;
        }

        /// <summary>
        /// Whether a server poses this character as often as its distance says: something asked for its bones
        /// (<see cref="WantPoses"/>), it lies as a ragdoll, it acted at its last step (<see cref="_acting"/>), or code
        /// shapes its pose (<see cref="OnPostHierarchy"/>: the Giant Kraken's arms, whose blows the server judges against
        /// poses kept a tenth of a second apart; a horse). Main thread.
        /// </summary>
        internal bool PosesWanted => _acting || OnPostHierarchy != null || Environment.TickCount64 <= _posesWantedUntil
            || Ragdoll is { Posing: true };

        // A layer above the base one played a state with motion at the last step (a blow, a draw, a cast): found on the
        // step's worker, read by the next tick's tiers
        private bool _acting;

        private bool Acting()
        {
            var layers = Animation.Layers;
            for (int i = 1; i < layers.Count; i++)
            {
                var layer = layers[i];
                if (layer.GetWeight(this) > 0f && layer.GetCurrent(Playback) is { } state && state.Plays(Playback)) return true;
            }
            return false;
        }

        // The shape fitted from the meshes it wears, the key of that set, and its parts in the world as last asked
        private BodyShape _body;
        private ulong _bodyKey;
        private readonly List<Mesh> _bodyMeshes = new();
        private Matrix4x4[] _bodyFrames;
        private long _bodyFramesPosed = -1;
        private Matrix4x4 _bodyFramesWorld;

        /// <summary>
        /// The shape of the character's body as the meshes it wears make it (<see cref="BodyShape"/>), or null: a
        /// skeleton that is not a humanoid's, or a character not posed yet. Fitted again when it changes clothes.
        /// Asking keeps the bone poses from then on. Main thread.
        /// </summary>
        [Freefall.Reflection.DontSerialize]
        public BodyShape Body
        {
            get
            {
                _keepBonePoses = true;
                var skeleton = _bonePoseSkeleton;
                if (skeleton == null) return null;

                // The shown meshes it wears now, as a key
                ulong key = 14695981039346656037UL ^ (ulong)System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(skeleton);
                for (int i = 0; i < _parts.Count; i++)
                {
                    var smr = _parts[i];
                    var mesh = smr.IsDestroyed || !smr.Enabled ? null : smr.Mesh;
                    if (mesh != null) key = (key ^ (ulong)mesh.GetInstanceId()) * 1099511628211UL;
                }

                if (key != _bodyKey || (_body != null && !ReferenceEquals(_body.Skeleton, skeleton)))
                {
                    _bodyMeshes.Clear();
                    for (int i = 0; i < _parts.Count; i++)
                    {
                        var smr = _parts[i];
                        if (!smr.IsDestroyed && smr.Enabled && smr.Mesh != null) _bodyMeshes.Add(smr.Mesh);
                    }
                    _body = _bodyMeshes.Count > 0 ? BodyShape.Of(skeleton, _bodyMeshes, key) : null;
                    _bodyKey = key;
                    _bodyFramesPosed = -1;
                }
                return _body;
            }
        }

        /// <summary>
        /// The body's parts in the world as the character was last posed (<see cref="BodyShape.Frames"/>). False with
        /// no <see cref="Body"/>, and before the first pose after it was first asked for: a character too small to be
        /// drawn has none, and whoever asks keeps to a capsule. Main thread.
        /// </summary>
        public bool TryGetBodyFrames(out BodyShape body, out Matrix4x4[] frames)
        {
            frames = null;
            // Whoever tests against the body tests again in the ticks to come: on a server, fresh bones from now on
            WantPoses();
            body = Body;
            var poses = _bonePoses;
            if (body == null || poses == null || !ReferenceEquals(_bonePoseSkeleton, body.Skeleton)) return false;

            var world = Transform.Matrix;
            if (_bodyFrames == null || _bodyFrames.Length != body.Parts.Length)
            {
                _bodyFrames = new Matrix4x4[body.Parts.Length];
                _bodyFramesPosed = -1;
            }
            if (_bodyFramesPosed != PosedFrame || world != _bodyFramesWorld)
            {
                if (!body.Frames(poses, world, _bodyFrames)) return false;
                _bodyFramesPosed = PosedFrame;
                _bodyFramesWorld = world;
            }
            frames = _bodyFrames;
            return true;
        }

        // The body without the clothes that move as cloth, for those to fall against (Cloth): fitted with them, a tabard's
        // flaps would be inside the thighs it hangs over
        private BodyShape _bareBody;
        private ulong _bareKey;
        private Matrix4x4[] _bareFrames;
        private long _bareFramesPosed = -1;
        private Matrix4x4 _bareFramesWorld;

        /// <summary>
        /// The body's parts in the world as last posed, fitted from the meshes that are not cloth (renderers without a
        /// <see cref="Cloth"/>): what cloth falls against. Main thread.
        /// </summary>
        internal bool TryGetBareBodyFrames(out BodyShape body, out Matrix4x4[] frames)
        {
            frames = null;
            body = null;
            var skeleton = _bonePoseSkeleton;
            var poses = _bonePoses;
            if (skeleton == null || poses == null) return false;

            // Keyed as Body is: without cloth on the character, both are the same fit
            ulong key = 14695981039346656037UL ^ (ulong)System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(skeleton);
            for (int i = 0; i < _parts.Count; i++)
            {
                var smr = _parts[i];
                var mesh = smr.IsDestroyed || !smr.Enabled || smr.Entity?.GetComponent<Cloth>() != null ? null : smr.Mesh;
                if (mesh != null) key = (key ^ (ulong)mesh.GetInstanceId()) * 1099511628211UL;
            }
            if (key != _bareKey || _bareBody == null || !ReferenceEquals(_bareBody.Skeleton, skeleton))
            {
                var meshes = new List<Mesh>();
                for (int i = 0; i < _parts.Count; i++)
                {
                    var smr = _parts[i];
                    if (!smr.IsDestroyed && smr.Enabled && smr.Mesh != null && smr.Entity?.GetComponent<Cloth>() == null) meshes.Add(smr.Mesh);
                }
                _bareBody = meshes.Count > 0 ? BodyShape.Of(skeleton, meshes, key) : null;
                _bareKey = key;
                _bareFramesPosed = -1;
            }
            body = _bareBody;
            if (body == null) return false;

            var world = Transform.Matrix;
            if (_bareFrames == null || _bareFrames.Length != body.Parts.Length)
            {
                _bareFrames = new Matrix4x4[body.Parts.Length];
                _bareFramesPosed = -1;
            }
            if (_bareFramesPosed != PosedFrame || world != _bareFramesWorld)
            {
                if (!body.Frames(poses, world, _bareFrames)) return false;
                _bareFramesPosed = PosedFrame;
                _bareFramesWorld = world;
            }
            frames = _bareFrames;
            return true;
        }

        /// <summary>
        /// The first part of the body a ray meets (from <paramref name="origin"/> along <paramref name="direction"/>,
        /// up to <paramref name="distance"/>; <paramref name="thickness"/> thick), in the world: hitboxes. False when
        /// it meets none, and when there is no posed body to meet (<see cref="TryGetBodyFrames"/>).
        /// </summary>
        public bool RaycastBody(Vector3 origin, Vector3 direction, float distance, float thickness, out BodyHit hit)
        {
            hit = default;
            float length = direction.Length();
            if (length < 1e-8f || !TryGetBodyFrames(out var body, out var frames)) return false;
            return body.Raycast(frames, origin, direction / length, distance, thickness, out hit);
        }

        /// <summary>
        /// The part of the body a stretch touches (from <paramref name="a"/> to <paramref name="b"/>,
        /// <paramref name="thickness"/> thick, going <paramref name="travel"/>), in the world: a blade's edge between
        /// two frames. False when it touches none, and when there is no posed body.
        /// </summary>
        public bool TouchesBody(Vector3 a, Vector3 b, float thickness, Vector3 travel, out BodyHit hit)
        {
            hit = default;
            if (!TryGetBodyFrames(out var body, out var frames)) return false;
            return body.Touches(frames, a, b, thickness, travel, out hit);
        }

        /// <summary>Draw the body's parts while the character is selected (the hitboxes, as posed last).</summary>
        [Freefall.Reflection.DontSerialize]
        public bool ShowBody { get; set; }

        public void DrawGizmos(GizmoContext ctx)
        {
            if (!ShowBody || !TryGetBodyFrames(out var body, out var frames)) return;

            var saved = ctx.Matrix;
            var color = ctx.Color;
            ctx.Matrix = Matrix4x4.Identity;
            for (int i = 0; i < body.Parts.Length; i++)
            {
                var part = body.Parts[i];
                ctx.Color = part.Zone switch
                {
                    BodyZone.Head => new Vortice.Mathematics.Color4(1f, 0.3f, 0.3f, 1f),
                    BodyZone.Torso => new Vortice.Mathematics.Color4(1f, 0.85f, 0.3f, 1f),
                    BodyZone.Arm => new Vortice.Mathematics.Color4(0.4f, 0.8f, 1f, 1f),
                    _ => new Vortice.Mathematics.Color4(0.5f, 1f, 0.5f, 1f),
                };
                DrawPart(ctx, part, frames[i]);
            }
            ctx.Matrix = saved;
            ctx.Color = color;
        }

        // A part as rings at its ends and halfway, joined by four lines, and its round ends as arcs
        private static void DrawPart(GizmoContext ctx, BodyPart part, in Matrix4x4 frame)
        {
            const int Segments = 16;
            var from = Vector3.Transform(part.From, frame);
            var to = Vector3.Transform(part.To, frame);
            var forward = Vector3.TransformNormal(part.Forward, frame) * part.Depth;
            var across = Vector3.TransformNormal(part.Across, frame);
            var axis = to - from;
            float length = axis.Length();
            axis = length > 1e-6f ? axis / length : Vector3.UnitY;

            Vector3 Ring(Vector3 centre, float radius, float angle)
                => centre + (across * MathF.Cos(angle) + forward * MathF.Sin(angle)) * radius;

            for (int ring = 0; ring < 3; ring++)
            {
                float t = ring * 0.5f;
                var centre = Vector3.Lerp(from, to, t);
                float radius = part.RadiusFrom + (part.RadiusTo - part.RadiusFrom) * t;
                for (int s = 0; s < Segments; s++)
                    ctx.DrawLine(Ring(centre, radius, s * MathF.Tau / Segments), Ring(centre, radius, (s + 1) * MathF.Tau / Segments));
            }
            for (int s = 0; s < 4; s++)
            {
                float angle = s * MathF.PI * 0.5f;
                ctx.DrawLine(Ring(from, part.RadiusFrom, angle), Ring(to, part.RadiusTo, angle));
            }

            // Half rings over each end, across and front to back
            for (int end = 0; end < 2; end++)
            {
                var centre = end == 0 ? from : to;
                float radius = end == 0 ? part.RadiusFrom : part.RadiusTo;
                var outward = (end == 0 ? -axis : axis) * radius;
                for (int plane = 0; plane < 2; plane++)
                {
                    var side = (plane == 0 ? across : forward) * radius;
                    var last = centre + side;
                    for (int s = 1; s <= Segments / 2; s++)
                    {
                        float angle = s * MathF.PI / (Segments / 2);
                        var next = centre + side * MathF.Cos(angle) + outward * MathF.Sin(angle);
                        ctx.DrawLine(last, next);
                        last = next;
                    }
                }
            }
        }

        // In the model space of the skeleton root motion is taken from
        private Vector3 _frameRootMotion; // blended over the layers updated so far this frame
        private Vector3 _layerRootMotion; // what the layer being updated asked for
        private float _frameRootTurn, _layerRootTurn;
        private float _frameRootLift, _layerRootLift;
        private bool _layerRootPlays;

        // Un-retargeted: the first skeleton this Animator posed that has a root to travel by, and that root
        private Skeleton _poseRootSkeleton;
        private int _poseRootBone = -1;

        /// <summary>
        /// The bone a skeleton travels by: a humanoid's hips, or the bone all the feet of another rig hang from (an
        /// animal's pelvis); -1 for neither (<see cref="FootTravel.RootOf"/>).
        /// </summary>
        private static int HipsOf(Skeleton skeleton) => FootTravel.RootOf(skeleton);

        /// <summary>
        /// The skeleton the clips are played on and its hips: the source skeleton when retargeting.
        /// False for a skeleton without hips, which has no root motion.
        /// </summary>
        internal bool TryGetRootSource(out Bone[] bones, out int rootBone)
        {
            var skeleton = _boneMap != null ? _boneMap.Source : _poseRootSkeleton;
            bones = skeleton?.Bones;
            rootBone = _boneMap != null ? _boneMap.SourceRoot : _poseRootBone;
            return bones != null && rootBone >= 0;
        }

        /// <summary>
        /// A state reports the travel and turn of its clip for this update (zero when it plays in place), and with
        /// RootLift how high its clip lifts the character now.
        /// </summary>
        internal void AddRootMotion(Vector3 travel, float turned = 0f, float lift = 0f)
        {
            _layerRootMotion += travel;
            _layerRootTurn += turned;
            _layerRootLift += lift;
            _layerRootPlays = true;
        }

        internal void BeginLayerRootMotion()
        {
            _layerRootMotion = Vector3.Zero;
            _layerRootTurn = 0f;
            _layerRootLift = 0f;
            _layerRootPlays = false;
        }

        /// <summary>
        /// A layer's travel goes over that of the layers below the way its pose does at the hips:
        /// by layer weight × mask weight. An upper-body layer has no say, a full-body one takes over.
        /// </summary>
        internal void EndLayerRootMotion(AnimationLayer layer)
        {
            // A state that plays nothing lets the layers below through
            if (!_layerRootPlays) return;

            float share = layer.GetWeight(this);
            if (share > 0f && layer.Mask != null)
            {
                var skeleton = _boneMap != null ? _boneMap.Source : _poseRootSkeleton;
                int rootBone = _boneMap != null ? _boneMap.SourceRoot : _poseRootBone;
                share *= skeleton != null && rootBone >= 0 ? layer.Mask.GetWeights(skeleton).Weight[rootBone] : 0f;
            }
            if (share <= 0f) return;

            if (share >= 1f)
            {
                _frameRootMotion = _layerRootMotion;
                _frameRootTurn = _layerRootTurn;
                _frameRootLift = _layerRootLift;
            }
            else
            {
                _frameRootMotion = Vector3.Lerp(_frameRootMotion, _layerRootMotion, share);
                _frameRootTurn += (_layerRootTurn - _frameRootTurn) * share;
                _frameRootLift += (_layerRootLift - _frameRootLift) * share;
            }
        }

        private void UpdateLayers()
        {
            _frameRootMotion = Vector3.Zero;
            _frameRootTurn = 0f;
            _frameRootLift = 0f;

            foreach (AnimationLayer layer in Animation.Layers)
                layer.Update(this, Playback);

            // Into the entity's space: at the character's size, and turned the way its meshes are
            var travel = _frameRootMotion;
            float lift = _frameRootLift;
            bool flip;
            if (_boneMap != null)
            {
                travel *= _boneMap.PositionScale;
                lift *= _boneMap.PositionScale;
                flip = _boneMap.Target.FlipXZ;
            }
            else
                flip = _poseRootSkeleton != null && _poseRootSkeleton.FlipXZ;

            RootMotionDelta = flip ? new Vector3(-travel.X, travel.Y, -travel.Z) : travel;
            RootLiftHeight = lift;

            // Turning the meshes round by half a turn does not change which way a turn goes
            RootTurnDelta = _frameRootTurn;
        }

        /// <summary>
        /// Hand the animation set to the playback state. A change while playing keeps every state
        /// at the same point of its cycle under the new clips and starts the cross-fade.
        /// </summary>
        private void UpdateAnimationSet()
        {
            var set = AnimationSet;
            if (set != null && set.Base != null && set.Base != Animation)
                set = null;

            if (!_animationSetApplied)
            {
                Playback.AnimationSet = set;
                _animationSetApplied = true;
            }
            else if (set != Playback.AnimationSet)
            {
                foreach (AnimationLayer layer in Animation.Layers)
                    foreach (AnimationState state in layer.States)
                        RescaleStateTime(state, Playback.AnimationSet, set);

                Playback.PreviousAnimationSet = Playback.AnimationSet;
                Playback.AnimationSet = set;
                Playback.SetFade = 0f;
            }
            else if (Playback.SetFade < 1f)
            {
                Playback.SetFade = MathF.Min(1f, Playback.SetFade + StepDelta / AnimationSetFadeSeconds);
                if (Playback.SetFade >= 1f)
                    Playback.PreviousAnimationSet = null;
            }
        }

        private void RescaleStateTime(AnimationState state, AnimationSet from, AnimationSet to)
        {
            var oldClip = from != null ? from.Resolve(state) : state.Clip;
            var newClip = to != null ? to.Resolve(state) : state.Clip;
            if (oldClip != null && newClip != null && oldClip != newClip)
            {
                // The same point of the new clip, each counted from where its set takes it up
                float elapsed = state.GetTimeElapsed(Playback);
                if (elapsed > 0f)
                {
                    float point = AnimationState.Aligned(elapsed * oldClip.DurationSecondsInverse,
                        from != null ? from.ResolveStart(state) : state.Start,
                        to != null ? to.ResolveStart(state) : state.Start, state.Loop);
                    state.SetTimeElapsed(Playback, point * newClip.DurationSeconds);
                }
            }

            int count = state.GetStateCount();
            for (int i = 0; i < count; i++)
                RescaleStateTime(state.GetState(i), from, to);
        }

        /// <summary>
        /// The bone buffer indices this character's renderers draw with in the current frame: what
        /// a shader can tell its skin by (InstanceDescriptor.BoneBufferIdx). One per skeleton among
        /// its parts, the first four; 0 = none.
        /// </summary>
        internal Vortice.Mathematics.Int4 BoneBufferIndices()
        {
            Span<int> found = stackalloc int[4];
            int count = 0;
            foreach (var entry in _boneBuffers.Values)
            {
                if (count == found.Length) break;
                if (entry.Buffer != null) found[count++] = (int)entry.Buffer.WrittenSrvIndex;
            }
            return new Vortice.Mathematics.Int4(found[0], found[1], found[2], found[3]);
        }

        /// <summary>
        /// The matrices a Skeleton is posed into and, with <paramref name="upload"/> (a client), its bone buffer. Lazily
        /// allocated. A server asks without: it poses on the CPU alone and makes no GPU buffer.
        /// </summary>
        private BoneBufferEntry BonesOf(Skeleton skeleton, bool upload)
        {
            if (_boneBuffers.TryGetValue(skeleton, out var existing))
                return existing;

            // One element past the bones: the pose's stamp (Pose), the buffer's last element, where common.fx
            // PreviousBones finds it by the buffer's length
            int boneCount = skeleton.Bones.Length;
            var entry = new BoneBufferEntry
            {
                Buffer = upload ? new StreamingBuffer<Matrix4x4>(Engine.Device, boneCount + 1) : null,
                StagingMatrices = new Matrix4x4[boneCount + 1]
            };
            _boneBuffers[skeleton] = entry;
            return entry;
        }

        /// <summary>The skeletons posed, with their bone buffers (BodyWeather). Main thread, outside the poses.</summary>
        internal Dictionary<Skeleton, BoneBufferEntry> BoneBuffers => _boneBuffers;

        /// <summary>How wet and snowy the character is (BodyWeatherSystem); null while nobody follows it.</summary>
        internal Graphics.WeatherBody? Weather;

        public override void Destroy()
        {
            Graphics.BodyWeather.Gone(this);
            // The frames in flight still read these through the bone buffer index of this character's
            // draws. Releasing them here removed the device when many characters were deleted at once,
            // so they go to the device to release once those frames are done.
            foreach (var entry in _boneBuffers.Values)
                if (entry.Buffer != null) Engine.Device.DeferDispose(entry.Buffer);
            _boneBuffers.Clear();
        }

        /// <summary>
        /// Give the bone buffers back until the next pose makes them again: three committed upload
        /// buffers per skeleton, 64 KB each however few its bones (NPC_POPULATION_PLAN P1), for a
        /// character that sleeps far from every viewer. Its renderers must be disabled meanwhile, and
        /// the next pose is made at once whatever the character's size on screen. Main thread, outside
        /// the AnimatorSystem's update.
        /// </summary>
        public void ReleaseBuffers()
        {
            if (_boneBuffers.Count == 0) return;
            Graphics.BodyWeather.Gone(this);
            foreach (var entry in _boneBuffers.Values)
                if (entry.Buffer != null) Engine.Device.DeferDispose(entry.Buffer);
            _boneBuffers.Clear();
            foreach (var part in _parts)
                if (!part.IsDestroyed) part.BoneBufferIdx = 0;
            PosedFrame = -1;
        }

        // --- Retargeting ---

        private void InitRetargeting()
        {
            _retargetInitialized = true;
            _debugLogged = false;
            _boneMap = null;

            if (RetargetSource == null) return;

            var renderer = Entity?.GetComponentInChildren<SkinnedMeshRenderer>();
            var meshSkeleton = renderer?.Mesh?.Skeleton;
            if (meshSkeleton == null) return;
            if (RetargetSource == meshSkeleton) return;

            // Try humanoid template first, fall back to name matching
            _boneMap = HumanoidTemplate.TryMap(RetargetSource, meshSkeleton, _fingers)
                    ?? BoneMap.CreateFromNames(RetargetSource, meshSkeleton);

            Debug.Log($"[Animator] Retarget: {RetargetSource.Name} → {meshSkeleton.Name}, BoneMap created");

            // One-time: compare model-space positions of key bones
            var sb = new System.Text.StringBuilder();
            sb.AppendLine($"[BonePos] {RetargetSource.Name} → {meshSkeleton.Name}");
            for (int i = 0; i < meshSkeleton.Bones.Length; i++)
            {
                int srcIdx = _boneMap.TargetToSource[i];
                if (srcIdx < 0) continue;

                Vector3 srcPos = Vector3.Zero, dstPos = Vector3.Zero;
                if (Matrix4x4.Invert(RetargetSource.Bones[srcIdx].OffsetMatrix, out var srcInv))
                    srcPos = srcInv.Translation;
                if (Matrix4x4.Invert(meshSkeleton.Bones[i].OffsetMatrix, out var dstInv))
                    dstPos = dstInv.Translation;

                sb.AppendLine($"  dst[{i}] {meshSkeleton.BoneNames[i],-22} src=({srcPos.X,7:F2},{srcPos.Y,7:F2},{srcPos.Z,7:F2})  dst=({dstPos.X,7:F2},{dstPos.Y,7:F2},{dstPos.Z,7:F2})");
            }
            Debug.Log(sb.ToString());
        }

        /// <summary>
        /// Evaluate the source skeleton's animation to get full model-space rotations.
        /// These are accumulated from the root through all bones (including structural nodes).
        /// </summary>
        private void EvaluateSourceModelRotations()
        {
            var source = _boneMap.Source;
            int count = source.Bones.Length;

            if (_srcAnimModelRot == null || _srcAnimModelRot.Length != count)
            {
                _srcAnimModelRot = new Quaternion[count];
                _srcPose = new BonePose[count];
            }

            // A clip being looked at (Preview) is sampled as it is; the layers are left as they stand
            var preview = _previewing ? _previewClip : null;

            if (preview == null)
            {
                _sourcePoseState.RootBone = _boneMap.SourceRoot;
                PrepareLayers(_sourcePoseState, source);
            }

            for (int j = 0; j < count; j++)
            {
                var srcBone = source.Bones[j];
                BonePose blendPose = srcBone.BindPose;

                if (preview != null && _previewInPlace)
                    preview.GetBonePoseInPlace(source.Bones, _boneMap.SourceRoot, j, _previewSeconds, ref blendPose);
                else if (preview != null)
                    preview.GetBonePose(source.Bones, j, _previewSeconds, ref blendPose);
                else
                    BlendLayers(source.Bones, j, _srcAnimModelRot, ref blendPose);
                _srcPose[j] = blendPose;

                int parent = srcBone.Parent;
                _srcAnimModelRot[j] = parent >= 0
                    ? _srcAnimModelRot[parent] * blendPose.Rotation
                    : blendPose.Rotation;
            }

            if (preview == null)
                FinishLayers();
        }

        /// <summary>
        /// What one layer contributes to a pose, and what it showed last time. The first part is
        /// read once per pose instead of per bone; the rest carries a transition across frames.
        /// </summary>
        private struct LayerPose
        {
            /// <summary>Layer weight on this Animator; at 0 the layer is skipped.</summary>
            public float Weight;

            /// <summary>Mask weight per bone of the skeleton being posed; null = every bone in full.</summary>
            public float[] MaskWeights;

            /// <summary>Masked bones and their ancestors.</summary>
            public bool[] MaskChain;

            /// <summary>The layer keeps its own model-space orientation (masked, ParentInfluence below 1).</summary>
            public bool ModelSpace;
            public float ParentInfluence;

            /// <summary>The share of the layer's turn the hips take (AnimationLayer.HipsFollow), for ModelSpace.</summary>
            public float HipsFollow;

            /// <summary>The state the layer plays. A transition changes it at once; the pose follows over time.</summary>
            public AnimationState State;

            /// <summary>
            /// The clips of <see cref="State"/> for this pose, and while capturing those of
            /// <see cref="Previous"/>: resolved once, so a bone only reads keys.
            /// </summary>
            public StateSamples Samples, PreviousSamples;

            /// <summary>Progress of the running transition, 1 when settled.</summary>
            public float Fade;

            /// <summary>Seconds since the running transition started, its length, and whether it is <see cref="TransitionBlend.Inertial"/>.</summary>
            public float Elapsed, Duration;
            public bool Inertial;

            /// <summary>A transition started since the last pose: this pose records what is carried over.</summary>
            public bool Capturing;
            public int Serial;

            /// <summary>While capturing: the state the transition left, and how far the one it interrupted had come.</summary>
            public AnimationState Previous;
            public float PreviousFade, PreviousElapsed;
            public bool PreviousInertial;

            /// <summary>The layer's own model-space rotations along <see cref="MaskChain"/>, for ModelSpace.</summary>
            public Quaternion[] ModelRot;

            /// <summary>The pose the layer showed per bone, last time it was posed, and in which frame.</summary>
            public BonePose[] Last;
            public bool HasLast;
            public long LastFrame;

            /// <summary>
            /// Per bone, what the layer showed when the transition started relative to its new state.
            /// Valid once a pose has captured it for the running transition.
            /// </summary>
            public BoneOffset[] Offset;
            public bool HasOffset;

            /// <summary>
            /// An inertial transition was captured in the last pose: the rates its offsets start
            /// with are worked out in the next, once the new state has moved on by a frame.
            /// </summary>
            public bool RatesPending;

            /// <summary>How much of the layer was playing last time, and when the transition started.</summary>
            public float Coverage, FromCoverage;
        }

        /// <summary>
        /// What a transition carries over at one bone: the difference between the pose the layer
        /// showed when it started and its new state's pose, and for an inertial transition how fast
        /// that difference was changing.
        /// </summary>
        private struct BoneOffset
        {
            /// <summary>Rotation as a factor after the state's own, position and scale as differences.</summary>
            public Quaternion Rotation;
            public Vector3 Position, Scale;

            /// <summary>
            /// Inertial: the rotation as a rotation vector (axis × radians), the rate it and the
            /// position change at the start, per second, and when each comes to rest: the
            /// transition's length, or sooner where the bone already heads for the new pose so fast
            /// that it would go past it.
            /// </summary>
            public Vector3 Turn, TurnRate, PositionRate;
            public float TurnTime, PositionTime;

            /// <summary>The transition's length: scale goes in that time, starting still.</summary>
            public float Length;

            /// <summary>
            /// Until the rates are worked out (the pose after the switch): the pose the layer would
            /// have shown at the switch, with <see cref="TurnRate"/> and <see cref="PositionRate"/>
            /// holding how fast it was moving then, in the bone's own space and its parent's.
            /// </summary>
            public Quaternion FromRotation;
            public Vector3 FromPosition;

            /// <summary>Whether that motion is known; not for a pose that jumped, whose offset starts still.</summary>
            public bool Moving;
        }

        // A bone of a pose that was moving faster than this (radians a second, and lengths of the
        // skeleton a second) jumped: it was cut to, or its clip started over. Nothing of that rate is
        // carried on. The DoubleL clips turn a joint by up to about 27 rad/s (a head snapped back
        // by a hit, the toes in a run).
        private const float MaxTurnRate = 40f;
        private const float MaxPositionRate = 8f;

        private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<Skeleton, System.Runtime.CompilerServices.StrongBox<float>> s_size = new();

        /// <summary>
        /// The longest chain of a skeleton from its root, added up from the bones' own offsets: what
        /// position rates are measured by, in the units the bones' positions are in (centimetres on
        /// a rig whose root scales them down).
        /// </summary>
        private static float SizeOf(Skeleton skeleton) => s_size.GetValue(skeleton, static s =>
        {
            var bones = s.Bones;
            var chain = new float[bones.Length];
            float longest = 0f;
            for (int i = 0; i < bones.Length; i++)
            {
                float length = bones[i].BindPose.Position.Length();
                chain[i] = bones[i].Parent >= 0 ? chain[bones[i].Parent] + length : length;
                longest = MathF.Max(longest, chain[i]);
            }
            return new System.Runtime.CompilerServices.StrongBox<float>(longest > 0f ? longest : 1f);
        }).Value;

        /// <summary>
        /// The inertial decay of an offset: a quintic from <paramref name="x0"/>, moving at
        /// <paramref name="v0"/> and not speeding up or slowing down yet, to rest at zero at
        /// <paramref name="t1"/> with no speed or acceleration left. Per component it is
        /// (1-s)^3 (x0 (1 + 3s + 6s^2) + v0 t (1 + 3s)) for s = t/t1: with v0 = 0 the eased fade
        /// of smootherstep, and v0 t (1-s)^3 (1+3s) on top. Along x0 it never crosses zero as long
        /// as v0 t1 does not head back by more than 2.5 x0 (<see cref="Settle"/>).
        ///
        /// It is Bollo's inertialization (GDC 2018) with the free coefficient spent on the start
        /// instead of the end: his curve, (1-s)^4 (x0 (1+4s) + v0 t), comes to rest without jerk
        /// but leaves with an acceleration of -20 x0 / t1^2. For the 0.06-0.3 s transitions of a
        /// game at 60 frames a second that drops a fifth of the offset in the first frame of a
        /// 0.1 s transition, which shows as a jump again; this one keeps the old motion going
        /// through the first frames (RetargetLab --inertia).
        /// </summary>
        private static Vector3 Decay(Vector3 x0, Vector3 v0, float t, float t1)
        {
            if (t >= t1) return Vector3.Zero;
            if (t <= 0f) return x0;
            float s = t / t1;
            float k = 1f - s;
            return (x0 * (1f + 3f * s + 6f * s * s) + v0 * (t * (1f + 3f * s))) * (k * k * k);
        }

        /// <summary>
        /// The time a decay takes, shortened where its rate heads back towards zero faster than
        /// 2.5 x0 / t1 (the overshoot clamp of inertialization): it comes to rest sooner instead
        /// of going past.
        /// </summary>
        private static float Settle(Vector3 x0, Vector3 v0, float t1)
        {
            float along = Vector3.Dot(x0, v0);
            if (along >= 0f) return t1;
            return MathF.Min(t1, -2.5f * x0.LengthSquared() / along);
        }

        /// <summary>A rotation as axis × radians, from the quaternion as it is (the long way round when W is negative).</summary>
        private static Vector3 RotationVector(Quaternion q)
        {
            var axis = new Vector3(q.X, q.Y, q.Z);
            float sine = axis.Length();
            if (sine < 1e-7f) return axis * (q.W < 0f ? -2f : 2f);
            return axis * (2f * MathF.Atan2(sine, q.W) / sine);
        }

        private static Quaternion FromRotationVector(Vector3 v)
        {
            float angle = v.Length();
            if (angle < 1e-7f) return Quaternion.Identity;
            var (sine, cosine) = MathF.SinCos(angle * 0.5f);
            return new Quaternion(v * (sine / angle), cosine);
        }

        /// <summary>
        /// The offset a transition leaves at one bone at a time of it: what is left of the
        /// difference by the eased fade, or by the inertial decay.
        /// </summary>
        private static void ApplyOffset(in BoneOffset offset, ref BonePose pose, bool inertial, float elapsed, float remaining)
        {
            if (inertial)
            {
                var turn = Decay(offset.Turn, offset.TurnRate, elapsed, offset.TurnTime);
                if (turn != Vector3.Zero) pose.Rotation = pose.Rotation * FromRotationVector(turn);
                pose.Position += Decay(offset.Position, offset.PositionRate, elapsed, offset.PositionTime);
                pose.Scale += Decay(offset.Scale, Vector3.Zero, elapsed, offset.Length);
            }
            else
            {
                pose.Rotation = pose.Rotation * Quaternion.Lerp(Quaternion.Identity, offset.Rotation, remaining);
                pose.Position += offset.Position * remaining;
                pose.Scale += offset.Scale * remaining;
            }
        }

        /// <summary>
        /// Start an inertial offset at the switch: the difference as a rotation vector, and how
        /// fast the layer's pose was moving into the one it would show now (from the one it showed
        /// last, <paramref name="dt"/> seconds ago). The rates of the offset itself follow in
        /// <see cref="ResolveRates"/>.
        /// </summary>
        private static void BeginInertia(ref BoneOffset offset, in BonePose reference, in BonePose last, bool fresh, float dt, float duration, float size)
        {
            var rotation = offset.Rotation;
            if (rotation.W < 0f) rotation = -rotation;
            offset.Turn = RotationVector(rotation);
            offset.TurnTime = offset.PositionTime = offset.Length = duration;
            offset.FromRotation = reference.Rotation;
            offset.FromPosition = reference.Position;
            offset.TurnRate = offset.PositionRate = Vector3.Zero;
            offset.Moving = false;

            if (!fresh || dt <= 0f) return;

            var step = Quaternion.Inverse(last.Rotation) * reference.Rotation;
            if (step.W < 0f) step = -step;
            var turnRate = RotationVector(step) / dt;
            var positionRate = (reference.Position - last.Position) / dt;

            float maxPosition = MaxPositionRate * size;
            if (turnRate.LengthSquared() > MaxTurnRate * MaxTurnRate || positionRate.LengthSquared() > maxPosition * maxPosition)
                return;

            offset.TurnRate = turnRate;
            offset.PositionRate = positionRate;
            offset.Moving = true;
        }

        /// <summary>
        /// The first pose after an inertial switch, with the new state <paramref name="state"/>
        /// (sampled without the offset) moved on by <paramref name="elapsed"/>: the offset's rates
        /// are those that keep the bone going where the pose it left was heading, the pose left
        /// moving on as it was minus the new state's own motion. Where it heads back to the new
        /// pose so fast it would go past it, it comes to rest sooner (<see cref="Settle"/>).
        /// </summary>
        private static void ResolveRates(ref BoneOffset offset, in BonePose state, float elapsed, float size)
        {
            if (!offset.Moving)
            {
                offset.TurnRate = offset.PositionRate = Vector3.Zero;
                return;
            }
            offset.Moving = false;

            // Where the pose left would be by now, had it kept moving as it did
            var ahead = offset.FromRotation * FromRotationVector(offset.TurnRate * elapsed);
            var aheadPosition = offset.FromPosition + offset.PositionRate * elapsed;

            // Its difference to the new state now, on the same side of the sphere as the one at the
            // switch so the two subtract without a turn's jump
            var rotation = offset.Rotation.W < 0f ? -offset.Rotation : offset.Rotation;
            var now = Quaternion.Inverse(state.Rotation) * ahead;
            if (Quaternion.Dot(now, rotation) < 0f) now = -now;

            var turnRate = (RotationVector(now) - offset.Turn) / elapsed;
            var positionRate = (aheadPosition - state.Position - offset.Position) / elapsed;

            // The new state jumped in its first frame (its clip started over): nothing to match
            float maxPosition = 2f * MaxPositionRate * size;
            if (turnRate.LengthSquared() > 4f * MaxTurnRate * MaxTurnRate || positionRate.LengthSquared() > maxPosition * maxPosition)
            {
                offset.TurnRate = offset.PositionRate = Vector3.Zero;
                return;
            }

            // Never further away from the new state: the part of a rate that would carry the offset outward first is
            // dropped, as Bollo's inertialization drops a velocity heading away from the target. Kept, the decay grew
            // the offset before it shrank: a horse's leap handing over to the fall carried the body's pitch on for the
            // 0.4 s transition, and horse and rider swung over and back, the seat tracing a loop of 0.6 m (2026-11-29).
            turnRate = Inward(offset.Turn, turnRate);
            positionRate = Inward(offset.Position, positionRate);

            offset.TurnRate = turnRate;
            offset.PositionRate = positionRate;
            offset.TurnTime = Settle(offset.Turn, turnRate, offset.TurnTime);
            offset.PositionTime = Settle(offset.Position, positionRate, offset.PositionTime);
        }

        /// <summary>
        /// <paramref name="rate"/> without its part along <paramref name="offset"/> when that part points away from zero:
        /// an offset may only be moving back towards the new state, or across.
        /// </summary>
        private static Vector3 Inward(Vector3 offset, Vector3 rate)
        {
            float along = Vector3.Dot(offset, rate);
            if (along <= 0f) return rate;
            float size = offset.LengthSquared();
            return size > 1e-12f ? rate - offset * (along / size) : Vector3.Zero;
        }

        /// <summary>
        /// The layers of one pose. A pose is built per skeleton: the source skeleton when
        /// retargeting, otherwise each skeleton this Animator drives.
        /// </summary>
        private sealed class PoseState
        {
            public LayerPose[] Layers = Array.Empty<LayerPose>();

            /// <summary>The hips of the skeleton, -1 when it has none: clips are posed without their travel there.</summary>
            public int RootBone = -1;

            /// <summary>A skeleton without hips of its own had its root looked for by the body's (see where it is set).</summary>
            public bool NamedRoot;

            /// <summary>How far the skeleton reaches from its root (<see cref="SizeOf"/>).</summary>
            public float Size = 1f;
        }

        private PoseState _pose; // the one being built
        private readonly PoseState _sourcePoseState = new PoseState();
        private readonly Dictionary<Skeleton, PoseState> _poseStates = new();

        /// <summary>
        /// Read layer weights, masks and the current state for a pose on <paramref name="skeleton"/>.
        /// True when a layer needs the model-space rotations of the pose as it is built.
        /// </summary>
        private bool PrepareLayers(PoseState state, Skeleton skeleton)
        {
            _pose = state;
            _layerHipsTurn = 0f;
            state.Size = SizeOf(skeleton);

            var layers = Animation.Layers;
            if (state.Layers.Length != layers.Count)
                state.Layers = new LayerPose[layers.Count];

            bool anyModelSpace = false;
            var bones = skeleton.Bones;
            int boneCount = bones.Length;

            for (int i = 0; i < layers.Count; i++)
            {
                var layer = layers[i];
                ref var pose = ref state.Layers[i];

                pose.Samples ??= new StateSamples();
                pose.PreviousSamples ??= new StateSamples();
                pose.Samples.Clear();
                pose.PreviousSamples.Clear();
                pose.Samples.RootBone = state.RootBone;
                pose.PreviousSamples.RootBone = state.RootBone;
                pose.Samples.Skeleton = skeleton;
                pose.PreviousSamples.Skeleton = skeleton;
                // A piece with a skeleton of its own is lifted as the body is (its own lowest point is no hoof)
                var liftBones = state.NamedRoot && _poseRootSkeleton != null ? _poseRootSkeleton.Bones : null;
                pose.Samples.LiftBones = pose.PreviousSamples.LiftBones = liftBones;
                pose.Samples.LiftRoot = pose.PreviousSamples.LiftRoot = _poseRootBone;
                pose.Samples.WantStance = Feet != null && Feet.Active;

                pose.Weight = layer.GetWeight(this);

                var mask = pose.Weight > 0f && layer.Mask != null ? layer.Mask.GetWeights(skeleton) : null;
                pose.MaskWeights = mask?.Weight;
                pose.MaskChain = mask?.Chain;
                pose.ParentInfluence = Math.Clamp(layer.ParentInfluence, 0f, 1f);
                pose.ModelSpace = mask != null && pose.ParentInfluence < 1f;
                pose.HipsFollow = pose.ModelSpace ? Math.Clamp(layer.HipsFollow, 0f, 1f) : 0f;

                pose.State = layer.GetCurrent(Playback);
                pose.Fade = layer.GetFade(Playback);
                pose.Elapsed = layer.GetTransitionElapsed(Playback);
                pose.Duration = layer.GetTransitionLength(Playback);
                pose.Inertial = layer.GetTransitionBlend(Playback) == TransitionBlend.Inertial;

                if (pose.Last == null || pose.Last.Length != boneCount)
                {
                    pose.Last = new BonePose[boneCount];
                    pose.Offset = new BoneOffset[boneCount];
                    pose.HasLast = false;
                    pose.HasOffset = false;
                    pose.RatesPending = false;
                }

                // A layer that was switched off has nothing current to blend out of
                if (pose.Weight <= 0f)
                {
                    pose.HasLast = false;
                    pose.HasOffset = false;
                    pose.RatesPending = false;
                }

                int serial = layer.GetTransitionSerial(Playback);
                pose.Capturing = serial != pose.Serial && pose.Weight > 0f;
                pose.Serial = serial;
                if (pose.Capturing)
                {
                    // A pose that has shown nothing yet (a character's first frame) starts on the new
                    // state as it is: there is nothing on screen to blend out of.
                    pose.FromCoverage = pose.HasLast ? pose.Coverage : 1f;
                    pose.Previous = pose.HasLast ? layer.GetPrevious(Playback) : null;
                    pose.PreviousFade = pose.HasOffset ? layer.GetPreviousFade(Playback) : 1f;
                    pose.PreviousElapsed = layer.GetPreviousElapsed(Playback);
                    pose.PreviousInertial = layer.GetPreviousBlend(Playback) == TransitionBlend.Inertial;
                }

                // Which clips the bones read, at what time and with what share: the same for every
                // bone of the pose
                if (pose.Weight > 0f)
                {
                    pose.State?.Collect(bones, Playback, pose.Samples);
                    if (pose.Capturing && pose.FromCoverage > 0f)
                        pose.Previous?.Collect(bones, Playback, pose.PreviousSamples);
                }

                if (pose.ModelSpace)
                {
                    if (pose.ModelRot == null || pose.ModelRot.Length != boneCount)
                        pose.ModelRot = new Quaternion[boneCount];
                    anyModelSpace = true;
                }
            }

            return anyModelSpace;
        }

        /// <summary>Call when every bone of the pose prepared last has been blended.</summary>
        private void FinishLayers()
        {
            var layers = _pose.Layers;
            for (int i = 0; i < layers.Length; i++)
            {
                ref var layer = ref layers[i];
                if (layer.Weight <= 0f) continue;

                layer.HasLast = true;
                layer.LastFrame = Base.Time.FrameCount;
                if (layer.Capturing)
                {
                    layer.HasOffset = true;
                    layer.RatesPending = layer.Inertial && layer.Fade < 1f;
                }
                else if (layer.Elapsed > 0f || layer.Fade >= 1f)
                    layer.RatesPending = false; // worked out in this pose (BlendLayers)
                layer.Previous = null;
            }
        }

        /// <summary>
        /// Blend every layer into one bone's local pose, which comes in as its bind pose.
        ///
        /// A layer plays one state. When a transition starts, the state changes at once and the
        /// layer carries the difference between the pose it was showing and the new state's pose,
        /// which goes over the transition: by default it dies away with the motion the old pose had
        /// (inertialization: the rates are found in the pose after the switch, once the new state
        /// has moved on by a frame), or it fades out on an eased curve (<see cref="TransitionBlend"/>).
        /// Nothing of the old state is sampled any more, so a transition can be interrupted at any
        /// point: the next one blends out of whatever is on screen, motion included. A state that
        /// plays nothing stands for the layers below, so a transition to or from an empty state
        /// fades the layer out or in.
        ///
        /// The layer's pose goes on top of the result so far by layer weight × mask weight × how
        /// much of the layer is playing.
        ///
        /// A masked layer with ParentInfluence below 1 keeps its own model-space orientation: each
        /// masked bone gets the local rotation that puts it where the layer's whole pose would,
        /// under the parent the result actually has. <paramref name="modelRot"/> holds those parent
        /// rotations, filled by the caller as it walks the bones in order.
        /// </summary>
        private void BlendLayers(Bone[] bones, int boneIndex, Quaternion[] modelRot, ref BonePose blendPose)
        {
            var bone = bones[boneIndex];
            int parent = bone.Parent;
            var layers = _pose.Layers;
            BonePose pose = default;

            for (int i = 0; i < layers.Length; i++)
            {
                ref var layer = ref layers[i];
                if (layer.Weight <= 0f) continue;

                float mask = layer.MaskWeights != null ? layer.MaskWeights[boneIndex] : 1f;
                bool chainOnly = mask <= 0f;
                if (chainOnly && !(layer.ModelSpace && layer.MaskChain[boneIndex])) continue;

                bool posed = layer.Samples.Sample(bone, boneIndex, ref pose);
                float coverage = posed ? 1f : 0f;

                if (layer.Fade < 1f && (layer.Capturing || layer.HasOffset))
                {
                    ref var offset = ref layer.Offset[boneIndex];

                    if (layer.Capturing)
                    {
                        // What the layer would show this frame without the new transition: the state
                        // it left, one frame on, plus what remained of a transition it interrupts.
                        // Blending out of that instead of last frame's pose keeps the motion going
                        // through the switch. A layer whose previous state was empty held a pose.
                        bool hasReference = false;
                        BonePose reference = default;

                        if (layer.HasLast && layer.FromCoverage > 0f)
                        {
                            if (layer.PreviousSamples.Sample(bone, boneIndex, ref reference))
                            {
                                if (layer.PreviousFade < 1f)
                                {
                                    // Interrupted in the frame after it started: its rates come
                                    // from the state it led to, as they would have this frame
                                    if (layer.RatesPending && layer.PreviousInertial && layer.PreviousElapsed > 0f)
                                        ResolveRates(ref offset, reference, layer.PreviousElapsed, _pose.Size);

                                    ApplyOffset(offset, ref reference, layer.PreviousInertial, layer.PreviousElapsed, 1f - layer.PreviousFade);
                                }
                            }
                            else
                                reference = layer.Last[boneIndex];

                            hasReference = true;
                        }

                        if (posed && hasReference)
                        {
                            offset.Rotation = Quaternion.Inverse(pose.Rotation) * reference.Rotation;
                            offset.Position = reference.Position - pose.Position;
                            offset.Scale = reference.Scale - pose.Scale;

                            // Inertial: how fast the layer's pose was moving, from the pose it showed
                            // last, unless that was longer ago than the character is posed apart (the
                            // layer was not posed)
                            if (layer.Inertial)
                            {
                                long gap = Base.Time.FrameCount - layer.LastFrame;
                                BeginInertia(ref offset, reference, layer.Last[boneIndex],
                                    gap <= _poseGap, Base.Time.SmoothDelta * gap, layer.Duration, _pose.Size);
                            }
                        }
                        else
                        {
                            offset = new BoneOffset { Rotation = Quaternion.Identity };

                            // To an empty state: this is the pose held while the layer fades out
                            if (hasReference)
                                layer.Last[boneIndex] = reference;
                        }
                    }
                    else if (layer.RatesPending && layer.Elapsed > 0f)
                    {
                        if (posed) ResolveRates(ref offset, pose, layer.Elapsed, _pose.Size);
                        else offset.TurnRate = offset.PositionRate = Vector3.Zero;
                    }

                    if (posed)
                    {
                        ApplyOffset(offset, ref pose, layer.Inertial, layer.Elapsed, 1f - layer.Fade);
                        coverage = layer.FromCoverage + (1f - layer.FromCoverage) * layer.Fade;
                    }
                    else if (layer.HasLast && layer.FromCoverage > 0f)
                    {
                        // Fading out to an empty state: hold the last pose while its share goes to zero
                        pose = layer.Last[boneIndex];
                        posed = true;
                        coverage = layer.FromCoverage * (1f - layer.Fade);
                    }
                }

                layer.Coverage = coverage;

                if (posed)
                    layer.Last[boneIndex] = pose;
                else
                    pose = bone.BindPose;

                if (layer.ModelSpace)
                {
                    layer.ModelRot[boneIndex] = parent >= 0
                        ? layer.ModelRot[parent] * pose.Rotation
                        : pose.Rotation;

                    // The hips of the layer's own pose against the hips the body below has: how
                    // far the layer's upper body is turned on the legs, about the vertical. The
                    // hips come round by a share of it when the pose goes up the hierarchy.
                    if (boneIndex == _pose.RootBone && posed && layer.HipsFollow > 0f && coverage > 0f)
                    {
                        var have = parent >= 0 ? modelRot[parent] * blendPose.Rotation : blendPose.Rotation;
                        var apart = layer.ModelRot[boneIndex] * Quaternion.Inverse(have);
                        if (apart.W < 0f) apart = -apart;
                        _layerHipsTurn += 2f * MathF.Atan2(apart.Y, apart.W) * layer.HipsFollow * layer.Weight * coverage;
                    }

                    if (!chainOnly && posed)
                    {
                        var modelLocal = parent >= 0
                            ? Quaternion.Inverse(modelRot[parent]) * layer.ModelRot[boneIndex]
                            : layer.ModelRot[boneIndex];

                        pose.Rotation = layer.ParentInfluence > 0f
                            ? Quaternion.Lerp(modelLocal, pose.Rotation, layer.ParentInfluence)
                            : modelLocal;
                    }
                }

                if (chainOnly || !posed) continue;

                float factor = layer.Weight * mask * coverage;
                if (factor >= 1f)
                    blendPose = pose;
                else if (factor > 0f)
                {
                    blendPose.Position = Vector3.Lerp(blendPose.Position, pose.Position, factor);
                    blendPose.Scale = Vector3.Lerp(blendPose.Scale, pose.Scale, factor);
                    blendPose.Rotation = Quaternion.Lerp(blendPose.Rotation, pose.Rotation, factor);
                }
            }
        }

        /// <summary>
        /// Compute retargeted rotations via BoneMap (world-space offset method).
        /// </summary>
        private void ComputeRetargetedRotations(Bone[] skeleton)
        {
            int count = skeleton.Length;

            if (_retargetedLocalRot == null || _retargetedLocalRot.Length != count)
            {
                _retargetedLocalRot = new Quaternion[count];
                _retargetedModelRot = new Quaternion[count];
            }

            _boneMap.Retarget(_srcAnimModelRot, _retargetedLocalRot, _retargetedModelRot);

            // One-time debug: trace arm bone directions
            if (!_debugLogged)
            {
                _debugLogged = true;
                var builder = new System.Text.StringBuilder();
                builder.AppendLine($"[RetargetDiag] {_boneMap.Target.Name}");
                for (int i = 0; i < count; i++)
                {
                    int srcIdx2 = _boneMap.TargetToSource[i];
                    if (srcIdx2 < 0) continue;

                    var srcBoneDir = _boneMap.SrcBoneDir[i];
                    var dstBoneDir = _boneMap.DstBoneDir[i];

                    // Where does the source bone point during animation?
                    var srcDelta2 = _srcAnimModelRot[srcIdx2] *
                                    Quaternion.Inverse(_boneMap.SrcBindModelRot[srcIdx2]);
                    var srcAnimDir = Vector3.Transform(srcBoneDir, srcDelta2);

                    // Where does our retargeted bone point?
                    var retargetedModel2 = _retargetedModelRot[i];
                    var retDelta = retargetedModel2 * Quaternion.Inverse(_boneMap.DstBindModelRot[i]);
                    var retDir = Vector3.Transform(dstBoneDir, retDelta);

                    // How far off is the retargeted direction from the source's direction?
                    float dirError = MathF.Acos(Math.Clamp(Vector3.Dot(
                        Vector3.Normalize(srcAnimDir), Vector3.Normalize(retDir)), -1, 1)) * 180f / MathF.PI;

                    if (dirError > 5f)
                        builder.AppendLine($"  [{i}] {skeleton[i].Name,-22} " +
                            $"srcAnimDir=({srcAnimDir.X,6:F2},{srcAnimDir.Y,6:F2},{srcAnimDir.Z,6:F2}) " +
                            $"retDir=({retDir.X,6:F2},{retDir.Y,6:F2},{retDir.Z,6:F2}) " +
                            $"error={dirError:F1}°");
                }
                Debug.Log(builder.ToString());
            }
        }

        /// <summary>
        /// The skinning matrices of one skeleton for the current animation state.
        /// </summary>
        public void GetPose(Skeleton target, Matrix4x4[] bones) => GetPose(target, bones, skinning: true);

        /// <summary>
        /// The pose of one skeleton for the current animation state. <paramref name="skinning"/> false (a server, which
        /// draws nothing) stops at the bones in model space, kept for whatever reads them (<see cref="TryGetBoneFrame"/>),
        /// and leaves <paramref name="bones"/> so, without the skinning matrices a GPU would draw with.
        /// </summary>
        internal void GetPose(Skeleton target, Matrix4x4[] bones, bool skinning)
        {
            Bone[] skeleton = target.Bones;
            bool flipXZ = target.FlipXZ;
            int count = skeleton.Length;

            // For retargeted characters: evaluate source skeleton and compute
            // retargeted rotations via model-space approach with direction correction.
            if (_boneMap != null)
            {
                // The source pose carries transition state from frame to frame: build it once per
                // update, also when this Animator drives more than one target skeleton.
                if (!_sourceEvaluated)
                {
                    EvaluateSourceModelRotations();
                    _sourceEvaluated = true;
                }

                ComputeRetargetedRotations(skeleton);
                _trackPoseModelRot = false;

                // What the graph or the set on it asks of the fingers, blended while a set is swapped
                float current = Playback.AnimationSet?.FingerWeight ?? Animation.FingerWeight;
                if (Playback.SetFade < 1f)
                {
                    float previous = Playback.PreviousAnimationSet?.FingerWeight ?? Animation.FingerWeight;
                    current = previous + (current - previous) * Playback.SetFade;
                }
                _poseFingerWeight = Math.Clamp(current * FingerWeight, 0f, 1f);
            }
            else
            {
                if (!_poseStates.TryGetValue(target, out var state))
                {
                    _poseStates[target] = state = new PoseState { RootBone = HipsOf(target) };
                    if (_poseRootSkeleton == null && state.RootBone >= 0)
                    {
                        _poseRootSkeleton = target;
                        _poseRootBone = state.RootBone;
                    }
                }

                // A piece skinned to a skeleton of its own that holds only the bones it needs (Horse Animset Pro's
                // mane and tail come from files of their own: the tail's is CG, Pelvis and five tail bones) has no
                // feet to find its hips by. It travels by the bone named as the body's root, or a clip played in
                // place leaves it behind: the gallop carried the tail off 2 m ahead of the horse (2026-11-29). Looked
                // for once, as soon as the body's skeleton has been posed.
                if (state.RootBone < 0 && !state.NamedRoot && _poseRootSkeleton != null && _poseRootSkeleton != target)
                {
                    state.NamedRoot = true;
                    state.RootBone = target.FindBone(_poseRootSkeleton.BoneNames[_poseRootBone]);
                }

                // Without retargeting the pose is blended on this skeleton directly: track its
                // model-space rotations when a masked layer keeps its own orientation.
                _poseBones = skeleton;
                _poseBonesRoot = state.RootBone;
                _trackPoseModelRot = !_previewing && PrepareLayers(state, target);
                if (_trackPoseModelRot && (_poseModelRot == null || _poseModelRot.Length != count))
                    _poseModelRot = new Quaternion[count];
            }

            for (int i = 0; i < count; i++)
                BlendBone(i, skeleton[i], out bones[i]);

            if (_boneMap == null && !_previewing)
                FinishLayers();

            // Feet on the ground: the pelvis lowered as the pose goes up the hierarchy, by what the
            // last pose found it needs, and the legs moved at the end
            var feet = Feet;
            var legs = feet != null && feet.Active && !_previewing ? LegChain.Of(target) : null;
            int pelvis = legs != null ? legs.Hips : -1;

            // Up the hierarchy into model space. Where the upper body or the head is asked to face
            // another way, the bones of the spine and neck are turned as they are reached, each by
            // its share: what hangs on them comes round with them.
            //
            // The hips take a share of a turn to the side: of the aim's (TorsoAimHips) and of what a
            // masked layer is turned by against the legs (AnimationLayer.HipsFollow). The thighs
            // turn back by as much, so the legs stay where they are, and the spine turns by that
            // much less along its length, so the shoulders end up where they would anyway.
            var torsoAim = TorsoAim;
            var headLook = HeadLook;
            float hipsTurn = Math.Clamp(torsoAim.X * Math.Clamp(TorsoAimHips, 0f, 1f) + _layerHipsTurn, -MaxHipsTurn, MaxHipsTurn);
            var aim = torsoAim != Vector2.Zero || headLook != Vector2.Zero || hipsTurn != 0f ? AimChainOf(target) : null;
            if (aim != null && aim.Hips < 0) hipsTurn = 0f;
            float aimedYaw = 0f;

            for (int i = 0; i < count; i++)
            {
                if (skeleton[i].Parent > -1)
                    bones[i] = bones[i] * bones[skeleton[i].Parent];

                if (i == pelvis) bones[i].M42 += feet.Drop;

                if (aim == null) continue;

                if (hipsTurn != 0f)
                {
                    if (i == aim.Hips)
                    {
                        TurnInModelSpace(ref bones[i], hipsTurn, 0f, 0f, flipXZ);
                        aimedYaw += hipsTurn;
                        continue;
                    }
                    if (i == aim.LeftLeg || i == aim.RightLeg)
                    {
                        TurnInModelSpace(ref bones[i], -hipsTurn, 0f, 0f, flipXZ);
                        continue;
                    }
                }

                float torso = aim.Torso[i], head = aim.Head[i];
                if (torso == 0f && head == 0f) continue;

                float yaw = (torsoAim.X - hipsTurn) * torso + headLook.X * head;
                float pitch = torsoAim.Y * torso + headLook.Y * head;
                TurnInModelSpace(ref bones[i], yaw, pitch, aimedYaw, flipXZ);
                aimedYaw += yaw;
            }

            // The skeleton the character itself is posed on (the one it is retargeted to, or the
            // first with hips)
            bool own = ReferenceEquals(target, _boneMap != null ? _boneMap.Target : _poseRootSkeleton ?? target);

            if (legs != null)
            {
                ReadStance(_boneMap != null ? _boneMap.Source : target, out float leftDown, out float rightDown);
                feet.Solve(legs, bones, flipXZ, leftDown, rightDown, own, Base.Time.SmoothDelta * _poseGap);
            }

            // Fallen as a body: the parts' bones lie as the ragdoll does, before anything reads the pose
            var ragdoll = Ragdoll;
            if (ragdoll != null && ragdoll.Posing && !_previewing) ragdoll.Apply(target, bones);

            OnPostHierarchy?.Invoke(skeleton, bones);

            // For TryGetBonePose
            if (_keepBonePoses && own)
            {
                // The pose kept until now becomes the one before it, with where the entity was and when (BodyMotion)
                (_previousBonePoses, _bonePoses) = (_bonePoses, _previousBonePoses);
                _previousPoseWorld = _poseWorld;
                _previousPoseTime = _poseTime;
                _poseWorld = _nextPoseWorld;
                _poseTime = _nextPoseTime;

                var kept = _bonePoses;
                if (kept == null || kept.Length != count) kept = new Matrix4x4[count];
                Array.Copy(bones, kept, count);
                _bonePoses = kept;
                _bonePoseSkeleton = target;
            }

            if (!skinning) return;
            for (int i = 0; i < count; i++)
            {
                var m = skeleton[i].OffsetMatrix * bones[i];
                if (flipXZ) m = ConjugateFlipXZ(m);
                bones[i] = Matrix4x4.Transpose(m);
            }
        }

        /// <summary>
        /// Conjugate a matrix by F = diag(-1,1,-1,1): F * M * F.
        /// Converts bone matrices from Assimp LH space to match -X/-Z flipped mesh vertices.
        /// </summary>
        private static Matrix4x4 ConjugateFlipXZ(Matrix4x4 m)
        {
            return new Matrix4x4(
                 m.M11, -m.M12,  m.M13, -m.M14,
                -m.M21,  m.M22, -m.M23,  m.M24,
                 m.M31, -m.M32,  m.M33, -m.M34,
                -m.M41,  m.M42, -m.M43,  m.M44
            );
        }

        private void BlendBone(int boneIndex, Bone bone, out Matrix4x4 matrix)
        {
            BonePose blendPose;

            if (_boneMap != null)
            {
                // Retargeted: the layers were blended on the source skeleton (the clips name its
                // bones) in EvaluateSourceModelRotations; take that bone's result.
                int sourceBoneIndex = _boneMap.TargetToSource[boneIndex];
                if (sourceBoneIndex < 0)
                {
                    // Unmapped bone — hold bind pose
                    var bp = bone.BindPose;
                    matrix = Matrix4x4.CreateScale(bp.Scale)
                           * Matrix4x4.CreateFromQuaternion(bp.Rotation)
                           * Matrix4x4.CreateTranslation(bp.Position);
                    return;
                }

                blendPose = _srcPose[sourceBoneIndex];

                // Use the precomputed model-space retarget rotation
                blendPose.Rotation = _retargetedLocalRot[boneIndex];

                // Fingers can follow in part: each joint between its bind pose and the clip's
                if (_poseFingerWeight < 1f && _boneMap.TargetIsFinger != null && _boneMap.TargetIsFinger[boneIndex])
                    blendPose.Rotation = Quaternion.Lerp(bone.BindPose.Rotation, blendPose.Rotation, _poseFingerWeight);

                // Scale: the target's own, times what the clip does to the source bone's. A rig's
                // bind scale is its own business (unit conversions sit there), not the source's.
                blendPose.Scale = bone.BindPose.Scale * blendPose.Scale
                                / _boneMap.Source.Bones[sourceBoneIndex].BindPose.Scale;

                // Position: transfer root delta, keep bind for all others
                if (sourceBoneIndex == _boneMap.SourceRoot)
                {
                    // Root delta goes through source-parent space → model space →
                    // height scale → target-parent space (handles unit/axis mismatch)
                    var srcDelta = blendPose.Position - _boneMap.Source.Bones[sourceBoneIndex].BindPose.Position;
                    blendPose.Position = bone.BindPose.Position
                        + Vector3.TransformNormal(srcDelta, _boneMap.RootDeltaTransform);
                }
                else
                {
                    blendPose.Position = bone.BindPose.Position;
                }
            }
            else
            {
                blendPose = bone.BindPose;
                if (_previewing && _previewInPlace)
                    _previewClip.GetBonePoseInPlace(_poseBones, _poseBonesRoot, boneIndex, _previewSeconds, ref blendPose);
                else if (_previewing)
                    _previewClip.GetBonePose(_poseBones, boneIndex, _previewSeconds, ref blendPose);
                else
                    BlendLayers(_poseBones, boneIndex, _poseModelRot, ref blendPose);

                if (_trackPoseModelRot)
                {
                    _poseModelRot[boneIndex] = bone.Parent >= 0
                        ? _poseModelRot[bone.Parent] * blendPose.Rotation
                        : blendPose.Rotation;
                }
            }

            var scale = Matrix4x4.CreateScale(blendPose.Scale);
            var rotation = Matrix4x4.CreateFromQuaternion(blendPose.Rotation);
            var translation = Matrix4x4.CreateTranslation(blendPose.Position);
            matrix = scale * rotation * translation;
        }
    }
}
