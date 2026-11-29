using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Numerics;
using Freefall.Components;

namespace Freefall.Animation
{
    /// <summary>
    /// Represents a single animation state with a clip and playback settings.
    /// All mutable playback state (time, weight) lives in AnimationPlayback.
    /// </summary>
    [Serializable]
    public class AnimationState
    {
        [Browsable(false)]
        public int ID;

        [Browsable(false)]
        public Vector2 Position;

        public string Name;
        public AnimationClip Clip;
        public float Speed = 1f;

        /// <summary>
        /// The name of a float parameter of the graph that multiplies Speed, so a character plays
        /// this state faster or slower than another (a quicker worker's swings). A parameter the
        /// graph does not have counts as 1. Empty = Speed alone.
        /// </summary>
        public string SpeedParameter = string.Empty;

        public bool Loop;

        /// <summary>
        /// Where the clip is taken up when the state is entered, as a fraction of its length.
        /// A one-shot skips what comes before (a stop clip that begins with a stretch of plain
        /// walking). A loop begins its cycle there, which lines up clips whose first frames are
        /// on different feet: the clips of a blend tree share their cycle counted from here.
        /// An animation set brings its own value with each clip it replaces.
        /// </summary>
        public float Start;

        /// <summary>
        /// Where the state hands over, as a fraction of its clip's length: a transition by exit
        /// time leaves here at the latest, whatever its own exit time says. For a one-shot that
        /// runs into a loop (a landing that walks on) and whose clip differs between animation
        /// sets: one set's clip reaches the point of the stride the loop begins with at its end,
        /// another's half a stride earlier, and the graph has one transition for both. An
        /// animation set brings its own value with each clip it replaces. 1: at the exit time.
        /// </summary>
        public float End = 1f;

        /// <summary>
        /// Play the clip left for right: every bone takes the pose of its counterpart on the other
        /// side, turned over, and the travel and turn go the other way. A stop made for one foot
        /// then serves the other. On a blend tree this covers its children, and the tree reads
        /// its sideways parameter the other way round, so that the clip for going left, mirrored,
        /// is the one that plays for going right.
        /// </summary>
        public bool Mirror;

        /// <summary>
        /// For a clip that takes over from a loop (a stop): the point of that loop's cycle, counted
        /// from the loop's own <see cref="Start"/>, at which this clip continues it, when played
        /// as it is and when played mirrored. Negative: not known. A blend tree with
        /// <see cref="AnimationBlendTree.MirrorByPhase"/> picks by these whichever way round is
        /// nearer to where the character is in its stride.
        /// </summary>
        public float Phase = -1f;
        public float MirrorPhase = -1f;

        /// <summary>
        /// The clip's travel over the ground moves the character: it is reported through
        /// <c>Animator.RootMotionDelta</c> for whoever moves it to apply. Off, the state plays in
        /// place and the travel is dropped. Either way the travel is not in the pose, unless
        /// <see cref="TravelInPose"/> leaves it there. On a blend tree this covers its children.
        /// </summary>
        public bool RootMotion;

        /// <summary>
        /// The clip turns the character: a clip that ends facing another way (a turn on the spot,
        /// a start that swings round) has the turning of its hips taken out of the pose and
        /// reported through <c>Animator.RootTurnDelta</c> for whoever moves the character to
        /// apply. Off, the body turns inside the character and comes back when the clip is over.
        /// On a blend tree this covers its children.
        /// </summary>
        public bool RootTurn;

        /// <summary>
        /// The clip leaves the ground (a jump, a fall, a landing): how far its lowest point is
        /// above the ground is taken out of the pose, which then keeps that point where the
        /// character stands, and whoever moves the character decides how high it is. Off, a
        /// jump clip rises inside the character on top of the character's own jump. Nothing is
        /// reported for it. On a blend tree this covers its children.
        /// </summary>
        public bool RootLift;

        /// <summary>
        /// The clip plays as its file has it: its travel over the ground stays in the pose, so the
        /// body moves off the spot the character stands on while the character itself stays where
        /// it is. For clips that belong to a place and to each other there: sitting down onto a
        /// seat behind, the idle on it and getting up again all count from the same spot, and with
        /// the travel taken out of the two that have some, the body slides where one hands over
        /// to the next. Nothing is reported, and <see cref="RootMotion"/>, <see cref="RootTurn"/>
        /// and <see cref="RootLift"/> have no say. The state's own clip only: the children of a
        /// blend tree each have their own.
        /// </summary>
        public bool TravelInPose;

        /// <summary>
        /// Play the clip from its end to its beginning: a stand-up as a sit-down. Everything that
        /// counts time goes by how far the state is through playing it, as for a clip played
        /// forwards: <see cref="Start"/> is where the way back is taken up (0.55 leaves out the
        /// last 55% of the clip as its file has it), exit times and curves likewise. Marked events
        /// are reported where the way back passes them; feet coming down are not, and neither
        /// travel nor turn. The state's own clip only: the children of a blend tree each have
        /// their own.
        /// </summary>
        public bool Reverse;

        /// <summary>
        /// Moves the body by a fixed amount: added to where the clip has the hips, in the model
        /// space and the units of the skeleton the clip is played on (the rig it was made for,
        /// as its file has it; on a retargeted character it is scaled and turned with the rest).
        /// For a clip made around another spot than its neighbours: a seated idle whose hips are
        /// 20 cm from where the way down leaves them. With <see cref="TravelInPose"/> the clips
        /// of one place then agree, and the character itself need not be moved between them.
        /// The state's own clip only: the children of a blend tree each have their own.
        /// </summary>
        public Vector3 Offset;

        public List<AnimationCurve> Curves = new List<AnimationCurve>();

        public virtual AnimationClip GetDominantClip() => Clip;

        /// <summary>The clip this state plays on one Animator: its animation set's override, or <see cref="Clip"/>.</summary>
        public AnimationClip GetClip(AnimationPlayback pb) => pb.ClipOf(this);

        // --- Playback accessors (read from blackboard) ---

        public float GetTimeElapsed(AnimationPlayback pb) => pb.Get(PK.State(ID, PK.Time));

        /// <summary>Where the state's clip stands, in seconds.</summary>
        public void SetTimeElapsed(AnimationPlayback pb, float value) => pb.Set(PK.State(ID, PK.Time), value);

        /// <summary>
        /// Start the state over: its clip is taken up at <see cref="Start"/>. A blend tree starts
        /// every child over, so a tree of one-shots can play again.
        /// </summary>
        /// <param name="fromPhase">Where the state that is left stands in its cycle (<see cref="GetPhase"/>), negative when it has none.</param>
        internal virtual void Enter(Animator animator, AnimationPlayback pb, float fromPhase)
        {
            var clip = pb.ClipOf(this);
            SetTimeElapsed(pb, clip != null ? clip.DurationSeconds * Math.Clamp(pb.StartOf(this), 0f, 1f) : 0f);
            pb.Set(PK.State(ID, PK.Entered), 1);
        }

        /// <summary>
        /// A loop taken up at a point of its cycle of its own, <paramref name="phase"/> (0..1) past
        /// its <see cref="Start"/>: a character that comes into being idles out of step with the
        /// next (<see cref="Animator.Variation"/>). A one-shot stays where it is.
        /// </summary>
        internal virtual void Scatter(AnimationPlayback pb, float phase)
        {
            var clip = pb.ClipOf(this);
            if (!Loop || clip == null) return;
            float at = Math.Clamp(pb.StartOf(this), 0f, 1f) + phase;
            SetTimeElapsed(pb, clip.DurationSeconds * (at - MathF.Floor(at)));
        }

        /// <summary>Whether the state plays left for right on one Animator: its own flag, turned round by a choice made when it was entered.</summary>
        internal bool IsMirrored(AnimationPlayback pb) => Mirror != pb.GetBool(PK.State(ID, PK.Mirrored));

        /// <summary>
        /// Where the state stands in its cycle, 0..1 counted from where its clip is taken up;
        /// negative when it plays nothing. A blend tree answers with its heaviest child.
        /// </summary>
        internal virtual float GetPhase(AnimationPlayback pb)
        {
            var clip = pb.ClipOf(this);
            if (clip == null) return -1f;

            float phase = GetTimeElapsed(pb) * clip.DurationSecondsInverse - pb.StartOf(this);
            return phase - MathF.Floor(phase);
        }

        /// <summary>
        /// The point of a clip (0..1) that goes with a point of another, each counted from its own
        /// start: loops are at the same point of the cycle they share, one-shots as far through
        /// what they have left to play.
        /// </summary>
        internal static float Aligned(float time, float start, float otherStart, bool loop)
        {
            if (start == otherStart) return time;

            if (loop)
            {
                float shifted = time - start + otherStart;
                return shifted - MathF.Floor(shifted);
            }

            float left = 1f - start;
            float done = left > 1e-5f ? Math.Clamp((time - start) / left, 0f, 1f) : 1f;
            return otherStart + done * (1f - otherStart);
        }

        public float GetWeight(AnimationPlayback pb) => pb.Get(PK.State(ID, PK.Weight));

        public void SetWeight(AnimationPlayback pb, float value) => pb.Set(PK.State(ID, PK.Weight), value);

        /// <summary>
        /// How far the state is through its clip, 0 to 1. Transitions without conditions leave at
        /// their exit time by this. A blend tree answers with the child that carries most weight.
        /// </summary>
        public virtual float GetTimeNormalized(AnimationPlayback pb)
        {
            var clip = pb.ClipOf(this);
            if (clip == null) return 0;
            return GetTimeElapsed(pb) * clip.DurationSecondsInverse;
        }

        public void SetTimeNormalized(AnimationPlayback pb, float value)
        {
            var clip = pb.ClipOf(this);
            if (clip == null) return;
            SetTimeElapsed(pb, clip.DurationSeconds * Math.Clamp(value, 0, 1));
        }

        /// <summary>Whether the state has a clip to play on one Animator (a blend tree: any of its children).</summary>
        internal virtual bool Plays(AnimationPlayback pb) => pb.ClipOf(this) != null;

        public virtual int GetStateCount() => 0;
        public virtual AnimationState GetState(int index) => this;

        public virtual void Update(Animator animator, AnimationPlayback pb, bool fireEvents = true)
        {
            float before = GetTimeElapsed(pb);
            int wraps = Advance(animator, pb, fireEvents, 1f, IsMirrored(pb));

            // The frame a transition leaves this state it is moved on once more, without effects
            if (wraps >= 0 && fireEvents)
            {
                Vector3 travel = Vector3.Zero;
                float turned = 0f;
                if ((RootMotion || RootTurn) && !TravelInPose && !Reverse)
                {
                    RootStep(animator, pb, before, GetTimeElapsed(pb), wraps, RootTurn, out travel, out turned);
                    if (IsMirrored(pb))
                    {
                        travel.X = -travel.X;
                        turned = -turned;
                    }
                }

                // The lift taken out of the pose (RootLift), and with RootMotion its rise or fall as the travel's
                // height: root motion carries the leap up and down, as Unity's does
                float lift = 0f;
                if (RootLift && !TravelInPose && !Reverse)
                {
                    lift = LiftAt(animator, pb, GetTimeElapsed(pb));
                    if (RootMotion) travel.Y = lift - LiftAt(animator, pb, before);
                }

                animator.AddRootMotion(RootMotion ? travel : Vector3.Zero, turned, lift);
            }
        }

        /// <summary>
        /// The travel over the ground and the turn of this state's clip between two of its times,
        /// in the model space of the skeleton the Animator takes root motion from. With
        /// <paramref name="turning"/> the travel is in the heading the character has by then.
        /// </summary>
        internal void RootStep(Animator animator, AnimationPlayback pb, float fromSeconds, float toSeconds, int wraps,
            bool turning, out Vector3 travel, out float turned)
        {
            travel = Vector3.Zero;
            turned = 0f;

            var clip = pb.ClipOf(this);
            if (clip == null || !animator.TryGetRootSource(out var bones, out int rootBone)) return;

            clip.GetRootMotion(bones, rootBone)
                .Step(clip.TicksAt(fromSeconds), clip.TicksAt(toSeconds), wraps, turning, out travel, out turned);
        }

        /// <summary>How high this state's clip lifts the character at a time of it (seconds), on the root motion's skeleton.</summary>
        internal float LiftAt(Animator animator, AnimationPlayback pb, float seconds)
        {
            var clip = pb.ClipOf(this);
            if (clip == null || !animator.TryGetRootSource(out var bones, out int rootBone)) return 0f;
            return clip.LiftAt(bones, rootBone, clip.TicksAt(seconds));
        }

        /// <summary>
        /// Advance this state's clip. <paramref name="rate"/> scales its own speed: a blend tree
        /// plays its children at the blended pace instead of each at its own. Returns how often
        /// the clip started over, or -1 when the state plays no clip.
        /// </summary>
        /// <param name="mirrored">Whether the clip is played left for right: the events it passes are reported that way round.</param>
        internal int Advance(Animator animator, AnimationPlayback pb, bool fireEvents, float rate, bool mirrored)
        {
            var clip = pb.ClipOf(this);
            if (clip == null) return -1;

            float before = GetTimeElapsed(pb);
            float timeElapsed = before;
            float step = (animator?.StepDelta ?? Base.Time.SmoothDelta) * Speed * rate * (animator?.SpeedFactor(SpeedParameter) ?? 1f)
                         * (animator?.PlaySpeed ?? 1f);
            int wraps = 0;

            if (Loop)
            {
                timeElapsed += step;

                if (timeElapsed > clip.DurationSeconds)
                {
                    wraps = (int)(timeElapsed * clip.DurationSecondsInverse);
                    timeElapsed %= clip.DurationSeconds;
                }
            }
            else if (timeElapsed < clip.DurationSeconds)
            {
                timeElapsed = MathF.Min(timeElapsed + step, clip.DurationSeconds);
            }

            SetTimeElapsed(pb, timeElapsed);

            if (fireEvents)
            {
                long entered = PK.State(ID, PK.Entered);
                bool first = pb.GetBool(entered);
                if (first) pb.Set(entered, 0);

                PassEvents(clip, animator, before * clip.DurationSecondsInverse, timeElapsed * clip.DurationSecondsInverse,
                    wraps > 0, first, mirrored);
            }

            foreach (var curve in Curves)
            {
                float value = curve.Evaluate(GetTimeNormalized(pb));
                animator.SetParam(curve.TargetParameter, value);
            }

            return wraps;
        }

        /// <summary>
        /// Report what lies on the stretch of the clip that this update played: the events marked
        /// on it and, for an Animator that wants them, the feet coming down. Going by the stretch
        /// and not by a mark per event means that each is reported once however the state was
        /// come by: taken up part-way, played to its end, left and entered again, or made the
        /// heaviest child of a blend tree in the middle of its cycle.
        /// </summary>
        private void PassEvents(AnimationClip clip, Animator animator, float from, float to, bool wrapped, bool first, bool mirrored)
        {
            var events = clip.Events;
            if (events != null)
            {
                for (int i = 0; i < events.Count; i++)
                {
                    var evt = events[i];
                    if (evt == null || !Passed(Reverse ? 1f - evt.Time : evt.Time, from, to, wrapped, first)) continue;

                    var bone = evt.Bone;
                    if (mirrored && bone.HasValue) bone = HumanoidSides.Other(bone.Value);
                    animator.ReportEvent(this, clip, evt.Name, bone, 1f);
                }
            }

            // Played backwards, a foot coming down is a foot leaving the ground
            if (!Reverse && animator.FootfallEvents && animator.TryGetClipSkeleton(out var skeleton))
            {
                var footfalls = clip.GetFootfalls(skeleton);
                for (int i = 0; i < footfalls.Length; i++)
                {
                    ref readonly var fall = ref footfalls[i];
                    if (!Passed(fall.Time, from, to, wrapped, first)) continue;

                    bool left = fall.Left != mirrored;
                    animator.ReportEvent(this, clip, AnimationEvent.Footfall, left ? HumanoidBone.LeftFoot : HumanoidBone.RightFoot, fall.Strength);
                }
            }
        }

        // Whether a point of the clip lies on the stretch played: after where it stood, up to where
        // it stands now. The point a state is taken up at counts on its first update; a loop that
        // started over has played to its end and on from its beginning.
        private static bool Passed(float time, float from, float to, bool wrapped, bool first)
        {
            if (wrapped) return time > from || time <= to;
            return time <= to && (time > from || (first && time >= from));
        }

        /// <summary>
        /// Adds this state's clip to the samples of a pose on <paramref name="bones"/>, at the time
        /// the state has reached. While the Animator's animation set is being swapped, the sample
        /// also carries the clip the old set had here, taken at the same point of its cycle.
        /// False when the state plays no clip.
        /// </summary>
        internal bool CollectClip(Bone[] bones, AnimationPlayback pb, StateSamples samples, float share, bool turning, bool lifting, bool mirrored)
        {
            var clip = pb.ClipOf(this);
            if (clip == null) return false;

            float time = GetTimeElapsed(pb);

            // With no root bone a clip hands out its own channels: the travel stays in them
            int rootBone = TravelInPose ? -1 : samples.RootBone;

            ref var sample = ref samples.Add();
            sample.Mirror = mirrored && samples.Skeleton != null ? MirrorMap.Of(samples.Skeleton) : null;
            sample.MirrorLegsOnly = mirrored && pb.AnimationSet != null && pb.AnimationSet.MirrorLegsOnly;
            var liftFrom = lifting && samples.LiftBones != null ? clip.LiftCurve(samples.LiftBones, samples.LiftRoot) : null;
            sample.Channels = clip.ChannelsFor(bones, rootBone, turning, lifting, liftFrom);
            sample.Ticks = clip.TicksAt(Reverse ? MathF.Max(0f, clip.DurationSeconds - time) : time);
            sample.Share = share;
            sample.PreviousChannels = null;
            sample.Stance = samples.WantStance && samples.Skeleton != null ? clip.GetStance(samples.Skeleton) : null;
            sample.Point = clip.Duration > 0f ? sample.Ticks / clip.Duration : 0f;

            // A slot of the samples is used again and again: both are set every time
            sample.ShiftBone = -1;
            sample.Shift = default;
            if (Offset != Vector3.Zero && samples.RootBone >= 0)
            {
                sample.ShiftBone = samples.RootBone;
                sample.Shift = IntoParentSpace(bones, samples.RootBone, Offset);
            }

            if (pb.SetFade < 1f)
            {
                var previous = pb.PreviousClipOf(this);
                if (previous != null && previous != clip)
                {
                    float point = Aligned(time * clip.DurationSecondsInverse, pb.StartOf(this), pb.PreviousStartOf(this), Loop);
                    if (Reverse) point = 1f - point;
                    sample.PreviousChannels = previous.ChannelsFor(bones, rootBone, turning, lifting,
                        lifting && samples.LiftBones != null ? previous.LiftCurve(samples.LiftBones, samples.LiftRoot) : null);
                    sample.PreviousTicks = previous.TicksAt(point * previous.DurationSeconds);
                    sample.SetFade = pb.SetFade;
                }
            }

            return true;
        }

        // A direction in model space as the parent of a bone sees it, going by the bind pose of
        // what is above the bone: a bone's position keys are in its parent's space.
        private static Vector3 IntoParentSpace(Bone[] bones, int bone, Vector3 direction)
        {
            var above = Matrix4x4.Identity;
            for (int parent = bones[bone].Parent; parent >= 0; parent = bones[parent].Parent)
            {
                var bind = bones[parent].BindPose;
                above *= Matrix4x4.CreateScale(bind.Scale)
                       * Matrix4x4.CreateFromQuaternion(bind.Rotation)
                       * Matrix4x4.CreateTranslation(bind.Position);
            }

            return Matrix4x4.Invert(above, out var toParent) ? Vector3.TransformNormal(direction, toParent) : direction;
        }

        /// <summary>
        /// Adds what this state plays to the samples of a pose: its clip, or for a blend tree its
        /// weighted children. Adds nothing when it plays nothing. Called once per pose; the bones
        /// then read <see cref="StateSamples.Sample"/>.
        /// </summary>
        internal virtual void Collect(Bone[] bones, AnimationPlayback pb, StateSamples samples)
            => CollectClip(bones, pb, samples, 1f, RootTurn, RootLift, IsMirrored(pb));
    }
}
