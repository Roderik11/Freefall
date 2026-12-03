using System;
using System.Collections.Generic;

namespace Freefall.Base
{
    /// <summary>
    /// A script component that keeps what it built across a script hot reload while its code did not change (see
    /// <see cref="ScriptReload"/>): the reload moves it onto the new build without Destroy() and without Early()/Awake(),
    /// so a rock dress, a wall or a street is not built again for an edit to some other script (user, 2026-12-02: "its so
    /// stupid that the whole world regenerates when you make one change ... the rock dresser reruns the whole world too").
    ///
    /// What moves to the new instance: its serialized members (as for every script component); its other fields of engine
    /// types (meshes, outlines, lists of points), since the type's code is the same and so are its fields; fields holding
    /// another script component, pointed at that component's new instance; and its message listeners that are methods of
    /// it (MessageDispatcher), bound to the new instance. What does not: fields of other script types (left at their
    /// defaults, so read them lazily), statics of its class (the new build starts them empty: put them back in
    /// <see cref="IKeepOnReload.Rehook"/>), and listeners that are lambdas. A component that registers its output in some
    /// script's static registry (WindowLights) keeps rebuilding: the registry starts empty in the new build.
    /// </summary>
    [AttributeUsage(AttributeTargets.Class, Inherited = false)]
    public sealed class KeepOnReloadAttribute : Attribute { }

    /// <summary>Optional on a [KeepOnReload] component: called on the new instance once a reload has kept it, in place of
    /// Early() and Awake(), to put back what lives outside its fields (an entry in a static list of its class).</summary>
    public interface IKeepOnReload
    {
        void Rehook();
    }

    /// <summary>
    /// What the last script reload changed. The compiler compares each top-level script type's source (its tokens:
    /// comments and layout aside) with the build before. A type is changed when its own source is, or when it uses a
    /// changed type that is not a component (a helper, a data class, a graph node, a static class whose member it
    /// names), and so on round. A changed component does not change the types that use it: it rebuilds itself and tells
    /// them as it always does (a message), so editing a street does not re-dress the world's rock. Graphs rerun only for
    /// a changed node type (ScriptNodeGraphs); [KeepOnReload] components are kept only when unchanged.
    /// </summary>
    public static class ScriptReload
    {
        static HashSet<string>? s_changed;

        /// <summary>Treat every script type as changed on every reload: rebuild everything, as before (for a check).</summary>
        public static bool Everything;

        /// <summary>The changed top-level types by full name; null = everything (the first build, or no comparison).</summary>
        public static void SetChanged(HashSet<string>? fullNames) => s_changed = fullNames;

        /// <summary>Whether a type (or the top-level type it is nested in) changed in the last reload.</summary>
        public static bool Changed(Type type)
        {
            if (Everything || s_changed == null) return true;
            while (type.DeclaringType != null) type = type.DeclaringType;
            return s_changed.Contains(type.FullName ?? type.Name);
        }

        /// <summary>A component of this type is kept across the reload: it asks to be, and its code did not change.</summary>
        public static bool Keeps(Type type) => type.IsDefined(typeof(KeepOnReloadAttribute), false) && !Changed(type);
    }
}
