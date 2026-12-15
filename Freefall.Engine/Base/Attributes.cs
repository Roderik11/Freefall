using System;

namespace Freefall
{
    [AttributeUsage(AttributeTargets.Class)]
    public sealed class UpdateInEditorAttribute : Attribute { }

    /// <summary>
    /// Only a client has this: what draws or sounds. A dedicated server (<see cref="Engine.IsClient"/> false) does not
    /// deserialize a component of this type (its asset references are never loaded, and whatever referenced it reads
    /// null) and does not run a system of it (the system exists, so others may name it and <c>Systems.Get</c> finds it,
    /// but it is neither initialized nor updated). A component of the type that code adds at run time is still added:
    /// what it calls into must do nothing on a server. Inherited by subclasses.
    /// </summary>
    [AttributeUsage(AttributeTargets.Class, Inherited = true)]
    public sealed class ClientOnlyAttribute : Attribute { }

    /// <summary>Only a dedicated server has this: a client neither deserializes the component nor runs the system.</summary>
    [AttributeUsage(AttributeTargets.Class, Inherited = true)]
    public sealed class ServerOnlyAttribute : Attribute { }

    /// <summary>
    /// The component moves its entity while the game runs, by itself: a ship afloat, a turning wheel, a walking character.
    /// Where such an entity stands, and what is made under it at run time, is never settled (every scene save writes its
    /// pose of the moment, and play makes other things under it than editing does), so what generates the world reads
    /// nothing of it: the PCG cache leaves it, and all below it, out of every generator's surroundings
    /// (<see cref="Base.Entity.MovesItself"/>). Until 2026-12-06 four moored ships, a water wheel and the Player sent 45
    /// of TestWorld's generators to run at every Play and every Stop. A body that is not static counts as moving too.
    /// Inherited by subclasses.
    /// </summary>
    [AttributeUsage(AttributeTargets.Class, Inherited = true)]
    public sealed class MovesItselfAttribute : Attribute { }

    /// <summary>
    /// The component builds only in the editor, into entities and settings the scene file keeps: a town's plan lays out
    /// its pads, streets and houses as saved children. A load reads what it made from the file and the component makes
    /// nothing then, so its code is in no generator's surroundings (the PCG cache keys a generator by the code of the
    /// scripts that make what stands round it at the load). Until 2026-12-13 a town plan's version took in 373 script
    /// types through the items, spells and ships its work places name, and an edit of the kraken's sea system made the
    /// next save drop the 210 generators round TestWorld's towns. What it makes that is saved still counts, as itself.
    /// Inherited by subclasses.
    /// </summary>
    [AttributeUsage(AttributeTargets.Class, Inherited = true)]
    public sealed class BuildsInEditorAttribute : Attribute { }

    /// <summary>
    /// The game's machinery, not its world: nothing a scene load makes (meshes, world-cell records, stamps, what the
    /// generators put out) comes from this type's code or depends on it. NPCs and the places, settlements, herds, camps
    /// and sea lanes they come from (their bodies come in play, near a viewer), the world bosses' sites, the network's
    /// asks, how a character works a node. So the PCG cache counts none of its code in a generator's key, and at a script
    /// reload a change of it changes none of the types that use it (as a component's or a system's change does not): a
    /// shop house that names a Work for its stall keeps its version when Work.cs changes. Wrong on a type whose code does
    /// shape what a load makes: a generator round it keeps what the old code made. Until 2026-12-13 the NPC types were
    /// in the versions of every settlement's spline, every herd's and sea lane's, and every shop house, so an edit of
    /// how a guard keeps a gate made the next save drop the generators round them. Inherited by subclasses.
    /// </summary>
    [AttributeUsage(AttributeTargets.Class | AttributeTargets.Struct | AttributeTargets.Interface, Inherited = true)]
    public sealed class GameLogicAttribute : Attribute { }

    /// <summary>
    /// The <see cref="Base.SystemGroup"/> a system is updated by. Without it a system lands in
    /// <see cref="Base.UpdateGroup"/>.
    /// </summary>
    [AttributeUsage(AttributeTargets.Class)]
    public sealed class UpdateInGroupAttribute(Type group) : Attribute
    {
        public Type Group = group;
    }

    /// <summary>Update this system before another system of the same group.</summary>
    [AttributeUsage(AttributeTargets.Class, AllowMultiple = true)]
    public sealed class UpdateBeforeAttribute(Type system) : Attribute
    {
        public Type SystemType = system;
    }

    /// <summary>Update this system after another system of the same group.</summary>
    [AttributeUsage(AttributeTargets.Class, AllowMultiple = true)]
    public sealed class UpdateAfterAttribute(Type system) : Attribute
    {
        public Type SystemType = system;
    }

    /// <summary>
    /// Constrains a numeric field to a [min, max] range in the inspector.
    /// Ported from Apex/Spark.
    /// </summary>
    [AttributeUsage(AttributeTargets.Field | AttributeTargets.Property)]
    public sealed class ValueRangeAttribute : Attribute
    {
        public float Min;
        public float Max;
        public float Step = 1;

        public ValueRangeAttribute(float min, float max)
        {
            Min = min;
            Max = max;
        }

        public ValueRangeAttribute(float min, float max, float step)
        {
            Min = min;
            Max = max;
            Step = step;
        }
    }

    [AttributeUsage(AttributeTargets.Field | AttributeTargets.Property)]
    public sealed class FilePathAttribute(string filter, string title) : Attribute
    {
        public string Filter = filter;
        public string Title = title;
    }

    [AttributeUsage(AttributeTargets.All)]
    public sealed class IconAttribute(string name) : Attribute
    {
        public string Name = name;
    }

    /// <summary>
    /// Shows a public method without parameters as a button in its component's inspector; a click calls it
    /// on every selected component (MCP: entity_press_button). Buttons that name the same <see cref="Row"/>
    /// stand side by side, as many as fit, and wrap onto the next line; a button without one has a line of
    /// its own across the inspector. <c>[Category]</c> on the method puts it at the end of that header's
    /// fields (under a header of its own when no field has it); without one it comes after all the fields.
    /// <c>[Description]</c> on the method is its tooltip.
    /// </summary>
    /// <example>
    /// <c>[Button("Fire impulse", Icon = "icon_play.png")]</c> (icon and text),
    /// <c>[Button("", Icon = "icon_plus.png", Row = "Points")]</c> (icon only, in the row "Points").
    /// </example>
    [AttributeUsage(AttributeTargets.Method)]
    public sealed class ButtonAttribute : Attribute
    {
        /// <summary>What the button says. Null = the method's name in words; "" with an <see cref="Icon"/> = the icon alone.</summary>
        public string Text;

        /// <summary>An image of the editor's (Freefall.Editor/Resources/Images), e.g. "icon_play.png", left of the text.</summary>
        public string Icon;

        /// <summary>Buttons naming the same row stand side by side in it, wrapping when the inspector is narrow.</summary>
        public string Row;

        public ButtonAttribute() { }

        public ButtonAttribute(string text)
        {
            Text = text;
        }
    }

    [AttributeUsage(AttributeTargets.Class)]
    public sealed class CreateAssetAttribute(string caption) : Attribute
    {
        public string Caption = caption;
    }

    /// <summary>
    /// What this member names stays out of a published game: the publish's dependency scan does not follow the GUIDs
    /// written under it, and a published game reads it as empty (null, or an empty list) without loading anything.
    /// The editor and its play mode keep it as before. For data only the editor works with: a height stamp's brush
    /// (a published game keeps the heights it was published with and bakes none), a builder's recipes.
    /// An asset another member still names is packed all the same.
    /// </summary>
    [AttributeUsage(AttributeTargets.Field | AttributeTargets.Property)]
    public sealed class NotInBuildAttribute : Attribute { }
}
