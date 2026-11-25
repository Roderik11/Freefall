using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using Freefall.Assets;
using Freefall.Base;
using Freefall.Components;
using Freefall.Reflection;

namespace Freefall.Editor.Commands
{
    [CommandRoute("POST", "/api/entity/create")]
    public class CreateEntityCommand : EditorCommand
    {
        public override CommandResult Execute(CommandContext context)
        {
            if (!Program.IsProjectOpen)
                return CommandResult.Error(409, "No project is open");

            var name = "Entity";
            if (!string.IsNullOrEmpty(context.Body))
            {
                using var doc = context.ParseBody();
                if (doc.RootElement.TryGetProperty("name", out var nameProp))
                    name = nameProp.GetString();
            }

            var entity = new Entity(name);
            MessageDispatcher.Send(Msg.RefreshExplorer);

            return CommandResult.Json(new
            {
                status = "created",
                id = entity.Id, uid = entity.UID.ToString(),
                name = entity.Name
            });
        }
    }

    [CommandRoute("POST", "/api/entity/{id}/delete")]
    public class DeleteEntityCommand : EditorCommand
    {
        public override CommandResult Execute(CommandContext context)
        {
            var id = context.GetInt("id");
            var entity = CommandHelpers.FindEntityById(id);
            if (entity == null)
                return CommandResult.NotFound($"Entity {id} not found");

            // Clear selection if this entity is selected
            if (Selector.SelectedEntity == entity)
                Selector.SelectedObject = null;

            var name = entity.Name;
            entity.Destroy();
            MessageDispatcher.Send(Msg.RefreshExplorer);

            return CommandResult.Json(new { status = "deleted", id, name });
        }
    }

    [CommandRoute("POST", "/api/entity/{id}/rename")]
    public class RenameEntityCommand : EditorCommand
    {
        public override CommandResult Execute(CommandContext context)
        {
            var id = context.GetInt("id");
            var entity = CommandHelpers.FindEntityById(id);
            if (entity == null)
                return CommandResult.NotFound($"Entity {id} not found");

            if (string.IsNullOrEmpty(context.Body))
                return CommandResult.BadRequest("Body required with 'name'");

            using var doc = context.ParseBody();
            if (!doc.RootElement.TryGetProperty("name", out var nameProp))
                return CommandResult.BadRequest("Body must contain 'name'");

            var oldName = entity.Name;
            entity.Name = nameProp.GetString();
            MessageDispatcher.Send(Msg.RefreshExplorer);

            return CommandResult.Json(new { id, oldName, name = entity.Name });
        }
    }

    [CommandRoute("POST", "/api/entity/{id}/setvisible")]
    public class SetVisibleCommand : EditorCommand
    {
        public override CommandResult Execute(CommandContext context)
        {
            var id = context.GetInt("id");
            var entity = CommandHelpers.FindEntityById(id);
            if (entity == null)
                return CommandResult.NotFound($"Entity {id} not found");

            if (string.IsNullOrEmpty(context.Body))
                return CommandResult.BadRequest("Body required with 'visible'");

            using var doc = context.ParseBody();
            if (!doc.RootElement.TryGetProperty("visible", out var visProp))
                return CommandResult.BadRequest("Body must contain 'visible'");

            entity.HideInHierarchy = !visProp.GetBoolean();
            MessageDispatcher.Send(Msg.RefreshExplorer);

            return CommandResult.Json(new { id, name = entity.Name, visible = !entity.HideInHierarchy });
        }
    }

    [CommandRoute("POST", "/api/entity/{id}/addcomponent")]
    public class AddComponentCommand : EditorCommand
    {
        public override CommandResult Execute(CommandContext context)
        {
            var id = context.GetInt("id");
            var entity = CommandHelpers.FindEntityById(id);
            if (entity == null)
                return CommandResult.NotFound($"Entity {id} not found");

            if (string.IsNullOrEmpty(context.Body))
                return CommandResult.BadRequest("Body required with 'type'");

            using var doc = context.ParseBody();
            if (!doc.RootElement.TryGetProperty("type", out var typeProp))
                return CommandResult.BadRequest("Body must contain 'type'");

            var typeName = typeProp.GetString();
            var componentType = CommandHelpers.FindComponentType(typeName);
            if (componentType == null)
                return CommandResult.NotFound($"Component type '{typeName}' not found");

            // Check if entity already has this component
            var existing = entity.Components.FirstOrDefault(c => c.GetType() == componentType);
            if (existing != null)
                return CommandResult.Error(409, $"Entity already has component '{typeName}'");

            try
            {
                var instance = (Component)Activator.CreateInstance(componentType);
                entity.AddComponent(instance);
                MessageDispatcher.Send(Msg.RefreshExplorer);

                return CommandResult.Json(new
                {
                    status = "added",
                    id,
                    name = entity.Name,
                    component = componentType.Name
                });
            }
            catch (Exception ex)
            {
                return CommandResult.Error(500, $"Failed to create component: {ex.Message}");
            }
        }
    }

    /// <summary>Presses a button a component shows in the inspector (a [Button] method), as a click on it does.</summary>
    [CommandRoute("POST", "/api/entity/{id}/button")]
    public class PressButtonCommand : EditorCommand
    {
        public override CommandResult Execute(CommandContext context)
        {
            var id = context.GetInt("id");
            var entity = CommandHelpers.FindEntityById(id);
            if (entity == null)
                return CommandResult.NotFound($"Entity {id} not found");

            if (string.IsNullOrEmpty(context.Body))
                return CommandResult.BadRequest("Body required with 'component', 'button'");

            using var doc = context.ParseBody();
            var root = doc.RootElement;
            if (!root.TryGetProperty("component", out var compProp) || !root.TryGetProperty("button", out var buttonProp))
                return CommandResult.BadRequest("Body must contain 'component' and 'button'");

            var componentName = compProp.GetString();
            var buttonName = buttonProp.GetString();

            var component = entity.Components.FirstOrDefault(c =>
                string.Equals(c.GetType().Name, componentName, StringComparison.OrdinalIgnoreCase));
            if (component == null)
                return CommandResult.NotFound($"Component '{componentName}' not found on entity");

            var entry = InspectorButtons.Find(component.GetType(), buttonName ?? "");
            if (entry == null)
            {
                var names = InspectorButtons.Of(component.GetType()).Select(b => b.Method.Name).ToArray();
                return CommandResult.NotFound(names.Length == 0
                    ? $"'{componentName}' has no buttons"
                    : $"'{componentName}' has no button '{buttonName}'; it has: {string.Join(", ", names)}");
            }

            int pressed = InspectorButtons.Press(entry, new object[] { component });
            if (pressed == 0)
                return CommandResult.Error(500, $"'{entry.Method.Name}' failed; see console_log");

            return CommandResult.Json(new
            {
                status = "pressed",
                id,
                component = component.GetType().Name,
                button = entry.Method.Name,
                text = entry.Text,
            });
        }
    }

    [CommandRoute("POST", "/api/entity/{id}/setproperty")]
    public class SetPropertyCommand : EditorCommand
    {
        public override CommandResult Execute(CommandContext context)
        {
            var id = context.GetInt("id");
            var entity = CommandHelpers.FindEntityById(id);
            if (entity == null)
                return CommandResult.NotFound($"Entity {id} not found");

            if (string.IsNullOrEmpty(context.Body))
                return CommandResult.BadRequest("Body required with 'component', 'property', 'value'");

            using var doc = context.ParseBody();
            var root = doc.RootElement;

            if (!root.TryGetProperty("component", out var compProp))
                return CommandResult.BadRequest("Body must contain 'component'");
            if (!root.TryGetProperty("property", out var propProp))
                return CommandResult.BadRequest("Body must contain 'property'");
            if (!root.TryGetProperty("value", out var valueProp))
                return CommandResult.BadRequest("Body must contain 'value'");

            var componentName = compProp.GetString();
            var propertyName = propProp.GetString();

            // Find the component on the entity
            var component = entity.Components.FirstOrDefault(c =>
                string.Equals(c.GetType().Name, componentName, StringComparison.OrdinalIgnoreCase));
            if (component == null)
                return CommandResult.NotFound($"Component '{componentName}' not found on entity");

            // Find the field
            var field = Reflector.GetField(component.GetType(), propertyName);
            if (field == null)
                return CommandResult.NotFound($"Property '{propertyName}' not found on '{componentName}'");

            try
            {
                object converted = ConvertJsonValue(valueProp, field.Type);
                field.SetValue(component, converted);

                // Same notification the inspector sends, so stamps rebake, splines update, etc.
                component.OnMemberChanged();

                return CommandResult.Json(new
                {
                    status = "set",
                    id,
                    component = componentName,
                    property = propertyName,
                    value = CommandHelpers.SerializeValue(field.GetValue(component))
                });
            }
            catch (Exception ex)
            {
                return CommandResult.Error(400, $"Failed to set property: {ex.Message}");
            }
        }

        /// <summary>Convert a JSON value to a field type. Shared with the asset setproperty command.</summary>
        internal static object ConvertJsonValue(System.Text.Json.JsonElement el, Type targetType)
        {
            if (targetType == typeof(float))
                return el.GetSingle();
            if (targetType == typeof(Vortice.Mathematics.Color3))
            {
                // Accept [r,g,b] or {"r":..,"g":..,"b":..}
                if (el.ValueKind == System.Text.Json.JsonValueKind.Array)
                {
                    var a = el.EnumerateArray().Select(x => x.GetSingle()).ToArray();
                    return new Vortice.Mathematics.Color3(a[0], a[1], a[2]);
                }
                return new Vortice.Mathematics.Color3(
                    el.GetProperty("r").GetSingle(), el.GetProperty("g").GetSingle(), el.GetProperty("b").GetSingle());
            }
            if (targetType == typeof(Vortice.Mathematics.Color4))
            {
                // Accept [r,g,b,a] or {"r":..,"g":..,"b":..,"a":..}; alpha defaults to 1
                if (el.ValueKind == System.Text.Json.JsonValueKind.Array)
                {
                    var a = el.EnumerateArray().Select(x => x.GetSingle()).ToArray();
                    return new Vortice.Mathematics.Color4(a[0], a[1], a[2], a.Length > 3 ? a[3] : 1f);
                }
                return new Vortice.Mathematics.Color4(
                    el.GetProperty("r").GetSingle(), el.GetProperty("g").GetSingle(), el.GetProperty("b").GetSingle(),
                    el.TryGetProperty("a", out var ap) ? ap.GetSingle() : 1f);
            }
            if (targetType == typeof(double))
                return el.GetDouble();
            if (targetType == typeof(int))
                return el.GetInt32();
            if (targetType == typeof(uint))
                return el.GetUInt32();
            if (targetType == typeof(long))
                return el.GetInt64();
            if (targetType == typeof(ulong))
                return el.GetUInt64();
            if (targetType == typeof(bool))
                return el.GetBoolean();
            if (targetType == typeof(string))
                return el.GetString();
            if (targetType == typeof(Vector2))
                return CommandHelpers.ParseVec2(el);
            if (targetType == typeof(Vector3))
                return CommandHelpers.ParseVec3(el);
            if (targetType == typeof(Vector4))
                return CommandHelpers.ParseVec4(el);
            if (targetType == typeof(Vortice.Mathematics.Int4))
            {
                // [x,y,z,w] or {x,y,z,w}, rounded
                var v = CommandHelpers.ParseVec4(el);
                return new Vortice.Mathematics.Int4((int)MathF.Round(v.X), (int)MathF.Round(v.Y), (int)MathF.Round(v.Z), (int)MathF.Round(v.W));
            }
            if (targetType == typeof(Quaternion))
                return CommandHelpers.ParseQuat(el);
            if (targetType.IsEnum)
                return el.ValueKind == System.Text.Json.JsonValueKind.Number
                    ? Enum.ToObject(targetType, el.GetInt64())
                    : Enum.Parse(targetType, el.GetString(), ignoreCase: true);

            // Asset types: accept GUID string, resolve via AssetManager
            if (typeof(Asset).IsAssignableFrom(targetType))
            {
                var guid = el.GetString();
                if (string.IsNullOrEmpty(guid))
                    return null;
                var asset = Engine.Assets.LoadByGuid(guid, targetType);
                if (asset == null)
                    throw new InvalidOperationException($"Asset not found for GUID '{guid}' (type {targetType.Name})");
                return asset;
            }

            // Entity references: null, {"entity": id}, {"entityUid": "uid"}, or a bare UID string / id number.
            // Also takes the {"id", "uid"} shape entity_get returns. Used for e.g. NPCController.Player.
            if (targetType == typeof(Entity))
            {
                if (el.ValueKind == System.Text.Json.JsonValueKind.Null)
                    return null;
                if (el.ValueKind == System.Text.Json.JsonValueKind.String)
                {
                    var uidText = el.GetString();
                    if (string.IsNullOrEmpty(uidText))
                        return null;
                    if (!ulong.TryParse(uidText, out var refUid))
                        throw new InvalidOperationException($"Entity reference string must be a UID, got {uidText}");
                    return CommandHelpers.FindEntityByUid(refUid)
                        ?? throw new InvalidOperationException($"Referenced entity UID {refUid} not found");
                }
                if (el.ValueKind == System.Text.Json.JsonValueKind.Number)
                {
                    var refEntityId = el.GetInt32();
                    return CommandHelpers.FindEntityById(refEntityId)
                        ?? throw new InvalidOperationException($"Referenced entity {refEntityId} not found");
                }
                if (el.ValueKind != System.Text.Json.JsonValueKind.Object)
                    throw new InvalidOperationException($"Entity reference must be an object with 'entity' (id) or 'entityUid' (UID string). Got {el.ValueKind}");

                return ResolveEntityReference(el, "Entity");
            }

            // Component references: accept {"entity": id} or {"entity": id, "component": "TypeName"}
            // Used for linking e.g. SkyboxRenderer.SunLight → Sun entity's DirectionalLight
            if (typeof(Component).IsAssignableFrom(targetType))
            {
                if (el.ValueKind == System.Text.Json.JsonValueKind.Null)
                    return null;

                if (el.ValueKind != System.Text.Json.JsonValueKind.Object)
                    throw new InvalidOperationException($"Component reference must be an object with 'entity' (id). Got {el.ValueKind}");

                Entity refEntity = ResolveEntityReference(el, "Component");

                // If "component" is specified, find that specific type; otherwise use the field's type
                Type compType = targetType;
                if (el.TryGetProperty("component", out var compTypeProp))
                {
                    var compTypeName = compTypeProp.GetString();
                    compType = CommandHelpers.FindComponentType(compTypeName) ?? targetType;
                }

                var comp = refEntity.Components.FirstOrDefault(c => compType.IsAssignableFrom(c.GetType()));
                if (comp == null)
                    throw new InvalidOperationException($"Component '{compType.Name}' not found on entity {refEntity.Id} ('{refEntity.Name}')");

                return comp;
            }

            // Lists and arrays: convert each element with these same rules (e.g. Spline.Points, TerrainDecorator.Variants)
            if (el.ValueKind == System.Text.Json.JsonValueKind.Array)
            {
                if (targetType.IsArray)
                {
                    var elementType = targetType.GetElementType();
                    var array = Array.CreateInstance(elementType, el.GetArrayLength());
                    int i = 0;
                    foreach (var item in el.EnumerateArray())
                        array.SetValue(ConvertJsonValue(item, elementType), i++);
                    return array;
                }
                // Any IList<T> with a parameterless ctor — includes List<T> subclasses
                var listInterface = targetType.GetInterfaces().Append(targetType)
                    .FirstOrDefault(i => i.IsGenericType && i.GetGenericTypeDefinition() == typeof(IList<>));
                if (listInterface != null && !targetType.IsAbstract && !targetType.IsInterface
                    && typeof(System.Collections.IList).IsAssignableFrom(targetType))
                {
                    var elementType = listInterface.GetGenericArguments()[0];
                    var list = (System.Collections.IList)Activator.CreateInstance(targetType);
                    foreach (var item in el.EnumerateArray())
                        list.Add(ConvertJsonValue(item, elementType));
                    return list;
                }
            }

            // A member or list element of an abstract type (an affix's effects) names its class: "$type"
            if (el.ValueKind == System.Text.Json.JsonValueKind.Object && el.TryGetProperty("$type", out var typeProp))
                targetType = ConcreteType(typeProp.GetString(), targetType);
            else if (el.ValueKind == System.Text.Json.JsonValueKind.Object && (targetType.IsAbstract || targetType.IsInterface))
                throw new InvalidOperationException(
                    $"'{targetType.Name}' is abstract: name the class with \"$type\" (one of {string.Join(", ", ConcreteTypes(targetType).Select(t => t.Name))})");

            // Plain data objects (e.g. DecoratorVariant, SpectrumBand): build a fresh instance and set members
            // by exact name; members not mentioned keep their constructor defaults.
            if (el.ValueKind == System.Text.Json.JsonValueKind.Object && !targetType.IsPrimitive && !targetType.IsAbstract
                && (targetType.IsValueType || targetType.GetConstructor(Type.EmptyTypes) != null))
            {
                var instance = Activator.CreateInstance(targetType);
                foreach (var member in el.EnumerateObject())
                {
                    if (member.Name == "$type") continue;
                    var memberField = Reflector.GetField(targetType, member.Name)
                        ?? throw new InvalidOperationException($"'{targetType.Name}' has no member '{member.Name}'");
                    memberField.SetValue(instance, ConvertJsonValue(member.Value, memberField.Type));
                }
                return instance;
            }

            throw new NotSupportedException($"Cannot convert JSON to {targetType.Name}");
        }

        /// <summary>The class "$type" names (its name, or its full name) that is a <paramref name="baseType"/>.</summary>
        private static Type ConcreteType(string name, Type baseType)
        {
            var match = ConcreteTypes(baseType).FirstOrDefault(t => t.Name == name || t.FullName == name);
            return match ?? throw new InvalidOperationException(
                $"\"$type\": '{name}' is no {baseType.Name} (one of {string.Join(", ", ConcreteTypes(baseType).Select(t => t.Name))})");
        }

        /// <summary>The classes that can stand where a <paramref name="baseType"/> is wanted, in the loaded assemblies (stale script builds left out).</summary>
        private static IEnumerable<Type> ConcreteTypes(Type baseType)
        {
            foreach (var assembly in AppDomain.CurrentDomain.GetAssemblies())
            {
                if (ScriptCompiler.IsStale(assembly)) continue;
                Type[] types;
                try { types = assembly.GetTypes(); }
                catch (System.Reflection.ReflectionTypeLoadException ex) { types = ex.Types.Where(t => t != null).ToArray(); }
                foreach (var type in types)
                    if (!type.IsAbstract && !type.IsInterface && baseType.IsAssignableFrom(type)
                        && (type.IsValueType || type.GetConstructor(Type.EmptyTypes) != null))
                        yield return type;
            }
        }

        /// <summary>The entity named by a reference object: "entityUid" (UID string) or "entity" (runtime id).</summary>
        private static Entity ResolveEntityReference(System.Text.Json.JsonElement el, string kind)
        {
            // Entity references also take the "uid"/"id" keys entity_get writes
            bool entityKeys = kind == "Entity";
            if (el.TryGetProperty("entityUid", out var uidProp) || (entityKeys && el.TryGetProperty("uid", out uidProp)))
            {
                // Persistent UID as a string (UIDs exceed JSON's exact integer range)
                var uidText = uidProp.ValueKind == System.Text.Json.JsonValueKind.String ? uidProp.GetString() : uidProp.GetRawText();
                if (!ulong.TryParse(uidText, out var refUid))
                    throw new InvalidOperationException($"'entityUid' must be a UID string, got {uidText}");
                return CommandHelpers.FindEntityByUid(refUid)
                    ?? throw new InvalidOperationException($"Referenced entity UID {refUid} not found");
            }
            if (el.TryGetProperty("entity", out var entityIdProp) || (entityKeys && el.TryGetProperty("id", out entityIdProp)))
            {
                var refEntityId = entityIdProp.GetInt32();
                return CommandHelpers.FindEntityById(refEntityId)
                    ?? throw new InvalidOperationException($"Referenced entity {refEntityId} not found");
            }
            throw new InvalidOperationException($"{kind} reference must contain 'entity' (id) or 'entityUid' (UID string)");
        }
    }

    [CommandRoute("POST", "/api/entity/{id}/setparent")]
    public class SetParentCommand : EditorCommand
    {
        public override CommandResult Execute(CommandContext context)
        {
            var id = context.GetInt("id");
            var entity = CommandHelpers.FindEntityById(id);
            if (entity == null)
                return CommandResult.NotFound($"Entity {id} not found");

            if (string.IsNullOrEmpty(context.Body))
                return CommandResult.BadRequest("Body required with 'parent'");

            using var doc = context.ParseBody();
            var root = doc.RootElement;

            if (!root.TryGetProperty("parent", out var parentProp))
                return CommandResult.BadRequest("Body must contain 'parent' (entity id or null)");

            if (parentProp.ValueKind == System.Text.Json.JsonValueKind.Null)
            {
                entity.Transform.Parent = null;
                MessageDispatcher.Send(Msg.RefreshExplorer);
                return CommandResult.Json(new { id, name = entity.Name, parent = (object)null });
            }

            var parentId = parentProp.GetInt32();
            var parentEntity = CommandHelpers.FindEntityById(parentId);
            if (parentEntity == null)
                return CommandResult.NotFound($"Parent entity {parentId} not found");

            // Prevent circular parenting
            if (parentEntity.Transform.IsChildOf(entity.Transform))
                return CommandResult.Error(400, "Cannot parent to a descendant (circular)");

            entity.Transform.Parent = parentEntity.Transform;
            MessageDispatcher.Send(Msg.RefreshExplorer);

            return CommandResult.Json(new
            {
                id,
                name = entity.Name,
                parent = new { id = parentEntity.Id, uid = parentEntity.UID.ToString(), name = parentEntity.Name }
            });
        }
    }

    [CommandRoute("POST", "/api/entity/{id}/clone")]
    public class CloneEntityCommand : EditorCommand
    {
        public override CommandResult Execute(CommandContext context)
        {
            var id = context.GetInt("id");
            var source = CommandHelpers.FindEntityById(id);
            if (source == null)
                return CommandResult.NotFound($"Entity {id} not found");

            var cloneName = source.Name + "_clone";
            var offset = System.Numerics.Vector3.Zero;

            if (!string.IsNullOrEmpty(context.Body))
            {
                using var doc = context.ParseBody();
                var root = doc.RootElement;
                if (root.TryGetProperty("name", out var nameProp))
                    cloneName = nameProp.GetString();
                if (root.TryGetProperty("offset", out var offsetProp))
                    offset = CommandHelpers.ParseVec3(offsetProp);
            }

            var clone = new Entity(cloneName);

            // A sibling of the source, so the local transform copied below means the same place (a copy left at the root
            // scattered 683 world map placeholders over the hierarchy, 2026-11-25)
            clone.Transform.Parent = source.Transform.Parent;

            // Copy transform
            clone.Transform.Position = source.Transform.Position + offset;
            clone.Transform.Rotation = source.Transform.Rotation;
            clone.Transform.Scale = source.Transform.Scale;

            // Copy components (skip Transform, it's auto-created)
            foreach (var comp in source.Components)
            {
                if (comp is Transform) continue;

                var compType = comp.GetType();
                var newComp = (Component)Activator.CreateInstance(compType);

                // Copy all reflected fields
                var mapping = Reflector.GetMapping(compType);
                foreach (var field in mapping)
                {
                    if (!field.CanWrite) continue;
                    if (field.Name == "Id" || field.Name == "UID") continue;
                    if (field.Name == "Entity" || field.Name == "Transform") continue;
                    try
                    {
                        var val = field.GetValue(comp);
                        field.SetValue(newComp, val);
                    }
                    catch { /* skip non-copyable fields */ }
                }

                clone.AddComponent(newComp);
            }

            MessageDispatcher.Send(Msg.RefreshExplorer);

            return CommandResult.Json(new
            {
                status = "cloned",
                sourceId = id,
                id = clone.Id, uid = clone.UID.ToString(),
                name = clone.Name,
                position = CommandHelpers.Vec3(clone.Transform.Position),
                components = clone.Components.Select(c => c.GetType().Name).ToArray()
            });
        }
    }
}
