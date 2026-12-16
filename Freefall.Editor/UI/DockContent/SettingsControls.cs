using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using Squid;
using System.Reflection;
using System.IO;
using Freefall.Reflection;
using Freefall.Graphics;
using System.ComponentModel;

namespace Freefall.Editor
{
    /// <summary>
    /// The Settings panel: Engine.Settings in an inspector. A change is kept at once: the project's settings in its
    /// ProjectSettings.json (they go into every build), the machine's ([LocalSetting]) in the editor's preferences.
    /// </summary>
    public class SettingsControl : ScrollPanel
    {
        // A slider reports every step of a drag: the files are written once it has rested this long
        private const long SaveAfterMs = 500;
        private long _changedAt = -1;

        public SettingsControl()
        {
            Style = "frame";
            var obj = new GUIObject(Engine.Settings);
            var inspector = GUIInspector.GetInspector(obj, false);
            inspector.OnValueChanged += _ => _changedAt = Environment.TickCount64;
            Content.Controls.Add(inspector);
        }

        protected override void OnUpdate()
        {
            base.OnUpdate();
            if (_changedAt < 0 || Environment.TickCount64 - _changedAt < SaveAfterMs) return;
            _changedAt = -1;
            // Not while a game plays in the editor: its options hold the settings until Stop puts the editor's back
            if (!Engine.IsEditor) return;
            ProjectSettings.Save();
            EditorPreferences.Save();
        }
    }
}
