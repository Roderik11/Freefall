using System;
using System.Collections.Generic;

namespace Freefall.Base
{
    public static class MessageDispatcher
    {
        private static Dictionary<string, List<Action<Message>>> callbacks = [];

        public static void AddListener(string type, Action<Message> action)
        {
            if (!callbacks.TryGetValue(type, out var list))
            {
                list = [];
                callbacks.Add(type, list);
            }

            list.Add(action);
        }

        public static void RemoveListener(string type, Action<Message> action)
        {
            if (callbacks.TryGetValue(type, out var list))
                list.Remove(action);
        }

        /// <summary>Take off every listener that is a method of <paramref name="target"/>: the message and the method,
        /// each. A script reload keeping a component ([KeepOnReload]) binds them to its new instance.</summary>
        internal static List<(string Type, System.Reflection.MethodInfo Method)> TakeListenersOf(object target)
        {
            var taken = new List<(string, System.Reflection.MethodInfo)>();
            foreach (var (type, list) in callbacks)
                for (int i = list.Count - 1; i >= 0; i--)
                    if (ReferenceEquals(list[i].Target, target))
                    {
                        taken.Add((type, list[i].Method));
                        list.RemoveAt(i);
                    }
            return taken;
        }

        public static void Send(string message)
        {
            if (!callbacks.TryGetValue(message, out var list))
                return;

            var msg = new Message { MessageType = message };

            int count = list.Count;
            while (count > 0)
            {
                count--;
                if (list.Count > count)
                    list[count].Invoke(msg);
            }
        }

        public static void Send(string message, object data)
        {
            if (!callbacks.TryGetValue(message, out var list))
                return;

            var msg = new Message { MessageType = message, Data = data };

            int count = list.Count;
            while (count > 0)
            {
                count--;
                if (list.Count > count)
                    list[count].Invoke(msg);
            }
        }
    }

    public struct Message
    {
        public string MessageType;
        public object? Data;
    }
}
