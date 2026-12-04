namespace Freefall.Net
{
    /// <summary>What this process is to the network: on its own (the editor, an offline game), a dedicated server, or a client of one.</summary>
    public enum NetRole { Offline, Server, Client }

    /// <summary>
    /// How a message travels (LiteNetLib's delivery methods): <see cref="Unreliable"/> may be lost and arrive out of order;
    /// <see cref="Sequenced"/> may be lost, and an older one arriving after a newer is dropped (the latest state);
    /// <see cref="ReliableOrdered"/> always arrives, in the order sent (events); <see cref="ReliableUnordered"/> always arrives,
    /// in any order (an inventory change that stands alone).
    /// </summary>
    public enum NetChannel { Unreliable, Sequenced, ReliableOrdered, ReliableUnordered }

    /// <summary>
    /// A message game code defines: a struct that writes and reads itself, registered under an id with
    /// <see cref="Net.Register{T}"/> (game code uses 100 and up; the engine keeps 0..99).
    /// </summary>
    public interface INetMessage
    {
        void Write(NetWriter w);
        void Read(NetReader r);
    }
}
