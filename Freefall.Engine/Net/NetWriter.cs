using System.Numerics;
using LiteNetLib.Utils;

namespace Freefall.Net
{
    /// <summary>
    /// What a message writes itself into (<see cref="INetMessage.Write"/>): a thin wrapper over LiteNetLib's NetDataWriter,
    /// so game code never sees LiteNetLib. One writer serves every send on the main thread, reset per message: nothing is
    /// made per send.
    /// </summary>
    public sealed class NetWriter
    {
        internal readonly NetDataWriter Data = new(true, 512);

        internal void Reset() => Data.Reset();

        /// <summary>Bytes written so far.</summary>
        public int Length => Data.Length;

        public void Put(byte value) => Data.Put(value);
        public void Put(bool value) => Data.Put(value);
        public void Put(short value) => Data.Put(value);
        public void Put(ushort value) => Data.Put(value);
        public void Put(int value) => Data.Put(value);
        public void Put(uint value) => Data.Put(value);
        public void Put(long value) => Data.Put(value);
        public void Put(ulong value) => Data.Put(value);
        public void Put(float value) => Data.Put(value);
        public void Put(double value) => Data.Put(value);

        /// <summary>A string as UTF-8 with its length; null reads back as an empty string.</summary>
        public void Put(string? value) => Data.Put(value ?? "");

        public void Put(Vector2 value)
        {
            Data.Put(value.X);
            Data.Put(value.Y);
        }

        public void Put(Vector3 value)
        {
            Data.Put(value.X);
            Data.Put(value.Y);
            Data.Put(value.Z);
        }

        public void Put(Quaternion value)
        {
            Data.Put(value.X);
            Data.Put(value.Y);
            Data.Put(value.Z);
            Data.Put(value.W);
        }

        /// <summary>A float in two bytes (IEEE half: 3 significant digits, up to 65504): animator values, blend weights.</summary>
        public void PutHalf(float value) => Data.Put(BitConverter.HalfToUInt16Bits((Half)value));
    }
}
