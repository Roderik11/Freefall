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

        /// <summary>
        /// A string as UTF-8 with its length, of any length (a character's document runs to tens of KB); null reads back as
        /// an empty string. Up to 65,533 bytes it costs a two-byte length (LiteNetLib's own form); a longer one is marked by
        /// 0xFFFF and carries a four-byte length (LiteNetLib's own form overflows at 64 KB).
        /// </summary>
        public void Put(string? value)
        {
            value ??= "";
            // At most three UTF-8 bytes per UTF-16 char: only a long string needs counting
            if (value.Length * 3 < LongString || System.Text.Encoding.UTF8.GetByteCount(value) < LongString)
            {
                Data.Put(value);
                return;
            }
            Data.Put(LongMark);
            Data.PutLargeString(value);
        }

        /// <summary>From this many UTF-8 bytes on a string is written in the long form (LiteNetLib's header is bytes + 1, so 65,534 would read as the mark).</summary>
        internal const int LongString = 65534;

        /// <summary>The two-byte header that says a four-byte length follows.</summary>
        internal const ushort LongMark = 0xFFFF;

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
