using System.Numerics;
using LiteNetLib.Utils;

namespace Freefall.Net
{
    /// <summary>
    /// What a message reads itself from (<see cref="INetMessage.Read"/>): a thin wrapper over LiteNetLib's NetDataReader,
    /// pointed at each received packet in turn. Valid only inside the handler it is given to.
    /// </summary>
    public sealed class NetReader
    {
        internal NetDataReader Data = null!;

        /// <summary>Bytes left in the message.</summary>
        public int Available => Data.AvailableBytes;

        public byte GetByte() => Data.GetByte();
        public bool GetBool() => Data.GetBool();
        public short GetShort() => Data.GetShort();
        public ushort GetUShort() => Data.GetUShort();
        public int GetInt() => Data.GetInt();
        public uint GetUInt() => Data.GetUInt();
        public long GetLong() => Data.GetLong();
        public ulong GetULong() => Data.GetULong();
        public float GetFloat() => Data.GetFloat();
        public double GetDouble() => Data.GetDouble();
        /// <summary>A string written with <see cref="NetWriter.Put(string)"/>, of any length.</summary>
        public string GetString()
        {
            if (Data.PeekUShort() != NetWriter.LongMark) return Data.GetString();
            Data.GetUShort();
            return Data.GetLargeString();
        }

        public Vector2 GetVector2() => new(Data.GetFloat(), Data.GetFloat());
        public Vector3 GetVector3() => new(Data.GetFloat(), Data.GetFloat(), Data.GetFloat());
        public Quaternion GetQuaternion() => new(Data.GetFloat(), Data.GetFloat(), Data.GetFloat(), Data.GetFloat());

        /// <summary>A float written with <see cref="NetWriter.PutHalf"/>.</summary>
        public float GetHalf() => (float)BitConverter.UInt16BitsToHalf(Data.GetUShort());
    }
}
