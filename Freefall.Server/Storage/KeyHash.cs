using System.Security.Cryptography;

namespace Freefall.Server.Storage
{
    /// <summary>
    /// An account key's hash as the store keeps it: PBKDF2 with SHA-256, a random 16-byte salt per account and
    /// <see cref="Iterations"/> rounds, written "pbkdf2-sha256$&lt;iterations&gt;$&lt;salt&gt;$&lt;hash&gt;" (base64), so the
    /// rounds can grow later without making anyone a new account. A key is 32 random bytes, so the rounds guard little that
    /// the key's length does not already; they cost about 30-60 ms a login, on a worker (Net.Authenticate), never the tick.
    /// </summary>
    static class KeyHash
    {
        public const int Iterations = 100_000;
        private const int SaltBytes = 16, HashBytes = 32;
        private const string Scheme = "pbkdf2-sha256";

        public static string Make(string key)
        {
            var salt = RandomNumberGenerator.GetBytes(SaltBytes);
            var hash = Pbkdf2(key, salt, Iterations, HashBytes);
            return $"{Scheme}${Iterations}${Convert.ToBase64String(salt)}${Convert.ToBase64String(hash)}";
        }

        /// <summary>Whether <paramref name="key"/> is the one <paramref name="stored"/> was made from (in constant time).</summary>
        public static bool Verify(string key, string stored)
        {
            var parts = stored.Split('$');
            if (parts.Length != 4 || parts[0] != Scheme || !int.TryParse(parts[1], out int iterations) || iterations < 1) return false;
            byte[] salt, expected;
            try
            {
                salt = Convert.FromBase64String(parts[2]);
                expected = Convert.FromBase64String(parts[3]);
            }
            catch (FormatException) { return false; }
            var actual = Pbkdf2(key, salt, iterations, expected.Length);
            return CryptographicOperations.FixedTimeEquals(actual, expected);
        }

        /// <summary>Whether the system's PBKDF2 failed once (Wine's bcrypt has none: "Unknown error (0xc1000008)").</summary>
        private static volatile bool _noSystemPbkdf2;

        /// <summary>
        /// PBKDF2-HMAC-SHA256: the system's (CNG on Windows), or where it is missing, as under Wine on Linux, the same
        /// function from HMAC-SHA256 steps (RFC 8018 5.2), which gives the same bytes, so stored hashes hold either way.
        /// </summary>
        internal static byte[] Pbkdf2(string key, byte[] salt, int iterations, int length)
        {
            if (!_noSystemPbkdf2)
            {
                try { return Rfc2898DeriveBytes.Pbkdf2(key, salt, iterations, HashAlgorithmName.SHA256, length); }
                catch (CryptographicException) { _noSystemPbkdf2 = true; }
            }
            return Pbkdf2Steps(System.Text.Encoding.UTF8.GetBytes(key), salt, iterations, length);
        }

        internal static byte[] Pbkdf2Steps(byte[] password, byte[] salt, int iterations, int length)
        {
            using var hmac = IncrementalHash.CreateHMAC(HashAlgorithmName.SHA256, password);
            var output = new byte[length];
            Span<byte> u = stackalloc byte[32], t = stackalloc byte[32], index = stackalloc byte[4];
            for (int block = 1, done = 0; done < length; block++, done += 32)
            {
                System.Buffers.Binary.BinaryPrimitives.WriteInt32BigEndian(index, block);
                hmac.AppendData(salt);
                hmac.AppendData(index);
                hmac.GetHashAndReset(u);
                u.CopyTo(t);
                for (int i = 1; i < iterations; i++)
                {
                    hmac.AppendData(u);
                    hmac.GetHashAndReset(u);
                    for (int b = 0; b < 32; b++) t[b] ^= u[b];
                }
                t[..Math.Min(32, length - done)].CopyTo(output.AsSpan(done));
            }
            return output;
        }
    }
}
