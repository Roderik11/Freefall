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
            var hash = Rfc2898DeriveBytes.Pbkdf2(key, salt, Iterations, HashAlgorithmName.SHA256, HashBytes);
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
            var actual = Rfc2898DeriveBytes.Pbkdf2(key, salt, iterations, HashAlgorithmName.SHA256, expected.Length);
            return CryptographicOperations.FixedTimeEquals(actual, expected);
        }
    }
}
