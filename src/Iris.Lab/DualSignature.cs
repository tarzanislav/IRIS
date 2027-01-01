using System.Security.Cryptography;
using System.Text;

namespace Iris.Lab;

/// <summary>
/// One pair of public keys of the releases: ECDSA P-384 (the point, 04 ‖ X ‖ Y) and SLH-DSA-SHA2-128s
/// (PK.seed ‖ PK.root). The two are never used apart.
/// </summary>
internal sealed record SigningPair(byte[] P384, byte[] SlhDsa);

/// <summary>
/// The public keys the programs carry (tools/lab/release-keys.txt): the main pair, and a spare one for the day the
/// main one is lost or must no longer be used. Both are there from the first version on.
/// </summary>
internal sealed record ReleaseKeys(SigningPair Main, SigningPair Spare)
{
    private static readonly string[] Names = ["p384-main=", "slhdsa-main=", "p384-backup=", "slhdsa-backup="];

    /// <summary>
    /// The four lines of the file, in their order, each ended by one line feed, the values in small hexadecimal
    /// digits. Null for anything else – also when a value is empty: then nothing is ever believed.
    /// </summary>
    public static ReleaseKeys? Parse(string text)
    {
        var lines = text.Split('\n');
        if (lines.Length != Names.Length + 1 || lines[^1].Length != 0)
        {
            return null;
        }

        var values = new byte[Names.Length][];
        for (var i = 0; i < Names.Length; i++)
        {
            var size = (i & 1) == 0 ? DualSignature.PointSize : SlhDsa128s.PublicKeySize;
            if (!lines[i].StartsWith(Names[i], StringComparison.Ordinal) || DualSignature.Hex(lines[i].AsSpan(Names[i].Length), size) is not { } value)
            {
                return null;
            }

            values[i] = value;
        }

        var keys = new ReleaseKeys(new SigningPair(values[0], values[1]), new SigningPair(values[2], values[3]));

        // a spare that shares a key with the main pair would be no spare
        return values[0].AsSpan().SequenceEqual(values[2]) || values[1].AsSpan().SequenceEqual(values[3]) ? null : keys;
    }

    /// <summary>
    /// The short form of the keys a person compares with the paper (SHA-256 of the file as it is, the first 32 digits
    /// in groups of four).
    /// </summary>
    public static string Fingerprint(ReadOnlySpan<byte> file)
    {
        var digits = Convert.ToHexStringLower(SHA256.HashData(file))[..32];
        return string.Join(' ', Enumerable.Range(0, 8).Select(i => digits.Substring(i * 4, 4)));
    }
}

/// <summary>
/// The signature of the IRIS releases: two signatures of the same bytes, ECDSA P-384 with SHA-384 and
/// SLH-DSA-SHA2-128s, and both must be right – there is no way through with one of them. What is signed is
/// B = context ‖ 0x0A ‖ message; the context says what the signature is for, so it is worth nothing elsewhere. The
/// form is shared by all projects of the owner.
/// </summary>
internal static class DualSignature
{
    /// <summary>The context of the manifest of a release.</summary>
    public const string ReleaseContext = "IRIS vydanie siete v1";

    /// <summary>The size of a file with a signature: always the same.</summary>
    public const int FileSize = 10_722;

    public const int PointSize = 97;
    private const int P384Size = 96;
    private const string First = "alg=ecdsa-p384-sha384+slh-dsa-sha2-128s\n";
    private const string Second = "p384=";
    private const string Third = "slhdsa=";

    /// <summary>
    /// Whether the file is a signature of the message by one of the two pairs – the whole main pair, or the whole
    /// spare one. Any fault of the file, of a key or of the system's cryptography means no.
    /// </summary>
    public static bool Verify(string context, ReadOnlySpan<byte> message, ReadOnlySpan<byte> file, ReleaseKeys keys)
    {
        if (Parse(file) is not { } signature || Signed(context, message) is not { } bytes)
        {
            return false;
        }

        var label = Encoding.ASCII.GetBytes(context);
        return Verify(keys.Main, bytes, label, signature) || Verify(keys.Spare, bytes, label, signature);
    }

    /// <summary>B = context ‖ 0x0A ‖ message; null when the context is not 1 to 255 visible characters of ASCII.</summary>
    internal static byte[]? Signed(string context, ReadOnlySpan<byte> message) =>
        context.Length is > 0 and <= SlhDsa128s.MaxContext && context.All(c => c is >= ' ' and <= '~')
            ? [.. Encoding.ASCII.GetBytes(context), (byte)'\n', .. message]
            : null;

    /// <summary>
    /// The file with a signature, read strictly: three lines in this order, each ended by one line feed, small
    /// hexadecimal digits, base64 with its padding and no unused bits – one signature has exactly one form.
    /// </summary>
    internal static (byte[] P384, byte[] SlhDsa)? Parse(ReadOnlySpan<byte> file)
    {
        if (file.Length != FileSize || file.IndexOfAnyExceptInRange((byte)0x0A, (byte)0x7E) >= 0)
        {
            return null;
        }

        var text = Encoding.ASCII.GetString(file);
        const int Digits = 2 * P384Size;
        var second = First.Length + Second.Length;
        var third = second + Digits + 1 + Third.Length;
        if (!text.StartsWith(First, StringComparison.Ordinal) || string.CompareOrdinal(text, First.Length, Second, 0, Second.Length) != 0 ||
            text[second + Digits] != '\n' || string.CompareOrdinal(text, second + Digits + 1, Third, 0, Third.Length) != 0 || text[^1] != '\n')
        {
            return null;
        }

        var p384 = Hex(text.AsSpan(second, Digits), P384Size);
        var base64 = text[third..^1];
        var slhDsa = new byte[SlhDsa128s.SignatureSize];

        // written again it must be the same text: no white space, no other ending
        return p384 is not null && Convert.TryFromBase64String(base64, slhDsa, out var size) && size == slhDsa.Length &&
            Convert.ToBase64String(slhDsa) == base64
            ? (p384, slhDsa)
            : null;
    }

    /// <summary>Exactly size bytes in small hexadecimal digits, or null.</summary>
    internal static byte[]? Hex(ReadOnlySpan<char> digits, int size) =>
        digits.Length == 2 * size && digits.IndexOfAnyExcept("0123456789abcdef") < 0 ? Convert.FromHexString(digits) : null;

    private static bool Verify(SigningPair pair, byte[] bytes, byte[] label, (byte[] P384, byte[] SlhDsa) signature)
    {
        if (pair.P384.Length != PointSize || pair.P384[0] != 4 || pair.SlhDsa.Length != SlhDsa128s.PublicKeySize)
        {
            return false;
        }

        try
        {
            // the system checks that the point lies on the curve when it takes it
            using var ecdsa = ECDsa.Create(new ECParameters
            {
                Curve = ECCurve.NamedCurves.nistP384,
                Q = new ECPoint { X = pair.P384[1..49], Y = pair.P384[49..] },
            });
            return ecdsa.VerifyData(bytes, signature.P384, HashAlgorithmName.SHA384, DSASignatureFormat.IeeeP1363FixedFieldConcatenation) &&
                SlhDsa128s.Verify(pair.SlhDsa, bytes, label, signature.SlhDsa);
        }
        catch (Exception e) when (e is CryptographicException or PlatformNotSupportedException or ArgumentException)
        {
            return false;
        }
    }
}
