using System.Buffers.Binary;
using System.Security.Cryptography;

namespace Iris.Lab;

/// <summary>
/// Verification of SLH-DSA-SHA2-128s (FIPS 205), the signature that stands on SHA-256 alone. Only verification: it
/// works with public data, so the program never holds a secret key and its timing tells nothing. Written from the
/// standard (the numbers of its algorithms are in the comments); .NET has the algorithm only where the system has it.
/// </summary>
internal static class SlhDsa128s
{
    /// <summary>Bytes of a hash value, of PK.seed and of PK.root.</summary>
    internal const int N = 16;

    public const int PublicKeySize = 2 * N;

    public const int SignatureSize = N * (1 + (Trees * (1 + TreeHeight)) + Height + (Layers * Chains));

    public const int MaxContext = 255;

    /// <summary>Layers of the hypertree (d), the height of the whole of it (h) and of one layer (h').</summary>
    internal const int Layers = 7;
    internal const int Height = 63;
    internal const int LayerHeight = Height / Layers;

    /// <summary>FORS: the trees (k) and the height of each (a).</summary>
    internal const int Trees = 14;
    internal const int TreeHeight = 12;

    /// <summary>WOTS+: hash chains of one signature, of 16 values each (lg_w = 4): 32 of the message, 3 of the checksum.</summary>
    internal const int Chains = MessageChains + 3;
    internal const int MessageChains = 2 * N;
    internal const int ChainEnd = 15;

    /// <summary>Bytes of the digest of a message: the indices of FORS, of the tree and of the leaf.</summary>
    internal const int IndexBytes = ((Trees * TreeHeight) + 7) / 8;
    internal const int TreeIndexBits = Height - LayerHeight;
    internal const int TreeIndexBytes = (TreeIndexBits + 7) / 8;
    internal const int LeafIndexBytes = (LayerHeight + 7) / 8;
    internal const int DigestSize = IndexBytes + TreeIndexBytes + LeafIndexBytes;

    /// <summary>
    /// slh_verify (algorithm 24): whether the signature of this message with this context belongs to the public key.
    /// Anything of a wrong size is simply not a valid signature.
    /// </summary>
    public static bool Verify(ReadOnlySpan<byte> publicKey, ReadOnlySpan<byte> message, ReadOnlySpan<byte> context, ReadOnlySpan<byte> signature)
    {
        if (publicKey.Length != PublicKeySize || signature.Length != SignatureSize || context.Length > MaxContext)
        {
            return false;
        }

        var seed = publicKey[..N];
        var root = publicKey[N..];
        Span<byte> digest = stackalloc byte[DigestSize];
        DigestOf(signature[..N], publicKey, context, message, digest);
        var (tree, leaf) = Position(digest);

        // the FORS signature gives the public key of FORS, the hypertree signs that key
        var fors = signature.Slice(N, Trees * (1 + TreeHeight) * N);
        var layers = signature[(N + fors.Length)..];
        Span<byte> node = stackalloc byte[N];
        ForsKey(seed, tree, leaf, digest[..IndexBytes], fors, node);
        const int LayerSize = (Chains + LayerHeight) * N;
        for (var layer = 0; layer < Layers; layer++)
        {
            LayerRoot(seed, layer, tree, leaf, layers.Slice(layer * LayerSize, LayerSize), node);
            leaf = (uint)(tree & ((1u << LayerHeight) - 1));
            tree >>= LayerHeight;
        }

        return CryptographicOperations.FixedTimeEquals(node, root);
    }

    /// <summary>
    /// H_msg (11.2.1) of the pure mode: MGF1 with SHA-256 over R, PK.seed and SHA-256(R ‖ PK ‖ M'), where
    /// M' = 0 ‖ length of the context ‖ context ‖ message.
    /// </summary>
    internal static void DigestOf(ReadOnlySpan<byte> randomizer, ReadOnlySpan<byte> publicKey, ReadOnlySpan<byte> context, ReadOnlySpan<byte> message, Span<byte> digest)
    {
        Span<byte> block = stackalloc byte[(2 * N) + 32 + 4];
        randomizer.CopyTo(block);
        publicKey[..N].CopyTo(block[N..]);
        using (var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256))
        {
            hash.AppendData(randomizer);
            hash.AppendData(publicKey);
            hash.AppendData([0, (byte)context.Length]);
            hash.AppendData(context);
            hash.AppendData(message);
            hash.GetHashAndReset(block.Slice(2 * N, 32));
        }

        // the digest has 30 bytes, one block of MGF1 (its counter 0) is enough
        block[^4..].Clear();
        Span<byte> whole = stackalloc byte[32];
        SHA256.HashData(block, whole);
        whole[..digest.Length].CopyTo(digest);
    }

    /// <summary>Where in the hypertree the message was signed: the tree of the lowest layer and its leaf.</summary>
    internal static (ulong Tree, uint Leaf) Position(ReadOnlySpan<byte> digest)
    {
        ulong tree = 0;
        foreach (var b in digest.Slice(IndexBytes, TreeIndexBytes))
        {
            tree = (tree << 8) | b;
        }

        var leaf = BinaryPrimitives.ReadUInt16BigEndian(digest[(IndexBytes + TreeIndexBytes)..]);
        return (tree & ((1ul << TreeIndexBits) - 1), leaf & ((1u << LayerHeight) - 1));
    }

    /// <summary>The index of tree i of FORS: bits i·a to (i + 1)·a of the digest, the highest first (base_2b, algorithm 4).</summary>
    internal static uint ForsIndex(ReadOnlySpan<byte> digest, int i)
    {
        uint value = 0;
        for (var bit = i * TreeHeight; bit < (i + 1) * TreeHeight; bit++)
        {
            value = (value << 1) | (uint)((digest[bit >> 3] >> (7 - (bit & 7))) & 1);
        }

        return value;
    }

    /// <summary>The 35 values of four bits that WOTS+ signs: the hash, then its checksum (algorithm 7, lines 1–7).</summary>
    internal static void Digits(ReadOnlySpan<byte> hash, Span<byte> digits)
    {
        var checksum = 0;
        for (var i = 0; i < MessageChains; i++)
        {
            digits[i] = (byte)((i & 1) == 0 ? hash[i >> 1] >> 4 : hash[i >> 1] & 15);
            checksum += ChainEnd - digits[i];
        }

        digits[MessageChains] = (byte)(checksum >> 8);
        digits[MessageChains + 1] = (byte)((checksum >> 4) & 15);
        digits[MessageChains + 2] = (byte)(checksum & 15);
    }

    // fors_pkFromSig (algorithm 17)
    private static void ForsKey(ReadOnlySpan<byte> seed, ulong tree, uint leaf, ReadOnlySpan<byte> digest, ReadOnlySpan<byte> signature, Span<byte> key)
    {
        var tweak = new Tweak(stackalloc byte[Tweak.Size + (Trees * N)], seed);
        tweak.Tree(0, tree);
        Span<byte> roots = stackalloc byte[Trees * N];
        for (var i = 0; i < Trees; i++)
        {
            var part = signature.Slice(i * (1 + TreeHeight) * N, (1 + TreeHeight) * N);
            var index = ForsIndex(digest, i) + ((uint)i << TreeHeight);
            var node = roots.Slice(i * N, N);
            tweak.Use(AddressType.ForsTree, leaf, 0, index);
            tweak.Hash(part[..N], node);
            Climb(ref tweak, AddressType.ForsTree, leaf, index, part[N..], node);
        }

        tweak.Use(AddressType.ForsRoots, leaf, 0, 0);
        tweak.Hash(roots, key);
    }

    // xmss_pkFromSig (algorithm 11) with wots_pkFromSig (algorithm 8): node is the signed value and becomes the root
    private static void LayerRoot(ReadOnlySpan<byte> seed, int layer, ulong tree, uint leaf, ReadOnlySpan<byte> signature, Span<byte> node)
    {
        var tweak = new Tweak(stackalloc byte[Tweak.Size + (Chains * N)], seed);
        tweak.Tree(layer, tree);
        Span<byte> digits = stackalloc byte[Chains];
        Digits(node, digits);
        Span<byte> ends = stackalloc byte[Chains * N];
        for (var i = 0; i < Chains; i++)
        {
            var value = ends.Slice(i * N, N);
            signature.Slice(i * N, N).CopyTo(value);
            for (uint step = digits[i]; step < ChainEnd; step++)
            {
                tweak.Use(AddressType.WotsHash, leaf, (uint)i, step);
                tweak.Hash(value, value);
            }
        }

        tweak.Use(AddressType.WotsKey, leaf, 0, 0);
        tweak.Hash(ends, node);
        Climb(ref tweak, AddressType.Tree, 0, leaf, signature[(Chains * N)..], node);
    }

    // from a leaf to the root of its tree: at every height the node goes left (an even index) or right of its neighbour
    private static void Climb(ref Tweak tweak, AddressType type, uint pair, uint index, ReadOnlySpan<byte> neighbours, Span<byte> node)
    {
        Span<byte> both = stackalloc byte[2 * N];
        for (var height = 0; height * N < neighbours.Length; height++)
        {
            var neighbour = neighbours.Slice(height * N, N);
            var right = (index & 1) != 0;
            node.CopyTo(both[(right ? N : 0)..]);
            neighbour.CopyTo(both[(right ? 0 : N)..]);
            index >>= 1;
            tweak.Use(type, pair, (uint)height + 1, index);
            tweak.Hash(both, node);
        }
    }

    /// <summary>What a hash is computed for (4.2); every use has an address of its own.</summary>
    internal enum AddressType : byte
    {
        WotsHash = 0,
        WotsKey = 1,
        Tree = 2,
        ForsTree = 3,
        ForsRoots = 4,
        WotsSecret = 5,
        ForsSecret = 6,
    }

    /// <summary>
    /// F, H and T (11.2.1): SHA-256 of PK.seed filled with zeros to 64 bytes, the address in its short form of 22
    /// bytes (layer, tree, type, three words) and the values, cut to 16 bytes.
    /// </summary>
    internal ref struct Tweak
    {
        public const int Size = 64 + 22;
        private readonly Span<byte> _block;

        /// <summary>block: room for the seed, the address and the longest values that will be hashed.</summary>
        public Tweak(Span<byte> block, ReadOnlySpan<byte> seed)
        {
            _block = block;
            block[..Size].Clear();
            seed.CopyTo(block);
        }

        public readonly void Tree(int layer, ulong tree)
        {
            _block[64] = (byte)layer;
            BinaryPrimitives.WriteUInt64BigEndian(_block[65..], tree);
        }

        /// <summary>The type and its three words (key pair, chain or height, step or index).</summary>
        public readonly void Use(AddressType type, uint first, uint second, uint third)
        {
            _block[73] = (byte)type;
            BinaryPrimitives.WriteUInt32BigEndian(_block[74..], first);
            BinaryPrimitives.WriteUInt32BigEndian(_block[78..], second);
            BinaryPrimitives.WriteUInt32BigEndian(_block[82..], third);
        }

        public readonly void Hash(ReadOnlySpan<byte> values, Span<byte> result)
        {
            values.CopyTo(_block[Size..]);
            Span<byte> whole = stackalloc byte[32];
            SHA256.HashData(_block[..(Size + values.Length)], whole);
            whole[..N].CopyTo(result);
        }
    }
}
