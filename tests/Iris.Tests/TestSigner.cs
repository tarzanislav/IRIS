using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;
using Iris.Lab;

namespace Iris.Tests;

/// <summary>
/// A pair of throwaway keys that signs as the releases are signed – only for the tests: the programs of IRIS can only
/// verify. The signing of SLH-DSA-SHA2-128s is the slow and plain way of FIPS 205 (algorithms 18–22).
/// </summary>
internal sealed class TestSigner : IDisposable
{
    private const int N = SlhDsa128s.N;
    private const int Leaves = 1 << SlhDsa128s.LayerHeight;
    private readonly ECDsa _p384 = ECDsa.Create(ECCurve.NamedCurves.nistP384);
    private readonly byte[] _seed;
    private readonly byte[] _prf;
    private readonly byte[] _key;

    public TestSigner()
        : this(RandomNumberGenerator.GetBytes(3 * N))
    {
    }

    /// <summary>secret: SK.seed ‖ SK.prf ‖ PK.seed (what follows, e.g. PK.root, is computed again).</summary>
    public TestSigner(byte[] secret)
    {
        (_seed, _prf) = (secret[..N], secret[N..(2 * N)]);
        _key = [.. secret[(2 * N)..(3 * N)], .. new byte[N]];
        Nodes(SlhDsa128s.Layers - 1, 0)[^1][0].CopyTo(_key, N);
        var q = _p384.ExportParameters(false).Q;
        Public = new SigningPair([4, .. q.X!, .. q.Y!], _key);
    }

    public SigningPair Public { get; }

    /// <summary>The keys of a program that believes this pair first and the other as the spare one.</summary>
    public ReleaseKeys With(TestSigner spare) => new(Public, spare.Public);

    /// <summary>A signature file of the message.</summary>
    public byte[] Sign(string context, byte[] message)
    {
        var bytes = DualSignature.Signed(context, message)!;
        var p384 = _p384.SignData(bytes, HashAlgorithmName.SHA384, DSASignatureFormat.IeeeP1363FixedFieldConcatenation);
        return File(p384, SignSlhDsa(bytes, Encoding.ASCII.GetBytes(context), RandomNumberGenerator.GetBytes(N)));
    }

    public static byte[] File(byte[] p384, byte[] slhDsa) => Encoding.ASCII.GetBytes(
        $"alg=ecdsa-p384-sha384+slh-dsa-sha2-128s\np384={Convert.ToHexStringLower(p384)}\nslhdsa={Convert.ToBase64String(slhDsa)}\n");

    /// <summary>A manifest of these files and its signature.</summary>
    public (byte[] Json, byte[] Signature) Manifest(string version, params (string Name, byte[] Data)[] files)
    {
        var list = files.OrderBy(f => f.Name, StringComparer.Ordinal).Select(f => (JsonNode)new JsonObject
        {
            ["name"] = f.Name,
            ["size"] = f.Data.Length,
            ["sha256"] = Convert.ToHexStringLower(SHA256.HashData(f.Data)),
        });
        var json = Encoding.UTF8.GetBytes(new JsonObject
        {
            ["format"] = 2,
            ["product"] = "iris-network",
            ["version"] = version,
            ["commit"] = new string('a', 40),
            ["created"] = "2027-01-02T10:00:00Z",
            ["files"] = new JsonArray([.. list]),
        }.ToJsonString());
        return (json, Sign(DualSignature.ReleaseContext, json));
    }

    /// <summary>slh_sign (algorithm 22); randomizer: PK.seed for the deterministic variant.</summary>
    public byte[] SignSlhDsa(byte[] message, byte[] context, byte[]? randomizer = null)
    {
        var signature = new byte[SlhDsa128s.SignatureSize];
        byte[] hashed = [.. randomizer ?? _key[..N], 0, (byte)context.Length, .. context, .. message];
        HMACSHA256.HashData(_prf, hashed)[..N].CopyTo(signature, 0);
        var digest = new byte[SlhDsa128s.DigestSize];
        SlhDsa128s.DigestOf(signature.AsSpan(0, N), _key, context, message, digest);
        var (tree, leaf) = SlhDsa128s.Position(digest);

        // FORS: of every tree the secret value the digest points at, and its neighbours up to the root
        var at = N;
        var roots = new byte[SlhDsa128s.Trees * N];
        for (var i = 0; i < SlhDsa128s.Trees; i++)
        {
            var first = (uint)i << SlhDsa128s.TreeHeight;
            var index = SlhDsa128s.ForsIndex(digest, i);
            Hash(0, tree, SlhDsa128s.AddressType.ForsSecret, leaf, 0, first + index, _seed).CopyTo(signature, at);
            at += N;
            var nodes = Tree(0, tree, SlhDsa128s.AddressType.ForsTree, leaf, first, 1 << SlhDsa128s.TreeHeight, l =>
                Hash(0, tree, SlhDsa128s.AddressType.ForsTree, leaf, 0, l, Hash(0, tree, SlhDsa128s.AddressType.ForsSecret, leaf, 0, l, _seed)));
            at = Neighbours(nodes, index, signature, at);
            nodes[^1][0].CopyTo(roots, i * N);
        }

        var node = Hash(0, tree, SlhDsa128s.AddressType.ForsRoots, leaf, 0, 0, roots);

        // the hypertree: every layer signs the root of the one below
        for (var layer = 0; layer < SlhDsa128s.Layers; layer++)
        {
            var digits = new byte[SlhDsa128s.Chains];
            SlhDsa128s.Digits(node, digits);
            for (var c = 0; c < SlhDsa128s.Chains; c++)
            {
                Chain(layer, tree, leaf, c, digits[c]).CopyTo(signature, at);
                at += N;
            }

            var nodes = Nodes(layer, tree);
            at = Neighbours(nodes, leaf, signature, at);
            node = nodes[^1][0];
            leaf = (uint)(tree & (Leaves - 1));
            tree >>= SlhDsa128s.LayerHeight;
        }

        return signature;
    }

    public void Dispose() => _p384.Dispose();

    private static int Neighbours(byte[][][] nodes, uint index, byte[] signature, int at)
    {
        for (var height = 0; height < nodes.Length - 1; height++)
        {
            nodes[height][(index >> height) ^ 1].CopyTo(signature, at);
            at += N;
        }

        return at;
    }

    // one tree of the hypertree: its leaves are the public keys of WOTS+
    private byte[][][] Nodes(int layer, ulong tree) => Tree(layer, tree, SlhDsa128s.AddressType.Tree, 0, 0, Leaves, leaf =>
    {
        var ends = new byte[SlhDsa128s.Chains * N];
        for (var c = 0; c < SlhDsa128s.Chains; c++)
        {
            Chain(layer, tree, leaf, c, SlhDsa128s.ChainEnd).CopyTo(ends, c * N);
        }

        return Hash(layer, tree, SlhDsa128s.AddressType.WotsKey, leaf, 0, 0, ends);
    });

    // all the nodes of a tree, height by height
    private byte[][][] Tree(int layer, ulong tree, SlhDsa128s.AddressType type, uint pair, uint first, int count, Func<uint, byte[]> leaf)
    {
        var level = new byte[count][];
        Parallel.For(0, count, i => level[i] = leaf(first + (uint)i));
        var all = new List<byte[][]> { level };
        for (uint height = 1; level.Length > 1; height++)
        {
            var below = level;
            level = [.. Enumerable.Range(0, below.Length / 2).Select(i =>
                Hash(layer, tree, type, pair, height, (first >> (int)height) + (uint)i, [.. below[2 * i], .. below[(2 * i) + 1]]))];
            all.Add(level);
        }

        return [.. all];
    }

    private byte[] Chain(int layer, ulong tree, uint leaf, int chain, int steps)
    {
        var value = Hash(layer, tree, SlhDsa128s.AddressType.WotsSecret, leaf, (uint)chain, 0, _seed);
        for (uint step = 0; step < steps; step++)
        {
            value = Hash(layer, tree, SlhDsa128s.AddressType.WotsHash, leaf, (uint)chain, step, value);
        }

        return value;
    }

    private byte[] Hash(int layer, ulong tree, SlhDsa128s.AddressType type, uint first, uint second, uint third, byte[] values)
    {
        var tweak = new SlhDsa128s.Tweak(stackalloc byte[SlhDsa128s.Tweak.Size + values.Length], _key.AsSpan(0, N));
        tweak.Tree(layer, tree);
        tweak.Use(type, first, second, third);
        var result = new byte[N];
        tweak.Hash(values, result);
        return result;
    }
}
