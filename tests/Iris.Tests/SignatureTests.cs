using System.Text;
using System.Text.Json.Nodes;
using Iris.Lab;

namespace Iris.Tests;

/// <summary>The signatures of the releases: the algorithm, the file with both of them, the keys and the manifest.</summary>
internal static class SignatureTests
{
    private static string Folder => Path.Combine(AppContext.BaseDirectory, "testdata", "signature");

    [Test]
    public static void SlhDsaAnswersAsNistSays()
    {
        var (right, wrong) = (0, 0);
        foreach (var file in new[] { "slh_dsa_sha2_128s_sigVer.json", "slh_dsa_sha2_128s_sigGen.json" })
        {
            foreach (var t in Read(file)["tests"]!.AsArray().OfType<JsonObject>())
            {
                var expected = t["testPassed"]?.GetValue<bool>() ?? true;
                Assert.Equal(expected, SlhDsa128s.Verify(Bytes(t, "pk"), Bytes(t, "message"), Bytes(t, "context"), Bytes(t, "signature")),
                    $"{file}, test {t["tcId"]} ({t["reason"]})");
                _ = expected ? right++ : wrong++;
            }
        }

        Assert.True(right >= 8 && wrong >= 7, $"both kinds of vectors are there ({right} right, {wrong} wrong)");
    }

    [Test]
    public static void TheSignerOfTheTestsSignsAsNistSays()
    {
        // one deterministic signature and one with added randomness, the same to the byte
        var tests = Read("slh_dsa_sha2_128s_sigGen.json")["tests"]!.AsArray().OfType<JsonObject>().ToList();
        foreach (var t in new[] { tests.First(t => t["additionalRandomness"] is null), tests.Last(t => t["additionalRandomness"] is not null) })
        {
            using var signer = new TestSigner(Bytes(t, "sk"));
            Assert.Sequence(Bytes(t, "pk"), signer.Public.SlhDsa, $"the public key of test {t["tcId"]}");
            var signature = signer.SignSlhDsa(Bytes(t, "message"), Bytes(t, "context"), t["additionalRandomness"] is null ? null : Bytes(t, "additionalRandomness"));
            Assert.True(signature.AsSpan().SequenceEqual(Bytes(t, "signature")), $"the signature of test {t["tcId"]}");
        }
    }

    [Test]
    public static void EveryChangedByteOfAnSlhDsaSignatureIsSeen()
    {
        var t = Read("slh_dsa_sha2_128s_sigGen.json")["tests"]!.AsArray().OfType<JsonObject>().First();
        var (key, message, context, signature) = (Bytes(t, "pk"), Bytes(t, "message"), Bytes(t, "context"), Bytes(t, "signature"));
        for (var i = 0; i < signature.Length; i += 13)
        {
            signature[i] ^= (byte)(1 << (i % 8));
            Assert.True(!SlhDsa128s.Verify(key, message, context, signature), $"a changed bit of byte {i}");
            signature[i] ^= (byte)(1 << (i % 8));
        }

        for (var i = 0; i < key.Length; i++)
        {
            key[i] ^= 0x80;
            Assert.True(!SlhDsa128s.Verify(key, message, context, signature), $"a changed bit of byte {i} of the key");
            key[i] ^= 0x80;
        }

        Assert.True(SlhDsa128s.Verify(key, message, context, signature), "unchanged again it is right");
        Assert.True(!SlhDsa128s.Verify(key, message, [1], signature), "another context");
        Assert.True(!SlhDsa128s.Verify(key, message, new byte[256], signature), "a context that is too long");
        Assert.True(!SlhDsa128s.Verify([], message, context, signature) && !SlhDsa128s.Verify(key, message, context, []), "nothing at all");
    }

    [Test]
    public static void BothSignaturesOfTheSharedFormAreNeeded()
    {
        var a = Vector.Read("orchidea.json");
        var b = Vector.Read("openssl.json");
        var keys = new ReleaseKeys(a.Keys, b.Keys);
        Assert.Equal(DualSignature.FileSize, a.File.Length, "the size of the file");
        Assert.True(DualSignature.Verify(a.Context, a.Message, a.File, keys), "the vector of ORCHIDEA with the main pair");
        Assert.True(DualSignature.Verify(b.Context, b.Message, b.File, keys), "the vector of OpenSSL with the spare pair");

        void Refused(string what, string context, byte[] message, byte[] file, ReleaseKeys? with = null) =>
            Assert.True(!DualSignature.Verify(context, message, file, with ?? keys), $"refused: {what}");

        Refused("another context", DualSignature.ReleaseContext, a.Message, a.File);
        Refused("an empty context", "", a.Message, a.File);
        Refused("a context with a line feed", "IRIS\n", a.Message, a.File);
        Refused("a message longer by a byte", a.Context, [.. a.Message, 0], a.File);
        Refused("a message shorter by a byte", a.Context, a.Message[..^1], a.File);

        // one signature of each: both belong to the keys of the program, but not to one pair
        var (pa, sa) = DualSignature.Parse(a.File)!.Value;
        var (pb, sb) = DualSignature.Parse(b.File)!.Value;
        if (a.Message.SequenceEqual(b.Message) && a.Context == b.Context)
        {
            Refused("the halves of two pairs", a.Context, a.Message, TestSigner.File(pa, sb));
            Refused("the halves of two pairs the other way", a.Context, a.Message, TestSigner.File(pb, sa));
        }

        Refused("keys of two pairs", a.Context, a.Message, a.File, new ReleaseKeys(new(a.Keys.P384, b.Keys.SlhDsa), new(b.Keys.P384, a.Keys.SlhDsa)));
        Refused("only the keys of the other", a.Context, a.Message, a.File, new ReleaseKeys(b.Keys, b.Keys));
        Refused("empty keys", a.Context, a.Message, a.File, new ReleaseKeys(new([], []), new([], [])));
        Refused("an empty key of P-384", a.Context, a.Message, a.File, new ReleaseKeys(new([], a.Keys.SlhDsa), new([], a.Keys.SlhDsa)));
        Refused("an empty key of SLH-DSA", a.Context, a.Message, a.File, new ReleaseKeys(new(a.Keys.P384, []), new(a.Keys.P384, [])));
        var off = (byte[])a.Keys.P384.Clone();
        off[^1] ^= 1;
        Refused("a point off the curve", a.Context, a.Message, a.File, new ReleaseKeys(new(off, a.Keys.SlhDsa), new(off, a.Keys.SlhDsa)));

        byte[] Changed(byte[] data, int at)
        {
            var copy = (byte[])data.Clone();
            copy[at] ^= 1;
            return copy;
        }

        foreach (var at in new[] { 0, 47, 48, 95 })
        {
            Refused($"a changed bit of P-384 at {at}", a.Context, a.Message, TestSigner.File(Changed(pa, at), sa));
        }

        foreach (var at in new[] { 0, 16, 3000, 7855 })
        {
            Refused($"a changed bit of SLH-DSA at {at}", a.Context, a.Message, TestSigner.File(pa, Changed(sa, at)));
        }

        Refused("zeros instead of P-384", a.Context, a.Message, TestSigner.File(new byte[96], sa));
        Refused("zeros instead of SLH-DSA", a.Context, a.Message, TestSigner.File(pa, new byte[SlhDsa128s.SignatureSize]));
    }

    [Test]
    public static void TheFileWithTheSignaturesHasOneForm()
    {
        var file = Vector.Read("openssl.json").File;
        var text = Encoding.ASCII.GetString(file);
        var lines = text.Split('\n');
        Assert.True(DualSignature.Parse(file) is not null, "the right form");

        void Refused(string what, string changed) => Assert.True(DualSignature.Parse(Encoding.Latin1.GetBytes(changed)) is null, $"refused: {what}");

        Refused("nothing", "");
        Refused("line ends of Windows", text.Replace("\n", "\r\n", StringComparison.Ordinal));
        Refused("no line feed at the end", text[..^1]);
        Refused("one more line feed", text + "\n");
        Refused("a mark of UTF-8 before it", "\u00EF\u00BB\u00BF" + text);
        Refused("large digits", text.Replace(lines[1], "p384=" + lines[1][5..].ToUpperInvariant(), StringComparison.Ordinal));
        Refused("the lines in another order", $"{lines[1]}\n{lines[0]}\n{lines[2]}\n");
        Refused("a line twice", $"{lines[0]}\n{lines[1]}\n{lines[1]}\n{lines[2]}\n");
        Refused("another algorithm", text.Replace("128s", "128f", StringComparison.Ordinal));
        Refused("a space instead of a digit", text.Remove(60, 1).Insert(60, " "));
        Refused("a space in base64", text.Remove(5000, 1).Insert(5000, " "));
        Refused("a line feed in base64", text.Remove(5000, 1).Insert(5000, "\n"));
        Refused("a character of another alphabet", text.Remove(5000, 1).Insert(5000, "-"));
        Refused("a zero byte", text.Remove(5000, 1).Insert(5000, "\0"));

        // 7856 bytes leave four unused bits in base64: they must be zero
        var end = text.IndexOf('=', text.IndexOf("slhdsa=", StringComparison.Ordinal) + 7);
        const string Alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        Refused("an unused bit that is not zero", text.Remove(end - 1, 1).Insert(end - 1, Alphabet[Alphabet.IndexOf(text[end - 1]) + 1].ToString()));
    }

    [Test]
    public static void TheKeysOfTheReleasesAreReadStrictly()
    {
        var (a, b) = (Vector.Read("orchidea.json").Keys, Vector.Read("openssl.json").Keys);
        string Text(SigningPair main, SigningPair spare) =>
            $"p384-main={Convert.ToHexStringLower(main.P384)}\nslhdsa-main={Convert.ToHexStringLower(main.SlhDsa)}\n" +
            $"p384-backup={Convert.ToHexStringLower(spare.P384)}\nslhdsa-backup={Convert.ToHexStringLower(spare.SlhDsa)}\n";
        var text = Text(a, b);
        var keys = ReleaseKeys.Parse(text);
        Assert.True(keys is not null && keys.Main.P384.SequenceEqual(a.P384) && keys.Main.SlhDsa.SequenceEqual(a.SlhDsa) &&
            keys.Spare.P384.SequenceEqual(b.P384) && keys.Spare.SlhDsa.SequenceEqual(b.SlhDsa), "the four keys");
        Assert.True(ReleaseKeys.Parse(Text(a, a)) is null, "a spare pair that is the main one");
        Assert.True(ReleaseKeys.Parse(Text(a, new(b.P384, a.SlhDsa))) is null, "a spare pair with a key of the main one");
        Assert.True(ReleaseKeys.Parse("p384-main=\nslhdsa-main=\np384-backup=\nslhdsa-backup=\n") is null, "no keys yet");
        Assert.True(ReleaseKeys.Parse(Text(a, new(b.P384, []))) is null, "one key missing");
        Assert.True(ReleaseKeys.Parse(text.Replace("\n", "\r\n", StringComparison.Ordinal)) is null, "line ends of Windows");
        Assert.True(ReleaseKeys.Parse(text + "\n") is null && ReleaseKeys.Parse(text[..^1]) is null, "another number of lines");
        Assert.True(ReleaseKeys.Parse(text.ToUpperInvariant()) is null, "large letters");
        Assert.Equal(39, ReleaseKeys.Fingerprint(Encoding.ASCII.GetBytes(text)).Length, "the short form for the paper");
    }

    [Test]
    public static void TheKeysInTheProgramsAreNotTestKeys()
    {
        using var stream = typeof(LabUpdates).Assembly.GetManifestResourceStream("release-keys.txt");
        Assert.True(stream is not null, "the programs carry the file of the keys");
        using var reader = new StreamReader(stream!, Encoding.ASCII);
        var text = reader.ReadToEnd();
        if (text == "p384-main=\nslhdsa-main=\np384-backup=\nslhdsa-backup=\n")
        {
            throw new SkipException("there are no keys of the releases yet");
        }

        Assert.True(ReleaseKeys.Parse(text) is not null, "the keys are in order");
        foreach (var test in new[] { Vector.Read("orchidea.json").Keys, Vector.Read("openssl.json").Keys })
        {
            Assert.True(!text.Contains(Convert.ToHexStringLower(test.P384), StringComparison.Ordinal) && !text.Contains(Convert.ToHexStringLower(test.SlhDsa), StringComparison.Ordinal),
                "the public test keys are not among them");
        }
    }

    [Test]
    public static void AManifestIsBelievedOnlyWithBothSignatures()
    {
        using var main = new TestSigner();
        using var spare = new TestSigner();
        var keys = main.With(spare);
        var program = Enumerable.Range(0, 5000).Select(i => (byte)(i * 7)).ToArray();
        var (json, signature) = main.Manifest("1.2.3", (UpdateManifest.Agent, program));
        var manifest = LabUpdates.Open(json, signature, keys);
        Assert.True(manifest is { Version: "1.2.3", Files.Count: 1 } && manifest.Commit == new string('a', 40), "a signed manifest is believed");
        Assert.True(LabUpdates.Matches(manifest!.File(UpdateManifest.Agent)!, program), "and the file that matches it");
        var changed = (byte[])program.Clone();
        changed[100] ^= 1;
        Assert.True(!LabUpdates.Matches(manifest.File(UpdateManifest.Agent)!, changed), "a changed file is not");
        Assert.True(LabUpdates.Open(json, signature, spare.With(main)) is not null, "the spare pair is believed as well");
        Assert.True(LabUpdates.Open(json, signature, null) is null, "without keys nothing is believed");
        using var stranger = new TestSigner();
        Assert.True(LabUpdates.Open(json, signature, spare.With(stranger)) is null, "the keys of others are not");

        var text = Encoding.UTF8.GetString(json);
        Assert.True(LabUpdates.Open(Encoding.UTF8.GetBytes(text.Replace("1.2.3", "9.2.3", StringComparison.Ordinal)), signature, keys) is null, "a changed manifest is not");
        Assert.True(LabUpdates.Open([.. json, (byte)'\n'], signature, keys) is null, "one more line feed is a change");
        Assert.True(LabUpdates.IsNewer("0.10.0", "0.9.9") && !LabUpdates.IsNewer("0.4.0", "0.4.0") && !LabUpdates.IsNewer("x", "0.1.0"), "versions compare as numbers");

        // what the manifest must not say, even when it is signed
        void Refused(string what, string was, string now)
        {
            var other = text.Replace(was, now, StringComparison.Ordinal);
            Assert.True(other != text, $"the test changes something: {what}");
            Assert.Throws<FormatException>(() => UpdateManifest.Parse(Encoding.UTF8.GetBytes(other)), what);
        }

        _ = UpdateManifest.Parse(json);
        Refused("another format", "\"format\":2", "\"format\":1");
        Refused("another product", "iris-network", "iris-lab");
        Refused("a strange version", "1.2.3", "1.2");
        Refused("no commit", new string('a', 40), "main");
        Refused("a time of another form", "2027-01-02T10:00:00Z", "2. 1. 2027");
        Refused("a path in a name", "iris-agent", "../agent");
        Refused("a folder in a name", "iris-agent", "a/agent");
        Refused("a hidden name", "iris-agent", ".agent");
        Refused("a size below zero", "5000", "-1");
        Refused("a short hash", "\"sha256\":\"", "\"sha256\":\"a");
        Assert.Throws<FormatException>(() => UpdateManifest.Parse(Encoding.UTF8.GetBytes(text.Replace("\"files\":[", "\"files\":[" + text[(text.IndexOf("\"files\":[", StringComparison.Ordinal) + 9)..^2] + ",", StringComparison.Ordinal))), "a file twice");
    }

    [Test]
    public static void AnOlderProgramIsNotTakenEvenWhenItIsSigned()
    {
        using var main = new TestSigner();
        using var spare = new TestSigner();
        LabUpdates.KeysOverride = main.With(spare);
        try
        {
            byte[] program = [1, 2, 3, 4, 5];
            LabMessage Offer(TestSigner signer, string version, byte[]? data = null)
            {
                var (json, signature) = signer.Manifest(version, (UpdateManifest.Agent, program));
                return new LabMessage(MessageKind.Update, new JsonObject { ["manifest"] = Convert.ToBase64String(json), ["signature"] = Convert.ToBase64String(signature) }, data ?? program);
            }

            Assert.True(LabAgent.Accepted(Offer(main, "99.0.0")) is not null, "a newer one is taken");
            Assert.True(LabAgent.Accepted(Offer(spare, "99.0.0")) is not null, "also with the spare pair");
            Assert.True(LabAgent.Accepted(Offer(main, "0.0.1")) is null, "an older one is not");
            Assert.True(LabAgent.Accepted(Offer(main, LabUpdates.Version)) is null, "nor the same one");
            Assert.True(LabAgent.Accepted(Offer(main, "99.0.0", [1, 2, 3, 4, 6])) is null, "nor another file");
            using var stranger = new TestSigner();
            Assert.True(LabAgent.Accepted(Offer(stranger, "99.0.0")) is null, "nor one signed by somebody else");
        }
        finally
        {
            LabUpdates.KeysOverride = null;
        }
    }

    private static JsonObject Read(string name) => JsonNode.Parse(File.ReadAllText(Path.Combine(Folder, name)))!.AsObject();

    private static byte[] Bytes(JsonObject test, string name) => Convert.FromHexString(test[name]?.GetValue<string>() ?? "");

    private sealed record Vector(string Context, byte[] Message, SigningPair Keys, byte[] File)
    {
        public static Vector Read(string name)
        {
            var v = SignatureTests.Read(name);
            return new Vector(v["kontext"]!.GetValue<string>(), Bytes(v, "sprava_hex"), new SigningPair(Bytes(v, "p384"), Bytes(v, "slhdsa")),
                Encoding.ASCII.GetBytes(v["podpis"]!.GetValue<string>()));
        }
    }
}
