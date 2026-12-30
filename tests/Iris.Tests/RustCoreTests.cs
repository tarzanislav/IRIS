using System.Text.Json.Nodes;
using Iris.Learning;
using Iris.Memory;
using Iris.Model;
using Iris.Numerics;
using Iris.Translation;

namespace Iris.Tests;

/// <summary>
/// The core in Rust through its C interface against the core in C#: the same tokens, scores and texts. Without the library
/// (native/, cargo build --release) there is nothing to compare; CI builds it and sets IRIS_REQUIRE_RUST=1.
/// </summary>
public static class RustCoreTests
{
    private static readonly string[] Sentences =
        ["the film premiere is tonight.", "the night is new.", "film", "New film night premiere tonight film.", "Čo je to? 🎬 \ud83c film", ">> night"];

    [Test]
    public static void BothCoresGiveTheSameToTheBit()
    {
        if (!IsHere())
        {
            return;
        }

        Assert.Equal(Provenance.Behaviour, RustCore.Behaviour, "both cores have the same number of behaviour");
        using var tiny = TinyModel.Create();
        var translator = Translator.Load(tiny.Path);
        using var core = RustCore.Open([new RustStep("en-sk", tiny.Path)]);
        foreach (var beams in new int?[] { 1, 2, null })
        {
            foreach (var (sentence, other) in Sentences.Zip(core.RunModel(Sentences, beams)))
            {
                Same(translator.RunModel(sentence, beams), other, $"{sentence} (beams {beams})");
            }
        }

        // with what was learned
        var adapter = Adapter.Create(translator.Model, ModelFile.Sha256(tiny.Path), rank: 2, targets: ["q", "v", "o", "1"]);
        foreach (var low in adapter.Layers.Values)
        {
            Array.Fill(low.B, 0.3f);
        }

        var path = Path.GetTempFileName();
        try
        {
            adapter.Save(path);
            var learned = translator.WithAdapter(adapter, ModelFile.Sha256(tiny.Path));
            using var learnedCore = RustCore.Open([new RustStep("en-sk", tiny.Path, Adapter: path)]);
            foreach (var (sentence, other) in Sentences.Zip(learnedCore.RunModel(Sentences)))
            {
                Same(learned.RunModel(sentence), other, $"{sentence} (adapter)");
            }
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Test]
    public static void BothCoresUseTheFilesOfTheUserAlike()
    {
        if (!IsHere())
        {
            return;
        }

        using var tiny = TinyModel.Create();
        var folder = Directory.CreateTempSubdirectory("iris-rust-").FullName;
        try
        {
            string glossary = Path.Combine(folder, "g.tsv"), terms = Path.Combine(folder, "t.tsv"), memory = Path.Combine(folder, "m.jsonl"), avoid = Path.Combine(folder, "a.txt");
            File.WriteAllText(glossary, "premiere\tPremiéra\nnew\n");
            File.WriteAllText(terms, "night|nights\tfilm|films\n");
            TranslationMemory.Open(memory).Remember("film", "z pamäte \"tak\"");
            var translator = Translator.Load(tiny.Path);
            var word = translator.RunModel(Sentences[0]).Text.Split(' ').FirstOrDefault(w => w.Length > 0 && w.All(char.IsLetter)) ?? "film";
            File.WriteAllText(avoid, word + "*\n");

            // a sentence comes back from C# as it was, from the Rust core as valid Unicode, so the damaged one is left out here
            var text = string.Join("\n\n  ", Sentences.Where(s => !s.StartsWith("Čo", StringComparison.Ordinal)).Append("Čo je to? 🎬"));
            var expected = translator.TranslateText(text, null, TranslationMemory.Open(memory), Glossary.Load(glossary), terms: Terms.Load(terms), avoid: AvoidedWords.Load(avoid));
            using var core = RustCore.Open([new RustStep("en-sk", tiny.Path, Glossary: glossary, Terms: terms)], memory, avoid);
            var calls = new List<int>();
            var given = core.Translate([text, "", text], threads: 2, progress: (done, _) => calls.Add(done));
            Assert.Equal(3, given.Count, "as many as were given");
            Assert.True(given[1] is { Text: "", Sentences.Count: 0 }, "an empty text stays empty");
            foreach (var translation in new[] { given[0], given[2] })
            {
                Assert.Equal(expected.Text, translation.Text, "the same text");
                Assert.Sequence(expected.Sentences, translation.Sentences, "the same sentences, origins and notes");
            }

            Assert.True(calls[^1] == 3 && calls.Zip(calls.Skip(1)).All(c => c.First < c.Second), $"progress: {string.Join(' ', calls)}");
            Assert.True(expected.Sentences.Any(s => s.Origin == TranslationOrigin.Memory), "the memory was used");

            // both cores tell alike what the translations were made with
            RustStep[] route = [new("en-cs", tiny.Path, Glossary: glossary, Terms: terms), new("cs-sk", tiny.Path, Glossary: Path.Combine(folder, "none.tsv"))];
            foreach (var beams in new int?[] { null, 1 })
            {
                JsonObject mine = Provenance.Of($"rust {RustCore.Version}", route, beams, memory, avoid), others = RustCore.ProvenanceOf(route, beams, memory, avoid);
                mine.Remove("iris");
                var shown = $"{mine.ToJsonString()} | {others.ToJsonString()}";
                if (mine["arithmetic"]!.GetValue<string>() != others["arithmetic"]!.GetValue<string>())
                {
                    // the C# core without AVX2 (as CI runs it) rounds otherwise than the core in Rust: other ids, the rest alike
                    Assert.True(mine["id"]!.GetValue<string>() != others["id"]!.GetValue<string>(), shown);
                    foreach (var o in new[] { mine, others })
                    {
                        o.Remove("id");
                        o.Remove("arithmetic");
                    }
                }

                Assert.True(JsonNode.DeepEquals(mine, others), shown);
            }
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    [Test]
    public static void ErrorsAndCancellationComeBackFromTheRustCore()
    {
        if (!IsHere())
        {
            return;
        }

        Assert.Throws<InvalidOperationException>(() => RustCore.Open([new RustStep("en-sk", "/no/such/model")]), "a missing model");
        Assert.Throws<InvalidOperationException>(() => RustCore.Open([]), "an empty route");
        using var tiny = TinyModel.Create();
        using var core = RustCore.Open([new RustStep("en-sk", tiny.Path)]);
        using var cancel = new CancellationTokenSource();
        var done = 0;
        Assert.Throws<OperationCanceledException>(
            () => core.Translate(Sentences, threads: 1, progress: (n, _) => { done = n; cancel.Cancel(); }, cancellation: cancel.Token), "cancelled in the middle");
        Assert.True(done < Sentences.Length, "it stopped before the end");
        Assert.Throws<FormatException>(() => core.Translate(Sentences, progress: (_, _) => throw new FormatException("mine")), "an exception of the caller comes back to it");
        Assert.Equal(Sentences.Length, core.Translate(Sentences).Count, "and the route still works");
    }

    private static bool IsHere()
    {
        var isHere = RustCore.Version is not null;
        Assert.True(isHere || Environment.GetEnvironmentVariable("IRIS_REQUIRE_RUST") != "1", "the library iris_core is missing (cargo build --release in native/)");
        return isHere;
    }

    // to the bit where both compute with AVX2 and FMA; the C# core has other vectors on other processors, so its last bits differ there
    private static void Same(TranslationResult expected, TranslationResult given, string what)
    {
        Assert.Sequence(expected.SourceIds, given.SourceIds, $"source ids: {what}");
        Assert.Sequence(expected.OutputIds, given.OutputIds, $"output ids: {what}");
        Assert.Equal(expected.Text, given.Text, $"text: {what}");
        if (RowKernels.Supported)
        {
            Assert.Equal(BitConverter.SingleToUInt32Bits(expected.Score), BitConverter.SingleToUInt32Bits(given.Score), $"score: {what}");
        }
        else
        {
            Assert.True(Math.Abs(expected.Score - given.Score) < 1e-4f, $"score: {what}: {expected.Score} and {given.Score}");
        }
    }
}
