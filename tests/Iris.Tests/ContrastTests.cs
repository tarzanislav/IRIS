using System.Diagnostics;
using System.Text;
using Iris.Evaluation;
using Iris.Learning;
using Iris.Translation;

namespace Iris.Tests;

/// <summary>Contrastive evaluation of error types: forced decoding, the sets and iris contrast.</summary>
public static class ContrastTests
{
    // an invented example in the format of tools/reference/errors
    private static readonly string[] Set =
    [
        "id\ttype\tsource\tcorrect\twrong\tnote",
        "en-sk-001\tvid\tDon't open the window.\tNeotváraj okno.\tNeotvor okno.\tZákaz – nedokonavý vid.",
        "en-sk-002\tvalencia\tWe are waiting for the bus.\tČakáme na autobus.\tČakáme pre autobus. | Čakáme autobus.\tčakať na",
        "en-sk-003\tvid\tI will finish it tomorrow.\tZajtra to dokončím.\tZajtra to budem dokončiť.\tbez budem",
    ];

    [Test]
    public static void ForcedDecodingGivesWhatLearningComputes()
    {
        // the loss of learning (cross entropy of the right tokens, computed for the whole translation at once) is the
        // forced score with the opposite sign, per token; a new adapter changes nothing
        using var tiny = TinyModel.Create();
        var translator = Translator.Load(tiny.Path);
        var trainer = new MarianTrainer(translator.Model, Adapter.Create(translator.Model, "test", rank: 2, alpha: 4));
        foreach (var (sentence, translation) in new[] { ("The film premiere is tonight.", "film night"), ("night", "film"), ("film film", "the night") })
        {
            var source = translator.Tokenizer.Encode(sentence);
            var target = translator.Tokenizer.EncodeTarget(translation);
            var forced = translator.TargetLogProbability(source, target);
            Assert.Near(-trainer.Loss([new TrainingPair(source, target)]) * target.Length, forced, 1e-4 * target.Length, $"forced score of \"{translation}\"");
            Assert.True(forced < 0, "a log-probability is negative");
            Assert.Near(forced, translator.TargetLogProbability(sentence, translation), 1e-9, "texts as their ids");
        }

        Assert.Throws<ArgumentException>(() => translator.TargetLogProbability("night", string.Join(' ', Enumerable.Repeat("film", 40))), "longer than the model");
    }

    [Test]
    public static void AnItemPassesOnlyWhenTheRightTranslationIsTheMostProbable()
    {
        var items = Contrast.Parse(Set);
        Assert.Equal(3, items.Count, "items");
        Assert.Sequence(["Čakáme pre autobus.", "Čakáme autobus."], items[1].Wrong, "wrong translations separated by |");

        // an invented scorer: shorter is more probable, so "Neotvor okno." and "Čakáme autobus." beat the right ones
        var scores = Contrast.Evaluate(items, (_, text) => -text.Length);
        Assert.Sequence([false, false, true], scores.Select(s => s.Passed), "passed");
        Assert.Equal("Čakáme autobus.", scores[1].BestWrongText, "the best wrong translation");
        var tie = Contrast.Evaluate(items.Take(1), (_, _) => -1);
        Assert.True(!tie[0].Passed, "a tie does not pass");

        var report = Contrast.Report(scores);
        Assert.Equal(3, report.Count, "a line per type and one in all");
        Assert.True(report[0].StartsWith("vid", StringComparison.Ordinal) && report[0].Contains("1/2", StringComparison.Ordinal), report[0]);
        Assert.True(report[1].Contains("0/1", StringComparison.Ordinal) && report[2].Contains("1/3", StringComparison.Ordinal), string.Join(" / ", report));

        Assert.Throws<FormatException>(() => Contrast.Parse(["id\ttype\tsource"]), "another header");
        Assert.Throws<FormatException>(() => Contrast.Parse([Set[0], "x\tvid\tsource\tright\t\tnote"]), "no wrong translation");
        Assert.Throws<FormatException>(() => Contrast.Parse([Set[0], "x\tvid\tsource\tright\ta | \tnote"]), "an empty wrong translation");
    }

    [Test]
    public static void TheSetsOfTheRepositoryAreReadable()
    {
        var root = AppContext.BaseDirectory;
        while (!File.Exists(Path.Combine(root, "Iris.slnx")))
        {
            root = Path.GetDirectoryName(root) ?? throw new InvalidOperationException("the repository is not above the tests");
        }

        var count = 0;
        foreach (var path in Directory.EnumerateFiles(Path.Combine(root, "tools", "reference", "errors"), "errors-*.tsv"))
        {
            var items = Contrast.Read(path);
            Assert.True(items.Count > 0 && items.All(i => !i.Wrong.Contains(i.Correct)), $"{Path.GetFileName(path)}: items, the right one not among the wrong");
            count += items.Count;
        }

        Assert.True(count >= 200, $"{count} items in the sets");
    }

    [Test]
    public static void IrisContrastReportsPerType()
    {
        using var tiny = TinyModel.Create();
        var set = Path.Combine(Path.GetTempPath(), $"iris-contrast-{Guid.NewGuid():N}.tsv");
        try
        {
            File.WriteAllLines(set, Set, new UTF8Encoding(false));
            var start = new ProcessStartInfo("dotnet")
            {
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                StandardOutputEncoding = Encoding.UTF8,
            };
            foreach (var argument in new[] { Path.Combine(AppContext.BaseDirectory, "iris.dll"), "contrast", tiny.Path, set, "--show" })
            {
                start.ArgumentList.Add(argument);
            }

            using var process = Process.Start(start)!;
            var error = process.StandardError.ReadToEndAsync();
            var output = process.StandardOutput.ReadToEnd();
            process.WaitForExit();
            Assert.Equal(0, process.ExitCode, $"it worked: {error.Result}");
            var lines = output.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
            Assert.True(lines.Any(l => l.StartsWith("vid ", StringComparison.Ordinal) && l.Contains("/2", StringComparison.Ordinal)), output);
            Assert.True(lines.Any(l => l.StartsWith("valencia ", StringComparison.Ordinal) && l.Contains("/1", StringComparison.Ordinal)), output);
            Assert.True(lines.Any(l => l.StartsWith("all ", StringComparison.Ordinal) && l.Contains("/3", StringComparison.Ordinal)), output);
        }
        finally
        {
            File.Delete(set);
        }
    }
}
