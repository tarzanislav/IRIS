using System.Diagnostics;
using System.Text;
using System.Text.Json.Nodes;
using Iris.Model;

namespace Iris.Tests;

/// <summary>iris lines as other programs call it: a separate process, JSON in, JSON out, progress on the error output.</summary>
public static class LinesTests
{
    [Test]
    public static void LinesTranslatesAListThroughCzechAndAnswersInJson()
    {
        var folder = Directory.CreateTempSubdirectory("iris-lines-").FullName;
        var home = Directory.CreateTempSubdirectory("iris-home-").FullName;
        try
        {
            using var tiny = TinyModel.Create();
            // as downloaded from a release: ru → cs and cs → sk, no direct ru → sk
            File.Copy(tiny.Path, Path.Combine(folder, "opus-mt-tc-big-zle-zlw-ru-cs-int8.iris"));
            File.Copy(tiny.Path, Path.Combine(folder, "cs-sk.iris"));
            File.Copy(tiny.Path, Path.Combine(folder, "opus-mt-en-sk-int8.iris"));
            File.Copy(tiny.Path, Path.Combine(folder, "ru-en.iris"));
            File.WriteAllText(Path.Combine(home, "memory-ru-sk.jsonl"),
                new JsonObject { ["source"] = "night", ["target"] = "noc zo pamäte" }.ToJsonString() + "\n", new UTF8Encoding(false));

            var (code, output, error) = Run(["lines", "--models", folder, "--from", "ru", "--to", "sk", "--greedy"],
                """{"lines": ["the film premiere is tonight.", "", "night", "film film"]}""", home);
            Assert.Equal(0, code, $"it worked: {error}");
            var answer = JsonNode.Parse(output)!.AsObject();
            Assert.True(answer["format"]!.GetValue<int>() == 1 && answer["from"]!.GetValue<string>() == "ru" && answer["to"]!.GetValue<string>() == "sk", "the head");
            Assert.Sequence(["ru-cs", "cs-sk"], answer["route"]!.AsArray().Select(n => n!.GetValue<string>()), "through Czech, not English");
            var lines = answer["lines"]!.AsArray().Select(n => n!.GetValue<string>()).ToList();
            Assert.True(lines.Count == 4 && lines[1] == "" && lines[2] == "noc zo pamäte", $"same order, empty stays empty, the owner's memory: {output}");
            Assert.True(error.Split('\n', StringSplitOptions.RemoveEmptyEntries).Last().Contains("\"done\":4", StringComparison.Ordinal), "progress on the error output");

            // what the translations were made with: files only as SHA-256, never their paths
            JsonObject Made(params string[] more)
            {
                var (_, text, _) = Run(["lines", "--models", folder, "--from", "ru", "--to", "sk", .. more], "[\"film\"]", home);
                Assert.True(!text.Contains(Path.GetFileName(home), StringComparison.Ordinal) && !text.Contains(Path.GetFileName(folder), StringComparison.Ordinal), $"no paths: {text}");
                return JsonNode.Parse(text)!["provenance"]!.AsObject();
            }

            string Id(JsonObject made) => made["id"]!.GetValue<string>();
            var first = Made();
            Assert.Equal(ModelFile.Sha256(tiny.Path), first["models"]![1]!["sha256"]!.GetValue<string>(), "the second model");
            Assert.True(first["memory"] is not null && first["avoid"] is null, "the memory was there, words to avoid not");
            Assert.Equal(Id(first), Id(Made()), "the same again");
            Assert.Equal(Id(first), Id(Made("--no-memory")), "the memory does not change the identity");
            Assert.True(Id(first) != Id(Made("--greedy")), "greedy is another one");
            File.WriteAllText(Path.Combine(home, "glossary-cs-sk.tsv"), "film\tFILM\n");
            var named = Made();
            Assert.True(Id(first) != Id(named) && named["models"]![1]!["glossary"] is not null && named["models"]![0]!["glossary"] is null, "so is a glossary of one step");
            Assert.Equal(Id(first), Id(Made("--no-glossary")), "a glossary that is not used does not count");

            (code, output, _) = Run(["lines", "--models", folder, "--from", "ru", "--to", "de"], "[\"x\"]", home);
            Assert.True(code == 1 && JsonNode.Parse(output)!["error"]!["code"]!.GetValue<string>() == "route", $"no route is a JSON error: {output}");
            (code, output, _) = Run(["lines", "--models", folder, "--from", "ru", "--to", "sk"], "{\"lines\": [1, 2]}", home);
            Assert.True(code == 1 && JsonNode.Parse(output)!["error"]!["code"]!.GetValue<string>() == "input", "a list of numbers is refused");
            (code, output, _) = Run(["lines", "--models", folder, "--from", "russian", "--to", "sk"], "[]", home);
            Assert.True(code == 2 && JsonNode.Parse(output)!["error"]!["code"]!.GetValue<string>() == "usage", "a wrong language is a usage error");
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
            Directory.Delete(home, recursive: true);
        }
    }

    [Test]
    public static void LinesTakesTermsAdaptersAndWordsToAvoid()
    {
        var folder = Directory.CreateTempSubdirectory("iris-lines-").FullName;
        var home = Directory.CreateTempSubdirectory("iris-home-").FullName;
        try
        {
            using var tiny = TinyModel.Create();
            using var other = TinyModel.Create(d: 8);
            var model = Path.Combine(folder, "ru-cs.iris");
            File.Copy(tiny.Path, model);
            string[] call = ["lines", "--models", folder, "--from", "ru", "--to", "cs"];
            const string input = """["the night is new."]""";
            string Line(string output) => JsonNode.Parse(output)!["lines"]![0]!.GetValue<string>();
            string Error(string output) => JsonNode.Parse(output)!["error"]!["code"]!.GetValue<string>();
            var plain = Line(Run(call, input, home).Output);

            // the terms of the direction lie with the other files of the user
            File.WriteAllText(Path.Combine(home, "terms-ru-cs.tsv"), "night|nights\tfilm\n", new UTF8Encoding(false));
            Assert.True(Line(Run(call, input, home).Output).Contains("film", StringComparison.Ordinal), "a wanted term is there");
            Assert.Equal(plain, Line(Run([.. call, "--no-glossary"], input, home).Output), "--no-glossary leaves the terms out, too");
            File.WriteAllText(Path.Combine(home, "terms-ru-cs.tsv"), "night\n", new UTF8Encoding(false));
            var (code, output, _) = Run(call, input, home);
            Assert.True(code == 1 && Error(output) == "failed" && output.Contains("line 1", StringComparison.Ordinal), $"a damaged file of terms is named: {output}");
            File.Delete(Path.Combine(home, "terms-ru-cs.tsv"));

            var word = plain.Split(' ').First(w => w.Length > 0 && w.All(char.IsLetter));
            var avoid = Path.Combine(home, "avoid.txt");
            File.WriteAllText(avoid, word + "*\n", new UTF8Encoding(false));
            Assert.True(!Line(Run([.. call, "--avoid", avoid], input, home).Output).Split(' ').Contains(word), "a word to avoid is not there");
            (code, output, _) = Run([.. call, "--avoid", Path.Combine(home, "none.txt")], input, home);
            Assert.True(code == 1 && Error(output) == "avoid", $"a missing list is an error, not silence: {output}");

            // an adapter that changes the translation; one of another model is refused
            var adapter = Iris.Learning.Adapter.Create(Iris.Translation.Translator.Load(model).Model, Iris.Model.ModelFile.Sha256(model), rank: 2);
            foreach (var low in adapter.Layers.Values)
            {
                Array.Fill(low.B, 1f);
            }

            var learned = Path.Combine(home, "adapter.iris");
            adapter.Save(learned);
            (code, output, _) = Run([.. call, "--adapter", learned], input, home);
            Assert.True(code == 0 && Line(output) != plain, $"the adapter is used: {plain} → {output}");
            (code, output, _) = Run([.. call, "--adapter", learned, "--adapter", learned], input, home);
            Assert.True(code == 1 && Error(output) == "adapter", "two adapters for one model");
            Iris.Learning.Adapter.Create(Iris.Translation.Translator.Load(other.Path).Model, Iris.Model.ModelFile.Sha256(other.Path)).Save(learned);
            (code, output, _) = Run([.. call, "--adapter", learned], input, home);
            Assert.True(code == 1 && Error(output) == "adapter", $"an adapter of another model is an error: {output}");
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
            Directory.Delete(home, recursive: true);
        }
    }

    [Test]
    public static void VersionNamesTheVectorInstructions()
    {
        var home = Directory.CreateTempSubdirectory("iris-home-").FullName;
        try
        {
            var (code, output, _) = Run(["version"], "", home);
            Assert.Equal(0, code, "iris version works");
            Assert.True(output.StartsWith("iris ", StringComparison.Ordinal) && output.Contains($"vectors {Iris.Numerics.VectorPath.Name};", StringComparison.Ordinal),
                $"the version and the vector instructions: {output}");
        }
        finally
        {
            Directory.Delete(home, recursive: true);
        }
    }

    // the command line program next to the tests (a project reference), run as another program would
    private static (int Code, string Output, string Error) Run(string[] arguments, string input, string home)
    {
        var start = new ProcessStartInfo("dotnet")
        {
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8,
            StandardInputEncoding = new UTF8Encoding(false),
        };
        start.ArgumentList.Add(Path.Combine(AppContext.BaseDirectory, "iris.dll"));
        foreach (var argument in arguments)
        {
            start.ArgumentList.Add(argument);
        }

        start.Environment["IRIS_HOME"] = home;
        using var process = Process.Start(start)!;
        process.StandardInput.Write(input);
        process.StandardInput.Close();
        var error = process.StandardError.ReadToEndAsync();
        var output = process.StandardOutput.ReadToEnd();
        process.WaitForExit();
        return (process.ExitCode, output, error.Result);
    }
}
