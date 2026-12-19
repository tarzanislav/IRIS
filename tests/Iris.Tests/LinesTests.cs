using System.Diagnostics;
using System.Text;
using System.Text.Json.Nodes;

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
