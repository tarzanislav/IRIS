using System.Text.Json;
using System.Text.Json.Nodes;
using Iris.Assistant;
using Iris.Assistant.Packs;
using Iris.Learning;
using Iris.Memory;
using Iris.Model;
using Iris.Translation;

namespace Iris.Cli;

/// <summary>
/// iris lines – translation for other programs: a JSON list of texts on the standard input, the JSON list of their
/// translations in the same order on the standard output. The models come from a folder (one file per direction,
/// named after it or as in a release); without a direct one the texts go through other languages (Czech before English:
/// ru → cs → sk). The owner's translation memory of the direction, the glossaries of names and the terms of each step are
/// used; adapters (what IRIS learned) and words to avoid when the caller gives them.
/// Progress goes to the standard error as JSON lines; an error is one JSON object on the standard output.
/// </summary>
internal static class LinesCommand
{
    /// <summary>The version of the JSON this command reads and writes.</summary>
    public const int Format = 1;

    public static int Run(Options options)
    {
        try
        {
            options.NoWords();
            var models = options.Value("--models") ?? throw new LinesException("usage", "--models <folder> is needed");
            var from = Code(options.Value("--from"), "--from");
            var to = Code(options.Value("--to"), "--to");
            int? beams = options.Has("--greedy") ? 1 : options.Int("--beams", 1);
            if (!Directory.Exists(models))
            {
                throw new LinesException("models", $"the folder of models does not exist: {models}");
            }

            var lines = Read(Console.OpenStandardInput());
            var store = new PackStore(models);
            var route = store.Route(from, to)
                ?? throw new LinesException("route", $"no model or chain of models translates {from} → {to} (installed: {string.Join(", ", store.Installed())})");
            var rust = UseRust(options.Value("--core"));
            var adapters = Adapters(options.Values("--adapter"), route, store);
            var avoid = Avoided(options.Value("--avoid"));
            string? Existing(string path) => !options.Has("--no-glossary") && File.Exists(path) ? path : null;
            var steps = route.Select(p => new RustStep(p.ToString(), store.PathOf(p), adapters.GetValueOrDefault(p),
                Existing(IrisPaths.Glossary(p.ToString())), Existing(IrisPaths.Terms(p.ToString())))).ToList();
            var memory = options.Has("--no-memory") ? null : IrisPaths.Memory($"{from}-{to}");
            // the files are read while the translation runs
            var provenance = Task.Run(() => Provenance.Of(rust ? $"rust {RustCore.Version}" : "csharp", steps, beams, memory, options.Value("--avoid")));
            var translations = new JsonArray();
            var error = Console.Error;
            if (rust)
            {
                foreach (var text in WithRust(lines, beams, options, steps, memory))
                {
                    translations.Add((JsonNode?)text);
                }

                return Answer(from, to, route, translations, provenance);
            }

            var service = new TranslationService(
                store,
                pair => options.Has("--no-memory") ? TranslationMemory.InMemory() : TranslationMemory.Open(IrisPaths.Memory(pair.ToString())),
                pair => !options.Has("--no-glossary") && File.Exists(IrisPaths.Glossary(pair.ToString())) ? Glossary.Load(IrisPaths.Glossary(pair.ToString())) : new Glossary(),
                learnedOf: pair => adapters.GetValueOrDefault(pair, ""),
                termsOf: pair => options.Has("--no-glossary") ? null : TranslationService.TermsOfThisComputer(pair),
                avoid: avoid);

            for (var i = 0; i < lines.Count; i++)
            {
                translations.Add((JsonNode?)(lines[i].Trim().Length == 0 ? lines[i] : service.Translate(lines[i], from, to, beams).Text));
                error.WriteLine(new JsonObject { ["done"] = i + 1, ["total"] = lines.Count }.ToJsonString());
            }

            return Answer(from, to, route, translations, provenance);
        }
        catch (LinesException e)
        {
            return Fail(e.Code, e.Message, e.Code == "usage" ? 2 : 1);
        }
        catch (Exception e) when (e is IOException or FormatException or InvalidDataException or UnauthorizedAccessException or InvalidOperationException)
        {
            return Fail("failed", e.Message, 1);
        }
    }

    private static int Answer(string from, string to, IReadOnlyList<LanguagePair> route, JsonArray translations, Task<JsonObject> provenance)
    {
        Write(new JsonObject
        {
            ["format"] = Format,
            ["from"] = from,
            ["to"] = to,
            ["route"] = new JsonArray([.. route.Select(p => (JsonNode?)p.ToString())]),
            ["lines"] = translations,
            ["provenance"] = provenance.GetAwaiter().GetResult(),
        });
        return 0;
    }

    // --core rust | csharp: the core in Rust is on trial, so the C# one translates unless the caller wants the other
    private static bool UseRust(string? core) => core switch
    {
        null or "csharp" => false,
        "rust" when RustCore.Version is not null => true,
        "rust" => throw new LinesException("usage", "this build of iris does not have the core in Rust"),
        _ => throw new LinesException("usage", "--core is rust or csharp"),
    };

    // the same files as the C# core, all lines at once in several threads; an empty line stays as it is
    private static List<string> WithRust(List<string> lines, int? beams, Options options, List<RustStep> route, string? memory)
    {
        using var core = RustCore.Open(route, memory, options.Value("--avoid"));
        var full = Enumerable.Range(0, lines.Count).Where(i => lines[i].Trim().Length > 0).ToList();
        void Report(int done) => Console.Error.WriteLine(new JsonObject { ["done"] = done, ["total"] = lines.Count }.ToJsonString());
        var translated = core.Translate([.. full.Select(i => lines[i])], beams, options.Int("--threads", 1), (done, _) => Report(done == full.Count ? lines.Count : done));
        if (full.Count == 0 && lines.Count > 0)
        {
            Report(lines.Count);
        }

        var result = lines.ToList();
        foreach (var (i, text) in full.Zip(translated))
        {
            result[i] = text.Text;
        }

        return result;
    }

    // each adapter belongs to the model file it was learned on; one that fits no model of the route is an error, so nobody
    // believes that it is used
    private static Dictionary<LanguagePair, string> Adapters(IReadOnlyList<string> paths, IReadOnlyList<LanguagePair> route, PackStore store)
    {
        var result = new Dictionary<LanguagePair, string>();
        if (paths.Count == 0)
        {
            return result;
        }

        var models = route.Select(pair => (Pair: pair, Sha256: ModelFile.Sha256(store.PathOf(pair)))).ToList();
        foreach (var path in paths)
        {
            try
            {
                var adapter = Adapter.Load(path);
                var pairs = models.Where(m => string.Equals(m.Sha256, adapter.BaseSha256, StringComparison.OrdinalIgnoreCase)).Select(m => m.Pair).ToList();
                if (pairs.Count == 0)
                {
                    throw new LinesException("adapter", $"{path} was learned on another model file than those of the route ({string.Join(", ", route)})");
                }

                foreach (var pair in pairs)
                {
                    if (!result.TryAdd(pair, path))
                    {
                        throw new LinesException("adapter", $"two adapters for {pair}: {result[pair]} and {path}");
                    }
                }
            }
            catch (Exception e) when (e is IOException or FormatException or InvalidDataException or UnauthorizedAccessException)
            {
                throw new LinesException("adapter", $"{path}: {e.Message}");
            }
        }

        return result;
    }

    private static AvoidedWords? Avoided(string? path)
    {
        try
        {
            return path is null ? null : AvoidedWords.Load(path);
        }
        catch (Exception e) when (e is IOException or FormatException or UnauthorizedAccessException)
        {
            throw new LinesException("avoid", $"{path}: {e.Message}");
        }
    }

    // {"lines": ["…", …]} or just ["…", …]; every item a string
    internal static List<string> Read(Stream input)
    {
        JsonNode? json;
        try
        {
            json = JsonNode.Parse(input, documentOptions: new JsonDocumentOptions { AllowTrailingCommas = true });
        }
        catch (JsonException e)
        {
            throw new LinesException("input", $"the input is not JSON: {e.Message}");
        }

        var list = json switch
        {
            JsonArray array => array,
            JsonObject obj when obj["lines"] is JsonArray array => array,
            _ => throw new LinesException("input", "the input is {\"lines\": [\"…\", …]} or a list of strings"),
        };
        var lines = new List<string>(list.Count);
        foreach (var item in list)
        {
            lines.Add(item is JsonValue value && value.TryGetValue(out string? text) && text is not null
                ? text
                : throw new LinesException("input", $"item {lines.Count + 1} of the lines is not a string"));
        }

        return lines;
    }

    private static string Code(string? code, string option) =>
        code is { Length: 2 } && code.All(char.IsAsciiLetterLower) ? code : throw new LinesException("usage", $"{option} <language> is needed (two letters, e.g. ru, cs, sk, en)");

    private static int Fail(string code, string message, int exit)
    {
        Write(new JsonObject { ["format"] = Format, ["error"] = new JsonObject { ["code"] = code, ["message"] = message } });
        return exit;
    }

    // UTF-8, letters of every script as they are (not \u escapes), one line
    private static void Write(JsonObject json)
    {
        using var output = Console.OpenStandardOutput();
        using (var writer = new Utf8JsonWriter(output, new JsonWriterOptions { Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping }))
        {
            json.WriteTo(writer);
        }

        output.Write("\n"u8);
    }
}

/// <summary>An error of iris lines with its code (usage, input, models, route, adapter, avoid, failed).</summary>
internal sealed class LinesException(string code, string message) : Exception(message)
{
    public string Code { get; } = code;
}
