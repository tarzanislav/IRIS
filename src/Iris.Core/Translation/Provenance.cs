using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;
using Iris.Model;

namespace Iris.Translation;

/// <summary>
/// What a translation was made with, for programs that keep translations and want to know which of them a newer IRIS could
/// make better: the models, the behaviour of the core and every file and setting that can change the text. Files of the
/// user appear only as SHA-256 – no paths, no names, no content.
/// </summary>
public static class Provenance
{
    /// <summary>
    /// Raised only when the same models and settings can give another text than before – never for speed or memory.
    /// 1 = IRIS 0.6.2 and later. The core in Rust has the same number (native/src/lib.rs), a test compares them.
    /// </summary>
    public const int Behaviour = 1;

    /// <summary>
    /// The arithmetic as both cores name it: "a" = vectors with fused multiply-add (AVX2 + FMA, ARM64), "b" = without (the
    /// -compat files). It may – rarely – change a word, so it is part of the identity.
    /// </summary>
    public static string Arithmetic { get; } =
        (System.Runtime.Intrinsics.X86.Avx2.IsSupported && System.Runtime.Intrinsics.X86.Fma.IsSupported) || System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.IsSupported ? "a" : "b";

    /// <summary>The version of IRIS without the commit, e.g. "0.6.3".</summary>
    public static string IrisVersion { get; } = typeof(Provenance).Assembly
        .GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion.Split('+')[0] ?? "?";

    /// <summary>The provenance of a route as JSON; beams null = those of each model. It reads whole files, some 0.2 s per model.</summary>
    public static JsonObject Of(string core, IReadOnlyList<RustStep> route, int? beams = null, string? memory = null, string? avoid = null)
    {
        // everything that can change the text, one value per line; the memory is not among it: it replaces whole sentences
        // and grows with every correction, which says nothing about the rest
        var settings = new StringBuilder($"iris provenance 1\nbehaviour {Behaviour}\narithmetic {Arithmetic}\n");
        var models = new JsonArray();
        foreach (var step in route)
        {
            using var file = ModelFile.Load(step.Model);
            string? Text(string key) => file.Provenance[key] is JsonValue value && value.TryGetValue(out string? text) ? text : null;
            var used = beams ?? MarianConfig.FromJson(file.Config).Generation.NumBeams;
            string sha256 = ModelFile.Sha256(step.Model);
            string? adapter = Sha256(step.Adapter), glossary = Sha256(step.Glossary), terms = Sha256(step.Terms);
            models.Add((JsonNode)new JsonObject
            {
                ["pair"] = step.Pair,
                ["name"] = Text("repo"),
                ["revision"] = Text("revision"),
                ["sha256"] = sha256,
                ["beams"] = used,
                ["adapter"] = adapter,
                ["glossary"] = glossary,
                ["terms"] = terms,
            });
            settings.Append($"{step.Pair} {sha256} {used} {adapter ?? "-"} {glossary ?? "-"} {terms ?? "-"}\n");
        }

        var avoided = Sha256(avoid);
        settings.Append($"avoid {avoided ?? "-"}\n");
        return new JsonObject
        {
            ["id"] = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(settings.ToString()))),
            ["behaviour"] = Behaviour,
            ["arithmetic"] = Arithmetic,
            ["iris"] = IrisVersion,
            ["core"] = core,
            ["models"] = models,
            ["avoid"] = avoided,
            ["memory"] = Sha256(memory),
        };
    }

    private static string? Sha256(string? path) => path is not null && File.Exists(path) ? ModelFile.Sha256(path) : null;
}
