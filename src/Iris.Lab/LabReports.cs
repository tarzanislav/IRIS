using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Iris.Lab;

/// <summary>
/// What a computer says of itself, as the hub keeps it: only the fields it knows, each of its own kind, texts of a
/// limited length, numbers within their bounds, lists of a limited number. Everything else is left out, so whatever
/// reads the reports later – the schedules, the history, the console – finds what it expects or nothing.
/// </summary>
public static class LabReports
{
    private static readonly Kind Flag = new(v => v.GetValueKind() is JsonValueKind.True or JsonValueKind.False ? JsonValue.Create(v.GetValueKind() == JsonValueKind.True) : null);
    private static readonly Kind Name = Text(160);
    private static readonly Kind Word = Text(40);
    private static readonly Kind Count = Whole(0, 1e12);
    private static readonly Kind Percent = Number(0, 1000);
    private static readonly Kind Share = Number(0, 1);
    private static readonly Kind Size = Number(0, 1e9);
    private static readonly Kind Any = Number(-1e12, 1e12);
    private static readonly Kind Mac = new(v => AsText(v) is { } s && Card(s) is { } card ? JsonValue.Create(card) : null);

    private static readonly Kind State = new(v =>
        AsText(v) is "starting" or "waiting" or "no fonts" or "learning" or "idle" or "paused" or "leaving" or "uninstalling" ? JsonValue.Create(AsText(v)) : null);

    private static readonly Kind InventoryKind = Group(new()
    {
        ["maker"] = Name,
        ["model"] = Name,
        ["version"] = Name,
        ["serial"] = Name,
        ["sku"] = Name,
        ["family"] = Name,
        ["uuid"] = Word,
        ["time"] = Word,
        ["bios"] = Group(new() { ["vendor"] = Name, ["version"] = Name, ["date"] = Word }),
        ["board"] = Group(new() { ["maker"] = Name, ["model"] = Name, ["version"] = Name }),
        ["chassis"] = Group(new() { ["maker"] = Name, ["type"] = Word, ["serial"] = Name, ["asset"] = Name }),
        ["cpu"] = Group(new()
        {
            ["name"] = Name,
            ["maker"] = Name,
            ["socket"] = Name,
            ["cores"] = Count,
            ["threads"] = Count,
            ["max_mhz"] = Count,
            ["logical"] = Count,
            ["arch"] = Word,
            ["avx2"] = Flag,
            ["avx512"] = Flag,
            ["performance_cores"] = Count,
            ["efficient_cores"] = Count,
        }),
        ["memory_gb"] = Size,
        ["memory_modules"] = List(64, Group(new() { ["slot"] = Name, ["bank"] = Name, ["type"] = Word, ["maker"] = Name, ["part"] = Name, ["size_gb"] = Size, ["speed"] = Count })),
        ["network"] = List(16, Group(new() { ["name"] = Name, ["wireless"] = Flag, ["mbps"] = Number(0, 1e12), ["mac"] = Mac })),
        ["disks"] = List(32, Group(new() { ["model"] = Name, ["bus"] = Word, ["size_gb"] = Size })),
        ["gpu"] = List(8, Name),
        ["os"] = Group(new() { ["name"] = Name, ["version"] = Word, ["build"] = Word }),
    });

    private static readonly Kind StatusKind = Group(new()
    {
        ["state"] = State,
        ["round"] = Count,
        ["threads"] = Count,
        ["duty"] = Share,
        ["eco"] = Flag,
        ["too_hot"] = Flag,
        ["mac"] = Mac,
        ["version"] = Word,
        ["machine"] = Group(new()
        {
            ["cpu"] = Percent,
            ["cpu_own"] = Percent,
            ["memory"] = Percent,
            ["memory_gb"] = Size,
            ["temperature"] = Number(-50, 200),
            ["idle"] = Number(0, 1e10),
            ["cores"] = Count,
            ["agent_mb"] = Size,
        }),
        ["strain"] = Group(new() { ["level"] = Whole(0, 10), ["reasons"] = List(20, Group(new() { ["code"] = Word, ["value"] = Any })) }),
        ["signals"] = Group(new()
        {
            ["performance"] = Any,
            ["limit"] = Any,
            ["queue"] = Any,
            ["free_mb"] = Any,
            ["pages_in"] = Any,
            ["disk"] = Any,
            ["usual_performance"] = Any,
            ["temperature_fixed"] = Flag,
            ["others"] = List(20, Group(new() { ["name"] = Name, ["cpu"] = Percent })),
        }),
        ["moving"] = Group(new() { ["level"] = Number(0, 10), ["holding"] = Word, ["speed"] = Size, ["top"] = Number(0, 10) }),
        ["last"] = Group(new() { ["steps"] = Count, ["lines"] = Count, ["loss"] = Number(-1e6, 1e6), ["seconds"] = Size, ["lines_per_second"] = Number(0, 1e6) }),
    });

    private static readonly Kind ChangeKind = Group(new()
    {
        ["round"] = Count,
        ["lines"] = Count,
        ["steps"] = Count,
        ["seconds"] = Size,
        ["loss"] = Number(-1e6, 1e6),
        ["receipt"] = Group(new()
        {
            ["logical"] = Whole(0, 1e5),
            ["asked"] = Size,
            ["stopped"] = Flag,
            ["threads"] = Number(0, 1e5),
            ["duty"] = Share,
            ["eco"] = Flag,
            ["moving"] = Flag,
            ["moving_level"] = Number(0, 10),
            ["moving_ups"] = Count,
            ["moving_backs"] = Count,
            ["moving_held"] = Name,
            ["per_thread"] = Number(0, 1e6),
            ["cpu_own"] = Percent,
            ["cpu_total"] = Percent,
            ["cpu_others"] = Percent,
            ["strain"] = Number(0, 10),
            ["reasons"] = Name,
        }),
    });

    private static readonly Kind DiagnosisKind = Group(new()
    {
        ["time"] = Word,
        ["version"] = Word,
        ["lines_total"] = Count,
        ["system_up_hours"] = Size,
        ["status"] = StatusKind,
        ["agent"] = Group(new()
        {
            ["private_mb"] = Size,
            ["working_set_mb"] = Size,
            ["peak_working_set_mb"] = Size,
            ["heap_mb"] = Size,
            ["heap_committed_mb"] = Size,
            ["native_mb"] = Size,
            ["threads"] = Count,
            ["pool_threads"] = Count,
            ["handles"] = Count,
            ["collections"] = List(3, Count),
            ["up_hours"] = Any,
        }),
        ["system"] = Group(new() { ["total_mb"] = Size, ["available_mb"] = Size, ["used_percent"] = Percent, ["committed_mb"] = Size, ["commit_limit_mb"] = Size }),
        ["programs"] = List(20, Group(new() { ["name"] = Name, ["count"] = Count, ["private_mb"] = Size, ["working_set_mb"] = Size })),
    });

    public static JsonObject Inventory(JsonNode? said) => Clean(InventoryKind, said);

    public static JsonObject Status(JsonNode? said) => Clean(StatusKind, said);

    public static JsonObject Diagnosis(JsonNode? said) => Clean(DiagnosisKind, said);

    /// <summary>The header of a change without its layout.</summary>
    public static JsonObject Change(JsonNode? said) => Clean(ChangeKind, said);

    /// <summary>A text field, or null when there is none (or it is something else).</summary>
    public static string? TextOf(JsonNode? node) => node is JsonValue v ? AsText(v) : null;

    public static bool? FlagOf(JsonNode? node) => node is JsonValue v && v.GetValueKind() is JsonValueKind.True or JsonValueKind.False ? node.GetValueKind() == JsonValueKind.True : null;

    /// <summary>The address of one network card as AA-BB-CC-DD-EE-FF, or null (no address, or one of many cards).</summary>
    public static string? Card(string? text) =>
        text is { Length: <= 20 } && NetworkScanner.ParseMac(text) is { } b && (b[0] & 1) == 0 && b.Any(x => x != 0)
            ? string.Join('-', b.Select(x => x.ToString("X2", CultureInfo.InvariantCulture))) : null;

    // read again from its text: every number can then be taken as the kind it is asked for
    private static JsonObject Clean(Kind kind, JsonNode? said) =>
        JsonNode.Parse((kind.Take(said) ?? new JsonObject()).ToJsonString()) as JsonObject ?? [];

    private static Kind Text(int longest) => new(v =>
    {
        if (AsText(v) is not { } said)
        {
            return null;
        }

        var text = new StringBuilder();
        foreach (var rune in said.EnumerateRunes())
        {
            if (text.Length + rune.Utf16SequenceLength > longest)
            {
                break;
            }

            if (!Rune.IsControl(rune) && rune != Rune.ReplacementChar)
            {
                text.Append(rune);
            }
        }

        return JsonValue.Create(text.ToString());
    });

    private static Kind Number(double lowest, double highest) => new(v => AsNumber(v) is { } n && n >= lowest && n <= highest ? JsonValue.Create(n) : null);

    private static Kind Whole(double lowest, double highest) => new(v => AsNumber(v) is { } n && n >= lowest && n <= highest ? JsonValue.Create((long)n) : null);

    private static Kind List(int most, Kind item) => new(node =>
        node is JsonArray list ? new JsonArray([.. list.Take(most).Select(i => item.Take(i)).Where(i => i is not null)]) : null);

    private static Kind Group(Dictionary<string, Kind> fields) => new(node =>
    {
        if (node is not JsonObject said)
        {
            return null;
        }

        var result = new JsonObject();
        foreach (var (name, kind) in fields)
        {
            if (said.TryGetPropertyValue(name, out var value) && value is not null && kind.Take(value) is { } taken)
            {
                result[name] = taken;
            }
        }

        return result;
    });

    private static string? AsText(JsonNode node) => node.GetValueKind() == JsonValueKind.String ? node.GetValue<string>() : null;

    private static double? AsNumber(JsonNode node) =>
        node.GetValueKind() == JsonValueKind.Number && double.TryParse(node.ToJsonString(), NumberStyles.Float, CultureInfo.InvariantCulture, out var n) && double.IsFinite(n) ? n : null;

    private sealed class Kind(Func<JsonNode, JsonNode?> take)
    {
        public JsonNode? Take(JsonNode? node) => node is null ? null : take(node);
    }
}
