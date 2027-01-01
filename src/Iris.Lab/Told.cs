using System.Text.Json.Nodes;

namespace Iris.Lab;

/// <summary>
/// What a computer tells about itself, in the form the hub and the console expect: only the known fields, each of its own
/// type, texts of a reasonable length, finite numbers, short lists. What does not fit is left out, the rest stays – so
/// nothing a computer says can surprise whoever reads it later, here, in the files or in the console.
/// </summary>
internal static class Told
{
    private const int LongestText = 200;
    private const int LongestList = 64;
    private const double LargestNumber = 1e15;

    // the forms: "s" a text, "n" a number, "i" a whole number, "b" yes or no; a list has the form of its items
    private static readonly JsonObject s_status = Form("""
        {"state":"s","round":"i","threads":"n","duty":"n","eco":"b","too_hot":"b","mac":"s","version":"s",
         "machine":{"cpu":"n","cpu_own":"n","memory":"n","memory_gb":"n","temperature":"n","idle":"n","cores":"n","agent_mb":"n"},
         "strain":{"level":"i","reasons":[{"code":"s","value":"n"}]},
         "signals":{"performance":"n","limit":"n","queue":"n","free_mb":"n","pages_in":"n","disk":"n","usual_performance":"n",
                    "temperature_fixed":"b","others":[{"name":"s","cpu":"n"}]},
         "moving":{"level":"n","holding":"s","speed":"n","top":"n"},
         "last":{"steps":"n","lines":"n","loss":"n","seconds":"n","lines_per_second":"n"}}
        """);

    private static readonly JsonObject s_inventory = Form("""
        {"maker":"s","model":"s","version":"s","serial":"s","sku":"s","family":"s","uuid":"s","time":"s","memory_gb":"n",
         "bios":{"vendor":"s","version":"s","date":"s"},"board":{"maker":"s","model":"s","version":"s"},
         "chassis":{"maker":"s","type":"s","serial":"s","asset":"s"},
         "cpu":{"name":"s","maker":"s","socket":"s","cores":"n","threads":"n","max_mhz":"n","logical":"n","arch":"s","avx2":"b","avx512":"b",
                "performance_cores":"n","efficient_cores":"n"},
         "memory_modules":[{"slot":"s","bank":"s","type":"s","maker":"s","part":"s","size_gb":"n","speed":"n"}],
         "disks":[{"model":"s","bus":"s","size_gb":"n"}],"gpu":["s"],"os":{"name":"s","version":"s","build":"s"},
         "network":[{"name":"s","wireless":"b","mbps":"n","mac":"s"}]}
        """);

    private static readonly JsonObject s_receipt = Form("""
        {"logical":"n","asked":"n","stopped":"b","threads":"n","duty":"n","eco":"b","moving":"b","moving_level":"n","moving_ups":"n",
         "moving_backs":"n","moving_held":"s","per_thread":"n","cpu_own":"n","cpu_total":"n","cpu_others":"n","strain":"n","reasons":"s"}
        """);

    private static readonly JsonObject s_diagnosis = Diagnosis();

    public static JsonObject Status(JsonObject said) => Fit(said, s_status);

    public static JsonObject Inventory(JsonObject said) => Fit(said, s_inventory);

    public static JsonObject Receipt(JsonNode? said) => said is JsonObject o ? Fit(o, s_receipt) : [];

    public static JsonObject Diagnosis(JsonObject said) => Fit(said, s_diagnosis);

    /// <summary>A text of a file or a message; null when it is something else.</summary>
    public static string? Text(JsonNode? node) => node is JsonValue v && v.TryGetValue<string>(out var s) ? s : null;

    public static bool? Flag(JsonNode? node) => node is JsonValue v && v.TryGetValue<bool>(out var b) ? b : null;

    private static JsonObject Form(string text) => JsonNode.Parse(text)!.AsObject();

    private static JsonObject Diagnosis()
    {
        var form = Form("""
            {"time":"s","version":"s","lines_total":"n","system_up_hours":"n",
             "agent":{"private_mb":"n","working_set_mb":"n","peak_working_set_mb":"n","heap_mb":"n","heap_committed_mb":"n","native_mb":"n",
                      "threads":"n","pool_threads":"n","handles":"n","collections":["n"],"up_hours":"n"},
             "system":{"total_mb":"n","available_mb":"n","used_percent":"n","committed_mb":"n","commit_limit_mb":"n"},
             "programs":[{"name":"s","count":"n","private_mb":"n","working_set_mb":"n"}]}
            """);
        form["status"] = s_status.DeepClone();
        return form;
    }

    private static JsonObject Fit(JsonObject said, JsonObject form)
    {
        var result = new JsonObject();
        foreach (var (name, wanted) in form)
        {
            if (said[name] is { } value && Fit(value, wanted!) is { } fits)
            {
                result[name] = fits;
            }
        }

        return result;
    }

    private static JsonNode? Fit(JsonNode said, JsonNode form)
    {
        switch (form)
        {
            case JsonObject fields when said is JsonObject o:
                return Fit(o, fields);
            case JsonArray items when said is JsonArray list:
                return new JsonArray([.. list.Take(LongestList).Where(v => v is not null).Select(v => Fit(v!, items[0]!)).Where(v => v is not null)]);
            case JsonValue kind when said is JsonValue value:
                return kind.GetValue<string>() switch
                {
                    "s" when value.TryGetValue<string>(out var s) => Plain(s),
                    "b" when value.TryGetValue<bool>(out var b) => b,
                    "i" when value.TryGetValue<int>(out var i) => i,
                    "n" when value.TryGetValue<double>(out var d) && Math.Abs(d) <= LargestNumber => value.DeepClone(),
                    _ => null,
                };
            default:
                return null;
        }
    }

    // one line of a text: the logs and the tables stay readable
    private static string Plain(string text)
    {
        var line = string.Concat(text.Select(c => char.IsControl(c) ? ' ' : c));
        return line.Length <= LongestText ? line : line[..LongestText];
    }
}
