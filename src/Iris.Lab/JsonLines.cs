using System.Text.Json;
using System.Text.Json.Nodes;

namespace Iris.Lab;

/// <summary>
/// Files with one JSON object on a line (the history, the rounds, the tests). They only grow at their end, so a power
/// cut can leave a line there that was not written whole: such a line is skipped and all the others are read.
/// </summary>
public static class JsonLines
{
    /// <summary>The whole lines of the file, the oldest first.</summary>
    public static IEnumerable<JsonObject> Read(string path) => File.ReadLines(path).Select(Parse).OfType<JsonObject>();

    /// <summary>The object on a line, or null when the line is not one.</summary>
    public static JsonObject? Parse(string line)
    {
        try
        {
            return JsonNode.Parse(line) as JsonObject;
        }
        catch (JsonException)
        {
            return null;
        }
    }
}
