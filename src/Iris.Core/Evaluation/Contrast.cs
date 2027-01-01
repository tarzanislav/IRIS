using System.Globalization;

namespace Iris.Evaluation;

/// <summary>
/// One item of a contrastive set (tools/reference/errors): a sentence, its right translation and wrong ones that
/// differ in one kind of error, the type of the error and a note.
/// </summary>
public sealed record ContrastItem(string Id, string Type, string Source, string Correct, IReadOnlyList<string> Wrong, string Note);

/// <summary>How a model scored one item: the score of the right translation and of the best wrong one.</summary>
public sealed record ContrastScore(ContrastItem Item, double Correct, double BestWrong, string BestWrongText)
{
    /// <summary>The item passes when the right translation is strictly more probable than every wrong one.</summary>
    public bool Passed => Correct > BestWrong;
}

/// <summary>
/// Contrastive evaluation: the model does not translate, it scores given translations (forced decoding) and an item
/// passes when the right one has the highest score. Shows whether a model knows a phenomenon (case after a verb, aspect,
/// gender…) even where chrF of whole sentences hardly moves.
/// </summary>
public static class Contrast
{
    public static readonly string[] Columns = ["id", "type", "source", "correct", "wrong", "note"];

    /// <summary>Reads a set: a header line with <see cref="Columns"/>, then one item per line, wrong translations separated by |.</summary>
    public static IReadOnlyList<ContrastItem> Read(string path) => Parse(File.ReadAllLines(path), Path.GetFileName(path));

    public static IReadOnlyList<ContrastItem> Parse(IReadOnlyList<string> lines, string name = "set")
    {
        if (lines.Count == 0 || !lines[0].Split('\t').SequenceEqual(Columns))
        {
            throw new FormatException($"{name}: the first line must be {string.Join(" TAB ", Columns)}");
        }

        var items = new List<ContrastItem>();
        for (var i = 1; i < lines.Count; i++)
        {
            if (lines[i].Length == 0)
            {
                continue;
            }

            var cells = lines[i].Split('\t');
            var wrong = cells.Length == Columns.Length ? cells[4].Split('|', StringSplitOptions.TrimEntries) : [];
            if (cells.Length != Columns.Length || cells.Any(string.IsNullOrWhiteSpace) || wrong.Any(w => w.Length == 0))
            {
                throw new FormatException($"{name}:{i + 1}: {Columns.Length} non-empty cells expected, wrong translations separated by |");
            }

            items.Add(new ContrastItem(cells[0], cells[1], cells[2], cells[3], wrong, cells[5]));
        }

        return items;
    }

    /// <summary>Scores every item with score(source, translation) – higher is more probable.</summary>
    public static IReadOnlyList<ContrastScore> Evaluate(IEnumerable<ContrastItem> items, Func<string, string, double> score)
    {
        var results = new List<ContrastScore>();
        foreach (var item in items)
        {
            var correct = score(item.Source, item.Correct);
            var (best, text) = (double.NegativeInfinity, item.Wrong[0]);
            foreach (var wrong in item.Wrong)
            {
                var value = score(item.Source, wrong);
                if (value > best)
                {
                    (best, text) = (value, wrong);
                }
            }

            results.Add(new ContrastScore(item, correct, best, text));
        }

        return results;
    }

    /// <summary>Passed of all, per type (in the order of the set) and in all, as lines of a table.</summary>
    public static IReadOnlyList<string> Report(IReadOnlyList<ContrastScore> scores)
    {
        static string Line(string name, IReadOnlyCollection<ContrastScore> part)
        {
            var passed = part.Count(s => s.Passed);
            var share = part.Count == 0 ? 0 : 100.0 * passed / part.Count;
            return string.Create(CultureInfo.InvariantCulture, $"{name,-20} {passed,4}/{part.Count,-4} {share,6:0.0} %");
        }

        var lines = scores.GroupBy(s => s.Item.Type).Select(g => Line(g.Key, [.. g])).ToList();
        lines.Add(Line("all", [.. scores]));
        return lines;
    }
}
