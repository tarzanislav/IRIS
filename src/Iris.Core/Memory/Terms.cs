using System.Text;

namespace Iris.Memory;

/// <summary>
/// A term with its inflected forms: any of the source forms in a sentence wants one of the target forms in its
/// translation; which one (the case, the number) the model chooses.
/// </summary>
public sealed record TermEntry(IReadOnlyList<string> Sources, IReadOnlyList<string> Targets);

/// <summary>
/// Terms that are inflected (a control desk, a shift supervisor), unlike the names of <see cref="Glossary"/>, which stay
/// as they are. The model sees the sentence as it is; the search only prefers translations with one of the wanted
/// forms. File format: one term per line, "source forms TAB target forms", the forms separated by "|"; "#" starts a
/// comment. Source forms are found as whole words, small and capital letters alike, the longest first.
/// Does not change after it is made, so several threads may use it.
/// </summary>
public sealed class Terms
{
    private readonly Dictionary<string, TermEntry> _forms = new(StringComparer.OrdinalIgnoreCase);
    private readonly int[] _lengths;

    public Terms(IEnumerable<TermEntry> entries)
    {
        Entries = [.. entries];
        foreach (var entry in Entries)
        {
            if (entry.Sources.Count == 0 || entry.Targets.Count == 0 || entry.Sources.Concat(entry.Targets).Any(f => f.Trim().Length == 0 || f != f.Trim()))
            {
                throw new FormatException("a term needs at least one form on each side, and no form may be empty");
            }

            foreach (var source in entry.Sources)
            {
                _forms[source] = entry;
            }
        }

        _lengths = [.. _forms.Keys.Select(f => f.Length).Distinct().OrderDescending()];
    }

    public IReadOnlyList<TermEntry> Entries { get; }

    public static Terms Load(string path)
    {
        var entries = new List<TermEntry>();
        var number = 0;
        foreach (var line in File.ReadLines(path, Encoding.UTF8))
        {
            number++;
            if (line.Trim().Length == 0 || line.TrimStart().StartsWith('#'))
            {
                continue;
            }

            var sides = line.Split('\t');
            var (sources, targets) = (Forms(sides[0]), sides.Length > 1 ? Forms(sides[1]) : []);
            if (sources.Length == 0 || targets.Length == 0)
            {
                throw new FormatException($"{Path.GetFileName(path)}, line {number}: a term is \"source|forms TAB target|forms\"");
            }

            entries.Add(new TermEntry(sources, targets));
        }

        return new Terms(entries);
    }

    /// <summary>The terms of a sentence, left to right, one for each place where a form stands; places do not overlap.</summary>
    public List<TermEntry> Find(string sentence)
    {
        var found = new List<TermEntry>();
        var lookup = _forms.GetAlternateLookup<ReadOnlySpan<char>>();
        var i = 0;
        while (i < sentence.Length)
        {
            var length = 0;
            if (i == 0 || !Words.IsWordCharacter(sentence[i - 1]))
            {
                foreach (var candidate in _lengths)
                {
                    var end = i + candidate;
                    if (end <= sentence.Length && (end == sentence.Length || !Words.IsWordCharacter(sentence[end])) &&
                        lookup.TryGetValue(sentence.AsSpan(i, candidate), out var entry))
                    {
                        found.Add(entry);
                        length = candidate;
                        break;
                    }
                }
            }

            i += Math.Max(1, length);
        }

        return found;
    }

    private static string[] Forms(string side) => side.Split('|', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);
}

/// <summary>Whole words in a text.</summary>
internal static class Words
{
    public static bool IsWordCharacter(char c) => char.IsLetterOrDigit(c) || c == '_';

    /// <summary>
    /// Where a form stands in the text as whole words, from a place on (small and capital letters alike), or -1. At the
    /// end of an unfinished text the last word may still grow, so it does not count.
    /// </summary>
    public static int IndexOf(string text, string form, int from, bool finished)
    {
        for (var i = text.IndexOf(form, from, StringComparison.OrdinalIgnoreCase); i >= 0; i = text.IndexOf(form, i + 1, StringComparison.OrdinalIgnoreCase))
        {
            var end = i + form.Length;
            if ((i == 0 || !IsWordCharacter(text[i - 1])) && (end == text.Length ? finished : !IsWordCharacter(text[end])))
            {
                return i;
            }
        }

        return -1;
    }
}
