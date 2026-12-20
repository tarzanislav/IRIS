using System.Text;

namespace Iris.Memory;

/// <summary>
/// Words a translation should do without (a list of the caller, e.g. vulgar words for a school; IRIS has none of its own –
/// in a film such a word can be right). File format: one word per line, "word" for this very form or "beginning*" for
/// every word that begins so; small and capital letters alike; "#" starts a comment. Does not change after it is made.
/// </summary>
public sealed class AvoidedWords
{
    private readonly HashSet<string> _words = new(StringComparer.OrdinalIgnoreCase);
    private readonly HashSet<string> _beginnings = new(StringComparer.OrdinalIgnoreCase);
    private readonly int[] _lengths;

    public AvoidedWords(IEnumerable<string> words)
    {
        foreach (var written in words)
        {
            var isBeginning = written.EndsWith('*');
            var word = isBeginning ? written[..^1] : written;
            if (word.Length == 0 || !word.All(Words.IsWordCharacter))
            {
                throw new FormatException($"\"{written}\" is not one word (letters and digits, at its end maybe *)");
            }

            (isBeginning ? _beginnings : _words).Add(word);
        }

        _lengths = [.. _beginnings.Select(b => b.Length).Distinct()];
    }

    public int Count => _words.Count + _beginnings.Count;

    public static AvoidedWords Load(string path) =>
        new(File.ReadLines(path, Encoding.UTF8).Select(l => l.Trim()).Where(l => l.Length > 0 && !l.StartsWith('#')));

    /// <summary>
    /// Whether one of the words stands in a text. The last word of an unfinished text may still grow into another one, so
    /// it counts only when it already has a beginning that no word may have.
    /// </summary>
    public bool StandIn(string text, bool finished = true)
    {
        var words = _words.GetAlternateLookup<ReadOnlySpan<char>>();
        var beginnings = _beginnings.GetAlternateLookup<ReadOnlySpan<char>>();
        var i = 0;
        while (i < text.Length)
        {
            if (!Words.IsWordCharacter(text[i]))
            {
                i++;
                continue;
            }

            var end = i + 1;
            while (end < text.Length && Words.IsWordCharacter(text[end]))
            {
                end++;
            }

            var word = text.AsSpan(i, end - i);
            if ((finished || end < text.Length) && words.Contains(word))
            {
                return true;
            }

            foreach (var length in _lengths)
            {
                if (length <= word.Length && beginnings.Contains(word[..length]))
                {
                    return true;
                }
            }

            i = end;
        }

        return false;
    }
}
