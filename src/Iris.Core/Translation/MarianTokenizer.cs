using System.Text.Json;
using Iris.Tokenization;

namespace Iris.Translation;

/// <summary>
/// The tokenizer of Marian models: the source text is cut by the source SentencePiece model, the pieces become ids
/// of the shared vocabulary (unknown pieces the unknown id) and the end of sentence is added. Special tokens written
/// in the text stay whole, a language code "&gt;&gt;xx&lt;&lt;" at the start becomes one token. Translations are put back
/// together by the target SentencePiece model, without special tokens. Gives the same ids and text as the reference
/// (MarianTokenizer of Hugging Face transformers, without Moses punctuation normalization).
/// </summary>
public sealed class MarianTokenizer
{
    private const string SpaceSymbol = "▁";

    private readonly SentencePieceTokenizer _source;
    private readonly SentencePieceTokenizer _target;
    private readonly Dictionary<string, int> _vocabulary;
    private readonly string?[] _pieces;
    private readonly string[] _specials;
    private readonly HashSet<int> _specialIds;

    public MarianTokenizer(SentencePieceModel source, SentencePieceModel target, IReadOnlyDictionary<string, int> vocabulary,
        IReadOnlyDictionary<string, int> specialTokens, int unknownId, int eosId, string? targetToken = null)
    {
        TargetToken = targetToken;
        _targetId = targetToken is null ? null : specialTokens.TryGetValue(targetToken, out var label) ? label
            : vocabulary.TryGetValue(targetToken, out var entry) ? entry
            : throw new FormatException($"the target label {targetToken} is not in the vocabulary");
        _source = new SentencePieceTokenizer(source);
        _target = new SentencePieceTokenizer(target);
        _vocabulary = new Dictionary<string, int>(vocabulary, StringComparer.Ordinal);
        UnknownId = unknownId;
        EosId = eosId;
        var size = vocabulary.Count == 0 ? 0 : vocabulary.Values.Max() + 1;
        _pieces = new string?[size];
        foreach (var (piece, id) in vocabulary)
        {
            if (id >= 0)
            {
                _pieces[id] = piece;
            }
        }

        // longest first, so that the longest special token wins where several start
        _specials = [.. specialTokens.Keys.Where(s => s.Length > 0).OrderByDescending(s => s.Length).ThenBy(s => s, StringComparer.Ordinal)];
        _specialIds = [.. specialTokens.Values, unknownId, eosId];
    }

    private readonly int? _targetId;

    /// <summary>The label of the target language put before every source text (null when the model has one target).</summary>
    public string? TargetToken { get; }

    public int UnknownId { get; }

    public int EosId { get; }

    public int VocabularySize => _pieces.Length;

    /// <summary>Reads the vocabulary (vocab.json of a Marian model: piece → id).</summary>
    public static Dictionary<string, int> ReadVocabulary(ReadOnlySpan<byte> json)
    {
        var vocabulary = new Dictionary<string, int>(StringComparer.Ordinal);
        var reader = new Utf8JsonReader(json);
        using var document = JsonDocument.ParseValue(ref reader);
        foreach (var item in document.RootElement.EnumerateObject())
        {
            vocabulary[item.Name] = item.Value.GetInt32();
        }

        return vocabulary;
    }

    /// <summary>
    /// The ids of a source text, the end of sentence included. A multilingual model gets the label of its target language
    /// first, unless the text starts with a label the model knows (as the reference does with "&gt;&gt;ces&lt;&lt; text").
    /// "&gt;&gt;" alone – subtitles mark a change of speaker with it – is ordinary text.
    /// </summary>
    public int[] Encode(string text)
    {
        var ids = new List<int>();
        var ownLabel = LabelLength(text.AsSpan().TrimStart()) > 0;
        if (_targetId is { } label && !ownLabel)
        {
            ids.Add(label);
        }

        foreach (var (part, special) in Split(text))
        {
            if (special)
            {
                ids.Add(IdOf(part));
                continue;
            }

            var rest = part;
            // a model with one target follows the reference also for a label it does not know (the unknown id); with a target
            // label only a known one is a label, the rest is text to translate
            if ((_targetId is null || ownLabel) && rest.StartsWith(">>", StringComparison.Ordinal) && rest.IndexOf("<<", StringComparison.Ordinal) is var end and >= 0)
            {
                ids.Add(IdOf(rest[..(end + 2)]));
                rest = rest[(end + 2)..];
            }

            foreach (var piece in _source.Encode(rest))
            {
                ids.Add(IdOf(piece.Text));
            }
        }

        ids.Add(EosId);
        return [.. ids];
    }

    /// <summary>
    /// The ids of a translation (a target text, for learning): cut by the target model, the end of sentence added, as
    /// the reference does for text_target. Special tokens in the text stay whole.
    /// </summary>
    public int[] EncodeTarget(string text)
    {
        var ids = new List<int>();
        foreach (var (part, special) in Split(text))
        {
            if (special)
            {
                ids.Add(IdOf(part));
                continue;
            }

            foreach (var piece in _target.Encode(part))
            {
                ids.Add(IdOf(piece.Text));
            }
        }

        ids.Add(EosId);
        return [.. ids];
    }

    /// <summary>The text of a translation: special tokens are left out, the pieces are joined by the target model.</summary>
    public string Decode(IEnumerable<int> ids)
    {
        var pieces = ids.Where(id => !_specialIds.Contains(id)).Select(PieceOf);
        return _target.Decode(pieces).Replace(SpaceSymbol, " ", StringComparison.Ordinal).Trim();
    }

    /// <summary>The text a token adds to a translation, a space where a word begins; nothing for a special token.</summary>
    internal string TextOf(int id) => _specialIds.Contains(id) ? "" : PieceOf(id).Replace(SpaceSymbol, " ", StringComparison.Ordinal);

    /// <summary>Whether a token ends the word before it: it begins with a space or with a character that is in no word.</summary>
    internal bool StartsWord(int id) => !_specialIds.Contains(id) && PieceOf(id) is { Length: > 0 } piece && !Memory.Words.IsWordCharacter(piece[0]);

    // the length of the label ">>xxx<<" of the vocabulary at the start of a text, 0 when there is none
    private int LabelLength(ReadOnlySpan<char> text)
    {
        if (!text.StartsWith(">>", StringComparison.Ordinal) || text.IndexOf("<<", StringComparison.Ordinal) is not (> 2 and var end))
        {
            return 0;
        }

        return _vocabulary.ContainsKey(text[..(end + 2)].ToString()) ? end + 2 : 0;
    }

    private int IdOf(string piece) => _vocabulary.TryGetValue(piece, out var id) ? id : UnknownId;

    private string PieceOf(int id) => (uint)id < (uint)_pieces.Length && _pieces[id] is { } piece ? piece : _pieces[UnknownId] ?? "<unk>";

    // the text cut at special tokens (leftmost, longest first); empty parts are dropped
    private IEnumerable<(string Part, bool Special)> Split(string text)
    {
        var start = 0;
        var i = 0;
        while (i < text.Length)
        {
            var match = _specials.FirstOrDefault(s => string.CompareOrdinal(text, i, s, 0, s.Length) == 0);
            if (match is null)
            {
                i++;
                continue;
            }

            if (i > start)
            {
                yield return (text[start..i], false);
            }

            yield return (match, true);
            i += match.Length;
            start = i;
        }

        if (text.Length > start)
        {
            yield return (text[start..], false);
        }
    }
}
