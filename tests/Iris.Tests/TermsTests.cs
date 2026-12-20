using Iris.Memory;
using Iris.Tokenization;
using Iris.Translation;

namespace Iris.Tests;

/// <summary>Terms with inflected forms: the file, finding them, and the search that wants one of their forms.</summary>
public static class TermsTests
{
    [Test]
    public static void TermsAreReadAndFoundInEveryForm()
    {
        var path = Path.GetTempFileName();
        try
        {
            File.WriteAllText(path, "# comment\r\n\r\nпульт|пульта | пультом\tpult|pultu|pultem\r\nруководитель смены|руководителя смены\tvedoucí směny|vedoucího směny\r\nсмены\tsměny\r\n");
            var terms = Terms.Load(path);
            Assert.Equal(3, terms.Entries.Count, "three terms");
            Assert.Sequence(["pult", "pultu", "pultem"], terms.Entries[0].Targets, "the target forms");
            Assert.Sequence(["pult", "vedoucí směny", "pult"], terms.Find("Пультом (руководителя смены) управляют с пульта.").Select(t => t.Targets[0]),
                "every form, capital letters, the longest term, the same term twice");
            Assert.Equal(0, terms.Find("Пультовая, импульт и пульты.").Count, "only whole words, only the given forms");

            foreach (var wrong in new[] { "пульт", "пульт\t", "\tpult", "пульт\t|" })
            {
                File.WriteAllText(path, "a\tb\n" + wrong + "\n");
                Assert.Throws<FormatException>(() => Terms.Load(path), $"a term needs both sides: {wrong}");
            }
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Test]
    public static void ATranslationHasItsTermsAsWholeWords()
    {
        TermEntry desk = new(["пульт"], ["pult", "pultu"]), supervisor = new(["x"], ["vedoucí směny"]);
        Assert.True(WishSearch.ContainsAll("Sedí u pultu.", [desk]) && WishSearch.ContainsAll("Pult", [desk]), "a form, also a capital letter at the end of the text");
        Assert.True(!WishSearch.ContainsAll("Sedí u pultíku.", [desk]), "not a part of another word");
        Assert.True(!WishSearch.ContainsAll("Sedí u pultu.", [desk, desk]) && WishSearch.ContainsAll("Od pultu k pultu.", [desk, desk]), "twice wanted, twice there");
        Assert.True(WishSearch.ContainsAll("U pultu je vedoucí směny.", [supervisor, desk]), "several words, any order");
    }

    [Test]
    public static void TheModelChoosesTheFormAndItsPlace()
    {
        var spm = SentencePieceModel.Load(Path.Combine(AppContext.BaseDirectory, "testdata", "tokenizer", "nfkc.model"));
        var vocabulary = new Dictionary<string, int> { ["</s>"] = 0, ["<unk>"] = 1 };
        foreach (var piece in spm.Pieces.Where(p => p.Type == PieceType.Normal))
        {
            vocabulary.TryAdd(piece.Text, vocabulary.Count);
        }

        var tokenizer = new MarianTokenizer(spm, spm, vocabulary, new Dictionary<string, int> { ["</s>"] = 0 }, 1, 0);
        var settings = new GenerationSettings { EosId = 0, DecoderStartId = 0, MaxLength = 40, BadTokens = [1] };
        int[] the = tokenizer.EncodeTarget("the")[..^1], film = tokenizer.EncodeTarget("film")[..^1], night = tokenizer.EncodeTarget("night")[..^1];
        Assert.True(!the.Concat(film).Concat(night).Contains(1) && film[0] != night[0] && the[0] != film[0], "the test model knows the words");

        // the model says "the the the" and then ends; after the first "the" it would rather have "night" than "film",
        // anywhere else it wants neither
        IDecoderSession Model(int rows) => new Scripted(rows, vocabulary.Count, history =>
        {
            var values = new Dictionary<int, float> { [film[0]] = -9, [night[0]] = -9 };
            foreach (var word in new[] { the, film, night })
            {
                for (var i = 1; i < word.Length; i++)
                {
                    if (history.Length >= i && history[^i..].SequenceEqual(word[..i]))
                    {
                        return new() { [word[i]] = 0 }; // a begun word goes on
                    }
                }
            }

            if (history.SequenceEqual(the))
            {
                (values[night[0]], values[film[0]]) = (-2, -4);
            }

            values[history.Length < 3 * the.Length ? the[0] : 0] = 0;
            return values;
        });

        TermEntry term = new(["x"], ["film", "night"]), other = new(["y"], ["film"]);
        var expected = 3 * the.Length + 1;
        var found = WishSearch.Find(Model(WishSearch.Rows(4, 1)), settings, tokenizer, [term], null, expected)!;
        var text = tokenizer.Decode(found.Tokens);
        Assert.True(text.StartsWith("the night", StringComparison.Ordinal) && !text.Contains("film", StringComparison.Ordinal) && found.Tokens[^1] == 0,
            $"the likelier form at its likelier place: {text}");
        var both = tokenizer.Decode(WishSearch.Find(Model(WishSearch.Rows(1, 2)), settings, tokenizer, [term, other], null, expected)!.Tokens);
        Assert.True(WishSearch.ContainsAll(both, [term, other]), $"both terms: {both}");
        Assert.True(WishSearch.Find(Model(6), settings, tokenizer, [new(["z"], ["ЖЖЖ"])], null, expected) is null, "a form the model cannot write: nothing found");

        var words = new AvoidedWords(["nights", "nigh*"]);
        var other2 = tokenizer.Decode(WishSearch.Find(Model(WishSearch.Rows(4, 1)), settings, tokenizer, [term], words, expected)!.Tokens);
        Assert.True(WishSearch.ContainsAll(other2, [other]) && !words.StandIn(other2), $"the likelier form is to be avoided, so the other: {other2}");
        var own = tokenizer.Decode(WishSearch.Find(Model(WishSearch.Rows(4, 0)), settings, tokenizer, [], words, expected)!.Tokens);
        Assert.Equal("the the the", own, "only words to avoid, and none comes: the model's own way");
        Assert.True(WishSearch.Find(Model(WishSearch.Rows(4, 1)), settings, tokenizer, [other], new(["film"]), expected) is null, "wanted and avoided at once: nothing");
    }

    [Test]
    public static void WordsToAvoidAreWholeWordsOrBeginnings()
    {
        var path = Path.GetTempFileName();
        try
        {
            File.WriteAllText(path, "# comment\r\nčert\r\nhlup*\r\n\r\n");
            var words = AvoidedWords.Load(path);
            Assert.Equal(2, words.Count, "two words");
            Assert.True(words.StandIn("Čert!") && words.StandIn("To je hlúpe a hlupák.") && words.StandIn("Hlup"), "this form, every word with the beginning, capital letters");
            Assert.True(!words.StandIn("Čertica je pohlupáčená, nehlupák."), "not inside other words");
            Assert.True(!words.StandIn("Ten čert", finished: false) && words.StandIn("Ten čert ", finished: false) && words.StandIn("Ten hlup", finished: false),
                "the last word of an unfinished text may grow, a beginning may not");
            File.WriteAllText(path, "dve slová\n");
            Assert.Throws<FormatException>(() => AvoidedWords.Load(path), "one word per line");
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Test]
    public static void TranslatorWantsTheTerms()
    {
        using var tiny = TinyModel.Create();
        var translator = Translator.Load(tiny.Path);
        var plain = translator.TranslateSentence("the night is new.");
        Assert.True(!plain.Target.Contains("film", StringComparison.Ordinal), "the random model does not say it on its own");
        var terms = new Terms([new TermEntry(["night", "nights"], ["film"])]);
        foreach (var beams in new int?[] { null, 1 })
        {
            var wanted = translator.TranslateSentence("the night is new.", beams, terms: terms);
            Assert.True(WishSearch.ContainsAll(wanted.Target, terms.Entries) && wanted.Origin == TranslationOrigin.Glossary && wanted.Note is null,
                $"the wanted form is there: {wanted.Target} ({wanted.Origin}, {wanted.Note})");
        }

        var without = translator.TranslateSentence("the film is new.", terms: terms);
        Assert.Equal(translator.RunModel("the film is new.").Text, without.Target, "a sentence without terms is the model's own");
        Assert.Equal(TranslationOrigin.Model, without.Origin, "and says so");

        var impossible = translator.TranslateSentence("the night is new.", terms: new Terms([new TermEntry(["night"], ["ЖЖЖ"])]));
        Assert.True(impossible.Target == plain.Target && impossible.Origin == TranslationOrigin.Model && impossible.Note is not null,
            $"a term that cannot be had leaves the translation and says so: {impossible.Note}");
        var plainWord = plain.Target.Split(' ').First(w => w.Length > 0 && w.All(char.IsLetter));
        var avoided = translator.TranslateSentence("the night is new.", avoid: new AvoidedWords([plainWord + "*"]));
        Assert.True(!avoided.Target.Split(' ').Contains(plainWord) && avoided.Note is null, $"the word is avoided: {plain.Target} → {avoided.Target} ({avoided.Note})");
        var many = translator.TranslateSentence(string.Join(' ', Enumerable.Repeat("night", WishSearch.MaxTerms + 1)), terms: terms);
        Assert.True(many.Origin == TranslationOrigin.Model && many.Note is not null, "too many terms: the model's own, and a note");
    }

    // a model whose logits depend on the tokens so far (everything not named is impossible, but finite)
    private sealed class Scripted(int rows, int vocab, Func<int[], Dictionary<int, float>> next) : IDecoderSession
    {
        private int[][] _rows = [.. Enumerable.Repeat(Array.Empty<int>(), rows)];
        private bool _started;

        public int Rows => rows;

        public int VocabSize => vocab;

        public float[] Step(ReadOnlySpan<int> tokens)
        {
            var logits = new float[rows * vocab];
            Array.Fill(logits, -50);
            for (var r = 0; r < rows; r++)
            {
                if (_started)
                {
                    _rows[r] = [.. _rows[r], tokens[r]];
                }

                foreach (var (token, value) in next(_rows[r]))
                {
                    logits[r * vocab + token] = value;
                }
            }

            _started = true;
            return logits;
        }

        public void Reorder(ReadOnlySpan<int> parents) => _rows = [.. parents.ToArray().Select(p => _rows[p])];
    }
}
