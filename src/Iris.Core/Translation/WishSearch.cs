using System.Numerics;
using Iris.Memory;
using Iris.Numerics;

namespace Iris.Translation;

/// <summary>
/// A beam search for a translation with wishes: it contains wanted terms, each in one of its forms – the model chooses the
/// form and its place – and does without the words to avoid. Every hypothesis also tries to begin a wanted form at each step. Hypotheses are compared only with those
/// that have as much of the terms done as they have (a hypothesis that has just begun a form would otherwise always
/// lose to one that has not), and each such class keeps its share of the beams. Only a translation with all the terms
/// may end. Wanted forms are recognized in the text itself, whatever tokens the model used for them.
/// </summary>
internal static class WishSearch
{
    /// <summary>The most terms of one sentence the search can look after.</summary>
    public const int MaxTerms = 8;

    /// <summary>
    /// Rows (hypotheses side by side) for a number of terms: enough for every class to keep several (measured: more
    /// change little); greedy translation gets fewer, but never one – a single one could not look for the place of a term.
    /// </summary>
    public static int Rows(int beams, int terms) => (beams == 1 ? 4 : 8) + 2 * Math.Min(terms, 3);

    /// <summary>Which of the terms a finished text contains: for each term its own place.</summary>
    public static bool ContainsAll(string text, IReadOnlyList<TermEntry> terms) => Met(text, terms, 0, finished: true) == All(terms);

    /// <summary>
    /// The best translation with all the terms and none of the words to avoid, or null when none was found. Expected is the length (in tokens) of the
    /// model's own translation: tokens beyond it do not improve the average of a longer one – else repeating an easy word
    /// would pay for a hard one.
    /// </summary>
    public static Hypothesis? Find(IDecoderSession session, GenerationSettings settings, MarianTokenizer tokenizer, IReadOnlyList<TermEntry> terms, AvoidedWords? avoid, int expected)
    {
        if (terms.Count > MaxTerms)
        {
            throw new ArgumentException($"at most {MaxTerms} terms, not {terms.Count}");
        }

        int rows = session.Rows, vocab = session.VocabSize, all = All(terms);
        var root = Forms(tokenizer, terms);
        var running = new List<Row> { new([], "", 0, 0, null, 0) };
        var finished = new List<Hypothesis>();
        var last = new int[rows];
        Array.Fill(last, settings.DecoderStartId);
        var maxLength = Math.Min(2 * expected + 10 * (terms.Count + 1), settings.MaxLength - 1);
        for (var length = 1; length <= maxLength; length++)
        {
            var logits = session.Step(last);
            var divisor = (float)Math.Pow(Math.Min(length, expected), settings.LengthPenalty);
            var classes = new List<Row>[2 * terms.Count + 1];
            for (var r = 0; r < running.Count; r++)
            {
                var row = running[r];
                var values = logits.AsSpan(r * vocab, vocab);
                foreach (var bad in settings.BadTokens)
                {
                    values[bad] = float.NegativeInfinity;
                }

                Kernels.LogSoftmax(values);
                if (Met(row.Text, terms, row.Met, finished: true) == all && avoid?.StandIn(row.Text) != true)
                {
                    finished.Add(new Hypothesis([.. row.Tokens, settings.EosId], (row.Score + values[settings.EosId]) / divisor));
                }

                // what the model likes best, and a begun or a new form
                var tokens = new HashSet<int>(Search.Top(values, 2 * rows));
                foreach (var node in row.Form is { } form ? new[] { form, root } : [root])
                {
                    foreach (var (token, child) in node.Next)
                    {
                        if ((child.Terms & ~row.Met) != 0)
                        {
                            tokens.Add(token);
                        }
                    }
                }

                // a form just finished needs a token after it that does not go on with its word
                if (row.Form is { Ends: true })
                {
                    tokens.UnionWith(BestBoundaries(values, tokenizer, 4));
                }

                foreach (var token in tokens)
                {
                    if (token == settings.EosId || float.IsNegativeInfinity(values[token]))
                    {
                        continue;
                    }

                    var text = row.Text + tokenizer.TextOf(token);
                    if (avoid?.StandIn(text, finished: false) == true)
                    {
                        continue;
                    }

                    var met = Met(text, terms, row.Met, finished: false);
                    var next = row.Form is { } begun && begun.Next.TryGetValue(token, out var longer) ? longer : root.Next.GetValueOrDefault(token);
                    if (next is not null && (next.Terms & ~met) == 0)
                    {
                        next = null;
                    }

                    var done = 2 * BitOperations.PopCount((uint)met) + (next is null ? 0 : next.Ends ? 2 : 1);
                    (classes[Math.Min(done, 2 * terms.Count)] ??= []).Add(new Row([.. row.Tokens, token], text, row.Score + values[token], met, next, r));
                }
            }

            // the translations that ended are kept as many as there are beams; a running one that is already worse
            // than the best of them will not beat it
            finished = [.. finished.OrderByDescending(f => f.Score).Take(rows)];
            running = Share(classes, rows);
            if (finished.Count > 0)
            {
                running.RemoveAll(row => row.Score / divisor <= finished[0].Score);
            }

            if (running.Count == 0)
            {
                break;
            }

            var parents = new int[rows];
            for (var r = 0; r < rows; r++)
            {
                var row = running[Math.Min(r, running.Count - 1)];
                parents[r] = row.Parent;
                last[r] = row.Tokens[^1];
            }

            session.Reorder(parents);
        }

        return finished.Count > 0 ? finished[0] : null;
    }

    private sealed record Row(int[] Tokens, string Text, float Score, int Met, Node? Form, int Parent);

    /// <summary>A place in the tree of the tokens of all wanted forms: the terms that lie below, whether a form ends here.</summary>
    private sealed class Node
    {
        public Dictionary<int, Node> Next { get; } = [];

        public int Terms { get; set; }

        public bool Ends { get; set; }
    }

    private static int All(IReadOnlyList<TermEntry> terms) => (1 << terms.Count) - 1;

    private static Node Forms(MarianTokenizer tokenizer, IReadOnlyList<TermEntry> terms)
    {
        var root = new Node();
        for (var t = 0; t < terms.Count; t++)
        {
            foreach (var form in terms[t].Targets)
            {
                // as given and, for the start of a sentence, with a capital letter
                foreach (var written in new[] { form, char.ToUpperInvariant(form[0]) + form[1..] }.Distinct())
                {
                    // a form with letters the model cannot write is no help
                    var tokens = tokenizer.EncodeTarget(written)[..^1];
                    if (tokens.Length == 0 || tokens.Contains(tokenizer.UnknownId))
                    {
                        continue;
                    }

                    var node = root;
                    foreach (var token in tokens)
                    {
                        if (!node.Next.TryGetValue(token, out var child))
                        {
                            node.Next[token] = child = new Node();
                        }

                        node = child;
                        node.Terms |= 1 << t;
                    }

                    node.Ends = true;
                }
            }
        }

        return root;
    }

    // the terms the text contains, with those found before; each place in the text serves one term only
    private static int Met(string text, IReadOnlyList<TermEntry> terms, int met, bool finished)
    {
        for (var t = 0; t < terms.Count; t++)
        {
            if ((met & (1 << t)) != 0)
            {
                continue;
            }

            // the same term earlier in the sentence has taken the first places
            var places = terms.Take(t).Count(other => ReferenceEquals(other, terms[t]));
            if (Places(text, terms[t].Targets, finished) > places)
            {
                met |= 1 << t;
            }
        }

        return met;
    }

    // how many times one of the forms stands in the text
    private static int Places(string text, IReadOnlyList<string> forms, bool finished)
    {
        var count = 0;
        var from = 0;
        while (true)
        {
            int first = -1, end = 0;
            foreach (var form in forms)
            {
                var at = Words.IndexOf(text, form, from, finished);
                if (at >= 0 && (first < 0 || at < first || (at == first && at + form.Length > end)))
                {
                    (first, end) = (at, at + form.Length);
                }
            }

            if (first < 0)
            {
                return count;
            }

            count++;
            from = end;
        }
    }

    private static List<int> BestBoundaries(ReadOnlySpan<float> values, MarianTokenizer tokenizer, int count)
    {
        var best = new List<int>(count + 1);
        for (var v = 0; v < tokenizer.VocabularySize && v < values.Length; v++)
        {
            if ((best.Count < count || values[v] > values[best[^1]]) && tokenizer.StartsWord(v))
            {
                var at = best.Count;
                while (at > 0 && values[v] > values[best[at - 1]])
                {
                    at--;
                }

                best.Insert(at, v);
                if (best.Count > count)
                {
                    best.RemoveAt(count);
                }
            }
        }

        return best;
    }

    // each class that has hypotheses gets an equal share of the rows; what a class does not need goes to the classes
    // with more of the terms done
    private static List<Row> Share(List<Row>?[] classes, int rows)
    {
        var sorted = classes.Reverse().OfType<List<Row>>().Select(c => c.OrderByDescending(row => row.Score).ToList()).ToList();
        var taken = new int[sorted.Count];
        var left = rows;
        while (left > 0 && Enumerable.Range(0, sorted.Count).Any(c => taken[c] < sorted[c].Count))
        {
            for (var c = 0; c < sorted.Count && left > 0; c++)
            {
                if (taken[c] < sorted[c].Count)
                {
                    taken[c]++;
                    left--;
                }
            }
        }

        return [.. sorted.SelectMany((c, i) => c.Take(taken[i]))];
    }
}
