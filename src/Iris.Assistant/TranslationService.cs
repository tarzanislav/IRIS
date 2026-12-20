using System.Collections.Concurrent;
using Iris.Assistant.Packs;
using Iris.Learning;
using Iris.Memory;
using Iris.Model;
using Iris.Translation;

namespace Iris.Assistant;

/// <summary>A translated text of the application: the translation, its sentences and the packs it went through.</summary>
public sealed record AppTranslation(string Text, IReadOnlyList<SentenceTranslation> Sentences, IReadOnlyList<LanguagePair> Route)
{
    /// <summary>True when the text went through another language because no direct pack is installed.</summary>
    public bool ThroughPivot => Route.Count > 1;

    /// <summary>The languages the text went through (e.g. ["cs"] for ru → cs → sk).</summary>
    public IReadOnlyList<string> Through => [.. Route.Skip(1).Select(p => p.Source)];
}

/// <summary>
/// Translates texts with the installed language packs, the translation memory and the glossary of each direction.
/// A model is loaded the first time its pair is needed and stays loaded; one service serves the whole application and
/// may be used from several threads. A sentence the owner corrected for this direction is taken from the memory first;
/// without a direct pack the sentence goes through another language (Czech before English, see PackStore.Pivots),
/// each step with its own glossary.
/// </summary>
public sealed class TranslationService(PackStore packs, Func<LanguagePair, TranslationMemory> memoryOf, Func<LanguagePair, Glossary> glossaryOf,
    Func<LanguagePair, string>? learnedOf = null, Func<LanguagePair, Terms?>? termsOf = null, AvoidedWords? avoid = null)
{
    private bool _useLearned = true;

    private readonly ConcurrentDictionary<LanguagePair, Lazy<Translator>> _translators = new();
    private readonly ConcurrentDictionary<LanguagePair, TranslationMemory> _memories = new();
    private readonly ConcurrentDictionary<LanguagePair, Glossary> _glossaries = new();
    private readonly ConcurrentDictionary<LanguagePair, Terms?> _terms = new();

    /// <summary>The service with the files of this computer (IrisPaths): models, memories and glossaries.</summary>
    public static TranslationService ForThisComputer() => new(
        new PackStore(IrisPaths.Models),
        pair => TranslationMemory.Open(IrisPaths.Memory(pair.ToString())),
        pair => File.Exists(IrisPaths.Glossary(pair.ToString())) ? Glossary.Load(IrisPaths.Glossary(pair.ToString())) : new Glossary(),
        pair => IrisPaths.Learned(pair.ToString()),
        TermsOfThisComputer);

    /// <summary>The terms of a direction from the files of this computer, null when there are none.</summary>
    public static Terms? TermsOfThisComputer(LanguagePair pair) =>
        File.Exists(IrisPaths.Terms(pair.ToString())) ? Terms.Load(IrisPaths.Terms(pair.ToString())) : null;

    /// <summary>
    /// Whether translations use what IRIS learned for a direction (its adapter, if one passed its check). Changing it
    /// reloads the models when they are next needed.
    /// </summary>
    public bool UseLearned
    {
        get => _useLearned;
        set
        {
            if (_useLearned != value)
            {
                _useLearned = value;
                _translators.Clear();
            }
        }
    }

    /// <summary>The file of what IRIS learned for a direction (it may not exist), or null when this service keeps none.</summary>
    public string? LearnedPath(LanguagePair pair) => learnedOf?.Invoke(pair);

    /// <summary>Whether a direction translates with a learned adapter now (after it was loaded).</summary>
    public bool IsLearned(LanguagePair pair) =>
        _translators.TryGetValue(pair, out var lazy) && lazy.IsValueCreated && lazy.Value.Model.HasAdapter;

    public PackStore Packs { get; } = packs;

    /// <summary>The translation memory of a direction (the corrections of the owner).</summary>
    public TranslationMemory MemoryFor(LanguagePair pair) => _memories.GetOrAdd(pair, memoryOf);

    /// <summary>The glossary of names and titles of a direction.</summary>
    public Glossary GlossaryFor(LanguagePair pair) => _glossaries.GetOrAdd(pair, glossaryOf);

    /// <summary>The terms with inflected forms of a direction, null when there are none.</summary>
    public Terms? TermsFor(LanguagePair pair) => _terms.GetOrAdd(pair, p => termsOf?.Invoke(p));

    /// <summary>Whether a text can be translated from one language to another with the installed packs.</summary>
    public bool CanTranslate(string source, string target) => Packs.Route(source, target) is not null;

    /// <summary>
    /// Translates a text; beams = 1 is greedy (quick), null = the beams of the model (best). Sentences, lines and
    /// paragraphs keep their places. Cancellation is checked before each sentence.
    /// </summary>
    public AppTranslation Translate(string text, string source, string target, int? beams = null,
        CancellationToken cancellation = default, IProgress<TranslationProgress>? progress = null)
    {
        var route = Packs.Route(source, target)
            ?? throw new InvalidOperationException($"no language pack translates {source} → {target}");
        var direct = new LanguagePair(source, target);
        var memory = MemoryFor(direct);
        var segments = Segmenter.Split(text);
        var sentences = segments.Where(s => s.IsSentence).ToList();
        var results = new List<SentenceTranslation>(sentences.Count);
        foreach (var sentence in sentences)
        {
            cancellation.ThrowIfCancellationRequested();
            results.Add(TranslateSentence(sentence.Text, route, memory, beams));
            progress?.Report(new TranslationProgress(results.Count, sentences.Count));
        }

        return new AppTranslation(Segmenter.Join(segments, [.. results.Select(r => r.Target)]), results, route);
    }

    /// <summary>Loads the model of a pair now (e.g. while the window opens) instead of at the first translation.</summary>
    public void Preload(LanguagePair pair) => _ = TranslatorOf(pair);

    /// <summary>Forgets the memories and glossaries read so far (after the user deleted their data).</summary>
    public void ForgetUserData()
    {
        _memories.Clear();
        _glossaries.Clear();
        _terms.Clear();
    }

    /// <summary>Forgets a loaded model, e.g. after its pack was removed or replaced.</summary>
    public void Unload(LanguagePair pair) => _translators.TryRemove(pair, out _);

    private SentenceTranslation TranslateSentence(string sentence, IReadOnlyList<LanguagePair> route, TranslationMemory memory, int? beams)
    {
        if (memory.TryGet(sentence, out var remembered))
        {
            return new SentenceTranslation(sentence, remembered, TranslationOrigin.Memory);
        }

        if (route.Count == 1)
        {
            return TranslatorOf(route[0]).TranslateSentence(sentence, beams, null, GlossaryFor(route[0]), TermsFor(route[0]), avoid);
        }

        // through other languages: each pack with its own glossary, the text of one step is the source of the next
        var steps = new List<SentenceTranslation>(route.Count);
        var text = sentence;
        foreach (var pair in route)
        {
            var step = TranslatorOf(pair).TranslateSentence(text, beams, null, GlossaryFor(pair), TermsFor(pair), avoid);
            steps.Add(step);
            text = step.Target;
        }

        var through = "translated through " + string.Join(", ", route.Skip(1).Select(p => p.Source));
        var notes = string.Join("; ", new[] { through }.Concat(steps.Select(s => s.Note)).OfType<string>());
        var origin = steps.Any(s => s.Origin == TranslationOrigin.Glossary) ? TranslationOrigin.Glossary : TranslationOrigin.Model;
        return new SentenceTranslation(sentence, text, origin, notes);
    }

    private Translator TranslatorOf(LanguagePair pair) =>
        _translators.GetOrAdd(pair, p => new Lazy<Translator>(() => Load(p), LazyThreadSafetyMode.ExecutionAndPublication)).Value;

    // the model of a pack, with its learned adapter when it is wanted and belongs to this very pack file
    private Translator Load(LanguagePair pair)
    {
        var path = Packs.PathOf(pair);
        var translator = Translator.Load(path);
        if (!_useLearned || LearnedPath(pair) is not { } learned || !File.Exists(learned))
        {
            return translator;
        }

        try
        {
            return translator.WithAdapter(Adapter.Load(learned), ModelFile.Sha256(path));
        }
        catch (Exception ex) when (ex is FormatException or IOException)
        {
            // learned on another version of the pack, or damaged: the pack alone still translates
            return translator;
        }
    }
}
