//! The translator – tokenizer, model and search together (`Translator.cs`): sentence by sentence, a sentence that is too
//! long in parts – and routes through other languages (`PackStore.Route`, `TranslationService`): a direct model, else
//! through Czech, then through English (RU→SK = ru-cs + cs-sk). Translation memory, glossary, terms and words to avoid
//! are not here yet – the translation is that of `iris lines --no-memory --no-glossary` without terms.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::path::{Path, PathBuf};

use crate::error::Error;

use super::marian::Marian;
use super::search::{self, Hypothesis};
use super::sentences;
use super::{Id, MarianConfig, MarianTokenizer, ModelFile};

/// At most this many sentences in one greedy batch.
pub const BATCH: usize = 16;

/// One sentence translated by the bare model: text, the ids the model saw and gave, and the score of the search.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelResult {
    pub text: String,
    pub source: Vec<Id>,
    pub output: Vec<Id>,
    pub score: f32,
}

/// A translated sentence and a note when it had to be split.
#[derive(Debug, Clone, PartialEq)]
pub struct TranslatedSentence {
    pub source: String,
    pub translation: String,
    pub note: Option<String>,
}

/// Translator of one Marian model. It does not change after loading, so it can translate in several threads at once (each
/// thread has its own decoder session).
pub struct Translator {
    model: Marian,
    tokenizer: MarianTokenizer,
}

impl Translator {
    /// Loads a Marian model file (`.iris`).
    pub fn load(path: &Path) -> Result<Self, Error> {
        let file = ModelFile::open(path)?;
        Self::from_file(&file)
    }

    pub fn from_file(file: &ModelFile) -> Result<Self, Error> {
        let config = MarianConfig::from_file(file)?;
        // the tokenizer first: what reading it needs for a while is free again before the weights come
        let tokenizer = MarianTokenizer::from_file(file, &config)?;
        let model = Marian::load(file, &config)?;
        Ok(Self { model, tokenizer })
    }

    pub fn model(&self) -> &Marian {
        &self.model
    }

    /// The model, to change its kernels (tests).
    pub fn model_mut(&mut self) -> &mut Marian {
        &mut self.model
    }

    pub fn tokenizer(&self) -> &MarianTokenizer {
        &self.tokenizer
    }

    /// Beams of the model (the default search).
    pub fn model_beams(&self) -> usize {
        self.model.config().search.beams
    }

    /// Text sentence by sentence; lines, paragraphs and spaces between sentences stay. A sentence too long for the model is
    /// translated in parts. `beams` = 1 is greedy, `None` = the beams of the model.
    pub fn translate_text(&self, text: &str, beams: Option<usize>) -> Result<(String, Vec<TranslatedSentence>), Error> {
        let segments = sentences::split(text);
        let mut translated = Vec::new();
        for segment in segments.iter().filter(|u| u.sentence) {
            let (translation, note) = self.translate_sentence(&segment.text, beams)?;
            translated.push(TranslatedSentence {
                source: segment.text.clone(),
                translation,
                note,
            });
        }
        let texts: Vec<&str> = translated.iter().map(|v| v.translation.as_str()).collect();
        Ok((sentences::join_segments(&segments, &texts), translated))
    }

    /// Translation of a sentence by the model; a sentence too long for the model is split into parts that fit – at ", ; :" or
    /// between words, as near the middle as possible – and their translations are joined with a space.
    pub fn translate_sentence(&self, sentence: &str, beams: Option<usize>) -> Result<(String, Option<String>), Error> {
        if self.fits(sentence) {
            return Ok((self.run_model(sentence, beams)?.text, None));
        }
        let mut parts = Vec::new();
        self.split(&sentence.encode_utf16().collect::<Vec<_>>(), &mut parts);
        let translations = parts
            .iter()
            .map(|c| self.run_model(c, beams).map(|v| v.text))
            .collect::<Result<Vec<_>, _>>()?;
        Ok((
            translations.join(" "),
            Some(format!(
                "the sentence was too long for the model and was translated in {} parts",
                parts.len()
            )),
        ))
    }

    /// Translations of sentences (each as [`Translator::translate_sentence`]). Greedy translates the sentences that fit in
    /// batches of [`BATCH`] (one decoder session, each sentence its own source) – so the weights of the model are read once for
    /// the whole batch; the result is the same to the bit as one by one.
    pub fn translate_sentences(&self, sentences: &[String], beams: Option<usize>) -> Result<Vec<String>, Error> {
        let mut translations: Vec<Option<String>> = vec![None; sentences.len()];
        if beams.unwrap_or_else(|| self.model_beams()) == 1 {
            let max = self.model.config().max_positions;
            let fitting: Vec<(usize, Vec<Id>)> = sentences
                .iter()
                .enumerate()
                .map(|(i, v)| (i, self.tokenizer.encode(v)))
                .filter(|(_, ids)| ids.len() <= max)
                .collect();
            for chunk in fitting.chunks(BATCH) {
                let sources = chunk
                    .iter()
                    .map(|(_, ids)| self.model.encode(ids))
                    .collect::<Result<Vec<_>, _>>()?;
                let mut session = self.model.session(sources.iter().collect());
                let hypotheses = search::greedy_batch(&mut session, &self.model.config().search)?;
                for ((i, _), h) in chunk.iter().zip(hypotheses) {
                    translations[*i] = Some(self.tokenizer.decode(&h.tokens));
                }
            }
        }
        sentences
            .iter()
            .zip(translations)
            .map(|(sentence, translation)| match translation {
                Some(p) => Ok(p),
                None => self.translate_sentence(sentence, beams).map(|(p, _)| p),
            })
            .collect()
    }

    /// The bare model: translates one sentence as it is (without splitting); `beams` = 1 is greedy, `None` = the beams of the
    /// model. A sentence longer than the positions of the model is refused.
    pub fn run_model(&self, sentence: &str, beams: Option<usize>) -> Result<ModelResult, Error> {
        let source = self.tokenizer.encode(sentence);
        let best = self.generate(&source, beams.unwrap_or_else(|| self.model_beams()))?;
        Ok(ModelResult {
            text: self.tokenizer.decode(&best.tokens),
            source,
            output: best.tokens,
            score: best.score,
        })
    }

    /// Searches for the translation of source ids with the given number of beams (1 = greedy).
    pub fn generate(&self, source: &[Id], beams: usize) -> Result<Hypothesis, Error> {
        if beams < 1 {
            return Err(Error::Invalid("the number of beams must be at least 1".into()));
        }
        let encoded = self.model.encode(source)?;
        let mut session = self.model.sentence_session(&encoded, beams);
        let settings = &self.model.config().search;
        if beams == 1 {
            search::greedy(&mut session, settings)
        } else {
            search::beam(&mut session, settings)
        }
    }

    fn fits(&self, text: &str) -> bool {
        self.tokenizer.encode(text).len() <= self.model.config().max_positions
    }

    /// Splits as the C# code: lengths and positions in UTF-16 units (as `string` in .NET).
    fn split(&self, text: &[u16], parts: &mut Vec<String>) {
        let string = String::from_utf16_lossy(text);
        if text.len() < 2 || self.fits(&string) {
            parts.push(string);
            return;
        }
        let middle = text.len() / 2;
        let mut place = boundary(text, middle, |c| matches!(c, ',' | ';' | ':'));
        if place.is_none() {
            place = boundary(text, middle, |_| true);
        }
        let place = place.unwrap_or(middle);
        self.split(&trim_units(&text[..place]), parts);
        self.split(&trim_units(&text[place..]), parts);
    }
}

/// A space as `char.IsWhiteSpace` (half of a surrogate pair is not a space).
fn space16(u: u16) -> bool {
    char::from_u32(u32::from(u)).is_some_and(char::is_whitespace)
}

/// The place after a separator followed by a space, nearest to the middle (of equals the first).
fn boundary(text: &[u16], middle: usize, separator: impl Fn(char) -> bool) -> Option<usize> {
    let mut best: Option<usize> = None;
    for i in 1..text.len().saturating_sub(1) {
        let before = char::from_u32(u32::from(text[i - 1])).is_some_and(&separator);
        if space16(text[i]) && before && best.is_none_or(|b| i.abs_diff(middle) < b.abs_diff(middle)) {
            best = Some(i);
        }
    }
    best
}

/// `string.Trim()` – spaces off both ends.
fn trim_units(text: &[u16]) -> Vec<u16> {
    let start = text.iter().position(|&u| !space16(u)).unwrap_or(text.len());
    let end = text.iter().rposition(|&u| !space16(u)).map_or(start, |k| k + 1);
    text[start..end].to_vec()
}

/// A direction of translation, e.g. ru → cs, written "ru-cs" (ISO 639-1 codes, small letters).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Pair {
    pub source: String,
    pub target: String,
}

impl Pair {
    pub fn new(source: &str, target: &str) -> Self {
        Self {
            source: source.to_string(),
            target: target.to_string(),
        }
    }

    /// "en-sk" → a pair; two different codes of two small letters, else nothing.
    pub fn parse(text: &str) -> Option<Self> {
        let (source, target) = text.split_once('-')?;
        (is_code(source) && is_code(target) && source != target && !target.contains('-'))
            .then(|| Self::new(source, target))
    }
}

impl fmt::Display for Pair {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}-{}", self.source, self.target)
    }
}

/// A language code: two small ASCII letters.
pub fn is_code(code: &str) -> bool {
    code.len() == 2 && code.bytes().all(|b| b.is_ascii_lowercase())
}

/// Languages a translation may go through when there is no direct model, in order of preference: Czech (nearest to Slovak –
/// RU→SK goes through Czech, not through English), then English.
pub const PIVOTS: [&str; 2] = ["cs", "en"];

/// A folder of models: one file per direction – named after the pair ("en-sk.iris") or as in a release of IRIS, with the
/// pair at the end ("opus-mt-tc-big-zle-zlw-ru-cs-int8.iris").
pub struct Packs {
    folder: PathBuf,
}

impl Packs {
    pub fn new(folder: impl Into<PathBuf>) -> Self {
        Self { folder: folder.into() }
    }

    /// The model file of a pair: its own name ("en-sk.iris"), else the first file of a release with this pair (in alphabetical
    /// order), else the place where it would be installed.
    pub fn path_of(&self, pair: &Pair) -> PathBuf {
        let own = self.folder.join(format!("{pair}.iris"));
        if own.is_file() {
            return own;
        }
        let mut paths: Vec<PathBuf> = self
            .files()
            .into_iter()
            .filter(|(_, p)| p == pair)
            .map(|(c, _)| c)
            .collect();
        paths.sort();
        paths.into_iter().next().unwrap_or(own)
    }

    pub fn is_installed(&self, pair: &Pair) -> bool {
        self.path_of(pair).is_file()
    }

    /// Installed pairs in a fixed order.
    pub fn installed(&self) -> Vec<Pair> {
        let mut pairs: Vec<Pair> = self.files().into_iter().map(|(_, p)| p).collect();
        pairs.sort_by_key(|p| p.to_string());
        pairs.dedup();
        pairs
    }

    /// Model files in the folder and their pairs (from the name: "en-sk.iris", "…-en-sk.iris", "…-en-sk-int8.iris").
    fn files(&self) -> Vec<(PathBuf, Pair)> {
        let Ok(entries) = std::fs::read_dir(&self.folder) else {
            return Vec::new();
        };
        let mut files = Vec::new();
        for item in entries.flatten() {
            let path = item.path();
            let iris_extension = path.extension().and_then(|p| p.to_str()).is_some_and(|p| {
                if cfg!(windows) {
                    p.eq_ignore_ascii_case("iris")
                } else {
                    p == "iris"
                }
            });
            if !iris_extension || !path.is_file() {
                continue;
            }
            let Some(name) = path.file_stem().and_then(|m| m.to_str()) else {
                continue;
            };
            let name = name.strip_suffix("-int8").unwrap_or(name);
            let parts: Vec<&str> = name.split('-').collect();
            if parts.len() >= 2 {
                let text = format!("{}-{}", parts[parts.len() - 2], parts[parts.len() - 1]);
                if let Some(pair) = Pair::parse(&text) {
                    files.push((path, pair));
                }
            }
        }
        files
    }

    /// Models that translate from one language to another: a direct one, else the shortest chain through other languages (at
    /// most three models), the languages of [`PIVOTS`] in order of preference – e.g. ru-cs and cs-sk for ru → sk; `None` when
    /// the installed models cannot do it.
    pub fn route(&self, source: &str, target: &str) -> Option<Vec<Pair>> {
        route_from(&self.installed().into_iter().collect(), source, target)
    }
}

/// A route of the available pairs: a direct model, else the shortest chain through other languages (at most three
/// models), the languages of [`PIVOTS`] in order of preference (see [`Packs::route`]).
pub fn route_from(pairs: &HashSet<Pair>, source: &str, target: &str) -> Option<Vec<Pair>> {
    let direct = Pair::new(source, target);
    if pairs.contains(&direct) {
        return Some(vec![direct]);
    }
    let pivots: Vec<&str> = PIVOTS.iter().copied().filter(|&p| p != source && p != target).collect();
    for &middle in &pivots {
        let (a, b) = (Pair::new(source, middle), Pair::new(middle, target));
        if pairs.contains(&a) && pairs.contains(&b) {
            return Some(vec![a, b]);
        }
    }
    for &first in &pivots {
        for &second in pivots.iter().filter(|&&m| m != first) {
            let chain = vec![
                Pair::new(source, first),
                Pair::new(first, second),
                Pair::new(second, target),
            ];
            if chain.iter().all(|p| pairs.contains(p)) {
                return Some(chain);
            }
        }
    }
    None
}

/// The translators of a route loaded at once (each model once), ready to translate in several threads.
pub struct RouteTranslator {
    route: Vec<Pair>,
    translators: HashMap<Pair, Translator>,
}

impl RouteTranslator {
    /// Loads the models of a route (side by side, each in its own thread).
    pub fn load(packs: &Packs, route: Vec<Pair>) -> Result<Self, Error> {
        let mut distinct: Vec<Pair> = Vec::new();
        for p in &route {
            if !distinct.contains(p) {
                distinct.push(p.clone());
            }
        }
        let loaded: Vec<Result<Translator, Error>> = std::thread::scope(|s| {
            let threads: Vec<_> = distinct
                .iter()
                .map(|p| {
                    let path = packs.path_of(p);
                    s.spawn(move || Translator::load(&path))
                })
                .collect();
            threads
                .into_iter()
                .map(|v| {
                    v.join()
                        .unwrap_or_else(|_| Err(Error::Invalid("loading the model failed".into())))
                })
                .collect()
        });
        let mut translators = HashMap::new();
        for (pair, translator) in distinct.into_iter().zip(loaded) {
            let translator = translator.map_err(|e| Error::Invalid(format!("model {pair}: {e}")))?;
            translators.insert(pair, translator);
        }
        Ok(Self { route, translators })
    }

    /// Loads the models of a route from the given files.
    pub fn from_files(route: Vec<Pair>, paths: &HashMap<Pair, PathBuf>) -> Result<Self, Error> {
        let mut translators = HashMap::new();
        for pair in &route {
            if translators.contains_key(pair) {
                continue;
            }
            let path = paths
                .get(pair)
                .ok_or_else(|| Error::Invalid(format!("model {pair} is missing")))?;
            let p = Translator::load(path).map_err(|e| Error::Invalid(format!("model {pair}: {e}")))?;
            translators.insert(pair.clone(), p);
        }
        Ok(Self { route, translators })
    }

    pub fn route(&self) -> &[Pair] {
        &self.route
    }

    /// The translator of a pair of the route.
    pub fn translator(&self, pair: &Pair) -> Option<&Translator> {
        self.translators.get(pair)
    }

    /// The translators of the route, to change them (tests: kernels).
    pub fn translators_mut(&mut self) -> impl Iterator<Item = &mut Translator> {
        self.translators.values_mut()
    }

    /// Text sentence by sentence along the whole route; the text of one step is the source of the next (sentence by sentence,
    /// as `TranslationService`). `beams` = 1 is greedy, `None` = the beams of each model.
    pub fn translate(&self, text: &str, beams: Option<usize>) -> Result<String, Error> {
        Ok(self.translate_texts(&[text], beams)?.remove(0))
    }

    /// Several texts at once (each as [`RouteTranslator::translate`]); greedy translates the sentences of all the texts in
    /// shared batches.
    pub fn translate_texts(&self, texts: &[&str], beams: Option<usize>) -> Result<Vec<String>, Error> {
        let segments: Vec<Vec<sentences::Segment>> = texts.iter().map(|t| sentences::split(t)).collect();
        let mut sentences: Vec<String> = segments
            .iter()
            .flatten()
            .filter(|u| u.sentence)
            .map(|u| u.text.clone())
            .collect();
        for pair in &self.route {
            let translator = self
                .translators
                .get(pair)
                .ok_or_else(|| Error::Invalid(format!("model {pair} is missing")))?;
            sentences = translator.translate_sentences(&sentences, beams)?;
        }
        let mut translations = sentences.into_iter();
        Ok(segments
            .iter()
            .map(|u| {
                let count = u.iter().filter(|x| x.sentence).count();
                let text: Vec<String> = translations.by_ref().take(count).collect();
                sentences::join_segments(u, &text)
            })
            .collect())
    }
}
