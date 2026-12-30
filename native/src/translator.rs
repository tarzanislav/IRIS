//! The translator – tokenizer, model and search together (`Translator.cs`): sentence by sentence, a sentence that is too
//! long in parts – and routes through other languages (`PackStore.Route`, `TranslationService`): a direct model, else
//! through Czech, then through English (RU→SK = ru-cs + cs-sk).

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use crate::error::Error;

use super::adapter::Adapter;
use super::marian::Marian;
use super::memory::{Glossary, Hidden, TranslationMemory};
use super::search::{self, GoOn, Hypothesis};
use super::sentences;
use super::team;
use super::wishes;
use super::words::{AvoidedWords, TermEntry, Terms};
use super::{Id, MarianConfig, MarianTokenizer, ModelFile};

/// Most threads a request may ask for; more would only cost memory and the start of threads.
pub const MOST_THREADS: usize = 64;

/// Hypotheses computed side by side in one session. More of them share each row of weights read from the main memory, which
/// is what takes the time; above some thirty the multipliers of the processor are busy and only memory would grow.
const ROWS: usize = 32;

/// Sentences that go through the route together – enough of them to replace those that have ended.
const STEP: usize = 64;

/// Most threads in one team: all of them share one session, and so what they read from the main memory.
const TEAM: usize = 8;

/// Most threads used when the caller does not say: every thread reads the weights of the whole model, so the memory of the
/// computer is what limits more of them, and each needs its own working arrays.
pub const MAX_THREADS: usize = 8;

/// One sentence translated by the bare model: text, the ids the model saw and gave, and the score of the search.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelResult {
    pub text: String,
    pub source: Vec<Id>,
    pub output: Vec<Id>,
    pub score: f32,
}

/// Where the translation of a sentence came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Origin {
    /// The model.
    Model,
    /// The memory of corrected sentences.
    Memory,
    /// The model with names put in by the glossary or with a wanted form of a term.
    Glossary,
}

/// A translated sentence, where its translation came from, and a note that says what could not be done.
#[derive(Debug, Clone, PartialEq)]
pub struct TranslatedSentence {
    pub source: String,
    pub translation: String,
    pub origin: Origin,
    pub note: Option<String>,
}

/// A translated text with the layout of the source, and its sentences.
#[derive(Debug, Clone, PartialEq)]
pub struct TranslatedText {
    pub text: String,
    pub sentences: Vec<TranslatedSentence>,
}

/// What a translation should contain and do without; by default nothing.
#[derive(Debug, Clone, Copy, Default)]
pub struct Wishes<'a> {
    /// names that are hidden from the model and come back in their wanted form
    pub glossary: Option<&'a Glossary>,
    pub terms: Option<&'a Terms>,
    pub avoid: Option<&'a AvoidedWords>,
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

    /// Adds what IRIS learned for this model. An adapter fits only the very model file it was learned on, so its SHA-256 is
    /// compared with that of the file the translator was loaded from.
    pub fn set_adapter(&mut self, adapter: Adapter, model_sha256: &str) -> Result<(), Error> {
        if !adapter.base_sha256().eq_ignore_ascii_case(model_sha256) {
            return Err(Error::Format("the adapter was learned on another model file".into()));
        }
        self.model.set_adapter(adapter)
    }

    /// Text sentence by sentence; lines, paragraphs and spaces between sentences stay. A sentence too long for the model is
    /// translated in parts. `beams` = 1 is greedy, `None` = the beams of the model.
    pub fn translate_text(
        &self,
        text: &str,
        beams: Option<usize>,
        wishes: Wishes,
    ) -> Result<(String, Vec<TranslatedSentence>), Error> {
        let segments = sentences::split(text);
        let translated = segments
            .iter()
            .filter(|s| s.sentence)
            .map(|s| self.translate_sentence(&s.text, beams, wishes))
            .collect::<Result<Vec<_>, _>>()?;
        let texts: Vec<&str> = translated.iter().map(|t| t.translation.as_str()).collect();
        Ok((sentences::join_segments(&segments, &texts), translated))
    }

    /// Translation of a sentence. Names of the glossary are hidden from the model behind numbers and come back in their
    /// wanted form; a term of the wishes is translated with one of its forms and the words to avoid are avoided where the
    /// model can do it; a sentence too long for the model is translated in parts.
    pub fn translate_sentence(
        &self,
        sentence: &str,
        beams: Option<usize>,
        wishes: Wishes,
    ) -> Result<TranslatedSentence, Error> {
        Ok(self
            .translate_sentences(&[sentence.to_string()], beams, wishes, &|_| Ok(()))?
            .remove(0))
    }

    /// Translations of sentences (each as [`Translator::translate_sentence`]). Greedy translates the sentences that fit in
    /// one decoder session, so that the weights read from memory serve many of them; the result is the same to the bit as one by one.
    pub fn translate_sentences(
        &self,
        sentences: &[String],
        beams: Option<usize>,
        wishes: Wishes,
        go_on: GoOn,
    ) -> Result<Vec<TranslatedSentence>, Error> {
        let hidden: Vec<Option<Hidden>> = sentences
            .iter()
            .map(|s| wishes.glossary.and_then(|glossary| glossary.hide(s)))
            .collect();
        // what the model sees: a sentence with hidden names, or as it is
        let seen: Vec<&str> = sentences
            .iter()
            .zip(&hidden)
            .map(|(sentence, hidden)| match hidden {
                Some(hidden) if !hidden.marks.is_empty() => hidden.text.as_str(),
                _ => sentence.as_str(),
            })
            .collect();
        let max = self.model.config().max_positions;
        let encoded = seen.iter().map(|s| self.tokenizer.encode(s)).enumerate();
        let mut fitting: Vec<(usize, Vec<Id>)> = encoded.filter(|(_, ids)| ids.len() <= max).collect();
        // the long ones first, so that none is left to run alone at the end
        fitting.sort_by_key(|(_, ids)| std::cmp::Reverse(ids.len()));
        let ids: Vec<&[Id]> = fitting.iter().map(|(_, ids)| ids.as_slice()).collect();
        let hypotheses = self.generate_all(&ids, beams.unwrap_or_else(|| self.model_beams()), go_on)?;
        // those too long for the model are translated below, one by one
        go_on(sentences.len() - fitting.len())?;
        let mut own: Vec<Option<ModelResult>> = vec![None; seen.len()];
        for ((i, source), best) in fitting.into_iter().zip(hypotheses) {
            own[i] = Some(self.result(source, best));
        }
        let mut results = Vec::with_capacity(sentences.len());
        for (((sentence, hidden), seen), own) in sentences.iter().zip(&hidden).zip(seen).zip(own) {
            let mut result = self.model_text(seen, own, beams, wishes, go_on)?;
            if let Some(hidden) = hidden {
                let mut refused = None;
                if hidden.marks.is_empty() {
                    refused = Some("the sentence has no free placeholder numbers; translated without the glossary");
                } else if let Some(text) = hidden.restore(&result.translation) {
                    result.translation = text;
                    result.origin = Origin::Glossary;
                } else {
                    refused =
                        Some("the glossary terms did not survive the translation; translated without the glossary");
                    result = self.model_text(sentence, None, beams, wishes, go_on)?;
                }
                result.note = join_notes(refused.map(str::to_string), result.note);
            }
            result.source.clone_from(sentence);
            results.push(result);
            go_on(0)?;
        }
        Ok(results)
    }

    /// The model's translation of a sentence (`own` when it is already known) with the terms and without the words to avoid; a
    /// sentence too long for the model is split into parts that fit – at ", ; :" or between words, as near the middle as
    /// possible – and their translations are joined with a space.
    fn model_text(
        &self,
        sentence: &str,
        own: Option<ModelResult>,
        beams: Option<usize>,
        wishes: Wishes,
        go_on: GoOn,
    ) -> Result<TranslatedSentence, Error> {
        if let Some(own) = own {
            return self.fulfil(sentence, own, beams, wishes, go_on);
        }
        if self.fits(sentence) {
            return self.fulfil(
                sentence,
                self.run_model_with(sentence, beams, go_on)?,
                beams,
                wishes,
                go_on,
            );
        }
        let mut parts = Vec::new();
        self.split(&sentence.encode_utf16().collect::<Vec<_>>(), &mut parts);
        let mut result = TranslatedSentence {
            source: sentence.to_string(),
            translation: String::new(),
            origin: Origin::Model,
            note: Some(format!(
                "the sentence was too long for the model and was translated in {} parts",
                parts.len()
            )),
        };
        for (i, part) in parts.iter().enumerate() {
            let part = self.fulfil(part, self.run_model_with(part, beams, go_on)?, beams, wishes, go_on)?;
            if i > 0 {
                result.translation.push(' ');
            }
            result.translation.push_str(&part.translation);
            if part.origin == Origin::Glossary {
                result.origin = Origin::Glossary;
            }
            result.note = join_notes(result.note, part.note);
        }
        Ok(result)
    }

    /// The translation of a sentence that fits: the model's own when it already has a wanted form of every term and no word to
    /// avoid, else the best one that fulfils it.
    fn fulfil(
        &self,
        sentence: &str,
        own: ModelResult,
        beams: Option<usize>,
        wishes: Wishes,
        go_on: GoOn,
    ) -> Result<TranslatedSentence, Error> {
        let result = |translation: String, origin: Origin, note: Option<String>| {
            Ok(TranslatedSentence {
                source: sentence.to_string(),
                translation,
                origin,
                note,
            })
        };
        let mut wanted = wishes.terms.map_or(Vec::new(), |terms| terms.find(sentence));
        let mut note = None;
        if wanted.len() > wishes::MAX_TERMS {
            note = Some(format!(
                "the sentence has more than {} terms; translated without them",
                wishes::MAX_TERMS
            ));
            wanted.clear();
        }
        let origin = if wanted.is_empty() {
            Origin::Model
        } else {
            Origin::Glossary
        };
        let is_clean = !wishes.avoid.is_some_and(|words| words.stand_in(&own.text));
        if is_clean && wishes::contains_all(&own.text, &wanted) {
            return result(own.text, origin, note);
        }

        let search = |terms: &[&TermEntry]| -> Result<Option<String>, Error> {
            let source = Arc::new(self.model.encode(&own.source)?);
            let rows = wishes::rows(beams.unwrap_or_else(|| self.model_beams()), terms.len());
            let mut session = self.model.session();
            session.push(&source, rows);
            let settings = &self.model.config().search;
            let found = wishes::find(
                &mut session,
                settings,
                &self.tokenizer,
                terms,
                wishes.avoid,
                own.output.len(),
                go_on,
            )?;
            Ok(found.map(|best| self.tokenizer.decode(&best.tokens)))
        };
        if let Some(text) = search(&wanted)? {
            return result(text, origin, note);
        }
        let not_avoided = || Some("a word to avoid is in the translation".to_string());
        if wanted.is_empty() {
            return result(own.text, Origin::Model, join_notes(note, not_avoided()));
        }
        note = Some("no translation with the terms was found; translated without them".into());
        if is_clean {
            return result(own.text, Origin::Model, note);
        }
        match search(&[])? {
            Some(text) => result(text, Origin::Model, note),
            None => result(own.text, Origin::Model, join_notes(note, not_avoided())),
        }
    }

    /// The bare model: translates one sentence as it is (without splitting); `beams` = 1 is greedy, `None` = the beams of the
    /// model. A sentence longer than the positions of the model is refused.
    pub fn run_model(&self, sentence: &str, beams: Option<usize>) -> Result<ModelResult, Error> {
        self.run_model_with(sentence, beams, &|_| Ok(()))
    }

    fn run_model_with(&self, sentence: &str, beams: Option<usize>, go_on: GoOn) -> Result<ModelResult, Error> {
        let source = self.tokenizer.encode(sentence);
        let beams = beams.unwrap_or_else(|| self.model_beams());
        let best = self.generate_all(&[&source], beams, go_on)?.remove(0);
        Ok(self.result(source, best))
    }

    fn result(&self, source: Vec<Id>, best: Hypothesis) -> ModelResult {
        ModelResult {
            text: self.tokenizer.decode(&best.tokens),
            source,
            output: best.tokens,
            score: best.score,
        }
    }

    /// Searches for the translation of source ids with the given number of beams (1 = greedy).
    pub fn generate(&self, source: &[Id], beams: usize) -> Result<Hypothesis, Error> {
        Ok(self.generate_all(&[source], beams, &|_| Ok(()))?.remove(0))
    }

    /// The same for many sentences, several of them side by side; each gets the same to the bit as alone.
    fn generate_all(&self, sources: &[&[Id]], beams: usize, go_on: GoOn) -> Result<Vec<Hypothesis>, Error> {
        let mut results: Vec<Option<Hypothesis>> = vec![None; sources.len()];
        let mut left = sources.iter();
        let mut next = || left.next().map(|ids| self.model.encode(ids)).transpose();
        let mut done = |i: usize, best| results[i] = Some(best);
        let at_once = ROWS.div_ceil(beams.max(1));
        search::search(&self.model, beams, at_once, &mut next, &mut done, go_on)?;
        Ok(results.into_iter().flatten().collect())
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

fn join_notes(first: Option<String>, second: Option<String>) -> Option<String> {
    match (first, second) {
        (Some(first), Some(second)) => Some(format!("{first}; {second}")),
        (first, second) => first.or(second),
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
    glossaries: HashMap<Pair, Glossary>,
    terms: HashMap<Pair, Terms>,
    avoid: Option<AvoidedWords>,
    memory: Option<TranslationMemory>,
}

impl RouteTranslator {
    fn new(route: Vec<Pair>, translators: HashMap<Pair, Translator>) -> Self {
        Self {
            route,
            translators,
            glossaries: HashMap::new(),
            terms: HashMap::new(),
            avoid: None,
            memory: None,
        }
    }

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
        Ok(Self::new(route, translators))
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
        Ok(Self::new(route, translators))
    }

    pub fn route(&self) -> &[Pair] {
        &self.route
    }

    /// The translator of a pair of the route.
    pub fn translator(&self, pair: &Pair) -> Option<&Translator> {
        self.translators.get(pair)
    }

    pub fn translator_mut(&mut self, pair: &Pair) -> Option<&mut Translator> {
        self.translators.get_mut(pair)
    }

    /// The translators of the route, to change them (tests: kernels).
    pub fn translators_mut(&mut self) -> impl Iterator<Item = &mut Translator> {
        self.translators.values_mut()
    }

    /// The memory of corrected sentences of the whole direction (e.g. ru → sk): a sentence in it is not translated at all.
    pub fn set_memory(&mut self, memory: TranslationMemory) {
        self.memory = Some(memory);
    }

    /// Names of one step of the route.
    pub fn set_glossary(&mut self, pair: Pair, glossary: Glossary) {
        self.glossaries.insert(pair, glossary);
    }

    /// Terms with inflected forms of one step of the route (e.g. of ru-cs and of cs-sk for ru → sk).
    pub fn set_terms(&mut self, pair: Pair, terms: Terms) {
        self.terms.insert(pair, terms);
    }

    /// Words to avoid at every step of the route.
    pub fn set_avoid(&mut self, words: AvoidedWords) {
        self.avoid = Some(words);
    }

    /// Text sentence by sentence along the whole route; the text of one step is the source of the next (sentence by sentence,
    /// as `TranslationService`). `beams` = 1 is greedy, `None` = the beams of each model.
    pub fn translate(&self, text: &str, beams: Option<usize>) -> Result<TranslatedText, Error> {
        Ok(self.translate_texts(&[text], beams)?.remove(0))
    }

    /// Several texts at once (each as [`RouteTranslator::translate`]) on this thread; greedy translates the sentences of all
    /// the texts in shared batches.
    pub fn translate_texts(&self, texts: &[&str], beams: Option<usize>) -> Result<Vec<TranslatedText>, Error> {
        self.translate_all(texts, beams, Some(1), &mut |_, _| true)
    }

    /// Sentences along the whole route: from the memory, or step by step through the models.
    fn translate_sentences(
        &self,
        sources: &[&str],
        beams: Option<usize>,
        go_on: GoOn,
    ) -> Result<Vec<TranslatedSentence>, Error> {
        let mut done: Vec<TranslatedSentence> = Vec::with_capacity(sources.len());
        let mut left: Vec<usize> = Vec::new();
        for source in sources {
            let remembered = self.memory.as_ref().map_or(Ok(None), |memory| memory.get(source))?;
            if remembered.is_none() {
                left.push(done.len());
            }
            done.push(TranslatedSentence {
                source: source.to_string(),
                origin: if remembered.is_some() {
                    Origin::Memory
                } else {
                    Origin::Model
                },
                translation: remembered.unwrap_or_default(),
                note: None,
            });
        }
        go_on((sources.len() - left.len()) * self.route.len())?;
        let mut current: Vec<String> = left.iter().map(|&i| done[i].source.clone()).collect();
        for pair in &self.route {
            let translator = self
                .translators
                .get(pair)
                .ok_or_else(|| Error::Invalid(format!("model {pair} is missing")))?;
            let wishes = Wishes {
                glossary: self.glossaries.get(pair),
                terms: self.terms.get(pair),
                avoid: self.avoid.as_ref(),
            };
            let translated = translator.translate_sentences(&current, beams, wishes, go_on)?;
            for ((&i, text), step) in left.iter().zip(&mut current).zip(translated) {
                if step.origin == Origin::Glossary {
                    done[i].origin = Origin::Glossary;
                }
                done[i].note = join_notes(done[i].note.take(), step.note);
                *text = step.translation;
            }
        }
        for (&i, text) in left.iter().zip(current) {
            done[i].translation = text;
        }
        Ok(done)
    }

    /// Many texts in several threads (`None` = as this computer allows, at most [`MAX_THREADS`]); the result does not depend
    /// on their number. The threads share the computation of many sentences side by side (more than [`TEAM`] of them in
    /// several teams). `progress(done, total)` is called some times a second, so also again with the same numbers, one
    /// call at a time: how much of the work is done, counted in texts, `total` only at the end; when it answers false, the rest is not translated and the result is [`Error::Cancelled`].
    pub fn translate_all(
        &self,
        texts: &[&str],
        beams: Option<usize>,
        threads: Option<usize>,
        progress: &mut (dyn FnMut(usize, usize) -> bool + Send),
    ) -> Result<Vec<TranslatedText>, Error> {
        let total = texts.len();
        let segments: Vec<Vec<sentences::Segment>> = texts.iter().map(|t| sentences::split(t)).collect();
        let sources: Vec<(usize, &str)> = segments
            .iter()
            .enumerate()
            .flat_map(|(i, segments)| {
                segments
                    .iter()
                    .filter(|s| s.sentence)
                    .map(move |s| (i, s.text.as_str()))
            })
            .collect();
        let threads = threads
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map_or(1, usize::from)
                    .min(MAX_THREADS)
            })
            .clamp(1, MOST_THREADS);
        let groups = threads.div_ceil(TEAM).min(sources.len().div_ceil(STEP)).max(1);

        struct Shared<'a> {
            results: Vec<Option<TranslatedSentence>>,
            /// steps of sentences through a model that are done, of all of them
            steps: usize,
            all: usize,
            texts: usize,
            /// texts reported as finished
            done: usize,
            error: Option<Error>,
            progress: &'a mut (dyn FnMut(usize, usize) -> bool + Send),
        }
        impl Shared<'_> {
            fn report(&mut self, steps: usize) -> Result<(), Error> {
                self.steps += steps;
                // the last text is finished only when everything is
                let share = (self.steps * self.texts).checked_div(self.all).unwrap_or(0);
                self.done = share.min(self.texts.saturating_sub(1)).max(self.done);
                if self.error.is_none() && !(self.progress)(self.done, self.texts) {
                    self.error = Some(Error::Cancelled);
                }
                self.error.as_ref().map_or(Ok(()), |_| Err(Error::Cancelled))
            }
        }
        let shared = Shared {
            results: vec![None; sources.len()],
            steps: 0,
            all: sources.len() * self.route.len(),
            texts: total,
            done: 0,
            error: None,
            progress,
        };
        let next = AtomicUsize::new(0);
        let shared = Mutex::new(shared);
        let work = || loop {
            let start = next.fetch_add(STEP, Ordering::Relaxed);
            if start >= sources.len() {
                return;
            }
            let part = start..(start + STEP).min(sources.len());
            let given: Vec<&str> = sources[part.clone()].iter().map(|&(_, sentence)| sentence).collect();
            let go_on = |ended| shared.lock().unwrap_or_else(PoisonError::into_inner).report(ended);
            let translated = self.translate_sentences(&given, beams, &go_on);
            let mut shared = shared.lock().unwrap_or_else(PoisonError::into_inner);
            match translated {
                Ok(translated) => {
                    for (i, sentence) in part.zip(translated) {
                        shared.results[i] = Some(sentence);
                    }
                }
                Err(e) => shared.error = shared.error.take().or(Some(e)),
            }
            if shared.error.is_some() {
                next.store(sources.len(), Ordering::Relaxed);
                return;
            }
        };
        std::thread::scope(|scope| {
            let team = |group: usize| threads / groups + usize::from(group < threads % groups);
            for group in 1..groups {
                scope.spawn(move || team::with_team(team(group), work));
            }
            team::with_team(team(0), work);
        });
        let shared = shared.into_inner().unwrap_or_else(PoisonError::into_inner);
        if let Some(e) = shared.error {
            return Err(e);
        }
        if total > 0 {
            // everything is done: a "stop" now has nothing left to stop
            (shared.progress)(total, total);
        }
        let mut translated = shared.results.into_iter().flatten();
        Ok(segments
            .iter()
            .map(|segments| {
                let count = segments.iter().filter(|s| s.sentence).count();
                let sentences: Vec<TranslatedSentence> = translated.by_ref().take(count).collect();
                let translations: Vec<&str> = sentences.iter().map(|s| s.translation.as_str()).collect();
                TranslatedText {
                    text: sentences::join_segments(segments, &translations),
                    sentences,
                }
            })
            .collect())
    }
}
