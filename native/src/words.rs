//! Words of a translation: terms with inflected forms that it should contain and words it should do without. The same
//! as `Terms.cs` and `AvoidedWords.cs`, files included; whole words, small and capital letters alike.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use crate::error::Error;

use super::sentences::{is_word_character, to_upper};

/// A text prepared for comparison: every character in capitals (as `OrdinalIgnoreCase` of .NET compares) and whether it
/// belongs to a word.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Folded {
    upper: Vec<char>,
    word: Vec<bool>,
}

impl Folded {
    pub fn new(text: &str) -> Self {
        let mut folded = Self::default();
        folded.push(text);
        folded
    }

    pub fn push(&mut self, text: &str) {
        for c in text.chars() {
            self.upper.push(to_upper(c));
            self.word.push(is_word_character(c));
        }
    }

    pub fn truncate(&mut self, length: usize) {
        self.upper.truncate(length);
        self.word.truncate(length);
    }

    /// Length in characters.
    pub fn len(&self) -> usize {
        self.upper.len()
    }

    pub fn is_empty(&self) -> bool {
        self.upper.is_empty()
    }

    /// Whether the piece `start..end` is not a part of a longer word. The end of an unfinished text is no boundary: its
    /// last word may still grow.
    fn is_whole(&self, start: usize, end: usize, finished: bool) -> bool {
        (start == 0 || !self.word[start - 1]) && if end == self.len() { finished } else { !self.word[end] }
    }

    /// Where a form stands in the text as whole words, from a place on.
    fn find(&self, form: &Folded, from: usize, finished: bool) -> Option<usize> {
        let first = *form.upper.first()?;
        let last = self.len().checked_sub(form.len())?;
        (from..=last).find(|&i| {
            let end = i + form.len();
            self.upper[i] == first && self.upper[i..end] == form.upper[..] && self.is_whole(i, end, finished)
        })
    }
}

/// A term with its inflected forms: any of the source forms in a sentence wants one of the target forms in its translation;
/// which one (the case, the number) the model chooses.
#[derive(Debug, Clone, PartialEq)]
pub struct TermEntry {
    pub sources: Vec<String>,
    pub targets: Vec<String>,
    folded: Vec<Folded>,
}

impl TermEntry {
    /// Every form without spaces around it, at least one on each side.
    pub fn new(sources: Vec<String>, targets: Vec<String>) -> Result<Self, Error> {
        let bad = |f: &String| f.is_empty() || f.trim() != f;
        if sources.is_empty() || targets.is_empty() || sources.iter().chain(&targets).any(bad) {
            return Err(Error::Format(
                "a term needs at least one form on each side, and no form may be empty".into(),
            ));
        }
        let folded = targets.iter().map(|t| Folded::new(t)).collect();
        Ok(Self {
            sources,
            targets,
            folded,
        })
    }

    /// How many times one of the target forms stands in the text; of forms that begin at the same place the longest counts.
    fn places(&self, text: &Folded, finished: bool) -> usize {
        let (mut count, mut from) = (0, 0);
        loop {
            let first = self
                .folded
                .iter()
                .filter_map(|form| text.find(form, from, finished).map(|at| (at, at + form.len())))
                .min_by_key(|&(at, end)| (at, std::cmp::Reverse(end)));
            let Some((_, end)) = first else {
                return count;
            };
            count += 1;
            from = end;
        }
    }
}

/// Terms that are inflected (a control desk, a shift supervisor). The model sees the sentence as it is; the search only
/// prefers translations with one of the wanted forms. File: one term per line, "source forms TAB target forms", the forms
/// separated by "|"; "#" starts a comment. Source forms are found as whole words, the longest first.
#[derive(Debug, Clone, Default)]
pub struct Terms {
    entries: Vec<TermEntry>,
    /// source form in capitals → its entry (of a form given twice the later one)
    forms: HashMap<Vec<char>, usize>,
    /// lengths of the source forms, the longest first
    lengths: Vec<usize>,
}

impl Terms {
    pub fn new(entries: Vec<TermEntry>) -> Self {
        let mut forms = HashMap::new();
        for (i, entry) in entries.iter().enumerate() {
            for source in &entry.sources {
                forms.insert(Folded::new(source).upper, i);
            }
        }
        let mut lengths: Vec<usize> = forms.keys().map(Vec::len).collect();
        lengths.sort_by_key(|&l| std::cmp::Reverse(l));
        lengths.dedup();
        Self {
            entries,
            forms,
            lengths,
        }
    }

    pub fn load(path: &Path) -> Result<Self, Error> {
        Self::parse(&read_text(path)?)
    }

    pub fn parse(text: &str) -> Result<Self, Error> {
        let forms = |side: &str| -> Vec<String> {
            side.split('|')
                .map(str::trim)
                .filter(|f| !f.is_empty())
                .map(str::to_string)
                .collect()
        };
        let mut entries = Vec::new();
        for (number, line) in content_lines(text) {
            let mut sides = line.split('\t');
            let sources = forms(sides.next().unwrap_or(""));
            let targets = forms(sides.next().unwrap_or(""));
            entries.push(
                TermEntry::new(sources, targets).map_err(|_| {
                    Error::Format(format!("line {number}: a term is \"source|forms TAB target|forms\""))
                })?,
            );
        }
        Ok(Self::new(entries))
    }

    pub fn entries(&self) -> &[TermEntry] {
        &self.entries
    }

    /// The terms of a sentence, left to right, one for each place where a form stands; places do not overlap.
    pub fn find(&self, sentence: &str) -> Vec<&TermEntry> {
        let text = Folded::new(sentence);
        let mut found = Vec::new();
        let mut i = 0;
        while i < text.len() {
            let here = self.lengths.iter().find_map(|&length| {
                let end = i + length;
                if end > text.len() || !text.is_whole(i, end, true) {
                    return None;
                }
                self.forms.get(&text.upper[i..end]).map(|&entry| (entry, length))
            });
            match here {
                Some((entry, length)) => {
                    found.push(&self.entries[entry]);
                    i += length;
                }
                None => i += 1,
            }
        }
        found
    }
}

/// Which of the terms a text contains, together with those met before (a bit per term); each place in the text serves one
/// term only: the same term wanted twice must stand there twice.
pub(crate) fn met(text: &Folded, terms: &[&TermEntry], before: u32, finished: bool) -> u32 {
    let mut met = before;
    for (t, term) in terms.iter().enumerate() {
        if met & (1 << t) != 0 {
            continue;
        }
        let taken = terms[..t].iter().filter(|other| std::ptr::eq(**other, *term)).count();
        if term.places(text, finished) > taken {
            met |= 1 << t;
        }
    }
    met
}

/// Words a translation should do without (a list of the caller; IRIS has none of its own – in a film such a word can be
/// right). File: one word per line, "word" for this very form or "beginning*" for every word that begins so; "#" starts a
/// comment.
#[derive(Debug, Clone, Default)]
pub struct AvoidedWords {
    words: HashSet<Vec<char>>,
    beginnings: HashSet<Vec<char>>,
    /// lengths of the beginnings
    lengths: Vec<usize>,
}

impl AvoidedWords {
    pub fn new<S: AsRef<str>>(words: &[S]) -> Result<Self, Error> {
        let mut result = Self::default();
        for written in words {
            let written = written.as_ref();
            let (word, set) = match written.strip_suffix('*') {
                Some(beginning) => (beginning, &mut result.beginnings),
                None => (written, &mut result.words),
            };
            let folded = Folded::new(word);
            if word.is_empty() || folded.word.contains(&false) {
                return Err(Error::Format(format!(
                    "\"{written}\" is not one word (letters and digits, at its end maybe *)"
                )));
            }
            set.insert(folded.upper);
        }
        result.lengths = result.beginnings.iter().map(Vec::len).collect();
        result.lengths.sort_unstable();
        result.lengths.dedup();
        Ok(result)
    }

    pub fn load(path: &Path) -> Result<Self, Error> {
        Self::parse(&read_text(path)?)
    }

    pub fn parse(text: &str) -> Result<Self, Error> {
        let words: Vec<&str> = content_lines(text).map(|(_, line)| line.trim()).collect();
        Self::new(&words)
    }

    pub fn len(&self) -> usize {
        self.words.len() + self.beginnings.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether one of the words stands in a text.
    pub fn stand_in(&self, text: &str) -> bool {
        self.stand_from(&Folded::new(text), 0, true)
    }

    /// The same for the words that end after the place `from`. The last word of an unfinished text may still grow into
    /// another one, so it counts only when it already has a beginning that no word may have.
    pub(crate) fn stand_from(&self, text: &Folded, from: usize, finished: bool) -> bool {
        // back to the start of the word that `from` lies in
        let mut i = from.min(text.len());
        while i > 0 && text.word[i - 1] {
            i -= 1;
        }
        while i < text.len() {
            if !text.word[i] {
                i += 1;
                continue;
            }
            let end = text.word[i..].iter().position(|w| !w).map_or(text.len(), |n| i + n);
            let word = &text.upper[i..end];
            if (finished || end < text.len()) && self.words.contains(word) {
                return true;
            }
            let begins = |&length: &usize| length <= word.len() && self.beginnings.contains(&word[..length]);
            if self.lengths.iter().any(begins) {
                return true;
            }
            i = end;
        }
        false
    }
}

/// A text file; a byte order mark is left out and bytes that are not UTF-8 are replaced, as in .NET.
pub(crate) fn read_text(path: &Path) -> Result<String, Error> {
    let bytes = std::fs::read(path)?;
    let text = String::from_utf8_lossy(bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(&bytes));
    Ok(text.into_owned())
}

/// Lines with their numbers (from 1), without empty ones and comments; a line ends with \n, \r\n or \r.
pub(crate) fn content_lines(text: &str) -> impl Iterator<Item = (usize, &str)> {
    let mut rest = text;
    let mut number = 0;
    std::iter::from_fn(move || loop {
        if rest.is_empty() {
            return None;
        }
        let end = rest.find(['\n', '\r']).unwrap_or(rest.len());
        let line = &rest[..end];
        rest = &rest[end..];
        rest = rest
            .strip_prefix("\r\n")
            .or_else(|| rest.strip_prefix(['\n', '\r']))
            .unwrap_or(rest);
        number += 1;
        if !line.trim().is_empty() && !line.trim_start().starts_with('#') {
            return Some((number, line));
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn term(sources: &[&str], targets: &[&str]) -> TermEntry {
        let owned = |forms: &[&str]| forms.iter().map(|f| f.to_string()).collect();
        TermEntry::new(owned(sources), owned(targets)).expect("term")
    }

    fn contains_all(text: &str, terms: &[&TermEntry]) -> bool {
        met(&Folded::new(text), terms, 0, true) == (1 << terms.len()) - 1
    }

    #[test]
    fn terms_are_read_and_found_in_every_form() {
        let terms = Terms::parse("# comment\r\n\r\nпульт|пульта | пультом\tpult|pultu|pultem\r\nруководитель смены|руководителя смены\tvedoucí směny|vedoucího směny\rсмены\tsměny\n").expect("terms");
        assert_eq!(terms.entries().len(), 3);
        assert_eq!(terms.entries()[0].targets, ["pult", "pultu", "pultem"]);
        let found = |s: &str| terms.find(s).iter().map(|t| t.targets[0].clone()).collect::<Vec<_>>();
        assert_eq!(
            found("Пультом (руководителя смены) управляют с пульта."),
            ["pult", "vedoucí směny", "pult"],
            "every form, capital letters, the longest term, the same term twice"
        );
        assert!(
            found("Пультовая, импульт и пульты.").is_empty(),
            "only whole words, only the given forms"
        );
        for wrong in ["пульт", "пульт\t", "\tpult", "пульт\t|"] {
            let e = Terms::parse(&format!("a\tb\n{wrong}\n")).expect_err(wrong);
            assert!(e.to_string().starts_with("line 2:"), "{e}");
        }
    }

    #[test]
    fn a_translation_has_its_terms_as_whole_words() {
        let desk = &term(&["пульт"], &["pult", "pultu"]);
        let supervisor = &term(&["x"], &["vedoucí směny"]);
        assert!(contains_all("Sedí u pultu.", &[desk]) && contains_all("Pult", &[desk]));
        assert!(!contains_all("Sedí u pultíku.", &[desk]), "not a part of another word");
        assert!(!contains_all("Sedí u pultu.", &[desk, desk]) && contains_all("Od pultu k pultu.", &[desk, desk]));
        assert!(
            contains_all("U pultu je vedoucí směny.", &[supervisor, desk]),
            "several words, any order"
        );
        assert_eq!(
            met(&Folded::new("Sedí u pultu"), &[desk], 0, false),
            0,
            "the last word may still grow"
        );
    }

    #[test]
    fn words_to_avoid_are_whole_words_or_beginnings() {
        let words = AvoidedWords::parse("\u{feff}# comment\r\nčert\r\n hlup*\r\n\r\n".trim_start_matches('\u{feff}'))
            .expect("words");
        assert_eq!(words.len(), 2);
        assert!(words.stand_in("Čert!") && words.stand_in("To je hlúpe a hlupák.") && words.stand_in("Hlup"));
        assert!(
            !words.stand_in("Čertica je pohlupáčená, nehlupák."),
            "not inside other words"
        );
        let unfinished = |s: &str| words.stand_from(&Folded::new(s), 0, false);
        assert!(!unfinished("Ten čert") && unfinished("Ten čert ") && unfinished("Ten hlup"));
        for bad in ["dve slová", "*", "", "a-b"] {
            assert!(AvoidedWords::new(&[bad]).is_err(), "{bad}");
        }
        // from any place on: the word the place lies in counts, the words before it do not
        let text = Folded::new("čert a hlupák");
        assert!(words.stand_from(&text, 2, true) && words.stand_from(&text, 10, true));
        assert!(!words.stand_from(&Folded::new("čert a on"), 6, true));
    }
}
