//! What the owner has decided about translations: the memory of corrected sentences (`TranslationMemory.cs`) and the
//! glossary of names (`Glossary.cs`, `Placeholders.cs`). The core only reads their files; the C# part of IRIS writes them.

use std::collections::HashMap;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};
use std::time::SystemTime;

use crate::error::Error;
use crate::json::{self, Value};

use super::nfc::nfc;
use super::sentences::{digit, is_word_character};
use super::words::{content_lines, read_text};

/// Sentences whose translation the owner corrected: a file of JSON lines, `{"source":…,"target":…}` or
/// `{"source":…,"forget":true}`, the later line counts. Sentences are matched exactly, after joining runs of whitespace and
/// Unicode normalization. A change another program made to the file is read before the next lookup; damaged lines (a
/// program that crashed) are skipped.
pub struct TranslationMemory {
    path: PathBuf,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    /// length and time of the file as last read; nothing when there was none
    stamp: Option<(u64, SystemTime)>,
    entries: HashMap<String, String>,
}

impl TranslationMemory {
    /// Opens the memory in a file; a file that does not exist yet is an empty memory.
    pub fn open(path: &Path) -> Result<Self, Error> {
        let memory = Self {
            path: path.to_path_buf(),
            state: Mutex::default(),
        };
        memory.get("")?;
        Ok(memory)
    }

    /// The remembered translation of a sentence.
    pub fn get(&self, sentence: &str) -> Result<Option<String>, Error> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let stamp = match std::fs::metadata(&self.path) {
            Ok(info) => Some((info.len(), info.modified()?)),
            Err(e) if e.kind() == ErrorKind::NotFound => None,
            Err(e) => return Err(e.into()),
        };
        if stamp != state.stamp {
            let entries = if stamp.is_some() {
                parse_memory(&read_text(&self.path)?)
            } else {
                HashMap::new()
            };
            *state = State { stamp, entries };
        }
        Ok(state.entries.get(&key(sentence)).cloned())
    }
}

fn parse_memory(text: &str) -> HashMap<String, String> {
    let mut entries = HashMap::new();
    for line in text.lines() {
        let Ok(line) = json::parse(line.as_bytes()) else {
            continue;
        };
        let Some(source) = line["source"].as_str() else {
            continue;
        };
        if line["forget"] == Value::Bool(true) {
            entries.remove(&key(source));
        } else if let Some(target) = line["target"].as_str() {
            entries.insert(key(source), target.to_string());
        }
    }
    entries
}

/// The key of a sentence: trimmed, runs of whitespace as one space, Unicode NFC.
fn key(sentence: &str) -> String {
    nfc(sentence).split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Names and titles the model must not translate on its own: kept as they are written, or always translated the same way.
/// File: one term per line, "source TAB target" (no target = keep as written), "#" starts a comment. Terms are found as
/// whole words, with exact letters, the longest first.
#[derive(Debug, Clone, Default)]
pub struct Glossary {
    /// term → what stands in the translation
    entries: HashMap<Vec<char>, String>,
    /// lengths of the terms, the longest first
    lengths: Vec<usize>,
}

impl Glossary {
    pub fn load(path: &Path) -> Result<Self, Error> {
        Self::parse(&read_text(path)?)
    }

    pub fn parse(text: &str) -> Result<Self, Error> {
        let mut entries = HashMap::new();
        for (number, line) in content_lines(text) {
            let mut parts = line.split('\t');
            let source = parts.next().unwrap_or("").trim();
            let target = parts.next().unwrap_or("").trim();
            if source.is_empty() {
                return Err(Error::Format(format!("line {number}: a glossary term must have text")));
            }
            let output = if target.is_empty() { source } else { target };
            entries.insert(source.chars().collect::<Vec<char>>(), output.to_string());
        }
        let mut lengths: Vec<usize> = entries.keys().map(Vec::len).collect();
        lengths.sort_by_key(|&l| std::cmp::Reverse(l));
        lengths.dedup();
        Ok(Self { entries, lengths })
    }

    /// The sentence with its terms hidden behind numbers, which the model copies as they are; nothing when it has no terms.
    pub(crate) fn hide(&self, sentence: &str) -> Option<Hidden> {
        let text: Vec<char> = sentence.chars().collect();
        let found = self.find(&text);
        if found.is_empty() {
            return None;
        }
        let is_free = |first: &u32| (*first..).take(found.len()).all(|n| !sentence.contains(&n.to_string()));
        let Some(first) = [7301, 8401, 9501, 6201, 5101].into_iter().find(is_free) else {
            return Some(Hidden::default());
        };
        let mut hidden = Hidden::default();
        let mut at = 0;
        for ((start, length, output), number) in found.into_iter().zip(first..) {
            hidden.text.extend(&text[at..start]);
            hidden.text.push_str(&number.to_string());
            hidden.marks.push((number.to_string(), output.to_string()));
            at = start + length;
        }
        hidden.text.extend(&text[at..]);
        Some(hidden)
    }

    /// Terms of a text, left to right, not overlapping: start, length, output.
    fn find(&self, text: &[char]) -> Vec<(usize, usize, &str)> {
        let is_word = |i: usize| text.get(i).is_some_and(|&c| is_word_character(c));
        let mut found = Vec::new();
        let mut i = 0;
        while i < text.len() {
            let here = self.lengths.iter().find_map(|&length| {
                let end = i + length;
                if end > text.len() || (i > 0 && is_word(i - 1)) || is_word(end) {
                    return None;
                }
                self.entries
                    .get(&text[i..end])
                    .map(|output| (i, length, output.as_str()))
            });
            i += here.map_or(1, |(_, length, _)| length);
            found.extend(here);
        }
        found
    }
}

/// A sentence with hidden terms. Without marks when no numbers were free for them.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct Hidden {
    pub text: String,
    /// number → what stands in the translation
    pub marks: Vec<(String, String)>,
}

impl Hidden {
    /// The translation with the terms in their wanted form; nothing when a number is missing in it or there twice.
    pub fn restore(&self, translation: &str) -> Option<String> {
        let mut text = translation.to_string();
        for (mark, output) in &self.marks {
            let mut places = places(&text, mark);
            let (Some(at), None) = (places.next(), places.next()) else {
                return None;
            };
            drop(places);
            text.replace_range(at..at + mark.len(), output);
        }
        Some(text)
    }
}

/// Where a number stands on its own (not inside a longer number), in bytes.
fn places<'a>(text: &'a str, number: &'a str) -> impl Iterator<Item = usize> + 'a {
    (0..text.len()).filter(move |&i| {
        text.is_char_boundary(i)
            && text[i..].starts_with(number)
            && !text[..i].chars().next_back().is_some_and(digit)
            && !text[i + number.len()..].chars().next().is_some_and(digit)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_follows_its_file() {
        let path = std::env::temp_dir().join(format!("iris-core-memory-{}.jsonl", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let memory = TranslationMemory::open(&path).expect("no file is an empty memory");
        assert_eq!(memory.get("The premiere is tonight.").expect("get"), None);
        let lines = [
            r#"{"source":"The premiere is tonight.","target":"Premiéra je dnes večer.","updated":"2026-12-30T10:00:00+00:00"}"#,
            r#"{"source":"Harbor  Lights returns.","target":"Harbor Lights sa vracia."}"#,
            r#"{"source": "cut off"#,
            r#"{"source":"The premiere is tonight.","target":"Premiéra bude dnes večer."}"#,
            r#"{"source":"Cafe\u0301","target":"Kaviareň"}"#,
        ];
        std::fs::write(&path, lines.join("\n")).expect("write");
        let get = |s: &str| memory.get(s).expect("get");
        assert_eq!(
            get("  The premiere is\t  tonight. ").as_deref(),
            Some("Premiéra bude dnes večer.")
        );
        assert_eq!(
            get("Harbor Lights returns.").as_deref(),
            Some("Harbor Lights sa vracia.")
        );
        assert_eq!(get("Café").as_deref(), Some("Kaviareň"), "Unicode normalization");
        assert_eq!(get("cut off"), None);
        let forget = r#"{"source":"Harbor Lights returns.","forget":true}"#;
        std::fs::write(&path, [lines.join("\n").as_str(), forget, ""].join("\n")).expect("write");
        assert_eq!(get("Harbor Lights returns."), None, "another program made it forget");
        std::fs::remove_file(&path).expect("remove");
        assert_eq!(get("Café"), None, "the file is gone");
    }

    #[test]
    fn glossary_hides_whole_terms_longest_first() {
        let text =
            "# a comment\n\nHarbor Lights\nHarbor\t\nThe Night Desk\tThe Night Desk\r\nGlass Orchard\t Sklenený sad \n";
        let glossary = Glossary::parse(text).expect("glossary");
        let find = |s: &str| {
            let text: Vec<char> = s.chars().collect();
            glossary
                .find(&text)
                .into_iter()
                .map(|(at, _, output)| (at, output.to_string()))
                .collect::<Vec<_>>()
        };
        let found =
            find("Harbor Lights and The Night Desk beat Harbor, not Harborview or harbor lights; Glass Orchard!");
        let outputs: Vec<&str> = found.iter().map(|(_, o)| o.as_str()).collect();
        assert_eq!(outputs, ["Harbor Lights", "The Night Desk", "Harbor", "Sklenený sad"]);
        assert!(Glossary::parse("\tx\n").is_err());

        let hidden = glossary
            .hide("Harbor Lights and Glass Orchard open in 7301 cinemas.")
            .expect("terms");
        assert_eq!(
            hidden.text, "8401 and 8402 open in 7301 cinemas.",
            "numbers that are not in the sentence"
        );
        assert_eq!(
            hidden.restore("8401 a 8402 sa premietajú v 7301 kinách.").as_deref(),
            Some("Harbor Lights a Sklenený sad sa premietajú v 7301 kinách.")
        );
        for lost in ["8401 a sad.", "8401, 8401 a 8402.", "84012 a 8402."] {
            assert_eq!(hidden.restore(lost), None, "{lost}");
        }
        assert_eq!(glossary.hide("No terms here."), None);
        assert_eq!(
            glossary.hide("Harbor 7301 8401 9501 6201 5101"),
            Some(Hidden::default()),
            "no number is free"
        );
    }
}
