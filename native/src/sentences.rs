//! Splits text into sentences – the model translates sentence by sentence – with what is between them (spaces, line ends),
//! so that the translation keeps the layout. A sentence ends with . ! ? or … (and closing quotes or brackets) before a
//! space and a capital letter, a digit or an opening quote; not after an abbreviation (Mr., Dr., napr., ул., т.е. …) nor
//! an initial ("J. K."). Every line end ends a sentence. The same as `Segmenter.cs`; characters are judged as in .NET
//! (UTF-16 units), so the split is the same even with rare characters.

use std::collections::HashSet;
use std::sync::OnceLock;

use super::characters::{DIGITS, LETTERS};

/// A segment of text: a sentence to translate, or what is between sentences (spaces, line ends) and stays.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    pub text: String,
    pub sentence: bool,
}

/// Abbreviations after which a capital letter does not start a new sentence ("Mr. Hale", "napr. Film", "ул. Ленина").
const ABBREVIATIONS: &[&str] = &[
    // English
    "mr",
    "mrs",
    "ms",
    "dr",
    "prof",
    "st",
    "jr",
    "sr",
    "vs",
    "e.g",
    "i.e",
    "u.s",
    "u.k",
    "u.n",
    "inc",
    "ltd",
    "corp",
    "dept",
    "gen",
    "gov",
    "sen",
    "rep",
    "sgt",
    "capt",
    "lt",
    "col",
    "mt",
    "a.m",
    "p.m",
    // Czech and Slovak
    "např",
    "napr",
    "tzv",
    "resp",
    "tj",
    "t.j",
    "mj",
    "pozn",
    "příp",
    "prip",
    "ing",
    "mgr",
    "bc",
    "doc",
    "phdr",
    "mudr",
    "judr",
    "rndr",
    "sv",
    "ul",
    "nám",
    // Russian: titles and places before a name, "i.e.", "e.g."; not "им." (also "im"), "и др.", "и пр."
    "ул",
    "просп",
    "пр-т",
    "пер",
    "пл",
    "наб",
    "бул",
    "пос",
    "дер",
    "оз",
    "св",
    "гр",
    "г-н",
    "г-жа",
    "д-р",
    "проф",
    "акад",
    "доц",
    "тов",
    "ген",
    "полк",
    "адм",
    "т.е",
    "т.к",
    "т.н",
    "напр",
];

/// Abbreviations before a number ("No. 5", "č. 7", "янв. 12"); before a word they end the sentence.
const ABBREVIATIONS_BEFORE_NUMBER: &[&str] = &[
    "no", "nos", "vol", "fig", "est", "approx", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct",
    "nov", "dec", "p", "pp", "ch", "č", "čís", "str", "obr", "kap", "tab", "tel", "min", "max", // ruština
    "янв", "фев", "февр", "апр", "авг", "сен", "сент", "окт", "ноя", "нояб", "дек", "стр", "гл", "рис", "табл", "см",
    "ст", "п", "пп", "кв", "корп", "тел", "доб", "мин", "макс", "ок", "прим", "руб", "тыс",
];

/// "and so on", "and the like": before a capital letter they end the sentence, although short words with dots do not.
const ENDINGS: &[&str] = &["т.д", "т.п"];

const CLOSING: &[char] = &['"', '\'', '\u{201D}', '\u{2019}', '\u{BB}', ')', ']'];
const OPENING: &[char] = &['"', '\'', '\u{201C}', '\u{2018}', '\u{AB}', '(', '['];

/// Segments of the text; joined one after another they give exactly the original text.
pub fn split(text: &str) -> Vec<Segment> {
    let characters: Vec<char> = text.chars().collect();
    let mut bytes = Vec::with_capacity(characters.len() + 1);
    bytes.extend(text.char_indices().map(|(i, _)| i));
    bytes.push(text.len());
    let part = |from: usize, to: usize| text[bytes[from]..bytes[to]].to_string();

    let mut segments = Vec::new();
    let mut i = 0;
    while i < characters.len() {
        // between sentences: spaces
        let start = i;
        while i < characters.len() && space(characters[i]) {
            i += 1;
        }
        if i > start {
            segments.push(Segment {
                text: part(start, i),
                sentence: false,
            });
        }
        if i == characters.len() {
            break;
        }
        // a sentence: up to its end, the end of the line or the end of the text
        let end = sentence_end(&characters, i);
        segments.push(Segment {
            text: part(i, end),
            sentence: true,
        });
        i = end;
    }
    segments
}

/// Sentences of the text (without what is between them).
pub fn sentences(text: &str) -> Vec<String> {
    split(text).into_iter().filter(|u| u.sentence).map(|u| u.text).collect()
}

/// Puts translated sentences in the place of the sentences of the segments. A missing translation = the original sentence.
pub fn join_segments<S: AsRef<str>>(segments: &[Segment], translations: &[S]) -> String {
    let mut text = String::new();
    let mut translations = translations.iter();
    for segment in segments {
        let translation = if segment.sentence { translations.next() } else { None };
        text.push_str(translation.map_or(segment.text.as_str(), AsRef::as_ref));
    }
    text
}

/// Index right after the sentence that starts at `start` (without trailing spaces).
fn sentence_end(z: &[char], start: usize) -> usize {
    let mut i = start;
    while i < z.len() {
        let c = z[i];
        if c == '\n' || c == '\r' {
            return trim_end_at(z, start, i);
        }
        if terminates(c) {
            let mut stop = i + 1;
            while stop < z.len() && (terminates(z[stop]) || CLOSING.contains(&z[stop])) {
                stop += 1;
            }
            if stop == z.len() {
                return stop;
            }
            if space(z[stop]) {
                if let Some(next) = starts_sentence(z, stop) {
                    if !(c == '.' && abbreviation(z, start, i, next)) {
                        return stop;
                    }
                }
            }
            i = stop;
            continue;
        }
        i += 1;
    }
    trim_end_at(z, start, z.len())
}

fn terminates(c: char) -> bool {
    matches!(c, '.' | '!' | '?' | '\u{2026}')
}

fn trim_end_at(z: &[char], start: usize, mut end: usize) -> usize {
    while end > start && space(z[end - 1]) {
        end -= 1;
    }
    end
}

/// After the spaces comes a capital letter or something that is not a letter (digit, quote, bracket), or the end of the
/// text or line. Returns the character that comes ('\0' at the end), or nothing when no sentence starts.
fn starts_sentence(z: &[char], mut i: usize) -> Option<char> {
    while i < z.len() && space(z[i]) {
        if z[i] == '\n' || z[i] == '\r' {
            return Some('\0');
        }
        i += 1;
    }
    let Some(&next) = z.get(i) else {
        return Some('\0');
    };
    (upper(next) || (!letter(next) && !matches!(next, ',' | ';' | ':'))).then_some(next)
}

/// The word before the dot at `dot_at` is an abbreviation or an initial ("J. K.").
fn abbreviation(z: &[char], start: usize, dot_at: usize, next: char) -> bool {
    let mut w = dot_at;
    while w > start && !space(z[w - 1]) && !OPENING.contains(&z[w - 1]) {
        w -= 1;
    }
    let word = &z[w..dot_at];
    let uppercase: String = word.iter().map(|&c| to_upper(c)).collect();
    if upper_set(&ENDINGS_UPPER, ENDINGS).contains(&uppercase) {
        return false;
    }
    let utf16_length: usize = word.iter().map(|c| c.len_utf16()).sum();
    (utf16_length == 1 && letter(word[0]))
        || upper_set(&ABBREVIATIONS_UPPER, ABBREVIATIONS).contains(&uppercase)
        || (upper_set(&BEFORE_NUMBER_UPPER, ABBREVIATIONS_BEFORE_NUMBER).contains(&uppercase) && digit(next))
        || (utf16_length <= 4 && word.contains(&'.') && word.iter().filter(|&&c| letter(c)).count() <= 3)
}

static ABBREVIATIONS_UPPER: OnceLock<HashSet<String>> = OnceLock::new();
static BEFORE_NUMBER_UPPER: OnceLock<HashSet<String>> = OnceLock::new();
static ENDINGS_UPPER: OnceLock<HashSet<String>> = OnceLock::new();

/// A list as a set in capitals (comparison without case as `OrdinalIgnoreCase`).
fn upper_set<'a>(cell: &'a OnceLock<HashSet<String>>, list: &[&str]) -> &'a HashSet<String> {
    cell.get_or_init(|| list.iter().map(|s| s.chars().map(to_upper).collect()).collect())
}

/// Capital letter as with `OrdinalIgnoreCase` of .NET: a simple mapping of one character to one; "ı" and "ſ" stay (in .NET
/// they do not equal "i" and "s"), and so do characters whose capital form has several characters.
pub(crate) fn to_upper(c: char) -> char {
    if c == '\u{131}' || c == '\u{17F}' {
        return c;
    }
    let mut upper = c.to_uppercase();
    match (upper.next(), upper.next()) {
        (Some(v), None) => v,
        _ => c,
    }
}

// Classes of characters as `char` in .NET (a UTF-16 unit): a character outside the BMP is two surrogates, which are
// neither a space nor a letter nor a digit.

/// `char.IsWhiteSpace` – the Unicode property White_Space (all such characters are in the BMP).
fn space(c: char) -> bool {
    c.is_whitespace()
}

/// `char.IsUpper` – category Lu: a letter with the property Uppercase (Other_Uppercase are not letters). Through the table
/// of letters of .NET, so that a newer Unicode in Rust does not add characters .NET 10 does not know yet.
fn upper(c: char) -> bool {
    letter(c) && c.is_uppercase()
}

/// `char.IsLetter` – categories Lu, Ll, Lt, Lm, Lo.
fn letter(c: char) -> bool {
    in_table(LETTERS, c)
}

/// `char.IsDigit` – category Nd.
pub(crate) fn digit(c: char) -> bool {
    in_table(DIGITS, c)
}

/// `Words.IsWordCharacter` of the C# code: a letter, a digit (`char.IsLetterOrDigit`) or an underscore.
pub(crate) fn is_word_character(c: char) -> bool {
    c == '_' || letter(c) || digit(c)
}

fn in_table(table: &[(u16, u16)], c: char) -> bool {
    let Ok(c) = u16::try_from(u32::from(c)) else {
        return false;
    };
    table
        .binary_search_by(|&(from, to)| {
            if to < c {
                std::cmp::Ordering::Less
            } else if from > c {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

#[cfg(test)]
pub(super) mod for_tests {
    //! Classes of characters for the comparison with .NET.
    pub fn space(c: char) -> bool {
        super::space(c)
    }
    pub fn upper(c: char) -> bool {
        super::upper(c)
    }
    pub fn letter(c: char) -> bool {
        super::letter(c)
    }
    pub fn digit(c: char) -> bool {
        super::digit(c)
    }
    pub fn equal_ignoring_case(a: &str, b: &str) -> bool {
        a.chars().count() == b.chars().count()
            && a.chars()
                .zip(b.chars())
                .all(|(x, y)| super::to_upper(x) == super::to_upper(y))
    }
}
