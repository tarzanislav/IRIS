//! Texts for the lines the reader learns from, the same as `LineTexts.cs` makes from the same seed: real sentences when there
//! are some, made-up words that look like Slovak, Czech and English ones (so it learns letters, not a vocabulary), and
//! numbers, dates, prices and signs. Everything is generated.

use std::fmt::Write;
use std::path::Path;

use super::random::Random;

/// What the lines are drawn for: the height of the picture the reader takes, the columns of it that make one frame, and
/// the characters it knows (class k + 1 is the k-th of them, class 0 is the blank of CTC).
#[derive(Clone, Debug)]
pub struct Reader {
    pub height: usize,
    pub stride: usize,
    charset: Vec<char>,
    /// class of a character, 0 = not in the charset
    classes: Vec<u16>,
}

/// The characters of the IRIS OCR (`OcrShape.DefaultCharset`).
pub const CHARSET: &str = concat!(
    "abcdefghijklmnopqrstuvwxyz",
    "áäčďéěíĺľňóôöŕřšťúůüýž",
    "ëß",
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "ÁÄČĎÉĚÍĹĽŇÓÔÖŔŘŠŤÚŮÜÝŽ",
    "Ë",
    "0123456789",
    " .,;:!?-–—'\"„“”‚‘’()[]/\\%&*+=<>@#$€£§°…·•_|~^"
);

impl Default for Reader {
    fn default() -> Self {
        Self::new(32, 4, CHARSET)
    }
}

impl Reader {
    pub fn new(height: usize, stride: usize, charset: &str) -> Self {
        let charset: Vec<char> = charset.chars().collect();
        let mut classes = vec![0; charset.iter().max().map_or(0, |&c| c as usize + 1)];
        for (i, &c) in charset.iter().enumerate().rev() {
            classes[c as usize] = i as u16 + 1;
        }
        Self {
            height,
            stride,
            charset,
            classes,
        }
    }

    pub fn charset(&self) -> &[char] {
        &self.charset
    }

    /// The class of a character, when it is in the charset.
    pub fn class(&self, c: char) -> Option<u16> {
        self.classes.get(c as usize).copied().filter(|&class| class > 0)
    }

    /// The text with characters of the charset and single spaces only: special spaces, dashes and quotes are written the
    /// usual way, other characters left out.
    pub fn clean(&self, text: impl IntoIterator<Item = char>) -> Vec<char> {
        let mut clean = Vec::new();
        for raw in text {
            let c = match raw {
                '\u{a0}' | '\u{2009}' | '\u{202f}' | '\t' => ' ',
                '−' | '\u{2010}' | '\u{2011}' => '-',
                '«' => '„',
                '»' => '“',
                '″' => '"',
                '′' => '\'',
                c => c,
            };
            if self.class(c).is_some() && (c != ' ' || clean.last().is_some_and(|&last| last != ' ')) {
                clean.push(c);
            }
        }
        if clean.last() == Some(&' ') {
            clean.pop();
        }
        clean
    }
}

/// Languages of the made-up texts.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Language {
    Slovak,
    Czech,
    English,
}

/// Slovak comes twice as often.
const LANGUAGES: [Language; 4] = [Language::Slovak, Language::Slovak, Language::Czech, Language::English];

struct Speech {
    /// letters, each as many times as it is common
    letters: Vec<char>,
    words: Vec<&'static str>,
}

/// Real sentences by language, already with characters of the reader only.
#[derive(Default)]
pub struct Sentences([Vec<Vec<char>>; 3]);

impl Sentences {
    pub fn add<'a>(&mut self, reader: &Reader, language: Language, sentences: impl IntoIterator<Item = &'a str>) {
        let clean = sentences.into_iter().map(|s| reader.clean(s.chars()));
        self.0[language as usize].extend(clean.filter(|s| !s.is_empty()));
    }

    /// Sentences of the files `sk.txt`, `cs.txt` and `en.txt` in a folder, one on a line; a missing file is no error.
    pub fn read(reader: &Reader, folder: &Path) -> std::io::Result<Self> {
        let mut all = Self::default();
        for (language, file) in [
            (Language::Slovak, "sk.txt"),
            (Language::Czech, "cs.txt"),
            (Language::English, "en.txt"),
        ] {
            let path = folder.join(file);
            if path.is_file() {
                let bytes = std::fs::read(path)?;
                let text = String::from_utf8_lossy(&bytes);
                all.add(
                    reader,
                    language,
                    text.trim_start_matches('\u{feff}').split(['\n', '\r']).map(str::trim),
                );
            }
        }
        Ok(all)
    }
}

const ABBREVIATIONS: [&str; 25] = [
    "s. r. o.", "a. s.", "napr.", "atď.", "tzn.", "č.", "str.", "obr.", "tab.", "kap.", "e.g.", "i.e.", "etc.", "Dr.",
    "Ing.", "Mgr.", "PhDr.", "doc.", "prof.", "tj.", "resp.", "cca", "min.", "max.", "kol.",
];

fn is_vowel(c: char) -> bool {
    "aáäeéěiíoóôuúůyý".contains(c)
}

/// The capital letter where there is one letter for it (ß stays).
fn capital(c: char) -> char {
    let mut upper = c.to_uppercase();
    match (upper.next(), upper.next()) {
        (Some(one), None) => one,
        _ => c,
    }
}

/// Makes texts of lines; what comes depends on the seed alone.
pub struct LineTexts<'a> {
    reader: &'a Reader,
    sentences: &'a Sentences,
    r: Random,
}

impl<'a> LineTexts<'a> {
    pub fn new(reader: &'a Reader, sentences: &'a Sentences, seed: i32) -> Self {
        let r = Random::new(seed);
        Self { reader, sentences, r }
    }

    /// The next text, at most `longest` characters: a longer one is cut at words, as a line of a page holds a part of it.
    pub fn next_line(&mut self, longest: usize) -> Vec<char> {
        let language = *self.r.pick(&LANGUAGES);
        let roll = self.r.unit();
        let real = &self.sentences.0[language as usize];
        let mut text = if roll < 0.45 && !real.is_empty() {
            self.r.pick(real).clone()
        } else {
            let mut text = String::new();
            if roll < 0.8 {
                self.sentence(language, &mut text);
            } else if roll < 0.93 {
                self.numbers(&mut text);
                if self.r.chance(0.5) {
                    text.push(' ');
                    self.sentence(language, &mut text);
                }
            } else {
                self.any_characters(&mut text);
            }
            text.chars().collect()
        };
        if self.r.chance(0.06) {
            text.iter_mut().for_each(|c| *c = capital(*c));
        }
        text = self.reader.clean(text);
        if text.len() > longest {
            self.cut(&mut text, longest);
        }
        if text.is_empty() {
            text.push('a');
        }
        text
    }

    fn cut(&mut self, text: &mut Vec<char>, longest: usize) {
        let start = self.r.below(text.len() - longest + 1);
        text.truncate(start + longest);
        text.drain(..start);
        let space = |text: &[char]| text.iter().position(|&c| c == ' ');
        if start > 0 {
            if let Some(first) = space(text) {
                text.drain(..=first);
            }
        }
        if text.len() > longest / 2 && space(&text[longest / 2..]).is_some() {
            text.truncate(text.iter().rposition(|&c| c == ' ').unwrap_or(text.len()));
        }
        while text.last() == Some(&' ') {
            text.pop();
        }
        let blank = text.iter().take_while(|&&c| c == ' ').count();
        text.drain(..blank);
    }

    fn word(&mut self, speech: &Speech, text: &mut String) {
        let length = (self.gauss(6.0, 2.5) as i32).max(1);
        let mut vowel = self.r.chance(0.4);
        for _ in 0..length {
            let mut letter = speech.letters[0];
            for _ in 0..20 {
                letter = *self.r.pick(&speech.letters);
                if is_vowel(letter) == vowel || self.r.chance(0.25) {
                    break;
                }
            }
            text.push(letter);
            vowel ^= self.r.chance(0.8);
        }
    }

    fn sentence(&mut self, language: Language, text: &mut String) {
        let speech = speech(language);
        let count = self.r.between(3, 13);
        let mut sentence = String::new();
        for i in 0..count {
            if i > 0 {
                sentence.push(' ');
            }
            if self.r.chance(0.3) {
                sentence.push_str(self.r.pick(&speech.words));
            } else {
                self.word(speech, &mut sentence);
            }
            if self.r.chance(0.08) {
                sentence.push(*self.r.pick(&[',', ',', ';', ':']));
            }
        }
        let quotes = self.r.chance(0.15).then(|| *self.r.pick(&["„“", "\"\"", "()", "‚‘"]));
        let mut quotes = quotes.unwrap_or_default().chars();
        text.extend(quotes.next());
        let mut letters = sentence.chars();
        text.extend(letters.next().map(capital));
        text.push_str(letters.as_str());
        text.extend(quotes.next());
        text.push_str(self.r.pick(&[".", ".", ".", "?", "!", ":", "…", ""]));
    }

    fn numbers(&mut self, text: &mut String) {
        let r = &mut self.r;
        let mut n = |start, end| r.between(start, end);
        // writing into a string cannot fail
        let _ = match n(0, 9) {
            0 => write!(text, "{}. {}. {}", n(1, 32), n(1, 13), n(1900, 2100)),
            1 => {
                let number = n(0, 100_000);
                let unit = [" €", " Kč", " %", " km", " kg", " m²", "", " °C"][n(0, 8) as usize];
                match number / 1000 {
                    0 => write!(text, "{number}{unit}"),
                    thousands => write!(text, "{thousands} {:03}{unit}", number % 1000),
                }
            }
            2 => {
                let value = r.unit() * 1000.0;
                let digits = r.between(1, 4) as usize;
                let number = format!("{value:.digits$}");
                let point = if r.chance(0.5) { "," } else { "." };
                write!(text, "{}", number.replace('.', point))
            }
            3 => {
                let (paragraph, part) = (n(1, 601), n(1, 10));
                write!(
                    text,
                    "§ {paragraph} ods. {part} písm. {})",
                    ["a", "b", "c", "d", "e", "f"][n(0, 6) as usize]
                )
            }
            4 => write!(text, "{:02}:{:02}", n(1, 24), n(0, 60)),
            5 => write!(text, "+421 {} {} {}", n(900, 1000), n(100, 1000), n(100, 1000)),
            6 => write!(
                text,
                "ISBN 978-{}-{}-{}-{}",
                n(80, 100),
                n(100, 1000),
                n(1000, 10_000),
                n(0, 10)
            ),
            7 => {
                let (a, b, c) = (n(1, 21), n(1, 21), n(1, 21));
                write!(text, "{a}.{b}.{c} {}", r.pick(&ABBREVIATIONS))
            }
            _ => {
                let (a, b) = (n(1, 1000), n(1, 100));
                let abbreviation = r.pick(&ABBREVIATIONS);
                write!(text, "({a}) [{b}] {abbreviation} {}", r.between(1, 501))
            }
        };
    }

    fn any_characters(&mut self, text: &mut String) {
        let length = self.r.between(4, 31);
        for _ in 0..length {
            text.push(*self.r.pick(&self.reader.charset));
        }
        if text.trim().is_empty() {
            text.push('x');
        }
    }

    fn gauss(&mut self, mean: f64, sigma: f64) -> f64 {
        let radius = (-2.0 * (1.0 - self.r.unit()).ln()).sqrt();
        mean + sigma * radius * (2.0 * std::f64::consts::PI * self.r.unit()).cos()
    }
}

fn speech(language: Language) -> &'static Speech {
    static ALL: std::sync::LazyLock<[Speech; 3]> = std::sync::LazyLock::new(|| {
        [
            (
                "aaaaaaaaoooooooeeeeeeeiiiiinnnnnvvvvssssrrrrtttlllkkkddpppmmmuuucczzyjjbbháíéúýôäčďľňšťžĺŕ",
                "a v na je sa že to s z do o pre ako by po aj ale ich tak pri od už len keď alebo ktorý svoje",
            ),
            (
                "ooooooeeeeeeaaaaaanniiiitttvvssllrrkkdduupppmmcczzyjjbbhhěáíéúůýčďňřšťžó",
                "a v na je se že to s z do o pro jako by po i ale jejich tak při od už jen když nebo který své",
            ),
            (
                "eeeeeeeeettttttaaaaaooooooiiiiinnnnnssssshhhhrrrrdddlllcccuummwwffggyyppbbvkjxqz",
                "the of and to in is that for it as was with be by on not he this are or his from at which",
            ),
        ]
        .map(|(letters, words)| Speech {
            letters: letters.chars().collect(),
            words: words.split(' ').collect(),
        })
    });
    &ALL[language as usize]
}
