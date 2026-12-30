//! Lines of text drawn for the learning of the line reader: a text set in a font, then spoiled like a photo or a scan (bolder or
//! thinner ink, a slight turn, uneven light, grain, blur, few pixels, JPEG), cut out as the line finder cuts lines and
//! scaled to the height of the reader. The same recipe as `LineArtist.cs` and, from the same seeds, the same lines to the bit.
//!
//! - [`texts`] – what is written, [`random`] – the random numbers of .NET,
//! - [`font`] (cmap, metrics, glyf), [`kerning`](self), [`cff`](self) – font files, [`outline`] – shapes of glyphs,
//! - [`ink`] – outlines filled and set on paper, [`picture`] – what spoils the picture, [`noise`] – its grain,
//! - [`cut`] – the line cut out and scaled,
//! - [`lanes`] – eight values at once on every processor.
//!
//! How it is faster than one pixel after another: rows are computed eight at a time, so that running sums do not wait for each
//! other; steps that follow each other share one pass, so a picture hardly ever goes to memory in floats; where there is
//! only paper nothing is computed that is known; where fewer digits nearly always suffice, they are used and the rare unsure result
//! is computed again in full.

mod cff;
pub mod cut;
pub mod font;
pub mod ink;
mod kerning;
pub mod lanes;
pub mod noise;
pub mod outline;
pub mod picture;
pub mod random;
pub mod texts;

#[cfg(test)]
mod tests;

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI32, Ordering::Relaxed};
use std::sync::OnceLock;

use iris_core::kernels::KernelPath;
use iris_core::team;

use cut::{cut_out, Frame, Scale, ScaleDesk};
use font::FontFace;
use ink::{Ink, Sheet};
use lanes::Level;
use outline::Outline;
use picture::{Blur, BlurDesk, Expose, Grain, Gray, Jpeg, Light, Resample, ResampleDesk};
use random::Random;
use texts::{LineTexts, Reader, Sentences};

/// A line to learn from.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainingLine {
    /// row after row, 0 = paper, 1 = ink
    pub ink: Vec<f32>,
    pub width: usize,
    pub text: String,
    /// the class of each character
    pub labels: Vec<u16>,
}

impl TrainingLine {
    /// A checksum of the ink (FNV-1a over the bits of the values), to compare lines drawn elsewhere.
    pub fn sum(&self) -> u64 {
        self.ink.iter().fold(0xCBF2_9CE4_8422_2325, |sum, v| {
            (sum ^ u64::from(v.to_bits())).wrapping_mul(0x100_0000_01B3)
        })
    }
}

/// The widest line of the learning, in pixels of the reader.
pub const WIDEST: usize = 1600;

/// The largest picture a text is set on. A line that needs more is far wider than [`WIDEST`], or its font is damaged.
const LARGEST: (usize, usize) = (32_000, 4_000);

/// The longest text of a line.
pub const LONGEST: usize = 70;

/// The faces in the font files (.ttf, .otf, .ttc) of these folders and their subfolders that have every character of the reader.
/// A face with one of the excluded words in its name or in the name of its file is left out.
pub fn find_fonts(folders: &[PathBuf], reader: &Reader, exclude: &[&str]) -> Vec<FontFace> {
    let exclude: Vec<String> = exclude.iter().map(|word| word.to_uppercase()).collect();
    let mut faces = Vec::new();
    for folder in folders {
        let mut files = Vec::new();
        font_files(folder, &mut files);
        files.sort_by_cached_key(|f| f.to_string_lossy().encode_utf16().collect::<Vec<_>>());
        // read by the team, when there is one
        let found = team::each(files.into_iter(), |_, file| {
            let excluded = |name: &str| {
                let name = name.to_uppercase();
                exclude.iter().any(|word| name.contains(word))
            };
            let mut faces = FontFace::load(&file).unwrap_or_default();
            faces.retain(|face| {
                let file = face.file().file_name().unwrap_or_default().to_string_lossy();
                !excluded(face.name()) && !excluded(&file) && face.covers(reader.charset())
            });
            faces
        });
        faces.extend(found.into_iter().flatten());
    }
    faces
}

fn font_files(folder: &Path, files: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(folder) else {
        return;
    };
    for path in entries.flatten().map(|entry| entry.path()) {
        if path.is_dir() {
            font_files(&path, files);
        } else {
            let extension = path.extension().unwrap_or_default().to_string_lossy().to_lowercase();
            if matches!(extension.as_str(), "ttf" | "otf" | "ttc") {
                files.push(path);
            }
        }
    }
}

/// A character of a font ready to be drawn.
struct Letter {
    glyph: u16,
    advance: i32,
    outline: Outline,
}

impl Letter {
    fn of(face: &FontFace, c: char) -> Self {
        let glyph = face.glyph(c);
        Self {
            glyph,
            advance: face.advance(glyph),
            outline: face.outline(glyph),
        }
    }
}

/// A font with what was already looked up in it for the characters of the reader.
struct Case {
    face: FontFace,
    /// by class − 1
    letters: Box<[OnceLock<Letter>]>,
    /// kerning of each two letters, [`UNKNOWN`] until it is needed
    kerning: OnceLock<Box<[AtomicI32]>>,
}

const UNKNOWN: i32 = i32::MIN;

impl Case {
    fn letter(&self, reader: &Reader, c: char) -> Option<(usize, &Letter)> {
        let i = usize::from(reader.class(c)?) - 1;
        Some((i, self.letters[i].get_or_init(|| Letter::of(&self.face, c))))
    }

    fn kerning(&self, (i, left): (usize, &Letter), (j, right): (usize, &Letter)) -> i32 {
        let count = self.letters.len();
        let all = self
            .kerning
            .get_or_init(|| (0..count * count).map(|_| AtomicI32::new(UNKNOWN)).collect());
        let place = &all[i * count + j];
        match place.load(Relaxed) {
            UNKNOWN => {
                let value = self.face.kerning(left.glyph, right.glyph).into();
                place.store(value, Relaxed);
                value
            }
            value => value,
        }
    }
}

/// Memory of one thread that draws, used again for every line.
#[derive(Default)]
pub struct Desk {
    ink: Ink,
    sheet: Sheet,
    spare: Vec<f32>,
    light: Vec<[f64; 8]>,
    picture: Gray,
    small: Gray,
    blur: BlurDesk,
    resample: ResampleDesk,
    dark: Vec<u8>,
    scale: ScaleDesk,
    positions: Vec<f32>,
}

/// Draws lines in the given fonts.
pub struct LineArtist {
    cases: Vec<Case>,
    reader: Reader,
    level: Level,
}

impl LineArtist {
    /// `None` when there is no font.
    pub fn new(fonts: Vec<FontFace>, reader: Reader, path: KernelPath) -> Option<Self> {
        let count = reader.charset().len();
        let case = |face| Case {
            face,
            letters: (0..count).map(|_| OnceLock::new()).collect(),
            kerning: OnceLock::new(),
        };
        let cases: Vec<Case> = fonts.into_iter().map(case).collect();
        (!cases.is_empty()).then_some(Self {
            cases,
            reader,
            level: Level::of(path),
        })
    }

    pub fn reader(&self) -> &Reader {
        &self.reader
    }

    pub fn fonts(&self) -> impl ExactSizeIterator<Item = &FontFace> {
        self.cases.iter().map(|c| &c.face)
    }

    /// The lines `first .. first + count` of the endless sequence that belongs to a seed. Each has random numbers of its own, so
    /// the sequence does not depend on who draws which line: the lines are shared by the threads of the team.
    pub fn lines(&self, sentences: &Sentences, seed: u64, first: u64, count: usize) -> Vec<TrainingLine> {
        thread_local! {
            static DESK: RefCell<Desk> = RefCell::default();
        }
        team::each(first..first + count as u64, |_, number| {
            DESK.with_borrow_mut(|desk| {
                // a text that does not fit gives its place to the next one; seeds of all tries are far apart
                let mut state = seed ^ number.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1 << 63;
                state = (0..64).fold(state, |state, _| noise::step(state));
                loop {
                    let mut seed = || {
                        state = noise::step(state);
                        (state >> 33) as i32
                    };
                    let mut texts = LineTexts::new(&self.reader, sentences, seed());
                    let mut random = Random::new(seed());
                    let text = texts.next_line(LONGEST);
                    if let Some(line) = self.line(&text, &mut random, WIDEST, desk) {
                        return line;
                    }
                }
            })
        })
    }

    /// A line to learn from, or `None` when it does not fit: wider than `widest`, too many characters for its frames, or one that
    /// the reader does not know.
    pub fn line(&self, text: &[char], r: &mut Random, widest: usize, desk: &mut Desk) -> Option<TrainingLine> {
        let frame = self.spoiled(text, r, desk)?;
        let height = self.reader.height;
        let width = frame.width as f64 * height as f64 / frame.height as f64;
        let width = (width.round_ties_even() as usize).max(8);
        if width > widest {
            return None;
        }
        let labels: Vec<u16> = text.iter().map(|&c| self.reader.class(c)).collect::<Option<_>>()?;
        // CTC needs a frame for every character and one more between two equal neighbours
        let repeats = labels.windows(2).filter(|pair| pair[0] == pair[1]).count();
        if width / self.reader.stride < labels.len() + repeats {
            return None;
        }
        let ink = self.level.run(Scale {
            picture: &desk.picture,
            frame,
            width,
            height,
            desk: &mut desk.scale,
        });
        Some(TrainingLine {
            ink,
            width,
            text: text.iter().collect(),
            labels,
        })
    }

    /// Draws a spoiled picture of a line into `desk.picture`; returns the part of it that is the line, `None` when the letters are
    /// too large for a picture.
    fn spoiled(&self, text: &[char], r: &mut Random, desk: &mut Desk) -> Option<Frame> {
        let level = self.level;
        let case = r.pick(&self.cases);
        let size = r.between(16, 61);
        let paper = r.between(170, 256);
        let ink = r.between(0, (paper - 60).min(110) + 1);
        self.typeset(text, case, size, paper.into(), ink.into(), desk)?;
        if r.chance(0.15) {
            let thicker = r.chance(0.5);
            desk.sheet.filter(level, thicker, &mut desk.spare);
        }
        let turn = r
            .chance(0.5)
            .then(|| (r.unit() * 2.4 - 1.2) * std::f64::consts::PI / 180.0);
        let light = r.chance(0.6).then(|| Light {
            left: r.unit() * 0.3 + 0.7,
            right: r.unit() * 0.2 + 0.85,
            top: r.unit() * 0.1 + 0.9,
        });
        let grain = r.chance(0.5).then(|| Grain {
            sigma: r.unit() * 9.0 + 1.0,
            state: r.long() | 1,
        });
        level.run(Expose {
            sheet: &desk.sheet,
            turn,
            light,
            grain,
            columns: &mut desk.light,
            picture: &mut desk.picture,
        });
        if r.chance(0.5) {
            level.run(Blur {
                sigma: (r.unit() * 1.1 + 0.2) * f64::from(size) / 32.0,
                picture: &mut desk.picture,
                desk: &mut desk.blur,
            });
        }
        if r.chance(0.4) {
            let factor = r.unit() * 0.45 + 0.25;
            let smaller = |size: usize| ((size as f64 * factor) as usize).max(1);
            desk.small
                .resize(smaller(desk.picture.width), smaller(desk.picture.height));
            level.run(Resample {
                from: &desk.picture,
                to: &mut desk.small,
                desk: &mut desk.resample,
            });
            level.run(Resample {
                from: &desk.small,
                to: &mut desk.picture,
                desk: &mut desk.resample,
            });
        }
        if r.chance(0.5) {
            level.run(Jpeg {
                picture: &mut desk.picture,
                quality: r.between(25, 91) as u32,
            });
        }
        Some(cut_out(level, &desk.picture, &mut desk.dark, r))
    }

    /// The text set in a font of a size in pixels, with a margin of the size around the ink.
    fn typeset(&self, text: &[char], case: &Case, size: i32, paper: f64, ink: f64, desk: &mut Desk) -> Option<()> {
        let face = &case.face;
        let units = face.units_per_em();
        let scale = size as f32 / units as f32;
        // characters the reader does not know are looked up each time
        let strange: Vec<Letter> = (text.iter())
            .filter(|&&c| self.reader.class(c).is_none())
            .map(|&c| Letter::of(face, c))
            .collect();
        let mut others = strange.iter();
        let letters: Vec<(usize, &Letter)> = (text.iter())
            .filter_map(|&c| {
                case.letter(&self.reader, c)
                    .or_else(|| Some((usize::MAX, others.next()?)))
            })
            .collect();
        desk.positions.clear();
        let mut pen = 0f32;
        for (i, &letter) in letters.iter().enumerate() {
            if i > 0 {
                let before = letters[i - 1];
                let kerning = if before.0 == usize::MAX || letter.0 == usize::MAX {
                    face.kerning(before.1.glyph, letter.1.glyph).into()
                } else {
                    case.kerning(before, letter)
                };
                pen += kerning as f32 * scale;
            }
            desk.positions.push(pen);
            pen += letter.1.advance as f32 * scale;
        }
        let ascent = face.ascender().max(units) as f32 * scale;
        let descent = (-face.descender()).max(units / 3) as f32 * scale;
        let width = (pen + (4 * size) as f32).ceil().max(1.0) as usize;
        let height = (ascent + descent + (2 * size) as f32).ceil() as usize;
        if width > LARGEST.0 || height > LARGEST.1 {
            return None;
        }
        desk.ink.start(width, height);
        for (&x, (_, letter)) in desk.positions.iter().zip(&letters) {
            let (x, y) = ((2 * size) as f32 + x, size as f32 + ascent);
            desk.ink.draw(self.level, &letter.outline, x, y, scale);
        }
        desk.ink.set(self.level, size as usize, paper, ink, &mut desk.sheet);
        Some(())
    }
}
