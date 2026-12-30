//! Font faces read straight from their files, as `FontFace.cs`: TrueType (.ttf), OpenType with CFF outlines (.otf) and
//! collections (.ttc) – the characters (cmap), advances (hmtx), kerning (kern, GPOS) and outlines (glyf, CFF). No hinting:
//! lines are drawn large and scaled down, as a camera sees print. Damaged files are no error: whatever points outside of the
//! file ends the reading of that table, glyph or face.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::cff::Cff;
use super::kerning::Gpos;
use super::outline::{Contour, Kind, Outline, Point};

/// Big-endian numbers of a file; `None` past its end.
#[derive(Clone, Copy)]
pub(super) struct Reader<'a>(pub &'a [u8]);

impl Reader<'_> {
    #[inline]
    pub fn u8(self, at: usize) -> Option<u8> {
        self.0.get(at).copied()
    }

    #[inline]
    pub fn u16(self, at: usize) -> Option<u16> {
        let bytes = self.0.get(at..at.checked_add(2)?)?;
        Some(u16::from_be_bytes(bytes.try_into().ok()?))
    }

    #[inline]
    pub fn i16(self, at: usize) -> Option<i16> {
        self.u16(at).map(|v| v as i16)
    }

    #[inline]
    pub fn u32(self, at: usize) -> Option<u32> {
        let bytes = self.0.get(at..at.checked_add(4)?)?;
        Some(u32::from_be_bytes(bytes.try_into().ok()?))
    }

    /// A 16-bit number as a place or a count.
    #[inline]
    pub fn word(self, at: usize) -> Option<usize> {
        self.u16(at).map(usize::from)
    }

    /// A 32-bit offset.
    #[inline]
    pub fn long(self, at: usize) -> Option<usize> {
        self.u32(at).map(|v| v as usize)
    }
}

/// Where the outlines of the glyphs are.
enum Outlines {
    TrueType { table: usize, glyphs: Vec<u32> },
    Cff(Cff),
}

/// A face of a font.
pub struct FontFace {
    data: Arc<[u8]>,
    name: String,
    file: PathBuf,
    units_per_em: u16,
    ascender: i16,
    descender: i16,
    advances: Vec<u16>,
    characters: Characters,
    kern: HashMap<(u16, u16), i16>,
    gpos: Option<Gpos>,
    outlines: Outlines,
}

impl FontFace {
    /// The faces of a font file; the ones that cannot be read (symbols, bitmaps only, damaged) are left out.
    pub fn load(file: &Path) -> std::io::Result<Vec<FontFace>> {
        Ok(Self::parse(&std::fs::read(file)?.into(), file))
    }

    /// The faces in the bytes of a font file.
    pub fn parse(data: &Arc<[u8]>, file: &Path) -> Vec<FontFace> {
        let r = Reader(data);
        let faces = match data.get(..4) {
            Some(b"ttcf") => {
                let count = r.u32(8).unwrap_or(0).min(64) as usize;
                (0..count).map(|i| r.long(12 + 4 * i)).collect()
            }
            _ => vec![Some(0)],
        };
        let faces = faces.into_iter().enumerate();
        faces
            .filter_map(|(i, offset)| Self::face(data, offset?, file, i))
            .collect()
    }

    fn face(data: &Arc<[u8]>, offset: usize, file: &Path, index: usize) -> Option<FontFace> {
        let r = Reader(data);
        let tables = tables(r, offset)?;
        let table = |tag: &[u8; 4]| tables.get(tag).copied();
        let head = table(b"head")?;
        let hhea = table(b"hhea")?;
        let units_per_em = r.u16(head + 18).filter(|&units| units > 0)?;
        let count = r.word(table(b"maxp")? + 4)?;
        let hmtx = table(b"hmtx")?;
        let last = r.word(hhea + 34)?.max(1) - 1;
        let advances = (0..count)
            .map(|g| r.u16(hmtx + 4 * g.min(last)))
            .collect::<Option<_>>()?;
        let outlines = match (table(b"glyf"), table(b"CFF ")) {
            (Some(glyf), _) => {
                let (loca, long) = (table(b"loca")?, r.i16(head + 50)? == 1);
                let offset = |g: usize| match long {
                    true => r.u32(loca + 4 * g).filter(|&v| v <= i32::MAX as u32),
                    false => r.u16(loca + 2 * g).map(|v| 2 * u32::from(v)),
                };
                Outlines::TrueType {
                    table: glyf,
                    glyphs: (0..=count).map(offset).collect::<Option<_>>()?,
                }
            }
            (None, Some(cff)) => Outlines::Cff(Cff::read(r, cff)?),
            (None, None) => return None,
        };
        let stem = file.file_stem().unwrap_or_default().to_string_lossy();
        let name = match table(b"name") {
            Some(name) => read_name(r, name)?,
            None => None,
        };
        Some(FontFace {
            name: name.unwrap_or_else(|| match index {
                0 => stem.into_owned(),
                _ => format!("{stem} {index}"),
            }),
            file: file.to_path_buf(),
            units_per_em,
            ascender: r.i16(hhea + 4)?,
            descender: r.i16(hhea + 6)?,
            advances,
            characters: Characters::read(r, table(b"cmap")?, count)?,
            kern: match table(b"kern") {
                Some(kern) => read_kern(r, kern)?,
                None => HashMap::new(),
            },
            gpos: table(b"GPOS").and_then(|gpos| Gpos::read(r, gpos)),
            outlines,
            data: data.clone(),
        })
    }

    /// The full name of the face, such as "DejaVu Serif Bold".
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The file it came from.
    pub fn file(&self) -> &Path {
        &self.file
    }

    pub fn units_per_em(&self) -> i32 {
        self.units_per_em.into()
    }

    pub fn ascender(&self) -> i32 {
        self.ascender.into()
    }

    pub fn descender(&self) -> i32 {
        self.descender.into()
    }

    /// The glyph of a character of the basic plane, 0 when the font does not have it.
    pub fn glyph(&self, c: char) -> u16 {
        self.characters.glyph(c)
    }

    /// The advance of a glyph in font units.
    pub fn advance(&self, glyph: u16) -> i32 {
        self.advances.get(usize::from(glyph)).copied().unwrap_or(0).into()
    }

    /// The kerning between two glyphs in font units: of the table kern, else of the pairs of GPOS.
    pub fn kerning(&self, left: u16, right: u16) -> i16 {
        if let Some(&value) = self.kern.get(&(left, right)) {
            return value;
        }
        let gpos = self
            .gpos
            .as_ref()
            .and_then(|g| g.kerning(Reader(&self.data), left, right));
        gpos.unwrap_or(0)
    }

    /// The outline of a glyph, empty when it has none or is damaged.
    pub fn outline(&self, glyph: u16) -> Outline {
        let contours = match &self.outlines {
            Outlines::Cff(cff) => cff.glyph(Reader(&self.data), glyph.into()),
            Outlines::TrueType { table, glyphs } => TrueType {
                r: Reader(&self.data),
                table: *table,
                glyphs,
            }
            .glyph(glyph.into(), 0),
        };
        Outline::new(&contours.unwrap_or_default())
    }

    /// Whether every one of the characters other than a space has a glyph with an outline.
    pub fn covers(&self, characters: &[char]) -> bool {
        characters.iter().filter(|&&c| c != ' ').all(|&c| {
            let glyph = self.glyph(c);
            glyph != 0 && !self.outline(glyph).is_empty()
        })
    }
}

fn tables(r: Reader, offset: usize) -> Option<HashMap<[u8; 4], usize>> {
    let count = r.word(offset.checked_add(4)?)?;
    let mut tables = HashMap::with_capacity(count);
    for i in 0..count {
        let record = offset + 12 + 16 * i;
        let (start, length) = (r.long(record + 8)?, r.long(record + 12)?);
        if start + length > r.0.len() {
            return None;
        }
        tables.insert(r.0[record..record + 4].try_into().ok()?, start);
    }
    Some(tables)
}

/// The full name (id 4): the first in Unicode, else the first of all. The outer `None`: the table is damaged.
fn read_name(r: Reader, name: usize) -> Option<Option<String>> {
    let strings = name + r.word(name + 4)?;
    let mut fallback = None;
    for i in 0..r.word(name + 2)? {
        let record = name + 6 + 12 * i;
        let (platform, id) = (r.u16(record)?, r.u16(record + 6)?);
        let (length, offset) = (r.word(record + 8)?, r.word(record + 10)?);
        let Some(bytes) = r.0.get(strings + offset..strings + offset + length).filter(|_| id == 4) else {
            continue;
        };
        if platform == 3 || platform == 0 {
            let units = bytes.as_chunks().0.iter().map(|&b| u16::from_be_bytes(b));
            let name = char::decode_utf16(units).map(|c| c.unwrap_or(char::REPLACEMENT_CHARACTER));
            return Some(Some(name.collect()));
        }
        fallback = fallback.or_else(|| Some(bytes.iter().copied().map(char::from).collect()));
    }
    Some(fallback)
}

/// Pairs of the table kern, its subtables of format 0 for horizontal text; the first value of a pair holds.
fn read_kern(r: Reader, kern: usize) -> Option<HashMap<(u16, u16), i16>> {
    let mut pairs = HashMap::new();
    if r.u16(kern)? != 0 {
        return Some(pairs); // the version of Apple: rare, left out
    }
    let mut at = kern + 4;
    for _ in 0..r.u16(kern + 2)? {
        let (length, coverage) = (r.word(at + 2)?, r.u16(at + 4)?);
        if coverage >> 8 == 0 && coverage & 7 == 1 {
            for pair in (0..r.word(at + 6)?).map(|p| at + 14 + 6 * p) {
                let Some(value) = r.i16(pair + 4) else { break };
                pairs.entry((r.u16(pair)?, r.u16(pair + 2)?)).or_insert(value);
            }
        }
        at += length.max(6);
    }
    Some(pairs)
}

/// Characters of the basic plane → glyphs, in pages of 256; pages without a glyph take no memory.
struct Characters {
    pages: [u8; 256],
    glyphs: Vec<[u16; 256]>,
}

impl Characters {
    fn glyph(&self, c: char) -> u16 {
        u16::try_from(u32::from(c)).map_or(0, |c| {
            self.glyphs[usize::from(self.pages[usize::from(c >> 8)])][usize::from(c & 0xFF)]
        })
    }

    fn set(&mut self, c: u16, glyph: u16) {
        let page = &mut self.pages[usize::from(c >> 8)];
        if *page == 0 {
            // page 0 is the empty one; the others fit, because the eight pages of surrogates have no characters (what
            // a damaged font has there is left out)
            let Some(new) = u8::try_from(self.glyphs.len()).ok() else {
                return;
            };
            *page = new;
            self.glyphs.push([0; 256]);
        }
        self.glyphs[usize::from(*page)][usize::from(c & 0xFF)] = glyph;
    }

    fn read(r: Reader, cmap: usize, count: usize) -> Option<Self> {
        // the subtable of the whole of Unicode, else of the basic plane
        let mut best = (0, 0);
        for i in 0..r.word(cmap + 2)? {
            let record = cmap + 4 + 8 * i;
            let subtable = cmap + r.long(record + 4)?;
            let rank = match (r.u16(record)?, r.u16(record + 2)?, r.u16(subtable)?) {
                (3, 10, 12) | (0, _, 12) => 2,
                (3, 1, 4) | (0, _, 4) => 1,
                _ => 0,
            };
            if rank > best.0 {
                best = (rank, subtable);
            }
        }
        let (rank, table) = best;
        if rank == 0 {
            return None;
        }
        let mut all = Self {
            pages: [0; 256],
            glyphs: vec![[0; 256]],
        };
        if r.u16(table)? == 4 {
            all.read_segments(r, table, count)?;
        } else {
            for group in (0..r.long(table + 12)?).map(|i| table + 16 + 12 * i) {
                let (start, end, glyph) = (r.u32(group)?, r.u32(group + 4)?, r.u32(group + 8)?);
                for c in start..=end.min(0xFFFF) {
                    let glyph = glyph.wrapping_add(c - start) as usize;
                    if glyph > 0 && glyph < count {
                        all.set(c as u16, glyph as u16);
                    }
                }
            }
        }
        Some(all)
    }

    /// Format 4: segments of characters with a common difference or an array of glyphs.
    fn read_segments(&mut self, r: Reader, table: usize, count: usize) -> Option<()> {
        let segments = r.word(table + 6)? / 2;
        let ends = table + 14;
        let starts = ends + 2 * segments + 2;
        let deltas = starts + 2 * segments;
        let ranges = deltas + 2 * segments;
        for s in (0..segments).map(|s| 2 * s) {
            let (end, start) = (r.u16(ends + s)?, r.u16(starts + s)?);
            let (delta, range) = (r.u16(deltas + s)?, r.word(ranges + s)?);
            for c in start..=end.min(0xFFFE) {
                let glyph = match range {
                    0 => c.wrapping_add(delta),
                    _ => match r.u16(ranges + s + range + 2 * usize::from(c - start)) {
                        Some(glyph) if glyph != 0 => glyph.wrapping_add(delta),
                        _ => 0,
                    },
                };
                if glyph != 0 && usize::from(glyph) < count {
                    self.set(c, glyph);
                }
            }
        }
        Some(())
    }
}

/// The table glyf.
struct TrueType<'a> {
    r: Reader<'a>,
    table: usize,
    glyphs: &'a [u32],
}

impl TrueType<'_> {
    /// Simple contours, or components put together: their points moved, scaled or matched.
    fn glyph(&self, glyph: usize, depth: u32) -> Option<Vec<Contour>> {
        const WORDS: u16 = 0x1;
        const OFFSETS: u16 = 0x2;
        const SCALE: u16 = 0x8;
        const MORE: u16 = 0x20;
        const TWO_SCALES: u16 = 0x40;
        const MATRIX: u16 = 0x80;
        const SCALED_OFFSET: u16 = 0x800;
        let r = self.r;
        let (Some(&start), Some(&end)) = (self.glyphs.get(glyph), self.glyphs.get(glyph + 1)) else {
            return Some(Vec::new());
        };
        if depth > 8 || end <= start {
            return Some(Vec::new());
        }
        let mut at = self.table + start as usize;
        let contours = r.i16(at)?;
        at += 10;
        if let Ok(contours) = usize::try_from(contours) {
            return self.simple(at, contours);
        }
        let mut result: Vec<Contour> = Vec::new();
        loop {
            let (flags, component) = (r.u16(at)?, r.word(at + 2)?);
            at += 4;
            let mut argument = |signed: bool| -> Option<i32> {
                if flags & WORDS != 0 {
                    at += 2;
                    let v = r.u16(at - 2)?;
                    Some(if signed { i32::from(v as i16) } else { v.into() })
                } else {
                    at += 1;
                    let v = r.u8(at - 1)?;
                    Some(if signed { i32::from(v as i8) } else { v.into() })
                }
            };
            let offsets = flags & OFFSETS != 0;
            let (first, second) = (argument(offsets)?, argument(offsets)?);
            let mut fraction = || -> Option<f32> {
                at += 2;
                Some(f32::from(r.i16(at - 2)?) / 16384.0)
            };
            let (mut a, mut b, mut c, mut d) = (1.0, 0.0, 0.0, 1.0);
            if flags & SCALE != 0 {
                a = fraction()?;
                d = a;
            } else if flags & TWO_SCALES != 0 {
                (a, d) = (fraction()?, fraction()?);
            } else if flags & MATRIX != 0 {
                (a, b, c, d) = (fraction()?, fraction()?, fraction()?, fraction()?);
            }
            let mut parts = self.glyph(component, depth + 1)?;
            for p in parts.iter_mut().flatten() {
                (p.x, p.y) = (a * p.x + c * p.y, b * p.x + d * p.y);
            }
            let (dx, dy) = if offsets {
                let (dx, dy) = (first as f32, second as f32);
                match flags & SCALED_OFFSET {
                    0 => (dx, dy),
                    _ => (a * dx + c * dy, b * dx + d * dy),
                }
            } else {
                // the second point of the component lands on the first point of what is there so far
                let place =
                    |of: &[Contour], i: i32| of.iter().flatten().nth(i as usize).map_or((0.0, 0.0), |p| (p.x, p.y));
                let (ours, theirs) = (place(&result, first), place(&parts, second));
                (ours.0 - theirs.0, ours.1 - theirs.1)
            };
            for p in parts.iter_mut().flatten() {
                (p.x, p.y) = (p.x + dx, p.y + dy);
            }
            result.append(&mut parts);
            if flags & MORE == 0 {
                return Some(result);
            }
        }
    }

    fn simple(&self, mut at: usize, contours: usize) -> Option<Vec<Contour>> {
        const ON: u8 = 1;
        const REPEAT: u8 = 8;
        let r = self.r;
        let ends = (0..contours).map(|i| r.word(at + 2 * i)).collect::<Option<Vec<_>>>()?;
        let count = ends.last().map_or(0, |&end| end + 1);
        at += 2 * contours;
        at += 2 + r.word(at)?; // instructions are not used
        let mut flags = Vec::with_capacity(count);
        while flags.len() < count {
            let flag = r.u8(at)?;
            at += 1;
            let mut times = 1;
            if flag & REPEAT != 0 {
                times += usize::from(r.u8(at)?);
                at += 1;
            }
            flags.resize((flags.len() + times).min(count), flag);
        }
        // differences of one coordinate: a byte with its sign in a flag, two bytes, or the same as before
        let mut coordinates = |short: u8, same: u8| -> Option<Vec<i32>> {
            let mut value = 0;
            let next = |flag: &u8| {
                if flag & short != 0 {
                    let step = i32::from(r.u8(at)?);
                    value += if flag & same != 0 { step } else { -step };
                    at += 1;
                } else if flag & same == 0 {
                    value += i32::from(r.i16(at)?);
                    at += 2;
                }
                Some(value)
            };
            flags.iter().map(next).collect()
        };
        let (xs, ys) = (coordinates(2, 16)?, coordinates(4, 32)?);
        let mut result = Vec::with_capacity(contours);
        let mut first = 0;
        for end in ends {
            // contours that do not follow each other or run past the points: a damaged glyph
            if end + 1 < first || end >= count {
                return None;
            }
            let contour: Contour = (first..=end)
                .map(|i| Point {
                    x: xs[i] as f32,
                    y: ys[i] as f32,
                    kind: if flags[i] & ON != 0 { Kind::On } else { Kind::Quadratic },
                })
                .collect();
            if !contour.is_empty() {
                result.push(contour);
            }
            first = end + 1;
        }
        Some(result)
    }
}
