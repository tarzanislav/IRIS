//! Outlines of OpenType fonts with PostScript glyphs, as `CffOutlines.cs`: the structures INDEX and DICT and an interpreter
//! of Type 2 charstrings – moves, lines, the many short forms of curves, flex, local and global subroutines; hints are
//! skipped. Also fonts with several private dictionaries (CID).

use std::collections::HashMap;
use std::ops::Range;

use super::font::Reader;
use super::outline::{Contour, Kind, Point};

/// Ranges of bytes of the file.
type Index = Vec<Range<usize>>;

const CHAR_STRINGS: u16 = 17;
const PRIVATE: u16 = 18;
const SUBRS: u16 = 19;
/// operators of two bytes are 1200 and the second one
const FD_ARRAY: u16 = 1236;
const FD_SELECT: u16 = 1237;

/// The table CFF.
pub(super) struct Cff {
    char_strings: Index,
    global: Index,
    /// of each private dictionary
    local: Vec<Index>,
    /// the private dictionary of each glyph; empty when there is only one
    select: Vec<u8>,
}

impl Cff {
    pub fn read(r: Reader, start: usize) -> Option<Self> {
        let mut at = start + usize::from(r.u8(start + 2)?);
        let names = index(r, &mut at)?;
        let tops = index(r, &mut at)?;
        index(r, &mut at)?; // strings
        let global = index(r, &mut at)?;
        if names.is_empty() {
            return None;
        }
        let top = dictionary(r, tops.first()?.clone())?;
        let offset = |key: u16| Some(start.wrapping_add(*top.get(&key)?.first()? as usize));
        let char_strings = index(r, &mut offset(CHAR_STRINGS)?)?;
        let mut local = Vec::new();
        let mut select = Vec::new();
        if top.contains_key(&FD_ARRAY) && top.contains_key(&FD_SELECT) {
            for dict in index(r, &mut offset(FD_ARRAY)?)? {
                local.push(local_subrs(r, start, &dictionary(r, dict)?)?);
            }
            select = read_select(r, offset(FD_SELECT)?, char_strings.len())?;
        } else {
            local.push(local_subrs(r, start, &top)?);
        }
        Some(Self {
            char_strings,
            global,
            local,
            select,
        })
    }

    /// The contours of a glyph; `None` when it is damaged.
    pub fn glyph(&self, r: Reader, glyph: usize) -> Option<Vec<Contour>> {
        let Some(code) = self.char_strings.get(glyph) else {
            return Some(Vec::new());
        };
        let dictionary = usize::from(self.select.get(glyph).copied().unwrap_or(0));
        let mut pen = Interpreter {
            r,
            global: &self.global,
            local: self.local.get(dictionary).or(self.local.last())?,
            stack: [0.0; 64],
            count: 0,
            stems: 0,
            width_done: false,
            x: 0.0,
            y: 0.0,
            contour: Vec::new(),
            contours: Vec::new(),
            ended: false,
        };
        pen.run(code.clone(), 0)?;
        pen.close();
        Some(pen.contours)
    }
}

fn local_subrs(r: Reader, start: usize, dict: &HashMap<u16, Vec<i32>>) -> Option<Index> {
    let Some(&[size, offset, ..]) = dict.get(&PRIVATE).map(Vec::as_slice) else {
        return Some(Vec::new());
    };
    let offset = start.wrapping_add(offset as usize);
    let private = dictionary(r, offset..offset.wrapping_add(size as usize))?;
    match private.get(&SUBRS) {
        Some(subrs) => index(r, &mut offset.wrapping_add(*subrs.first()? as usize)),
        None => Some(Vec::new()),
    }
}

fn read_select(r: Reader, at: usize, glyphs: usize) -> Option<Vec<u8>> {
    let mut select = vec![0; glyphs];
    match r.u8(at)? {
        0 => select.copy_from_slice(r.0.get(at + 1..at + 1 + glyphs)?),
        3 => {
            for range in (0..r.word(at + 1)?).map(|i| at + 3 + 3 * i) {
                let (first, next) = (r.word(range)?, r.word(range + 3)?.min(glyphs));
                let dictionary = r.u8(range + 2)?;
                if first < next {
                    select[first..next].fill(dictionary);
                }
            }
        }
        _ => {}
    }
    Some(select)
}

/// The items of an INDEX; `at` moves behind it.
fn index(r: Reader, at: &mut usize) -> Option<Index> {
    let count = r.word(*at)?;
    if count == 0 {
        *at += 2;
        return Some(Vec::new());
    }
    let size = usize::from(r.u8(*at + 2)?);
    let offsets = *at + 3;
    let data = offsets + (count + 1) * size - 1;
    let offset = |i: usize| {
        let bytes = r.0.get(offsets + i * size..offsets + (i + 1) * size)?;
        Some(data + bytes.iter().fold(0u32, |v, &b| v << 8 | u32::from(b)) as usize)
    };
    let items = (0..count).map(|i| Some(offset(i)?..offset(i + 1)?)).collect();
    *at = offset(count)?;
    items
}

/// Operators with their whole operands (of real numbers only the end is looked for: none of them is used).
fn dictionary(r: Reader, range: Range<usize>) -> Option<HashMap<u16, Vec<i32>>> {
    let mut entries = HashMap::new();
    let mut operands = Vec::new();
    let (mut at, end) = (range.start, range.end);
    while at < end {
        let first = r.u8(at)?;
        let byte = i32::from(first);
        at += match first {
            12 => {
                entries.insert(1200 + u16::from(r.u8(at + 1)?), std::mem::take(&mut operands));
                2
            }
            0..=21 => {
                entries.insert(first.into(), std::mem::take(&mut operands));
                1
            }
            28 => {
                operands.push(r.i16(at + 1)?.into());
                3
            }
            29 => {
                operands.push(r.u32(at + 1)? as i32);
                5
            }
            30 => {
                operands.push(0);
                let mut length = 1;
                while at + length < end && !matches!(r.u8(at + length)?, b if b & 0x0F == 0x0F || b & 0xF0 == 0xF0) {
                    length += 1;
                }
                length + 1
            }
            32..=246 => {
                operands.push(byte - 139);
                1
            }
            247..=250 => {
                operands.push((byte - 247) * 256 + i32::from(r.u8(at + 1)?) + 108);
                2
            }
            251..=254 => {
                operands.push(-(byte - 251) * 256 - i32::from(r.u8(at + 1)?) - 108);
                2
            }
            _ => 1,
        };
    }
    Some(entries)
}

/// A charstring being run: the stack, the current point and the contours built so far.
struct Interpreter<'a> {
    r: Reader<'a>,
    global: &'a [Range<usize>],
    local: &'a [Range<usize>],
    /// numbers stay in it after they are used, as in C#: an operator with too few operands reads the old ones
    stack: [f64; 64],
    count: usize,
    stems: usize,
    width_done: bool,
    x: f64,
    y: f64,
    contour: Contour,
    contours: Vec<Contour>,
    ended: bool,
}

impl Interpreter<'_> {
    fn push(&mut self, value: f64) -> Option<()> {
        *self.stack.get_mut(self.count)? = value;
        self.count += 1;
        Some(())
    }

    /// `None` ends the glyph as damaged.
    fn run(&mut self, code: Range<usize>, depth: u32) -> Option<()> {
        if depth > 10 {
            return None;
        }
        let r = self.r;
        let mut at = code.start;
        while at < code.end && !self.ended {
            let first = r.u8(at)?;
            let byte = i32::from(first);
            at += 1;
            match first {
                28 => {
                    self.push(r.i16(at)?.into())?;
                    at += 2;
                }
                32..=246 => self.push((byte - 139).into())?,
                247..=250 => {
                    self.push(((byte - 247) * 256 + i32::from(r.u8(at)?) + 108).into())?;
                    at += 1;
                }
                251..=254 => {
                    self.push((-(byte - 251) * 256 - i32::from(r.u8(at)?) - 108).into())?;
                    at += 1;
                }
                255 => {
                    self.push(f64::from(r.u32(at)? as i32) / 65536.0)?;
                    at += 4;
                }
                // hstem, vstem, hstemhm, vstemhm; hintmask and cntrmask with a stem hint before and a mask after them
                1 | 3 | 18 | 23 | 19 | 20 => {
                    self.width(self.count % 2 == 1);
                    self.stems += self.count / 2;
                    self.count = 0;
                    if matches!(first, 19 | 20) {
                        at += self.stems.div_ceil(8);
                    }
                }
                10 | 29 => {
                    let subrs = if first == 10 { self.local } else { self.global };
                    self.count = self.count.checked_sub(1)?;
                    let bias = match subrs.len() {
                        0..1240 => 107,
                        1240..33900 => 1131,
                        _ => 32768,
                    };
                    let index = usize::try_from(self.stack[self.count] as i32 + bias).ok()?;
                    self.run(subrs.get(index)?.clone(), depth + 1)?;
                }
                11 => return Some(()),
                14 => {
                    self.width(self.count == 1 || self.count == 5);
                    self.close();
                    self.ended = true;
                }
                12 => {
                    self.escape(r.u8(at)?);
                    at += 1;
                }
                _ => {
                    self.draw(first)?;
                    self.count = 0;
                }
            }
        }
        Some(())
    }

    /// Moves, lines and curves.
    fn draw(&mut self, operator: u8) -> Option<()> {
        match operator {
            21 => {
                self.width(self.count > 2);
                self.move_by(self.stack[0], self.stack[1]);
            }
            22 => {
                self.width(self.count > 1);
                self.move_by(self.stack[0], 0.0);
            }
            4 => {
                self.width(self.count > 1);
                self.move_by(0.0, self.stack[0]);
            }
            5 => self.lines(0, self.count),
            6 | 7 => {
                for i in 0..self.count {
                    let step = self.stack[i];
                    // horizontal and vertical in turns
                    match (operator == 6) == (i % 2 == 0) {
                        true => self.line_by(step, 0.0),
                        false => self.line_by(0.0, step),
                    }
                }
            }
            8 => {
                self.curves(0, self.count);
            }
            24 => {
                let i = self.curves(0, self.count.saturating_sub(2));
                self.line_by(*self.stack.get(i)?, *self.stack.get(i + 1)?);
            }
            25 => {
                let end = self.count.saturating_sub(6);
                self.lines(0, end);
                self.curve_at(end / 2 * 2)?;
            }
            26 | 27 => {
                // curves that begin and end along one axis; an odd first operand turns the first of them off it
                let mut i = self.count % 4;
                let mut off = if i == 1 { self.stack[0] } else { 0.0 };
                i = usize::from(i == 1);
                while i + 3 < self.count {
                    let [a, b, c, d] = self.four(i);
                    match operator {
                        26 => self.curve(off, a, b, c, 0.0, d),
                        _ => self.curve(a, off, b, c, d, 0.0),
                    }
                    off = 0.0;
                    i += 4;
                }
            }
            30 | 31 => {
                let mut horizontal = operator == 31;
                let mut i = 0;
                while i + 3 < self.count {
                    let last = if self.count - i == 5 { self.stack[i + 4] } else { 0.0 };
                    let [a, b, c, d] = self.four(i);
                    match horizontal {
                        true => self.curve(a, 0.0, b, c, last, d),
                        false => self.curve(0.0, a, b, c, d, last),
                    }
                    horizontal = !horizontal;
                    i += 4;
                }
            }
            _ => {}
        }
        Some(())
    }

    fn escape(&mut self, operator: u8) {
        let s = self.stack;
        let n = self.count;
        match operator {
            // flex, hflex, hflex1, flex1: two curves that may be drawn as a line at small sizes
            35 => {
                self.curve(s[0], s[1], s[2], s[3], s[4], s[5]);
                self.curve(s[6], s[7], s[8], s[9], s[10], s[11]);
            }
            34 => {
                let y = self.y;
                self.curve(s[0], 0.0, s[1], s[2], s[3], 0.0);
                self.curve(s[4], 0.0, s[5], y - self.y, s[6], 0.0);
            }
            36 => {
                let y = self.y;
                self.curve(s[0], s[1], s[2], s[3], s[4], 0.0);
                self.curve(s[5], 0.0, s[6], s[7], s[8], y - (self.y + s[7]));
            }
            37 => {
                // the last point moves along the axis of the larger extent
                let dx = s[0] + s[2] + s[4] + s[6] + s[8];
                let dy = s[1] + s[3] + s[5] + s[7] + s[9];
                self.curve(s[0], s[1], s[2], s[3], s[4], s[5]);
                let (x, y) = if dx.abs() > dy.abs() {
                    (s[10], -dy)
                } else {
                    (-dx, s[10])
                };
                self.curve(s[6], s[7], s[8], s[9], x, y);
            }
            // arithmetic keeps the stack
            9 | 14 if n >= 1 => {
                let top = &mut self.stack[n - 1];
                *top = if operator == 9 { top.abs() } else { -*top };
                return;
            }
            10 | 11 | 12 | 24 if n >= 2 => {
                let (a, b) = (s[n - 2], s[n - 1]);
                self.stack[n - 2] = match operator {
                    10 => a + b,
                    11 => a - b,
                    12 => a / b,
                    _ => a * b,
                };
                self.count -= 1;
                return;
            }
            18 if n >= 1 => {
                self.count -= 1;
                return;
            }
            27 if n >= 1 && n < s.len() => {
                self.stack[n] = s[n - 1];
                self.count += 1;
                return;
            }
            28 if n >= 2 => {
                self.stack.swap(n - 2, n - 1);
                return;
            }
            _ => {}
        }
        self.count = 0;
    }

    /// The first operator that clears the stack may have the width of the glyph before its operands (hmtx has it, too).
    fn width(&mut self, present: bool) {
        if !self.width_done && present && self.count > 0 {
            self.stack.copy_within(1..self.count, 0);
            self.count -= 1;
        }
        self.width_done = true;
    }

    fn four(&self, i: usize) -> [f64; 4] {
        std::array::from_fn(|k| self.stack[i + k])
    }

    fn lines(&mut self, from: usize, to: usize) {
        for i in (from + 1..to).step_by(2) {
            self.line_by(self.stack[i - 1], self.stack[i]);
        }
    }

    /// Curves of six operands each; where the operands left over begin.
    fn curves(&mut self, mut i: usize, to: usize) -> usize {
        while i + 5 < to {
            let _ = self.curve_at(i);
            i += 6;
        }
        i
    }

    fn curve_at(&mut self, i: usize) -> Option<()> {
        let &[a, b, c, d, e, f] = self.stack.get(i..i + 6)? else {
            return None;
        };
        self.curve(a, b, c, d, e, f);
        Some(())
    }

    fn point(&mut self, x: f64, y: f64, kind: Kind) {
        let (x, y) = (x as f32, y as f32);
        self.contour.push(Point { x, y, kind });
    }

    fn begin(&mut self) {
        if self.contour.is_empty() {
            self.point(self.x, self.y, Kind::On);
        }
    }

    fn move_by(&mut self, dx: f64, dy: f64) {
        self.close();
        (self.x, self.y) = (self.x + dx, self.y + dy);
        self.begin();
    }

    fn line_by(&mut self, dx: f64, dy: f64) {
        self.begin();
        (self.x, self.y) = (self.x + dx, self.y + dy);
        self.point(self.x, self.y, Kind::On);
    }

    fn curve(&mut self, dx1: f64, dy1: f64, dx2: f64, dy2: f64, dx3: f64, dy3: f64) {
        self.begin();
        let (x1, y1) = (self.x + dx1, self.y + dy1);
        let (x2, y2) = (x1 + dx2, y1 + dy2);
        (self.x, self.y) = (x2 + dx3, y2 + dy3);
        self.point(x1, y1, Kind::Cubic);
        self.point(x2, y2, Kind::Cubic);
        self.point(self.x, self.y, Kind::On);
    }

    fn close(&mut self) {
        let mut contour = std::mem::take(&mut self.contour);
        if contour.len() > 1 {
            // the start once more at the end would be an edge of no length
            if contour.first() == contour.last() {
                contour.pop();
            }
            self.contours.push(contour);
        }
    }
}
