//! The text set in a font: outlines filled with exact coverage, then paper and ink. Every edge adds, to each pixel it crosses,
//! the signed area it leaves to its right within that pixel (and the rest of its height to the next one); the running sum
//! along a row is then how much of each pixel lies inside the outlines. The same arithmetic as `Rasterizer.cs`.
//!
//! Areas are kept in strips of eight rows, the eight values of a column side by side, so that eight running sums go at once;
//! and only the part of the picture where something was drawn is ever computed, stored or cleaned.

use super::lanes::{Job, Lanes, Level};
use super::outline::{Outline, Place, Stroke};

/// How far a curve may be from the lines that replace it, in pixels.
const TOLERANCE: f32 = 0.05;
/// Coverage from which a pixel counts as ink when the box of the text is looked for.
const VISIBLE: f32 = 0.02;

/// Areas of the edges drawn so far.
#[derive(Default)]
pub struct Ink {
    width: usize,
    height: usize,
    /// columns of a strip: all pixels of a row and two more
    stride: usize,
    /// strip after strip, column after column, eight rows; all zeros between two texts
    area: Vec<[f32; 8]>,
    /// the first and the last column touched in each strip
    touched: Vec<(usize, usize)>,
    /// what the running sums leave behind the last touched column of each strip, as values of the picture
    traces: Vec<[f32; 8]>,
}

const UNTOUCHED: (usize, usize) = (usize::MAX, 0);

impl Ink {
    /// A clean canvas.
    pub fn start(&mut self, width: usize, height: usize) {
        (self.width, self.height, self.stride) = (width, height, width + 2);
        let strips = height.div_ceil(8);
        self.touched.clear();
        self.touched.resize(strips, UNTOUCHED);
        if self.area.len() < strips * self.stride {
            self.area.resize(strips * self.stride, [0.0; 8]);
        }
    }

    /// Draws an outline with its origin at (x, y) in pixels; `scale` = pixels in a font unit (y of the font points up).
    pub fn draw(&mut self, outline: &Outline, x: f32, y: f32, scale: f32) {
        let at = |p: Place| (x + p.0 * scale, y - p.1 * scale);
        let middle = |a: Place, b: Place| ((a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0);
        let (mut start, mut now) = ((0.0, 0.0), (0.0, 0.0));
        for &stroke in outline.strokes() {
            now = match stroke {
                Stroke::Start(p) => {
                    start = at(p);
                    start
                }
                Stroke::StartBetween(a, b) => {
                    start = middle(at(a), at(b));
                    start
                }
                Stroke::Line(p) => self.edge(now, at(p)),
                Stroke::Curve(c, p) => self.curve(now, at(c), at(p)),
                Stroke::CurveTowards(c, next) => {
                    let c = at(c);
                    self.curve(now, c, middle(c, at(next)))
                }
                Stroke::CurveHome(c) => self.curve(now, at(c), start),
                Stroke::Cubic(a, b, p) => self.cubic(now, at(a), at(b), at(p)),
                Stroke::Close => self.edge(now, start),
            }
        }
    }

    fn curve(&mut self, from: Place, c: Place, to: Place) -> Place {
        let deviation = (from.0 - 2.0 * c.0 + to.0).abs() + (from.1 - 2.0 * c.1 + to.1).abs();
        let pieces = pieces(deviation / (4.0 * TOLERANCE));
        let mut now = from;
        for i in 1..=pieces {
            let t = i as f32 / pieces as f32;
            let u = 1.0 - t;
            let at = |a: f32, b: f32, c: f32| u * u * a + 2.0 * u * t * b + t * t * c;
            now = self.edge(now, (at(from.0, c.0, to.0), at(from.1, c.1, to.1)));
        }
        now
    }

    fn cubic(&mut self, from: Place, c: Place, d: Place, to: Place) -> Place {
        let bend = |a: Place, b: Place, c: Place| (a.0 - 2.0 * b.0 + c.0).abs() + (a.1 - 2.0 * b.1 + c.1).abs();
        let pieces = pieces(3.0 * bend(from, c, d).max(bend(c, d, to)) / (4.0 * TOLERANCE));
        let mut now = from;
        for i in 1..=pieces {
            let t = i as f32 / pieces as f32;
            let u = 1.0 - t;
            let at = |a: f32, b: f32, c: f32, d: f32| {
                u * u * u * a + 3.0 * u * u * t * b + 3.0 * u * t * t * c + t * t * t * d
            };
            now = self.edge(now, (at(from.0, c.0, d.0, to.0), at(from.1, c.1, d.1, to.1)));
        }
        now
    }

    /// A straight edge, row by row; returns its end.
    fn edge(&mut self, from: Place, to: Place) -> Place {
        if from.1 == to.1 || (from.0 + from.1 + to.0 + to.1).is_nan() {
            return to;
        }
        let (direction, (x0, y0), (x1, y1)) = if from.1 > to.1 {
            (-1.0, to, from)
        } else {
            (1.0, from, to)
        };
        let slope = (x1 - x0) / (y1 - y0);
        let first = y0.floor().max(0.0) as usize;
        let end = (y1.ceil().max(0.0) as usize).min(self.height);
        for row in first..end {
            let top = y0.max(row as f32);
            let bottom = y1.min((row + 1) as f32);
            if bottom > top {
                let (a, b) = (x0 + (top - y0) * slope, x0 + (bottom - y0) * slope);
                self.cells(row, a, b, (bottom - top) * direction);
            }
        }
        to
    }

    /// The part of an edge inside one row, from x = a to x = b, of the height `dy` with its sign. What lies left of the
    /// canvas covers the row from its first pixel, what lies right of it nothing.
    #[inline]
    fn cells(&mut self, row: usize, a: f32, b: f32, dy: f32) {
        let (mut left, mut right) = if a < b { (a, b) } else { (b, a) };
        let (strip, lane) = (row / 8, row % 8);
        let line = &mut self.area[strip * self.stride..][..self.stride];
        let edge = self.width as f32;
        let span = right - left;
        let first;
        let last;
        if span < 1e-6 {
            let x = left.max(0.0).min(edge);
            first = (x as usize).min(self.width);
            last = first + 1;
            let middle = x - first as f32;
            line[first][lane] += dy * (1.0 - middle);
            line[last][lane] += dy * middle;
        } else {
            if left < 0.0 {
                line[0][lane] += dy * (right.min(0.0) - left) / span;
                left = 0.0;
            }
            right = right.min(edge);
            first = left as usize;
            let mut x = first;
            while (x as f32) < right {
                let start = x as f32;
                let (from, to) = (left.max(start), right.min((x + 1) as f32));
                if to > from {
                    let part = dy * (to - from) / span;
                    let middle = (from + to) / 2.0 - start;
                    line[x][lane] += part * (1.0 - middle);
                    line[x + 1][lane] += part * middle;
                }
                x += 1;
            }
            last = x.min(self.width + 1);
        }
        let touched = &mut self.touched[strip];
        *touched = (touched.0.min(first.min(last)), touched.1.max(last));
    }

    /// The text on paper: the box of the ink with a margin on each side. The canvas is clean again afterwards.
    pub fn set(&mut self, level: Level, margin: usize, paper: f64, ink: f64, sheet: &mut Sheet) {
        level.run(Set {
            ink: self,
            margin,
            paper,
            color: ink,
            sheet,
        });
    }
}

fn pieces(square: f32) -> u32 {
    (square.sqrt().ceil() as u32).clamp(1, 256)
}

/// A canvas of paper with ink somewhere on it. Only the part with ink is stored, with paper around it: eight columns on each
/// side and four rows above and below. Places are given as on the whole canvas.
#[derive(Default)]
pub struct Sheet {
    pub width: usize,
    pub height: usize,
    pub paper: f32,
    /// outside of these columns and rows everything is exactly paper
    pub left: usize,
    pub right: usize,
    pub top: usize,
    pub bottom: usize,
    pub values: Vec<f32>,
    pub stride: usize,
    /// where the stored part begins on the canvas (it may begin before it)
    pub x0: i32,
    pub y0: i32,
}

impl Sheet {
    /// The place of a pixel in `values`; the pixel lies on the stored part.
    #[inline(always)]
    pub fn at(&self, x: i32, y: i32) -> usize {
        (y - self.y0) as usize * self.stride + (x - self.x0) as usize
    }

    #[inline(always)]
    pub fn pixel(&self, x: usize, y: usize) -> f32 {
        if (self.left..self.right).contains(&x) && (self.top..self.bottom).contains(&y) {
            self.values[self.at(x as i32, y as i32)]
        } else {
            self.paper
        }
    }

    /// The darkest (thicker ink) or the lightest (thinner ink) of each neighbourhood of 3 × 3.
    pub fn filter(&mut self, level: Level, thicker: bool, spare: &mut Vec<f32>) {
        level.run(Filter {
            sheet: self,
            thicker,
            spare,
        });
    }
}

struct Set<'a> {
    ink: &'a mut Ink,
    margin: usize,
    paper: f64,
    color: f64,
    sheet: &'a mut Sheet,
}

impl Job for Set<'_> {
    type Out = ();

    #[inline(always)]
    fn run<L: Lanes>(self, l: L) {
        let Set {
            ink,
            margin,
            paper,
            color,
            sheet,
        } = self;
        let (width, height) = (ink.width, ink.height);
        let used = |t: &(usize, usize)| t.0 <= t.1;
        let first = ink.touched.iter().position(used).unwrap_or(0);
        let last = ink.touched.iter().rposition(used).unwrap_or(0);
        let lo = ink.touched.iter().map(|t| t.0).min().unwrap_or(0).min(width);
        // the stored part in places of the coverage: rows of the used strips, columns from `lo` to the right edge
        let (rows, stride) = ((last - first + 1) * 8, (width - lo + 24).next_multiple_of(8));
        sheet.stride = stride;
        sheet.values.clear();
        sheet.values.resize((rows + 8) * stride, paper as f32);
        let (start_x, start_y) = (lo as i32 - 8, first as i32 * 8 - 4);

        let (visible, plain) = (l.splat(VISIBLE), l.splat(paper as f32));
        let (base, difference) = (l.splat_d(paper), l.splat_d(color - paper));
        let one = l.splat(1.0);
        let mut left = usize::MAX;
        let mut right = 0;
        let (mut top, mut bottom) = (usize::MAX, 0);
        let (mut inked_top, mut inked_bottom) = (usize::MAX, 0);
        let mut inked_right = 0;
        // what is left of the running sums behind the last glyph of a row is not exactly zero: a trace of ink up to the edge
        let mut traces = std::mem::take(&mut ink.traces);
        traces.clear();
        for strip in first..=last {
            let (from, to) = ink.touched[strip];
            if from > to {
                traces.push([paper as f32; 8]);
                continue;
            }
            let area = &mut ink.area[strip * ink.stride..][..ink.stride];
            let rows = (strip - first) * 8 + 4;
            let mut sum = l.splat(0.0);
            let (mut visible_rows, mut inked_rows) = (0, 0);
            for start in (from..(to + 1).min(width)).step_by(8) {
                let mut block = [plain; 8];
                for (x, value) in (start..(to + 1).min(width)).zip(&mut block) {
                    sum = l.add(sum, l.load(&area[x]));
                    let coverage = l.min(one, l.abs(sum));
                    *value = l.to_f(l.add_d(base, l.mul_d(difference, l.to_d(coverage))));
                    let seen = l.above(coverage, visible);
                    if seen != 0 {
                        visible_rows |= seen;
                        (left, right) = (left.min(x), right.max(x));
                    }
                    inked_rows |= l.above(plain, *value);
                }
                for (row, values) in l.transpose(block).into_iter().enumerate() {
                    let at = (rows + row) * stride + start - lo + 8;
                    l.store(
                        values,
                        (&mut sheet.values[at..at + 8]).try_into().expect("eight values"),
                    );
                }
            }
            area[from..=to].fill([0.0; 8]);
            let coverage = l.min(one, l.abs(sum));
            let trace = l.to_f(l.add_d(base, l.mul_d(difference, l.to_d(coverage))));
            let traced = l.above(plain, trace);
            let mut values = [0.0; 8];
            l.store(trace, &mut values);
            traces.push(values);
            if to + 1 < width {
                let seen = l.above(coverage, visible);
                if seen != 0 {
                    visible_rows |= seen;
                    left = left.min(to + 1);
                    right = width - 1;
                }
                if traced != 0 {
                    inked_rows |= traced;
                    inked_right = width;
                }
            }
            inked_right = inked_right.max((to + 1).min(width));
            let bounds = |mask: u32| {
                (
                    strip * 8 + mask.trailing_zeros() as usize,
                    strip * 8 + 7 - (mask << 24).leading_zeros() as usize,
                )
            };
            if visible_rows != 0 {
                let (a, b) = bounds(visible_rows);
                (top, bottom) = (top.min(a), bottom.max(b));
            }
            if inked_rows != 0 {
                let (a, b) = bounds(inked_rows);
                (inked_top, inked_bottom) = (inked_top.min(a), inked_bottom.max(b + 1));
            }
        }
        if left > right {
            // nothing to see
            (left, right) = (0, margin.min(width - 1));
            (top, bottom) = (0, margin.min(height - 1));
        }

        // the traces up to the right edge of the canvas, which is known only now
        let end = (right + 1 + margin).min(width);
        for (strip, trace) in (first..=last).zip(&traces) {
            let from = match ink.touched[strip] {
                (from, to) if from <= to => to + 1,
                _ => continue,
            };
            for (row, &value) in trace.iter().enumerate() {
                if value != paper as f32 && from < end {
                    let line = ((strip - first) * 8 + 4 + row) * stride + 8;
                    sheet.values[line + from - lo..line + end - lo].fill(value);
                }
            }
        }
        ink.traces = traces;

        // from places of the coverage to places of the canvas
        let (dx, dy) = (margin as i32 - left as i32, margin as i32 - top as i32);
        sheet.width = right - left + 1 + 2 * margin;
        sheet.height = bottom - top + 1 + 2 * margin;
        sheet.paper = paper as f32;
        (sheet.x0, sheet.y0) = (start_x + dx, start_y + dy);
        let on = |v: usize, d: i32, size: usize| (v as i32 + d).clamp(0, size as i32) as usize;
        sheet.left = on(lo, dx, sheet.width);
        sheet.right = on(inked_right.min(end), dx, sheet.width);
        sheet.top = on(inked_top.min(height), dy, sheet.height);
        sheet.bottom = on(inked_bottom.min(height), dy, sheet.height);
        if sheet.left >= sheet.right || sheet.top >= sheet.bottom {
            (sheet.left, sheet.right, sheet.top, sheet.bottom) = (0, 0, 0, 0);
        }
    }
}

struct Filter<'a> {
    sheet: &'a mut Sheet,
    thicker: bool,
    spare: &'a mut Vec<f32>,
}

impl Job for Filter<'_> {
    type Out = ();

    #[inline(always)]
    fn run<L: Lanes>(self, l: L) {
        let Filter { sheet, thicker, spare } = self;
        if sheet.left >= sheet.right || sheet.top >= sheet.bottom {
            return;
        }
        let pick = |a, b| if thicker { l.min(a, b) } else { l.max(a, b) };
        let load = |v: &[f32], at: usize| l.load(v[at..at + 8].try_into().expect("eight values"));
        // the picture repeats its last column and row beyond its edges
        let columns = (sheet.left as i32 - 1).max(0)..(sheet.right as i32 + 1).min(sheet.width as i32);
        let rows = (sheet.top as i32 - 1).max(0)..(sheet.bottom as i32 + 1).min(sheet.height as i32);
        for y in sheet.top as i32..sheet.bottom as i32 {
            if sheet.left == 0 {
                let at = sheet.at(0, y);
                sheet.values[at - 1] = sheet.values[at];
            }
            if sheet.right == sheet.width {
                let at = sheet.at(sheet.width as i32, y);
                sheet.values[at] = sheet.values[at - 1];
            }
        }
        spare.clear();
        spare.resize(sheet.values.len(), sheet.paper);
        for y in sheet.top as i32..sheet.bottom as i32 {
            for x in columns.clone().step_by(8) {
                let at = sheet.at(x, y);
                let v = pick(
                    load(&sheet.values, at),
                    pick(load(&sheet.values, at - 1), load(&sheet.values, at + 1)),
                );
                l.store(v, (&mut spare[at..at + 8]).try_into().expect("eight values"));
            }
        }
        let last = sheet.height as i32 - 1;
        for y in rows.clone() {
            let (up, down) = ((y - 1).max(0), (y + 1).min(last));
            for x in columns.clone().step_by(8) {
                let at = |y: i32| load(spare, sheet.at(x, y));
                let v = pick(at(y), pick(at(up), at(down)));
                let at = sheet.at(x, y);
                l.store(v, (&mut sheet.values[at..at + 8]).try_into().expect("eight values"));
            }
        }
        // whole registers were stored: beyond the canvas nothing is ever read, inside of it they stored paper
        (sheet.left, sheet.right) = (columns.start as usize, columns.end as usize);
        (sheet.top, sheet.bottom) = (rows.start as usize, rows.end as usize);
    }
}
