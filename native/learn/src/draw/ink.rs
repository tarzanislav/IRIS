//! The text set in a font: outlines filled with exact coverage, then paper and ink. Every edge adds, to each pixel it crosses,
//! the signed area it leaves to its right within that pixel (and the rest of its height to the next one); the running sum
//! along a row is then how much of each pixel lies inside the outlines. The same arithmetic as `Rasterizer.cs`.
//!
//! Areas are kept in strips of eight rows, the eight values of a column side by side, so that eight running sums go at once;
//! and only the part of the picture where something was drawn is ever computed, stored or cleaned.

use std::array::from_fn;
use std::hint::select_unpredictable;
use std::sync::LazyLock;

use super::lanes::{Job, Lanes, Level};
use super::outline::{Between, Curve, Curves, Outline, Place};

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
    points: Points,
    edges: Vec<Edge>,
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
    pub fn draw(&mut self, level: Level, outline: &Outline, x: f32, y: f32, scale: f32) {
        let Some(((x0, y0), (x1, y1))) = outline.bounds() else {
            return;
        };
        // a little more than what the edges can touch: the sums are the same, some are only computed for nothing
        let (left, right) = (x + x0 * scale - 1.0, x + x1 * scale + 1.0);
        let (top, bottom) = (y - y1 * scale - 1.0, y - y0 * scale + 1.0);
        let columns = (
            (left as usize).min(self.width),
            (right as usize + 1).min(self.width + 1),
        );
        let strips = top as usize / 8..(bottom as usize / 8 + 1).min(self.touched.len());
        for touched in self.touched.get_mut(strips).unwrap_or_default() {
            *touched = (touched.0.min(columns.0), touched.1.max(columns.1));
        }
        let inside = left >= 0.0 && right <= self.width as f32 && top >= 0.0 && bottom <= self.height as f32;
        let (curves, place) = (outline.curves(), Scaled { x, y, scale });
        level.run(Trace {
            ink: self,
            curves,
            place,
            inside,
        });
    }

    /// Adds edges that lie on the canvas. There is one loop for all rows of all edges: most edges end after a row or two, and a loop
    /// for each would make the processor guess wrong at every end.
    #[inline(always)]
    fn edges(&mut self, edges: &[Edge]) {
        let area = self.area.as_flattened_mut();
        let (mut i, mut row, mut top) = (0, edges[0].row, edges[0].y0);
        while i + 1 < edges.len() {
            let edge = &edges[i];
            let below = (row + 1) as f32;
            let last = edge.y1 <= below;
            let bottom = select_unpredictable(last, edge.y1, below);
            let a = edge.x0 + (top - edge.y0) * edge.slope;
            let b = edge.x0 + (bottom - edge.y0) * edge.slope;
            let line = (row as usize / 8 * self.stride) * 8 + row as usize % 8;
            cells(area, line, a, b, (bottom - top) * edge.direction);
            i += usize::from(last);
            let next = &edges[i];
            row = select_unpredictable(last, next.row, row + 1);
            top = select_unpredictable(last, next.y0, below);
        }
    }

    /// An edge that may lie anywhere. What lies left of the canvas covers the row from its first pixel, what lies right of it
    /// nothing.
    #[cold]
    fn edge_anywhere(&mut self, from: Place, to: Place) {
        if from.1 == to.1 || (from.0 + from.1 + to.0 + to.1).is_nan() {
            return;
        }
        let (direction, (x0, y0), (x1, y1)) = if from.1 > to.1 {
            (-1.0, to, from)
        } else {
            (1.0, from, to)
        };
        let slope = (x1 - x0) / (y1 - y0);
        let width = self.width as f32;
        for row in y0.max(0.0) as usize..(y1.ceil().max(0.0) as usize).min(self.height) {
            let (top, bottom) = (y0.max(row as f32), y1.min((row + 1) as f32));
            if bottom <= top {
                continue;
            }
            let (a, b) = (x0 + (top - y0) * slope, x0 + (bottom - y0) * slope);
            let dy = (bottom - top) * direction;
            let (left, right) = (a.min(b), a.max(b));
            let span = right - left;
            let line = row / 8 * self.stride;
            let mut add = |x: usize, part: f32| self.area[line + x][row % 8] += part;
            if span < 1e-6 {
                let x = left.clamp(0.0, width);
                let middle = x - (x as usize) as f32;
                add(x as usize, dy * (1.0 - middle));
                add(x as usize + 1, dy * middle);
                continue;
            }
            if left < 0.0 {
                add(0, dy * (right.min(0.0) - left) / span);
            }
            let (left, right) = (left.max(0.0), right.min(width));
            for x in left as usize..right.max(0.0).ceil() as usize {
                let start = x as f32;
                let (from, to) = (left.max(start), right.min((x + 1) as f32));
                if to > from {
                    let part = dy * (to - from) / span;
                    let middle = (from + to) / 2.0 - start;
                    add(x, part * (1.0 - middle));
                    add(x + 1, part * middle);
                }
            }
        }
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

/// From font units to pixels.
#[derive(Clone, Copy)]
struct Scaled {
    x: f32,
    y: f32,
    scale: f32,
}

impl Scaled {
    #[inline(always)]
    fn at(self, p: Place) -> Place {
        (self.x + p.0 * self.scale, self.y - p.1 * self.scale)
    }

    #[inline(always)]
    fn between(self, (a, b): Between) -> Place {
        let (a, b) = (self.at(a), self.at(b));
        ((a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0)
    }
}

/// An edge from the top down; places inside the canvas.
#[derive(Clone, Copy, Default)]
struct Edge {
    x0: f32,
    y0: f32,
    y1: f32,
    slope: f32,
    /// 1 = it went down, −1 = up
    direction: f32,
    /// the first row
    row: u32,
}

/// Adds the part of an edge inside one row, from x = a to x = b, of the height `dy` with its sign, split at the borders of pixels.
/// `line` is the place of the row in the first column.
#[inline(always)]
fn cells(area: &mut [f32], line: usize, a: f32, b: f32, dy: f32) {
    let (left, right) = (if a < b { a } else { b }, if a < b { b } else { a });
    let span = right - left;
    let first = left as i32;
    let start = first as f32;
    let end = start + 1.0;
    let mut place = line + 8 * first as usize;
    // a part without a width keeps its whole height in one pixel
    let upright = span < 1e-6;
    if right <= end + 1.0 || upright {
        // Nearly always one pixel or two. Both are computed every time – a second one without a width adds zeros.
        let border = if right < end { right } else { end };
        let width = select_unpredictable(upright, 1.0, border - left);
        let ends = select_unpredictable(upright, left + left, left + border);
        let more = select_unpredictable(upright, 0.0, right - border);
        let span = select_unpredictable(upright, 1.0, span);
        let (part, next) = (dy * width / span, dy * more / span);
        let (middle, next_middle) = (ends * 0.5 - start, (end + right) * 0.5 - end);
        if let Some(places) = area.get_mut(place..place + 17) {
            places[0] += part * (1.0 - middle);
            places[8] = places[8] + part * middle + next * (1.0 - next_middle);
            places[16] += next * next_middle;
        }
        return;
    }
    let (mut x, mut from) = (first, left);
    while (x as f32) < right {
        let end = (x + 1) as f32;
        let to = if right < end { right } else { end };
        let part = dy * (to - from) / span;
        let middle = (from + to) * 0.5 - x as f32;
        if let Some(places) = area.get_mut(place..place + 9) {
            places[0] += part * (1.0 - middle);
            places[8] += part * middle;
        }
        (place, x, from) = (place + 8, x + 1, end);
    }
}

/// Lines that replace a curve at most.
const PIECES: usize = 256;

/// Draws the contours of a glyph: curves into points, points into edges, edges into areas.
struct Trace<'a> {
    ink: &'a mut Ink,
    curves: &'a Curves,
    place: Scaled,
    /// all of it lies on the canvas
    inside: bool,
}

/// How much of the start, of the control points and of the end is in each point of a curve cut into `i` lines, for the first eight
/// points: `[i][which]`. A curve of a letter hardly ever needs more.
struct Shares {
    quadratic: [[[f32; 8]; 3]; 9],
    cubic: [[[f32; 8]; 4]; 9],
}

fn quadratic_shares(i: usize, pieces: usize) -> [f32; 3] {
    let t = i as f32 / pieces as f32;
    let u = 1.0 - t;
    [u * u, 2.0 * u * t, t * t]
}

fn cubic_shares(i: usize, pieces: usize) -> [f32; 4] {
    let t = i as f32 / pieces as f32;
    let u = 1.0 - t;
    [u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t]
}

static SHARES: LazyLock<Shares> = LazyLock::new(|| Shares {
    quadratic: from_fn(|n| from_fn(|which| from_fn(|i| quadratic_shares(i + 1, n.max(1))[which]))),
    cubic: from_fn(|n| from_fn(|which| from_fn(|i| cubic_shares(i + 1, n.max(1))[which]))),
});

/// How many lines replace a curve that bends this much, so that they are nowhere farther from it than the tolerance.
#[inline(always)]
fn pieces(square: f32) -> usize {
    let root = square.sqrt();
    let whole = root as u32;
    (whole.saturating_add(u32::from(whole as f32 != root))).clamp(1, PIECES as u32) as usize
}

#[inline(always)]
fn bend(a: Place, b: Place, c: Place) -> f32 {
    (a.0 - 2.0 * b.0 + c.0).abs() + (a.1 - 2.0 * b.1 + c.1).abs()
}

/// The points of the contours of a glyph; the arrays are longer than there are points.
#[derive(Default)]
struct Points {
    x: Vec<f32>,
    y: Vec<f32>,
    count: usize,
    /// the first point of each contour, at last the number of the points
    starts: Vec<usize>,
}

impl Points {
    /// Adds the points of a curve through `corners` (start, control points, end) cut into `pieces` lines.
    #[inline(always)]
    fn add<L: Lanes, const N: usize>(
        &mut self,
        l: L,
        corners: [Place; N],
        pieces: usize,
        shares: &[[[f32; 8]; N]; 9],
        share: fn(usize, usize) -> [f32; N],
    ) {
        self.make_room();
        if let Some(shares) = shares.get(pieces) {
            let at = |of: fn(Place) -> f32| {
                let part = |i: usize| l.mul(l.load(&shares[i]), l.splat(of(corners[i])));
                (1..N).fold(part(0), |sum, i| l.add(sum, part(i)))
            };
            l.store(at(|p| p.0), eight_mut(&mut self.x, self.count));
            l.store(at(|p| p.1), eight_mut(&mut self.y, self.count));
        } else {
            for i in 1..=pieces {
                let shares = share(i, pieces);
                let at = |of: fn(Place) -> f32| {
                    (1..N).fold(shares[0] * of(corners[0]), |sum, i| sum + shares[i] * of(corners[i]))
                };
                self.x[self.count + i - 1] = at(|p| p.0);
                self.y[self.count + i - 1] = at(|p| p.1);
            }
        }
        self.count += pieces;
    }

    #[inline(always)]
    fn make_room(&mut self) {
        let size = self.count + PIECES + 16;
        if self.x.len() < size {
            self.x.resize(2 * size, 0.0);
            self.y.resize(2 * size, 0.0);
        }
    }

    /// The first point of a contour.
    #[inline(always)]
    fn begin(&mut self, p: Place) {
        self.make_room();
        self.starts.push(self.count);
        (self.x[self.count], self.y[self.count]) = p;
        self.count += 1;
    }

    /// The edges between the points that are not horizontal, and one more after them that has no meaning.
    #[inline(always)]
    fn edges<L: Lanes>(&self, l: L, edges: &mut Vec<Edge>) {
        let count = self.count.saturating_sub(1);
        edges.resize(count.next_multiple_of(8) + 1, Edge::default());
        let mut kept = 0;
        let mut starts = self.starts.iter().skip(1);
        let mut next_start = starts.next().copied().unwrap_or(0);
        for i in (0..count).step_by(8) {
            let (x, y): (&[f32; 9], &[f32; 9]) = (nine(&self.x, i), nine(&self.y, i));
            let difference = |v: &[f32; 9]| l.sub(l.load(eight(v, 1)), l.load(eight(v, 0)));
            let mut slopes = [0.0; 8];
            l.store(l.div(difference(x), difference(y)), &mut slopes);
            for k in 0..(count - i).min(8) {
                let up = y[k] > y[k + 1];
                let y0 = select_unpredictable(up, y[k + 1], y[k]);
                // a horizontal edge is written over by the next one
                edges[kept] = Edge {
                    x0: select_unpredictable(up, x[k + 1], x[k]),
                    y0,
                    y1: select_unpredictable(up, y[k], y[k + 1]),
                    slope: slopes[k],
                    direction: select_unpredictable(up, -1.0, 1.0),
                    row: y0 as u32,
                };
                // from the end of a contour to the start of the next one there is no edge
                let gap = i + k + 1 == next_start;
                if gap {
                    next_start = starts.next().copied().unwrap_or(0);
                }
                kept += usize::from((y[k] != y[k + 1]) & !gap);
            }
        }
        edges.truncate(kept + 1);
    }
}

#[inline(always)]
fn nine(values: &[f32], at: usize) -> &[f32; 9] {
    values[at..at + 9].try_into().expect("nine values")
}

#[inline(always)]
fn eight(values: &[f32], at: usize) -> &[f32; 8] {
    values[at..at + 8].try_into().expect("eight values")
}

#[inline(always)]
fn eight_mut(values: &mut [f32], at: usize) -> &mut [f32; 8] {
    (&mut values[at..at + 8]).try_into().expect("eight values")
}

impl Job for Trace<'_> {
    type Out = ();

    #[inline(always)]
    fn run<L: Lanes>(self, l: L) {
        let shares = &*SHARES;
        match self.curves {
            Curves::Quadratic(curves) => {
                let bend = |[from, c, to]: [Place; 3]| bend(from, c, to) / (4.0 * TOLERANCE);
                let corners = |from, [c]: [Place; 1], to| [from, c, to];
                trace(
                    l,
                    self.ink,
                    curves,
                    self.place,
                    self.inside,
                    corners,
                    |points, corners| {
                        points.add(l, corners, pieces(bend(corners)), &shares.quadratic, quadratic_shares);
                    },
                );
            }
            Curves::Cubic(curves) => {
                let bend =
                    |[from, c, d, to]: [Place; 4]| 3.0 * bend(from, c, d).max(bend(c, d, to)) / (4.0 * TOLERANCE);
                let corners = |from, [c, d]: [Place; 2], to| [from, c, d, to];
                trace(
                    l,
                    self.ink,
                    curves,
                    self.place,
                    self.inside,
                    corners,
                    |points, corners| {
                        points.add(l, corners, pieces(bend(corners)), &shares.cubic, cubic_shares);
                    },
                );
            }
        }
    }
}

#[inline(always)]
fn trace<L: Lanes, const CONTROLS: usize, const CORNERS: usize>(
    l: L,
    ink: &mut Ink,
    curves: &[Curve<CONTROLS>],
    place: Scaled,
    inside: bool,
    corners: impl Fn(Place, [Place; CONTROLS], Place) -> [Place; CORNERS],
    add: impl Fn(&mut Points, [Place; CORNERS]),
) {
    let mut points = std::mem::take(&mut ink.points);
    let mut edges = std::mem::take(&mut ink.edges);
    points.count = 0;
    let mut now = (0.0, 0.0);
    for curve in curves {
        let end = place.between(curve.end);
        if curve.begins {
            points.begin(end);
        } else {
            // the last point of a curve is its end, exactly
            add(&mut points, corners(now, curve.controls.map(|c| place.at(c)), end));
        }
        now = end;
    }
    points.starts.push(points.count);
    if inside {
        points.edges(l, &mut edges);
        ink.edges(&edges);
    } else {
        for i in 1..points.count {
            if !points.starts.contains(&i) {
                ink.edge_anywhere((points.x[i - 1], points.y[i - 1]), (points.x[i], points.y[i]));
            }
        }
    }
    points.starts.clear();
    (ink.points, ink.edges) = (points, edges);
}

/// A canvas of paper with ink somewhere on it. Only the part with ink is stored, with paper around it: sixteen columns on each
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
        let (rows, stride) = ((last - first + 1) * 8, (width - lo + 40).next_multiple_of(8));
        sheet.stride = stride;
        sheet.values.clear();
        sheet.values.resize((rows + 8) * stride, paper as f32);
        let (start_x, start_y) = (lo as i32 - 16, first as i32 * 8 - 4);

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
                    let at = (rows + row) * stride + start - lo + 16;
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
                    let line = ((strip - first) * 8 + 4 + row) * stride + 16;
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
