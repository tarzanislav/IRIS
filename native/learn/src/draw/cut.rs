//! The last two steps: the line is cut out of the picture the way the line finder does it, and scaled to the height of the
//! reader, as ink from 0 (white) to 1 (black).

use super::lanes::{Job, Lanes};
use super::picture::{Gray, Weights};
use super::random::Random;

/// A part of a picture.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Frame {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

/// Finds the box of what is darker than the mean by more than 30.
struct Dark<'a> {
    picture: &'a Gray,
    /// for each column whether something in it is dark
    columns: &'a mut Vec<u8>,
}

impl Job for Dark<'_> {
    type Out = Option<(usize, usize, usize, usize)>;

    #[inline(always)]
    fn run<L: Lanes>(self, _: L) -> Self::Out {
        let Dark { picture, columns } = self;
        let rows = || (0..picture.height).map(|y| picture.row(y));
        let sum: u64 = rows().map(|row| row.iter().map(|&v| u64::from(v)).sum::<u64>()).sum();
        let mean = sum as f64 / (picture.width * picture.height) as f64;
        let limit = u8::try_from(mean as i32 - 30).ok()?;
        columns.clear();
        columns.resize(picture.width, 0);
        let (mut top, mut bottom) = (None, 0);
        for (y, row) in rows().enumerate() {
            let mut any = 0;
            for (column, &v) in columns.iter_mut().zip(row) {
                let dark = u8::from(v < limit);
                *column |= dark;
                any |= dark;
            }
            if any != 0 {
                top.get_or_insert(y);
                bottom = y + 1;
            }
        }
        let left = columns.iter().position(|&c| c != 0)?;
        let right = columns.iter().rposition(|&c| c != 0)? + 1;
        Some((top?, bottom, left, right))
    }
}

/// The box of the dark with a margin of a quarter of its height, each side moved a little at random.
pub fn cut_out(level: super::Level, picture: &Gray, columns: &mut Vec<u8>, r: &mut Random) -> Frame {
    let whole = Frame {
        x: 0,
        y: 0,
        width: picture.width,
        height: picture.height,
    };
    let Some((top, bottom, left, right)) = level.run(Dark { picture, columns }) else {
        return whole;
    };
    let margin = ((bottom - top) / 4).max(2) as i32;
    let mut moved = |at: usize, by: i32, size: usize| {
        let jitter = (f64::from(margin) * (r.unit() * 0.6 - 0.3)) as i32;
        (at as i32 + by + jitter).clamp(0, size as i32) as usize
    };
    let x0 = moved(left, -margin, picture.width);
    let y0 = moved(top, -margin, picture.height);
    let x1 = moved(right, margin, picture.width);
    let y1 = moved(bottom, margin, picture.height);
    if x1 <= x0 || y1 <= y0 {
        return whole;
    }
    Frame {
        x: x0,
        y: y0,
        width: x1 - x0,
        height: y1 - y0,
    }
}

/// Memory of the scaling.
#[derive(Default)]
pub struct ScaleDesk {
    rows: Vec<f32>,
    strip: Vec<[f32; 8]>,
    exact: Vec<f64>,
    across: Weights,
    down: Weights,
}

/// The ink of a part of a picture in another size, row after row.
pub struct Scale<'a> {
    pub picture: &'a Gray,
    pub frame: Frame,
    pub width: usize,
    pub height: usize,
    pub desk: &'a mut ScaleDesk,
}

impl Scale<'_> {
    #[inline(always)]
    fn row(&self, y: usize) -> &[u8] {
        &self.picture.row(self.frame.y + y)[self.frame.x..][..self.frame.width]
    }

    /// The mean of the area one pixel covers, exactly as C# computes it.
    #[inline(never)]
    fn mean(&self, x: usize, y: usize, (w, h): (f64, f64)) -> f32 {
        let (x0, y0) = (x as f64 * w, y as f64 * h);
        let (mut sum, mut area) = (0.0, 0.0);
        for y in y0 as usize..self.frame.height.min((y0 + h).ceil() as usize) {
            let part = ((y + 1) as f64).min(y0 + h) - (y as f64).max(y0);
            let row = self.row(y);
            let end = self.frame.width.min((x0 + w).ceil() as usize);
            for (x, &v) in row.iter().enumerate().take(end).skip(x0 as usize) {
                let part = (((x + 1) as f64).min(x0 + w) - (x as f64).max(x0)) * part;
                sum += part * f64::from(v);
                area += part;
            }
        }
        (sum / area).round_ties_even().clamp(0.0, 255.0) as f32
    }
}

impl Job for Scale<'_> {
    type Out = Vec<f32>;

    #[inline(always)]
    fn run<L: Lanes>(mut self, l: L) -> Vec<f32> {
        let scale = (
            self.frame.width as f64 / self.width as f64,
            self.frame.height as f64 / self.height as f64,
        );
        if scale.0 >= 1.0 && scale.1 >= 1.0 {
            self.shrink(l, scale)
        } else {
            self.grow(scale)
        }
    }
}

impl Scale<'_> {
    /// Means of areas. They are computed in floats, rows first, and rounded; the few that come so near to a half that the last
    /// bits could decide are computed again as C# does it, so all are the same.
    #[inline(always)]
    fn shrink<L: Lanes>(&mut self, l: L, scale: (f64, f64)) -> Vec<f32> {
        let (width, height) = (self.width, self.height);
        let stride = self.frame.width.next_multiple_of(8);
        let mut desk = std::mem::take(self.desk);
        desk.across.set(self.frame.width, width);
        desk.down.set(self.frame.height, height);
        let (rows, strip) = (&mut desk.rows, &mut desk.strip);
        rows.resize(height.next_multiple_of(8) * stride, 0.0);
        for (y, target) in rows.chunks_exact_mut(stride).take(height).enumerate() {
            let (first, weights) = desk.down.of(y);
            // all rows of the picture that make a part of this one are read together
            for (x, target) in target.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                let mut sum = l.splat(0.0);
                for (k, &weight) in weights.iter().enumerate() {
                    let at = (self.frame.y + first + k) * self.picture.stride + self.frame.x + 8 * x;
                    // the row ends sooner than the last eight: what is behind it has no meaning and is never used
                    let v = self.picture.pixels.get(at..at + 8).and_then(|v| v.try_into().ok());
                    sum = l.add(sum, l.mul(l.splat(weight), l.widen(v.unwrap_or(&[0; 8]))));
                }
                l.store(sum, target);
            }
        }
        // every weight, product and sum is off by at most 2⁻²⁴ of 255: a weight and a product in each direction, and the sums
        let steps = scale.0.ceil() + scale.1.ceil() + 8.0;
        let doubt = l.splat((0.5 - 255.0 * steps * f64::from(f32::EPSILON) / 2.0) as f32);
        let (white, one) = (l.splat(255.0), l.splat(1.0));
        strip.resize(stride, [0.0; 8]);
        let mut ink = vec![0.0; width * height];
        for (band, rows) in rows.chunks_exact(8 * stride).enumerate() {
            for x in (0..stride).step_by(8) {
                let at = |i: usize| l.load(rows[i * stride + x..][..8].try_into().expect("eight values"));
                let block = l.transpose(std::array::from_fn(at));
                for (value, column) in block.into_iter().zip(&mut strip[x..x + 8]) {
                    l.store(value, column);
                }
            }
            for x in (0..width).step_by(8) {
                let mut block = [one; 8];
                for (x, value) in (x..width).zip(&mut block) {
                    let (first, weights) = desk.across.of(x);
                    let mut sum = l.splat(0.0);
                    for (column, &weight) in strip[first..].iter().zip(weights) {
                        sum = l.add(sum, l.mul(l.splat(weight), l.load(column)));
                    }
                    let mut whole = l.round(sum);
                    let mut unsure = l.above(l.abs(l.sub(sum, whole)), doubt);
                    if unsure != 0 {
                        let mut values = [0.0; 8];
                        l.store(whole, &mut values);
                        while unsure != 0 {
                            let i = unsure.trailing_zeros() as usize;
                            if 8 * band + i < height {
                                values[i] = self.mean(x, 8 * band + i, scale);
                            }
                            unsure &= unsure - 1;
                        }
                        whole = l.load(&values);
                    }
                    *value = l.sub(one, l.div(whole, white));
                }
                let mut values = [[0.0; 8]; 8];
                for (value, row) in l.transpose(block).into_iter().zip(&mut values) {
                    l.store(value, row);
                }
                let count = (width - x).min(8);
                for (row, values) in ink[8 * band * width..].chunks_exact_mut(width).zip(&values) {
                    row[x..x + count].copy_from_slice(&values[..count]);
                }
            }
        }
        *self.desk = desk;
        ink
    }

    /// Between the four neighbours, in doubles as in C#: every row of the source is first stretched to the new width.
    #[inline(always)]
    fn grow(&mut self, scale: (f64, f64)) -> Vec<f32> {
        let (width, height) = (self.width, self.height);
        let place = |t: usize, scale: f64, source: usize| {
            let at = ((t as f64 + 0.5) * scale - 0.5).clamp(0.0, (source - 1) as f64);
            let first = at as usize;
            (first, (first + 1).min(source - 1), at - first as f64)
        };
        let across: Vec<_> = (0..width).map(|x| place(x, scale.0, self.frame.width)).collect();
        let mut stretched = std::mem::take(&mut self.desk.exact);
        stretched.clear();
        for y in 0..self.frame.height {
            let row = self.row(y);
            let pixel = |i: usize| f64::from(row[i]);
            stretched.extend(across.iter().map(|&(a, b, f)| pixel(a) * (1.0 - f) + pixel(b) * f));
        }
        let mut ink = Vec::with_capacity(width * height);
        for y in 0..height {
            let (a, b, f) = place(y, scale.1, self.frame.height);
            let row = |y: usize| &stretched[y * width..][..width];
            let mixed = row(a).iter().zip(row(b)).map(|(a, b)| a * (1.0 - f) + b * f);
            // the last bits of a number of this size are its whole part, rounded to the nearest even
            let whole = mixed.map(|v| (v + 6_755_399_441_055_744.0).to_bits() as u8);
            ink.extend(whole.map(|v| 1.0 - f32::from(v) / 255.0));
        }
        self.desk.exact = stretched;
        ink
    }
}
