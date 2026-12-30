//! The first convolution of the reader: 3 × 3, padding 1, one input channel (the picture of the line). It has the largest
//! map of all, and it is so cheap to compute that writing the map to memory and reading it again would take longer. So the
//! map never exists as a whole: a few pixels of it at a time are computed in the first cache, on the way there and once
//! more on the way back.
//!
//! What learning needs to know of the whole map follows from the picture alone. With the sums s = Σ q of all the 3 × 3
//! neighbourhoods q of the picture and their products G = Σ q qᵀ, a filter w has the mean w·s / n and the mean square
//! wᵀ G w / n; and as the gradient of the map is `scale · v + base + slope · w·q` (see [`Slopes`]), the gradient of the
//! filter is `scale · Σ v q + base · s + slope · G w`, for which only the gradient v from above must be summed.

use super::lanes::{dispatch, Kernel, Lanes};
use super::norm::{each_vector, sum_of_parts, taps, Moments, Normal, Slopes, Windows};
use super::{share, with_scratch, ConvParameters, KernelPath, Level, Shared};

/// Values of a neighbourhood.
const TAPS: usize = 9;
/// Pixels of a row computed at a time (a multiple of the width of any usual window of the pooling).
const STRETCH: usize = 32;

/// Whether a layer is such a first convolution.
pub(super) fn fits(p: &ConvParameters, pad: usize, pool: (usize, usize)) -> bool {
    p.inputs == 1 && p.kernel == (3, 3) && pad == 1 && STRETCH.is_multiple_of(pool.1)
}

/// The sum of all neighbourhoods of a picture and the sum of their products.
pub(super) struct Neighbours {
    pixels: usize,
    sum: [f64; TAPS],
    products: [[f64; TAPS]; TAPS],
}

/// One line of the picture in double with zeros around it.
struct Padded {
    values: Vec<f64>,
    width: usize,
}

/// Zeros at each side of a padded row.
const SIDE: usize = 2;

impl Padded {
    fn new(x: &[f32], width: usize) -> Self {
        let mut values = Vec::with_capacity(x.len() / width * (width + 2 * SIDE));
        for row in x.chunks_exact(width) {
            values.extend([0.0; SIDE]);
            values.extend(row.iter().map(|&v| f64::from(v)));
            values.extend([0.0; SIDE]);
        }
        Self { values, width }
    }

    /// The row with its zeros.
    fn row(&self, y: usize) -> &[f64] {
        let stride = self.width + 2 * SIDE;
        &self.values[y * stride..(y + 1) * stride]
    }
}

/// Σ a · b, eight sums side by side.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut sums = [0.0; 8];
    let (a, a_rest) = a.as_chunks::<8>();
    let (b, b_rest) = b.as_chunks::<8>();
    for (a, b) in a.iter().zip(b) {
        for i in 0..8 {
            sums[i] += a[i] * b[i];
        }
    }
    let rest: f64 = a_rest.iter().zip(b_rest).map(|(a, b)| a * b).sum();
    sums.iter().sum::<f64>() + rest
}

impl Neighbours {
    pub fn new(x: &[f32], level: &Level) -> Self {
        let lines = iris_core::team::each(level.widths().iter(), |line, &width| {
            let start = level.pixel(line, 0, 0);
            Self::of_line(&x[start..start + level.height() * width], width)
        });
        let mut all = Self {
            pixels: level.pixels(),
            sum: [0.0; TAPS],
            products: [[0.0; TAPS]; TAPS],
        };
        for line in lines {
            for t in 0..TAPS {
                all.sum[t] += line.sum[t];
                for u in 0..TAPS {
                    all.products[t][u] += line.products[t][u];
                }
            }
        }
        all
    }

    /// Two taps give the same product again for every pair of pixels equally far from each other, but for those at the
    /// edges. So the 45 products are 13 sums over the picture, each without what the padding cuts off at its edges.
    fn of_line(x: &[f32], width: usize) -> Self {
        let mut all = Self {
            pixels: x.len(),
            sum: [0.0; TAPS],
            products: [[0.0; TAPS]; TAPS],
        };
        if x.is_empty() {
            return all;
        }
        let height = x.len() / width;
        let line = Padded::new(x, width);
        // whether a pixel of row y (or column) is seen by the tap k of some output pixel
        let seen = |k: usize, y: usize| (k > 0 || y + 1 < height) && (k < 2 || y > 0);
        for y in 0..height {
            let row = line.row(y);
            let sum: f64 = row.iter().sum();
            for ky in (0..3).filter(|&ky| seen(ky, y)) {
                all.sum[3 * ky] += sum - row[SIDE + width - 1];
                all.sum[3 * ky + 1] += sum;
                all.sum[3 * ky + 2] += sum - row[SIDE];
            }
            for dy in 0..3.min(height - y) {
                let other = line.row(y + dy);
                for dx in if dy == 0 { 0..=2 } else { -2..=2isize } {
                    // `other` moved by dx: pixel j of the row belongs to pixel j + dx
                    let from = SIDE.wrapping_add_signed(dx);
                    let other = &other[from..from + width];
                    let row = &row[SIDE..SIDE + width];
                    let sum = dot(row, other);
                    for kx in (0..3usize).filter(|kx| kx.checked_add_signed(dx).is_some_and(|k| k < 3)) {
                        let cut = [row[width - 1] * other[width - 1], 0.0, row[0] * other[0]][kx];
                        for ky in (0..3 - dy).filter(|&ky| seen(ky, y)) {
                            let (t, u) = (3 * ky + kx, 3 * (ky + dy) + kx.wrapping_add_signed(dx));
                            all.products[t][u] += sum - cut;
                        }
                    }
                }
            }
        }
        for t in 0..TAPS {
            for u in 0..t {
                all.products[t][u] = all.products[u][t];
            }
        }
        all
    }

    /// G · w.
    fn times(&self, w: &[f32]) -> [f64; TAPS] {
        self.products
            .map(|row| row.iter().zip(w).map(|(g, &w)| g * f64::from(w)).sum())
    }

    /// The moments of the convolution with the filters [outputs, 9].
    pub fn moments(&self, weight: &[f32]) -> Moments {
        let count = self.pixels.max(1) as f64;
        let dot = |a: &[f64; TAPS], w: &[f32]| a.iter().zip(w).map(|(a, &w)| a * f64::from(w)).sum::<f64>() / count;
        let filters = || weight.as_chunks::<TAPS>().0.iter();
        let mean: Vec<f64> = filters().map(|w| dot(&self.sum, w)).collect();
        let variance = filters().zip(&mean);
        let variance = variance.map(|(w, mean)| (dot(&self.times(w), w) - mean * mean).max(0.0));
        Moments {
            count: self.pixels,
            variance: variance.collect(),
            mean,
        }
    }

    /// Adds the gradient of the filters to `gw`, from Σ v q of every tap and output.
    fn gradient(&self, weight: &[f32], through: &[f64], slopes: &Slopes, gw: &mut [f32]) {
        let outputs = slopes.base.len();
        for (o, (w, gw)) in weight
            .as_chunks::<TAPS>()
            .0
            .iter()
            .zip(gw.as_chunks_mut::<TAPS>().0.iter_mut())
            .enumerate()
        {
            let products = self.times(w);
            let [scale, base, slope] = [&slopes.scale, &slopes.base, &slopes.slope].map(|s| f64::from(s[o]));
            for (tap, gw) in gw.iter_mut().enumerate() {
                *gw += (scale * through[tap * outputs + o] + base * self.sum[tap] + slope * products[tap]) as f32;
            }
        }
    }
}

/// The filters turned to [tap][output], so that one pixel of the picture meets the weights of all outputs in a row.
fn turned(weight: &[f32]) -> Vec<f32> {
    let outputs = weight.len() / TAPS;
    (0..TAPS * outputs)
        .map(|i| weight[i % outputs * TAPS + i / outputs])
        .collect()
}

/// One row of windows of one line, a stretch at a time.
struct Row<'a> {
    x: &'a [f32],
    level: &'a Level,
    /// the turned filters
    w: &'a [f32],
    normal: &'a Normal,
    pool: (usize, usize),
    line: usize,
    y: usize,
    /// windows in the row
    windows: usize,
    /// room for [`Row::room`] values
    scratch: &'a mut [f32],
}

impl Row<'_> {
    /// Values of the scratch: the rows of the picture around the windows with a zero at both ends, a stretch of the map.
    fn room(width: usize, pool: (usize, usize), outputs: usize) -> usize {
        Self::map_at(width, pool) + pool.0 * STRETCH * outputs
    }

    fn map_at(width: usize, pool: (usize, usize)) -> usize {
        ((pool.0 + 2) * (width + 2)).next_multiple_of(16)
    }

    /// Computes the map under the windows and hands on every stretch: the picture's rows around it (from one pixel above
    /// and left), the distance of these rows, the map (rows [`STRETCH`] pixels long), the first window and the windows.
    #[inline(always)]
    unsafe fn stretches<L: Lanes>(&mut self, mut work: impl StretchWork) {
        let outputs = self.normal.channels();
        let width = self.level.widths()[self.line];
        let (high, wide) = self.pool;
        let stride = width + 2;
        let (picture, map) = self.scratch.split_at_mut(Self::map_at(width, self.pool));
        for (i, row) in picture.chunks_exact_mut(stride).take(high + 2).enumerate() {
            row.fill(0.0);
            let y = (self.y * high + i).wrapping_sub(1);
            if y < self.level.height() {
                let start = self.level.pixel(self.line, y, 0);
                row[1..=width].copy_from_slice(&self.x[start..start + width]);
            }
        }
        let map = map.as_mut_ptr();
        for first in (0..self.windows).step_by(STRETCH / wide) {
            let windows = (self.windows - first).min(STRETCH / wide);
            let picture = picture.as_ptr().add(first * wide);
            for row in 0..high {
                let (picture, map) = (picture.add(row * stride), map.add(row * STRETCH * outputs));
                convolve_row::<L>(picture, stride, windows * wide, self.w, map);
            }
            work.stretch::<L>(picture, stride, map, first, windows);
        }
    }

    fn windows<'t>(&self, taps: &'t [usize], count: usize) -> Windows<'t> {
        Windows {
            taps,
            step: self.pool.1 * self.normal.channels(),
            count,
        }
    }
}

/// What is done with a stretch of the map while it is in the cache (see [`Row::stretches`]).
trait StretchWork {
    unsafe fn stretch<L: Lanes>(
        &mut self,
        picture: *const f32,
        stride: usize,
        map: *mut f32,
        first: usize,
        windows: usize,
    );
}

/// `pixels` of the map: for each the nine neighbours times the filters. `picture` is one pixel above and left of the first.
#[inline(always)]
unsafe fn convolve_row<L: Lanes>(picture: *const f32, stride: usize, pixels: usize, w: &[f32], map: *mut f32) {
    /// Vectors of outputs computed together: 32 outputs, as many registers as an old processor can spare.
    const TOGETHER: usize = 32;
    let outputs = w.len() / TAPS;
    let vectors = TOGETHER / L::N;
    let w = w.as_ptr();
    for x in 0..pixels {
        let (picture, map) = (picture.add(x), map.add(x * outputs));
        let mut o = 0;
        while o + TOGETHER <= outputs {
            let mut sums = [L::zero(); TOGETHER];
            for tap in 0..TAPS {
                let value = L::splat(*picture.add(tap / 3 * stride + tap % 3));
                let w = w.add(tap * outputs + o);
                for (i, sum) in sums.iter_mut().enumerate().take(vectors) {
                    *sum = L::mul_add(value, L::load(w.add(i * L::N)), *sum);
                }
            }
            for (i, &sum) in sums.iter().enumerate().take(vectors) {
                L::store(map.add(o + i * L::N), sum);
            }
            o += TOGETHER;
        }
        let (w, map) = (w.add(o), map.add(o));
        each_vector!(L, outputs - o, |k, n| {
            let mut sum = L::zero();
            for tap in 0..TAPS {
                let value = L::splat(*picture.add(tap / 3 * stride + tap % 3));
                sum = L::mul_add(value, L::load_first(w.add(tap * outputs + k), n), sum);
            }
            L::store_first(map.add(k), sum, n);
        });
    }
}

/// The output of the block (after normalization, ReLU and pooling) from the picture x.
#[allow(clippy::too_many_arguments)]
pub(super) fn forward(
    path: KernelPath,
    p: &ConvParameters,
    x: &[f32],
    level: &Level,
    normal: &Normal,
    pool: (usize, usize),
    out: &Level,
    output: &mut [f32],
) {
    struct Forward<'a>(Row<'a>, *mut f32);
    struct Activate<'a>(&'a Normal, Windows<'a>, *mut f32);
    impl Kernel for Forward<'_> {
        #[inline(always)]
        unsafe fn run<L: Lanes>(mut self) {
            let outputs = self.0.normal.channels();
            let taps = taps(self.0.pool, STRETCH * outputs, outputs);
            let work = Activate(self.0.normal, self.0.windows(&taps, 0), self.1);
            self.0.stretches::<L>(work);
        }
    }
    impl StretchWork for Activate<'_> {
        #[inline(always)]
        unsafe fn stretch<L: Lanes>(&mut self, _: *const f32, _: usize, map: *mut f32, first: usize, count: usize) {
            let Self(normal, windows, output) = self;
            let windows = Windows { count, ..*windows };
            normal.activate::<L>(map, windows, output.add(first * normal.channels()));
        }
    }
    let w = turned(&p.weight);
    let outputs = p.outputs;
    assert!(x.len() == level.pixels() && output.len() == out.pixels() * outputs);
    let output = Shared::new(output);
    share(out.rows(), x.len() * TAPS * outputs, |piece| {
        let (line, y) = out.row(piece);
        let windows = out.widths()[line];
        let start = out.pixel(line, y, 0) * outputs;
        // SAFETY: every piece has a row of its own
        let part = unsafe { output.part(start..start + windows * outputs) };
        with_scratch(Row::room(level.widths()[line], pool, outputs), |scratch| {
            let row = Row {
                x,
                level,
                w: &w,
                normal,
                pool,
                line,
                y,
                windows,
                scratch,
            };
            dispatch(path, Forward(row, part.as_mut_ptr()));
        });
    });
}

/// Adds the gradients of all parameters of the block to `g`, from the gradient of its output.
#[allow(clippy::too_many_arguments)]
pub(super) fn backward(
    path: KernelPath,
    p: &ConvParameters,
    x: &[f32],
    level: &Level,
    neighbours: &Neighbours,
    normal: &Normal,
    pool: (usize, usize),
    out: &Level,
    gradient: &[f32],
    g: &mut ConvParameters,
) {
    struct Backward<'a>(Row<'a>, *const f32, *mut f32);
    struct Sum<'a> {
        normal: &'a Normal,
        windows: Windows<'a>,
        rows: usize,
        gradient: *const f32,
        sums: *mut f32,
    }
    impl Kernel for Backward<'_> {
        #[inline(always)]
        unsafe fn run<L: Lanes>(mut self) {
            let outputs = self.0.normal.channels();
            let taps = taps(self.0.pool, STRETCH * outputs, outputs);
            let work = Sum {
                normal: self.0.normal,
                windows: self.0.windows(&taps, 0),
                rows: self.0.pool.0,
                gradient: self.1,
                sums: self.2,
            };
            self.0.stretches::<L>(work);
        }
    }
    impl StretchWork for Sum<'_> {
        #[inline(always)]
        unsafe fn stretch<L: Lanes>(
            &mut self,
            picture: *const f32,
            stride: usize,
            map: *mut f32,
            first: usize,
            count: usize,
        ) {
            let outputs = self.normal.channels();
            let windows = Windows { count, ..self.windows };
            let gradient = self.gradient.add(first * outputs);
            // the gradient takes the place of the map
            self.normal.sums::<L>(map, windows, gradient, self.sums, Some(map));
            let pixels = count * windows.step / outputs;
            for row in 0..self.rows {
                let (picture, v) = (picture.add(row * stride), map.add(row * STRETCH * outputs));
                for ky in 0..3 {
                    let sums = self.sums.add((2 + 3 * ky) * outputs);
                    add_products::<L>(picture.add(ky * stride), v, pixels, outputs, sums);
                }
            }
        }
    }
    let w = turned(&p.weight);
    let outputs = p.outputs;
    assert!(x.len() == level.pixels() && gradient.len() == out.pixels() * outputs);
    let sums = sum_of_parts(
        out.rows(),
        (2 + TAPS) * outputs,
        x.len() * TAPS * outputs,
        |piece, sums| {
            let (line, y) = out.row(piece);
            let gradient = gradient[out.pixel(line, y, 0) * outputs..].as_ptr();
            with_scratch(Row::room(level.widths()[line], pool, outputs), |scratch| {
                let row = Row {
                    x,
                    level,
                    w: &w,
                    normal,
                    pool,
                    line,
                    y,
                    windows: out.widths()[line],
                    scratch,
                };
                dispatch(path, Backward(row, gradient, sums.as_mut_ptr()));
            });
        },
    );
    let (own, through) = sums.split_at(2 * outputs);
    let slopes = normal.slopes(own, level.pixels(), g);
    neighbours.gradient(&p.weight, through, &slopes, &mut g.weight);
}

/// Adds Σ v(x) · picture(x + kx) for kx = 0, 1, 2 to three rows of sums with a value per output.
#[inline(always)]
unsafe fn add_products<L: Lanes>(picture: *const f32, v: *const f32, pixels: usize, outputs: usize, sums: *mut f32) {
    // two vectors of outputs at a time: with three taps six sums, two gradients and three pixels fit the registers
    let mut o = 0;
    while o + 2 * L::N <= outputs {
        let at = |kx: usize, i: usize| kx * outputs + o + i * L::N;
        let mut totals = [L::zero(); 6];
        for (i, total) in totals.iter_mut().enumerate() {
            *total = L::load(sums.add(at(i / 2, i % 2)));
        }
        for x in 0..pixels {
            let v = v.add(x * outputs + o);
            let v = [L::load(v), L::load(v.add(L::N))];
            for kx in 0..3 {
                let pixel = L::splat(*picture.add(x + kx));
                totals[2 * kx] = L::mul_add(pixel, v[0], totals[2 * kx]);
                totals[2 * kx + 1] = L::mul_add(pixel, v[1], totals[2 * kx + 1]);
            }
        }
        for (i, &total) in totals.iter().enumerate() {
            L::store(sums.add(at(i / 2, i % 2)), total);
        }
        o += 2 * L::N;
    }
    let (v, sums) = (v.add(o), sums.add(o));
    each_vector!(L, outputs - o, |k, n| {
        for kx in 0..3 {
            let sums = sums.add(kx * outputs + k);
            let mut total = L::load_first(sums, n);
            for x in 0..pixels {
                let v = L::load_first(v.add(x * outputs + k), n);
                total = L::mul_add(L::splat(*picture.add(x + kx)), v, total);
            }
            L::store_first(sums, total, n);
        }
    });
}
