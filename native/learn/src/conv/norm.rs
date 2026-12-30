//! Batch normalization, ReLU and max-pooling of a block, there and back. These steps wait for memory and not for the
//! processor, so they are arranged to read and write as few maps as possible: the statistics are gathered while the
//! convolution is still in the cache, the activations are one multiplication and one addition per value, and the way back
//! works them and the winners of the pooling out of the convolution again – the same operations on the same values give the
//! same bits – a few pixels at a time, straight for whoever needs the gradient next.

use super::lanes::{dispatch, Kernel, Lanes};
use super::{share, ConvParameters, KernelPath, Level, Shared, EPSILON, MOMENTUM};

/// `$body` for the vectors of `$count` channels: channel `$k`, lanes `$n` (all but the last vector are whole).
macro_rules! each_vector {
    ($l:ident, $count:expr, |$k:ident, $n:ident| $body:block) => {
        let mut $k = 0;
        while $k + $l::N <= $count {
            let $n = $l::N;
            $body
            $k += $l::N;
        }
        if $k < $count {
            let $n = $count - $k;
            $body
        }
    };
}
pub(super) use each_vector;

/// Pixels of a map with `channels` values each: `columns` side by side, `rows` with their starts `stride` values apart.
#[derive(Clone, Copy)]
pub(super) struct Block {
    pub at: *const f32,
    pub rows: usize,
    pub columns: usize,
    pub stride: usize,
    pub channels: usize,
}

impl Block {
    #[inline(always)]
    fn pixel(&self, row: usize, column: usize) -> *const f32 {
        self.at.wrapping_add(row * self.stride + column * self.channels)
    }
}

/// Count, mean and Σ (z − mean)² of every channel over some pixels.
pub(super) struct Moments {
    count: f64,
    mean: Vec<f64>,
    squares: Vec<f64>,
}

impl Moments {
    pub fn new(channels: usize) -> Self {
        Self {
            count: 0.0,
            mean: vec![0.0; channels],
            squares: vec![0.0; channels],
        }
    }

    /// Of a map whose means and variances are known already.
    pub fn known(count: usize, mean: Vec<f64>, variance: impl Iterator<Item = f64>) -> Self {
        let count = count as f64;
        Self {
            count,
            mean,
            squares: variance.map(|v| v * count).collect(),
        }
    }

    /// Adds the sums of a run of pixels (Chan's formula: the squares around the common mean).
    pub fn add(&mut self, run: &[f32], pixels: usize) {
        if pixels == 0 {
            return;
        }
        let (channels, n) = (self.mean.len(), pixels as f64);
        let (center, sums) = run.split_at(channels);
        let (offset, square) = sums.split_at(channels);
        let total = self.count + n;
        for (c, (mean, squares)) in self.mean.iter_mut().zip(&mut self.squares).enumerate() {
            let shift = f64::from(offset[c]);
            let delta = f64::from(center[c]) + shift / n - *mean;
            let own = (f64::from(square[c]) - shift * shift / n).max(0.0);
            *mean += delta * n / total;
            *squares += own + delta * delta * self.count * n / total;
        }
        self.count = total;
    }
}

/// Values a run needs: the center of every channel, then Σ (z − center), then Σ (z − center)².
pub(super) const RUN_VALUES: usize = 3;

/// Adds a block to a run of pixels. The first block sets the center: near the mean, so that the sums can be in float.
///
/// # Safety
/// The block is readable, `run` has [`RUN_VALUES`] · channels values, the processor has the instructions of `L`.
#[inline(always)]
pub(super) unsafe fn add_to_run<L: Lanes>(run: *mut f32, block: Block, first: bool) {
    let channels = block.channels;
    let (offsets, squares) = (run.add(channels), run.add(2 * channels));
    if first {
        let share = L::splat(1.0 / (block.rows * block.columns) as f32);
        each_vector!(L, channels, |k, n| {
            let mut sum = L::zero();
            for r in 0..block.rows {
                for c in 0..block.columns {
                    sum = L::add(sum, L::load_first(block.pixel(r, c).add(k), n));
                }
            }
            L::store_first(run.add(k), L::mul(sum, share), n);
            L::store_first(offsets.add(k), L::zero(), n);
            L::store_first(squares.add(k), L::zero(), n);
        });
    }
    each_vector!(L, channels, |k, n| {
        let center = L::load_first(run.add(k), n);
        let mut offset = L::load_first(offsets.add(k), n);
        let mut square = L::load_first(squares.add(k), n);
        for r in 0..block.rows {
            for c in 0..block.columns {
                let d = L::sub(L::load_first(block.pixel(r, c).add(k), n), center);
                offset = L::add(offset, d);
                square = L::mul_add(d, d, square);
            }
        }
        L::store_first(offsets.add(k), offset, n);
        L::store_first(squares.add(k), square, n);
    });
}

/// Pixels of a run and of the blocks it is read in.
const RUN: usize = 256;
const STRETCH: usize = 16;

/// The moments of a whole map (for a convolution that does not gather them itself).
pub(super) fn moments(path: KernelPath, z: &[f32], channels: usize) -> Moments {
    struct Run<'a>(&'a [f32], &'a mut [f32]);
    impl Kernel for Run<'_> {
        #[inline(always)]
        unsafe fn run<L: Lanes>(self) {
            let channels = self.1.len() / RUN_VALUES;
            for (i, stretch) in self.0.chunks(STRETCH * channels).enumerate() {
                let block = Block {
                    at: stretch.as_ptr(),
                    rows: 1,
                    columns: stretch.len() / channels,
                    stride: 0,
                    channels,
                };
                add_to_run::<L>(self.1.as_mut_ptr(), block, i == 0);
            }
        }
    }
    let size = RUN_VALUES * channels;
    let pieces: Vec<&[f32]> = z.chunks(RUN * channels).collect();
    let mut runs = vec![0.0; pieces.len() * size];
    let places = Shared::new(&mut runs);
    share(pieces.len(), z.len(), |i| {
        // SAFETY: every run has a place of its own
        let run = unsafe { places.part(i * size..(i + 1) * size) };
        dispatch(path, Run(pieces[i], run));
    });
    let mut moments = Moments::new(channels);
    for (piece, run) in pieces.iter().zip(runs.chunks_exact(size)) {
        moments.add(run, piece.len() / channels);
    }
    moments
}

/// The windows of the pooling in one row of windows: where the values of a window are from its first one, how far the
/// next window is, and how many there are.
#[derive(Clone, Copy)]
pub(super) struct Windows<'a> {
    pub taps: &'a [usize],
    pub step: usize,
    pub count: usize,
}

/// Distances of the values of a `pool` window from its first one, in a map with rows `stride` values apart.
pub(super) fn taps(pool: (usize, usize), stride: usize, channels: usize) -> Vec<usize> {
    (0..pool.0 * pool.1)
        .map(|tap| tap / pool.1 * stride + tap % pool.1 * channels)
        .collect()
}

/// Calls a function with the number of taps known to the compiler for the usual windows.
macro_rules! for_taps {
    ($taps:expr, |$t:ident| $call:expr) => {
        match $taps {
            &[a] => {
                let $t = &[a];
                $call
            }
            &[a, b] => {
                let $t = &[a, b];
                $call
            }
            &[a, b, c, d] => {
                let $t = &[a, b, c, d];
                $call
            }
            $t => $call,
        }
    };
}

/// The normalization of the last pass: ReLU gets `scale · z + shift`, which is γ (z − mean) / σ + β.
#[derive(Default)]
pub(super) struct Normal {
    mean: Vec<f32>,
    /// 1 / σ
    inverse: Vec<f32>,
    pub scale: Vec<f32>,
    pub shift: Vec<f32>,
}

/// What the gradient of the convolution is made of: `scale · v + base + slope · z`, v the gradient that came through the
/// ReLU and the pooling. (dz = γ/σ (v − mean(v) − x̂ · mean(v x̂)), x̂ = (z − mean) / σ, put together.)
#[derive(Default)]
pub(super) struct Slopes {
    pub scale: Vec<f32>,
    pub base: Vec<f32>,
    pub slope: Vec<f32>,
}

impl Normal {
    /// By the statistics of the batch, which also move the running ones (momentum 0.1, the variance unbiased, as PyTorch).
    pub fn learn(&mut self, p: &mut ConvParameters, moments: &Moments) {
        let count = moments.count.max(1.0);
        let momentum = f64::from(MOMENTUM);
        let variance: Vec<f64> = moments.squares.iter().map(|s| s / count).collect();
        for (running, mean) in p.mean.iter_mut().zip(&moments.mean) {
            *running = (f64::from(1.0 - MOMENTUM) * f64::from(*running) + momentum * mean) as f32;
        }
        for (running, variance) in p.variance.iter_mut().zip(&variance) {
            let unbiased = variance * count / (count - 1.0).max(1.0);
            *running = (f64::from(1.0 - MOMENTUM) * f64::from(*running) + momentum * unbiased) as f32;
        }
        self.mean = moments.mean.iter().map(|&m| m as f32).collect();
        self.set(p, variance.into_iter());
    }

    /// By the running statistics, as in use.
    pub fn read(&mut self, p: &ConvParameters) {
        self.mean.clone_from(&p.mean);
        self.set(p, p.variance.iter().map(|&v| f64::from(v)));
    }

    fn set(&mut self, p: &ConvParameters, variance: impl Iterator<Item = f64>) {
        self.inverse = variance
            .map(|v| (1.0 / (v + f64::from(EPSILON)).sqrt()) as f32)
            .collect();
        self.scale = p.gamma.iter().zip(&self.inverse).map(|(g, i)| g * i).collect();
        let shift = |((b, m), s): ((&f32, &f32), &f32)| (f64::from(*b) - f64::from(*m) * f64::from(*s)) as f32;
        self.shift = p.beta.iter().zip(&self.mean).zip(&self.scale).map(shift).collect();
    }

    pub fn channels(&self) -> usize {
        self.mean.len()
    }

    /// The outputs of a row of windows, into `out` one after another.
    ///
    /// # Safety
    /// The windows of `z` are readable, `out` is writable, the processor has the instructions of `L`.
    #[inline(always)]
    pub unsafe fn activate<L: Lanes>(&self, z: *const f32, windows: Windows, out: *mut f32) {
        for_taps!(windows.taps, |taps| self.activate_taps::<L>(z, windows, taps, out));
    }

    #[inline(always)]
    unsafe fn activate_taps<L: Lanes>(&self, z: *const f32, windows: Windows, taps: &[usize], out: *mut f32) {
        let channels = self.channels();
        let (scale, shift) = (self.scale.as_ptr(), self.shift.as_ptr());
        for w in 0..windows.count {
            let (z, out) = (z.add(w * windows.step), out.add(w * channels));
            each_vector!(L, channels, |k, n| {
                let (scale, shift) = (L::load_first(scale.add(k), n), L::load_first(shift.add(k), n));
                let mut best = L::zero();
                for &tap in taps {
                    let z = L::load_first(z.add(tap + k), n);
                    best = L::max(best, L::mul_add(scale, z, shift));
                }
                L::store_first(out.add(k), best, n);
            });
        }
    }

    /// Adds Σ v and Σ v (z − mean) of a row of windows to `sums` and to the channels after them; v is the gradient of the
    /// output where it is above zero, and belongs to the winner of the window – the first of its largest values.
    ///
    /// # Safety
    /// As [`Normal::activate`]; `gradient` has a pixel per window, `sums` two values per channel.
    #[inline(always)]
    pub unsafe fn sums<L: Lanes>(&self, z: *const f32, windows: Windows, gradient: *const f32, sums: *mut f32) {
        for_taps!(windows.taps, |taps| self
            .sums_taps::<L>(z, windows, taps, gradient, sums));
    }

    #[inline(always)]
    unsafe fn sums_taps<L: Lanes>(
        &self,
        z: *const f32,
        windows: Windows,
        taps: &[usize],
        gradient: *const f32,
        sums: *mut f32,
    ) {
        let channels = self.channels();
        let (mean, products) = (self.mean.as_ptr(), sums.add(channels));
        for w in 0..windows.count {
            let (z, gradient) = (z.add(w * windows.step), gradient.add(w * channels));
            each_vector!(L, channels, |k, n| {
                let best = self.best::<L>(z, taps, k, n);
                let v = L::and(L::load_first(gradient.add(k), n), L::above(best, L::zero()));
                let mut winner = L::load_first(z.add(taps[0] + k), n);
                if taps.len() > 1 {
                    // from the last tap to the first, so that the first of equal ones stays
                    winner = L::zero();
                    let mut taken = L::zero();
                    for &tap in taps {
                        let z = L::load_first(z.add(tap + k), n);
                        let mine = L::without(self.wins::<L>(z, best, k, n), taken);
                        taken = L::or(taken, mine);
                        winner = L::or(winner, L::and(z, mine));
                    }
                }
                let centered = L::sub(winner, L::load_first(mean.add(k), n));
                let sum = L::add(L::load_first(sums.add(k), n), v);
                let product = L::mul_add(v, centered, L::load_first(products.add(k), n));
                L::store_first(sums.add(k), sum, n);
                L::store_first(products.add(k), product, n);
            });
        }
    }

    /// Writes v (see [`Normal::sums`]) of every value of a row of windows, or, with slopes, the gradient of the convolution.
    /// `target` has rows and windows of its own.
    ///
    /// # Safety
    /// As [`Normal::sums`]; `target` is writable at its windows and overlaps the maps only when it is `z` itself.
    #[inline(always)]
    pub unsafe fn spread<L: Lanes>(
        &self,
        z: *const f32,
        windows: Windows,
        gradient: *const f32,
        slopes: Option<&Slopes>,
        target: *mut f32,
        places: Windows,
    ) {
        for_taps!(windows.taps, |taps| self
            .spread_taps::<L>(z, windows, taps, gradient, slopes, target, places));
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn spread_taps<L: Lanes>(
        &self,
        z: *const f32,
        windows: Windows,
        taps: &[usize],
        gradient: *const f32,
        slopes: Option<&Slopes>,
        target: *mut f32,
        places: Windows,
    ) {
        let channels = self.channels();
        for w in 0..windows.count {
            let (z, gradient) = (z.add(w * windows.step), gradient.add(w * channels));
            let target = target.add(w * places.step);
            each_vector!(L, channels, |k, n| {
                let best = self.best::<L>(z, taps, k, n);
                let v = L::and(L::load_first(gradient.add(k), n), L::above(best, L::zero()));
                let mut taken = L::zero();
                for (t, &tap) in taps.iter().enumerate() {
                    let z = L::load_first(z.add(tap + k), n);
                    let mut mine = v;
                    if taps.len() > 1 {
                        let wins = L::without(self.wins::<L>(z, best, k, n), taken);
                        taken = L::or(taken, wins);
                        mine = L::and(v, wins);
                    }
                    if let Some(s) = slopes {
                        let through = L::load_first(s.scale.as_ptr().add(k), n);
                        let base = L::load_first(s.base.as_ptr().add(k), n);
                        let slope = L::load_first(s.slope.as_ptr().add(k), n);
                        mine = L::mul_add(slope, z, L::mul_add(through, mine, base));
                    }
                    L::store_first(target.add(*places.taps.get_unchecked(t) + k), mine, n);
                }
            });
        }
    }

    /// The largest activation of a window, at least 0.
    #[inline(always)]
    unsafe fn best<L: Lanes>(&self, z: *const f32, taps: &[usize], k: usize, n: usize) -> L::V {
        let mut best = L::zero();
        for &tap in taps {
            best = L::max(best, self.activation::<L>(L::load_first(z.add(tap + k), n), k, n));
        }
        best
    }

    #[inline(always)]
    unsafe fn wins<L: Lanes>(&self, z: L::V, best: L::V, k: usize, n: usize) -> L::V {
        L::equal(self.activation::<L>(z, k, n), best)
    }

    #[inline(always)]
    unsafe fn activation<L: Lanes>(&self, z: L::V, k: usize, n: usize) -> L::V {
        let scale = L::load_first(self.scale.as_ptr().add(k), n);
        L::mul_add(scale, z, L::load_first(self.shift.as_ptr().add(k), n))
    }

    /// Adds the gradients of γ and β and gives what the gradient of the convolution is made of, from Σ v and Σ v (z − mean)
    /// over a map of `pixels`.
    pub fn slopes(&self, sums: &[f64], pixels: usize, g: &mut ConvParameters) -> Slopes {
        let (through, products) = sums.split_at(self.channels());
        let count = pixels.max(1) as f64;
        let mut slopes = Slopes {
            scale: self.scale.clone(),
            ..Slopes::default()
        };
        for c in 0..self.channels() {
            let (scale, inverse) = (f64::from(self.scale[c]), f64::from(self.inverse[c]));
            let product = products[c] * inverse;
            g.gamma[c] += product as f32;
            g.beta[c] += through[c] as f32;
            let slope = scale * inverse * product / count;
            slopes.slope.push(-slope as f32);
            let base = slope * f64::from(self.mean[c]) - scale * through[c] / count;
            slopes.base.push(base as f32);
        }
        slopes
    }
}

/// The maps of a block on the way back: z and the gradient of the output, with their geometry.
pub(super) struct Back<'a> {
    pub path: KernelPath,
    pub normal: &'a Normal,
    pub pool: (usize, usize),
    pub conv: &'a Level,
    pub out: &'a Level,
    pub z: &'a [f32],
    pub gradient: &'a [f32],
}

impl Back<'_> {
    /// Σ v and Σ v (z − mean) of every channel (see [`Normal::sums`]).
    pub fn sums(&self) -> Vec<f64> {
        struct Row<'a>(&'a Back<'a>, usize, usize, &'a mut [f32]);
        impl Kernel for Row<'_> {
            #[inline(always)]
            unsafe fn run<L: Lanes>(self) {
                let Row(back, line, y, sums) = self;
                let channels = back.normal.channels();
                let stride = back.conv.widths()[line] * channels;
                let windows = Windows {
                    taps: &taps(back.pool, stride, channels),
                    step: back.pool.1 * channels,
                    count: back.out.widths()[line],
                };
                let z = back.z[back.conv.pixel(line, y * back.pool.0, 0) * channels..].as_ptr();
                let gradient = back.gradient[back.out.pixel(line, y, 0) * channels..].as_ptr();
                back.normal.sums::<L>(z, windows, gradient, sums.as_mut_ptr());
            }
        }
        let size = 2 * self.normal.channels();
        sum_of_parts(self.out.rows(), size, self.z.len(), |row, sums| {
            let (line, y) = self.out.row(row);
            dispatch(self.path, Row(self, line, y, sums));
        })
    }

    /// Writes the gradient of the convolution at `rows` × `columns` pixels from (y, x) of a line, which starts at the
    /// corner of a window, into `target` with rows `stride` values apart.
    ///
    /// # Safety
    /// The pixels are inside the line, `target` has room for them, the processor has the instructions of `L`.
    #[inline(always)]
    pub unsafe fn block<L: Lanes>(
        &self,
        slopes: &Slopes,
        (line, y, x): (usize, usize, usize),
        (rows, columns): (usize, usize),
        target: *mut f32,
        stride: usize,
    ) {
        let channels = self.normal.channels();
        let (high, wide) = self.pool;
        let width = self.conv.widths()[line] * channels;
        let count = (self.out.widths()[line] - (x / wide).min(self.out.widths()[line])).min(columns / wide);
        // up to 16 taps without asking for memory: this is called for every tile
        let mut from = [0; 16];
        let mut to = [0; 16];
        let size = high * wide;
        assert!(size <= from.len() && y % high == 0 && x % wide == 0);
        for tap in 0..size {
            let (dy, dx) = (tap / wide, tap % wide);
            (from[tap], to[tap]) = (dy * width + dx * channels, dy * stride + dx * channels);
        }
        let step = wide * channels;
        let windows = |taps| Windows { taps, step, count };
        let mut r = 0;
        while r < rows {
            let z = self.z.as_ptr().add(self.conv.pixel(line, y + r, x) * channels);
            let target = target.add(r * stride);
            if (y + r) / high < self.out.height() {
                let gradient = self.out.pixel(line, (y + r) / high, 0) + x / wide;
                let gradient = self.gradient.as_ptr().wrapping_add(gradient * channels);
                self.normal.spread::<L>(
                    z,
                    windows(&from[..size]),
                    gradient,
                    Some(slopes),
                    target,
                    windows(&to[..size]),
                );
                // the columns at the right that the pooling leaves over
                for row in 0..high {
                    let first = count * step;
                    let rest = columns - count * wide;
                    slopes.rest::<L>(z.add(row * width + first), rest, target.add(row * stride + first));
                }
                r += high;
            } else {
                slopes.rest::<L>(z, columns, target);
                r += 1;
            }
        }
    }

    /// The gradient of the whole convolution.
    pub fn whole(&self, slopes: &Slopes, target: &mut [f32]) {
        struct Row<'a>(&'a Back<'a>, &'a Slopes, usize, usize, usize, *mut f32);
        impl Kernel for Row<'_> {
            #[inline(always)]
            unsafe fn run<L: Lanes>(self) {
                let Row(back, slopes, line, y, rows, target) = self;
                let width = back.conv.widths()[line];
                let stride = width * back.normal.channels();
                back.block::<L>(slopes, (line, y, 0), (rows, width), target, stride);
            }
        }
        let channels = self.normal.channels();
        assert!(target.len() == self.z.len());
        let target = Shared::new(target);
        let bands = self.conv.height().div_ceil(self.pool.0);
        share(self.conv.widths().len() * bands, self.z.len(), |piece| {
            let (line, y) = (piece / bands, piece % bands * self.pool.0);
            let rows = self.pool.0.min(self.conv.height() - y);
            let start = self.conv.pixel(line, y, 0) * channels;
            // SAFETY: every piece has rows of its own
            let part = unsafe { target.part(start..start + rows * self.conv.widths()[line] * channels) };
            dispatch(self.path, Row(self, slopes, line, y, rows, part.as_mut_ptr()));
        });
    }
}

impl Slopes {
    /// The gradient of the convolution at pixels to which none comes from above; the normalization still has some for them.
    #[inline(always)]
    unsafe fn rest<L: Lanes>(&self, z: *const f32, pixels: usize, target: *mut f32) {
        let channels = self.base.len();
        for pixel in 0..pixels {
            let (z, target) = (z.add(pixel * channels), target.add(pixel * channels));
            each_vector!(L, channels, |k, n| {
                let base = L::load_first(self.base.as_ptr().add(k), n);
                let slope = L::load_first(self.slope.as_ptr().add(k), n);
                L::store_first(target.add(k), L::mul_add(slope, L::load_first(z.add(k), n), base), n);
            });
        }
    }
}

/// The sums of `size` values over pieces: each piece adds into floats of its own, and they are added in double in the
/// order of the pieces. `values` tells how much work there is.
pub(super) fn sum_of_parts(
    pieces: usize,
    size: usize,
    values: usize,
    work: impl Fn(usize, &mut [f32]) + Sync,
) -> Vec<f64> {
    let mut parts = vec![0f32; pieces * size];
    let places = Shared::new(&mut parts);
    share(pieces, values, |i| {
        // SAFETY: every piece has a place of its own
        work(i, unsafe { places.part(i * size..(i + 1) * size) });
    });
    let mut sums = vec![0f64; size];
    for part in parts.chunks_exact(size.max(1)) {
        sums.iter_mut().zip(part).for_each(|(s, &p)| *s += f64::from(p));
    }
    sums
}

/// The output of a block from the whole convolution z.
pub(super) fn activate(
    path: KernelPath,
    normal: &Normal,
    pool: (usize, usize),
    z: &[f32],
    conv: &Level,
    out: &Level,
    output: &mut [f32],
) {
    struct Row<'a>(&'a Normal, *const f32, Windows<'a>, *mut f32);
    impl Kernel for Row<'_> {
        #[inline(always)]
        unsafe fn run<L: Lanes>(self) {
            self.0.activate::<L>(self.1, self.2, self.3);
        }
    }
    let channels = normal.channels();
    assert!(z.len() == conv.pixels() * channels && output.len() == out.pixels() * channels);
    let output = Shared::new(output);
    share(out.rows(), z.len(), |row| {
        let (line, y) = out.row(row);
        let width = out.widths()[line];
        let start = out.pixel(line, y, 0) * channels;
        // SAFETY: every piece has a row of its own
        let part = unsafe { output.part(start..start + width * channels) };
        let windows = Windows {
            taps: &taps(pool, conv.widths()[line] * channels, channels),
            step: pool.1 * channels,
            count: width,
        };
        let z = z[conv.pixel(line, y * pool.0, 0) * channels..].as_ptr();
        dispatch(path, Row(normal, z, windows, part.as_mut_ptr()));
    });
}
