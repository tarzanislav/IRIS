//! fixed16 v1: the product with values of 16 bits, a private matter of the product – its inputs, weights and results stay
//! float32. The floats are turned into whole numbers while they are packed: each row of A and each column of B gets, for
//! each block of [`STEP`] along k, its own power of two, the largest that keeps its values within int16 and their length
//! (the root of the sum of squares) below 2^15.5. The sum of the products of a row and a column is never longer than the
//! product of their lengths (Cauchy–Schwarz), so it always fits in an int32; a group of a few large values among small
//! ones – the heavy tails of gradients – keeps 15 bits, an even one about 13. A block is summed in whole numbers (`pmaddwd`, `vpmaddwd`,
//! `vpdpwssd`, `smlal`: two products and their sum in each lane), then turned into a float, multiplied by its two powers
//! of two and added to the float sum, block after block.
//!
//! Whole numbers are exact and a power of two only moves the exponent, so every unit – SSE2, AVX2, AVX-VNNI, NEON and
//! plain Rust – gives the same bits, and so does any grouping of the rows or columns or any number of threads.

mod kernel;
mod pairs;

use std::ops::Range;

use iris_core::kernels::KernelPath;
use iris_core::team;

use super::{with_scratch, PackA, PackB, KC, MC, MR, NR, SMALL};
use crate::lanes::Aligned;

/// Steps of k summed in whole numbers, each block with its own scales.
pub(crate) const STEP: usize = 64;

/// Bits of the whole numbers: int16 without −32768, so that two products never reach 2³¹.
const BITS: u32 = 15;

/// Most length of the whole numbers of a group: below 2^15.5 by more than the rounding can add (½ · √64) and by more
/// than a sum of squares in float can miss.
const LENGTH: f32 = 46_000.0;

/// The unit for whole numbers that really runs here.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(dead_code)] // each processor has only some of them
pub(crate) enum Unit16 {
    /// `vpdpwssd`, where the processor has AVX-VNNI next to AVX2
    AvxVnni,
    Avx2,
    Sse2,
    Neon,
    /// plain Rust, for the reference path and other processors
    Whole,
}

impl Unit16 {
    /// The path A takes the best the processor has, the path B keeps to SSE2 (what every x86-64 has).
    pub fn new(path: KernelPath) -> Self {
        match path {
            #[cfg(target_arch = "x86_64")]
            KernelPath::Avx2 if KernelPath::vector_a() == Some(path) => {
                if is_x86_feature_detected!("avxvnni") {
                    Unit16::AvxVnni
                } else {
                    Unit16::Avx2
                }
            }
            KernelPath::Neon if KernelPath::vector_a() == Some(path) => Unit16::Neon,
            KernelPath::B if cfg!(target_arch = "x86_64") => Unit16::Sse2,
            _ => Unit16::Whole,
        }
    }

    /// All the units of this processor.
    #[cfg(test)]
    pub fn available() -> Vec<Self> {
        let mut units = vec![Unit16::Whole];
        #[cfg(target_arch = "x86_64")]
        {
            units.push(Unit16::Sse2);
            if is_x86_feature_detected!("avx2") {
                units.push(Unit16::Avx2);
            }
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("avxvnni") {
                units.push(Unit16::AvxVnni);
            }
        }
        #[cfg(target_arch = "aarch64")]
        units.push(Unit16::Neon);
        units
    }
}

/// 2ᵉ for −126 ≤ e ≤ 127.
fn power(e: i32) -> f32 {
    f32::from_bits(((e + 127) as u32) << 23)
}

/// For a group whose largest magnitude is `largest`: the exponent of the power of two that brings it within 2^[`BITS`] − 1
/// when rounded, none for infinity. Groups of zeros or of the smallest numbers get the largest power there is.
fn exponent(largest: f32) -> Option<i32> {
    if largest == f32::INFINITY {
        return None;
    }
    // a largest value that would round up to 2^BITS gets the next smaller power
    let raised = largest * (1.0 + power(1 - BITS as i32));
    let exponent = (raised.to_bits() >> 23) as i32 - 127;
    Some((BITS as i32 - 1 - exponent).min(126))
}

/// The power of two for a group of the exponent `e` whose values times 2ᵉ have the sum of squares `squares`: smaller until
/// their length is within [`LENGTH`]; and the inverse power that brings the products back. A group with infinity or NaN
/// (which the largest value passes by, but not the squares) gets NaN back, so its row or column of C is NaN, as with
/// floats.
fn scale(e: Option<i32>, mut squares: f32) -> (f32, f32) {
    let Some(mut e) = e.filter(|_| !squares.is_nan()) else {
        return (0.0, f32::NAN);
    };
    while squares > LENGTH * LENGTH {
        squares *= 0.25;
        e -= 1;
    }
    (power(e), power(-e))
}

/// The pair of `low` (k) and `high` (k + 1) as one word of two int16, both (|x| < 2²²) rounded to the nearest whole
/// number, even of two, on every processor the same: the low bits of x + 1.5 · 2²³.
#[inline(always)]
fn pair(low: f32, high: f32) -> u32 {
    const SHIFT: f32 = 12_582_912.0;
    let nearest = |x: f32| (x + SHIFT).to_bits().wrapping_sub(SHIFT.to_bits());
    (nearest(high) << 16) | (nearest(low) & 0xffff)
}

/// Words of pairs and scales of a panel of `W` lanes, `depth` deep.
fn sizes<const W: usize>(depth: usize) -> (usize, usize) {
    (W * depth.div_ceil(2), W * depth.div_ceil(STEP))
}

/// A panel of floats (`depth` rows of `W` values, as [`PackA`] and [`PackB`] write them) as words of two int16 – for each
/// two steps of k, `W` pairs of k and k + 1 – with one scale for each lane and each block of [`STEP`].
#[inline(always)]
fn quantize<const W: usize>(values: &[f32], depth: usize, words: &mut [u32], scales: &mut [f32]) {
    let blocks = values[..depth * W].chunks(STEP * W).zip(words.chunks_mut(STEP / 2 * W));
    for ((block, words), scales) in blocks.zip(scales.chunks_exact_mut(W)) {
        let rows = block.as_chunks::<W>().0;
        let mut largest = [0f32; W];
        for row in rows {
            for (largest, v) in largest.iter_mut().zip(row) {
                // NaN never passes, whatever comes before it
                *largest = if v.abs() > *largest { v.abs() } else { *largest };
            }
        }
        let exponents = largest.map(exponent);
        let mut factors = exponents.map(|e| e.map_or(0.0, power));
        let mut squares = [0f32; W];
        for row in rows {
            for ((squares, v), factor) in squares.iter_mut().zip(row).zip(&factors) {
                *squares += (v * factor) * (v * factor);
            }
        }
        for (w, (factor, scale_back)) in factors.iter_mut().zip(scales.iter_mut()).enumerate() {
            (*factor, *scale_back) = scale(exponents[w], squares[w]);
        }
        let (twos, last) = rows.as_chunks::<2>();
        let mut targets = words.chunks_exact_mut(W);
        for ([low, high], words) in twos.iter().zip(&mut targets) {
            for (w, word) in words.iter_mut().enumerate() {
                *word = pair(low[w] * factors[w], high[w] * factors[w]);
            }
        }
        if let ([low], Some(words)) = (last, targets.next()) {
            for (w, word) in words.iter_mut().enumerate() {
                *word = pair(low[w] * factors[w], 0.0);
            }
        }
    }
}

/// Memory of floats as words of pairs.
fn as_words(memory: &mut [f32]) -> &mut [u32] {
    // SAFETY: the same size and alignment, and any bits are a valid word
    unsafe { std::slice::from_raw_parts_mut(memory.as_mut_ptr().cast(), memory.len()) }
}

/// `count` words and then the scales in one memory, the scales from a line of the cache on.
fn split(memory: &mut [f32], count: usize) -> (&mut [u32], &mut [f32]) {
    let (words, scales) = memory.split_at_mut(count.next_multiple_of(16));
    (&mut as_words(words)[..count], scales)
}

/// Memory for `count` words and `scales` scales, as [`split`] parts it.
fn room(count: usize, scales: usize) -> usize {
    count.next_multiple_of(16) + scales
}

/// A right matrix packed beforehand for fixed16 (inside [`super::PackedB`]): the block of k from k0 on has its words of
/// pairs from `width · k0 / 2` on and its scales from `width · k0 / STEP` on, `width` being the columns rounded up to
/// [`NR`].
#[derive(Default)]
pub(super) struct Packed {
    memory: Aligned,
    /// where the scales begin
    scales: usize,
}

impl Packed {
    pub fn set(&mut self, b: &impl PackB, k: usize, n: usize) {
        let width = n.next_multiple_of(NR);
        let count = width * k.div_ceil(2);
        self.scales = room(count, 0);
        let (words, scales) = split(self.memory.room(room(count, width * k.div_ceil(STEP))), count);
        let blocks = words
            .chunks_mut(width * KC / 2)
            .zip(scales.chunks_mut(width * KC / STEP));
        let panels = blocks.enumerate().flat_map(|(block, (words, scales))| {
            let depth = KC.min(k - block * KC);
            let (count, scale_count) = sizes::<NR>(depth);
            let panels = words.chunks_mut(count).zip(scales.chunks_mut(scale_count)).enumerate();
            panels.map(move |(j, panel)| (block * KC, j * NR, depth, panel))
        });
        let pack = |(k0, n0, depth, (words, scales)): (usize, usize, usize, (&mut [u32], &mut [f32]))| {
            with_scratch(1, NR * depth, |values| {
                b.pack(values, n0, NR.min(n - n0), k0, depth);
                quantize::<NR>(values, depth, words, scales);
            });
        };
        if width * k < SMALL {
            panels.for_each(pack);
        } else {
            team::each(panels, |_, panel| pack(panel));
        }
    }

    /// The panels of the block of rows from `k0` on, for a matrix of `n` columns and `k` rows.
    fn right(&self, k0: usize, n: usize, k: usize) -> kernel::Right {
        let (width, depth) = (n.next_multiple_of(NR), KC.min(k - k0));
        let (count, scale_count) = sizes::<NR>(depth);
        let values = self.memory.values();
        let words = &values[width * k0 / 2..][..width / NR * count];
        let scales = &values[self.scales + width * k0 / STEP..][..width / NR * scale_count];
        assert!(words.as_ptr().addr().is_multiple_of(64));
        kernel::Right {
            data: words.as_ptr().cast(),
            scales: scales.as_ptr(),
            panel: count,
            panel_scales: scale_count,
        }
    }
}

/// C (+)= A · B with B packed for fixed16, the rows `piece · MC …` of it (as [`super::multiply`]).
#[allow(clippy::too_many_arguments)]
pub(super) fn piece(
    unit: Unit16,
    a: &impl PackA,
    b: &Packed,
    (k, n): (usize, usize),
    (m0, rows): (usize, usize),
    c: &mut [f32],
    stride: usize,
    add: bool,
) {
    for k0 in (0..k).step_by(KC) {
        let range = k0..k.min(k0 + KC);
        block(
            unit,
            a,
            (m0, rows),
            range,
            b.right(k0, n, k),
            n,
            c,
            stride,
            add || k0 > 0,
        );
    }
}

/// What one block of B (the rows `range` of it, all `n` columns, packed) gives to the `rows` (at most [`MC`]) rows of C from
/// the row `m0` of A on; A is packed and turned into whole numbers here.
#[allow(clippy::too_many_arguments)]
fn block(
    unit: Unit16,
    a: &impl PackA,
    (m0, rows): (usize, usize),
    range: Range<usize>,
    b: kernel::Right,
    n: usize,
    c: &mut [f32],
    stride: usize,
    add: bool,
) {
    let (k0, depth) = (range.start, range.len());
    assert!(rows <= MC && c.len() >= (rows - 1) * stride + n && n <= stride);
    assert!(b.panel == sizes::<NR>(depth).0 && b.panel_scales == sizes::<NR>(depth).1);
    let panels = rows.div_ceil(MR);
    let (count, scale_count) = sizes::<MR>(depth);
    with_scratch(0, panels * MR * depth, |values| {
        a.pack_all(values, m0, rows, k0, depth);
        with_scratch(3, room(panels * count, panels * scale_count), |memory| {
            let (words, scales) = split(memory, panels * count);
            let panels = values.chunks_exact(MR * depth).zip(words.chunks_exact_mut(count));
            for ((values, words), scales) in panels.zip(scales.chunks_exact_mut(scale_count)) {
                quantize::<MR>(values, depth, words, scales);
            }
            let a = kernel::Left {
                data: words.as_ptr(),
                scales: scales.as_ptr(),
                panel: count,
                panel_scales: scale_count,
            };
            // SAFETY: the unit is one of this processor; A has whole panels of the rows, B whole panels of the columns (as
            // its sizes say, checked where it is made) and C the values of the block (checked above)
            unsafe { kernel::block(unit, depth, a, rows, b, n, c.as_mut_ptr(), stride, add) }
        });
    });
}

/// The rows `range` of k of a long product in fixed16, by this thread alone (as [`super::long_part`]); B is packed block by
/// block as it is needed.
#[allow(clippy::too_many_arguments)]
pub(super) fn long_part(
    unit: Unit16,
    a: &impl PackA,
    b: &impl PackB,
    (m, n): (usize, usize),
    range: Range<usize>,
    c: &mut [f32],
    stride: usize,
    add: bool,
) {
    let width = n.next_multiple_of(NR);
    let (count, scale_count) = sizes::<NR>(KC.min(range.len()));
    with_scratch(1, width * KC.min(range.len()), |values| {
        with_scratch(4, room(width / NR * count, width / NR * scale_count), |memory| {
            for k0 in range.clone().step_by(KC) {
                let depth = KC.min(range.end - k0);
                let values = &mut values[..width * depth];
                b.pack_all(values, n, k0, depth);
                let (count, scale_count) = sizes::<NR>(depth);
                let (words, scales) = split(memory, width / NR * count);
                let panels = values.chunks_exact(NR * depth).zip(words.chunks_exact_mut(count));
                for ((values, words), scales) in panels.zip(scales.chunks_exact_mut(scale_count)) {
                    quantize::<NR>(values, depth, words, scales);
                }
                let b = kernel::Right {
                    data: words.as_ptr(),
                    scales: scales.as_ptr(),
                    panel: count,
                    panel_scales: scale_count,
                };
                for (piece, c) in c.chunks_mut(MC * stride).take(m.div_ceil(MC)).enumerate() {
                    let rows = (piece * MC, MC.min(m - piece * MC));
                    let add = add || k0 > range.start;
                    block(unit, a, rows, k0..k0 + depth, b, n, c, stride, add);
                }
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::super::{long_product, multiply, multiply_long_in, product, Columns, PackedB, Precision, Rows, Way};
    use super::*;
    use crate::tests::{difference, same_bits, Numbers};

    /// Values as a layer meets them.
    #[derive(Clone, Copy, Debug)]
    enum Kind {
        /// activations of an LSTM, within −1 … 1
        Activations,
        /// weights, small
        Weights,
        /// gradients with heavy tails: a ratio of two uniform numbers, magnitudes over five orders
        Gradients,
    }

    fn values(kind: Kind, count: usize, seed: u32) -> Vec<f32> {
        let mut numbers = Numbers(seed);
        let (u, v) = (numbers.take(count), numbers.take(count));
        let one = |(u, v): (&f32, &f32)| match kind {
            Kind::Activations => (2.0 * u).tanh() * (0.5 + 0.5 * v.abs()),
            Kind::Weights => 0.08 * u,
            Kind::Gradients => 1e-4 * u / (v.abs() + 1e-3),
        };
        u.iter().zip(&v).map(one).collect()
    }

    /// A · B exactly enough (in f64) for A m × k and B k × n by rows.
    fn exact((m, n, k): (usize, usize, usize), a: &[f32], b: &[f32]) -> Vec<f32> {
        let mut c = vec![0f64; m * n];
        for (r, row) in c.chunks_exact_mut(n).enumerate() {
            for (x, b) in b.chunks_exact(n).take(k).enumerate() {
                let a = f64::from(a[r * k + x]);
                row.iter_mut().zip(b).for_each(|(c, b)| *c += a * f64::from(*b));
            }
        }
        c.iter().map(|&v| v as f32).collect()
    }

    fn turn(v: &[f32], width: usize) -> Vec<f32> {
        let row = |c| v.iter().skip(c).step_by(width).copied();
        (0..width).flat_map(row).collect()
    }

    /// All ways to one product in fixed16 on one unit: A in rows and in columns, B by rows and by columns, row by row, the
    /// long product; C onto zeros (`stride` n + 3, the columns past n must stay).
    fn products(unit: Unit16, (m, n, k): (usize, usize, usize), a: &[f32], b: &[f32]) -> Vec<Vec<f32>> {
        let way = Way::Fixed16(unit);
        let (at, bt, stride) = (turn(a, k), turn(b, n), n + 3);
        let (rows, columns) = (Rows { data: a, stride: k }, Columns { data: &at, stride: m });
        let (b_rows, b_columns) = (Rows { data: b, stride: n }, Columns { data: &bt, stride: k });
        let mut results = vec![vec![0.5f32; m * stride]; 4];
        let packed = PackedB::new_in(Precision::Fixed16, &b_rows, k, n);
        product(way, &rows, &packed, m, &mut results[0], stride, false);
        let packed = PackedB::new_in(Precision::Fixed16, &b_columns, k, n);
        product(way, &columns, &packed, m, &mut results[1], stride, false);
        for (r, c) in results[2].chunks_mut(stride).enumerate() {
            let a = Rows {
                data: &a[r * k..],
                stride: k,
            };
            product(way, &a, &packed, 1, &mut c[..n], n, false);
        }
        results[3].chunks_mut(stride).for_each(|row| row[..n].fill(0.0));
        long_product(way, &columns, &b_rows, (m, n, k), &mut results[3], stride);
        results
    }

    /// The columns of C that exist.
    fn inside(c: &[f32], n: usize) -> Vec<f32> {
        c.chunks(n + 3).flat_map(|row| row[..n].to_vec()).collect()
    }

    #[test]
    fn fixed16_is_the_same_on_every_unit_and_close_to_exact() {
        let kinds = [
            (Kind::Activations, Kind::Weights),
            (Kind::Gradients, Kind::Activations),
            (Kind::Weights, Kind::Gradients),
        ];
        for (s, (m, n, k)) in [
            (1, 1, 1),
            (7, 17, 5),
            (6, 16, 63),
            (13, 48, 64),
            (100, 33, 300),
            (3, 65, 257),
            (5, 16, 9),
            (4, 200, 130),
            (2, 40, 3000),
            (99, 80, 2600),
        ]
        .into_iter()
        .enumerate()
        {
            for (kind_a, kind_b) in kinds {
                let (a, b) = (
                    values(kind_a, m * k, 2 * s as u32),
                    values(kind_b, k * n, 2 * s as u32 + 1),
                );
                let exact = exact((m, n, k), &a, &b);
                let reference = products(Unit16::Whole, (m, n, k), &a, &b);
                let what = format!("{m} {n} {k} {kind_a:?} {kind_b:?}");
                for (way, c) in reference.iter().enumerate() {
                    let error = difference(&inside(c, n), &exact);
                    assert!(error < 1e-3, "{what}, way {way}: {error}");
                    assert!(c.chunks(n + 3).all(|row| row[n..].iter().all(|&v| v == 0.5)), "{what}");
                }
                // one block of k in the long product: the same sums in the same order as the others
                let ways = if k <= KC { 4 } else { 3 };
                assert!(same_bits(&reference[..1], &reference[1..2]), "{what}, columns");
                assert!(same_bits(&reference[..1], &reference[2..3]), "{what}, row by row");
                assert!(same_bits(&reference[..1], &reference[ways - 1..ways]), "{what}, long");
                for unit in Unit16::available() {
                    let results = products(unit, (m, n, k), &a, &b);
                    assert!(same_bits(&results, &reference), "{what}, {unit:?}");
                    let shared = team::with_team(3, || products(unit, (m, n, k), &a, &b));
                    assert!(same_bits(&shared, &reference), "{what}, {unit:?} in threads");
                }
            }
        }
    }

    /// The paths take their own units, the precision of B decides, and C (+)= as with floats.
    #[test]
    fn paths_and_precision() {
        let (m, n, k) = (20, 70, 200);
        let (a, b) = (values(Kind::Activations, m * k, 5), values(Kind::Weights, k * n, 6));
        let rows = Rows { data: &a, stride: k };
        let mut packed = PackedB::empty(Precision::Fixed16);
        packed.set(&Rows { data: &b, stride: n }, k, n);
        assert_eq!(packed.precision(), Precision::Fixed16);
        let float = PackedB::new(&Rows { data: &b, stride: n }, k, n);
        assert_eq!(float.precision(), Precision::Float);
        let reference = {
            let mut c = vec![1f32; m * n];
            product(Way::Fixed16(Unit16::Whole), &rows, &packed, m, &mut c, n, true);
            vec![c]
        };
        let mut floats = vec![1f32; m * n];
        multiply(KernelPath::preferred(), &rows, &float, m, &mut floats, n, true);
        assert!(difference(&reference[0], &floats) < 1e-3);
        for path in KernelPath::available() {
            let mut c = vec![1f32; m * n];
            multiply(path, &rows, &packed, m, &mut c, n, true);
            assert!(same_bits(&[c], &reference), "{}", path.name());
            let mut c = vec![1f32; m * n];
            let a = Columns {
                data: &turn(&a, k),
                stride: m,
            };
            let b = Rows { data: &b, stride: n };
            multiply_long_in(Precision::Fixed16, path, &a, &b, (m, n, k), &mut c, n);
            assert!(same_bits(&[c], &reference), "long, {}", path.name());
        }
    }

    /// Infinity or NaN in a block make their row or column NaN, as with floats, and nothing else.
    #[test]
    fn not_a_number_stays() {
        let (m, n, k) = (8, 20, 150);
        let (mut a, mut b) = (values(Kind::Activations, m * k, 7), values(Kind::Weights, k * n, 8));
        a[3 * k + 100] = f32::NAN;
        b[70 * n + 5] = f32::INFINITY;
        for unit in Unit16::available() {
            let c = &products(unit, (m, n, k), &a, &b)[0];
            for (i, &v) in inside(c, n).iter().enumerate() {
                assert_eq!(v.is_nan(), i / n == 3 || i % n == 5, "{unit:?} {i}");
            }
        }
    }

    /// The largest value of a group comes within 2^15 − 1, never to 2^15, the length of a group within 2^15.5, and the
    /// inverse brings the values back exactly.
    #[test]
    fn scales_keep_the_bounds() {
        let most = (1 << BITS) - 1;
        for largest in [
            1.0f32,
            1.999_999_9,
            1.9999,
            1.5,
            3e-39,
            1e-45,
            0.0,
            6e37,
            f32::MAX,
            0.7,
            1e-20,
        ] {
            for others in [0, 1, 7, 31, 63] {
                // the largest value and as many as large or almost as large
                let group: Vec<f32> = (0..=others).map(|i| largest * (1.0 - i as f32 * 1e-7)).collect();
                let e = exponent(group.iter().fold(0f32, |m, v| m.max(*v)));
                let squares = group.iter().map(|v| (v * power(e.unwrap())).powi(2)).sum();
                let (factor, back) = scale(e, squares);
                let q: Vec<i32> = group.iter().map(|v| i32::from(pair(v * factor, 0.0) as i16)).collect();
                let length = q.iter().map(|&q| f64::from(q).powi(2)).sum::<f64>().sqrt();
                assert!(
                    q[0].abs() <= most && length < 2f64.powf(15.5),
                    "{largest} {others}: {q:?}"
                );
                assert!(largest < 1e-30 || length > 2f64.powf(13.5), "{largest} {others}: {q:?}");
                assert_eq!(factor * back, 1.0, "{largest}");
            }
        }
        assert!(scale(exponent(f32::INFINITY), 0.0).1.is_nan());
        assert!(scale(exponent(1.0), f32::NAN).1.is_nan());
        assert_eq!(pair(2.5, -2.5), 0xfffe_0002);
        assert_eq!(pair(-3.5, 3.5), 0x0004_fffc);
    }

    /// Speed of the products of the line reader in floats and in fixed16 on each unit, by one thread, packing included:
    /// `cargo test --release speed_of_fixed16 -- --ignored --nocapture`. The best of several rounds, as others may use the
    /// processor.
    #[test]
    #[ignore]
    fn speed_of_fixed16() {
        use std::time::Instant;

        use crate::lanes::Unit;

        fn best(mut work: impl FnMut()) -> f64 {
            work();
            let start = Instant::now();
            work();
            let repeat = (0.03 / start.elapsed().as_secs_f64()).ceil().max(1.0) as usize;
            let round = |work: &mut dyn FnMut()| {
                let start = Instant::now();
                (0..repeat).for_each(|_| work());
                start.elapsed().as_secs_f64() / repeat as f64
            };
            (0..9).map(|_| round(&mut work)).fold(f64::MAX, f64::min)
        }
        let mut ways = vec![("float SSE2", Way::Float(Unit::Sse2))];
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            ways.push(("float AVX2", Way::Float(Unit::Avx2)));
        }
        ways.extend(
            Unit16::available()
                .into_iter()
                .map(|unit| ("fixed16", Way::Fixed16(unit))),
        );
        let precision = |way| match way {
            Way::Float(_) => Precision::Float,
            Way::Fixed16(_) => Precision::Fixed16,
        };
        for (m, n, k) in [(96, 768, 256), (3, 768, 192)] {
            let (a, b) = (values(Kind::Activations, m * k, 1), values(Kind::Weights, k * n, 2));
            let exact = exact((m, n, k), &a, &b);
            let (a, b) = (Rows { data: &a, stride: k }, Rows { data: &b, stride: n });
            for &(name, way) in &ways {
                let mut packed = PackedB::empty(precision(way));
                let pack = best(|| packed.set(&b, k, n));
                let mut c = vec![0f32; m * n];
                let time = best(|| product(way, &a, &packed, m, &mut c, n, false));
                let error = difference(&c, &exact);
                let rate = (m * n * k) as f64 / time / 1e9;
                println!(
                    "{m}×{n}×{k} {name} {way:?}: {:.1} µs ({rate:.1} GMAC/s), packing B {:.1} µs, error {error:.1e}",
                    time * 1e6,
                    pack * 1e6
                );
            }
        }
        let (m, n, k) = (768, 256, 5000);
        let (a, b) = (values(Kind::Gradients, k * m, 3), values(Kind::Activations, k * n, 4));
        let exact = exact((m, n, k), &turn(&a, m), &b);
        let (a, b) = (Columns { data: &a, stride: m }, Rows { data: &b, stride: n });
        for &(name, way) in &ways {
            let mut c = vec![0f32; m * n];
            let time = best(|| {
                c.fill(0.0);
                long_product(way, &a, &b, (m, n, k), &mut c, n);
            });
            let error = difference(&c, &exact);
            let rate = (m * n * k) as f64 / time / 1e9;
            println!(
                "gradient {m}×{n} over {k} {name} {way:?}: {:.2} ms ({rate:.1} GMAC/s), error {error:.1e}",
                time * 1e3
            );
        }
    }
}
