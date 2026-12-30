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
use crate::lanes::{Aligned, MOST};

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

/// Words of pairs and scales of a panel of B, `depth` deep.
fn sizes(depth: usize) -> (usize, usize) {
    (NR * depth.div_ceil(2), NR * depth.div_ceil(STEP))
}

/// Where a panel of B begins and how deep it is: (k0, n0, depth).
type Place = (usize, usize, usize);

/// The words of pairs and the scales of a panel of B.
type Panel<'a> = (&'a mut [u32], &'a mut [f32]);

/// The panel of the `NR` columns from `n0` on of the rows `k0 … k0 + depth` of B (`n` columns) as words of pairs and scales.
#[allow(clippy::too_many_arguments)]
fn pack_panel(
    unit: Unit16,
    b: &impl PackB,
    (k0, n0, depth): (usize, usize, usize),
    n: usize,
    words: &mut [u32],
    scales: &mut [f32],
) {
    assert!(words.len() >= sizes(depth).0 && scales.len() >= sizes(depth).1);
    let mut quantize = |values: &[f32], stride: usize| {
        assert!(values.len() >= (depth - 1) * stride + NR);
        // SAFETY: the unit is one of this processor; the source, words and scales are as long as they need be (checked)
        unsafe {
            kernel::quantize(
                unit,
                values.as_ptr(),
                stride,
                NR,
                depth,
                words.as_mut_ptr(),
                NR,
                scales.as_mut_ptr(),
            )
        }
    };
    // straight from the matrix where its rows lie as they are (the columns past n, read too, mean nothing)
    match b.along_k(k0, n0) {
        Some((values, stride)) if values.len() >= (depth - 1) * stride + NR => quantize(values, stride),
        _ => with_scratch(1, NR * depth, |values| {
            b.pack(values, n0, NR.min(n - n0), k0, depth);
            quantize(values, NR);
        }),
    }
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
        // the bits are the same with any unit
        let unit = Unit16::new(KernelPath::preferred());
        let width = n.next_multiple_of(NR);
        let count = width * k.div_ceil(2);
        self.scales = room(count, 0);
        let (words, scales) = split(self.memory.room(room(count, width * k.div_ceil(STEP))), count);
        let blocks = words
            .chunks_mut(width * KC / 2)
            .zip(scales.chunks_mut(width * KC / STEP));
        let panels = blocks.enumerate().flat_map(|(block, (words, scales))| {
            let depth = KC.min(k - block * KC);
            let (count, scale_count) = sizes(depth);
            let panels = words.chunks_mut(count).zip(scales.chunks_mut(scale_count)).enumerate();
            panels.map(move |(j, panel)| ((block * KC, j * NR, depth), panel))
        });
        let pack = |(at, (words, scales)): (Place, Panel)| pack_panel(unit, b, at, n, words, scales);
        if width * k < SMALL {
            panels.for_each(pack);
        } else {
            team::each(panels, |_, panel| pack(panel));
        }
    }

    /// The panels of the block of rows from `k0` on, for a matrix of `n` columns and `k` rows.
    fn right(&self, k0: usize, n: usize, k: usize) -> kernel::Right {
        let (width, depth) = (n.next_multiple_of(NR), KC.min(k - k0));
        let (count, scale_count) = sizes(depth);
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
        let (range, add) = (k0..k.min(k0 + KC), add || k0 > 0);
        block(unit, a, (m0, rows), range, b.right(k0, n, k), n, c, stride, add);
    }
}

/// What one block of B (the rows `range` of it, all `n` columns, packed) gives to the `rows` (at most [`MC`]) rows of C from
/// the row `m0` of A on; A is turned into whole numbers here.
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
    assert!(b.panel == sizes(depth).0 && b.panel_scales == sizes(depth).1);
    let (pairs, blocks) = (depth.div_ceil(2), depth.div_ceil(STEP));
    let mut run = |a: kernel::Left| {
        // SAFETY: the unit is one of this processor; A has the rows (as made below), B whole panels of the columns (as its
        // sizes say, checked where it is made) and C the values of the block (checked above)
        unsafe { kernel::block(unit, depth, a, rows, b, n, c.as_mut_ptr(), stride, add) }
    };
    // straight from a matrix whose columns lie as they are (a transposed one), all the rows at once: the lanes past them,
    // read and written too, mean nothing
    let apart = rows.next_multiple_of(MOST);
    if let Some((values, step)) = a
        .along_k(m0, k0)
        .filter(|(v, step)| v.len() >= (depth - 1) * step + apart)
    {
        return with_scratch(3, room(apart * pairs, apart * blocks), |memory| {
            let (words, scales) = split(memory, apart * pairs);
            // SAFETY: the unit is one of this processor; the source has the lanes (checked), words and scales their room
            unsafe {
                kernel::quantize(
                    unit,
                    values.as_ptr(),
                    step,
                    rows,
                    depth,
                    words.as_mut_ptr(),
                    apart,
                    scales.as_mut_ptr(),
                )
            };
            run(kernel::Left {
                data: words.as_ptr(),
                scales: scales.as_ptr(),
                panel: MR,
                next: apart,
                row: 1,
                panel_scales: MR,
                next_scale: apart,
                row_scale: 1,
            })
        });
    }
    // straight from a matrix whose rows lie as they are, row by row
    if let Some((values, apart_rows)) = a.in_place(m0, k0) {
        assert!(values.len() >= (rows - 1) * apart_rows + depth);
        let apart = pairs.next_multiple_of(MOST);
        return with_scratch(3, room(rows * apart, rows * blocks), |memory| {
            let (words, scales) = split(memory, rows * apart);
            // SAFETY: the unit is one of this processor; the source has the rows (checked), words and scales their room
            unsafe {
                kernel::quantize_rows(
                    unit,
                    values.as_ptr(),
                    apart_rows,
                    rows,
                    depth,
                    words.as_mut_ptr(),
                    apart,
                    scales.as_mut_ptr(),
                )
            };
            run(kernel::Left {
                data: words.as_ptr(),
                scales: scales.as_ptr(),
                panel: MR * apart,
                next: 1,
                row: apart,
                panel_scales: MR * blocks,
                next_scale: 1,
                row_scale: blocks,
            })
        });
    }
    // else panel by panel, each read as eight lanes: the two past the panel take values of the next row (or past the last
    // panel), which mean nothing
    let panels = rows.div_ceil(MR);
    let (count, scale_count) = (MOST * pairs, MOST * blocks);
    with_scratch(0, panels * MR * depth + MOST - MR, |values| {
        a.pack_all(&mut values[..panels * MR * depth], m0, rows, k0, depth);
        with_scratch(3, room(panels * count, panels * scale_count), |memory| {
            let (words, scales) = split(memory, panels * count);
            for p in 0..panels {
                let (source, words, scales) = (
                    &values[p * MR * depth..],
                    &mut words[p * count..],
                    &mut scales[p * scale_count..],
                );
                assert!(source.len() >= (depth - 1) * MR + MOST && words.len() >= count && scales.len() >= scale_count);
                // SAFETY: as above
                unsafe {
                    kernel::quantize(
                        unit,
                        source.as_ptr(),
                        MR,
                        MOST,
                        depth,
                        words.as_mut_ptr(),
                        MOST,
                        scales.as_mut_ptr(),
                    )
                };
            }
            run(kernel::Left {
                data: words.as_ptr(),
                scales: scales.as_ptr(),
                panel: count,
                next: MOST,
                row: 1,
                panel_scales: scale_count,
                next_scale: MOST,
                row_scale: 1,
            })
        })
    })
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
    let panels = n.div_ceil(NR);
    let (count, scale_count) = sizes(KC.min(range.len()));
    with_scratch(4, room(panels * count, panels * scale_count), |memory| {
        for k0 in range.clone().step_by(KC) {
            let depth = KC.min(range.end - k0);
            let (count, scale_count) = sizes(depth);
            let (words, scales) = split(memory, panels * count);
            let parts = words.chunks_exact_mut(count).zip(scales.chunks_exact_mut(scale_count));
            for (j, (words, scales)) in parts.enumerate() {
                pack_panel(unit, b, (k0, j * NR, depth), n, words, scales);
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

    /// The worst whole sums: every value of a row and a column as large as it gets and of one sign (or both negative), so
    /// that every product of a block adds up to the most an int32 has to hold, and a lone largest value among zeros. The
    /// bound of the lengths keeps every sum below 2³¹ – also each partial sum, which is the product of shorter parts – so
    /// none wraps around on any unit.
    #[test]
    fn largest_sums_do_not_overflow() {
        let (m, n, k) = (7, 33, 3 * STEP + 5);
        for (x, y) in [
            (1.0f32, 1.0f32),
            (-1.0, -1.0),
            (-3.5e7, 2.0e-3),
            (f32::MAX / 1e3, -1e-30),
        ] {
            let (a, b) = (vec![x; m * k], vec![y; k * n]);
            let expected = f64::from(x) * f64::from(y) * k as f64;
            for unit in Unit16::available() {
                for c in products(unit, (m, n, k), &a, &b) {
                    for &v in &inside(&c, n) {
                        let error = (f64::from(v) - expected).abs() / expected.abs();
                        // the rounding of one value to some 13 bits, nothing like a sum wrapped around
                        assert!(error < 1e-3, "{unit:?} {x} {y}: {v} against {expected}");
                    }
                }
            }
        }
        // one large value among zeros (its square alone sets the scale) and in the column a block of the same sign
        let (mut a, b) = (vec![0f32; m * k], vec![1f32; k * n]);
        a.iter_mut().step_by(k).for_each(|v| *v = 1.0);
        for unit in Unit16::available() {
            let c = &products(unit, (m, n, k), &a, &b)[0];
            assert!(inside(c, n).iter().all(|&v| v == 1.0), "{unit:?}");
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

    /// The largest value of a group comes within 2^15 − 1, never to 2^15, the length of a group within 2^15.5 and not
    /// far below, and the inverse brings the values back.
    #[test]
    fn scales_keep_the_bounds() {
        let most = (1 << BITS) - 1;
        for largest in [
            1.0f32,
            1.999_999_9,
            1.999_97,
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
                // the largest value and as many as large or almost as large, among zeros
                let mut group = vec![0f32; 64 * 8];
                for i in 0..=others {
                    group[i * 8 + 5] = largest * (1.0 - i as f32 * 1e-7);
                }
                let (mut words, mut scales) = (vec![0u32; 32 * 8], vec![0f32; 8]);
                // SAFETY: 64 rows of 8 lanes, 32 pairs of 8 words and 8 scales
                unsafe {
                    kernel::quantize(
                        Unit16::Whole,
                        group.as_ptr(),
                        8,
                        8,
                        64,
                        words.as_mut_ptr(),
                        8,
                        scales.as_mut_ptr(),
                    )
                };
                let q: Vec<i32> = words
                    .iter()
                    .skip(5)
                    .step_by(8)
                    .flat_map(|&w| [w as i16, (w >> 16) as i16])
                    .map(i32::from)
                    .collect();
                let length = q.iter().map(|&q| f64::from(q).powi(2)).sum::<f64>().sqrt();
                assert!(
                    q[0].abs() <= most && length < 2f64.powf(15.5),
                    "{largest} {others}: {q:?}"
                );
                assert!(largest < 1e-30 || length > 2f64.powf(13.5), "{largest} {others}: {q:?}");
                let back = f64::from(q[0]) * f64::from(scales[5]);
                assert!(
                    (back - f64::from(largest)).abs() <= f64::from(scales[5]) / 2.0,
                    "{largest} {others}: {back}"
                );
                assert!(scales[5] > 0.0 && scales[5].is_finite() && scales[4] == 2f32.powi(-126));
            }
        }
    }

    /// Words of pairs and their rounding, the same on every unit, also for lanes read past the end of a group.
    #[test]
    fn words_are_rounded_alike() {
        let values: Vec<f32> = (0..40 * 21).map(|i| ((i * 7919) % 2001) as f32 * 0.003 - 3.0).collect();
        let quantize = |unit| {
            let (mut words, mut scales) = (vec![0u32; 24 * 11], vec![0f32; 24]);
            // SAFETY: 21 rows of 24 lanes 40 apart, 11 pairs of 24 lanes and one block of scales
            unsafe {
                kernel::quantize(
                    unit,
                    values.as_ptr(),
                    40,
                    19,
                    21,
                    words.as_mut_ptr(),
                    24,
                    scales.as_mut_ptr(),
                )
            };
            let bits: Vec<u32> = scales[..19].iter().map(|v| v.to_bits()).collect();
            (
                words.chunks(24).flat_map(|w| w[..19].to_vec()).collect::<Vec<u32>>(),
                bits,
            )
        };
        let reference = quantize(Unit16::Whole);
        let factor = 1.0 / f32::from_bits(reference.1[3]);
        assert_eq!(reference.0[3] as i16, (values[3] * factor).round_ties_even() as i16);
        assert_eq!(
            (reference.0[19 + 3] >> 16) as i16,
            (values[3 * 40 + 3] * factor).round_ties_even() as i16
        );
        assert_eq!(reference.0[10 * 19 + 3] >> 16, 0, "the missing row is zero");
        for unit in Unit16::available() {
            assert_eq!(quantize(unit), reference, "{unit:?}");
        }
    }

    /// Speed of the products of the line reader in floats and in fixed16 on each unit, by one thread, packing included:
    /// `cargo test --release speed_of_fixed16 -- --ignored --nocapture`. The ways take turns, round after round, and each
    /// keeps its best round: others may use the processor.
    #[test]
    #[ignore]
    #[cfg(target_arch = "x86_64")]
    fn speed_of_fixed16() {
        use std::time::Instant;

        use crate::lanes::Unit;

        /// The best time of each piece of work, in seconds.
        fn best(works: &mut [Box<dyn FnMut() + '_>]) -> Vec<f64> {
            let repeats: Vec<usize> = works
                .iter_mut()
                .map(|work| {
                    work();
                    let start = Instant::now();
                    work();
                    (0.01 / start.elapsed().as_secs_f64()).ceil() as usize
                })
                .collect();
            let mut times = vec![f64::MAX; works.len()];
            for _ in 0..15 {
                for ((work, &repeat), time) in works.iter_mut().zip(&repeats).zip(&mut times) {
                    let start = Instant::now();
                    (0..repeat).for_each(|_| work());
                    *time = time.min(start.elapsed().as_secs_f64() / repeat as f64);
                }
            }
            times
        }
        let mut ways = vec![("float", Way::Float(Unit::Sse2))];
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            ways.push(("float", Way::Float(Unit::Avx2)));
        }
        let fixed = Unit16::available().into_iter().filter(|&unit| unit != Unit16::Whole);
        ways.extend(fixed.map(|unit| ("fixed16", Way::Fixed16(unit))));
        let precision = |way| match way {
            Way::Float(_) => Precision::Float,
            Way::Fixed16(_) => Precision::Fixed16,
        };
        // turning 2¹⁶ values into whole numbers: as panels of B and as 96 rows of A along k
        let values16 = values(Kind::Gradients, 1 << 16, 9);
        let units: Vec<Unit16> = Unit16::available();
        let room = |_: &Unit16| (vec![0u32; 1 << 15], vec![0f32; 1 << 11]);
        let (mut memory, mut more): (Vec<_>, Vec<_>) =
            (units.iter().map(room).collect(), units.iter().map(room).collect());
        let mut works: Vec<Box<dyn FnMut()>> = Vec::new();
        for (&unit, (words, scales)) in units.iter().zip(&mut memory) {
            let values = &values16;
            works.push(Box::new(move || {
                for (part, (words, scales)) in words.chunks_mut(1 << 13).zip(scales.chunks_mut(1 << 8)).enumerate() {
                    let (source, rows) = (&values[part << 14..], (1 << 14) / NR);
                    // SAFETY: panels of 1024 rows of 16 lanes, their words and scales
                    unsafe {
                        kernel::quantize(
                            unit,
                            source.as_ptr(),
                            NR,
                            NR,
                            rows,
                            words.as_mut_ptr(),
                            NR,
                            scales.as_mut_ptr(),
                        )
                    };
                }
            }));
        }
        for (&unit, (words, scales)) in units.iter().zip(&mut more) {
            let values = &values16;
            works.push(Box::new(move || {
                // SAFETY: 682 rows of 96 lanes, their words and scales
                unsafe {
                    kernel::quantize(
                        unit,
                        values.as_ptr(),
                        96,
                        96,
                        682,
                        words.as_mut_ptr(),
                        96,
                        scales.as_mut_ptr(),
                    )
                };
            }));
        }
        let times = best(&mut works);
        drop(works);
        for (i, unit) in units.iter().enumerate() {
            let [b, a] = [times[i], times[units.len() + i]].map(|t| t * 1e9 / 65536.0);
            println!("quantizing {unit:?}: B {b:.3} ns, A {a:.3} ns a value");
        }
        for (m, n, k) in [(96, 768, 256), (3, 768, 192)] {
            let (a, b) = (values(Kind::Activations, m * k, 1), values(Kind::Weights, k * n, 2));
            let exact = exact((m, n, k), &a, &b);
            let (a, b) = (Rows { data: &a, stride: k }, Rows { data: &b, stride: n });
            let mut packed: Vec<PackedB> = ways.iter().map(|&(_, way)| PackedB::empty(precision(way))).collect();
            let packing = best(
                &mut packed
                    .iter_mut()
                    .map(|p| Box::new(|| p.set(&b, k, n)) as Box<dyn FnMut()>)
                    .collect::<Vec<_>>(),
            );
            let mut c = vec![vec![0f32; m * n]; ways.len()];
            let mut works: Vec<Box<dyn FnMut()>> = Vec::new();
            for ((&(_, way), packed), c) in ways.iter().zip(&packed).zip(&mut c) {
                works.push(Box::new(move || product(way, &a, packed, m, c, n, false)));
            }
            let times = best(&mut works);
            drop(works);
            for (i, &(name, way)) in ways.iter().enumerate() {
                let error = difference(&c[i], &exact);
                println!(
                    "{m}×{n}×{k} {name} {way:?}: {:.1} µs, packing B {:.1} µs, error {error:.1e}",
                    times[i] * 1e6,
                    packing[i] * 1e6
                );
            }
        }
        let (m, n, k) = (768, 256, 5000);
        let (a, b) = (values(Kind::Gradients, k * m, 3), values(Kind::Activations, k * n, 4));
        let exact = exact((m, n, k), &turn(&a, m), &b);
        let (a, b) = (Columns { data: &a, stride: m }, Rows { data: &b, stride: n });
        let mut c = vec![vec![0f32; m * n]; ways.len()];
        let mut works: Vec<Box<dyn FnMut()>> = Vec::new();
        for (&(_, way), c) in ways.iter().zip(&mut c) {
            works.push(Box::new(move || {
                c.fill(0.0);
                long_product(way, &a, &b, (m, n, k), c, n);
            }));
        }
        let times = best(&mut works);
        drop(works);
        for (i, &(name, way)) in ways.iter().enumerate() {
            let error = difference(&c[i], &exact);
            println!(
                "gradient {m}×{n} over {k} {name} {way:?}: {:.2} ms, error {error:.1e}",
                times[i] * 1e3
            );
        }
    }
}
