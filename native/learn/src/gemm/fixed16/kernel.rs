//! The small kernels of fixed16, shaped as those of floats (`gemm/kernel.rs`): a block of C kept in registers, now as
//! int32 sums of one block of [`STEP`] along k. At the end of each such block the sums become floats, are multiplied by
//! the scales of their row and column (powers of two: exactly) and added to the float sums of the tile; those go to C at
//! the end. So each value of C is summed in the same order on every unit and in every tile it may fall into.

use super::pairs::Pairs;
use super::{Unit16, BITS, LENGTH, STEP};
use crate::gemm::{MR, NR};
use crate::lanes::Register;

/// Packed A: the pair q (a word of two int16, k = 2q and 2q + 1) of row i of panel p is `data[p · panel + q · next + i]`,
/// the scale of its block s `scales[p · panel_scales + s · next + i]`.
#[derive(Clone, Copy)]
pub(super) struct Left {
    pub data: *const u32,
    pub scales: *const f32,
    pub panel: usize,
    pub panel_scales: usize,
    pub next: usize,
}

/// Packed panels of B: the pair q of column j of panel p is `data[p · panel + q · NR + j]`, the scale of its block s
/// `scales[p · panel_scales + s · NR + j]`.
#[derive(Clone, Copy)]
pub(super) struct Right {
    pub data: *const u32,
    pub scales: *const f32,
    pub panel: usize,
    pub panel_scales: usize,
}

impl Right {
    #[inline(always)]
    unsafe fn panels_from(self, j: usize) -> Self {
        Self {
            data: self.data.add(j * self.panel),
            scales: self.scales.add(j * self.panel_scales),
            ..self
        }
    }
}

/// C, or the part of it one tile computes.
#[derive(Clone, Copy)]
struct Target {
    values: *mut f32,
    stride: usize,
    /// columns that exist (a tile may be wider)
    columns: usize,
    add: bool,
}

impl Target {
    #[inline(always)]
    unsafe fn at(self, row: usize, column: usize) -> Self {
        Self {
            values: self.values.add(row * self.stride + column),
            columns: self.columns - column,
            ..self
        }
    }
}

/// `name(unit, …)`: `generic::<P>(…)` built with the instructions of the unit.
macro_rules! units {
    ($(#[$note:meta])* $name:ident = $generic:ident ( $($a:ident : $t:ty),* $(,)? )) => {
        $(#[$note])*
        #[allow(clippy::too_many_arguments)]
        pub(super) unsafe fn $name(unit: Unit16, $($a: $t),*) {
            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx2")]
            unsafe fn avx2($($a: $t),*) {
                $generic::<super::pairs::Avx2Pairs>($($a),*)
            }
            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx2,avxvnni")]
            unsafe fn vnni($($a: $t),*) {
                $generic::<super::pairs::VnniPairs>($($a),*)
            }
            match unit {
                #[cfg(target_arch = "x86_64")]
                Unit16::Avx2 => avx2($($a),*),
                #[cfg(target_arch = "x86_64")]
                Unit16::AvxVnni => vnni($($a),*),
                #[cfg(target_arch = "x86_64")]
                Unit16::Sse2 => $generic::<super::pairs::Sse2Pairs>($($a),*),
                #[cfg(target_arch = "aarch64")]
                Unit16::Neon => $generic::<super::pairs::NeonPairs>($($a),*),
                _ => $generic::<super::pairs::Whole>($($a),*),
            }
        }
    };
}
units! {
    /// `lanes` values from each of `depth` rows `stride` apart (lane l of row x at `source[x · stride + l]`) as words of
    /// pairs, the pair q of lane l at `words[q · apart + l]`, with a scale for each lane and block of [`STEP`], that of the
    /// block s at `scales[s · apart + l]`. Lanes are read and written by whole registers: `apart` has them all, `source`
    /// is read up to `lanes` rounded up to 8 in each row.
    ///
    /// # Safety
    /// The unit is one of this processor; the source, words and scales have those values.
    quantize = quantize_on(source: *const f32, stride: usize, lanes: usize, depth: usize, words: *mut u32, apart: usize, scales: *mut f32)
}

#[inline(always)]
unsafe fn quantize_on<P: Pairs>(
    source: *const f32,
    stride: usize,
    lanes: usize,
    depth: usize,
    words: *mut u32,
    apart: usize,
    scales: *mut f32,
) {
    let zero = P::Float::splat(0.0);
    for (s, k0) in (0..depth).step_by(STEP).enumerate() {
        let (rows, scales, words) = ((depth - k0).min(STEP), scales.add(s * apart), words.add(k0 / 2 * apart));
        // two registers of lanes at once (the second as the first where there is one only), two sums for each: none
        // waits for the one before; the same order on every unit
        for l0 in (0..lanes).step_by(2 * P::LANES) {
            let lanes = [l0, if l0 + P::LANES < lanes { l0 + P::LANES } else { l0 }];
            let row = |x: usize, g: usize| P::Float::load(source.add((k0 + x) * stride + lanes[g]));
            let mut largest = [[zero; 2]; 2];
            for x in (0..rows).step_by(2) {
                for (g, largest) in largest.iter_mut().enumerate() {
                    largest[0] = P::larger(largest[0], row(x, g));
                    if x + 1 < rows {
                        largest[1] = P::larger(largest[1], row(x + 1, g));
                    }
                }
            }
            let factors = largest.map(|[a, b]| first_power::<P>(P::larger(a, b)));
            let square = |x: usize, g: usize| {
                let v = row(x, g).mul(factors[g]);
                v.mul(v)
            };
            let mut squares = [[zero; 2]; 2];
            for x in (0..rows).step_by(2) {
                for (g, squares) in squares.iter_mut().enumerate() {
                    squares[0] = squares[0].add(square(x, g));
                    if x + 1 < rows {
                        squares[1] = squares[1].add(square(x + 1, g));
                    }
                }
            }
            for g in 0..2 {
                let [a, b] = squares[g];
                let (factor, back) = powers::<P>(factors[g], a.add(b));
                back.store(scales.add(lanes[g]));
                for q in 0..rows.div_ceil(2) {
                    let high = if 2 * q + 1 < rows {
                        row(2 * q + 1, g).mul(factor)
                    } else {
                        zero
                    };
                    P::store_words(row(2 * q, g).mul(factor), high, words.add(q * apart + lanes[g]));
                }
            }
        }
    }
}

/// The power of two that brings the `largest` magnitude of a group within 2^[`BITS`] − 1 when rounded: 2^(BITS − 1) over
/// the power at or below it, halved where it would round up to 2^BITS. Groups of zeros or of the smallest numbers get
/// 2¹²⁶, infinity zero (and NaN as its squares).
#[inline(always)]
unsafe fn first_power<P: Pairs>(largest: P::Float) -> P::Float {
    let most = P::Float::splat(2f32.powi(126));
    let factor = P::Float::splat((1 << (BITS - 1)) as f32).div(P::power_below(largest));
    let factor = P::above(factor, most, most, factor);
    // the float just below 2^BITS − ½
    let limit = P::Float::splat(f32::from_bits(((1 << BITS) as f32 - 0.5).to_bits() - 1));
    P::above(largest.mul(factor), limit, factor.mul(P::Float::splat(0.5)), factor)
}

/// The power of two for a group whose values times `factor` have the sum of squares `squares` – smaller until their length
/// is within [`LENGTH`] – and its inverse, which brings the products back. A group with infinity or NaN (which the largest
/// value passes by, but not the squares) gets NaN back, so its row or column of C is NaN, as with floats.
#[inline(always)]
unsafe fn powers<P: Pairs>(factor: P::Float, squares: P::Float) -> (P::Float, P::Float) {
    // values below 2^15 have squares below 2^36 · 64: three halvings at most
    let (half, one, most) = (P::Float::splat(0.5), P::Float::splat(1.0), LENGTH * LENGTH);
    let mut factor = factor;
    for times in [1.0, 4.0, 16.0] {
        factor = factor.mul(P::above(squares, P::Float::splat(times * most), half, one));
    }
    let finite = P::Float::splat(f32::MAX);
    let back = P::above(finite, squares, one.div(factor), P::Float::splat(f32::NAN));
    (P::above(finite, squares, factor, P::Float::splat(0.0)), back)
}

units! {
    /// `rows` rows of C from the packed panels of A and a whole block of B (at most [`crate::gemm::KC`] deep).
    ///
    /// # Safety
    /// The unit is one of this processor, A, B and C have the values of the block, the pairs of B start at a multiple of
    /// 64 bytes.
    block = block_on(depth: usize, a: Left, rows: usize, b: Right, columns: usize, c: *mut f32, stride: usize, add: bool)
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn block_on<P: Pairs>(
    depth: usize,
    a: Left,
    rows: usize,
    b: Right,
    columns: usize,
    c: *mut f32,
    stride: usize,
    add: bool,
) {
    let c = Target {
        values: c,
        stride,
        columns,
        add,
    };
    let (full, rest) = (rows / MR, rows % MR);
    for j in 0..columns.div_ceil(NR) {
        let (b, n0) = (b.panels_from(j), j * NR);
        for p in 0..full {
            panel::<P, MR>(depth, a, p, b, c.at(p * MR, n0));
        }
        match rest {
            5 => panel::<P, 5>(depth, a, full, b, c.at(full * MR, n0)),
            4 => panel::<P, 4>(depth, a, full, b, c.at(full * MR, n0)),
            _ => {}
        }
    }
    let last = c.at(full * MR, 0);
    match rest {
        3 => narrow::<P, 3, 4>(depth, a, full, b, last),
        2 => narrow::<P, 2, 4>(depth, a, full, b, last),
        1 => narrow::<P, 1, 8>(depth, a, full, b, last),
        _ => {}
    }
}

/// `ROWS` rows (many) × one panel of B: at once where the registers are enough, else in two halves of eight columns.
#[inline(always)]
unsafe fn panel<P: Pairs, const ROWS: usize>(depth: usize, a: Left, p: usize, b: Right, c: Target) {
    if P::LANES == 8 {
        tile::<P, ROWS, 2>(depth, a, p, b, 0, c);
    } else if P::COUNT >= 32 {
        tile::<P, ROWS, 4>(depth, a, p, b, 0, c);
    } else {
        tile::<P, ROWS, 2>(depth, a, p, b, 0, c);
        if c.columns > 2 * P::LANES {
            tile::<P, ROWS, 2>(depth, a, p, b, 2 * P::LANES, c.at(0, 2 * P::LANES));
        }
    }
}

/// `ROWS` rows (one to three: the steps of an LSTM) against all panels of the block, `WIDTH` registers of columns at a time.
#[inline(always)]
unsafe fn narrow<P: Pairs, const ROWS: usize, const WIDTH: usize>(
    depth: usize,
    a: Left,
    p: usize,
    b: Right,
    c: Target,
) {
    let (panels, group) = (c.columns.div_ceil(NR), (WIDTH * P::LANES / NR).max(1));
    let mut j = 0;
    while j + group <= panels {
        tile::<P, ROWS, WIDTH>(depth, a, p, b.panels_from(j), 0, c.at(0, j * NR));
        j += group;
    }
    while j < panels {
        panel::<P, ROWS>(depth, a, p, b.panels_from(j), c.at(0, j * NR));
        j += 1;
    }
}

/// The kernel itself: `ROWS` rows of panel `p` of A × `WIDTH` registers of columns of the panels at `b`, from the column
/// `first` of the first one on.
#[inline(always)]
unsafe fn tile<P: Pairs, const ROWS: usize, const WIDTH: usize>(
    depth: usize,
    a: Left,
    p: usize,
    b: Right,
    first: usize,
    c: Target,
) {
    for i in 0..ROWS {
        let row = c.values.wrapping_add(i * c.stride);
        for column in (0..WIDTH * P::LANES).step_by(NR) {
            P::Float::prefetch(row.wrapping_add(column));
        }
        P::Float::prefetch(row.wrapping_add(WIDTH * P::LANES - 1));
    }
    // register w: its panel and its first column there
    let place = |w: usize| ((first + w * P::LANES) / NR, (first + w * P::LANES) % NR);
    let pairs_at = |w: usize| place(w).0 * b.panel + place(w).1;
    let scales_at = |w: usize| place(w).0 * b.panel_scales + place(w).1;
    let (a_data, a_scales) = (a.data.add(p * a.panel), a.scales.add(p * a.panel_scales));
    let mut sums = [[P::Float::splat(0.0); WIDTH]; ROWS];
    for (s, k0) in (0..depth).step_by(STEP).enumerate() {
        let mut a_k = a_data.add(k0 / 2 * a.next);
        let mut b_k = b.data.add(k0 / 2 * NR);
        let mut whole = [[P::zero(); WIDTH]; ROWS];
        for _ in 0..(depth - k0).min(STEP).div_ceil(2) {
            let columns: [P::Columns; WIDTH] = std::array::from_fn(|w| P::columns(b_k.add(pairs_at(w))));
            for (i, whole) in whole.iter_mut().enumerate() {
                let x = P::pair(a_k.add(i));
                for (sum, columns) in whole.iter_mut().zip(&columns) {
                    *sum = sum.madd(x, *columns);
                }
            }
            a_k = a_k.add(a.next);
            b_k = b_k.add(NR);
        }
        // powers of two: the products are exact (unless they fall below the normal floats), and every unit does the same
        // two multiplications and one addition, never fused
        for (i, (sums, whole)) in sums.iter_mut().zip(&whole).enumerate() {
            let x = P::Float::splat(*a_scales.add(s * a.next + i));
            for (w, (sum, whole)) in sums.iter_mut().zip(whole).enumerate() {
                let scale = x.mul(P::Float::load(b.scales.add(s * NR + scales_at(w))));
                *sum = sum.add(whole.float().mul(scale));
            }
        }
    }
    for (i, sums) in sums.iter().enumerate() {
        let row = c.values.add(i * c.stride);
        for (w, sum) in sums.iter().enumerate() {
            let column = w * P::LANES;
            if column < c.columns {
                let (target, count) = (row.add(column), c.columns - column);
                let sum = if c.add {
                    sum.add(P::Float::load_part(target, count))
                } else {
                    *sum
                };
                sum.store_part(target, count);
            }
        }
    }
}
