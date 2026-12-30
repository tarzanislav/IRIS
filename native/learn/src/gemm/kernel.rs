//! The small kernels of the product: a block of C kept in registers while they run along k. How many rows and columns the
//! block has goes by the registers of the path – twelve sums, two of B and one of A fill the sixteen of x86-64. Rows left
//! over at the end, and the few lines still running in an LSTM, have narrow blocks with more columns, so that no
//! multiplication is wasted on missing rows.

use super::NR;
use crate::lanes::{kernel, Register};

/// Where panels of A are: element (i, k) of panel p is `values[p · panel + i · row + k · next]`.
#[derive(Clone, Copy)]
pub(super) struct Left {
    pub values: *const f32,
    pub row: usize,
    pub next: usize,
    pub panel: usize,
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

kernel! {
    /// `rows` rows of C from the panels of A and a whole block of B of the given depth.
    ///
    /// # Safety
    /// The unit is one of this processor, A, B and C have the values of the block, B starts at a multiple of 64 bytes.
    block = block_on(depth: usize, a: Left, rows: usize, b: *const f32, columns: usize, c: *mut f32, stride: usize, add: bool)
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn block_on<R: Register>(
    depth: usize,
    a: Left,
    rows: usize,
    b: *const f32,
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
    // four or five rows are worth a pass of their own next to the full panels, fewer go through the narrow kernels
    let (full, rest) = (rows / 6, rows % 6);
    for n0 in (0..columns).step_by(NR) {
        let b = b.add(n0 * depth);
        for p in 0..full {
            panel::<R, 6>(depth, a, p, b, c.at(p * 6, n0));
        }
        match rest {
            5 => panel::<R, 5>(depth, a, full, b, c.at(full * 6, n0)),
            4 => panel::<R, 4>(depth, a, full, b, c.at(full * 6, n0)),
            _ => {}
        }
    }
    let last = c.at(full * 6, 0);
    match rest {
        3 => narrow::<R, 3, 4>(depth, a, full, b, last),
        2 => narrow::<R, 2, 4>(depth, a, full, b, last),
        1 => narrow::<R, 1, 8>(depth, a, full, b, last),
        _ => {}
    }
}

/// `ROWS` rows (many) × one panel of B: at once where the registers are enough, else in two halves of eight columns.
#[inline(always)]
unsafe fn panel<R: Register, const ROWS: usize>(depth: usize, a: Left, p: usize, b: *const f32, c: Target) {
    if R::LANES == 8 {
        tile::<R, ROWS, 2>(depth, a, p, b, c);
    } else if R::COUNT >= 32 {
        tile::<R, ROWS, 4>(depth, a, p, b, c);
    } else {
        tile::<R, ROWS, 2>(depth, a, p, b, c);
        if c.columns > 2 * R::LANES {
            tile::<R, ROWS, 2>(depth, a, p, b.add(2 * R::LANES), c.at(0, 2 * R::LANES));
        }
    }
}

/// `ROWS` rows (one to three) against all panels of the block, `WIDTH` registers of columns at a time.
#[inline(always)]
unsafe fn narrow<R: Register, const ROWS: usize, const WIDTH: usize>(
    depth: usize,
    a: Left,
    p: usize,
    b: *const f32,
    c: Target,
) {
    let (panels, group) = (c.columns.div_ceil(NR), (WIDTH * R::LANES / NR).max(1));
    let mut j = 0;
    while j + group <= panels {
        tile::<R, ROWS, WIDTH>(depth, a, p, b.add(j * NR * depth), c.at(0, j * NR));
        j += group;
    }
    while j < panels {
        panel::<R, ROWS>(depth, a, p, b.add(j * NR * depth), c.at(0, j * NR));
        j += 1;
    }
}

/// The kernel itself: `ROWS` rows of panel `p` of A × `WIDTH` registers of columns from the panels at `b`.
#[inline(always)]
unsafe fn tile<R: Register, const ROWS: usize, const WIDTH: usize>(
    depth: usize,
    a: Left,
    p: usize,
    b: *const f32,
    c: Target,
) {
    let mut a_k = a.values.add(p * a.panel);
    let mut b_k = b;
    // C is written at the end: asked for now, it comes while the sums run
    for i in 0..ROWS {
        let row = c.values.wrapping_add(i * c.stride);
        for column in (0..WIDTH * R::LANES).step_by(NR) {
            R::prefetch(row.wrapping_add(column));
        }
        R::prefetch(row.wrapping_add(WIDTH * R::LANES - 1));
    }
    let at = |w: usize| w * R::LANES / NR * NR * depth + w * R::LANES % NR;
    let mut sums = [[R::splat(0.0); WIDTH]; ROWS];
    for _ in 0..depth {
        if ROWS < WIDTH && R::FUSED {
            // the values of A stay while those of B pass: with twelve sums there is room for one register of B only
            let mut x = [R::splat(0.0); ROWS];
            for (i, x) in x.iter_mut().enumerate() {
                *x = R::splat(*a_k.add(i * a.row));
            }
            for w in 0..WIDTH {
                let v = R::load_aligned(b_k.add(at(w)));
                for (x, sums) in x.iter().zip(&mut sums) {
                    sums[w] = x.mul_add(v, sums[w]);
                }
            }
            a_k = a_k.add(a.next);
            b_k = b_k.add(NR);
            continue;
        }
        for (i, sums) in sums.iter_mut().enumerate() {
            let x = R::splat(*a_k.add(i * a.row));
            for (w, sum) in sums.iter_mut().enumerate() {
                *sum = x.mul_add(R::load_aligned(b_k.add(at(w))), *sum);
            }
        }
        a_k = a_k.add(a.next);
        b_k = b_k.add(NR);
    }
    for (i, sums) in sums.iter().enumerate() {
        let row = c.values.add(i * c.stride);
        for (w, sum) in sums.iter().enumerate() {
            let column = w * R::LANES;
            if column < c.columns {
                let (target, count) = (row.add(column), c.columns - column);
                let sum = if c.add {
                    sum.add(R::load_part(target, count))
                } else {
                    *sum
                };
                sum.store_part(target, count);
            }
        }
    }
}
