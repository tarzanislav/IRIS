//! The product of matrices, C = A · B or C += A · B, as `Gemm.cs`: B is cut into panels of [`NR`] columns and blocks of
//! [`KC`] rows that stay in the cache, A into panels of [`MR`] rows, and a small kernel keeps a block of C in registers.
//! The sources of A and B are read through [`PackA`] and [`PackB`], so they can be a plain matrix, a transposed one or
//! the neighbourhoods of a picture (a convolution) without ever building the large matrix.
//!
//! Every value of C is summed along k in the same way – from zero, block after block of [`KC`] – whatever rows and columns
//! are computed next to it. So it does not depend on how the rows are grouped (six at a time, one row of a last step of an
//! LSTM, a piece of another thread), and all paths with FMA give the same bits, and so do all without it.
//!
//! The values may also be multiplied as whole numbers of 16 bits ([`Precision::Fixed16`], [`fixed16`]): faster, and the
//! same bits on every processor.

mod fixed16;
mod kernel;

use std::cell::Cell;
use std::ops::Range;

use iris_core::kernels::{add_to, KernelPath};
use iris_core::team;

use crate::lanes::{Aligned, Unit};
use fixed16::Unit16;

/// Rows of a panel of A.
pub const MR: usize = 6;
/// Columns of a panel of B.
pub const NR: usize = 16;
/// Rows of B in one block.
pub const KC: usize = 256;
/// Rows of A in one piece of work.
pub const MC: usize = 96;

/// How the values of a product are multiplied; inputs, weights, sums and results are float32 either way.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Precision {
    /// float32 throughout
    #[default]
    Float,
    /// fixed16 v1: the values become int16 as they are packed, with a power of two for each row of A and each column of
    /// B in each block of 64 along k; the products are summed in int32 within a block and in float32 between blocks.
    /// Relative errors about 10⁻⁴ of the largest value of C.
    Fixed16,
}

/// Environment variable that overrides [`Precision::for_processor`]: `float` or `fixed16` (to measure or compare).
pub const PRECISION_VARIABLE: &str = "IRIS_LEARN_PRECISION";

impl Precision {
    /// The faster precision of the products on this processor with this path of kernels, unless [`PRECISION_VARIABLE`] says
    /// otherwise. Measured on computers of five kinds (31 Dec 2026, a whole step of the line reader): fixed16 is faster
    /// with AVX2 (1.3–1.6×) and with SSE2 alone (1.8–2.1×), but slower where the processor has AVX without AVX2, because
    /// the floats take 8 lanes there and the whole numbers only the 4 of SSE2. ARM64 and the reference path keep to floats
    /// until they are measured.
    pub fn for_processor(path: KernelPath) -> Precision {
        match std::env::var(PRECISION_VARIABLE).as_deref().map(str::trim) {
            Ok("float") => Precision::Float,
            Ok("fixed16") => Precision::Fixed16,
            _ => Self::faster(Unit::wide(path), Unit16::new(path)),
        }
    }

    /// The faster precision for the units that would run.
    fn faster(floats: Unit, whole: Unit16) -> Precision {
        match (floats, whole) {
            (Unit::Avx, _) => Precision::Float,
            (_, Unit16::Avx2 | Unit16::AvxVnni | Unit16::Sse2) => Precision::Fixed16,
            _ => Precision::Float,
        }
    }
}

/// A precision with the unit of this processor for it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Way {
    Float(Unit),
    Fixed16(Unit16),
}

impl Way {
    fn new(path: KernelPath, precision: Precision) -> Self {
        match precision {
            Precision::Float => Way::Float(Unit::wide(path)),
            Precision::Fixed16 => Way::Fixed16(Unit16::new(path)),
        }
    }
}

/// A left matrix A (m × k).
pub trait PackA: Sync {
    /// Writes the rows `m0 .. m0 + rows` and the columns `k0 .. k0 + depth` column after column, [`MR`] values each (rows
    /// past `rows` as zeros).
    fn pack(&self, target: &mut [f32], m0: usize, rows: usize, k0: usize, depth: usize);

    /// All the panels of the `rows` (more than [`MR`]) rows, one after another.
    fn pack_all(&self, target: &mut [f32], m0: usize, rows: usize, k0: usize, depth: usize) {
        for (p, panel) in target.chunks_exact_mut(MR * depth).enumerate() {
            self.pack(panel, m0 + p * MR, MR.min(rows - p * MR), k0, depth);
        }
    }

    /// The values from row `m0` and column `k0` on and the distance of rows, when a row lies in memory as it is: the kernel
    /// then reads it in place and nothing is packed.
    fn in_place(&self, m0: usize, k0: usize) -> Option<(&[f32], usize)> {
        let _ = (m0, k0);
        None
    }

    /// The values from row `m0` and column `k0` on and the distance of columns, when a column lies in memory as it is (a
    /// transposed matrix): element (m0 + i, k0 + x) is `values[x · distance + i]`. Fixed16 then reads it in place.
    fn along_k(&self, m0: usize, k0: usize) -> Option<(&[f32], usize)> {
        let _ = (m0, k0);
        None
    }
}

/// A right matrix B (k × n).
pub trait PackB: Sync {
    /// Writes the columns `n0 .. n0 + columns` of the rows `k0 .. k0 + depth` row after row, [`NR`] values each (columns
    /// past `columns` as zeros).
    fn pack(&self, target: &mut [f32], n0: usize, columns: usize, k0: usize, depth: usize);

    /// The panels of all `n` columns, one after another.
    fn pack_all(&self, target: &mut [f32], n: usize, k0: usize, depth: usize) {
        for (panel, n0) in target.chunks_exact_mut(NR * depth).zip((0..n).step_by(NR)) {
            self.pack(panel, n0, NR.min(n - n0), k0, depth);
        }
    }

    /// The values from row `k0` and column `n0` on and the distance of rows, when a row lies in memory as it is: element
    /// (k0 + x, n0 + j) is `values[x · distance + j]`. Fixed16 then reads it in place.
    fn along_k(&self, k0: usize, n0: usize) -> Option<(&[f32], usize)> {
        let _ = (k0, n0);
        None
    }
}

/// A matrix by rows: element (r, c) is `data[r · stride + c]`.
#[derive(Clone, Copy)]
pub struct Rows<'a> {
    pub data: &'a [f32],
    pub stride: usize,
}

/// The same, transposed: element (r, c) is `data[c · stride + r]`.
#[derive(Clone, Copy)]
pub struct Columns<'a> {
    pub data: &'a [f32],
    pub stride: usize,
}

/// Work (multiplications) below which waking other threads costs more than it brings.
const SMALL: usize = 1 << 18;

/// Most parts of a long product, each summed by itself.
const PARTS: usize = 8;

/// `W` values from each of `depth` rows `stride` apart, zeros past `width`.
fn copy_rows<const W: usize>(target: &mut [f32], data: &[f32], stride: usize, width: usize, depth: usize) {
    let rows = target.as_chunks_mut::<W>().0.iter_mut().take(depth);
    for (row, values) in rows.zip(data.chunks(stride)) {
        match values.first_chunk::<W>() {
            Some(whole) if width >= W => *row = *whole,
            _ => {
                *row = [0.0; W];
                row[..width].copy_from_slice(&values[..width]);
            }
        }
    }
}

/// Panels of `W` values from rows `stride` apart, all of them at once: the source is read row by row, as it lies in memory,
/// so each line of the cache comes once and the next ones are asked for in time.
fn deal_rows<const W: usize>(target: &mut [f32], data: &[f32], stride: usize, width: usize, depth: usize) {
    for (k, values) in data.chunks(stride).take(depth).enumerate() {
        for (panel, values) in target.chunks_exact_mut(W * depth).zip(values[..width].chunks(W)) {
            let row: &mut [f32; W] = panel[k * W..].first_chunk_mut().expect("a panel has all its rows");
            match values.first_chunk::<W>() {
                Some(whole) => *row = *whole,
                None => {
                    *row = [0.0; W];
                    row[..values.len()].copy_from_slice(values);
                }
            }
        }
    }
}

/// Up to `W` sources side by side: `target[k · W + i] = sources[i][k]`, zeros for the sources that are missing. The packing
/// of rows for A (`W` = [`MR`]) and of columns for B (`W` = [`NR`]) from anywhere.
pub fn interleave<const W: usize>(target: &mut [f32], sources: &[&[f32]], depth: usize) {
    let target = &mut target[..depth * W];
    if sources.len() < W {
        target.fill(0.0);
    }
    for (g, group) in sources.chunks(4).enumerate() {
        let mut done = 0;
        if let [a, b, c, d] = *group {
            // four values of four sources turned at once
            let [a, b, c, d] = [a, b, c, d].map(|s| s[..depth].as_chunks::<4>().0);
            let blocks = a.iter().zip(b).zip(c.iter().zip(d));
            for (rows, ((a, b), (c, d))) in target.chunks_exact_mut(4 * W).zip(blocks) {
                for k in 0..4 {
                    rows[k * W + 4 * g..][..4].copy_from_slice(&[a[k], b[k], c[k], d[k]]);
                }
            }
            done = depth / 4 * 4;
        }
        for (i, source) in group.iter().enumerate() {
            for (row, v) in target
                .as_chunks_mut::<W>()
                .0
                .iter_mut()
                .zip(&source[..depth])
                .skip(done)
            {
                row[4 * g + i] = *v;
            }
        }
    }
}

impl PackA for Rows<'_> {
    fn pack(&self, target: &mut [f32], m0: usize, rows: usize, k0: usize, depth: usize) {
        let sources: [&[f32]; MR] = std::array::from_fn(|i| {
            let start = (m0 + i.min(rows - 1)) * self.stride + k0;
            &self.data[start..start + depth]
        });
        interleave::<MR>(target, &sources[..rows], depth);
    }

    fn in_place(&self, m0: usize, k0: usize) -> Option<(&[f32], usize)> {
        Some((&self.data[m0 * self.stride + k0..], self.stride))
    }
}

impl PackA for Columns<'_> {
    fn pack(&self, target: &mut [f32], m0: usize, rows: usize, k0: usize, depth: usize) {
        copy_rows::<MR>(target, &self.data[k0 * self.stride + m0..], self.stride, rows, depth);
    }

    fn pack_all(&self, target: &mut [f32], m0: usize, rows: usize, k0: usize, depth: usize) {
        deal_rows::<MR>(target, &self.data[k0 * self.stride + m0..], self.stride, rows, depth);
    }

    fn along_k(&self, m0: usize, k0: usize) -> Option<(&[f32], usize)> {
        Some((&self.data[k0 * self.stride + m0..], self.stride))
    }
}

impl PackB for Rows<'_> {
    fn pack(&self, target: &mut [f32], n0: usize, columns: usize, k0: usize, depth: usize) {
        copy_rows::<NR>(target, &self.data[k0 * self.stride + n0..], self.stride, columns, depth);
    }

    fn pack_all(&self, target: &mut [f32], n: usize, k0: usize, depth: usize) {
        deal_rows::<NR>(target, &self.data[k0 * self.stride..], self.stride, n, depth);
    }

    fn along_k(&self, k0: usize, n0: usize) -> Option<(&[f32], usize)> {
        Some((&self.data[k0 * self.stride + n0..], self.stride))
    }
}

impl PackB for Columns<'_> {
    fn pack(&self, target: &mut [f32], n0: usize, columns: usize, k0: usize, depth: usize) {
        let sources: [&[f32]; NR] = std::array::from_fn(|j| {
            let start = (n0 + j.min(columns - 1)) * self.stride + k0;
            &self.data[start..start + depth]
        });
        interleave::<NR>(target, &sources[..columns], depth);
    }
}

/// A right matrix packed beforehand, for weights used many times; in its [`Precision`], which the products with it take.
#[derive(Default)]
pub struct PackedB {
    data: Aligned,
    fixed: fixed16::Packed,
    precision: Precision,
    k: usize,
    n: usize,
}

impl PackedB {
    pub fn new(b: &impl PackB, k: usize, n: usize) -> Self {
        Self::new_in(Precision::Float, b, k, n)
    }

    pub fn new_in(precision: Precision, b: &impl PackB, k: usize, n: usize) -> Self {
        let mut packed = Self::empty(precision);
        packed.set(b, k, n);
        packed
    }

    /// Nothing packed yet, for [`Self::set`] in the given precision.
    pub fn empty(precision: Precision) -> Self {
        Self {
            precision,
            ..Self::default()
        }
    }

    pub fn precision(&self) -> Precision {
        self.precision
    }

    /// Packs another matrix into the same memory, in the same precision; the team shares the panels of a large one.
    pub fn set(&mut self, b: &impl PackB, k: usize, n: usize) {
        (self.k, self.n) = (k, n);
        if k == 0 || n == 0 {
            return;
        }
        if self.precision == Precision::Fixed16 {
            return self.fixed.set(b, k, n);
        }
        let width = n.next_multiple_of(NR);
        let blocks = self.data.room(width * k).chunks_mut(width * KC).enumerate();
        let panels = blocks.flat_map(|(block, values)| {
            let depth = values.len() / width;
            let panels = values.chunks_mut(NR * depth).enumerate();
            panels.map(move |(j, panel)| (block * KC, j * NR, depth, panel))
        });
        let pack = |(k0, n0, depth, panel): (usize, usize, usize, &mut [f32])| {
            b.pack(panel, n0, NR.min(n - n0), k0, depth);
        };
        if width * k < SMALL {
            panels.for_each(pack);
        } else {
            team::each(panels, |_, panel| pack(panel));
        }
    }

    /// The panels of the block of rows from `k0` on.
    fn block(&self, k0: usize) -> &[f32] {
        let width = self.n.next_multiple_of(NR);
        &self.data.values()[width * k0..width * self.k.min(k0 + KC)]
    }
}

thread_local! {
    /// Memory of a thread for panels of A, panels of B, parts of a long product and the panels of A and B in fixed16.
    static SCRATCH: [Cell<Aligned>; 5] = const { [const { Cell::new(Aligned::new()) }; 5] };
}

/// Lends the memory `which` of this thread: `length` values, whatever they are.
fn with_scratch<R>(which: usize, length: usize, work: impl FnOnce(&mut [f32]) -> R) -> R {
    let mut memory = SCRATCH.with(|s| s[which].take());
    let result = work(memory.room(length));
    SCRATCH.with(|s| s[which].set(memory));
    result
}

/// C = A · B (`add`: C += A · B) for A m × k and C by rows, `stride` apart, in the precision of B. The rows of C are shared
/// by the team.
pub fn multiply(path: KernelPath, a: &impl PackA, b: &PackedB, m: usize, c: &mut [f32], stride: usize, add: bool) {
    product(Way::new(path, b.precision), a, b, m, c, stride, add);
}

fn product(way: Way, a: &impl PackA, b: &PackedB, m: usize, c: &mut [f32], stride: usize, add: bool) {
    if m == 0 || b.n == 0 {
        return;
    }
    assert!(b.n <= stride && c.len() >= (m - 1) * stride + b.n, "C is too small");
    let work = |piece: usize, c: &mut [f32]| {
        let rows = MC.min(m - piece * MC);
        if b.k == 0 && !add {
            c.chunks_mut(stride).take(rows).for_each(|row| row[..b.n].fill(0.0));
        }
        let unit = match way {
            Way::Float(unit) => unit,
            Way::Fixed16(unit) => {
                assert_eq!(b.precision, Precision::Fixed16, "B is packed in fixed16");
                return fixed16::piece(unit, a, &b.fixed, (b.k, b.n), (piece * MC, rows), c, stride, add);
            }
        };
        assert_eq!(b.precision, Precision::Float, "B is packed in floats");
        for k0 in (0..b.k).step_by(KC) {
            let range = k0..b.k.min(k0 + KC);
            block(
                unit,
                a,
                (piece * MC, rows),
                range,
                b.block(k0),
                b.n,
                c,
                stride,
                add || k0 > 0,
            );
        }
    };
    let pieces = c.chunks_mut(MC * stride).take(m.div_ceil(MC));
    if m <= MC || m * b.n * b.k < SMALL {
        pieces.enumerate().for_each(|(piece, c)| work(piece, c));
    } else {
        team::each(pieces, work);
    }
}

/// What one block of B (the rows `range` of it, all `n` columns) gives to the `rows` (at most [`MC`]) rows of C from the
/// row `m0` of A on.
#[allow(clippy::too_many_arguments)]
fn block(
    unit: Unit,
    a: &impl PackA,
    (m0, rows): (usize, usize),
    range: Range<usize>,
    b: &[f32],
    n: usize,
    c: &mut [f32],
    stride: usize,
    add: bool,
) {
    let (k0, depth) = (range.start, range.len());
    assert!(b.len() >= n.next_multiple_of(NR) * depth && b.as_ptr().addr().is_multiple_of(64));
    assert!(c.len() >= (rows - 1) * stride + n && n <= stride);
    let mut run = |a: kernel::Left| {
        // SAFETY: the unit is one of this processor; B and C have the values the kernel touches (checked above), and so has
        // A (checked where it is made)
        unsafe { kernel::block(unit, depth, a, rows, b.as_ptr(), n, c.as_mut_ptr(), stride, add) }
    };
    if let Some((values, apart)) = a.in_place(m0, k0) {
        assert!(values.len() >= (rows - 1) * apart + depth);
        return run(kernel::Left {
            values: values.as_ptr(),
            row: apart,
            next: 1,
            panel: MR * apart,
        });
    }
    with_scratch(0, rows.next_multiple_of(MR) * depth, |panels| {
        a.pack_all(panels, m0, rows, k0, depth);
        run(kernel::Left {
            values: panels.as_ptr(),
            row: 1,
            next: MR,
            panel: MR * depth,
        });
    });
}

/// C += A · B for a long k and a small C (a gradient of weights: k = all the frames or pixels of a batch). The k is cut into
/// parts by its length alone, each is summed by itself and the parts are added in their order.
pub fn multiply_long(
    path: KernelPath,
    a: &impl PackA,
    b: &impl PackB,
    (m, n, k): (usize, usize, usize),
    c: &mut [f32],
    stride: usize,
) {
    multiply_long_in(Precision::Float, path, a, b, (m, n, k), c, stride);
}

/// [`multiply_long`] in the given precision; in fixed16 each block of 64 rows of k (frames) has its own scales.
pub fn multiply_long_in(
    precision: Precision,
    path: KernelPath,
    a: &impl PackA,
    b: &impl PackB,
    size: (usize, usize, usize),
    c: &mut [f32],
    stride: usize,
) {
    long_product(Way::new(path, precision), a, b, size, c, stride);
}

fn long_product(
    way: Way,
    a: &impl PackA,
    b: &impl PackB,
    (m, n, k): (usize, usize, usize),
    c: &mut [f32],
    stride: usize,
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    let length = k.div_ceil(PARTS).next_multiple_of(KC);
    let parts = k.div_ceil(length);
    if parts == 1 || m * n * k < 4 * SMALL {
        return long_part_on(way, a, b, (m, n), 0..k, c, stride, true);
    }
    let compute = |part: usize, sums: &mut [f32]| {
        let range = part * length..k.min((part + 1) * length);
        long_part_on(way, a, b, (m, n), range, sums, n, false);
    };
    let join = |c: &mut [f32], sums: &[f32]| {
        let rows = c.chunks_mut(stride).zip(sums.chunks_exact(n));
        rows.for_each(|(row, sums)| add_to(&mut row[..n], sums));
    };
    if !team::has_team() {
        return with_scratch(2, m * n, |sums| {
            for part in 0..parts {
                compute(part, sums);
                join(c, sums);
            }
        });
    }
    with_scratch(2, m * n * parts, |all| {
        team::each(all.chunks_exact_mut(m * n), compute);
        let rows = m.div_ceil(4 * PARTS);
        team::each(c.chunks_mut(rows * stride).take(m.div_ceil(rows)), |piece, c| {
            for sums in all.chunks_exact(m * n) {
                join(c, &sums[piece * rows * n..m.min((piece + 1) * rows) * n]);
            }
        });
    });
}

/// The rows `range` of k of a long product in the given precision, by this thread alone; B is packed block by block as it
/// is needed.
#[allow(clippy::too_many_arguments)]
pub(crate) fn long_part(
    precision: Precision,
    path: KernelPath,
    a: &impl PackA,
    b: &impl PackB,
    (m, n): (usize, usize),
    range: Range<usize>,
    c: &mut [f32],
    stride: usize,
    add: bool,
) {
    long_part_on(Way::new(path, precision), a, b, (m, n), range, c, stride, add);
}

#[allow(clippy::too_many_arguments)]
fn long_part_on(
    way: Way,
    a: &impl PackA,
    b: &impl PackB,
    (m, n): (usize, usize),
    range: Range<usize>,
    c: &mut [f32],
    stride: usize,
    add: bool,
) {
    let unit = match way {
        Way::Float(unit) => unit,
        Way::Fixed16(unit) => return fixed16::long_part(unit, a, b, (m, n), range, c, stride, add),
    };
    with_scratch(1, n.next_multiple_of(NR) * KC.min(range.len()), |panels| {
        for k0 in range.clone().step_by(KC) {
            let depth = KC.min(range.end - k0);
            let panels = &mut panels[..n.next_multiple_of(NR) * depth];
            b.pack_all(panels, n, k0, depth);
            for (piece, c) in c.chunks_mut(MC * stride).take(m.div_ceil(MC)).enumerate() {
                let rows = (piece * MC, MC.min(m - piece * MC));
                let add = add || k0 > range.start;
                block(unit, a, rows, k0..k0 + depth, panels, n, c, stride, add);
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{same_bits, Numbers};

    /// All ways to one product: A in place, packed, B by rows and by columns, the long product; every one onto 1.
    fn products(path: KernelPath, (m, n, k): (usize, usize, usize), a: &[f32], b: &[f32]) -> Vec<Vec<f32>> {
        let turn = |v: &[f32], width: usize| {
            let row = |c| v.iter().skip(c).step_by(width).copied();
            (0..width).flat_map(row).collect::<Vec<f32>>()
        };
        let (at, bt, stride) = (turn(a, k), turn(b, n), n + 3);
        let (rows, columns) = (Rows { data: a, stride: k }, Columns { data: &at, stride: m });
        let (b_rows, b_columns) = (Rows { data: b, stride: n }, Columns { data: &bt, stride: k });
        let mut results = vec![vec![1f32; m * stride]; 4];
        multiply(
            path,
            &rows,
            &PackedB::new(&b_rows, k, n),
            m,
            &mut results[0],
            stride,
            true,
        );
        multiply(
            path,
            &columns,
            &PackedB::new(&b_columns, k, n),
            m,
            &mut results[1],
            stride,
            false,
        );
        multiply_long(path, &columns, &b_rows, (m, n, k), &mut results[2], stride);
        // row by row, as the last steps of an LSTM
        for (r, c) in results[3].chunks_mut(stride).enumerate() {
            let a = Rows {
                data: &a[r * k..],
                stride: k,
            };
            multiply(path, &a, &PackedB::new(&b_columns, k, n), 1, &mut c[..n], n, true);
        }
        results
    }

    #[test]
    fn products_are_right() {
        for (m, n, k) in [
            (1, 1, 1),
            (7, 17, 5),
            (100, 33, 300),
            (3, 65, 257),
            (5, 16, 9),
            (2, 40, 3000),
            (99, 80, 2600),
        ] {
            let mut numbers = Numbers(3);
            let (a, b) = (numbers.take(m * k), numbers.take(k * n));
            let exact =
                |r: usize, j: usize| -> f64 { (0..k).map(|x| f64::from(a[r * k + x]) * f64::from(b[x * n + j])).sum() };
            let exact: Vec<f64> = (0..m * n).map(|i| exact(i / n, i % n)).collect();
            let compute = |path| products(path, (m, n, k), &a, &b);
            let reference = compute(KernelPath::Reference);
            for path in KernelPath::available() {
                let results = compute(path);
                for (way, result) in results.iter().enumerate() {
                    let onto = if way == 1 { 0.0 } else { 1.0 };
                    for (i, &c) in result.iter().enumerate() {
                        let (r, j) = (i / (n + 3), i % (n + 3));
                        let expected = if j < n { onto + exact[r * n + j] } else { 1.0 };
                        let error = (f64::from(c) - expected).abs();
                        assert!(error < 2e-4, "{} way {way} {m} {n} {k}: {c} {expected}", path.name());
                    }
                }
                assert!(same_bits(&results[..1], &results[3..]), "rows alone, {}", path.name());
                assert!(
                    path == KernelPath::B || same_bits(&results, &reference),
                    "{}",
                    path.name()
                );
                let shared = team::with_team(3, || compute(path));
                assert!(same_bits(&results, &shared), "threads, {}", path.name());
            }
        }
    }

    /// The path for old processors gives the same with SSE2, with their AVX and in plain Rust.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn products_without_fma_are_the_same() {
        let (n, depth) = (50, 70);
        let mut numbers = Numbers(4);
        let (a, b) = (numbers.take(MC * depth), numbers.take(n * depth));
        let mut packed = PackedB::new(&Rows { data: &b, stride: n }, depth, n);
        packed.set(&Rows { data: &b, stride: n }, depth, n);
        for rows in (1..=13).chain([MC]) {
            let compute = |unit| {
                let mut c = vec![0.5f32; rows * n];
                let a = Rows {
                    data: &a,
                    stride: depth,
                };
                block(unit, &a, (0, rows), 0..depth, packed.block(0), n, &mut c, n, true);
                vec![c]
            };
            let plain = compute(Unit::Separate);
            assert!(same_bits(&plain, &compute(Unit::Sse2)), "SSE2, {rows} rows");
            if is_x86_feature_detected!("avx") {
                assert!(same_bits(&plain, &compute(Unit::Avx)), "AVX, {rows} rows");
            }
        }
    }

    /// The precision follows the measurements: floats with plain AVX, the reference path and ARM64 (not measured yet),
    /// fixed16 with AVX2, AVX-VNNI and SSE2 alone.
    #[test]
    fn precision_for_the_processor() {
        use Precision::{Fixed16, Float};
        let cases = [
            (Unit::Avx2, Unit16::Avx2, Fixed16),
            (Unit::Avx2, Unit16::AvxVnni, Fixed16),
            (Unit::Sse2, Unit16::Sse2, Fixed16),
            (Unit::Avx, Unit16::Sse2, Float),
            (Unit::Neon, Unit16::Neon, Float),
            (Unit::Fused, Unit16::Whole, Float),
            (Unit::Separate, Unit16::Whole, Float),
        ];
        for (floats, whole, expected) in cases {
            assert_eq!(Precision::faster(floats, whole), expected, "{floats:?} and {whole:?}");
        }
        let here = Precision::for_processor(KernelPath::preferred());
        let variable = std::env::var(PRECISION_VARIABLE).ok();
        match variable.as_deref().map(str::trim) {
            Some("float") => assert_eq!(here, Float),
            Some("fixed16") => assert_eq!(here, Fixed16),
            _ => assert_eq!(
                here,
                Precision::faster(
                    Unit::wide(KernelPath::preferred()),
                    Unit16::new(KernelPath::preferred())
                )
            ),
        }
    }
}
