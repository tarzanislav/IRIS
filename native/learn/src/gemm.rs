//! The product of matrices, C = A · B or C += A · B, as `Gemm.cs`: B is cut into panels of [`NR`] columns and blocks of
//! [`KC`] rows that stay in the cache, A into panels of [`MR`] rows, and a small kernel keeps a block of C in registers.
//! The sources of A and B are read through [`PackA`] and [`PackB`], so they can be a plain matrix, a transposed one or
//! the neighbourhoods of a picture (a convolution) without ever building the large matrix.

use iris_core::kernels::KernelPath;
use iris_core::team;

/// Rows of a panel of A.
pub const MR: usize = 6;
/// Columns of a panel of B.
pub const NR: usize = 16;
/// Rows of B in one block.
pub const KC: usize = 256;
/// Rows of A in one piece of work.
pub const MC: usize = 96;

/// A left matrix A (m × k).
pub trait PackA: Sync {
    /// Writes the rows `m0 .. m0 + rows` and the columns `k0 .. k0 + depth` column after column, [`MR`] values each (rows
    /// past `rows` as zeros).
    fn pack(&self, target: &mut [f32], m0: usize, rows: usize, k0: usize, depth: usize);
}

/// A right matrix B (k × n).
pub trait PackB: Sync {
    /// Writes the columns `n0 .. n0 + columns` of the rows `k0 .. k0 + depth` row after row, [`NR`] values each (columns
    /// past `columns` as zeros).
    fn pack(&self, target: &mut [f32], n0: usize, columns: usize, k0: usize, depth: usize);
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

fn pack<const W: usize>(target: &mut [f32], depth: usize, width: usize, value: impl Fn(usize, usize) -> f32) {
    for (k, row) in target.chunks_exact_mut(W).take(depth).enumerate() {
        for (i, v) in row.iter_mut().enumerate() {
            *v = if i < width { value(i, k) } else { 0.0 };
        }
    }
}

impl PackA for Rows<'_> {
    fn pack(&self, target: &mut [f32], m0: usize, rows: usize, k0: usize, depth: usize) {
        pack::<MR>(target, depth, rows, |i, k| self.data[(m0 + i) * self.stride + k0 + k]);
    }
}

impl PackA for Columns<'_> {
    fn pack(&self, target: &mut [f32], m0: usize, rows: usize, k0: usize, depth: usize) {
        pack::<MR>(target, depth, rows, |i, k| self.data[(k0 + k) * self.stride + m0 + i]);
    }
}

impl PackB for Rows<'_> {
    fn pack(&self, target: &mut [f32], n0: usize, columns: usize, k0: usize, depth: usize) {
        pack::<NR>(target, depth, columns, |j, k| {
            self.data[(k0 + k) * self.stride + n0 + j]
        });
    }
}

impl PackB for Columns<'_> {
    fn pack(&self, target: &mut [f32], n0: usize, columns: usize, k0: usize, depth: usize) {
        pack::<NR>(target, depth, columns, |j, k| {
            self.data[(n0 + j) * self.stride + k0 + k]
        });
    }
}

/// A right matrix packed beforehand, for weights used many times.
#[derive(Default)]
pub struct PackedB {
    data: Vec<f32>,
    k: usize,
    n: usize,
}

impl PackedB {
    pub fn new(b: &impl PackB, k: usize, n: usize) -> Self {
        let mut packed = Self::default();
        packed.set(b, k, n);
        packed
    }

    /// Packs another matrix into the same memory.
    pub fn set(&mut self, b: &impl PackB, k: usize, n: usize) {
        (self.k, self.n) = (k, n);
        self.data.resize(n.div_ceil(NR) * NR * k, 0.0);
        for k0 in (0..k).step_by(KC) {
            let depth = KC.min(k - k0);
            for (j, n0) in (0..n).step_by(NR).enumerate() {
                let start = self.start(k0, j, depth);
                b.pack(&mut self.data[start..start + NR * depth], n0, NR.min(n - n0), k0, depth);
            }
        }
    }

    fn start(&self, k0: usize, panel: usize, depth: usize) -> usize {
        self.n.div_ceil(NR) * NR * k0 + panel * NR * depth
    }
}

/// C = A · B (`add`: C += A · B) for A m × k and C by rows, `stride` apart. The rows of C are shared by the team.
pub fn multiply(path: KernelPath, a: &impl PackA, b: &PackedB, m: usize, c: &mut [f32], stride: usize, add: bool) {
    // TODO(kernels): the vector kernels of each path; this plain loop only fixes the interface
    let _ = path;
    let pieces = c.chunks_mut(MC * stride).take(m.div_ceil(MC));
    team::each(pieces, |piece, c| {
        let first = piece * MC;
        let rows = MC.min(m - first);
        if !add {
            c.chunks_mut(stride).take(rows).for_each(|row| row[..b.n].fill(0.0));
        }
        let mut panel = [0f32; MR * KC];
        for k0 in (0..b.k).step_by(KC) {
            let depth = KC.min(b.k - k0);
            for m0 in (0..rows).step_by(MR) {
                let count = MR.min(rows - m0);
                a.pack(&mut panel, first + m0, count, k0, depth);
                for (j, n0) in (0..b.n).step_by(NR).enumerate() {
                    let start = b.start(k0, j, depth);
                    for (k, values) in b.data[start..start + NR * depth].chunks_exact(NR).enumerate() {
                        for i in 0..count {
                            let row = &mut c[(m0 + i) * stride + n0..];
                            row.iter_mut()
                                .zip(values)
                                .take(NR.min(b.n - n0))
                                .for_each(|(c, v)| *c += panel[k * MR + i] * v);
                        }
                    }
                }
            }
        }
    });
}

/// C += A · B for a long k and a small C (a gradient of weights: k = all the frames or pixels of a batch). The k is cut into
/// parts by its length alone, each is summed by itself and the parts are added in their order.
#[allow(clippy::too_many_arguments)]
pub fn multiply_long(
    path: KernelPath,
    a: &impl PackA,
    b: &impl PackB,
    (m, n, k): (usize, usize, usize),
    c: &mut [f32],
    stride: usize,
) {
    // TODO(kernels): parts for the team
    multiply(path, a, &PackedB::new(b, k, n), m, c, stride, true);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn products_are_right() {
        let value = |i: usize| ((i * 7919) % 101) as f32 / 50.0 - 1.0;
        for (m, n, k) in [(1, 1, 1), (7, 17, 5), (100, 33, 300), (3, 64, 257)] {
            let a: Vec<f32> = (0..m * k).map(value).collect();
            let b: Vec<f32> = (0..k * n).map(|i| value(i + 13)).collect();
            let mut c = vec![1f32; m * n];
            let (a_rows, b_rows) = (Rows { data: &a, stride: k }, Rows { data: &b, stride: n });
            multiply(
                KernelPath::preferred(),
                &a_rows,
                &PackedB::new(&b_rows, k, n),
                m,
                &mut c,
                n,
                true,
            );
            for (r, row) in c.chunks(n).enumerate() {
                for (j, &c) in row.iter().enumerate() {
                    let exact: f64 = (0..k).map(|x| f64::from(a[r * k + x]) * f64::from(b[x * n + j])).sum();
                    assert!((f64::from(c) - 1.0 - exact).abs() < 1e-3, "{m} {n} {k}: {c} {exact}");
                }
            }
        }
    }
}
