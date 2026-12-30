//! Arithmetic B with SSE2, which every x86-64 processor has: products of 4 lanes without FMA, the lanes summed in the
//! order of .NET, the rest of the row one by one – to the bit the same as the plain Rust of the module above. As in
//! `avx2`, speed comes from products side by side: a tile of 2 outputs × 4 rows of x (beams, encoder, a batch), or 8
//! outputs for one row of x (greedy). int8 rows are widened to float once for all the rows of x.

use std::arch::x86_64::*;

use super::{scale, sum4, Layer, Output, Weight};

/// Most outputs of one tile.
const OUTPUTS: usize = 8;

/// Sum of the lanes and the rest of the row from `from` one by one.
///
/// # Safety
/// `x` and `w` have `length` values.
#[inline(always)]
unsafe fn finish(acc: __m128, x: *const f32, w: *const f32, from: usize, length: usize) -> f32 {
    let mut lanes = [0f32; 4];
    _mm_storeu_ps(lanes.as_mut_ptr(), acc);
    let mut s = sum4(lanes);
    for j in from..length {
        s += *x.add(j) * *w.add(j);
    }
    s
}

/// `W` outputs (rows of weights one after another) × `R` rows of x (one after another) – an accumulator per product.
///
/// # Safety
/// `x` has `R × length` values, `w` has `W × length`.
#[inline(always)]
unsafe fn tile<const W: usize, const R: usize>(x: *const f32, w: *const f32, length: usize) -> [[f32; R]; W] {
    let mut acc = [[_mm_setzero_ps(); R]; W];
    let mut i = 0;
    while i + 4 <= length {
        let xs: [__m128; R] = std::array::from_fn(|r| _mm_loadu_ps(x.add(r * length + i)));
        for (k, row) in acc.iter_mut().enumerate() {
            let v = _mm_loadu_ps(w.add(k * length + i));
            for (a, xv) in row.iter_mut().zip(xs) {
                *a = _mm_add_ps(*a, _mm_mul_ps(xv, v));
            }
        }
        i += 4;
    }
    std::array::from_fn(|k| std::array::from_fn(|r| finish(acc[k][r], x.add(r * length), w.add(k * length), i, length)))
}

/// y[t, o] = (x[t] · W[o]) × scale[o] + b[o]; the caller has checked the sizes.
pub(super) fn linear<V: Weight>(x: &[f32], n: usize, w: &[V], scales: Option<&[f32]>, v: &Layer, y: &Output) {
    let d = v.inputs;
    assert!(x.len() >= n * d && w.len() >= v.range.end * d);
    let mut rows = vec![0f32; OUTPUTS * d];
    let mut o = v.range.start;
    while o < v.range.end {
        let count = match (n, v.range.end - o) {
            (1, OUTPUTS..) => OUTPUTS,
            (_, 2..) => 2,
            _ => 1,
        };
        for (r, h) in rows.iter_mut().zip(&w[o * d..(o + count) * d]) {
            *r = h.f();
        }
        let mut t = 0;
        while t < n {
            let xt = x[t * d..n * d].as_ptr();
            // SAFETY: every x86-64 processor has SSE2; xt has n − t rows, `rows` has `count` rows
            t += unsafe {
                match (count, n - t) {
                    (OUTPUTS, _) => store(tile::<OUTPUTS, 1>(xt, rows.as_ptr(), d), y, t, o, scales, v),
                    (2, 4..) => store(tile::<2, 4>(xt, rows.as_ptr(), d), y, t, o, scales, v),
                    (2, 2..) => store(tile::<2, 2>(xt, rows.as_ptr(), d), y, t, o, scales, v),
                    (2, _) => store(tile::<2, 1>(xt, rows.as_ptr(), d), y, t, o, scales, v),
                    (_, 4..) => store(tile::<1, 4>(xt, rows.as_ptr(), d), y, t, o, scales, v),
                    _ => store(tile::<1, 1>(xt, rows.as_ptr(), d), y, t, o, scales, v),
                }
            };
        }
        o += count;
    }
}

/// Stores a tile: y[(t + r), o + k] = s × scale + bias (float32 weights have scale 1, which changes nothing); returns R.
#[inline(always)]
fn store<const W: usize, const R: usize>(
    s: [[f32; R]; W],
    y: &Output,
    t: usize,
    o: usize,
    scales: Option<&[f32]>,
    v: &Layer,
) -> usize {
    for (k, row) in s.iter().enumerate() {
        let (m, b) = (scale(scales, o + k), v.offset(o + k));
        for (r, &s) in row.iter().enumerate() {
            y.set((t + r) * v.outputs + o + k, s * m + b);
        }
    }
    R
}

/// `Kernels.Dot` of 4 lanes without FMA (attention); equal lengths.
pub(super) fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    // SAFETY: every x86-64 processor has SSE2; one row of the same length each
    unsafe { tile::<1, 1>(a.as_ptr(), b.as_ptr(), a.len())[0][0] }
}
