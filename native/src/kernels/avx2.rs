//! Arithmetic A with AVX2 + FMA (x86-64) – as `RowKernels.cs`: one accumulator of 8 lanes with FMA per output, lanes summed
//! in the order of .NET, the rest of the row one by one without FMA. Speed comes from products side by side: eight outputs
//! for one row of x (greedy – more parallel reads of memory), or a tile of 2 outputs × 4 rows of x (beams, encoder, a batch
//! of sentences) – a row of weights is read once for all the rows. Every product is summed in the same order whatever is
//! computed next to it.

use std::arch::x86_64::*;

use super::{exp_a, exp_a4, max_net, scale, sum8, Layer, Output, Weight};

/// Eight float32 weights into a register.
#[inline(always)]
pub(super) unsafe fn load_f32(p: *const f32) -> __m256 {
    _mm256_loadu_ps(p)
}

/// Eight int8 weights: 8 bytes → 8 × int32 (sign extended) → 8 × float, without going through memory.
#[inline(always)]
pub(super) unsafe fn load_i8(p: *const i8) -> __m256 {
    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(p as *const __m128i)))
}

#[inline(always)]
unsafe fn lanes(a: __m256) -> [f32; 8] {
    let mut e = [0f32; 8];
    _mm256_storeu_ps(e.as_mut_ptr(), a);
    e
}

/// Sum of the lanes and the rest of the row from `from` one by one (without FMA).
#[inline(always)]
unsafe fn finish<V: Weight>(acc: __m256, x: *const f32, w: *const V, from: usize, length: usize) -> f32 {
    let mut s = sum8(lanes(acc));
    for j in from..length {
        s += *x.add(j) * (*w.add(j)).f();
    }
    s
}

/// N outputs (rows of weights one after another) for one row of x – an accumulator per output.
#[inline(always)]
unsafe fn outputs_n<V: Weight, const N: usize>(x: *const f32, w: *const V, length: usize) -> [f32; N] {
    let mut a = [_mm256_setzero_ps(); N];
    let mut i = 0;
    while i + 8 <= length {
        let v = _mm256_loadu_ps(x.add(i));
        for (k, ak) in a.iter_mut().enumerate() {
            *ak = _mm256_fmadd_ps(v, V::load_avx(w.add(k * length + i)), *ak);
        }
        i += 8;
    }
    let mut r = [0f32; N];
    for (k, rk) in r.iter_mut().enumerate() {
        *rk = finish(a[k], x, w.add(k * length), i, length);
    }
    r
}

/// A tile: `W` outputs (rows of weights one after another) × `R` rows of x (`step` apart) – an accumulator per product; a
/// row of weights is loaded once for all the rows of x.
#[inline(always)]
unsafe fn tile<V: Weight, const W: usize, const R: usize>(
    x: *const f32,
    step: usize,
    w: *const V,
    length: usize,
) -> [[f32; R]; W] {
    let mut a = [[_mm256_setzero_ps(); R]; W];
    let mut i = 0;
    while i + 8 <= length {
        let mut xv = [_mm256_setzero_ps(); R];
        for (r, xr) in xv.iter_mut().enumerate() {
            *xr = _mm256_loadu_ps(x.add(r * step + i));
        }
        for (k, ak) in a.iter_mut().enumerate() {
            let v = V::load_avx(w.add(k * length + i));
            for (r, akr) in ak.iter_mut().enumerate() {
                *akr = _mm256_fmadd_ps(xv[r], v, *akr);
            }
        }
        i += 8;
    }
    let mut result = [[0f32; R]; W];
    for (k, vk) in result.iter_mut().enumerate() {
        for (r, vkr) in vk.iter_mut().enumerate() {
            *vkr = finish(a[k][r], x.add(r * step), w.add(k * length), i, length);
        }
    }
    result
}

/// Stores a tile: y[(t + r), o + k] = s × scale + bias.
#[inline(always)]
fn store<const W: usize, const R: usize>(
    d: [[f32; R]; W],
    y: &Output,
    t: usize,
    o: usize,
    scales: Option<&[f32]>,
    v: &Layer,
) {
    for (k, dk) in d.iter().enumerate() {
        let (m, b) = (scale(scales, o + k), v.offset(o + k));
        for (r, &s) in dk.iter().enumerate() {
            y.set((t + r) * v.outputs + o + k, s * m + b);
        }
    }
}

/// All rows of x for `W` outputs from `o`: by four rows, the rest in one smaller tile.
#[inline(always)]
unsafe fn column<V: Weight, const W: usize>(
    x: *const f32,
    n: usize,
    w: *const V,
    scales: Option<&[f32]>,
    v: &Layer,
    y: &Output,
    o: usize,
) {
    let d = v.inputs;
    let mut t = 0;
    while t + 4 <= n {
        store(tile::<V, W, 4>(x.add(t * d), d, w, d), y, t, o, scales, v);
        t += 4;
    }
    match n - t {
        3 => store(tile::<V, W, 3>(x.add(t * d), d, w, d), y, t, o, scales, v),
        2 => store(tile::<V, W, 2>(x.add(t * d), d, w, d), y, t, o, scales, v),
        1 => store(tile::<V, W, 1>(x.add(t * d), d, w, d), y, t, o, scales, v),
        _ => {}
    }
}

/// Asks for the weights half a page after the `count` rows at `w`: with few rows of x the processor waits for the main
/// memory more than it computes, and by itself it does not read far enough ahead. More rows give the memory time enough.
#[inline(always)]
unsafe fn prefetch<V>(w: *const V, count: usize, length: usize, n: usize) {
    if n <= 8 {
        // an address past the end of the weights is a hint without an effect
        let ahead = w.cast::<i8>().wrapping_add(2048);
        for line in (0..count * length * size_of::<V>()).step_by(64) {
            _mm_prefetch::<_MM_HINT_T0>(ahead.wrapping_add(line));
        }
    }
}

/// y[t, o] = (x[t] · W[o]) × scale[o] + b[o]; the caller has checked the sizes. One row of x: eight outputs at once (more
/// parallel reads of memory); more rows: tiles of 2 outputs × 4 rows.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn linear<V: Weight>(x: &[f32], n: usize, w: &[V], scales: Option<&[f32]>, v: &Layer, y: &Output) {
    let (inputs, end) = (v.inputs, v.range.end);
    let (xp, wp) = (x.as_ptr(), w.as_ptr());
    let mut o = v.range.start;
    if n == 1 {
        while o + 8 <= end {
            prefetch(wp.add(o * inputs), 8, inputs, n);
            let r = outputs_n::<V, 8>(xp, wp.add(o * inputs), inputs);
            store(r.map(|s| [s]), y, 0, o, scales, v);
            o += 8;
        }
    }
    while o + 2 <= end {
        prefetch(wp.add(o * inputs), 2, inputs, n);
        column::<V, 2>(xp, n, wp.add(o * inputs), scales, v, y, o);
        o += 2;
    }
    if o < end {
        column::<V, 1>(xp, n, wp.add(o * inputs), scales, v, y, o);
    }
}

/// `Kernels.Dot` of 8 lanes without FMA (attention); equal lengths.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let (ap, bp) = (a.as_ptr(), b.as_ptr());
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= n {
        acc = _mm256_add_ps(
            acc,
            _mm256_mul_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i))),
        );
        i += 8;
    }
    finish(acc, ap, bp, i, n)
}

/// The greatest value of a row, when the order of comparison cannot change it: no NaN in the row and the greatest value not
/// zero (+0 counts above −0); else `None` and the caller folds the row in order.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn maximum(row: &[f32]) -> Option<f32> {
    let (groups, rest) = row.as_chunks::<32>();
    let mut top = [_mm256_set1_ps(f32::NEG_INFINITY); 4];
    let mut nan = _mm256_setzero_ps();
    for group in groups {
        for (k, t) in top.iter_mut().enumerate() {
            let v = _mm256_loadu_ps(group.as_ptr().add(8 * k));
            *t = _mm256_max_ps(*t, v);
            nan = _mm256_or_ps(nan, _mm256_cmp_ps::<_CMP_UNORD_Q>(v, v));
        }
    }
    let top = _mm256_max_ps(_mm256_max_ps(top[0], top[1]), _mm256_max_ps(top[2], top[3]));
    let max = lanes(top)
        .into_iter()
        .chain(rest.iter().copied())
        .fold(f32::NEG_INFINITY, max_net);
    (_mm256_movemask_ps(nan) == 0 && !max.is_nan() && max != 0.0).then_some(max)
}

/// Σ exp(x − max) as the plain code with `exp_a` computes it: eight lanes into two groups of four doubles, the rest
/// `expf`. With an infinite or NaN greatest value the plain way: NaN of different signs may meet in the sums, and which
/// one comes out depends on the order of the operands the compiler chose.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn sum_exp(row: &[f32], max: f32) -> f64 {
    if !max.is_finite() {
        return super::sum_exp_with(row, max, exp_a);
    }
    let (eights, rest) = row.as_chunks::<8>();
    let m = _mm256_set1_ps(max);
    let (mut low, mut high) = (_mm256_setzero_pd(), _mm256_setzero_pd());
    for c in eights {
        let x = _mm256_sub_ps(_mm256_loadu_ps(c.as_ptr()), m);
        low = _mm256_add_pd(low, _mm256_cvtps_pd(exp_a4(_mm256_castps256_ps128(x))));
        high = _mm256_add_pd(high, _mm256_cvtps_pd(exp_a4(_mm256_extractf128_ps::<1>(x))));
    }
    let (mut l, mut h) = ([0f64; 4], [0f64; 4]);
    _mm256_storeu_pd(l.as_mut_ptr(), low);
    _mm256_storeu_pd(h.as_mut_ptr(), high);
    let mut sum = ((l[0] + h[0]) + (l[1] + h[1])) + ((l[2] + h[2]) + (l[3] + h[3]));
    for &v in rest {
        sum += f64::from((v - max).exp());
    }
    sum
}
