//! Arithmetic A with NEON (ARM64): the same as A with AVX2 – one accumulator of 8 lanes per output (two registers of 4)
//! with FMA (`vfmaq_f32`), lanes summed in the order of .NET ((0+1)+(2+3))+((4+5)+(6+7)), the rest of the row one by one
//! without FMA. Tiles as with AVX2.

use std::arch::aarch64::*;

use super::{scale, sum8, Layer, Output, Weight};

/// Eight lanes: lanes 0–3 and 4–7.
type Eight = (float32x4_t, float32x4_t);

/// Eight float32 weights.
#[inline(always)]
pub(super) unsafe fn load_f32(p: *const f32) -> Eight {
    (vld1q_f32(p), vld1q_f32(p.add(4)))
}

/// Eight int8 weights: 8 bytes → 8 × int16 → 2 × 4 × int32 (sign extended) → float.
#[inline(always)]
pub(super) unsafe fn load_i8(p: *const i8) -> Eight {
    let h = vmovl_s8(vld1_s8(p));
    (
        vcvtq_f32_s32(vmovl_s16(vget_low_s16(h))),
        vcvtq_f32_s32(vmovl_high_s16(h)),
    )
}

#[inline(always)]
unsafe fn zero() -> Eight {
    (vdupq_n_f32(0.0), vdupq_n_f32(0.0))
}

/// acc + a·b fused (FMA) in each of the eight lanes.
#[inline(always)]
unsafe fn fma(acc: Eight, a: Eight, b: Eight) -> Eight {
    (vfmaq_f32(acc.0, a.0, b.0), vfmaq_f32(acc.1, a.1, b.1))
}

#[inline(always)]
unsafe fn lanes(a: Eight) -> [f32; 8] {
    let mut e = [0f32; 8];
    vst1q_f32(e.as_mut_ptr(), a.0);
    vst1q_f32(e.as_mut_ptr().add(4), a.1);
    e
}

/// Sum of the lanes and the rest of the row from `from` one by one (without FMA).
#[inline(always)]
unsafe fn finish<V: Weight>(acc: Eight, x: *const f32, w: *const V, from: usize, length: usize) -> f32 {
    let mut s = sum8(lanes(acc));
    for j in from..length {
        s += *x.add(j) * (*w.add(j)).f();
    }
    s
}

/// N outputs (rows of weights one after another) for one row of x – an accumulator per output.
#[inline(always)]
unsafe fn outputs_n<V: Weight, const N: usize>(x: *const f32, w: *const V, length: usize) -> [f32; N] {
    let mut a = [zero(); N];
    let mut i = 0;
    while i + 8 <= length {
        let v = load_f32(x.add(i));
        for (k, ak) in a.iter_mut().enumerate() {
            *ak = fma(*ak, v, V::load_neon(w.add(k * length + i)));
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
    let mut a = [[zero(); R]; W];
    let mut i = 0;
    while i + 8 <= length {
        let mut xv = [zero(); R];
        for (r, xr) in xv.iter_mut().enumerate() {
            *xr = load_f32(x.add(r * step + i));
        }
        for (k, ak) in a.iter_mut().enumerate() {
            let v = V::load_neon(w.add(k * length + i));
            for (r, akr) in ak.iter_mut().enumerate() {
                *akr = fma(*akr, xv[r], v);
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

/// y[t, o] = (x[t] · W[o]) × scale[o] + b[o]; the caller has checked the sizes. One row of x: eight outputs at once; more
/// rows: tiles of 2 outputs × 4 rows (as the path with AVX2).
#[target_feature(enable = "neon")]
pub(super) unsafe fn linear<V: Weight>(x: &[f32], n: usize, w: &[V], scales: Option<&[f32]>, v: &Layer, y: &Output) {
    let (inputs, end) = (v.inputs, v.range.end);
    let (xp, wp) = (x.as_ptr(), w.as_ptr());
    let mut o = v.range.start;
    if n == 1 {
        while o + 8 <= end {
            let r = outputs_n::<V, 8>(xp, wp.add(o * inputs), inputs);
            store(r.map(|s| [s]), y, 0, o, scales, v);
            o += 8;
        }
    }
    while o + 2 <= end {
        column::<V, 2>(xp, n, wp.add(o * inputs), scales, v, y, o);
        o += 2;
    }
    if o < end {
        column::<V, 1>(xp, n, wp.add(o * inputs), scales, v, y, o);
    }
}

/// `Kernels.Dot` of 8 lanes without FMA (attention); equal lengths.
#[target_feature(enable = "neon")]
pub(super) unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let (ap, bp) = (a.as_ptr(), b.as_ptr());
    let mut acc = zero();
    let mut i = 0;
    while i + 8 <= n {
        let (x, y) = (load_f32(ap.add(i)), load_f32(bp.add(i)));
        acc = (
            vaddq_f32(acc.0, vmulq_f32(x.0, y.0)),
            vaddq_f32(acc.1, vmulq_f32(x.1, y.1)),
        );
        i += 8;
    }
    finish(acc, ap, bp, i, n)
}
