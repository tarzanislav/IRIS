//! The vectors of the convolutions, the normalization and the optimizer: one trait, written once for each processor, so
//! that every kernel is written only once. A vector has as many lanes as the registers of the path (8 with AVX2, else 4):
//! an old processor with 16 small registers does not have to juggle two of them for every value.
//!
//! Kernels work value by value, and so the paths with fused multiplication (AVX2, NEON and the reference) agree to the
//! bit whatever the number of their lanes, and so do those without it (AVX, SSE2 and plain Rust).

use iris_core::kernels::KernelPath;

/// A register of floats. Comparisons give masks: lanes of ones or zeros, for [`Lanes::and`] and the like.
///
/// # Safety
/// The functions may run only on a processor that has the instructions of the path (see [`dispatch`]); pointers must be
/// valid for [`Lanes::N`] values, aligned or not.
#[allow(clippy::missing_safety_doc)]
pub(crate) trait Lanes: Copy {
    /// Lanes of a vector.
    const N: usize;
    type V: Copy;

    unsafe fn splat(value: f32) -> Self::V;
    unsafe fn load(p: *const f32) -> Self::V;
    unsafe fn store(p: *mut f32, v: Self::V);
    unsafe fn add(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn sub(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn mul(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn div(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn sqrt(a: Self::V) -> Self::V;
    unsafe fn max(a: Self::V, b: Self::V) -> Self::V;
    /// a · b + c, rounded once where the processor can.
    unsafe fn mul_add(a: Self::V, b: Self::V, c: Self::V) -> Self::V;
    /// The mask of a > b.
    unsafe fn above(a: Self::V, b: Self::V) -> Self::V;
    /// The mask of a = b.
    unsafe fn equal(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn and(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn or(a: Self::V, b: Self::V) -> Self::V;
    /// a where the mask is zero.
    unsafe fn without(a: Self::V, mask: Self::V) -> Self::V;

    /// Asks for a line of the cache before it is needed; any address will do.
    #[inline(always)]
    fn prefetch(_p: *const f32) {}

    #[inline(always)]
    unsafe fn zero() -> Self::V {
        Self::splat(0.0)
    }

    /// The first `n` lanes from memory, the rest zeros (n ≤ N; a whole vector is one load).
    #[inline(always)]
    unsafe fn load_first(p: *const f32, n: usize) -> Self::V {
        if n == Self::N {
            return Self::load(p);
        }
        let mut lanes = [0f32; 8];
        std::ptr::copy_nonoverlapping(p, lanes.as_mut_ptr(), n);
        Self::load(lanes.as_ptr())
    }

    /// Writes the first `n` lanes (n ≤ N).
    #[inline(always)]
    unsafe fn store_first(p: *mut f32, v: Self::V, n: usize) {
        if n == Self::N {
            return Self::store(p, v);
        }
        let mut lanes = [0f32; 8];
        Self::store(lanes.as_mut_ptr(), v);
        std::ptr::copy_nonoverlapping(lanes.as_ptr(), p, n);
    }
}

/// Asks for `count` values of pixels in the row of pixels at `p`, before a tile needs them. The processor does that itself for
/// what is read in order; tiles jump from row to row, and each row goes on only some pixels.
#[inline(always)]
pub(crate) fn prefetch<L: Lanes>(p: *const f32, pixels: usize, channels: usize, count: usize) {
    for pixel in 0..pixels {
        for line in (0..count).step_by(16) {
            L::prefetch(p.wrapping_add(pixel * channels + line));
        }
    }
}

/// A piece of work written for any [`Lanes`].
pub(crate) trait Kernel {
    /// # Safety
    /// The processor has the instructions of `L`; it must be `#[inline(always)]`, so that they are used.
    unsafe fn run<L: Lanes>(self);
}

/// Runs a kernel with the vectors of the path.
#[inline]
pub(crate) fn dispatch(path: KernelPath, kernel: impl Kernel) {
    match path {
        #[cfg(target_arch = "x86_64")]
        KernelPath::Avx2 => {
            // detection is a read of one flag, and it keeps this function safe for any path a caller names
            assert!(
                KernelPath::vector_a() == Some(path),
                "the processor has no AVX2 with FMA"
            );
            // SAFETY: checked just above
            unsafe { with_avx2(kernel) }
        }
        #[cfg(target_arch = "aarch64")]
        // SAFETY: every ARM64 processor has NEON
        KernelPath::Neon => unsafe { kernel.run::<Neon>() },
        #[cfg(target_arch = "x86_64")]
        // only where nothing newer is, so that a newer processor on which this path is forced shows what an old one does
        KernelPath::B if KernelPath::vector_a().is_none() && is_x86_feature_detected!("avx") => {
            // SAFETY: checked just above
            unsafe { with_avx(kernel) }
        }
        #[cfg(target_arch = "x86_64")]
        // SAFETY: every x86-64 processor has SSE2
        KernelPath::B => unsafe { kernel.run::<Sse2>() },
        // SAFETY: plain Rust needs no instructions
        #[cfg(not(target_arch = "x86_64"))]
        KernelPath::B => unsafe { kernel.run::<Plain<false>>() },
        // SAFETY: as above
        _ => unsafe { kernel.run::<Plain<true>>() },
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn with_avx2(kernel: impl Kernel) {
    kernel.run::<Avx2>();
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn with_avx(kernel: impl Kernel) {
    kernel.run::<Avx>();
}

/// Writes the functions of a path whose operations are single instructions.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
macro_rules! instructions {
    ($v:ty; $($name:ident($($a:ident),*) => $body:expr;)*) => {$(
        #[inline(always)]
        unsafe fn $name($($a: $v),*) -> $v {
            $body
        }
    )*};
}

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Registers of 8 lanes, which AVX and AVX2 share but for the multiplication with an addition.
#[cfg(target_arch = "x86_64")]
macro_rules! eight_lanes {
    ($(#[$about:meta])* $name:ident, mul_add($a:ident, $b:ident, $c:ident) => $fused:expr) => {
        $(#[$about])*
        #[derive(Clone, Copy)]
        pub(crate) struct $name;

        impl Lanes for $name {
            const N: usize = 8;
            type V = __m256;

            #[inline(always)]
            unsafe fn splat(value: f32) -> __m256 {
                _mm256_set1_ps(value)
            }
            #[inline(always)]
            unsafe fn load(p: *const f32) -> __m256 {
                _mm256_loadu_ps(p)
            }
            #[inline(always)]
            unsafe fn store(p: *mut f32, v: __m256) {
                _mm256_storeu_ps(p, v)
            }
            #[inline(always)]
            fn prefetch(p: *const f32) {
                // SAFETY: every x86-64 processor has this, and it reads nothing
                unsafe { _mm_prefetch::<_MM_HINT_T0>(p.cast()) }
            }
            instructions! { __m256;
                add(a, b) => _mm256_add_ps(a, b);
                sub(a, b) => _mm256_sub_ps(a, b);
                mul(a, b) => _mm256_mul_ps(a, b);
                div(a, b) => _mm256_div_ps(a, b);
                sqrt(a) => _mm256_sqrt_ps(a);
                max(a, b) => _mm256_max_ps(a, b);
                mul_add($a, $b, $c) => $fused;
                above(a, b) => _mm256_cmp_ps::<_CMP_GT_OQ>(a, b);
                equal(a, b) => _mm256_cmp_ps::<_CMP_EQ_OQ>(a, b);
                and(a, b) => _mm256_and_ps(a, b);
                or(a, b) => _mm256_or_ps(a, b);
                without(a, mask) => _mm256_andnot_ps(mask, a);
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
eight_lanes! {
    /// 8 lanes with fused multiplication.
    Avx2, mul_add(a, b, c) => _mm256_fmadd_ps(a, b, c)
}

#[cfg(target_arch = "x86_64")]
eight_lanes! {
    /// 8 lanes, multiplication and addition by themselves: processors of 2011 to 2013.
    Avx, mul_add(a, b, c) => _mm256_add_ps(_mm256_mul_ps(a, b), c)
}

/// 4 lanes, multiplication and addition by themselves: what every x86-64 processor has.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub(crate) struct Sse2;

#[cfg(target_arch = "x86_64")]
impl Lanes for Sse2 {
    const N: usize = 4;
    type V = __m128;

    #[inline(always)]
    unsafe fn splat(value: f32) -> __m128 {
        _mm_set1_ps(value)
    }
    #[inline(always)]
    unsafe fn load(p: *const f32) -> __m128 {
        _mm_loadu_ps(p)
    }
    #[inline(always)]
    unsafe fn store(p: *mut f32, v: __m128) {
        _mm_storeu_ps(p, v)
    }
    #[inline(always)]
    fn prefetch(p: *const f32) {
        // SAFETY: every x86-64 processor has this, and it reads nothing
        unsafe { _mm_prefetch::<_MM_HINT_T0>(p.cast()) }
    }
    instructions! { __m128;
        add(a, b) => _mm_add_ps(a, b);
        sub(a, b) => _mm_sub_ps(a, b);
        mul(a, b) => _mm_mul_ps(a, b);
        div(a, b) => _mm_div_ps(a, b);
        sqrt(a) => _mm_sqrt_ps(a);
        max(a, b) => _mm_max_ps(a, b);
        mul_add(a, b, c) => _mm_add_ps(_mm_mul_ps(a, b), c);
        above(a, b) => _mm_cmpgt_ps(a, b);
        equal(a, b) => _mm_cmpeq_ps(a, b);
        and(a, b) => _mm_and_ps(a, b);
        or(a, b) => _mm_or_ps(a, b);
        without(a, mask) => _mm_andnot_ps(mask, a);
    }
}

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

/// 4 lanes with fused multiplication (ARM64).
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy)]
pub(crate) struct Neon;

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn bits(v: float32x4_t) -> uint32x4_t {
    vreinterpretq_u32_f32(v)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn floats(v: uint32x4_t) -> float32x4_t {
    vreinterpretq_f32_u32(v)
}

#[cfg(target_arch = "aarch64")]
impl Lanes for Neon {
    const N: usize = 4;
    type V = float32x4_t;

    #[inline(always)]
    unsafe fn splat(value: f32) -> float32x4_t {
        vdupq_n_f32(value)
    }
    #[inline(always)]
    unsafe fn load(p: *const f32) -> float32x4_t {
        vld1q_f32(p)
    }
    #[inline(always)]
    unsafe fn store(p: *mut f32, v: float32x4_t) {
        vst1q_f32(p, v)
    }
    instructions! { float32x4_t;
        add(a, b) => vaddq_f32(a, b);
        sub(a, b) => vsubq_f32(a, b);
        mul(a, b) => vmulq_f32(a, b);
        div(a, b) => vdivq_f32(a, b);
        sqrt(a) => vsqrtq_f32(a);
        max(a, b) => vmaxq_f32(a, b);
        mul_add(a, b, c) => vfmaq_f32(c, a, b);
        above(a, b) => floats(vcgtq_f32(a, b));
        equal(a, b) => floats(vceqq_f32(a, b));
        and(a, b) => floats(vandq_u32(bits(a), bits(b)));
        or(a, b) => floats(vorrq_u32(bits(a), bits(b)));
        without(a, mask) => floats(vbicq_u32(bits(a), bits(mask)));
    }
}

/// 4 lanes in plain Rust: with fused multiplication the reference of arithmetic A, without it arithmetic B elsewhere than
/// on x86-64.
#[derive(Clone, Copy)]
pub(crate) struct Plain<const FUSED: bool>;

/// Applies a function to the lanes.
macro_rules! lanes {
    ($i:ident => $body:expr) => {{
        let mut r = [0f32; 4];
        for ($i, r) in r.iter_mut().enumerate() {
            *r = $body;
        }
        r
    }};
}

#[inline(always)]
fn mask(on: bool) -> f32 {
    f32::from_bits(if on { u32::MAX } else { 0 })
}

impl<const FUSED: bool> Lanes for Plain<FUSED> {
    const N: usize = 4;
    type V = [f32; 4];

    #[inline(always)]
    unsafe fn splat(value: f32) -> [f32; 4] {
        [value; 4]
    }
    #[inline(always)]
    unsafe fn load(p: *const f32) -> [f32; 4] {
        p.cast::<[f32; 4]>().read_unaligned()
    }
    #[inline(always)]
    unsafe fn store(p: *mut f32, v: [f32; 4]) {
        p.cast::<[f32; 4]>().write_unaligned(v)
    }
    #[inline(always)]
    unsafe fn add(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        lanes!(i => a[i] + b[i])
    }
    #[inline(always)]
    unsafe fn sub(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        lanes!(i => a[i] - b[i])
    }
    #[inline(always)]
    unsafe fn mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        lanes!(i => a[i] * b[i])
    }
    #[inline(always)]
    unsafe fn div(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        lanes!(i => a[i] / b[i])
    }
    #[inline(always)]
    unsafe fn sqrt(a: [f32; 4]) -> [f32; 4] {
        lanes!(i => a[i].sqrt())
    }
    #[inline(always)]
    unsafe fn max(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        lanes!(i => if a[i] > b[i] { a[i] } else { b[i] })
    }
    #[inline(always)]
    unsafe fn mul_add(a: [f32; 4], b: [f32; 4], c: [f32; 4]) -> [f32; 4] {
        lanes!(i => if FUSED { a[i].mul_add(b[i], c[i]) } else { a[i] * b[i] + c[i] })
    }
    #[inline(always)]
    unsafe fn above(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        lanes!(i => mask(a[i] > b[i]))
    }
    #[inline(always)]
    unsafe fn equal(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        lanes!(i => mask(a[i] == b[i]))
    }
    #[inline(always)]
    unsafe fn and(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        lanes!(i => f32::from_bits(a[i].to_bits() & b[i].to_bits()))
    }
    #[inline(always)]
    unsafe fn or(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        lanes!(i => f32::from_bits(a[i].to_bits() | b[i].to_bits()))
    }
    #[inline(always)]
    unsafe fn without(a: [f32; 4], mask: [f32; 4]) -> [f32; 4] {
        lanes!(i => f32::from_bits(a[i].to_bits() & !mask[i].to_bits()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every operation, on numbers that show a difference in rounding, zeros of both signs and parts of vectors.
    struct Everything<'a>(&'a mut Vec<f32>);

    impl Kernel for Everything<'_> {
        #[inline(always)]
        unsafe fn run<L: Lanes>(self) {
            let numbers: Vec<f32> = (0..24).map(|i| (i as f32 * 0.7 - 8.4) / 3.0).collect();
            let (a, b, c) = (
                &numbers[..8],
                &numbers[8..16],
                [&numbers[1..5], &[0.0, -0.0, 1.5, -2.5]].concat(),
            );
            let mut results = [[0f32; 8]; 15];
            for i in (0..8).step_by(L::N) {
                let [a, b, c] = [a, b, &c[..]].map(|v| v.as_ptr().add(i));
                let (a, b, c) = (L::load(a), L::load(b), L::load(c));
                let values = [
                    L::add(a, b),
                    L::sub(a, b),
                    L::mul(a, b),
                    L::div(a, b),
                    L::sqrt(L::max(a, L::zero())),
                    L::max(a, c),
                    L::mul_add(a, b, c),
                    L::mul_add(a, L::splat(0.3), b),
                    L::and(a, L::above(b, c)),
                    L::and(a, L::equal(b, b)),
                    L::or(L::and(a, L::above(c, b)), L::without(b, L::above(c, b))),
                    L::without(a, L::equal(a, a)),
                ];
                for (row, value) in results.iter_mut().zip(values) {
                    L::store(row.as_mut_ptr().add(i), value);
                }
            }
            for (n, row) in results[12..].iter_mut().enumerate() {
                L::store_first(row.as_mut_ptr(), L::load_first(a.as_ptr(), n + 1), n + 1);
            }
            self.0.extend(results.as_flattened());
        }
    }

    fn results(run: impl FnOnce(Everything)) -> Vec<u32> {
        let mut values = Vec::new();
        run(Everything(&mut values));
        values.iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn all_registers_agree_to_the_bit() {
        // SAFETY: plain Rust needs no instructions
        let fused = results(|e| unsafe { e.run::<Plain<true>>() });
        // SAFETY: as above
        let separate = results(|e| unsafe { e.run::<Plain<false>>() });
        assert_ne!(fused, separate);
        for path in KernelPath::available() {
            let expected = if path == KernelPath::B { &separate } else { &fused };
            assert_eq!(&results(|e| dispatch(path, e)), expected, "{}", path.name());
        }
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx") {
            // SAFETY: just asked
            assert_eq!(results(|e| unsafe { with_avx(e) }), separate, "AVX");
        }
    }
}
