//! Registers of floats: one source of every kernel of learning for all the paths ([`KernelPath`]). A kernel is written
//! once over [`Register`] and [`kernel!`] builds it for AVX2 + FMA, SSE2 (each x86-64 processor – old computers too), NEON
//! and plain Rust.
//!
//! Each lane is computed by itself and in the same order whatever the width, so there are only two results: with fused
//! multiply-adds (AVX2 + FMA, NEON, the reference) and without them (SSE2, AVX, plain B) – the same to the bit inside each
//! of the two groups. e^x, σ and tanh are own polynomials with this property (`Kernels.Exp` in C#).

#[cfg(target_arch = "aarch64")]
mod neon;
mod plain;
#[cfg(target_arch = "x86_64")]
mod x86;

use iris_core::kernels::KernelPath;

#[cfg(target_arch = "aarch64")]
pub(crate) use neon::Neon;
pub(crate) use plain::Plain;
#[cfg(target_arch = "x86_64")]
pub(crate) use x86::{Avx, Avx2, Sse2};

/// A register of [`Self::LANES`] floats and what the kernels need of it.
///
/// # Safety
/// The methods may be used only in a function that has the instructions of the register enabled; pointers must be valid for
/// all the lanes.
pub(crate) trait Register: Copy {
    const LANES: usize;
    /// Registers of the processor: how many sums a kernel can keep.
    const COUNT: usize = 16;
    /// Whether [`Self::mul_add`] is one instruction, without a register for the product.
    const FUSED: bool = false;

    unsafe fn splat(v: f32) -> Self;
    unsafe fn load(p: *const f32) -> Self;
    /// `p` is a multiple of 64 bytes (packed panels): the oldest processors read those faster.
    #[inline(always)]
    unsafe fn load_aligned(p: *const f32) -> Self {
        Self::load(p)
    }
    unsafe fn store(self, p: *mut f32);
    unsafe fn add(self, other: Self) -> Self;
    unsafe fn sub(self, other: Self) -> Self;
    unsafe fn mul(self, other: Self) -> Self;
    unsafe fn div(self, other: Self) -> Self;
    /// `self · b + c`, fused where the path has it.
    unsafe fn mul_add(self, b: Self, c: Self) -> Self;
    /// The value held within `low ..= high`; NaN stays NaN.
    unsafe fn clamp(self, low: f32, high: f32) -> Self;
    /// n = the nearest whole number (even of two) and 2ⁿ, for |n| ≤ 127.
    unsafe fn round_and_power(self) -> (Self, Self);

    /// Asks for the line of the cache at `p`, which will be needed soon; any address is allowed.
    #[inline(always)]
    unsafe fn prefetch(p: *const f32) {
        #[cfg(target_arch = "x86_64")]
        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(p.cast());
        #[cfg(not(target_arch = "x86_64"))]
        let _ = p;
    }

    /// The first `count` values at `p`, zeros in the other lanes.
    #[inline(always)]
    unsafe fn load_part(p: *const f32, count: usize) -> Self {
        if count >= Self::LANES {
            return Self::load(p);
        }
        let mut lanes = [0f32; MOST];
        std::ptr::copy_nonoverlapping(p, lanes.as_mut_ptr(), count);
        Self::load(lanes.as_ptr())
    }

    /// Stores only the first `count` lanes.
    #[inline(always)]
    unsafe fn store_part(self, p: *mut f32, count: usize) {
        if count >= Self::LANES {
            return self.store(p);
        }
        let mut lanes = [0f32; MOST];
        self.store(lanes.as_mut_ptr());
        std::ptr::copy_nonoverlapping(lanes.as_ptr(), p, count);
    }

    /// e^x to about a unit in the last place: x = n ln 2 + r with n whole (r taken off in two parts, so it keeps all its
    /// bits), e^r by a polynomial of degree six on |r| ≤ ln 2 / 2, and 2ⁿ straight into the exponent. x is held within
    /// −87 … 88, where e^x is a normal number: it never gives infinity or zero.
    #[inline(always)]
    unsafe fn exp(self) -> Self {
        let x = self.clamp(-87.0, 88.0);
        let (n, power) = x.mul(Self::splat(std::f32::consts::LOG2_E)).round_and_power();
        let r = n.mul_add(Self::splat(-0.693_359_4), x);
        let r = n.mul_add(Self::splat(2.121_944_4e-4), r);
        let mut p = Self::splat(1.987_569_1e-4);
        for c in [1.398_199_9e-3, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_5e-1, 5e-1] {
            p = p.mul_add(r, Self::splat(c));
        }
        p.mul_add(r.mul(r), r.add(Self::splat(1.0))).mul(power)
    }

    /// σ(x) = 1 / (1 + e^−x).
    #[inline(always)]
    unsafe fn sigmoid(self) -> Self {
        let one = Self::splat(1.0);
        one.div(one.add(Self::splat(0.0).sub(self).exp()))
    }

    /// tanh x = 1 − 2 / (e^2x + 1): exact enough everywhere and saturates cleanly.
    #[inline(always)]
    unsafe fn tanh(self) -> Self {
        let one = Self::splat(1.0);
        one.sub(Self::splat(2.0).div(self.add(self).exp().add(one)))
    }
}

/// The most lanes of any register.
pub(crate) const MOST: usize = 8;

/// The path that really runs here: a vector path the processor does not have is replaced by the reference, the path
/// without FMA uses the plain AVX of processors that have nothing newer (only for products, `wide`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(dead_code)] // each processor has only some of them
pub(crate) enum Unit {
    Avx2,
    Avx,
    Sse2,
    Neon,
    Fused,
    Separate,
}

impl Unit {
    pub fn new(path: KernelPath) -> Self {
        match path {
            KernelPath::Avx2 if KernelPath::vector_a() == Some(path) => Unit::Avx2,
            KernelPath::Neon if KernelPath::vector_a() == Some(path) => Unit::Neon,
            KernelPath::B if cfg!(target_arch = "x86_64") => Unit::Sse2,
            KernelPath::B => Unit::Separate,
            _ => Unit::Fused,
        }
    }

    /// As [`Self::new`], but the path without FMA takes 8 lanes where the processor has AVX and no AVX2 (the same results).
    /// A newer processor told to use the path B keeps to SSE2, so that it does what an old one would.
    pub fn wide(path: KernelPath) -> Self {
        #[cfg(target_arch = "x86_64")]
        if path == KernelPath::B && KernelPath::vector_a().is_none() && is_x86_feature_detected!("avx") {
            return Unit::Avx;
        }
        Self::new(path)
    }
}

/// `kernel!(fn name = generic(argument: type, …) -> result)`: a function `name(unit, argument, …)` that calls
/// `generic::<R>` built with the instructions of the unit.
macro_rules! kernel {
    ($(#[$note:meta])* $name:ident = $generic:ident ( $($a:ident : $t:ty),* $(,)? ) $(-> $result:ty)?) => {
        $(#[$note])*
        #[allow(clippy::too_many_arguments)]
        pub(crate) unsafe fn $name(unit: $crate::lanes::Unit, $($a: $t),*) $(-> $result)? {
            use $crate::lanes::Unit;
            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx2,fma")]
            unsafe fn avx2($($a: $t),*) $(-> $result)? {
                $generic::<$crate::lanes::Avx2>($($a),*)
            }
            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx")]
            unsafe fn avx($($a: $t),*) $(-> $result)? {
                $generic::<$crate::lanes::Avx>($($a),*)
            }
            match unit {
                #[cfg(target_arch = "x86_64")]
                Unit::Avx2 => avx2($($a),*),
                #[cfg(target_arch = "x86_64")]
                Unit::Avx => avx($($a),*),
                #[cfg(target_arch = "x86_64")]
                Unit::Sse2 => $generic::<$crate::lanes::Sse2>($($a),*),
                #[cfg(target_arch = "aarch64")]
                Unit::Neon => $generic::<$crate::lanes::Neon>($($a),*),
                Unit::Separate => $generic::<$crate::lanes::Plain<false>>($($a),*),
                _ => $generic::<$crate::lanes::Plain<true>>($($a),*),
            }
        }
    };
}
pub(crate) use kernel;

/// Memory for panels, a multiple of 64 bytes from its start (a line of the cache): no register is read across two lines.
#[derive(Default, Clone)]
pub(crate) struct Aligned(Vec<Line>);

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([f32; 16]);

impl Aligned {
    pub const fn new() -> Self {
        Self(Vec::new())
    }

    /// Room for `length` values; what was there before stays, so nothing is cleared twice.
    pub fn room(&mut self, length: usize) -> &mut [f32] {
        let lines = length.div_ceil(16);
        if self.0.len() < lines {
            self.0.resize(lines, Line([0.0; 16]));
        }
        // SAFETY: a line is 16 floats and nothing else (its size is its alignment), lines follow one another
        let all = unsafe { std::slice::from_raw_parts_mut(self.0.as_mut_ptr().cast(), self.0.len() * 16) };
        &mut all[..length]
    }

    pub fn values(&self) -> &[f32] {
        // SAFETY: as above
        unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast(), self.0.len() * 16) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    kernel! {
        /// e^x, σ(x) and tanh x of `length` values.
        functions = functions_on(length: usize, x: *const f32, y: *mut f32)
    }

    #[inline(always)]
    unsafe fn functions_on<R: Register>(length: usize, x: *const f32, y: *mut f32) {
        for k in (0..length).step_by(R::LANES) {
            let count = length - k;
            let v = R::load_part(x.add(k), count);
            for (i, v) in [v.exp(), v.sigmoid(), v.tanh()].iter().enumerate() {
                v.store_part(y.add(i * length + k), count);
            }
        }
    }

    #[test]
    fn functions_are_exact_and_same_on_every_width() {
        // an odd count, so that the last register is not full
        let mut x: Vec<f32> = (-9000..9000).map(|i| i as f32 / 100.0 + 0.001).collect();
        x.extend([0.0, -0.0, 1e30, -1e30, f32::INFINITY, f32::NEG_INFINITY, f32::NAN]);
        let count = x.len();
        let compute = |unit| {
            let mut y = vec![0f32; 3 * count];
            // SAFETY: `available` and the caller give units of this processor; y has three values for each of x
            unsafe { functions(unit, count, x.as_ptr(), y.as_mut_ptr()) };
            y
        };
        let bits = |y: &[f32]| {
            y.iter()
                .map(|v| v.to_bits() & !(u32::from(v.is_nan()) << 31))
                .collect::<Vec<_>>()
        };
        let y = compute(Unit::Fused);
        for (i, &x) in x.iter().enumerate() {
            let [e, s, t] = [0, 1, 2].map(|f| f64::from(y[f * count + i]));
            if x.is_nan() {
                assert!(e.is_nan() && s.is_nan() && t.is_nan());
                continue;
            }
            let x = f64::from(x);
            let exact = x.clamp(-87.0, 88.0).exp();
            assert!((e - exact).abs() < 2e-7 * exact, "e^{x} = {e}");
            assert!((s - 1.0 / (1.0 + (-x).exp())).abs() < 2e-7, "σ({x}) = {s}");
            assert!((t - x.tanh()).abs() < 2e-7, "tanh {x} = {t}");
        }
        for path in KernelPath::available() {
            let same = if path == KernelPath::B {
                Unit::Separate
            } else {
                Unit::Fused
            };
            assert_eq!(bits(&compute(Unit::new(path))), bits(&compute(same)), "{}", path.name());
        }
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx") {
            assert_eq!(bits(&compute(Unit::Avx)), bits(&compute(Unit::Separate)), "AVX");
        }
    }
}
