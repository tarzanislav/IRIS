//! Registers of x86-64: AVX2 + FMA, AVX of the processors before it and SSE2, which every one has.

use std::arch::x86_64::*;

use super::Register;

#[derive(Clone, Copy)]
pub(crate) struct Avx2(pub(crate) __m256);

/// Eight lanes without FMA; only for the product of matrices (AVX itself has no whole numbers for 2ⁿ).
#[derive(Clone, Copy)]
pub(crate) struct Avx(__m256);

#[derive(Clone, Copy)]
pub(crate) struct Sse2(pub(crate) __m128);

/// What the two registers of eight lanes have in common.
macro_rules! eight_lanes {
    () => {
        const LANES: usize = 8;

        #[inline(always)]
        unsafe fn splat(v: f32) -> Self {
            Self(_mm256_set1_ps(v))
        }
        #[inline(always)]
        unsafe fn load(p: *const f32) -> Self {
            Self(_mm256_loadu_ps(p))
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f32) {
            _mm256_storeu_ps(p, self.0)
        }
        #[inline(always)]
        unsafe fn add(self, other: Self) -> Self {
            Self(_mm256_add_ps(self.0, other.0))
        }
        #[inline(always)]
        unsafe fn sub(self, other: Self) -> Self {
            Self(_mm256_sub_ps(self.0, other.0))
        }
        #[inline(always)]
        unsafe fn mul(self, other: Self) -> Self {
            Self(_mm256_mul_ps(self.0, other.0))
        }
        #[inline(always)]
        unsafe fn div(self, other: Self) -> Self {
            Self(_mm256_div_ps(self.0, other.0))
        }
        // of two values of which one is NaN the processor takes the second one: x stands there
        #[inline(always)]
        unsafe fn clamp(self, low: f32, high: f32) -> Self {
            Self(_mm256_min_ps(
                _mm256_set1_ps(high),
                _mm256_max_ps(_mm256_set1_ps(low), self.0),
            ))
        }
    };
}

impl Register for Avx2 {
    eight_lanes!();
    const FUSED: bool = true;

    #[inline(always)]
    unsafe fn mul_add(self, b: Self, c: Self) -> Self {
        Self(_mm256_fmadd_ps(self.0, b.0, c.0))
    }
    #[inline(always)]
    unsafe fn round_and_power(self) -> (Self, Self) {
        let n = _mm256_cvtps_epi32(self.0);
        let power = _mm256_slli_epi32::<23>(_mm256_add_epi32(n, _mm256_set1_epi32(127)));
        (Self(_mm256_cvtepi32_ps(n)), Self(_mm256_castsi256_ps(power)))
    }
}

impl Register for Avx {
    eight_lanes!();

    #[inline(always)]
    unsafe fn mul_add(self, b: Self, c: Self) -> Self {
        Self(_mm256_add_ps(_mm256_mul_ps(self.0, b.0), c.0))
    }
    #[inline(always)]
    unsafe fn round_and_power(self) -> (Self, Self) {
        let (n0, p0) = Sse2(_mm256_castps256_ps128(self.0)).round_and_power();
        let (n1, p1) = Sse2(_mm256_extractf128_ps::<1>(self.0)).round_and_power();
        (Self(_mm256_set_m128(n1.0, n0.0)), Self(_mm256_set_m128(p1.0, p0.0)))
    }
}

impl Register for Sse2 {
    const LANES: usize = 4;

    #[inline(always)]
    unsafe fn splat(v: f32) -> Self {
        Self(_mm_set1_ps(v))
    }
    #[inline(always)]
    unsafe fn load(p: *const f32) -> Self {
        Self(_mm_loadu_ps(p))
    }
    #[inline(always)]
    unsafe fn load_aligned(p: *const f32) -> Self {
        Self(_mm_load_ps(p))
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut f32) {
        _mm_storeu_ps(p, self.0)
    }
    #[inline(always)]
    unsafe fn add(self, other: Self) -> Self {
        Self(_mm_add_ps(self.0, other.0))
    }
    #[inline(always)]
    unsafe fn sub(self, other: Self) -> Self {
        Self(_mm_sub_ps(self.0, other.0))
    }
    #[inline(always)]
    unsafe fn mul(self, other: Self) -> Self {
        Self(_mm_mul_ps(self.0, other.0))
    }
    #[inline(always)]
    unsafe fn div(self, other: Self) -> Self {
        Self(_mm_div_ps(self.0, other.0))
    }
    #[inline(always)]
    unsafe fn mul_add(self, b: Self, c: Self) -> Self {
        Self(_mm_add_ps(_mm_mul_ps(self.0, b.0), c.0))
    }
    #[inline(always)]
    unsafe fn clamp(self, low: f32, high: f32) -> Self {
        Self(_mm_min_ps(_mm_set1_ps(high), _mm_max_ps(_mm_set1_ps(low), self.0)))
    }
    #[inline(always)]
    unsafe fn round_and_power(self) -> (Self, Self) {
        let n = _mm_cvtps_epi32(self.0);
        let power = _mm_slli_epi32::<23>(_mm_add_epi32(n, _mm_set1_epi32(127)));
        (Self(_mm_cvtepi32_ps(n)), Self(_mm_castsi128_ps(power)))
    }
}
