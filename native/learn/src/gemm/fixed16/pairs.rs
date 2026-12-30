//! Registers of whole numbers for the products of fixed16: lanes of int32 sums, each fed by pairs of int16 – two steps of
//! k of A times the same two of B – in one instruction where the processor has it: `pmaddwd` of SSE2, `vpmaddwd` of AVX2,
//! `vpdpwssd` of AVX-VNNI (which adds as well) and `smlal` of NEON. Whole numbers are exact, so every one of them gives
//! the same sums, and so the same bits after them.

use crate::lanes::{Plain, Register};

/// int32 sums of [`Self::LANES`] columns.
///
/// # Safety
/// As [`Register`]: only in a function with the instructions of the unit enabled, pointers valid for all the lanes.
pub(crate) trait Pairs: Copy {
    const LANES: usize;
    /// Registers of the processor.
    const COUNT: usize = 16;
    /// The floats the sums are turned into, as many lanes.
    type Float: Register;
    /// One pair of A (k, k + 1) ready for all the columns.
    type Pair: Copy;
    /// The pairs of [`Self::LANES`] columns of B.
    type Columns: Copy;

    unsafe fn zero() -> Self;
    /// The pair at `p`: a word of two int16, k in its low half.
    unsafe fn pair(p: *const u32) -> Self::Pair;
    /// [`Self::LANES`] pairs from `p`, column after column.
    unsafe fn columns(p: *const u32) -> Self::Columns;
    /// `self + a.0 · b.0 + a.1 · b.1` in each lane.
    unsafe fn madd(self, a: Self::Pair, b: Self::Columns) -> Self;
    /// The sums as floats, rounded to the nearest (even of two) where they have more than 24 bits.
    unsafe fn float(self) -> Self::Float;
}

/// Four lanes without intrinsics, for the reference and for processors that are neither x86-64 nor ARM64.
#[derive(Clone, Copy)]
pub(crate) struct Whole([i32; 4]);

impl Pairs for Whole {
    const LANES: usize = 4;
    type Float = Plain<false>;
    type Pair = u32;
    type Columns = [u32; 4];

    #[inline(always)]
    unsafe fn zero() -> Self {
        Self([0; 4])
    }
    #[inline(always)]
    unsafe fn pair(p: *const u32) -> u32 {
        p.read()
    }
    #[inline(always)]
    unsafe fn columns(p: *const u32) -> [u32; 4] {
        p.cast::<[u32; 4]>().read()
    }
    #[inline(always)]
    unsafe fn madd(mut self, a: u32, b: [u32; 4]) -> Self {
        // the bounds of the packing keep every sum within int32; wrapping, as the processors do, keeps a block of NaN (whose
        // whole numbers mean nothing) from stopping the program
        let product = |x: u32, y: u32| i32::from(x as i16).wrapping_mul(i32::from(y as i16));
        for (sum, b) in self.0.iter_mut().zip(b) {
            let pair = product(a, b).wrapping_add(product(a >> 16, b >> 16));
            *sum = sum.wrapping_add(pair);
        }
        self
    }
    #[inline(always)]
    unsafe fn float(self) -> Plain<false> {
        Plain(self.0.map(|v| v as f32))
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) use x86::{Avx2Pairs, Sse2Pairs, VnniPairs};

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use super::Pairs;
    use crate::lanes::{Avx2, Sse2};

    #[derive(Clone, Copy)]
    pub(crate) struct Sse2Pairs(__m128i);

    /// `vpmaddwd` and an addition.
    #[derive(Clone, Copy)]
    pub(crate) struct Avx2Pairs(__m256i);

    /// `vpdpwssd`: the products and the addition in one instruction, no register for the products.
    #[derive(Clone, Copy)]
    pub(crate) struct VnniPairs(__m256i);

    impl Pairs for Sse2Pairs {
        const LANES: usize = 4;
        type Float = Sse2;
        type Pair = __m128i;
        type Columns = __m128i;

        #[inline(always)]
        unsafe fn zero() -> Self {
            Self(_mm_setzero_si128())
        }
        #[inline(always)]
        unsafe fn pair(p: *const u32) -> __m128i {
            _mm_set1_epi32(p.read() as i32)
        }
        #[inline(always)]
        unsafe fn columns(p: *const u32) -> __m128i {
            // packed panels start at a multiple of 64 bytes and a register is 16 of them
            _mm_load_si128(p.cast())
        }
        #[inline(always)]
        unsafe fn madd(self, a: __m128i, b: __m128i) -> Self {
            Self(_mm_add_epi32(self.0, _mm_madd_epi16(a, b)))
        }
        #[inline(always)]
        unsafe fn float(self) -> Sse2 {
            Sse2(_mm_cvtepi32_ps(self.0))
        }
    }

    /// What the two registers of eight lanes have in common.
    macro_rules! eight_lanes {
        () => {
            const LANES: usize = 8;
            type Float = Avx2;
            type Pair = __m256i;
            type Columns = __m256i;

            #[inline(always)]
            unsafe fn zero() -> Self {
                Self(_mm256_setzero_si256())
            }
            #[inline(always)]
            unsafe fn pair(p: *const u32) -> __m256i {
                _mm256_set1_epi32(p.read() as i32)
            }
            #[inline(always)]
            unsafe fn columns(p: *const u32) -> __m256i {
                _mm256_load_si256(p.cast())
            }
            #[inline(always)]
            unsafe fn float(self) -> Avx2 {
                Avx2(_mm256_cvtepi32_ps(self.0))
            }
        };
    }

    impl Pairs for Avx2Pairs {
        eight_lanes!();

        #[inline(always)]
        unsafe fn madd(self, a: __m256i, b: __m256i) -> Self {
            Self(_mm256_add_epi32(self.0, _mm256_madd_epi16(a, b)))
        }
    }

    impl Pairs for VnniPairs {
        eight_lanes!();

        #[inline(always)]
        unsafe fn madd(self, a: __m256i, b: __m256i) -> Self {
            Self(_mm256_dpwssd_avx_epi32(self.0, a, b))
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub(crate) use arm::NeonPairs;

#[cfg(target_arch = "aarch64")]
mod arm {
    use std::arch::aarch64::*;

    use super::Pairs;
    use crate::lanes::Neon;

    /// `smlal` by a lane of A: the pairs of four columns are parted into k and k + 1 as they are loaded (`ld2`).
    #[derive(Clone, Copy)]
    pub(crate) struct NeonPairs(int32x4_t);

    impl Pairs for NeonPairs {
        const LANES: usize = 4;
        const COUNT: usize = 32;
        type Float = Neon;
        type Pair = int16x4_t;
        type Columns = int16x4x2_t;

        #[inline(always)]
        unsafe fn zero() -> Self {
            Self(vdupq_n_s32(0))
        }
        #[inline(always)]
        unsafe fn pair(p: *const u32) -> int16x4_t {
            vreinterpret_s16_s32(vld1_dup_s32(p.cast()))
        }
        #[inline(always)]
        unsafe fn columns(p: *const u32) -> int16x4x2_t {
            vld2_s16(p.cast())
        }
        #[inline(always)]
        unsafe fn madd(self, a: int16x4_t, b: int16x4x2_t) -> Self {
            Self(vmlal_lane_s16::<1>(vmlal_lane_s16::<0>(self.0, b.0, a), b.1, a))
        }
        #[inline(always)]
        unsafe fn float(self) -> Neon {
            Neon(vcvtq_f32_s32(self.0))
        }
    }
}
