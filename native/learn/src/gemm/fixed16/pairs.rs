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
    /// Whether [`Self::madd`] is one instruction, without a register for the products.
    const FUSED: bool = false;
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

    /// The larger of `largest` and the magnitude of `v` in each lane; NaN in `v` never passes.
    unsafe fn larger(largest: Self::Float, v: Self::Float) -> Self::Float;
    /// `low` (k) and `high` (k + 1), within int16, rounded to the nearest whole numbers (even of two), as words of pairs at
    /// `p`.
    unsafe fn store_words(low: Self::Float, high: Self::Float, p: *mut u32);
    /// The values of `first` and then `second`, within int16, rounded so, as words of pairs of neighbours at `p`: (0, 1),
    /// (2, 3) …
    unsafe fn store_adjacent_words(first: Self::Float, second: Self::Float, p: *mut u32);
    /// Only the exponent of each lane: the power of two at or below it, zero for the smallest numbers, infinity for
    /// infinity.
    unsafe fn power_below(v: Self::Float) -> Self::Float;
    /// `yes` in the lanes where `x > limit`, `no` in the others (also where x is NaN).
    unsafe fn above(x: Self::Float, limit: Self::Float, yes: Self::Float, no: Self::Float) -> Self::Float;
}

/// The exponent bits of a float.
const EXPONENT: u32 = 0x7f80_0000;

/// Four lanes without intrinsics, for the reference and for processors that are neither x86-64 nor ARM64.
#[derive(Clone, Copy)]
pub(crate) struct Whole([i32; 4]);

impl Pairs for Whole {
    const LANES: usize = 4;
    const FUSED: bool = true;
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
    #[inline(always)]
    unsafe fn larger(largest: Plain<false>, v: Plain<false>) -> Plain<false> {
        let mut lanes = largest.0;
        for (largest, v) in lanes.iter_mut().zip(v.0) {
            *largest = if v.abs() > *largest { v.abs() } else { *largest };
        }
        Plain(lanes)
    }
    #[inline(always)]
    unsafe fn store_words(low: Plain<false>, high: Plain<false>, p: *mut u32) {
        // the low bits of x + 1.5 · 2²³ are x rounded so
        const SHIFT: f32 = 12_582_912.0;
        let nearest = |x: f32| (x + SHIFT).to_bits().wrapping_sub(SHIFT.to_bits());
        let words: [u32; 4] = std::array::from_fn(|j| (nearest(high.0[j]) << 16) | (nearest(low.0[j]) & 0xffff));
        p.cast::<[u32; 4]>().write(words)
    }
    #[inline(always)]
    unsafe fn store_adjacent_words(first: Plain<false>, second: Plain<false>, p: *mut u32) {
        let [a, b, c, d] = first.0;
        let [e, f, g, h] = second.0;
        Self::store_words(Plain([a, c, e, g]), Plain([b, d, f, h]), p);
    }
    #[inline(always)]
    unsafe fn power_below(v: Plain<false>) -> Plain<false> {
        Plain(v.0.map(|v| f32::from_bits(v.to_bits() & EXPONENT)))
    }
    #[inline(always)]
    unsafe fn above(x: Plain<false>, limit: Plain<false>, yes: Plain<false>, no: Plain<false>) -> Plain<false> {
        Plain(std::array::from_fn(|j| {
            if x.0[j] > limit.0[j] {
                yes.0[j]
            } else {
                no.0[j]
            }
        }))
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) use x86::{Avx2Pairs, Sse2Pairs, VnniPairs};

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use super::{Pairs, EXPONENT};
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
        // of two values of which one is NaN the processor takes the second one: the largest stands there
        #[inline(always)]
        unsafe fn larger(largest: Sse2, v: Sse2) -> Sse2 {
            let magnitude = _mm_andnot_ps(_mm_set1_ps(-0.0), v.0);
            Sse2(_mm_max_ps(magnitude, largest.0))
        }
        #[inline(always)]
        unsafe fn store_words(low: Sse2, high: Sse2, p: *mut u32) {
            let low = _mm_and_si128(_mm_cvtps_epi32(low.0), _mm_set1_epi32(0xffff));
            let high = _mm_slli_epi32::<16>(_mm_cvtps_epi32(high.0));
            _mm_storeu_si128(p.cast(), _mm_or_si128(low, high));
        }
        // packing with saturation leaves values within int16 as they are
        #[inline(always)]
        unsafe fn store_adjacent_words(first: Sse2, second: Sse2, p: *mut u32) {
            let words = _mm_packs_epi32(_mm_cvtps_epi32(first.0), _mm_cvtps_epi32(second.0));
            _mm_storeu_si128(p.cast(), words);
        }
        #[inline(always)]
        unsafe fn power_below(v: Sse2) -> Sse2 {
            Sse2(_mm_and_ps(v.0, _mm_castsi128_ps(_mm_set1_epi32(EXPONENT as i32))))
        }
        #[inline(always)]
        unsafe fn above(x: Sse2, limit: Sse2, yes: Sse2, no: Sse2) -> Sse2 {
            let mask = _mm_cmpgt_ps(x.0, limit.0);
            Sse2(_mm_or_ps(_mm_and_ps(mask, yes.0), _mm_andnot_ps(mask, no.0)))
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
            #[inline(always)]
            unsafe fn larger(largest: Avx2, v: Avx2) -> Avx2 {
                let magnitude = _mm256_andnot_ps(_mm256_set1_ps(-0.0), v.0);
                Avx2(_mm256_max_ps(magnitude, largest.0))
            }
            #[inline(always)]
            unsafe fn store_words(low: Avx2, high: Avx2, p: *mut u32) {
                let high = _mm256_slli_epi32::<16>(_mm256_cvtps_epi32(high.0));
                let words = _mm256_blend_epi16::<0b1010_1010>(_mm256_cvtps_epi32(low.0), high);
                _mm256_storeu_si256(p.cast(), words);
            }
            // packed in each half of the register, then the quarters put in order
            #[inline(always)]
            unsafe fn store_adjacent_words(first: Avx2, second: Avx2, p: *mut u32) {
                let words = _mm256_packs_epi32(_mm256_cvtps_epi32(first.0), _mm256_cvtps_epi32(second.0));
                _mm256_storeu_si256(p.cast(), _mm256_permute4x64_epi64::<0b11_01_10_00>(words));
            }
            #[inline(always)]
            unsafe fn power_below(v: Avx2) -> Avx2 {
                Avx2(_mm256_and_ps(
                    v.0,
                    _mm256_castsi256_ps(_mm256_set1_epi32(EXPONENT as i32)),
                ))
            }
            #[inline(always)]
            unsafe fn above(x: Avx2, limit: Avx2, yes: Avx2, no: Avx2) -> Avx2 {
                Avx2(_mm256_blendv_ps(
                    no.0,
                    yes.0,
                    _mm256_cmp_ps::<_CMP_GT_OQ>(x.0, limit.0),
                ))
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
        const FUSED: bool = true;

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

    use super::{Pairs, EXPONENT};
    use crate::lanes::Neon;

    /// `smlal` by a lane of A: the pairs of four columns are parted into k and k + 1 as they are loaded (`ld2`).
    #[derive(Clone, Copy)]
    pub(crate) struct NeonPairs(int32x4_t);

    impl Pairs for NeonPairs {
        const LANES: usize = 4;
        const COUNT: usize = 32;
        const FUSED: bool = true;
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
        // the number of the two where one is NaN
        #[inline(always)]
        unsafe fn larger(largest: Neon, v: Neon) -> Neon {
            Neon(vmaxnmq_f32(largest.0, vabsq_f32(v.0)))
        }
        #[inline(always)]
        unsafe fn store_words(low: Neon, high: Neon, p: *mut u32) {
            let words = vsliq_n_s32::<16>(vcvtnq_s32_f32(low.0), vcvtnq_s32_f32(high.0));
            vst1q_s32(p.cast(), words);
        }
        #[inline(always)]
        unsafe fn store_adjacent_words(first: Neon, second: Neon, p: *mut u32) {
            let words = vcombine_s16(
                vqmovn_s32(vcvtnq_s32_f32(first.0)),
                vqmovn_s32(vcvtnq_s32_f32(second.0)),
            );
            vst1q_s16(p.cast(), words);
        }
        #[inline(always)]
        unsafe fn power_below(v: Neon) -> Neon {
            let bits = vandq_u32(vreinterpretq_u32_f32(v.0), vdupq_n_u32(EXPONENT));
            Neon(vreinterpretq_f32_u32(bits))
        }
        #[inline(always)]
        unsafe fn above(x: Neon, limit: Neon, yes: Neon, no: Neon) -> Neon {
            Neon(vbslq_f32(vcgtq_f32(x.0, limit.0), yes.0, no.0))
        }
    }
}
