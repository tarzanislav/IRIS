//! Eight values computed side by side – mostly the same column of eight rows of a picture, so that sums running along a
//! row (coverage, blur, the noise generator) need not wait for each other. The same eight lanes on every processor: one
//! register with AVX2, two with SSE2, a plain array elsewhere. Every operation is one correctly rounded operation of
//! IEEE 754 (no fused multiply-add), so all of them give the same bits.

use iris_core::kernels::KernelPath;

/// Eight bytes of eight rows.
pub type Bytes8 = [[u8; 8]; 8];

/// The registers of a processor; a value of the type is the proof that the processor has them.
pub trait Lanes: Copy {
    /// 8 × f32
    type F: Copy;
    /// 8 × f64
    type D: Copy;
    /// 8 × u64
    type U: Copy;

    fn splat(self, v: f32) -> Self::F;
    fn load(self, v: &[f32; 8]) -> Self::F;
    fn store(self, v: Self::F, to: &mut [f32; 8]);
    fn add(self, a: Self::F, b: Self::F) -> Self::F;
    fn sub(self, a: Self::F, b: Self::F) -> Self::F;
    fn mul(self, a: Self::F, b: Self::F) -> Self::F;
    fn div(self, a: Self::F, b: Self::F) -> Self::F;
    fn min(self, a: Self::F, b: Self::F) -> Self::F;
    fn max(self, a: Self::F, b: Self::F) -> Self::F;
    fn abs(self, a: Self::F) -> Self::F;
    /// The nearest whole number, halves to the even one (|a| < 2³¹).
    fn round(self, a: Self::F) -> Self::F;
    /// Bit i: a > b in lane i.
    fn above(self, a: Self::F, b: Self::F) -> u32;
    /// Rows ↔ columns.
    fn transpose(self, a: [Self::F; 8]) -> [Self::F; 8];

    /// Eight rows of bytes as eight columns.
    fn columns(self, rows: &Bytes8) -> [Self::F; 8];
    fn widen(self, bytes: &[u8; 8]) -> Self::F;
    /// Eight columns of values cut down to whole numbers and kept within 0 – 255, as eight rows of bytes.
    fn floor_rows(self, columns: [Self::F; 8]) -> Bytes8;
    /// Rounded (halves to the even number) and kept within 0 – 255.
    fn to_bytes(self, values: [Self::F; 4]) -> [u8; 32];

    fn splat_d(self, v: f64) -> Self::D;
    fn load_d(self, v: &[f64; 8]) -> Self::D;
    fn store_d(self, v: Self::D, to: &mut [f64; 8]);
    fn add_d(self, a: Self::D, b: Self::D) -> Self::D;
    fn sub_d(self, a: Self::D, b: Self::D) -> Self::D;
    fn mul_d(self, a: Self::D, b: Self::D) -> Self::D;
    /// The larger of `a` and `low`, then the smaller of that and `high`.
    fn clamp_d(self, a: Self::D, low: Self::D, high: Self::D) -> Self::D;
    fn to_d(self, a: Self::F) -> Self::D;
    fn to_f(self, a: Self::D) -> Self::F;
    /// Whole parts of numbers from 0 to 32 767 as numbers, and `y · stride + x + base` of two such whole parts.
    fn cells(self, x: Self::D, y: Self::D, stride: i16, base: i32) -> (Self::D, Self::D, [i32; 8]);
    /// The values at eight places and the ones right after them.
    ///
    /// # Safety
    /// `at[i]` and `at[i] + 1` lie inside `values`.
    unsafe fn pairs(self, values: &[f32], at: &[i32; 8]) -> (Self::F, Self::F);

    fn load_u(self, v: &[u64; 8]) -> Self::U;
    fn store_u(self, v: Self::U, to: &mut [u64; 8]);
    fn xor_u(self, a: Self::U, b: Self::U) -> Self::U;
    /// One step of the generator xorshift64 (13, 7, 17).
    fn step_u(self, state: Self::U) -> Self::U;
    /// The sum of the four 16-bit parts of each state less its mean (131 070).
    fn quarters(self, state: Self::U) -> Self::F;
}

/// Work written once for all registers.
pub trait Job {
    type Out;
    /// To be `#[inline(always)]`, as all it calls with the lanes: only so it is compiled for the registers.
    fn run<L: Lanes>(self, l: L) -> Self::Out;
}

/// The registers to compute with.
#[derive(Clone, Copy, Debug)]
pub enum Level {
    #[cfg(target_arch = "x86_64")]
    Avx2(x86::Avx2),
    #[cfg(target_arch = "x86_64")]
    Sse2(x86::Sse2),
    Plain(Plain),
}

impl Level {
    /// The registers of a path of kernels; what the processor does not have is replaced by less.
    pub fn of(path: KernelPath) -> Self {
        match path {
            #[cfg(target_arch = "x86_64")]
            KernelPath::Avx2 => x86::Avx2::new().map_or(Level::Sse2(x86::Sse2), Level::Avx2),
            #[cfg(target_arch = "x86_64")]
            KernelPath::B => Level::Sse2(x86::Sse2),
            _ => Level::Plain(Plain),
        }
    }

    /// Does the work with these registers.
    #[inline]
    pub fn run<J: Job>(self, job: J) -> J::Out {
        match self {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: a value of `Avx2` exists only where the processor has AVX2
            Level::Avx2(l) => unsafe { x86::with_avx2(l, job) },
            #[cfg(target_arch = "x86_64")]
            Level::Sse2(l) => job.run(l),
            Level::Plain(l) => job.run(l),
        }
    }
}

/// Arrays, for processors without a version of their own (the compiler makes what it can of them) and for tests.
#[derive(Clone, Copy, Debug)]
pub struct Plain;

#[inline(always)]
fn each<T: Copy, R>(a: [T; 8], b: [T; 8], f: impl Fn(T, T) -> R) -> [R; 8] {
    std::array::from_fn(|i| f(a[i], b[i]))
}

impl Lanes for Plain {
    type F = [f32; 8];
    type D = [f64; 8];
    type U = [u64; 8];

    #[inline(always)]
    fn splat(self, v: f32) -> [f32; 8] {
        [v; 8]
    }
    #[inline(always)]
    fn load(self, v: &[f32; 8]) -> [f32; 8] {
        *v
    }
    #[inline(always)]
    fn store(self, v: [f32; 8], to: &mut [f32; 8]) {
        *to = v;
    }
    #[inline(always)]
    fn add(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        each(a, b, |a, b| a + b)
    }
    #[inline(always)]
    fn sub(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        each(a, b, |a, b| a - b)
    }
    #[inline(always)]
    fn mul(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        each(a, b, |a, b| a * b)
    }
    #[inline(always)]
    fn div(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        each(a, b, |a, b| a / b)
    }
    #[inline(always)]
    fn min(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        each(a, b, f32::min)
    }
    #[inline(always)]
    fn max(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        each(a, b, f32::max)
    }
    #[inline(always)]
    fn abs(self, a: [f32; 8]) -> [f32; 8] {
        a.map(f32::abs)
    }
    #[inline(always)]
    fn round(self, a: [f32; 8]) -> [f32; 8] {
        a.map(f32::round_ties_even)
    }
    #[inline(always)]
    fn above(self, a: [f32; 8], b: [f32; 8]) -> u32 {
        (0..8).fold(0, |mask, i| mask | u32::from(a[i] > b[i]) << i)
    }
    #[inline(always)]
    fn transpose(self, a: [[f32; 8]; 8]) -> [[f32; 8]; 8] {
        std::array::from_fn(|i| std::array::from_fn(|j| a[j][i]))
    }

    #[inline(always)]
    fn columns(self, rows: &Bytes8) -> [[f32; 8]; 8] {
        std::array::from_fn(|x| std::array::from_fn(|y| f32::from(rows[y][x])))
    }
    #[inline(always)]
    fn widen(self, bytes: &[u8; 8]) -> [f32; 8] {
        bytes.map(f32::from)
    }
    #[inline(always)]
    fn floor_rows(self, columns: [[f32; 8]; 8]) -> Bytes8 {
        std::array::from_fn(|y| std::array::from_fn(|x| columns[x][y] as u8))
    }
    #[inline(always)]
    fn to_bytes(self, values: [[f32; 8]; 4]) -> [u8; 32] {
        std::array::from_fn(|i| values[i / 8][i % 8].round_ties_even() as u8)
    }

    #[inline(always)]
    fn splat_d(self, v: f64) -> [f64; 8] {
        [v; 8]
    }
    #[inline(always)]
    fn load_d(self, v: &[f64; 8]) -> [f64; 8] {
        *v
    }
    #[inline(always)]
    fn store_d(self, v: [f64; 8], to: &mut [f64; 8]) {
        *to = v;
    }
    #[inline(always)]
    fn add_d(self, a: [f64; 8], b: [f64; 8]) -> [f64; 8] {
        each(a, b, |a, b| a + b)
    }
    #[inline(always)]
    fn sub_d(self, a: [f64; 8], b: [f64; 8]) -> [f64; 8] {
        each(a, b, |a, b| a - b)
    }
    #[inline(always)]
    fn mul_d(self, a: [f64; 8], b: [f64; 8]) -> [f64; 8] {
        each(a, b, |a, b| a * b)
    }
    #[inline(always)]
    fn clamp_d(self, a: [f64; 8], low: [f64; 8], high: [f64; 8]) -> [f64; 8] {
        each(each(a, low, f64::max), high, f64::min)
    }
    #[inline(always)]
    fn to_d(self, a: [f32; 8]) -> [f64; 8] {
        a.map(f64::from)
    }
    #[inline(always)]
    fn to_f(self, a: [f64; 8]) -> [f32; 8] {
        a.map(|v| v as f32)
    }
    #[inline(always)]
    fn cells(self, x: [f64; 8], y: [f64; 8], stride: i16, base: i32) -> ([f64; 8], [f64; 8], [i32; 8]) {
        let (x, y) = (x.map(|v| v as i32), y.map(|v| v as i32));
        let at = each(x, y, |x, y| y * i32::from(stride) + x + base);
        (x.map(f64::from), y.map(f64::from), at)
    }
    #[inline(always)]
    unsafe fn pairs(self, values: &[f32], at: &[i32; 8]) -> ([f32; 8], [f32; 8]) {
        (at.map(|i| values[i as usize]), at.map(|i| values[i as usize + 1]))
    }

    #[inline(always)]
    fn load_u(self, v: &[u64; 8]) -> [u64; 8] {
        *v
    }
    #[inline(always)]
    fn store_u(self, v: [u64; 8], to: &mut [u64; 8]) {
        *to = v;
    }
    #[inline(always)]
    fn xor_u(self, a: [u64; 8], b: [u64; 8]) -> [u64; 8] {
        each(a, b, |a, b| a ^ b)
    }
    #[inline(always)]
    fn step_u(self, state: [u64; 8]) -> [u64; 8] {
        state.map(super::noise::step)
    }
    #[inline(always)]
    fn quarters(self, state: [u64; 8]) -> [f32; 8] {
        state.map(|s| {
            let sum = (s & 0xFFFF) + (s >> 16 & 0xFFFF) + (s >> 32 & 0xFFFF) + (s >> 48);
            (sum as i32 - 131_070) as f32
        })
    }
}

#[cfg(target_arch = "x86_64")]
pub mod x86 {
    use super::{Bytes8, Job, Lanes};
    use std::arch::x86_64::*;

    /// One register of 256 bits (AVX2).
    #[derive(Clone, Copy, Debug)]
    pub struct Avx2(());

    impl Avx2 {
        /// When the processor has it.
        pub fn new() -> Option<Self> {
            is_x86_feature_detected!("avx2").then_some(Self(()))
        }
    }

    /// Two registers of 128 bits; every x86-64 processor has SSE2.
    #[derive(Clone, Copy, Debug)]
    pub struct Sse2;

    /// # Safety
    /// The processor has AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn with_avx2<J: Job>(l: Avx2, job: J) -> J::Out {
        job.run(l)
    }

    /// Eight rows of eight bytes as eight columns of eight bytes, two to a register.
    #[inline(always)]
    fn turn(rows: &Bytes8) -> [__m128i; 4] {
        // SAFETY: SSE2 is everywhere on x86-64; the pointers are of arrays of 8 bytes
        unsafe {
            let two = |i: usize| {
                let (a, b) = (rows[i].as_ptr().cast(), rows[i + 1].as_ptr().cast());
                _mm_unpacklo_epi8(_mm_loadl_epi64(a), _mm_loadl_epi64(b))
            };
            let (a, b, c, d) = (two(0), two(2), two(4), two(6));
            let (a, b) = (_mm_unpacklo_epi16(a, b), _mm_unpackhi_epi16(a, b));
            let (c, d) = (_mm_unpacklo_epi16(c, d), _mm_unpackhi_epi16(c, d));
            [
                _mm_unpacklo_epi32(a, c),
                _mm_unpackhi_epi32(a, c),
                _mm_unpacklo_epi32(b, d),
                _mm_unpackhi_epi32(b, d),
            ]
        }
    }

    // SAFETY of all the blocks in this implementation: the value `self` is the proof of AVX2 (`Avx2::new`), loads and
    // stores go through references to arrays of the size of the register, without a demand on alignment
    impl Lanes for Avx2 {
        type F = __m256;
        type D = [__m256d; 2];
        type U = [__m256i; 2];

        #[inline(always)]
        fn splat(self, v: f32) -> __m256 {
            unsafe { _mm256_set1_ps(v) }
        }
        #[inline(always)]
        fn load(self, v: &[f32; 8]) -> __m256 {
            unsafe { _mm256_loadu_ps(v.as_ptr()) }
        }
        #[inline(always)]
        fn store(self, v: __m256, to: &mut [f32; 8]) {
            unsafe { _mm256_storeu_ps(to.as_mut_ptr(), v) }
        }
        #[inline(always)]
        fn add(self, a: __m256, b: __m256) -> __m256 {
            unsafe { _mm256_add_ps(a, b) }
        }
        #[inline(always)]
        fn sub(self, a: __m256, b: __m256) -> __m256 {
            unsafe { _mm256_sub_ps(a, b) }
        }
        #[inline(always)]
        fn mul(self, a: __m256, b: __m256) -> __m256 {
            unsafe { _mm256_mul_ps(a, b) }
        }
        #[inline(always)]
        fn div(self, a: __m256, b: __m256) -> __m256 {
            unsafe { _mm256_div_ps(a, b) }
        }
        #[inline(always)]
        fn min(self, a: __m256, b: __m256) -> __m256 {
            unsafe { _mm256_min_ps(a, b) }
        }
        #[inline(always)]
        fn max(self, a: __m256, b: __m256) -> __m256 {
            unsafe { _mm256_max_ps(a, b) }
        }
        #[inline(always)]
        fn abs(self, a: __m256) -> __m256 {
            unsafe { _mm256_andnot_ps(_mm256_set1_ps(-0.0), a) }
        }
        #[inline(always)]
        fn round(self, a: __m256) -> __m256 {
            unsafe { _mm256_cvtepi32_ps(_mm256_cvtps_epi32(a)) }
        }
        #[inline(always)]
        fn above(self, a: __m256, b: __m256) -> u32 {
            unsafe { _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(a, b)) as u32 }
        }
        #[inline(always)]
        fn transpose(self, a: [__m256; 8]) -> [__m256; 8] {
            unsafe {
                // quarters of 2 × 2, then of 4 × 4, then the halves of the registers
                let two = |i: usize| (_mm256_unpacklo_ps(a[i], a[i + 1]), _mm256_unpackhi_ps(a[i], a[i + 1]));
                let ((a0, a1), (b0, b1), (c0, c1), (d0, d1)) = (two(0), two(2), two(4), two(6));
                let four = |a: __m256, b: __m256| {
                    (
                        _mm256_shuffle_ps::<0b01_00_01_00>(a, b),
                        _mm256_shuffle_ps::<0b11_10_11_10>(a, b),
                    )
                };
                let ((e0, e1), (e2, e3)) = (four(a0, b0), four(a1, b1));
                let ((f0, f1), (f2, f3)) = (four(c0, d0), four(c1, d1));
                let low = |e: __m256, f: __m256| _mm256_permute2f128_ps::<0x20>(e, f);
                let high = |e: __m256, f: __m256| _mm256_permute2f128_ps::<0x31>(e, f);
                [
                    low(e0, f0),
                    low(e1, f1),
                    low(e2, f2),
                    low(e3, f3),
                    high(e0, f0),
                    high(e1, f1),
                    high(e2, f2),
                    high(e3, f3),
                ]
            }
        }

        #[inline(always)]
        fn columns(self, rows: &Bytes8) -> [__m256; 8] {
            let c = turn(rows);
            let f = |v: __m128i| unsafe { _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(v)) };
            let g = |v: __m128i| unsafe { f(_mm_unpackhi_epi64(v, v)) };
            [f(c[0]), g(c[0]), f(c[1]), g(c[1]), f(c[2]), g(c[2]), f(c[3]), g(c[3])]
        }
        #[inline(always)]
        fn widen(self, bytes: &[u8; 8]) -> __m256 {
            unsafe { _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(bytes.as_ptr().cast()))) }
        }
        #[inline(always)]
        fn floor_rows(self, c: [__m256; 8]) -> Bytes8 {
            unsafe {
                let two = |i: usize| _mm256_packs_epi32(_mm256_cvttps_epi32(c[i]), _mm256_cvttps_epi32(c[i + 1]));
                // in each half: four bytes of column 0, of 1, of 2, of 3 → the four columns of a row side by side
                let order =
                    _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15));
                let left = _mm256_shuffle_epi8(_mm256_packus_epi16(two(0), two(2)), order);
                let right = _mm256_shuffle_epi8(_mm256_packus_epi16(two(4), two(6)), order);
                let (a, b) = (_mm256_unpacklo_epi32(left, right), _mm256_unpackhi_epi32(left, right));
                let rows = [
                    _mm256_permute2x128_si256::<0x20>(a, b),
                    _mm256_permute2x128_si256::<0x31>(a, b),
                ];
                std::mem::transmute::<[__m256i; 2], Bytes8>(rows)
            }
        }
        #[inline(always)]
        fn to_bytes(self, v: [__m256; 4]) -> [u8; 32] {
            unsafe {
                let two = |i: usize| _mm256_packs_epi32(_mm256_cvtps_epi32(v[i]), _mm256_cvtps_epi32(v[i + 1]));
                let mixed = _mm256_packus_epi16(two(0), two(2));
                let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
                std::mem::transmute::<__m256i, [u8; 32]>(_mm256_permutevar8x32_epi32(mixed, order))
            }
        }

        #[inline(always)]
        fn splat_d(self, v: f64) -> [__m256d; 2] {
            unsafe { [_mm256_set1_pd(v); 2] }
        }
        #[inline(always)]
        fn load_d(self, v: &[f64; 8]) -> [__m256d; 2] {
            unsafe { [_mm256_loadu_pd(v.as_ptr()), _mm256_loadu_pd(v.as_ptr().add(4))] }
        }
        #[inline(always)]
        fn store_d(self, v: [__m256d; 2], to: &mut [f64; 8]) {
            unsafe {
                _mm256_storeu_pd(to.as_mut_ptr(), v[0]);
                _mm256_storeu_pd(to.as_mut_ptr().add(4), v[1]);
            }
        }
        #[inline(always)]
        fn add_d(self, a: [__m256d; 2], b: [__m256d; 2]) -> [__m256d; 2] {
            unsafe { [_mm256_add_pd(a[0], b[0]), _mm256_add_pd(a[1], b[1])] }
        }
        #[inline(always)]
        fn sub_d(self, a: [__m256d; 2], b: [__m256d; 2]) -> [__m256d; 2] {
            unsafe { [_mm256_sub_pd(a[0], b[0]), _mm256_sub_pd(a[1], b[1])] }
        }
        #[inline(always)]
        fn mul_d(self, a: [__m256d; 2], b: [__m256d; 2]) -> [__m256d; 2] {
            unsafe { [_mm256_mul_pd(a[0], b[0]), _mm256_mul_pd(a[1], b[1])] }
        }
        #[inline(always)]
        fn clamp_d(self, a: [__m256d; 2], low: [__m256d; 2], high: [__m256d; 2]) -> [__m256d; 2] {
            unsafe {
                [
                    _mm256_min_pd(_mm256_max_pd(a[0], low[0]), high[0]),
                    _mm256_min_pd(_mm256_max_pd(a[1], low[1]), high[1]),
                ]
            }
        }
        #[inline(always)]
        fn to_d(self, a: __m256) -> [__m256d; 2] {
            unsafe {
                [
                    _mm256_cvtps_pd(_mm256_castps256_ps128(a)),
                    _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(a)),
                ]
            }
        }
        #[inline(always)]
        fn to_f(self, a: [__m256d; 2]) -> __m256 {
            unsafe { _mm256_set_m128(_mm256_cvtpd_ps(a[1]), _mm256_cvtpd_ps(a[0])) }
        }
        #[inline(always)]
        fn cells(
            self,
            x: [__m256d; 2],
            y: [__m256d; 2],
            stride: i16,
            base: i32,
        ) -> ([__m256d; 2], [__m256d; 2], [i32; 8]) {
            unsafe {
                let (x0, x1) = (_mm256_cvttpd_epi32(x[0]), _mm256_cvttpd_epi32(x[1]));
                let (y0, y1) = (_mm256_cvttpd_epi32(y[0]), _mm256_cvttpd_epi32(y[1]));
                // pairs of 16-bit numbers (y, x) times (stride, 1)
                let ones = _mm256_set1_epi32(1 << 16 | i32::from(stride));
                let both = _mm256_or_si256(
                    _mm256_set_m128i(y1, y0),
                    _mm256_slli_epi32::<16>(_mm256_set_m128i(x1, x0)),
                );
                let at = _mm256_add_epi32(_mm256_madd_epi16(both, ones), _mm256_set1_epi32(base));
                (
                    [_mm256_cvtepi32_pd(x0), _mm256_cvtepi32_pd(x1)],
                    [_mm256_cvtepi32_pd(y0), _mm256_cvtepi32_pd(y1)],
                    std::mem::transmute::<__m256i, [i32; 8]>(at),
                )
            }
        }
        #[inline(always)]
        unsafe fn pairs(self, values: &[f32], at: &[i32; 8]) -> (__m256, __m256) {
            // two neighbours are read at once, as one number of 64 bits
            let p = |i: usize| values.as_ptr().add(at[i] as usize).cast::<f64>();
            let two = |i: usize, j: usize| _mm_castpd_ps(_mm_loadh_pd(_mm_load_sd(p(i)), p(j)));
            let four = |i: usize| _mm256_set_m128(two(i + 4, i + 5), two(i, i + 1));
            let (a, b) = (four(0), four(2));
            (
                _mm256_shuffle_ps::<0b10_00_10_00>(a, b),
                _mm256_shuffle_ps::<0b11_01_11_01>(a, b),
            )
        }

        #[inline(always)]
        fn load_u(self, v: &[u64; 8]) -> [__m256i; 2] {
            unsafe { std::mem::transmute::<[u64; 8], [__m256i; 2]>(*v) }
        }
        #[inline(always)]
        fn store_u(self, v: [__m256i; 2], to: &mut [u64; 8]) {
            *to = unsafe { std::mem::transmute::<[__m256i; 2], [u64; 8]>(v) };
        }
        #[inline(always)]
        fn xor_u(self, a: [__m256i; 2], b: [__m256i; 2]) -> [__m256i; 2] {
            unsafe { [_mm256_xor_si256(a[0], b[0]), _mm256_xor_si256(a[1], b[1])] }
        }
        #[inline(always)]
        fn step_u(self, s: [__m256i; 2]) -> [__m256i; 2] {
            let step = |s: __m256i| unsafe {
                let s = _mm256_xor_si256(s, _mm256_slli_epi64::<13>(s));
                let s = _mm256_xor_si256(s, _mm256_srli_epi64::<7>(s));
                _mm256_xor_si256(s, _mm256_slli_epi64::<17>(s))
            };
            [step(s[0]), step(s[1])]
        }
        #[inline(always)]
        fn quarters(self, s: [__m256i; 2]) -> __m256 {
            unsafe {
                // each 16-bit part less 32 768 has a sign; four of them take away 131 072, two too much
                let half = _mm256_set1_epi16(i16::MIN);
                let ones = _mm256_set1_epi16(1);
                let two = |s: __m256i| _mm256_madd_epi16(_mm256_xor_si256(s, half), ones);
                let (a, b) = (_mm256_castsi256_ps(two(s[0])), _mm256_castsi256_ps(two(s[1])));
                let sums = _mm256_add_epi32(
                    _mm256_castps_si256(_mm256_shuffle_ps::<0b10_00_10_00>(a, b)),
                    _mm256_castps_si256(_mm256_shuffle_ps::<0b11_01_11_01>(a, b)),
                );
                let sums = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_add_epi32(sums, _mm256_set1_epi32(2)));
                _mm256_cvtepi32_ps(sums)
            }
        }
    }

    #[inline(always)]
    fn both<T: Copy, R>(a: [T; 2], b: [T; 2], f: impl Fn(T, T) -> R) -> [R; 2] {
        [f(a[0], b[0]), f(a[1], b[1])]
    }

    #[inline(always)]
    fn four<T: Copy, R>(a: [T; 4], b: [T; 4], f: impl Fn(T, T) -> R) -> [R; 4] {
        [f(a[0], b[0]), f(a[1], b[1]), f(a[2], b[2]), f(a[3], b[3])]
    }

    // SAFETY of all the blocks in this implementation: every x86-64 processor has SSE2, loads and stores go through
    // references to arrays of the size of the registers, without a demand on alignment
    impl Lanes for Sse2 {
        type F = [__m128; 2];
        type D = [__m128d; 4];
        type U = [__m128i; 4];

        #[inline(always)]
        fn splat(self, v: f32) -> [__m128; 2] {
            unsafe { [_mm_set1_ps(v); 2] }
        }
        #[inline(always)]
        fn load(self, v: &[f32; 8]) -> [__m128; 2] {
            unsafe { [_mm_loadu_ps(v.as_ptr()), _mm_loadu_ps(v.as_ptr().add(4))] }
        }
        #[inline(always)]
        fn store(self, v: [__m128; 2], to: &mut [f32; 8]) {
            unsafe {
                _mm_storeu_ps(to.as_mut_ptr(), v[0]);
                _mm_storeu_ps(to.as_mut_ptr().add(4), v[1]);
            }
        }
        #[inline(always)]
        fn add(self, a: [__m128; 2], b: [__m128; 2]) -> [__m128; 2] {
            both(a, b, |a, b| unsafe { _mm_add_ps(a, b) })
        }
        #[inline(always)]
        fn sub(self, a: [__m128; 2], b: [__m128; 2]) -> [__m128; 2] {
            both(a, b, |a, b| unsafe { _mm_sub_ps(a, b) })
        }
        #[inline(always)]
        fn mul(self, a: [__m128; 2], b: [__m128; 2]) -> [__m128; 2] {
            both(a, b, |a, b| unsafe { _mm_mul_ps(a, b) })
        }
        #[inline(always)]
        fn div(self, a: [__m128; 2], b: [__m128; 2]) -> [__m128; 2] {
            both(a, b, |a, b| unsafe { _mm_div_ps(a, b) })
        }
        #[inline(always)]
        fn min(self, a: [__m128; 2], b: [__m128; 2]) -> [__m128; 2] {
            both(a, b, |a, b| unsafe { _mm_min_ps(a, b) })
        }
        #[inline(always)]
        fn max(self, a: [__m128; 2], b: [__m128; 2]) -> [__m128; 2] {
            both(a, b, |a, b| unsafe { _mm_max_ps(a, b) })
        }
        #[inline(always)]
        fn abs(self, a: [__m128; 2]) -> [__m128; 2] {
            a.map(|a| unsafe { _mm_andnot_ps(_mm_set1_ps(-0.0), a) })
        }
        #[inline(always)]
        fn round(self, a: [__m128; 2]) -> [__m128; 2] {
            a.map(|a| unsafe { _mm_cvtepi32_ps(_mm_cvtps_epi32(a)) })
        }
        #[inline(always)]
        fn above(self, a: [__m128; 2], b: [__m128; 2]) -> u32 {
            let m = both(a, b, |a, b| unsafe { _mm_movemask_ps(_mm_cmpgt_ps(a, b)) as u32 });
            m[0] | m[1] << 4
        }
        #[inline(always)]
        fn transpose(self, a: [[__m128; 2]; 8]) -> [[__m128; 2]; 8] {
            let quarter = |i: usize, j: usize| unsafe {
                let (r0, r1, r2, r3) = (a[i][j], a[i + 1][j], a[i + 2][j], a[i + 3][j]);
                let (t0, t1) = (_mm_unpacklo_ps(r0, r1), _mm_unpackhi_ps(r0, r1));
                let (t2, t3) = (_mm_unpacklo_ps(r2, r3), _mm_unpackhi_ps(r2, r3));
                [
                    _mm_movelh_ps(t0, t2),
                    _mm_movehl_ps(t2, t0),
                    _mm_movelh_ps(t1, t3),
                    _mm_movehl_ps(t3, t1),
                ]
            };
            let (a, b, c, d) = (quarter(0, 0), quarter(4, 0), quarter(0, 1), quarter(4, 1));
            [
                [a[0], b[0]],
                [a[1], b[1]],
                [a[2], b[2]],
                [a[3], b[3]],
                [c[0], d[0]],
                [c[1], d[1]],
                [c[2], d[2]],
                [c[3], d[3]],
            ]
        }

        #[inline(always)]
        fn columns(self, rows: &Bytes8) -> [[__m128; 2]; 8] {
            let c = turn(rows);
            let f = |v: __m128i| unsafe {
                let zero = _mm_setzero_si128();
                let (low, high) = (_mm_unpacklo_epi8(v, zero), _mm_unpackhi_epi8(v, zero));
                let wide = |v: __m128i| {
                    [
                        _mm_cvtepi32_ps(_mm_unpacklo_epi16(v, zero)),
                        _mm_cvtepi32_ps(_mm_unpackhi_epi16(v, zero)),
                    ]
                };
                (wide(low), wide(high))
            };
            let (a, b, c, d) = (f(c[0]), f(c[1]), f(c[2]), f(c[3]));
            [a.0, a.1, b.0, b.1, c.0, c.1, d.0, d.1]
        }
        #[inline(always)]
        fn widen(self, bytes: &[u8; 8]) -> [__m128; 2] {
            unsafe {
                let zero = _mm_setzero_si128();
                let v = _mm_unpacklo_epi8(_mm_loadl_epi64(bytes.as_ptr().cast()), zero);
                [
                    _mm_cvtepi32_ps(_mm_unpacklo_epi16(v, zero)),
                    _mm_cvtepi32_ps(_mm_unpackhi_epi16(v, zero)),
                ]
            }
        }
        #[inline(always)]
        fn floor_rows(self, c: [[__m128; 2]; 8]) -> Bytes8 {
            unsafe {
                // the columns i … i + 3, four rows of each → the four columns of a row side by side
                let quarter = |i: usize, j: usize| {
                    let two = |i: usize| _mm_packs_epi32(_mm_cvttps_epi32(c[i][j]), _mm_cvttps_epi32(c[i + 1][j]));
                    let v = _mm_packus_epi16(two(i), two(i + 2));
                    let v = _mm_unpacklo_epi8(v, _mm_unpackhi_epi64(v, v));
                    _mm_unpacklo_epi8(v, _mm_unpackhi_epi64(v, v))
                };
                let half = |j: usize| {
                    let (left, right) = (quarter(0, j), quarter(4, j));
                    [_mm_unpacklo_epi32(left, right), _mm_unpackhi_epi32(left, right)]
                };
                std::mem::transmute::<[[__m128i; 2]; 2], Bytes8>([half(0), half(1)])
            }
        }
        #[inline(always)]
        fn to_bytes(self, v: [[__m128; 2]; 4]) -> [u8; 32] {
            unsafe {
                let eight = |v: [__m128; 2]| _mm_packs_epi32(_mm_cvtps_epi32(v[0]), _mm_cvtps_epi32(v[1]));
                let bytes = [
                    _mm_packus_epi16(eight(v[0]), eight(v[1])),
                    _mm_packus_epi16(eight(v[2]), eight(v[3])),
                ];
                std::mem::transmute::<[__m128i; 2], [u8; 32]>(bytes)
            }
        }

        #[inline(always)]
        fn splat_d(self, v: f64) -> [__m128d; 4] {
            unsafe { [_mm_set1_pd(v); 4] }
        }
        #[inline(always)]
        fn load_d(self, v: &[f64; 8]) -> [__m128d; 4] {
            unsafe { std::mem::transmute::<[f64; 8], [__m128d; 4]>(*v) }
        }
        #[inline(always)]
        fn store_d(self, v: [__m128d; 4], to: &mut [f64; 8]) {
            *to = unsafe { std::mem::transmute::<[__m128d; 4], [f64; 8]>(v) };
        }
        #[inline(always)]
        fn add_d(self, a: [__m128d; 4], b: [__m128d; 4]) -> [__m128d; 4] {
            four(a, b, |a, b| unsafe { _mm_add_pd(a, b) })
        }
        #[inline(always)]
        fn sub_d(self, a: [__m128d; 4], b: [__m128d; 4]) -> [__m128d; 4] {
            four(a, b, |a, b| unsafe { _mm_sub_pd(a, b) })
        }
        #[inline(always)]
        fn mul_d(self, a: [__m128d; 4], b: [__m128d; 4]) -> [__m128d; 4] {
            four(a, b, |a, b| unsafe { _mm_mul_pd(a, b) })
        }
        #[inline(always)]
        fn clamp_d(self, a: [__m128d; 4], low: [__m128d; 4], high: [__m128d; 4]) -> [__m128d; 4] {
            let a = four(a, low, |a, b| unsafe { _mm_max_pd(a, b) });
            four(a, high, |a, b| unsafe { _mm_min_pd(a, b) })
        }
        #[inline(always)]
        fn to_d(self, a: [__m128; 2]) -> [__m128d; 4] {
            let two = |a: __m128| unsafe { [_mm_cvtps_pd(a), _mm_cvtps_pd(_mm_movehl_ps(a, a))] };
            let (low, high) = (two(a[0]), two(a[1]));
            [low[0], low[1], high[0], high[1]]
        }
        #[inline(always)]
        fn to_f(self, a: [__m128d; 4]) -> [__m128; 2] {
            let two = |a: __m128d, b: __m128d| unsafe { _mm_movelh_ps(_mm_cvtpd_ps(a), _mm_cvtpd_ps(b)) };
            [two(a[0], a[1]), two(a[2], a[3])]
        }
        #[inline(always)]
        fn cells(
            self,
            x: [__m128d; 4],
            y: [__m128d; 4],
            stride: i16,
            base: i32,
        ) -> ([__m128d; 4], [__m128d; 4], [i32; 8]) {
            unsafe {
                let whole = |v: [__m128d; 4]| v.map(|v| _mm_cvttpd_epi32(v));
                let (x, y) = (whole(x), whole(y));
                let ones = _mm_set1_epi32(1 << 16 | i32::from(stride));
                let at = |i: usize| {
                    let (x, y) = (_mm_unpacklo_epi64(x[i], x[i + 1]), _mm_unpacklo_epi64(y[i], y[i + 1]));
                    let at = _mm_madd_epi16(_mm_or_si128(y, _mm_slli_epi32::<16>(x)), ones);
                    _mm_add_epi32(at, _mm_set1_epi32(base))
                };
                let at = std::mem::transmute::<[__m128i; 2], [i32; 8]>([at(0), at(2)]);
                (x.map(|v| _mm_cvtepi32_pd(v)), y.map(|v| _mm_cvtepi32_pd(v)), at)
            }
        }
        #[inline(always)]
        unsafe fn pairs(self, values: &[f32], at: &[i32; 8]) -> ([__m128; 2], [__m128; 2]) {
            let p = |i: usize| values.as_ptr().add(at[i] as usize).cast::<f64>();
            let two = |i: usize| _mm_castpd_ps(_mm_loadh_pd(_mm_load_sd(p(i)), p(i + 1)));
            let (a, b, c, d) = (two(0), two(2), two(4), two(6));
            (
                [
                    _mm_shuffle_ps::<0b10_00_10_00>(a, b),
                    _mm_shuffle_ps::<0b10_00_10_00>(c, d),
                ],
                [
                    _mm_shuffle_ps::<0b11_01_11_01>(a, b),
                    _mm_shuffle_ps::<0b11_01_11_01>(c, d),
                ],
            )
        }

        #[inline(always)]
        fn load_u(self, v: &[u64; 8]) -> [__m128i; 4] {
            unsafe { std::mem::transmute::<[u64; 8], [__m128i; 4]>(*v) }
        }
        #[inline(always)]
        fn store_u(self, v: [__m128i; 4], to: &mut [u64; 8]) {
            *to = unsafe { std::mem::transmute::<[__m128i; 4], [u64; 8]>(v) };
        }
        #[inline(always)]
        fn xor_u(self, a: [__m128i; 4], b: [__m128i; 4]) -> [__m128i; 4] {
            four(a, b, |a, b| unsafe { _mm_xor_si128(a, b) })
        }
        #[inline(always)]
        fn step_u(self, s: [__m128i; 4]) -> [__m128i; 4] {
            s.map(|s| unsafe {
                let s = _mm_xor_si128(s, _mm_slli_epi64::<13>(s));
                let s = _mm_xor_si128(s, _mm_srli_epi64::<7>(s));
                _mm_xor_si128(s, _mm_slli_epi64::<17>(s))
            })
        }
        #[inline(always)]
        fn quarters(self, s: [__m128i; 4]) -> [__m128; 2] {
            unsafe {
                let (half, ones) = (_mm_set1_epi16(i16::MIN), _mm_set1_epi16(1));
                let two = |s: __m128i| _mm_castsi128_ps(_mm_madd_epi16(_mm_xor_si128(s, half), ones));
                let sums = |a: __m128i, b: __m128i| {
                    let (a, b) = (two(a), two(b));
                    let sums = _mm_add_epi32(
                        _mm_castps_si128(_mm_shuffle_ps::<0b10_00_10_00>(a, b)),
                        _mm_castps_si128(_mm_shuffle_ps::<0b11_01_11_01>(a, b)),
                    );
                    _mm_cvtepi32_ps(_mm_add_epi32(sums, _mm_set1_epi32(2)))
                };
                [sums(s[0], s[1]), sums(s[2], s[3])]
            }
        }
    }
}
