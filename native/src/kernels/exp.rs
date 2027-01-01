//! e^x for log-softmax exactly as `Vector256.Exp(Vector256<float>)` of .NET 10, which the C# code uses (`Kernels.SumExp`):
//! computes in double, rounds the result to float.
//!
//! A rewrite of `VectorMath.ExpSingle` of .NET (dotnet/runtime, branch release/10.0,
//! `src/libraries/System.Private.CoreLib/src/System/Runtime/Intrinsics/VectorMath.cs`),
//! © .NET Foundation and Contributors, MIT licence. That one follows `vrs4_expf` of amd/aocl-libm-ose,
//! © 2019-2022 Advanced Micro Devices, Inc. All rights reserved., BSD-3-Clause licence.
//! The full texts of both licences are in `native/NOTICE.txt`.
//!
//! How: e^x = 2^z, z = x / ln 2 = n + r (|r| ≤ ½), 2^r by a polynomial of degree 5, 2^n straight into the exponent. .NET
//! fuses the multiplications and additions of the polynomial (`MultiplyAddEstimate`) where the processor has FMA –
//! arithmetic A (AVX2 + FMA) fuses them, arithmetic B (no FMA) does not. Every lane of a vector is computed on its own, so
//! the scalar function gives by elements the same as the vector of .NET.

const V_ARG_MAX: u32 = 0x42AE_0000;
const V_EXPF_MIN: f32 = -103.972_08;
const V_EXPF_MAX: f32 = 88.722_84;
const V_EXPF_HUGE: f64 = 6_755_399_441_055_744.0;
// 1/ln 2 (= LOG2_E) exactly as it is written in .NET
#[allow(clippy::approx_constant)]
const V_TBL_LN2: f64 = 1.442_695_040_888_963_4;
const C1: f64 = 1.000_000_075_489_570_4;
const C2: f64 = 0.693_147_225_408_758_5;
const C3: f64 = 0.240_221_073_743_221_9;
const C4: f64 = 0.055_502_972_977_025_39;
const C5: f64 = 0.009_676_036_358_193_323;
const C6: f64 = 0.001_341_000_536_524_434;

/// e^x as .NET on a processor with FMA (arithmetic A). On x86-64 without FMA enabled `mul_add` goes through software – the
/// same result, only slower; the fast paths call this function from functions with FMA.
#[inline(always)]
pub(crate) fn exp_a(x: f32) -> f32 {
    let (n, r) = reduce(x);
    let r2 = r * r;
    let r4 = r2 * r2;
    let poly = r4.mul_add(C6.mul_add(r, C5), r2.mul_add(C4.mul_add(r, C3), C2.mul_add(r, C1)));
    bounds(x, scale_by_power(poly, n))
}

/// e^x as .NET without FMA (arithmetic B): multiplication and addition rounded separately.
#[inline(always)]
pub(crate) fn exp_b(x: f32) -> f32 {
    let (n, r) = reduce(x);
    let r2 = r * r;
    let r4 = r2 * r2;
    let poly = r4 * (C6 * r + C5) + (r2 * (C4 * r + C3) + (C2 * r + C1));
    bounds(x, scale_by_power(poly, n))
}

/// z = x / ln 2, n = the whole part (in the bits of z + 1.5·2^52), r = z − n.
#[inline(always)]
fn reduce(x: f32) -> (u64, f64) {
    let z = f64::from(x) * V_TBL_LN2;
    let dn = z + V_EXPF_HUGE;
    let n = dn.to_bits();
    let r = z - (dn - V_EXPF_HUGE);
    (n, r)
}

/// 2^n · poly: n added straight to the exponent of the double, then rounded to float.
#[inline(always)]
fn scale_by_power(poly: f64, n: u64) -> f32 {
    f64::from_bits(poly.to_bits().wrapping_add(n << 52)) as f32
}

/// Outside −103 < x < 88: infinity above the upper bound, zero below the lower one (NaN stays NaN).
#[inline(always)]
fn bounds(x: f32, mut v: f32) -> f32 {
    if x.abs().to_bits() > V_ARG_MAX {
        if x > V_EXPF_MAX {
            v = f32::INFINITY;
        }
        if x < V_EXPF_MIN {
            v = 0.0;
        }
    }
    v
}

/// [`exp_a`] of four lanes at once (AVX2 + FMA): the same operations lane by lane, so the same bits as the scalar function.
///
/// # Safety
/// The processor has AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) unsafe fn exp_a4(x: std::arch::x86_64::__m128) -> std::arch::x86_64::__m128 {
    use std::arch::x86_64::*;
    let c = _mm256_set1_pd;
    let z = _mm256_mul_pd(_mm256_cvtps_pd(x), c(V_TBL_LN2));
    let dn = _mm256_add_pd(z, c(V_EXPF_HUGE));
    let r = _mm256_sub_pd(z, _mm256_sub_pd(dn, c(V_EXPF_HUGE)));
    let r2 = _mm256_mul_pd(r, r);
    let r4 = _mm256_mul_pd(r2, r2);
    let low = _mm256_fmadd_pd(r2, _mm256_fmadd_pd(c(C4), r, c(C3)), _mm256_fmadd_pd(c(C2), r, c(C1)));
    let poly = _mm256_fmadd_pd(r4, _mm256_fmadd_pd(c(C6), r, c(C5)), low);
    let power = _mm256_slli_epi64::<52>(_mm256_castpd_si256(dn));
    let v = _mm256_cvtpd_ps(_mm256_castsi256_pd(_mm256_add_epi64(_mm256_castpd_si256(poly), power)));
    // the bounds: comparisons with NaN are false, as in `bounds`
    let v = _mm_blendv_ps(
        v,
        _mm_set1_ps(f32::INFINITY),
        _mm_cmp_ps::<_CMP_GT_OQ>(x, _mm_set1_ps(V_EXPF_MAX)),
    );
    _mm_blendv_ps(
        v,
        _mm_setzero_ps(),
        _mm_cmp_ps::<_CMP_LT_OQ>(x, _mm_set1_ps(V_EXPF_MIN)),
    )
}
