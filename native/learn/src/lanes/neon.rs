//! Registers of ARM64: four lanes with FMA, 32 registers.

use std::arch::aarch64::*;

use super::Register;

#[derive(Clone, Copy)]
pub(crate) struct Neon(pub(crate) float32x4_t);

impl Register for Neon {
    const LANES: usize = 4;
    const COUNT: usize = 32;
    const FUSED: bool = true;

    #[inline(always)]
    unsafe fn splat(v: f32) -> Self {
        Self(vdupq_n_f32(v))
    }
    #[inline(always)]
    unsafe fn load(p: *const f32) -> Self {
        Self(vld1q_f32(p))
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut f32) {
        vst1q_f32(p, self.0)
    }
    #[inline(always)]
    unsafe fn add(self, other: Self) -> Self {
        Self(vaddq_f32(self.0, other.0))
    }
    #[inline(always)]
    unsafe fn sub(self, other: Self) -> Self {
        Self(vsubq_f32(self.0, other.0))
    }
    #[inline(always)]
    unsafe fn mul(self, other: Self) -> Self {
        Self(vmulq_f32(self.0, other.0))
    }
    #[inline(always)]
    unsafe fn div(self, other: Self) -> Self {
        Self(vdivq_f32(self.0, other.0))
    }
    #[inline(always)]
    unsafe fn mul_add(self, b: Self, c: Self) -> Self {
        Self(vfmaq_f32(c.0, self.0, b.0))
    }
    #[inline(always)]
    unsafe fn clamp(self, low: f32, high: f32) -> Self {
        Self(vminq_f32(vmaxq_f32(self.0, vdupq_n_f32(low)), vdupq_n_f32(high)))
    }
    #[inline(always)]
    unsafe fn round_and_power(self) -> (Self, Self) {
        let n = vcvtnq_s32_f32(self.0);
        let power = vshlq_n_s32::<23>(vaddq_s32(n, vdupq_n_s32(127)));
        (Self(vcvtq_f32_s32(n)), Self(vreinterpretq_f32_s32(power)))
    }
}
