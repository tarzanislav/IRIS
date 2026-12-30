//! Lanes without intrinsics: the reference with fused multiply-adds (`FUSED`), and the arithmetic of SSE2 on processors
//! that are neither x86-64 nor ARM64.

use super::Register;

const LANES: usize = 4;

#[derive(Clone, Copy)]
pub(crate) struct Plain<const FUSED: bool>(pub(crate) [f32; LANES]);

impl<const FUSED: bool> Plain<FUSED> {
    #[inline(always)]
    fn with(mut self, other: Self, f: impl Fn(f32, f32) -> f32) -> Self {
        self.0.iter_mut().zip(other.0).for_each(|(a, b)| *a = f(*a, b));
        self
    }
}

impl<const FUSED: bool> Register for Plain<FUSED> {
    const LANES: usize = LANES;

    #[inline(always)]
    unsafe fn splat(v: f32) -> Self {
        Self([v; LANES])
    }
    #[inline(always)]
    unsafe fn load(p: *const f32) -> Self {
        Self(p.cast::<[f32; LANES]>().read())
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut f32) {
        p.cast::<[f32; LANES]>().write(self.0)
    }
    #[inline(always)]
    unsafe fn add(self, other: Self) -> Self {
        self.with(other, |a, b| a + b)
    }
    #[inline(always)]
    unsafe fn sub(self, other: Self) -> Self {
        self.with(other, |a, b| a - b)
    }
    #[inline(always)]
    unsafe fn mul(self, other: Self) -> Self {
        self.with(other, |a, b| a * b)
    }
    #[inline(always)]
    unsafe fn div(self, other: Self) -> Self {
        self.with(other, |a, b| a / b)
    }
    #[inline(always)]
    unsafe fn mul_add(self, b: Self, mut c: Self) -> Self {
        for (i, c) in c.0.iter_mut().enumerate() {
            *c = if FUSED {
                self.0[i].mul_add(b.0[i], *c)
            } else {
                self.0[i] * b.0[i] + *c
            };
        }
        c
    }
    #[inline(always)]
    unsafe fn clamp(self, low: f32, high: f32) -> Self {
        Self(self.0.map(|v| v.clamp(low, high)))
    }
    #[inline(always)]
    unsafe fn round_and_power(self) -> (Self, Self) {
        let n = self.0.map(f32::round_ties_even);
        // of NaN any power is good, the product with NaN stays NaN
        (
            Self(n),
            Self(n.map(|n| f32::from_bits(((n as i32 + 127) << 23) as u32))),
        )
    }
}
