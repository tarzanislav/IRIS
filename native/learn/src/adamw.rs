//! Adam with decoupled weight decay, the optimizer of tools/ocr/train.py (the arithmetic of PyTorch's AdamW), and the
//! clipping of the whole gradient before the step. The same operations in the same order as `AdamW.cs`, without fused
//! multiplication on any processor – so a step gives the same bits as in C#.

use iris_core::kernels::KernelPath;
use iris_core::team;

use crate::conv::{dispatch, share, Kernel, Lanes, Shared};
use crate::weights::OcrWeights;

/// Values in one piece of work.
const PIECE: usize = 1 << 14;
/// Squares summed in float before they are added in double (a divisor of [`PIECE`]).
const RUN: usize = 1024;

/// The averages of the gradient of one tensor and of its squares.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Moments {
    pub mean: Vec<f32>,
    pub square: Vec<f32>,
}

/// The optimizer and what it remembers between steps.
#[derive(Debug, Clone, PartialEq)]
pub struct AdamW {
    pub beta1: f32,
    pub beta2: f32,
    pub epsilon: f32,
    pub weight_decay: f32,
    /// Steps done so far (the correction of the averages at the beginning depends on it).
    pub steps: u64,
    /// Of every learned tensor, in the order of [`OcrWeights::learnable`].
    pub moments: Vec<Moments>,
}

impl AdamW {
    /// The settings of tools/ocr/train.py, no steps yet.
    pub fn new(w: &OcrWeights) -> Self {
        let zeros = |values: &&[f32]| Moments {
            mean: vec![0.0; values.len()],
            square: vec![0.0; values.len()],
        };
        Self {
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            weight_decay: 1e-4,
            steps: 0,
            moments: w.values().iter().map(zeros).collect(),
        }
    }

    /// One step of all learned tensors of w along the gradients g at the given rate.
    pub fn step(&mut self, path: KernelPath, w: &mut OcrWeights, g: &OcrWeights, rate: f32) {
        let gradients = g.values().into_iter().map(|g| (g.as_ptr(), std::ptr::null_mut()));
        self.step_along(path, w, gradients, rate, 1.0);
    }

    /// The same step along the gradients g shortened by `scale` (the factor of [`clip_factor`]), and g shortened: in one
    /// pass over the memory, not one to shorten g and another to step – the same bits as [`clip`] and [`AdamW::step`].
    pub fn step_clipped(&mut self, path: KernelPath, w: &mut OcrWeights, g: &mut OcrWeights, rate: f32, scale: f32) {
        // the gradient is written back only when it changes
        let place = |g: &mut [f32]| {
            let p = g.as_mut_ptr();
            (p.cast_const(), if scale < 1.0 { p } else { std::ptr::null_mut() })
        };
        let gradients: Vec<_> = g.values_mut().into_iter().map(place).collect();
        self.step_along(path, w, gradients.into_iter(), rate, scale);
    }

    /// The step along gradients given as places (read, and written when shortened) as long as their tensors.
    fn step_along(
        &mut self,
        path: KernelPath,
        w: &mut OcrWeights,
        gradients: impl Iterator<Item = (*const f32, *mut f32)>,
        rate: f32,
        scale: f32,
    ) {
        self.steps += 1;
        let power = |beta: f32| f64::from(beta).powf(self.steps as f64);
        let rates = Rates {
            beta1: self.beta1,
            beta2: self.beta2,
            decay: 1.0 - rate * self.weight_decay,
            step: (f64::from(rate) / (1.0 - power(self.beta1))) as f32,
            correction: (1.0 - power(self.beta2)).sqrt() as f32,
            epsilon: self.epsilon,
            scale,
        };
        let tensors = w.values_mut().into_iter().zip(gradients).zip(&mut self.moments);
        for ((values, (read, write)), moments) in tensors {
            let count = values.len();
            assert!(moments.mean.len() == count && moments.square.len() == count);
            let places = [values, &mut moments.mean, &mut moments.square].map(Shared::new);
            let gradient = Gradient { read, write };
            share(count.div_ceil(PIECE), 4 * count, |piece| {
                let range = piece * PIECE..count.min((piece + 1) * PIECE);
                // SAFETY: every piece has a range of its own
                let [values, mean, square] = places.map(|p| unsafe { p.part(range.clone()) });
                let gradient = gradient.at(range.start);
                dispatch(
                    path,
                    Update {
                        values,
                        mean,
                        square,
                        gradient,
                        rates: &rates,
                    },
                );
            });
        }
    }
}

/// Where a gradient is read, and written when it is shortened (null when not); as long as its tensor.
#[derive(Clone, Copy)]
struct Gradient {
    read: *const f32,
    write: *mut f32,
}

// SAFETY: the pieces of a step read and write ranges of their own
unsafe impl Sync for Gradient {}

impl Gradient {
    fn at(self, start: usize) -> Self {
        // SAFETY: the start of a piece is inside the tensor
        unsafe {
            Self {
                read: self.read.add(start),
                write: if self.write.is_null() {
                    self.write
                } else {
                    self.write.add(start)
                },
            }
        }
    }
}

struct Rates {
    /// of the gradient: 1 = as it is
    scale: f32,
    beta1: f32,
    beta2: f32,
    decay: f32,
    step: f32,
    correction: f32,
    epsilon: f32,
}

/// The step of a run of values (the gradient as long as the three slices).
struct Update<'a> {
    values: &'a mut [f32],
    mean: &'a mut [f32],
    square: &'a mut [f32],
    gradient: Gradient,
    rates: &'a Rates,
}

impl Kernel for Update<'_> {
    #[inline(always)]
    unsafe fn run<L: Lanes>(self) {
        let r = self.rates;
        let (beta1, beta2) = (L::splat(r.beta1), L::splat(r.beta2));
        let (rest1, rest2) = (L::splat(1.0 - r.beta1), L::splat(1.0 - r.beta2));
        let (decay, step) = (L::splat(r.decay), L::splat(r.step));
        let (correction, epsilon) = (L::splat(r.correction), L::splat(r.epsilon));
        let (values, mean, square) = (
            self.values.as_mut_ptr(),
            self.mean.as_mut_ptr(),
            self.square.as_mut_ptr(),
        );
        let (count, Gradient { read, write }) = (self.values.len(), self.gradient);
        let scale = L::splat(r.scale);
        for i in (0..count).step_by(L::N) {
            let n = L::N.min(count - i);
            let mut g = L::load_first(read.add(i), n);
            // shortened as `clip` shortens it, a product in float
            if !write.is_null() {
                g = L::mul(g, scale);
                L::store_first(write.add(i), g, n);
            }
            let m = L::load_first(mean.add(i), n);
            let m = L::add(L::mul(beta1, m), L::mul(rest1, g));
            let s = L::load_first(square.add(i), n);
            let s = L::add(L::mul(beta2, s), L::mul(L::mul(rest2, g), g));
            L::store_first(mean.add(i), m, n);
            L::store_first(square.add(i), s, n);
            let v = L::mul(L::load_first(values.add(i), n), decay);
            let size = L::add(L::div(L::sqrt(s), correction), epsilon);
            L::store_first(values.add(i), L::sub(v, L::div(L::mul(step, m), size)), n);
        }
    }
}

/// The length of the whole gradient, all its tensors as one vector.
pub fn norm(path: KernelPath, gradients: &OcrWeights) -> f64 {
    let mut sum = 0.0;
    for values in gradients.values() {
        let runs = |values: &[f32]| values.chunks(RUN).map(|run| squares(path, run)).collect::<Vec<_>>();
        let parts = team::each(values.chunks(PIECE), |_, piece| runs(piece));
        sum += parts.iter().flatten().sum::<f64>();
    }
    sum.sqrt()
}

/// What a gradient of this norm is multiplied by to be at most the largest (PyTorch's clip_grad_norm_): 1 when it is not
/// longer.
pub fn clip_factor(norm: f64, largest: f64) -> f32 {
    (largest / (norm + 1e-6)).min(1.0) as f32
}

/// Shortens the gradient to the largest norm when it is longer (PyTorch's clip_grad_norm_); returns its norm before.
pub fn clip(path: KernelPath, gradients: &mut OcrWeights, largest: f64) -> f64 {
    let norm = norm(path, gradients);
    let factor = clip_factor(norm, largest);
    if factor < 1.0 {
        for values in gradients.values_mut() {
            values.iter_mut().for_each(|v| *v *= factor);
        }
    }
    norm
}

/// Sets every gradient to zero, the pieces shared by the team.
pub fn clear(gradients: &mut OcrWeights) {
    for values in gradients.values_mut() {
        let count = values.len();
        let place = Shared::new(values);
        share(count.div_ceil(PIECE), count, |piece| {
            // SAFETY: every piece has a range of its own
            unsafe { place.part(piece * PIECE..count.min((piece + 1) * PIECE)) }.fill(0.0);
        });
    }
}

/// Σ v² of a short run: eight sums in float, put together as .NET does it, the rest in double.
fn squares(path: KernelPath, values: &[f32]) -> f64 {
    let (eights, rest) = values.as_chunks::<8>();
    let mut sums = [0f32; 8];
    dispatch(
        path,
        Squares {
            eights,
            sums: &mut sums,
        },
    );
    let [a, b, c, d, e, f, g, h] = sums;
    let sum = f64::from(((a + b) + (c + d)) + ((e + f) + (g + h)));
    rest.iter().fold(sum, |sum, &v| sum + f64::from(v) * f64::from(v))
}

struct Squares<'a> {
    eights: &'a [[f32; 8]],
    sums: &'a mut [f32; 8],
}

impl Kernel for Squares<'_> {
    #[inline(always)]
    unsafe fn run<L: Lanes>(self) {
        // two registers of four lanes or one of eight
        let half = 8 - L::N;
        let mut sums = [L::zero(); 2];
        for v in self.eights {
            let low = L::load(v.as_ptr());
            sums[0] = L::add(sums[0], L::mul(low, low));
            if half > 0 {
                let high = L::load(v.as_ptr().add(half));
                sums[1] = L::add(sums[1], L::mul(high, high));
            }
        }
        L::store(self.sums.as_mut_ptr(), sums[0]);
        if half > 0 {
            L::store(self.sums.as_mut_ptr().add(half), sums[1]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::{OcrBlock, OcrShape};

    #[test]
    fn the_step_in_one_pass_is_the_step_in_two() {
        let block = |channels| OcrBlock { channels, pool: (2, 2) };
        let shape = OcrShape::new(16, vec![block(8), block(16)], 24, 16, 2, "abcdefgh");
        let w = OcrWeights::random(&shape, 1);
        for path in KernelPath::available() {
            for largest in [1e-3, 1e6] {
                let mut g = OcrWeights::random(&shape, 2);
                let (mut w1, mut a1) = (w.clone(), AdamW::new(&w));
                let (mut w2, mut a2, mut g2) = (w.clone(), AdamW::new(&w), g.clone());
                for _ in 0..2 {
                    let norm = clip(path, &mut g, largest);
                    a1.step(path, &mut w1, &g, 1e-3);
                    let scale = clip_factor(norm, largest);
                    assert_eq!(norm, super::norm(path, &g2));
                    a2.step_clipped(path, &mut w2, &mut g2, 1e-3, scale);
                    assert!(w1 == w2 && a1 == a2 && g == g2, "{path:?} {largest}");
                }
                team::with_team(3, || clear(&mut g2));
                assert!(g2.values().iter().all(|v| v.iter().all(|&v| v.to_bits() == 0)));
            }
        }
    }
}
