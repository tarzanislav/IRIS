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
        self.steps += 1;
        let power = |beta: f32| f64::from(beta).powf(self.steps as f64);
        let rates = Rates {
            beta1: self.beta1,
            beta2: self.beta2,
            decay: 1.0 - rate * self.weight_decay,
            step: (f64::from(rate) / (1.0 - power(self.beta1))) as f32,
            correction: (1.0 - power(self.beta2)).sqrt() as f32,
            epsilon: self.epsilon,
        };
        for ((values, gradient), moments) in w.values_mut().into_iter().zip(g.values()).zip(&mut self.moments) {
            let count = values.len();
            assert!(gradient.len() == count && moments.mean.len() == count && moments.square.len() == count);
            let places = [values, &mut moments.mean, &mut moments.square].map(Shared::new);
            share(count.div_ceil(PIECE), 4 * count, |piece| {
                let range = piece * PIECE..count.min((piece + 1) * PIECE);
                let gradient = &gradient[range.clone()];
                // SAFETY: every piece has a range of its own
                let [values, mean, square] = places.map(|p| unsafe { p.part(range.clone()) });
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

struct Rates {
    beta1: f32,
    beta2: f32,
    decay: f32,
    step: f32,
    correction: f32,
    epsilon: f32,
}

/// The step of a run of values (all four slices equally long).
struct Update<'a> {
    values: &'a mut [f32],
    mean: &'a mut [f32],
    square: &'a mut [f32],
    gradient: &'a [f32],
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
        for i in (0..self.gradient.len()).step_by(L::N) {
            let n = L::N.min(self.gradient.len() - i);
            let g = L::load_first(self.gradient.as_ptr().add(i), n);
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

/// Shortens the gradient to the largest norm when it is longer (PyTorch's clip_grad_norm_); returns its norm before.
pub fn clip(path: KernelPath, gradients: &mut OcrWeights, largest: f64) -> f64 {
    let norm = norm(path, gradients);
    let factor = (largest / (norm + 1e-6)).min(1.0) as f32;
    if factor < 1.0 {
        for values in gradients.values_mut() {
            values.iter_mut().for_each(|v| *v *= factor);
        }
    }
    norm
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
