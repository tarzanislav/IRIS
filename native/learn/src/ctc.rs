//! Connectionist temporal classification: how likely the frames of a line spell its text, over every way to place the
//! characters (with blanks between and repeats), by the forward (α) and backward (β) sums, as `Ctc.cs`. They are kept as
//! probabilities in double, scaled to a sum of one at every frame (the scales multiply to the probability of the line), so
//! the sums need no logarithms and no exponentials.

use iris_core::kernels::KernelPath;

use crate::lanes::{kernel, Register, Unit};

/// Class of the blank.
pub const BLANK: usize = 0;

/// Below this the vector e^x is held at its smallest value and the double one is used.
const TINY: f32 = -80.0;

/// −log p(labels | logits) of one line, `logits` `[frames, classes]`; `gradient` gets the gradient of `scale` · loss by the
/// logits: softmax − posterior, what the model gives minus how much each frame belongs to each character over all
/// placements. A line that is impossible (too few frames) gives 0 and no gradient – `zero_infinity` of PyTorch.
pub fn loss(
    path: KernelPath,
    logits: &[f32],
    classes: usize,
    labels: &[usize],
    gradient: &mut [f32],
    scale: f32,
) -> f64 {
    assert!(gradient.len() == logits.len() && logits.len().is_multiple_of(classes));
    assert!(
        labels.iter().all(|&c| c != BLANK && c < classes),
        "a label is a class and no blank"
    );
    let frames = logits.len() / classes;
    if frames == 0 {
        return 0.0;
    }
    let text = Text::new(labels);
    let states = text.class.len();

    // the softmax of every frame, scaled, into the gradient; the probabilities of the classes of the text in double
    let unit = Unit::new(path);
    let kinds = text.kinds.len();
    let mut emission = vec![0f64; frames * kinds];
    for ((row, target), emission) in logits
        .chunks_exact(classes)
        .zip(gradient.chunks_exact_mut(classes))
        .zip(emission.chunks_exact_mut(kinds))
    {
        let max = row.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
        // SAFETY: the unit is one of this processor, both rows have the same length
        unsafe { exponentials(unit, row.len(), row.as_ptr(), max, target.as_mut_ptr()) };
        let inverse = 1.0 / sum(target);
        for (e, &class) in emission.iter_mut().zip(&text.kinds) {
            let x = row[class] - max;
            *e = inverse
                * if x > TINY {
                    f64::from(target[class])
                } else {
                    f64::from(x).exp()
                };
        }
        let factor = (f64::from(scale) * inverse) as f32;
        target.iter_mut().for_each(|v| *v *= factor);
    }

    // α, scaled at every frame: log p = Σ log of the scales + log of the end
    let mut alpha = vec![0f64; frames * states];
    let mut log_p = 0.0;
    for t in 0..frames {
        let (before, now) = alpha[..(t + 1) * states].split_at_mut(t * states);
        let emission = &emission[t * kinds..][..kinds];
        if t == 0 {
            now.iter_mut().take(2).for_each(|a| *a = 1.0);
        } else {
            text.advance(&before[(t - 1) * states..], now);
        }
        now.iter_mut()
            .zip(&text.kind)
            .for_each(|(a, &kind)| *a *= emission[kind]);
        log_p += normalize(now);
    }
    log_p += alpha[(frames * states).saturating_sub(2.min(states))..]
        .iter()
        .sum::<f64>()
        .ln();
    if !log_p.is_finite() {
        gradient.fill(0.0);
        return 0.0;
    }

    // β the same way back (its scales are not needed). Without the probability of the frame itself it makes with α the
    // posterior of the states of the frame, up to a factor
    let mut after = vec![0f64; states];
    let mut now = vec![0f64; states];
    for t in (0..frames).rev() {
        if t == frames - 1 {
            now.iter_mut().rev().take(2).for_each(|b| *b = 1.0);
        } else {
            text.retreat(&after, &mut now);
        }
        let alpha = &alpha[t * states..][..states];
        let total: f64 = alpha.iter().zip(&now).map(|(a, b)| a * b).sum();
        if total > 0.0 {
            let factor = f64::from(scale) / total;
            let row = &mut gradient[t * classes..][..classes];
            for ((a, b), &class) in alpha.iter().zip(&now).zip(&text.class) {
                row[class] -= (factor * a * b) as f32;
            }
        }
        let emission = &emission[t * kinds..][..kinds];
        now.iter_mut()
            .zip(&text.kind)
            .for_each(|(b, &kind)| *b *= emission[kind]);
        normalize(&mut now);
        std::mem::swap(&mut now, &mut after);
    }
    -log_p
}

/// The states of a text: blank, c₁, blank, c₂, …, blank.
struct Text {
    /// class of each state
    class: Vec<usize>,
    /// the different classes, and which of them each state has
    kinds: Vec<usize>,
    kind: Vec<usize>,
    /// 1 where a state can follow the one two before (a character after another one, without a blank), else 0
    skip: Vec<f64>,
}

impl Text {
    fn new(labels: &[usize]) -> Self {
        let mut class = vec![BLANK];
        class.extend(labels.iter().flat_map(|&c| [c, BLANK]));
        let mut kinds = class.clone();
        kinds.sort_unstable();
        kinds.dedup();
        let kind = class
            .iter()
            .map(|c| kinds.binary_search(c).expect("every class is there"));
        let kind = kind.collect();
        let skip = (0..class.len()).map(|s| f64::from(s >= 2 && class[s] != BLANK && class[s] != class[s - 2]));
        let skip = skip.collect();
        Self {
            class,
            kinds,
            kind,
            skip,
        }
    }

    /// `now[s] = before[s] + before[s − 1]`, and `+ before[s − 2]` where it may be skipped.
    fn advance(&self, before: &[f64], now: &mut [f64]) {
        now[0] = before[0];
        if let [first, second, ..] = *before {
            now[1] = second + first;
        }
        for ((now, b), skip) in now
            .iter_mut()
            .skip(2)
            .zip(before.windows(3))
            .zip(&self.skip[2.min(self.skip.len())..])
        {
            *now = b[2] + b[1] + skip * b[0];
        }
    }

    /// `now[s] = after[s] + after[s + 1]`, and `+ after[s + 2]` where it may be skipped to.
    fn retreat(&self, after: &[f64], now: &mut [f64]) {
        let last = after.len() - 1;
        now[last] = after[last];
        if last > 0 {
            now[last - 1] = after[last - 1] + after[last];
        }
        for ((now, a), skip) in now
            .iter_mut()
            .zip(after.windows(3))
            .zip(&self.skip[2.min(self.skip.len())..])
        {
            *now = a[0] + a[1] + skip * a[2];
        }
    }
}

/// Divides the values by their sum and returns its logarithm (−∞ when all are zero).
fn normalize(values: &mut [f64]) -> f64 {
    let sum: f64 = values.iter().sum();
    if sum > 0.0 {
        let inverse = 1.0 / sum;
        values.iter_mut().for_each(|v| *v *= inverse);
    }
    sum.ln()
}

/// The sum in double, eight values in float first.
fn sum(values: &[f32]) -> f64 {
    let (eights, rest) = values.as_chunks::<8>();
    let eights = eights
        .iter()
        .map(|e| f64::from((e[0] + e[4]) + (e[1] + e[5]) + ((e[2] + e[6]) + (e[3] + e[7]))));
    eights.sum::<f64>() + rest.iter().map(|&v| f64::from(v)).sum::<f64>()
}

kernel! {
    /// target = e^(row − max).
    ///
    /// # Safety
    /// The unit is one of this processor, `row` and `target` have `length` values.
    exponentials = exponentials_on(length: usize, row: *const f32, max: f32, target: *mut f32)
}

#[inline(always)]
unsafe fn exponentials_on<R: Register>(length: usize, row: *const f32, max: f32, target: *mut f32) {
    let max = R::splat(max);
    for k in (0..length).step_by(R::LANES) {
        let count = length - k;
        R::load_part(row.add(k), count)
            .sub(max)
            .exp()
            .store_part(target.add(k), count);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{difference, golden, same_bits, Numbers};

    /// −log p by adding up every path of the frames that spells the text.
    fn exact(logits: &[f64], classes: usize, labels: &[usize]) -> f64 {
        let frames = logits.len() / classes;
        let mut p = 0.0;
        for path in 0..classes.pow(frames as u32) {
            let at = |t: usize| path / classes.pow(t as u32) % classes;
            let spelled = (0..frames).filter(|&t| at(t) != BLANK && (t == 0 || at(t) != at(t - 1)));
            if spelled.map(at).eq(labels.iter().copied()) {
                p += (0..frames).map(|t| logits[t * classes + at(t)]).sum::<f64>().exp();
            }
        }
        let normalizer = logits
            .chunks(classes)
            .map(|row| row.iter().map(|v| v.exp()).sum::<f64>().ln());
        normalizer.sum::<f64>() - p.ln()
    }

    #[test]
    fn loss_and_gradient_are_exact() {
        let classes = 4;
        for (frames, labels) in [
            (5, vec![1, 2]),
            (6, vec![1, 1, 3]),
            (4, vec![]),
            (1, vec![2]),
            (3, vec![3, 1, 3]),
        ] {
            let logits = Numbers(9).take(frames * classes);
            let wide: Vec<f64> = logits.iter().map(|&v| f64::from(v)).collect();
            let expected = exact(&wide, classes, &labels);
            for path in KernelPath::available() {
                let mut gradient = vec![0f32; logits.len()];
                let got = loss(path, &logits, classes, &labels, &mut gradient, 0.5);
                assert!(
                    (got - expected).abs() < 1e-6,
                    "{} {labels:?}: {got} {expected}",
                    path.name()
                );
                for (i, &g) in gradient.iter().enumerate() {
                    let moved = |by: f64| {
                        let mut logits = wide.clone();
                        logits[i] += by;
                        exact(&logits, classes, &labels)
                    };
                    let slope = 0.5 * (moved(1e-5) - moved(-1e-5)) / 2e-5;
                    assert!((f64::from(g) - slope).abs() < 1e-6, "{} {labels:?} [{i}]", path.name());
                }
            }
        }
    }

    #[test]
    fn impossible_and_unlikely_lines() {
        let path = KernelPath::preferred();
        let mut gradient = vec![1f32; 6];
        assert_eq!(loss(path, &[0.0; 6], 3, &[1, 1], &mut gradient, 1.0), 0.0);
        assert_eq!(gradient, [0.0; 6]);
        assert_eq!(loss(path, &[], 3, &[1], &mut [], 1.0), 0.0);
        // a probability no float can hold still teaches
        let mut gradient = [0f32; 3];
        let sure = loss(path, &[0.0, -200.0, -300.0], 3, &[1], &mut gradient, 1.0);
        assert!(
            (sure - 200.0).abs() < 1e-6 && gradient == [1.0, -1.0, gradient[2]],
            "{sure} {gradient:?}"
        );
    }

    /// The same as the C# loss (see testdata/README.md).
    #[test]
    fn as_in_csharp() {
        let mut data = golden("ctc.bin");
        let classes = data.next()[0] as usize;
        let mut lines = 0;
        while !data.is_empty() {
            let (labels, logits) = (data.next(), data.next());
            let labels: Vec<usize> = labels.iter().map(|&v| v as usize).collect();
            let (expected, gradient) = (f64::from(data.next()[0]), data.next());
            let results = KernelPath::available().into_iter().map(|path| {
                let mut got = vec![0f32; logits.len()];
                let loss = loss(path, &logits, classes, &labels, &mut got, 0.25);
                assert!(
                    (loss - expected).abs() <= 1e-6 * expected,
                    "{}: {loss} {expected}",
                    path.name()
                );
                assert!(difference(&got, &gradient) < 1e-5, "{}", path.name());
                got
            });
            let results: Vec<Vec<f32>> = results.collect();
            if KernelPath::vector_a().is_some() {
                assert!(
                    same_bits(&results[..1], &results[1..2]),
                    "the vector path and the reference"
                );
            }
            lines += 1;
        }
        assert_eq!(lines, 4);
    }
}
