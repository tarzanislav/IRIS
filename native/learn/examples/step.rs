//! The speed of one learning step of the line reader: steps and lines per second with some threads on one fixed batch.
//!
//! ```text
//! step bench <learning file> <lines> <threads> <seconds> [float|fixed16]
//! step cer <learning file> <lines to learn> <lines to test> <steps> <rate> <threads> [float|fixed16]
//! step compare <learning file> <lines> <steps> <rate>
//! ```
//!
//! The path of the kernels is the best one of the processor; `IRIS_CORE_KERNELS=b` forces the one without FMA (SSE2 on
//! x86-64). The products of the LSTM and output layers go in floats unless fixed16 is asked for. `cer` learns from batches
//! of 32 lines in turn at a fixed rate and tells the error rate before and after. `compare` learns in floats from batches
//! in turn and computes at every step also the gradient in fixed16 at the same weights: their cosine for each tensor.

use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use iris_core::kernels::KernelPath;
use iris_learn::files::{load_lines, load_training};
use iris_learn::gemm::Precision;
use iris_learn::network::Batch;
use iris_learn::trainer::Trainer;

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let mut arguments: Vec<&str> = arguments.iter().map(String::as_str).collect();
    let precision = match arguments.last() {
        Some(&"fixed16") => Some(Precision::Fixed16),
        Some(&"float") => Some(Precision::Float),
        _ => None,
    };
    if precision.is_some() {
        arguments.pop();
    }
    let precision = precision.unwrap_or_default();
    let result = match arguments[..] {
        ["bench", start, lines, threads, seconds] => bench(precision, start, lines, threads, seconds),
        ["cer", start, learn, test, steps, rate, threads] => cer(precision, start, learn, test, steps, rate, threads),
        ["compare", start, lines, steps, rate] => compare(start, lines, steps, rate),
        _ => Err(
            "step bench <learning file> <lines> <threads> <seconds> [float|fixed16]\n\
                  step cer <learning file> <lines to learn> <lines to test> <steps> <rate> <threads> [float|fixed16]\n\
                  step compare <learning file> <lines> <steps> <rate>"
                .into(),
        ),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}

type Outcome = Result<(), String>;

fn number<T: std::str::FromStr>(text: &str, what: &str) -> Result<T, String> {
    text.parse().map_err(|_| format!("{what}: not a number: {text}"))
}

fn trainer(precision: Precision, start: &str, threads: &str) -> Result<Trainer, String> {
    let training = load_training(Path::new(start)).map_err(|e| format!("{start}: {e}"))?;
    let threads = number(threads, "threads")?;
    Ok(Trainer::new_in(precision, KernelPath::preferred(), training, threads))
}

fn bench(precision: Precision, start: &str, lines: &str, threads: &str, seconds: &str) -> Outcome {
    let mut trainer = trainer(precision, start, threads)?;
    let seconds: f64 = number(seconds, "seconds")?;
    let mut lines = load_lines(Path::new(lines), &trainer.weights.shape).map_err(|e| format!("{lines}: {e}"))?;
    lines.truncate(32);
    let batch = Batch::new(lines);
    for _ in 0..2 {
        trainer.step(&batch, 1e-6);
    }
    let (mut best, mut count) = (f64::MAX, 0);
    let watch = Instant::now();
    while watch.elapsed().as_secs_f64() < seconds || count < 3 {
        let start = Instant::now();
        trainer.step(&batch, 1e-6);
        best = best.min(start.elapsed().as_secs_f64());
        count += 1;
    }
    let mean = watch.elapsed().as_secs_f64() / count as f64;
    println!(
        "Rust {} {:?} vlákna {}: najlepší krok {:.0} ms, priemer {:.0} ms, {:.2} krokov/s, {:.1} riadkov/s (krokov {count})",
        trainer.network().path().name(),
        trainer.network().precision(),
        trainer.threads(),
        best * 1e3,
        mean * 1e3,
        1.0 / best,
        batch.len() as f64 / best
    );
    Ok(())
}

fn cer(precision: Precision, start: &str, learn: &str, test: &str, steps: &str, rate: &str, threads: &str) -> Outcome {
    let mut trainer = trainer(precision, start, threads)?;
    let shape = trainer.weights.shape.clone();
    let read = |path: &str| load_lines(Path::new(path), &shape).map_err(|e| format!("{path}: {e}"));
    let (learn, test) = (read(learn)?, read(test)?);
    let (steps, rate): (usize, f64) = (number(steps, "steps")?, number(rate, "rate")?);
    println!("Rust {precision:?} CER before {:.3}", trainer.cer(&test, 32));
    let batches = learn.len() / 32;
    let watch = Instant::now();
    let mut losses = 0.0;
    for step in 0..steps {
        let first = step % batches * 32;
        let batch = Batch::new(learn[first..first + 32].to_vec());
        losses += trainer.step(&batch, rate).loss;
        if (step + 1) % 20 == 0 {
            println!("  step {}: loss {:.4}", step + 1, losses / 20.0);
            losses = 0.0;
        }
    }
    let after = trainer.cer(&test, 32);
    println!(
        "Rust {precision:?} CER after {steps} steps {after:.3} ({:.0} s)",
        watch.elapsed().as_secs_f64()
    );
    Ok(())
}

fn compare(start: &str, lines: &str, steps: &str, rate: &str) -> Outcome {
    let mut float = trainer(Precision::Float, start, "2")?;
    let mut fixed = trainer(Precision::Fixed16, start, "2")?;
    let lines = load_lines(Path::new(lines), &float.weights.shape).map_err(|e| format!("{lines}: {e}"))?;
    let (steps, rate): (usize, f64) = (number(steps, "steps")?, number(rate, "rate")?);
    let names: Vec<String> = float.weights.learnable().into_iter().map(|t| t.name).collect();
    let mut least = vec![f64::MAX; names.len()];
    for step in 0..steps {
        let first = step * 32 % (lines.len() / 32 * 32);
        let batch = Batch::new(lines[first..first + 32].to_vec());
        // the same weights and statistics: fixed16 computes its gradient where floats stand, and goes no further
        fixed.weights.clone_from(&float.weights);
        let (a, b) = (float.step(&batch, rate), fixed.step(&batch, rate));
        let cosines: Vec<f64> = float
            .gradients()
            .values()
            .iter()
            .zip(fixed.gradients().values())
            .map(|(a, b)| cosine(a, b))
            .collect();
        let (worst, at) = cosines
            .iter()
            .enumerate()
            .fold((f64::MAX, 0), |(m, at), (i, &c)| if c < m { (c, i) } else { (m, at) });
        least.iter_mut().zip(&cosines).for_each(|(l, &c)| *l = l.min(c));
        println!(
            "step {}: loss {:.5} / {:.5}, norm {:.4} / {:.4}, least cosine {worst:.7} ({})",
            step + 1,
            a.loss,
            b.loss,
            a.norm,
            b.norm,
            names[at]
        );
    }
    for (name, least) in names.iter().zip(&least) {
        println!("  {name}: {least:.7}");
    }
    Ok(())
}

/// The cosine of the angle between two vectors, in f64.
fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (&a, &b) in a.iter().zip(b) {
        let (a, b) = (f64::from(a), f64::from(b));
        (ab, aa, bb) = (ab + a * b, aa + a * a, bb + b * b);
    }
    ab / (aa * bb).sqrt().max(f64::MIN_POSITIVE)
}
