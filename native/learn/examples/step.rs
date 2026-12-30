//! The speed of one learning step of the line reader: steps and lines per second with some threads on one fixed batch.
//!
//! ```text
//! step bench <learning file> <lines> <threads> <seconds>
//! step cer <learning file> <lines to learn> <lines to test> <steps> <rate> <threads>
//! ```
//!
//! The path of the kernels is the best one of the processor; `IRIS_CORE_KERNELS=b` forces the one without FMA (SSE2 on
//! x86-64). `cer` learns from batches of 32 lines in turn at a fixed rate and tells the error rate before and after.

use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use iris_core::kernels::KernelPath;
use iris_learn::clock::thread_seconds;
use iris_learn::files::{load_lines, load_training};
use iris_learn::network::Batch;
use iris_learn::trainer::Trainer;

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let result = match arguments.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["bench", start, lines, threads, seconds] => bench(start, lines, threads, seconds),
        ["cer", start, learn, test, steps, rate, threads] => cer(start, learn, test, steps, rate, threads),
        _ => Err("step bench <learning file> <lines> <threads> <seconds>\n\
                  step cer <learning file> <lines to learn> <lines to test> <steps> <rate> <threads>"
            .into()),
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

fn trainer(start: &str, threads: &str) -> Result<Trainer, String> {
    let training = load_training(Path::new(start)).map_err(|e| format!("{start}: {e}"))?;
    let threads = number(threads, "threads")?;
    Ok(Trainer::new(KernelPath::preferred(), training, threads))
}

fn bench(start: &str, lines: &str, threads: &str, seconds: &str) -> Outcome {
    let mut trainer = trainer(start, threads)?;
    let seconds: f64 = number(seconds, "seconds")?;
    let mut lines = load_lines(Path::new(lines), &trainer.weights.shape).map_err(|e| format!("{lines}: {e}"))?;
    lines.truncate(32);
    let batch = Batch::new(lines);
    for _ in 0..2 {
        trainer.step(&batch, 1e-6);
    }
    #[cfg(feature = "clock")]
    iris_learn::clock::take();
    let (mut best, mut count) = (f64::MAX, 0);
    let mut best_processor = f64::MAX;
    let mut parts = Parts::default();
    let watch = Instant::now();
    while watch.elapsed().as_secs_f64() < seconds || count < 3 {
        let (start, processor) = (Instant::now(), thread_seconds());
        trainer.step(&batch, 1e-6);
        best = best.min(start.elapsed().as_secs_f64());
        best_processor = best_processor.min(thread_seconds() - processor);
        parts.add();
        count += 1;
    }
    parts.print(best);
    let mean = watch.elapsed().as_secs_f64() / count as f64;
    println!(
        "Rust {} vlákna {}: najlepší krok {:.0} ms, priemer {:.0} ms, {:.2} krokov/s, {:.1} riadkov/s (krokov {count}), \
         vlákno volajúceho na procesore {:.0} ms",
        trainer.network().path().name(),
        trainer.threads(),
        best * 1e3,
        mean * 1e3,
        1.0 / best,
        batch.len() as f64 / best,
        best_processor * 1e3
    );
    Ok(())
}

/// The quickest time of every part over the steps (see the feature `clock`); without it nothing.
#[derive(Default)]
struct Parts(Vec<(&'static str, f64)>);

impl Parts {
    #[cfg(feature = "clock")]
    fn add(&mut self) {
        for (name, seconds, _) in iris_learn::clock::take() {
            match self.0.iter_mut().find(|(n, _)| *n == name) {
                Some(part) => part.1 = part.1.min(seconds),
                None => self.0.push((name, seconds)),
            }
        }
    }

    #[cfg(not(feature = "clock"))]
    fn add(&mut self) {}

    fn print(&self, step: f64) {
        for (name, seconds) in &self.0 {
            println!("  {name:<16} {:7.1} ms {:5.1} %", seconds * 1e3, 100.0 * seconds / step);
        }
    }
}

fn cer(start: &str, learn: &str, test: &str, steps: &str, rate: &str, threads: &str) -> Outcome {
    let mut trainer = trainer(start, threads)?;
    let shape = trainer.weights.shape.clone();
    let read = |path: &str| load_lines(Path::new(path), &shape).map_err(|e| format!("{path}: {e}"));
    let (learn, test) = (read(learn)?, read(test)?);
    let (steps, rate): (usize, f64) = (number(steps, "steps")?, number(rate, "rate")?);
    println!("Rust CER before {:.3}", trainer.cer(&test, 32));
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
        "Rust CER after {steps} steps {after:.3} ({:.0} s)",
        watch.elapsed().as_secs_f64()
    );
    Ok(())
}
