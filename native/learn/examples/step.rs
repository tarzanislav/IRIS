//! The speed of one learning step of the line reader: steps and lines per second with some threads on one fixed batch.
//!
//! ```text
//! step bench <learning file> <lines> <threads> <seconds> [float|fixed16|auto]
//! step cer <learning file> <lines to learn> <lines to test> <steps> <rate> <threads> [float|fixed16|auto]
//! step compare <learning file> <lines> <steps> <rate>
//! step drawn <learning file> <fonts folder> <threads> <seconds> <inline|ahead> <rounds> [float|fixed16|auto]
//! step scale <learning file> <lines> <most threads> <seconds> [float|fixed16|auto]
//! ```
//!
//! `scale` tells the best step with 1, 2, … threads and how many times faster it is than with one: where it stops growing,
//! the memory (or the cores) are used up.
//!
//! `drawn` learns in rounds of a classroom computer from batches of 32 lines drawn in the fonts of the folder, either each
//! line when the step needs it or ahead on a thread of their own, and tells the best mean time of a whole step of a round
//! (drawing included).
//!
//! The path of the kernels is the best one of the processor; `IRIS_CORE_KERNELS=b` forces the one without FMA (SSE2 on
//! x86-64). The products of the convolutions, the LSTM and output layers go in floats unless fixed16 is asked for, or `auto`: the faster one on
//! this processor (`Precision::for_processor`). `cer` learns from batches
//! of 32 lines in turn at a fixed rate and tells the error rate before and after (`STEP_SHIFT=n` begins at the batch n). `compare` learns in floats from batches
//! in turn and computes at every step also the gradient in fixed16 at the same weights: their cosine for each tensor.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use iris_core::kernels::KernelPath;
use iris_core::team;
use iris_learn::clock::thread_seconds;
use iris_learn::draw::texts::{Reader, Sentences};
use iris_learn::draw::{find_fonts, LineArtist};
use iris_learn::drawn::{Drawer, Drawing};
use iris_learn::files::{load_lines, load_training};
use iris_learn::gemm::Precision;
use iris_learn::network::Batch;
use iris_learn::trainer::{Control, Trainer};

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let mut arguments: Vec<&str> = arguments.iter().map(String::as_str).collect();
    let precision = match arguments.last() {
        Some(&"fixed16") => Some(Precision::Fixed16),
        Some(&"float") => Some(Precision::Float),
        Some(&"auto") => Some(Precision::for_processor(KernelPath::preferred())),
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
        ["drawn", start, fonts, threads, seconds, way, rounds] => {
            drawn(precision, start, fonts, threads, seconds, way, rounds)
        }
        ["scale", start, lines, most, seconds] => scale(precision, start, lines, most, seconds),
        _ => Err(
            "step bench <learning file> <lines> <threads> <seconds> [float|fixed16|auto]\n\
                  step cer <learning file> <lines to learn> <lines to test> <steps> <rate> <threads> [float|fixed16|auto]\n\
                  step compare <learning file> <lines> <steps> <rate>\n\
                  step drawn <learning file> <fonts folder> <threads> <seconds> <inline|ahead> <rounds> [float|fixed16|auto]\n\
                  step scale <learning file> <lines> <most threads> <seconds> [float|fixed16|auto]"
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

/// The first 32 lines of a file of lines as a batch; `STEP_LINES=n` takes n of them, from the start again when there are
/// not so many.
fn batch(trainer: &Trainer, lines: &str) -> Result<Batch, String> {
    let mut lines = load_lines(Path::new(lines), &trainer.weights.shape).map_err(|e| format!("{lines}: {e}"))?;
    let count = std::env::var("STEP_LINES")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(32usize)
        .max(1);
    lines.truncate(32);
    let lines = lines.iter().cycle().take(count).cloned().collect();
    Ok(Batch::new(lines))
}

/// The time of the steps on the batch (after two steps that make the memory).
struct Timing {
    best: f64,
    mean: f64,
    count: usize,
    /// the best time of the calling thread on the processor
    processor: f64,
    parts: Parts,
}

fn steps(trainer: &mut Trainer, batch: &Batch, seconds: f64) -> Timing {
    for _ in 0..2 {
        trainer.step(batch, 1e-6);
    }
    #[cfg(feature = "clock")]
    iris_learn::clock::take();
    let (mut best, mut count) = (f64::MAX, 0);
    let mut best_processor = f64::MAX;
    let mut parts = Parts::default();
    let watch = Instant::now();
    while watch.elapsed().as_secs_f64() < seconds || count < 3 {
        let (start, processor) = (Instant::now(), thread_seconds());
        trainer.step(batch, 1e-6);
        best = best.min(start.elapsed().as_secs_f64());
        best_processor = best_processor.min(thread_seconds() - processor);
        parts.add();
        count += 1;
    }
    Timing {
        best,
        mean: watch.elapsed().as_secs_f64() / count as f64,
        count,
        processor: best_processor,
        parts,
    }
}

fn scale(precision: Precision, start: &str, lines: &str, most: &str, seconds: &str) -> Outcome {
    let mut trainer = trainer(precision, start, "1")?;
    let (most, seconds): (usize, f64) = (number(most, "threads")?, number(seconds, "seconds")?);
    let batch = batch(&trainer, lines)?;
    let mut alone = 0.0;
    println!(
        "Rust {}: vlákna, najlepší krok, zrýchlenie, účinnosť",
        trainer.network().path().name()
    );
    for threads in 1..=most {
        trainer.set_threads(threads);
        let best = steps(&mut trainer, &batch, seconds).best;
        if threads == 1 {
            alone = best;
        }
        let faster = alone / best;
        println!(
            "{threads:3} {:8.1} ms {faster:6.2}× {:5.0} %",
            best * 1e3,
            100.0 * faster / threads as f64
        );
    }
    Ok(())
}

fn bench(precision: Precision, start: &str, lines: &str, threads: &str, seconds: &str) -> Outcome {
    let mut trainer = trainer(precision, start, threads)?;
    let seconds: f64 = number(seconds, "seconds")?;
    let batch = batch(&trainer, lines)?;
    let Timing {
        best,
        mean,
        count,
        processor,
        parts,
    } = steps(&mut trainer, &batch, seconds);
    parts.print(best);
    println!(
        "Rust {} {:?} vlákna {}: najlepší krok {:.0} ms, priemer {:.0} ms, {:.2} krokov/s, {:.1} riadkov/s, \
         priemerne {:.1} riadkov/s (dávka {}, krokov {count}), vlákno volajúceho na procesore {:.0} ms",
        trainer.network().path().name(),
        trainer.network().precision(),
        trainer.threads(),
        best * 1e3,
        mean * 1e3,
        1.0 / best,
        batch.len() as f64 / best,
        batch.len() as f64 / mean,
        batch.len(),
        processor * 1e3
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

fn cer(precision: Precision, start: &str, learn: &str, test: &str, steps: &str, rate: &str, threads: &str) -> Outcome {
    let mut trainer = trainer(precision, start, threads)?;
    let shape = trainer.weights.shape.clone();
    let read = |path: &str| load_lines(Path::new(path), &shape).map_err(|e| format!("{path}: {e}"));
    let (learn, test) = (read(learn)?, read(test)?);
    let (steps, rate): (usize, f64) = (number(steps, "steps")?, number(rate, "rate")?);
    println!("Rust {precision:?} CER before {:.3}", trainer.cer(&test, 32));
    let batches = learn.len() / 32;
    // STEP_SHIFT=n begins at the batch n: another order of the same batches, to see how much the result varies
    let shift: usize = std::env::var("STEP_SHIFT")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(0);
    let watch = Instant::now();
    let mut losses = 0.0;
    for step in 0..steps {
        let first = (step + shift) % batches * 32;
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

fn drawn(
    precision: Precision,
    start: &str,
    fonts: &str,
    threads: &str,
    seconds: &str,
    way: &str,
    rounds: &str,
) -> Outcome {
    let mut trainer = trainer(precision, start, threads)?;
    let (seconds, rounds): (f64, usize) = (number(seconds, "seconds")?, number(rounds, "rounds")?);
    let shape = trainer.weights.shape.clone();
    let charset: String = shape.charset().iter().collect();
    let reader = Reader::new(shape.height, shape.stride(), &charset);
    let excluded = ["Math", "Display", "Unifont", "Symbol"];
    let folders = [PathBuf::from(fonts)];
    let faces = team::with_team(trainer.threads(), || find_fonts(&folders, &reader, &excluded));
    let artist = LineArtist::new(faces, reader, trainer.network().path()).ok_or("no font with all the characters")?;
    let drawing = Drawing {
        artist: Arc::new(artist),
        sentences: Arc::new(Sentences::default()),
        shape,
        seed: 1,
    };
    let mut drawer = match way {
        "inline" => Drawer::inline(drawing, 0),
        "ahead" => Drawer::ahead(drawing, 0, 64, 1),
        _ => return Err(format!("inline or ahead, not {way}")),
    };
    let control = Control::new(trainer.threads(), 1.0, 32);
    for _ in 0..2 {
        let one = std::cell::Cell::new(0);
        trainer.round(
            Duration::MAX,
            1e-6,
            &control,
            || Some(drawer.line()),
            || one.replace(1) == 0,
        );
    }
    let (mut best, mut waited) = (f64::MAX, f64::MAX);
    for _ in 0..rounds {
        let time = Duration::from_secs_f64(seconds);
        // the time the step waits for its lines: all the drawing inline, only what is not ready ahead
        let mut waiting = Duration::ZERO;
        let mut next = || {
            let start = Instant::now();
            let line = drawer.line();
            waiting += start.elapsed();
            Some(line)
        };
        let work = trainer.round(time, 1e-6, &control, &mut next, || true);
        best = best.min(work.working / work.steps as f64);
        waited = waited.min(waiting.as_secs_f64() / work.steps as f64);
    }
    println!(
        "Rust {} vlákna {} kreslenie {way}: najlepší priemerný krok kola {:.1} ms, z toho čakanie na riadky {:.2} ms",
        trainer.network().path().name(),
        trainer.threads(),
        best * 1e3,
        waited * 1e3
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
