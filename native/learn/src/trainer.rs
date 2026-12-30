//! The learning of the line reader step by step, as `OcrTrainer.cs` and `LabLearner.cs`: a step clears the gradients, learns
//! from a batch, clips the whole gradient to 5 and moves the weights by AdamW at the rate (of the plan, or of the hub of a
//! classroom); the character error rate tells how well it reads; a round learns on a computer of a classroom until its
//! time is over or it has to stop, resting after every step as long as its share of time asks.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

use iris_core::kernels::KernelPath;
use iris_core::team;

use crate::adamw::{self, AdamW};
use crate::files::{OcrLearningState, Training};
use crate::gemm::Precision;
use crate::network::{Batch, Line, Network};
use crate::weights::OcrWeights;

/// The longest the whole gradient may be.
pub const CLIP_NORM: f64 = 5.0;

/// What one step did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Step {
    pub loss: f64,
    /// The length of the gradient before clipping.
    pub norm: f64,
    pub rate: f64,
}

/// The weights, the optimizer and the state of a learning run, with the network that computes the steps.
pub struct Trainer {
    pub weights: OcrWeights,
    pub adam: AdamW,
    pub state: OcrLearningState,
    network: Network,
    gradients: OcrWeights,
    /// steps since the trainer was made: the warm-up of the rate goes by them
    steps_of_run: u64,
}

impl Trainer {
    pub fn new(path: KernelPath, training: Training, threads: usize) -> Self {
        Self::new_in(Precision::Float, path, training, threads)
    }

    /// The same with the products of the network in the given precision (the weights and the optimizer stay in floats).
    pub fn new_in(precision: Precision, path: KernelPath, training: Training, threads: usize) -> Self {
        let Training { weights, adam, state } = training;
        Self {
            network: Network::new_in(precision, path, &weights, threads),
            gradients: OcrWeights::new(&weights.shape),
            weights,
            adam,
            state,
            steps_of_run: 0,
        }
    }

    /// Everything to go on learning later.
    pub fn into_training(self) -> Training {
        Training {
            weights: self.weights,
            adam: self.adam,
            state: self.state,
        }
    }

    pub fn threads(&self) -> usize {
        self.network.threads()
    }

    /// Another number of threads from the next step on; the results stay the same to the bit.
    pub fn set_threads(&mut self, threads: usize) {
        self.network.set_threads(threads);
    }

    pub fn network(&self) -> &Network {
        &self.network
    }

    /// The gradients of the last step, clipped.
    pub fn gradients(&self) -> &OcrWeights {
        &self.gradients
    }

    /// Steps since the trainer was made.
    pub fn steps_of_run(&self) -> u64 {
        self.steps_of_run
    }

    /// One step at the given rate: the gradients cleared, learned from the batch, clipped to [`CLIP_NORM`], AdamW.
    pub fn step(&mut self, batch: &Batch, rate: f64) -> Step {
        let path = self.network.path();
        team::with_team(self.network.threads(), || {
            adamw::clear(&mut self.gradients);
            let loss = self.network.learn(&mut self.weights, batch, &mut self.gradients);
            // the clipping and the step in one pass over the memory
            let norm = adamw::norm(path, &self.gradients);
            let scale = adamw::clip_factor(norm, CLIP_NORM);
            self.adam
                .step_clipped(path, &mut self.weights, &mut self.gradients, rate as f32, scale);
            self.steps_of_run += 1;
            self.state.step += 1;
            Step { loss, norm, rate }
        })
    }

    /// A new plan of the rate from the minutes learned so far: its cosine spans so many minutes more and starts at `rate`.
    pub fn plan(&mut self, minutes: f64, rate: f64) {
        self.state.plan_start = self.state.minutes;
        self.state.plan_end = self.state.minutes + minutes;
        self.state.plan_rate = rate;
    }

    /// The rate of the plan after so many minutes of the whole learning, with the warm-up of the first steps of this run.
    pub fn planned_rate(&self, minutes: f64) -> f64 {
        self.state.rate(minutes, self.steps_of_run)
    }

    /// The scores of the lines of the batch with the running statistics, as in use.
    pub fn read(&mut self, batch: &Batch) -> Vec<Vec<f32>> {
        self.network.read(&self.weights, batch)
    }

    /// The character error rate (%) on the lines: the edit distance of what the reader reads to the text, per character of
    /// the texts; read in batches of `batch_size`.
    pub fn cer(&mut self, lines: &[Line], batch_size: usize) -> f64 {
        let (mut errors, mut characters) = (0usize, 0usize);
        for part in lines.chunks(batch_size.max(1)) {
            let batch = Batch::new(part.to_vec());
            let logits = self.network.read(&self.weights, &batch);
            for (line, logits) in batch.lines().iter().zip(&logits) {
                errors += distance(&self.network.decode(logits), &line.text);
                characters += line.text.chars().count();
            }
        }
        100.0 * errors as f64 / characters.max(1) as f64
    }

    /// Learns on a computer of a classroom, as `LabLearner.Learn`: batches of the lines given (none = no more lines) at the
    /// rate of the hub, warmed up over the first 100 steps of the trainer (new moments), until the time is over, the control
    /// stops it or `may_go_on` says no (someone works at the computer, the time of learning ends). After each step it rests
    /// as long as the share of time asks. The threads, the share and the size of the batch are read from the control before
    /// every step, so another thread may change them at any time.
    pub fn round(
        &mut self,
        time: Duration,
        rate: f64,
        control: &Control,
        mut lines: impl FnMut() -> Option<Line>,
        mut may_go_on: impl FnMut() -> bool,
    ) -> RoundWork {
        let start = Instant::now();
        let mut work = RoundWork::default();
        let mut losses = 0.0;
        while start.elapsed() < time && !control.is_stopped() {
            if !may_go_on() {
                work.stopped = true;
                break;
            }
            let started = Instant::now();
            let threads = control.threads();
            self.set_threads(threads);
            let Some(batch) = (0..control.batch_size())
                .map(|_| lines())
                .collect::<Option<Vec<Line>>>()
            else {
                work.stopped = true;
                break;
            };
            let batch = Batch::new(batch);
            let warm_up = ((self.steps_of_run + 1) as f64 / 100.0).min(1.0);
            losses += self.step(&batch, rate * warm_up).loss;
            work.steps += 1;
            work.lines += batch.len() as u64;
            let spent = started.elapsed();
            work.working += spent.as_secs_f64();
            work.thread_seconds += spent.as_secs_f64() * threads as f64;
            let duty = control.duty();
            if duty < 1.0 && control.rest(spent.mul_f64(1.0 / duty.max(0.05) - 1.0)) {
                break;
            }
        }
        work.loss = if work.steps > 0 {
            losses / work.steps as f64
        } else {
            f64::NAN
        };
        work.seconds = start.elapsed().as_secs_f64();
        work.stopped |= control.is_stopped();
        work
    }
}

/// What can be changed while a round runs, from any thread.
pub struct Control {
    threads: AtomicUsize,
    /// bits of the f64
    duty: AtomicU64,
    batch_size: AtomicUsize,
    stopped: AtomicBool,
    rest: Mutex<()>,
    wake: Condvar,
}

impl Control {
    /// Threads, the share of time it works (0.05 – 1) and lines in a batch.
    pub fn new(threads: usize, duty: f64, batch_size: usize) -> Self {
        let control = Self {
            threads: AtomicUsize::new(1),
            duty: AtomicU64::new(1f64.to_bits()),
            batch_size: AtomicUsize::new(1),
            stopped: AtomicBool::new(false),
            rest: Mutex::new(()),
            wake: Condvar::new(),
        };
        control.set_threads(threads);
        control.set_duty(duty);
        control.set_batch_size(batch_size);
        control
    }

    pub fn threads(&self) -> usize {
        self.threads.load(Relaxed)
    }

    pub fn set_threads(&self, threads: usize) {
        self.threads.store(threads.max(1), Relaxed);
    }

    pub fn duty(&self) -> f64 {
        f64::from_bits(self.duty.load(Relaxed))
    }

    pub fn set_duty(&self, duty: f64) {
        self.duty.store(duty.clamp(0.05, 1.0).to_bits(), Relaxed);
    }

    pub fn batch_size(&self) -> usize {
        self.batch_size.load(Relaxed)
    }

    pub fn set_batch_size(&self, lines: usize) {
        self.batch_size.store(lines.max(1), Relaxed);
    }

    /// Stops the round after its step (also from its rest), and every later one until [`Control::go_on`].
    pub fn stop(&self) {
        let _lock = self.rest.lock().unwrap_or_else(PoisonError::into_inner);
        self.stopped.store(true, Relaxed);
        self.wake.notify_all();
    }

    pub fn go_on(&self) {
        self.stopped.store(false, Relaxed);
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped.load(Relaxed)
    }

    /// Waits so long, or less when it is stopped meanwhile; whether it is stopped.
    fn rest(&self, time: Duration) -> bool {
        let lock = self.rest.lock().unwrap_or_else(PoisonError::into_inner);
        let stopped = |_: &mut ()| !self.is_stopped();
        let waited = self.wake.wait_timeout_while(lock, time, stopped);
        drop(waited.unwrap_or_else(PoisonError::into_inner));
        self.is_stopped()
    }
}

/// What a computer did in one round, as `RoundWork` of the classroom: `working` are the seconds it worked (not resting),
/// `thread_seconds` the same times the threads it worked with – the load may change during a round, so the true share of
/// time and the threads are measured, not taken from the settings.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RoundWork {
    pub steps: u64,
    pub lines: u64,
    /// The mean loss of its steps.
    pub loss: f64,
    pub seconds: f64,
    pub stopped: bool,
    pub working: f64,
    pub thread_seconds: f64,
}

impl RoundWork {
    /// The share of the time it worked.
    pub fn duty(&self) -> f64 {
        if self.seconds > 0.0 && self.working > 0.0 {
            (self.working / self.seconds).min(1.0)
        } else {
            0.0
        }
    }

    /// The threads it worked with on average.
    pub fn threads(&self) -> f64 {
        if self.working > 0.0 {
            self.thread_seconds / self.working
        } else {
            0.0
        }
    }

    /// Lines per second of one working thread.
    pub fn per_thread(&self) -> f64 {
        if self.thread_seconds > 0.0 {
            self.lines as f64 / self.thread_seconds
        } else {
            0.0
        }
    }
}

/// The Levenshtein distance of two texts in characters (insertions, deletions, substitutions).
pub fn distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut previous: Vec<usize> = (0..=b.len()).collect();
    let mut current = vec![0; b.len() + 1];
    for (i, a) in a.chars().enumerate() {
        current[0] = i + 1;
        for (j, &b) in b.iter().enumerate() {
            let change = previous[j] + usize::from(a != b);
            current[j + 1] = change.min(previous[j + 1] + 1).min(current[j] + 1);
        }
        std::mem::swap(&mut previous, &mut current);
    }
    previous[b.len()]
}
