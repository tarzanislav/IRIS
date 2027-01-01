//! The whole step against the C# one (see `testdata/README.md`): the loss, the scores in use, the gradient of every
//! parameter, the moved statistics and the weights after some steps.

use std::path::{Path, PathBuf};
use std::time::Duration;

use iris_core::json::Value;
use iris_core::kernels::KernelPath;
use iris_core::ModelFile;

use crate::files::{load_lines, load_training};
use crate::network::{Batch, Network};
use crate::trainer::{distance, Control, Trainer};
use crate::weights::OcrWeights;

/// How far two vectors are apart: the length of the difference relative to the length of the second one, of all values
/// and of all but the hundredth that differs most, and the largest difference relative to the largest value.
#[derive(Debug, Clone, Copy)]
struct Apart {
    whole: f64,
    most: f64,
    largest: f64,
}

fn apart(a: &[f32], b: &[f32]) -> Apart {
    assert_eq!(a.len(), b.len());
    let length = |values: &mut dyn Iterator<Item = f64>| values.map(|v| v * v).sum::<f64>().sqrt();
    let all = length(&mut b.iter().map(|&b| f64::from(b))).max(1e-30);
    let mut differences: Vec<f64> = a.iter().zip(b).map(|(a, b)| f64::from(a - b).abs()).collect();
    differences.sort_unstable_by(f64::total_cmp);
    let greatest = b.iter().fold(1e-30f64, |m, &b| m.max(f64::from(b).abs()));
    Apart {
        whole: length(&mut differences.iter().copied()) / all,
        most: length(
            &mut differences[..differences.len() - differences.len() / 100]
                .iter()
                .copied(),
        ) / all,
        largest: differences.last().copied().unwrap_or(0.0) / greatest,
    }
}

fn number(value: Option<&Value>) -> f64 {
    match value {
        Some(Value::String(text) | Value::Decimal(text)) => text.parse().expect("a number"),
        Some(Value::Integer(n)) => *n as f64,
        _ => panic!("a number is missing"),
    }
}

/// Compares everything of one pass with the results of C# and returns the worst parts; `most` has to hold for every
/// tensor, `whole` for all but the deep convolutions, where a few flipped winners of the ReLU and of the pooling may
/// differ much.
fn check_pass(folder: &Path, start: &Path, lines: &Path, path: KernelPath, threads: usize, most: f64) -> Network {
    let results = ModelFile::open(&folder.join(if folder == golden() {
        "step-results.iris"
    } else {
        "results.iris"
    }))
    .expect("results of C#");
    let read = |name: &str| results.f32(name, &[]).unwrap();
    let config = results.config().unwrap();
    let mut w = load_training(start).unwrap().weights;
    let mut lines = load_lines(lines, &w.shape).unwrap();
    lines.truncate(32);
    let batch = Batch::new(lines);
    let mut network = Network::new(path, &w, threads);
    let logits: Vec<f32> = network.read(&w, &batch).concat();
    let mut g = OcrWeights::new(&w.shape);
    let loss = network.learn(&mut w, &batch, &mut g);
    let expected = number(config.get("loss"));
    let relative = (loss - expected).abs() / expected;
    println!(
        "{} × {threads}: loss {loss} against {expected} (relative {relative:.1e})",
        path.name()
    );
    assert!(relative < 1e-5, "loss");
    let report = |name: &str, a: &[f32], b: &[f32], limit: f64| {
        let d = apart(a, b);
        println!("  {name:<20} {:9.1e} {:9.1e} {:9.1e}", d.most, d.whole, d.largest);
        assert!(d.most <= limit, "{name}: {d:?}");
        d
    };
    println!("  {:<20} {:>9} {:>9} {:>9}", "", "99 %", "all", "largest");
    report("logits", &logits, &read("logits"), most);
    for (name, values) in w.statistics() {
        report(&format!("moved.{name}"), values, &read(&format!("moved.{name}")), most);
    }
    for (tensor, values) in g.learnable().iter().zip(g.values()) {
        let theirs = read(&format!("g.{}", tensor.name));
        report(
            &format!("g.{}", tensor.name),
            &tensor.order.to_file(values),
            &theirs,
            30.0 * most,
        );
    }
    network
}

fn golden() -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/testdata"))
}

#[test]
fn a_pass_is_as_in_csharp() {
    let folder = golden();
    let (start, lines) = (folder.join("step-start.iris"), folder.join("step-lines.iris"));
    for path in KernelPath::available() {
        check_pass(&folder, &start, &lines, path, 1, 2e-5);
    }
}

#[test]
fn steps_are_as_in_csharp() {
    let folder = golden();
    let results = ModelFile::open(&folder.join("step-results.iris")).unwrap();
    let config = results.config().unwrap();
    let training = load_training(&folder.join("step-start.iris")).unwrap();
    let mut lines = load_lines(&folder.join("step-lines.iris"), &training.weights.shape).unwrap();
    lines.truncate(32);
    let batch = Batch::new(lines);
    let mut trainer = Trainer::new(KernelPath::preferred(), training, 1);
    let steps = number(config.get("steps")) as usize;
    let rate = number(config.get("rate"));
    let mut losses = Vec::new();
    for _ in 0..steps {
        losses.push(trainer.step(&batch, rate).loss);
    }
    let theirs = config.get("losses").and_then(Value::as_array).unwrap();
    for (mine, theirs) in losses[1..].iter().zip(theirs) {
        let theirs = number(Some(theirs));
        assert!((mine - theirs).abs() / theirs < 1e-4, "{mine} against {theirs}");
    }
    let w = &trainer.weights;
    for (tensor, values) in w.learnable().iter().zip(w.values()) {
        let theirs = results.f32(&format!("after.{}", tensor.name), &[]).unwrap();
        let d = apart(&tensor.order.to_file(values), &theirs);
        assert!(d.whole < 1e-3, "{}: {d:?}", tensor.name);
    }
    assert_eq!(trainer.adam.steps, steps as u64);
    assert_eq!(trainer.state.step, steps as u64);
}

#[test]
fn threads_change_nothing() {
    let folder = golden();
    let training = load_training(&folder.join("step-start.iris")).unwrap();
    let lines = load_lines(&folder.join("step-lines.iris"), &training.weights.shape).unwrap();
    let batch = Batch::new(lines);
    let run = |threads: &[usize]| {
        let mut trainer = Trainer::new(KernelPath::preferred(), training.clone(), 1);
        let mut losses = Vec::new();
        for &threads in threads {
            trainer.set_threads(threads);
            losses.push(trainer.step(&batch, 1e-3).loss.to_bits());
        }
        let logits = trainer.read(&batch);
        let w = trainer.into_training().weights;
        let values: Vec<Vec<u32>> = w
            .values()
            .iter()
            .map(|v| v.iter().map(|v| v.to_bits()).collect())
            .collect();
        let logits: Vec<u32> = logits.concat().iter().map(|v| v.to_bits()).collect();
        (losses, values, logits)
    };
    let one = run(&[1, 1, 1]);
    assert!(one == run(&[3, 2, 5]), "the same bits for any threads");
}

#[test]
fn a_network_can_be_used_again_with_other_lines() {
    let folder = golden();
    let training = load_training(&folder.join("step-start.iris")).unwrap();
    let lines = load_lines(&folder.join("step-lines.iris"), &training.weights.shape).unwrap();
    let (large, small) = (Batch::new(lines.clone()), Batch::new(lines[2..5].to_vec()));
    let pass = |network: &mut Network, batch: &Batch| {
        let mut w = training.weights.clone();
        let mut g = OcrWeights::new(&w.shape);
        let loss = network.learn(&mut w, batch, &mut g);
        let read = network.read(&w, batch).concat();
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
        (
            loss.to_bits(),
            g.values().iter().map(|v| bits(v)).collect::<Vec<_>>(),
            bits(&read),
        )
    };
    let mut used = Network::new(KernelPath::preferred(), &training.weights, 2);
    pass(&mut used, &large);
    let mut new = Network::new(KernelPath::preferred(), &training.weights, 2);
    assert!(pass(&mut used, &small) == pass(&mut new, &small));
    assert!(pass(&mut used, &large) == pass(&mut new, &large));
}

#[test]
fn reading_and_the_error_rate() {
    let folder = golden();
    let training = load_training(&folder.join("step-start.iris")).unwrap();
    let lines = load_lines(&folder.join("step-lines.iris"), &training.weights.shape).unwrap();
    let mut trainer = Trainer::new(KernelPath::preferred(), training, 2);
    let batch = Batch::new(lines.clone());
    let logits = trainer.read(&batch);
    let errors: usize = batch
        .lines()
        .iter()
        .zip(&logits)
        .map(|(line, logits)| distance(&trainer.network().decode(logits), &line.text))
        .sum();
    let characters: usize = lines.iter().map(|l| l.text.chars().count()).sum();
    let cer = trainer.cer(&lines, 4);
    assert!((cer - 100.0 * errors as f64 / characters as f64).abs() < 1e-9);
    assert_eq!(distance("kôň", "kon"), 2);
    assert_eq!(distance("", "abc"), 3);
    assert_eq!(distance("sitting", "kitten"), 3);
}

#[test]
fn a_round_goes_until_it_is_stopped() {
    let folder = golden();
    let training = load_training(&folder.join("step-start.iris")).unwrap();
    let lines = load_lines(&folder.join("step-lines.iris"), &training.weights.shape).unwrap();
    let mut trainer = Trainer::new(KernelPath::preferred(), training, 1);
    let control = Control::new(2, 0.5, 4);
    let mut source = lines.iter().cycle().cloned();
    let mut asked = 0;
    let hour = Duration::from_secs(3600);
    let work = trainer.round(
        hour,
        1e-3,
        &control,
        || source.next(),
        || {
            asked += 1;
            asked <= 3
        },
    );
    assert!(work.stopped && work.steps == 3 && work.lines == 12, "{work:?}");
    assert!(work.loss.is_finite() && work.working <= work.seconds);
    assert!((work.threads() - 2.0).abs() < 1e-9 && trainer.threads() == 2);
    assert_eq!(trainer.steps_of_run(), 3);

    // no more lines
    let mut few = lines.iter().take(6).cloned();
    let work = trainer.round(hour, 1e-3, &control, || few.next(), || true);
    assert!(work.stopped && work.steps == 1, "{work:?}");

    // stopped from another thread while it rests
    control.set_duty(0.05);
    let work = std::thread::scope(|scope| {
        scope.spawn(|| {
            std::thread::sleep(Duration::from_millis(100));
            control.stop();
        });
        trainer.round(hour, 1e-3, &control, || source.next(), || true)
    });
    assert!(work.stopped && work.steps >= 1 && work.seconds < 60.0, "{work:?}");
    assert!(control.is_stopped());
    let work = trainer.round(hour, 1e-3, &control, || source.next(), || true);
    assert!(work.stopped && work.steps == 0 && work.loss.is_nan());
    control.go_on();
    let work = trainer.round(Duration::ZERO, 1e-3, &control, || source.next(), || true);
    assert!(!work.stopped && work.steps == 0);
}

/// The default reader from a real learning file: `IRIS_LEARN_STEP=<folder>` with start.iris (the learning file), batch.iris
/// (lines), results.iris, step1.iris and step20.iris from the C# program (README).
#[test]
#[ignore = "needs a folder made from a real learning file"]
fn real_step() {
    let folder = PathBuf::from(std::env::var_os("IRIS_LEARN_STEP").expect("IRIS_LEARN_STEP"));
    let (start, lines) = (folder.join("start.iris"), folder.join("batch.iris"));
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    for path in KernelPath::available() {
        check_pass(&folder, &start, &lines, path, threads, 1e-3);
    }
    let results = ModelFile::open(&folder.join("results.iris")).unwrap();
    let rate = number(results.config().unwrap().get("rate"));
    let training = load_training(&start).unwrap();
    let before = training.weights.clone();
    let mut lines = load_lines(&lines, &training.weights.shape).unwrap();
    lines.truncate(32);
    let batch = Batch::new(lines);
    let mut trainer = Trainer::new(KernelPath::preferred(), training, threads);
    for step in 1..=20 {
        let loss = trainer.step(&batch, rate).loss;
        if step == 1 || step == 20 {
            println!("step {step}: loss {loss}");
            let theirs = load_training(&folder.join(format!("step{step}.iris"))).unwrap();
            let (mut worst, mut changed) = (0f64, 0f64);
            let w = &trainer.weights;
            for (i, tensor) in w.learnable().iter().enumerate() {
                let d = apart(w.values()[i], theirs.weights.values()[i]);
                worst = worst.max(d.whole);
                // how far the step moved them, against how far apart the two are
                let moved = apart(theirs.weights.values()[i], before.values()[i]);
                changed = changed.max(d.whole / moved.whole.max(1e-30));
                println!("  {:<20} {:9.1e} (step {:9.1e})", tensor.name, d.whole, moved.whole);
            }
            println!("  worst {worst:.1e}, worst against the change {changed:.1e}");
            assert!(worst < 1e-4, "weights after {step} steps");
        }
    }
}

/// Fixed16 in the convolutions, the LSTM and output layers: the same bits for any threads and on the paths of one arithmetic, and close to
/// floats – the same loss nearly and every gradient pointing the same way.
#[test]
fn fixed16_pass_is_close_to_floats_and_the_same_for_any_threads() {
    use crate::gemm::Precision;
    let folder = golden();
    let training = load_training(&folder.join("step-start.iris")).unwrap();
    let lines = load_lines(&folder.join("step-lines.iris"), &training.weights.shape).unwrap();
    let batch = Batch::new(lines);
    let pass = |precision: Precision, path: KernelPath, threads: usize| {
        let mut w = training.weights.clone();
        let mut network = Network::new_in(precision, path, &w, threads);
        let mut g = OcrWeights::new(&w.shape);
        let loss = network.learn(&mut w, &batch, &mut g);
        let mut all: Vec<Vec<f32>> = g.values().iter().map(|v| v.to_vec()).collect();
        all.push(vec![loss as f32]);
        all
    };
    let floats = pass(Precision::Float, KernelPath::Reference, 1);
    let reference = pass(Precision::Fixed16, KernelPath::Reference, 1);
    let (loss, float_loss) = (reference.last().unwrap()[0], floats.last().unwrap()[0]);
    assert!(
        (loss - float_loss).abs() < 1e-4 * float_loss,
        "loss {loss} {float_loss}"
    );
    for (t, (fixed, float)) in reference.iter().zip(&floats).enumerate() {
        let cosine = crate::tests::cosine(fixed, float);
        // the first twelve are the convolutions and their norms: their products go in fixed16 between the turns of Winograd,
        // which are not exact; the error rate after 2 000 steps is what decides there (fixed16 3.593 %, floats 3.664 %)
        let least = if t < 12 { 0.98 } else { 0.9999 };
        assert!(cosine > least, "tensor {t}: cosine {cosine}");
    }
    for path in KernelPath::available() {
        for threads in [1, 3] {
            let got = pass(Precision::Fixed16, path, threads);
            if path != KernelPath::B {
                assert!(crate::tests::same_bits(&got, &reference), "{} × {threads}", path.name());
            } else if threads == 3 {
                let alone = pass(Precision::Fixed16, path, 1);
                assert!(crate::tests::same_bits(&got, &alone), "{} × {threads}", path.name());
            }
        }
    }
}
