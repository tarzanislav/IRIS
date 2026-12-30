//! The same results as the C# code: the convolutions, the optimizer and the files (see `testdata/README.md`).

use std::path::{Path, PathBuf};

use iris_core::json::{Object, Value};
use iris_core::kernels::KernelPath;
use iris_core::ModelFile;

use crate::adamw;
use crate::conv::{ConvLayer, Level, Workspace};
use crate::files::{load_training, save_reader, save_training, Training};
use crate::weights::OcrWeights;

fn golden() -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/testdata"))
}

/// A folder for the files of one test, gone at its end.
struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        Self(std::env::temp_dir().join(format!("iris-learn-{name}-{}", std::process::id())))
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn assert_same_bits(name: &str, a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len(), "{name}");
    let different = a.iter().zip(b).position(|(a, b)| a.to_bits() != b.to_bits());
    assert!(different.is_none(), "{name}[{different:?}]");
}

/// The length of the difference relative to the length of the vector – of all values, and without the tenth of them that
/// differs most. Where a value is nearly 0 before the ReLU, or two of a window of the pooling are nearly equal, the rounding
/// decides where the gradient goes, and so a few values may differ much; all the others have to agree.
pub(crate) fn assert_near(name: &str, a: &[f32], b: &[f32], tolerance: f64) -> (f64, f64) {
    assert_eq!(a.len(), b.len(), "{name}");
    let length = |values: &[f64]| values.iter().map(|v| v * v).sum::<f64>().sqrt();
    let all = length(&b.iter().map(|&b| f64::from(b)).collect::<Vec<_>>()).max(1e-30);
    let differences = a.iter().zip(b).map(|(a, b)| f64::from((a - b).abs()));
    let mut differences: Vec<f64> = differences.collect();
    differences.sort_unstable_by(f64::total_cmp);
    let most = &differences[..differences.len() - differences.len() / 10];
    let (whole, most) = (length(&differences) / all, length(most) / all);
    assert!(
        most <= tolerance && whole <= 300.0 * tolerance,
        "{name}: {most:e}, whole {whole:e}"
    );
    (most, whole)
}

/// All tensors of two files, whatever their order.
fn assert_same_tensors(a: &Path, b: &Path) {
    let (a, b) = (ModelFile::open(a).unwrap(), ModelFile::open(b).unwrap());
    assert_eq!(a.kind(), b.kind());
    assert_eq!(a.config(), b.config());
    assert_eq!(a.tensors().len(), b.tensors().len());
    for t in a.tensors() {
        assert_eq!(
            b.tensor(&t.name).map(|other| &other.shape),
            Some(&t.shape),
            "{}",
            t.name
        );
        assert_eq!(a.raw(&t.name).unwrap(), b.raw(&t.name).unwrap(), "{}", t.name);
    }
}

fn check_files(folder: &Path) {
    let written = Folder::new(if folder == golden() { "files" } else { "real-files" });
    let training = load_training(&folder.join("start.iris")).unwrap();
    let Training { weights, adam, state } = &training;
    let copy = written.0.join("copy.iris");
    save_training(&copy, weights, adam, state, &Object::new()).unwrap();
    assert_same_tensors(&copy, &folder.join("start.iris"));
    assert!(load_training(&copy).unwrap() == training);
    let reader = written.0.join("reader.iris");
    save_reader(&reader, weights, &Object::new()).unwrap();
    assert_same_tensors(&reader, &folder.join("reader.iris"));
    assert!(
        load_training(&reader).is_err(),
        "a finished reader has nothing to go on with"
    );
}

fn check_convolutions(folder: &Path, path: KernelPath, tolerance: f64) {
    let maps = ModelFile::open(&folder.join("maps.iris")).unwrap();
    let read = |name: &str| maps.f32(name, &[]).unwrap();
    let close = |name: &str, values: &[f32]| {
        let (most, whole) = assert_near(name, values, &read(name), tolerance);
        println!("{} {name}: {most:.1e}, whole {whole:.1e}", path.name());
    };
    let mut w = load_training(&folder.join("start.iris")).unwrap().weights;
    let widths = maps.config().unwrap().get("widths").and_then(Value::as_array).unwrap();
    let level = Level::new(w.shape.height, widths.iter().map(|v| v.as_u64().unwrap() as usize));
    let ink = read("ink");
    let mut work = Workspace::default();
    let blocks = w.shape.blocks.clone();
    let settings = |i: usize| blocks.get(i).map_or((0, (1, 1)), |b| (1, b.pool));
    let mut layers: Vec<ConvLayer> = w
        .convs
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let (pad, pool) = settings(i);
            ConvLayer::new(path, p, pad, pool)
        })
        .collect();
    for (i, convolution) in w.convs.iter().enumerate() {
        let (before, layer) = layers.split_at_mut(i);
        let (x, level) = before.last().map_or((&ink[..], &level), |b| (b.output(), b.out()));
        layer[0].read(convolution, x, level, &mut work);
    }
    close("read", layers.last().unwrap().output());
    // in learning every layer gets what C# had, so that the differences do not add up
    let mut g = OcrWeights::new(&w.shape);
    let mut level = level;
    for (i, layer) in layers.iter_mut().enumerate() {
        let x = if i == 0 {
            ink.clone()
        } else {
            read(&format!("output.{}", i - 1))
        };
        layer.learn(&mut w.convs[i], &x, &level, &mut work);
        close(&format!("output.{i}"), layer.output());
        let gradient = if i == blocks.len() {
            read("gradient")
        } else {
            read(&format!("input.{}", i + 1))
        };
        layer.backward(&w.convs[i], &x, &gradient, &mut g.convs[i], i > 0, &mut work);
        if i > 0 {
            close(&format!("input.{i}"), layer.input_gradient());
        }
        level = layer.out().clone();
    }
    for (name, values) in w.statistics() {
        close(&format!("moved.{name}"), values);
    }
    for (tensor, values) in g.learnable().iter().zip(g.values()).take(3 * layers.len()) {
        close(&format!("g.{}", tensor.name), &tensor.order.to_file(values));
    }
}

fn check_optimizer(folder: &Path, path: KernelPath) {
    let maps = ModelFile::open(&folder.join("maps.iris")).unwrap();
    let Training {
        weights: mut w,
        mut adam,
        ..
    } = load_training(&folder.join("start.iris")).unwrap();
    let mut g = OcrWeights::new(&w.shape);
    for (tensor, values) in w.learnable().iter().zip(g.values_mut()) {
        let stored = maps.f32(&format!("g.{}", tensor.name), &tensor.shape).unwrap();
        values.copy_from_slice(&tensor.order.from_file(stored));
    }
    for norm in maps.config().unwrap().get("norms").and_then(Value::as_array).unwrap() {
        let expected: f64 = norm.as_str().unwrap().parse().unwrap();
        assert_eq!(adamw::clip(path, &mut g, 0.5), expected);
        adam.step(path, &mut w, &g, 1e-3);
    }
    let after = load_training(&folder.join("after.iris")).unwrap();
    assert_eq!(adam.steps, after.adam.steps);
    for (i, tensor) in w.learnable().iter().enumerate() {
        let (mine, theirs) = (&adam.moments[i], &after.adam.moments[i]);
        assert_same_bits(&tensor.name, w.values()[i], after.weights.values()[i]);
        assert_same_bits(&tensor.name, &mine.mean, &theirs.mean);
        assert_same_bits(&tensor.name, &mine.square, &theirs.square);
    }
}

#[test]
fn files_are_the_same() {
    check_files(&golden());
}

#[test]
fn convolutions_are_the_same() {
    for path in KernelPath::available() {
        check_convolutions(&golden(), path, 5e-5);
    }
}

#[test]
fn the_optimizer_is_the_same_to_the_bit() {
    for path in KernelPath::available() {
        check_optimizer(&golden(), path);
    }
}

/// Files made from a real learning file, which stays where it is.
#[test]
#[ignore = "needs a folder made from a real learning file"]
fn real_file() {
    let folder = PathBuf::from(std::env::var_os("IRIS_LEARN_GOLDEN").expect("IRIS_LEARN_GOLDEN"));
    check_files(&folder);
    for path in KernelPath::available() {
        check_optimizer(&folder, path);
        check_convolutions(&folder, path, 1e-4);
    }
}
