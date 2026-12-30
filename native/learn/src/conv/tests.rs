//! A block against plain code in double: its outputs, and its gradients against finite differences; the fast ways against
//! the general one; any number of threads the same to the bit.

use iris_core::team;

use super::*;
use crate::tests_golden::assert_near;

/// Numbers around 0 that look random.
fn noise(count: usize, seed: usize) -> Vec<f32> {
    let mix = |i: usize| {
        let x = ((i + 1) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15 ^ (seed as u64) << 17);
        ((x ^ (x >> 29)).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 40) as f32 / (1 << 23) as f32 - 1.0
    };
    (0..count).map(mix).collect()
}

fn parameters(inputs: usize, outputs: usize, kernel: (usize, usize), seed: usize) -> ConvParameters {
    let mut p = ConvParameters::new(inputs, outputs, kernel);
    p.weight = noise(p.weight.len(), seed);
    p.gamma = noise(outputs, seed + 1).iter().map(|g| 0.8 + 0.5 * g).collect();
    p.gamma[0] = -0.7;
    p.beta = noise(outputs, seed + 2).iter().map(|b| 0.4 * b).collect();
    p.mean = noise(outputs, seed + 3);
    p.variance = noise(outputs, seed + 4).iter().map(|v| 1.5 + v).collect();
    p
}

/// What a layer is tried with.
struct Case {
    p: ConvParameters,
    pad: usize,
    pool: (usize, usize),
    level: Level,
    x: Vec<f32>,
}

impl Case {
    #[allow(clippy::too_many_arguments)]
    fn new(
        inputs: usize,
        outputs: usize,
        kernel: (usize, usize),
        pad: usize,
        pool: (usize, usize),
        height: usize,
        widths: &[usize],
    ) -> Self {
        let level = Level::new(height, widths.iter().copied());
        // a picture is mostly paper
        let paper = |v: f32| {
            if inputs == 1 {
                (v * 3.0 - 1.0).clamp(0.0, 1.0)
            } else {
                v
            }
        };
        let x = noise(level.pixels() * inputs, 5).into_iter().map(paper).collect();
        let p = parameters(inputs, outputs, kernel, 11);
        Self { p, pad, pool, level, x }
    }

    fn run(&self, path: KernelPath, way: Way, input_gradient: bool) -> Pass {
        self.run_with(path, way, input_gradient, Workspace::default())
    }

    fn run_with(&self, path: KernelPath, way: Way, input_gradient: bool, mut work: Workspace) -> Pass {
        let mut layer = ConvLayer::with_way(path, self.pad, self.pool, way);
        let mut p = self.p.clone();
        let mut g = ConvParameters::new(p.inputs, p.outputs, p.kernel);
        layer.learn(&mut p, &self.x, &self.level, &mut work);
        let output = layer.output().to_vec();
        let gradient = noise(output.len(), 21);
        layer.backward(&p, &self.x, &gradient, &mut g, input_gradient, &mut work);
        let dx = layer.input_gradient().to_vec();
        layer.read(&self.p, &self.x, &self.level, &mut work);
        Pass {
            parts: vec![
                ("output", output),
                ("mean", p.mean),
                ("variance", p.variance),
                ("weights", g.weight),
                ("gamma", g.gamma),
                ("beta", g.beta),
                ("input", dx),
                ("reading", layer.output().to_vec()),
            ],
        }
    }

    /// The output by plain code, with the statistics of the batch.
    fn plain(&self, weight: &[f64], gamma: &[f64], beta: &[f64], x: &[f64]) -> Vec<f64> {
        let p = &self.p;
        let (kh, kw) = p.kernel;
        let mut maps = Vec::new();
        for (line, &width) in self.level.widths().iter().enumerate() {
            let height = self.level.height();
            let (h, w) = (height + 2 * self.pad + 1 - kh, width + 2 * self.pad + 1 - kw);
            let mut z = vec![0.0; h * w * p.outputs];
            for (i, z) in z.iter_mut().enumerate() {
                let (y, x0, o) = (i / p.outputs / w, i / p.outputs % w, i % p.outputs);
                for f in 0..p.features() {
                    let (tap, c) = (f / p.inputs, f % p.inputs);
                    let sy = (y + tap / kw).wrapping_sub(self.pad);
                    let sx = (x0 + tap % kw).wrapping_sub(self.pad);
                    if sy < height && sx < width {
                        *z += weight[o * p.features() + f] * x[self.level.pixel(line, sy, sx) * p.inputs + c];
                    }
                }
            }
            maps.push((h, w, z));
        }
        let pixels: usize = maps.iter().map(|m| m.0 * m.1).sum();
        let over = |o: usize, f: &dyn Fn(f64) -> f64| {
            let sum = |m: &(usize, usize, Vec<f64>)| m.2[o..].iter().step_by(p.outputs).map(|&z| f(z)).sum::<f64>();
            maps.iter().map(sum).sum::<f64>() / pixels as f64
        };
        let mean: Vec<f64> = (0..p.outputs).map(|o| over(o, &|z| z)).collect();
        let variance: Vec<f64> = (0..p.outputs).map(|o| over(o, &|z| (z - mean[o]).powi(2))).collect();
        let mut output = Vec::new();
        for (h, w, z) in &maps {
            let (ph, pw) = self.pool;
            for i in 0..(h / ph) * (w / pw) * p.outputs {
                let (y, x0, o) = (i / p.outputs / (w / pw), i / p.outputs % (w / pw), i % p.outputs);
                let values = (0..ph * pw).map(|t| z[((y * ph + t / pw) * w + x0 * pw + t % pw) * p.outputs + o]);
                let deviation = (variance[o] + f64::from(EPSILON)).sqrt();
                let active = values.map(|z| gamma[o] * (z - mean[o]) / deviation + beta[o]);
                output.push(active.fold(0.0, f64::max));
            }
        }
        output
    }
}

/// The results of a pass there and back.
struct Pass {
    parts: Vec<(&'static str, Vec<f32>)>,
}

impl Pass {
    fn part(&self, name: &str) -> &[f32] {
        &self.parts.iter().find(|p| p.0 == name).expect("a part").1
    }
}

fn close(name: &str, a: impl IntoIterator<Item = f64>, b: impl IntoIterator<Item = f64>, tolerance: f64) {
    let pairs: Vec<(f64, f64)> = a.into_iter().zip(b).collect();
    let largest = pairs.iter().fold(1e-9f64, |m, p| m.max(p.0.abs()).max(p.1.abs()));
    for (i, (a, b)) in pairs.iter().enumerate() {
        assert!(
            (a - b).abs() <= tolerance * largest,
            "{name}[{i}]: {a} and {b} (of {largest})"
        );
    }
}

fn double(values: &[f32]) -> Vec<f64> {
    values.iter().map(|&v| f64::from(v)).collect()
}

/// Lines of all kinds of widths against the tiles of 4 and the windows of 2 pixels.
const WIDTHS: [usize; 7] = [38, 21, 12, 5, 3, 2, 1];

fn cases() -> Vec<(Way, Case)> {
    // a scale that nearly hides z in the output
    let mut flat = Case::new(8, 8, (3, 3), 1, (2, 2), 6, &WIDTHS);
    flat.p.gamma[3] = 1e-4;
    vec![
        (Way::Winograd, flat),
        (Way::First, Case::new(1, 8, (3, 3), 1, (2, 2), 8, &WIDTHS)),
        (Way::First, Case::new(1, 45, (3, 3), 1, (1, 1), 5, &WIDTHS)),
        (Way::First, Case::new(1, 40, (3, 3), 1, (2, 1), 7, &WIDTHS)),
        (Way::Winograd, Case::new(8, 16, (3, 3), 1, (2, 2), 9, &WIDTHS)),
        (Way::Winograd, Case::new(16, 8, (3, 3), 1, (1, 1), 6, &WIDTHS)),
        (Way::Winograd, Case::new(8, 24, (3, 3), 1, (2, 1), 4, &[70, 70, 69, 1])),
        (Way::Winograd, Case::new(24, 8, (3, 3), 1, (4, 4), 1, &WIDTHS)),
        (Way::General, Case::new(3, 5, (3, 3), 1, (2, 2), 6, &WIDTHS)),
        (Way::General, Case::new(8, 11, (2, 1), 0, (1, 1), 2, &WIDTHS)),
        (Way::General, Case::new(2, 9, (3, 3), 1, (3, 2), 7, &WIDTHS)),
    ]
}

#[test]
fn the_right_way_is_taken() {
    for (way, case) in cases() {
        let layer = ConvLayer::new(KernelPath::Reference, &case.p, case.pad, case.pool);
        assert!(layer.way == way);
    }
}

#[test]
fn outputs_and_gradients_agree_with_plain_code() {
    for (number, (way, case)) in cases().into_iter().enumerate() {
        let start = [&case.p.weight, &case.p.gamma, &case.p.beta, &case.x].map(|v| double(v));
        let plain = |v: &[Vec<f64>; 4]| case.plain(&v[0], &v[1], &v[2], &v[3]);
        let output = plain(&start);
        let toward = double(&noise(output.len(), 21));
        let loss = |v: &[Vec<f64>; 4]| plain(v).iter().zip(&toward).map(|(a, b)| a * b).sum::<f64>();
        // finite differences of some of the values of every parameter
        let mut slopes = Vec::new();
        for part in 0..4 {
            let count = start[part].len();
            for i in (0..count).step_by((count / 40).max(1) | 1) {
                let step = 1e-6;
                let moved = |by: f64| {
                    let mut v = start.clone();
                    v[part][i] += by;
                    loss(&v)
                };
                slopes.push((part, i, (moved(step) - moved(-step)) / (2.0 * step)));
            }
        }
        for path in KernelPath::available() {
            let pass = case.run(path, way, way != Way::First);
            let name = format!("case {number}, {}", path.name());
            close(
                &format!("{name}, output"),
                double(pass.part("output")),
                output.clone(),
                5e-5,
            );
            for (part, gradient) in ["weights", "gamma", "beta", "input"].into_iter().enumerate() {
                if part == 3 && way == Way::First {
                    continue;
                }
                let mine = || slopes.iter().filter(|s| s.0 == part);
                let computed = mine().map(|s| f64::from(pass.part(gradient)[s.1]));
                close(&format!("{name}, {gradient}"), computed, mine().map(|s| s.2), 2e-4);
            }
        }
    }
}

#[test]
fn fast_ways_agree_with_the_general_one() {
    // enough tiles and channels for several chunks
    let larger = [
        (Way::First, Case::new(1, 32, (3, 3), 1, (2, 2), 32, &[90, 71, 33])),
        (Way::Winograd, Case::new(32, 64, (3, 3), 1, (2, 2), 16, &[90, 71, 33])),
    ];
    for (way, case) in cases().into_iter().chain(larger).filter(|c| c.0 != Way::General) {
        for path in KernelPath::available() {
            let with_input = way != Way::First;
            let (fast, general) = (
                case.run(path, way, with_input),
                case.run(path, Way::General, with_input),
            );
            for ((name, a), (_, b)) in fast.parts.iter().zip(&general.parts) {
                assert_near(&format!("{} {name}", path.name()), a, b, 5e-5);
            }
        }
    }
}

#[test]
fn threads_change_nothing() {
    let wide = [300usize, 211, 180, 97, 64, 33, 200, 150, 150];
    let cases = [
        (Way::First, Case::new(1, 32, (3, 3), 1, (2, 2), 16, &wide)),
        (Way::Winograd, Case::new(8, 16, (3, 3), 1, (2, 2), 18, &wide)),
        (Way::Winograd, Case::new(16, 32, (3, 3), 1, (2, 1), 4, &wide)),
        (Way::General, Case::new(32, 32, (2, 1), 0, (1, 1), 2, &wide)),
    ];
    for (number, (way, case)) in cases.into_iter().enumerate() {
        // the workspace may expect any team: its blocks are put together otherwise, which is all it changes
        let run = |threads, expected| {
            team::with_team(threads, || {
                let work = Workspace::new(expected);
                case.run_with(KernelPath::preferred(), way, way != Way::First, work)
            })
        };
        let one = run(1, 1);
        for other in [run(3, 3), run(2, 14)] {
            for ((name, a), (_, b)) in one.parts.iter().zip(&other.parts) {
                let same = a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same, "case {number}, {name}");
            }
        }
    }
}

/// The first convolution uses no product of matrices, so its bits depend on the lanes alone.
#[test]
fn fused_paths_agree_to_the_bit() {
    let Some(vectors) = KernelPath::vector_a() else { return };
    let case = Case::new(1, 40, (3, 3), 1, (2, 2), 8, &WIDTHS);
    let (a, b) = (
        case.run(vectors, Way::First, false),
        case.run(KernelPath::Reference, Way::First, false),
    );
    for ((name, a), (_, b)) in a.parts.iter().zip(&b.parts) {
        assert!(a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()), "{name}");
    }
}

#[test]
fn a_layer_can_be_used_again_with_other_lines() {
    let path = KernelPath::preferred();
    let (large, small) = (
        Case::new(8, 16, (3, 3), 1, (2, 2), 8, &[60, 31]),
        Case::new(8, 16, (3, 3), 1, (2, 2), 8, &[9, 4]),
    );
    let mut layer = ConvLayer::new(path, &large.p, 1, (2, 2));
    let mut work = Workspace::default();
    for case in [&large, &small, &large] {
        layer.learn(&mut case.p.clone(), &case.x, &case.level, &mut work);
        assert_eq!(layer.output(), case.run(path, Way::Winograd, false).part("output"));
    }
}
