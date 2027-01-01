//! The whole line reader for learning, as `OcrNetwork.cs`: forward through the convolution blocks, the LSTM layers and the
//! output layer to CTC, and the whole way back to the gradient of every parameter. One network is used for every batch, so
//! its memory stays; the weights stay outside, with the optimizer.
//!
//! The products of the convolutions, of the LSTM layers and of the output layer go in the [`Precision`] of the network:
//! floats, or fixed16 where they are faster. The turns of Winograd, the logits, CTC, the statistics of the normalization,
//! the optimizer and the weights stay in floats.

use iris_core::kernels::{add_to, argmax, KernelPath};
use iris_core::team;

use crate::conv::{ConvLayer, Level, Workspace};
use crate::ctc;
use crate::gemm::{multiply, multiply_long_in, Columns, PackedB, Precision, Rows};
use crate::lstm::{LstmLayer, LstmParameters, Sequences};
use crate::shape::OcrShape;
use crate::weights::{ConvParameters, OcrWeights};

/// Frames whose gradients of the logits are summed by themselves for the gradient of the output bias; the sums are added in
/// their order, so the bias does not depend on the threads.
const BIAS_FRAMES: usize = 256;

/// A line to learn from or to read: ink values (1 = ink, 0 = paper) of the reader's height and some width, its text and
/// the classes of the text.
#[derive(Debug, Clone, PartialEq)]
pub struct Line {
    /// `[height, width]`, row after row
    pub ink: Vec<f32>,
    pub width: usize,
    pub text: String,
    pub labels: Vec<usize>,
}

impl Line {
    /// None when the ink is not height × width of the reader or the reader does not know a character of the text.
    pub fn new(shape: &OcrShape, ink: Vec<f32>, width: usize, text: &str) -> Option<Self> {
        let labels = shape.encode(text).into_iter().collect::<Option<Vec<usize>>>()?;
        (ink.len() == shape.height * width).then(|| Self {
            ink,
            width,
            text: text.to_owned(),
            labels,
        })
    }
}

/// Lines learned or read together, from the widest to the narrowest (the LSTM runs the lines still going at each step as
/// the first rows; equally wide lines keep their order). Every line keeps its own width – nothing is padded, the reader
/// sees each line as it will see it in use.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Batch {
    lines: Vec<Line>,
}

impl Batch {
    pub fn new(mut lines: Vec<Line>) -> Self {
        lines.sort_by_key(|line| std::cmp::Reverse(line.width));
        Self { lines }
    }

    /// The lines in the order of the batch (widest first).
    pub fn lines(&self) -> &[Line] {
        &self.lines
    }

    pub fn len(&self) -> usize {
        self.lines.len()
    }

    pub fn is_empty(&self) -> bool {
        self.lines.is_empty()
    }
}

/// The parameters of the convolutions for one way forward: in learning the running statistics move.
enum Convolutions<'a> {
    Learn(&'a mut [ConvParameters]),
    Read(&'a [ConvParameters]),
}

/// The line reader: its layers and their memory.
pub struct Network {
    path: KernelPath,
    precision: Precision,
    threads: usize,
    shape: OcrShape,
    convs: Vec<ConvLayer>,
    lstm: Vec<LstmLayer>,
    work: Workspace,
    output: Output,
    input: Level,
    pictures: Vec<f32>,
    sequences: Sequences,
    logits: Vec<f32>,
    /// of the logits
    gradient: Vec<f32>,
    /// the gradient that goes down from one layer to the one below
    down: Vec<f32>,
}

impl Network {
    /// A network for weights of this shape, computing on the given path with a team of so many threads, its products in
    /// floats.
    pub fn new(path: KernelPath, w: &OcrWeights, threads: usize) -> Self {
        Self::new_in(Precision::Float, path, w, threads)
    }

    /// The same with the products of the LSTM layers and of the output layer in the given precision.
    pub fn new_in(precision: Precision, path: KernelPath, w: &OcrWeights, threads: usize) -> Self {
        let blocks = &w.shape.blocks;
        let convs = w.convs.iter().enumerate().map(|(i, p)| match blocks.get(i) {
            Some(block) => ConvLayer::new(path, p, 1, block.pool),
            // the collapsing convolution
            None => ConvLayer::new(path, p, 0, (1, 1)),
        });
        let threads = threads.max(1);
        Self {
            path,
            precision,
            threads,
            shape: w.shape.clone(),
            convs: convs.collect(),
            lstm: w.lstm.iter().map(|_| LstmLayer::new_in(precision)).collect(),
            work: Workspace::new_in(precision, threads),
            output: Output::new(precision),
            input: Level::default(),
            pictures: Vec::new(),
            sequences: Sequences::default(),
            logits: Vec::new(),
            gradient: Vec::new(),
            down: Vec::new(),
        }
    }

    pub fn path(&self) -> KernelPath {
        self.path
    }

    pub fn precision(&self) -> Precision {
        self.precision
    }

    pub fn shape(&self) -> &OcrShape {
        &self.shape
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Another number of threads from the next pass on (the results stay the same to the bit).
    pub fn set_threads(&mut self, threads: usize) {
        let threads = threads.max(1);
        if threads != self.threads {
            self.threads = threads;
            self.work = Workspace::new_in(self.precision, threads);
        }
    }

    /// One learning pass: forward (normalization by the statistics of the batch, the running statistics of `w` moved), CTC
    /// and backward; the gradients are added to `g`. Returns the loss as PyTorch's CTCLoss: the mean over the lines of
    /// −log p / length of the text.
    pub fn learn(&mut self, w: &mut OcrWeights, batch: &Batch, g: &mut OcrWeights) -> f64 {
        if batch.is_empty() {
            return 0.0;
        }
        self.with_team(|network| {
            let OcrWeights {
                convs,
                lstm,
                out_weight,
                out_bias,
                ..
            } = w;
            network.forward(Convolutions::Learn(convs), lstm, out_weight, out_bias, batch);
            let loss = network.ctc(batch);
            network.backward(w, g);
            loss
        })
    }

    /// The scores of every frame of every line `[frames, classes]`, in the order of the batch (normalization by the running
    /// statistics, as in use).
    pub fn read(&mut self, w: &OcrWeights, batch: &Batch) -> Vec<Vec<f32>> {
        if batch.is_empty() {
            return Vec::new();
        }
        self.with_team(|network| {
            let convs = Convolutions::Read(&w.convs);
            network.forward(convs, &w.lstm, &w.out_weight, &w.out_bias, batch);
            let classes = network.shape.classes();
            let mut logits = &network.logits[..];
            let frames = network.sequences.frames().iter();
            let lines = frames.map(|frames| {
                let (line, rest) = logits.split_at(frames * classes);
                logits = rest;
                line.to_vec()
            });
            lines.collect()
        })
    }

    /// The best path through the scores of one line: the likeliest class of each frame, repeats joined, blanks dropped.
    pub fn decode(&self, logits: &[f32]) -> String {
        let (classes, charset) = (self.shape.classes(), self.shape.charset());
        let mut text = String::new();
        let mut last = ctc::BLANK;
        for frame in logits.chunks_exact(classes) {
            let best = argmax(frame);
            if best != last && best != ctc::BLANK {
                text.push(charset[best - 1]);
            }
            last = best;
        }
        text
    }

    /// Runs the work with the team of the network, or with the team of the caller when it has one.
    fn with_team<R>(&mut self, work: impl FnOnce(&mut Self) -> R) -> R {
        if team::has_team() {
            work(self)
        } else {
            team::with_team(self.threads, || work(self))
        }
    }

    fn forward(
        &mut self,
        mut parameters: Convolutions,
        lstm: &[[LstmParameters; 2]],
        out_weight: &[f32],
        out_bias: &[f32],
        batch: &Batch,
    ) {
        let height = self.shape.height;
        self.input = Level::new(height, batch.lines.iter().map(|l| l.width));
        self.pictures.clear();
        for line in &batch.lines {
            assert_eq!(
                line.ink.len(),
                height * line.width,
                "a line of the batch is not {height} × {}",
                line.width
            );
            self.pictures.extend_from_slice(&line.ink);
        }
        for i in 0..self.convs.len() {
            let (before, layer) = self.convs.split_at_mut(i);
            let (x, level) = before
                .last()
                .map_or((&self.pictures[..], &self.input), |b| (b.output(), b.out()));
            match &mut parameters {
                Convolutions::Learn(p) => layer[0].learn(&mut p[i], x, level, &mut self.work),
                Convolutions::Read(p) => layer[0].read(&p[i], x, level, &mut self.work),
            }
        }

        let features = self.convs.last().expect("a reader has convolutions");
        self.sequences = Sequences::new(features.out().widths().to_vec());
        for (l, p) in lstm.iter().enumerate() {
            let (below, layer) = self.lstm.split_at_mut(l);
            let input = below.last().map_or(features.output(), |b| b.output());
            layer[0].forward(self.path, p, input, &self.sequences);
        }

        let top = self.lstm.last().expect("a reader has LSTM layers").output();
        let logits = room(&mut self.logits, self.sequences.total() * self.shape.classes());
        self.output.forward(self.path, out_weight, out_bias, top, logits);
    }

    /// The loss of every line and the gradient of its logits, scaled so that it is the gradient of the mean loss.
    fn ctc(&mut self, batch: &Batch) -> f64 {
        let classes = self.shape.classes();
        let total = self.sequences.total() * classes;
        let gradient = room(&mut self.gradient, total);
        let (count, path) = (batch.len(), self.path);
        let mut logits = &self.logits[..total];
        let mut gradient = &mut gradient[..];
        let lines = self.sequences.frames().iter().zip(&batch.lines).map(|(frames, line)| {
            let (scores, rest) = logits.split_at(frames * classes);
            logits = rest;
            let (part, rest) = std::mem::take(&mut gradient).split_at_mut(frames * classes);
            gradient = rest;
            (scores, part, &line.labels)
        });
        let losses = team::each(lines, |_, (logits, gradient, labels)| {
            let length = labels.len().max(1);
            let scale = 1.0 / (length * count) as f32;
            ctc::loss(path, logits, classes, labels, gradient, scale) / length as f64
        });
        losses.iter().sum::<f64>() / count as f64
    }

    fn backward(&mut self, w: &OcrWeights, g: &mut OcrWeights) {
        let path = self.path;
        let top = self.lstm.last().expect("a reader has LSTM layers").output();
        // exactly as long as the gradient of the top layer: the layers take all of it
        self.down.resize(top.len(), 0.0);
        let gradient = &self.gradient[..self.sequences.total() * self.shape.classes()];
        let (out_weight, out_bias, down) = (&mut g.out_weight, &mut g.out_bias, &mut self.down);
        self.output
            .backward(path, &w.out_weight, gradient, top, out_weight, out_bias, down);

        let features = self.convs.last().expect("a reader has convolutions");
        for l in (0..self.lstm.len()).rev() {
            let (below, layer) = self.lstm.split_at_mut(l);
            let input = below.last().map_or(features.output(), |b| b.output());
            let dx = layer[0].backward(path, &w.lstm[l], input, &self.down, &mut g.lstm[l], true);
            self.down.clear();
            self.down.extend_from_slice(dx);
        }

        for i in (0..self.convs.len()).rev() {
            let (before, rest) = self.convs.split_at_mut(i);
            let (layer, after) = rest.split_first_mut().expect("the layer is there");
            let x = before.last().map_or(&self.pictures[..], |b| b.output());
            let gradient = after.first().map_or(&self.down[..], |a| a.input_gradient());
            layer.backward(&w.convs[i], x, gradient, &mut g.convs[i], i > 0, &mut self.work);
        }
    }
}

/// The output layer: the scores of the classes from the states of the last LSTM layer, `x · Wᵀ + b`, and its way back. Its
/// weights are packed again for every pass, as they change after every step; the products go in their precision.
struct Output {
    forward: PackedB,
    back: PackedB,
}

impl Output {
    fn new(precision: Precision) -> Self {
        Self {
            forward: PackedB::empty(precision),
            back: PackedB::empty(precision),
        }
    }

    /// `logits` `[frames, classes]` from `x` `[frames, width]`, the weight `[classes, width]` and the bias.
    fn forward(&mut self, path: KernelPath, weight: &[f32], bias: &[f32], x: &[f32], logits: &mut [f32]) {
        let classes = bias.len();
        let width = weight.len() / classes;
        let frames = x.len() / width;
        self.forward.set(
            &Columns {
                data: weight,
                stride: width,
            },
            width,
            classes,
        );
        multiply(
            path,
            &Rows { data: x, stride: width },
            &self.forward,
            frames,
            logits,
            classes,
            false,
        );
        team::each(logits.chunks_mut(BIAS_FRAMES * classes), |_, rows| {
            rows.chunks_exact_mut(classes).for_each(|row| add_to(row, bias));
        });
    }

    /// From the gradient of the logits adds the gradients of the weight and of the bias, and writes the gradient of x.
    #[allow(clippy::too_many_arguments)]
    fn backward(
        &mut self,
        path: KernelPath,
        weight: &[f32],
        gradient: &[f32],
        x: &[f32],
        weight_gradient: &mut [f32],
        bias_gradient: &mut [f32],
        dx: &mut [f32],
    ) {
        let classes = bias_gradient.len();
        let width = weight.len() / classes;
        let frames = x.len() / width;
        let a = Columns {
            data: gradient,
            stride: classes,
        };
        multiply_long_in(
            self.back.precision(),
            path,
            &a,
            &Rows { data: x, stride: width },
            (classes, width, frames),
            weight_gradient,
            width,
        );
        self.back.set(
            &Rows {
                data: weight,
                stride: width,
            },
            classes,
            width,
        );
        let a = Rows {
            data: gradient,
            stride: classes,
        };
        multiply(path, &a, &self.back, frames, dx, width, false);
        let parts = team::each(gradient.chunks(BIAS_FRAMES * classes), |_, rows| {
            let mut sums = vec![0f32; classes];
            rows.chunks_exact(classes).for_each(|row| add_to(&mut sums, row));
            sums
        });
        parts.iter().for_each(|sums| add_to(bias_gradient, sums));
    }
}

/// The first `length` values of a memory that only grows.
fn room(memory: &mut Vec<f32>, length: usize) -> &mut [f32] {
    if memory.len() < length {
        memory.resize(length, 0.0);
    }
    &mut memory[..length]
}
