//! The parameters of the line reader for learning, with the names, the shapes and the order of the learning files (those
//! of PyTorch). The same object holds the gradients, one for every learned tensor.

use crate::shape::OcrShape;

/// A convolution with batch normalization: its weights, the scale and the shift of the normalization, and the running
/// mean and variance, which are observed and not learned by the optimizer.
#[derive(Debug, Clone, PartialEq)]
pub struct ConvParameters {
    pub inputs: usize,
    pub outputs: usize,
    /// Height and width of the kernel.
    pub kernel: (usize, usize),
    /// `[outputs, height, width, inputs]` – the order in which neighbourhoods are gathered from a picture whose channels
    /// lie together (the files have the inputs before the height, see [`Order`]).
    pub weight: Vec<f32>,
    pub gamma: Vec<f32>,
    pub beta: Vec<f32>,
    pub mean: Vec<f32>,
    pub variance: Vec<f32>,
}

impl ConvParameters {
    /// Zeros.
    pub fn new(inputs: usize, outputs: usize, kernel: (usize, usize)) -> Self {
        let channels = || vec![0.0; outputs];
        Self {
            inputs,
            outputs,
            kernel,
            weight: vec![0.0; outputs * kernel.0 * kernel.1 * inputs],
            gamma: channels(),
            beta: channels(),
            mean: channels(),
            variance: channels(),
        }
    }

    /// Values of one gathered neighbourhood.
    pub fn features(&self) -> usize {
        self.kernel.0 * self.kernel.1 * self.inputs
    }

    fn order(&self) -> Order {
        Order::Neighbourhoods {
            taps: self.kernel.0 * self.kernel.1,
            inputs: self.inputs,
        }
    }
}

/// One direction of an LSTM layer: gates i, f, g, o as in PyTorch, with its two biases.
#[derive(Debug, Clone, PartialEq)]
pub struct LstmParameters {
    pub inputs: usize,
    pub hidden: usize,
    /// `[4 · hidden, inputs]`
    pub input_weight: Vec<f32>,
    /// `[4 · hidden, hidden]`
    pub hidden_weight: Vec<f32>,
    pub input_bias: Vec<f32>,
    pub hidden_bias: Vec<f32>,
}

impl LstmParameters {
    /// Zeros.
    pub fn new(inputs: usize, hidden: usize) -> Self {
        Self {
            inputs,
            hidden,
            input_weight: vec![0.0; 4 * hidden * inputs],
            hidden_weight: vec![0.0; 4 * hidden * hidden],
            input_bias: vec![0.0; 4 * hidden],
            hidden_bias: vec![0.0; 4 * hidden],
        }
    }
}

/// The order of the values of a tensor in memory against that of the files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Order {
    /// As in the files.
    Same,
    /// Weights of a convolution: `[outputs, taps, inputs]` in memory, `[outputs, inputs, taps]` in the files.
    Neighbourhoods { taps: usize, inputs: usize },
}

impl Order {
    /// Values of memory in the order of the files.
    pub fn to_file(self, values: &[f32]) -> Vec<f32> {
        match self {
            Self::Same => values.to_vec(),
            Self::Neighbourhoods { taps, inputs } => turned(values, taps, inputs),
        }
    }

    /// Values of a file in the order of memory.
    pub fn from_file(self, values: Vec<f32>) -> Vec<f32> {
        match self {
            Self::Same => values,
            Self::Neighbourhoods { taps, inputs } => turned(&values, inputs, taps),
        }
    }
}

/// Every matrix `[rows, columns]` of the values transposed.
fn turned(values: &[f32], rows: usize, columns: usize) -> Vec<f32> {
    let mut result = Vec::with_capacity(values.len());
    for matrix in values.chunks_exact(rows * columns) {
        for c in 0..columns {
            result.extend((0..rows).map(|r| matrix[r * columns + c]));
        }
    }
    result
}

/// What the files say of a tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tensor {
    pub name: String,
    /// The shape in the files.
    pub shape: Vec<usize>,
    pub order: Order,
}

impl Tensor {
    fn new(name: String, shape: impl Into<Vec<usize>>) -> Self {
        Self {
            name,
            shape: shape.into(),
            order: Order::Same,
        }
    }
}

/// All parameters of a line reader: the convolutions with their normalization, not folded together yet, the LSTM layers
/// and the output layer.
#[derive(Debug, Clone, PartialEq)]
pub struct OcrWeights {
    pub shape: OcrShape,
    /// The convolutions of the blocks, then the collapsing one (as high as the rows that are left, 1 wide, no padding).
    pub convs: Vec<ConvParameters>,
    /// Layers, each with its direction forward and backward.
    pub lstm: Vec<[LstmParameters; 2]>,
    /// `[classes, 2 · hidden]`
    pub out_weight: Vec<f32>,
    pub out_bias: Vec<f32>,
}

/// The learned tensors in the order of [`OcrWeights::learnable`], borrowed the given way.
macro_rules! learned_values {
    ($weights:expr, $($borrow:tt)+) => {{
        let w = $weights;
        let mut values = Vec::new();
        for c in $($borrow)+ w.convs {
            values.push($($borrow)+ c.weight[..]);
            values.push($($borrow)+ c.gamma[..]);
            values.push($($borrow)+ c.beta[..]);
        }
        for p in $($borrow)+ w.lstm {
            for p in p {
                values.push($($borrow)+ p.input_weight[..]);
                values.push($($borrow)+ p.hidden_weight[..]);
                values.push($($borrow)+ p.input_bias[..]);
                values.push($($borrow)+ p.hidden_bias[..]);
            }
        }
        values.push($($borrow)+ w.out_weight[..]);
        values.push($($borrow)+ w.out_bias[..]);
        values
    }};
}

impl OcrWeights {
    /// Zeros.
    pub fn new(shape: &OcrShape) -> Self {
        let mut convs = Vec::new();
        let mut channels = 1;
        for block in &shape.blocks {
            convs.push(ConvParameters::new(channels, block.channels, (3, 3)));
            channels = block.channels;
        }
        convs.push(ConvParameters::new(channels, shape.features, (shape.rows(), 1)));
        let lstm = (0..shape.layers).map(|layer| {
            let inputs = if layer == 0 { shape.features } else { 2 * shape.hidden };
            [(); 2].map(|()| LstmParameters::new(inputs, shape.hidden))
        });
        Self {
            convs,
            lstm: lstm.collect(),
            out_weight: vec![0.0; shape.classes() * 2 * shape.hidden],
            out_bias: vec![0.0; shape.classes()],
            shape: shape.clone(),
        }
    }

    /// New weights spread as PyTorch starts them, so that learning from the beginning goes alike: convolutions and the
    /// output layer evenly in ±1/√inputs, the LSTM in ±1/√hidden; the normalization scales by 1 and shifts by 0.
    pub fn random(shape: &OcrShape, seed: u64) -> Self {
        let mut w = Self::new(shape);
        let mut random = Random(seed);
        for c in &mut w.convs {
            let inputs = c.features();
            random.fill(&mut c.weight, inputs);
            c.gamma.fill(1.0);
            c.variance.fill(1.0);
        }
        for p in w.lstm.iter_mut().flatten() {
            for values in [
                &mut p.input_weight,
                &mut p.hidden_weight,
                &mut p.input_bias,
                &mut p.hidden_bias,
            ] {
                random.fill(values, p.hidden);
            }
        }
        random.fill(&mut w.out_weight, 2 * shape.hidden);
        random.fill(&mut w.out_bias, 2 * shape.hidden);
        w
    }

    /// The tensors the optimizer learns, in the order of the files.
    pub fn learnable(&self) -> Vec<Tensor> {
        let mut tensors = Vec::new();
        for (i, c) in self.convs.iter().enumerate() {
            tensors.push(Tensor {
                name: format!("conv.{i}.w"),
                shape: vec![c.outputs, c.inputs, c.kernel.0, c.kernel.1],
                order: c.order(),
            });
            tensors.push(Tensor::new(format!("bn.{i}.gamma"), [c.outputs]));
            tensors.push(Tensor::new(format!("bn.{i}.beta"), [c.outputs]));
        }
        for (layer, directions) in self.lstm.iter().enumerate() {
            for (p, direction) in directions.iter().zip(["fw", "bw"]) {
                let gates = 4 * p.hidden;
                let name = |part| format!("lstm.{layer}.{direction}.{part}");
                tensors.push(Tensor::new(name("ih"), [gates, p.inputs]));
                tensors.push(Tensor::new(name("hh"), [gates, p.hidden]));
                tensors.push(Tensor::new(name("bih"), [gates]));
                tensors.push(Tensor::new(name("bhh"), [gates]));
            }
        }
        let classes = self.out_bias.len();
        tensors.push(Tensor::new("out.w".into(), [classes, 2 * self.shape.hidden]));
        tensors.push(Tensor::new("out.b".into(), [classes]));
        tensors
    }

    /// The values of the learned tensors, in the order of [`OcrWeights::learnable`].
    pub fn values(&self) -> Vec<&[f32]> {
        learned_values!(self, &)
    }

    pub fn values_mut(&mut self) -> Vec<&mut [f32]> {
        learned_values!(self, &mut)
    }

    /// The running statistics of the normalizations: name and values.
    pub fn statistics(&self) -> Vec<(String, &[f32])> {
        let mut statistics = Vec::new();
        for (i, c) in self.convs.iter().enumerate() {
            statistics.push((format!("bn.{i}.mean"), &c.mean[..]));
            statistics.push((format!("bn.{i}.var"), &c.variance[..]));
        }
        statistics
    }

    pub fn statistics_mut(&mut self) -> Vec<(String, &mut [f32])> {
        let mut statistics = Vec::new();
        for (i, c) in self.convs.iter_mut().enumerate() {
            statistics.push((format!("bn.{i}.mean"), &mut c.mean[..]));
            statistics.push((format!("bn.{i}.var"), &mut c.variance[..]));
        }
        statistics
    }

    /// Sets every learned tensor to zero (of gradients, before a step).
    pub fn clear(&mut self) {
        self.values_mut().into_iter().for_each(|values| values.fill(0.0));
    }
}

/// A small generator of numbers (SplitMix64), good enough to spread the first weights.
struct Random(u64);

impl Random {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((x ^ (x >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Fills the values evenly in ±1/√inputs.
    fn fill(&mut self, values: &mut [f32], inputs: usize) {
        let bound = 1.0 / (inputs as f64).sqrt();
        values
            .iter_mut()
            .for_each(|v| *v = ((self.next() * 2.0 - 1.0) * bound) as f32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensors_and_values_belong_together() {
        let mut w = OcrWeights::random(&OcrShape::default(), 7);
        let tensors = w.learnable();
        let counts: Vec<usize> = tensors.iter().map(|t| t.shape.iter().product()).collect();
        assert_eq!(counts, w.values().iter().map(|v| v.len()).collect::<Vec<_>>());
        assert_eq!(tensors.len(), 7 * 3 + 2 * 2 * 4 + 2);
        let bound = 1.0 / 192f32.sqrt();
        let spread = |values: &[f32]| values.iter().fold((0f32, 0f32), |(l, h), &v| (l.min(v), h.max(v)));
        let (low, high) = spread(&w.lstm[1][0].input_weight);
        assert!(low >= -bound && high <= bound && high - low > 1.9 * bound);
        w.clear();
        assert!(w.values().iter().all(|v| v.iter().all(|&v| v == 0.0)));
        assert_eq!(w.convs[0].variance[0], 1.0, "statistics stay");
    }

    #[test]
    fn weights_turn_there_and_back() {
        let c = ConvParameters::new(5, 2, (3, 2));
        let values: Vec<f32> = (0..c.weight.len()).map(|i| i as f32).collect();
        let file = c.order().to_file(&values);
        // output 1, row 2, column 1, input 3
        assert_eq!(values[((3 + 2) * 2 + 1) * 5 + 3], file[((5 + 3) * 3 + 2) * 2 + 1]);
        assert_eq!(c.order().from_file(file), values);
    }
}
