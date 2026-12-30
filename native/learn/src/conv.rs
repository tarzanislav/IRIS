//! The convolution blocks of the line reader for learning, as `ConvLayer.cs`: convolution without bias, batch
//! normalization, ReLU and maybe max-pooling – there with what the way back needs, and back to the gradients of the
//! weights and of the input.
//!
//! There are three ways to compute a convolution: the 3 × 3 ones by Winograd's filtering ([`winograd`]), the first one
//! straight from the picture without ever keeping its map ([`first`]) and any other as one product of matrices
//! ([`general`]). What follows the convolution is in [`norm`].

mod buffer;
mod first;
mod general;
mod lanes;
mod norm;
mod winograd;

#[cfg(test)]
mod tests;

use iris_core::kernels::KernelPath;

use crate::clock::clocked;
use crate::weights::ConvParameters;

pub use buffer::Buffer;
pub(crate) use buffer::{share, with_scratch, Shared};
pub(crate) use lanes::{dispatch, Kernel, Lanes};
pub use winograd::Workspace;

use norm::{Back, Normal};

/// Added to a variance before its square root is taken.
pub const EPSILON: f32 = 1e-5;
/// How much of the statistics of a batch goes into the running ones.
pub const MOMENTUM: f32 = 0.1;

/// The lines of a batch at one size: every line has the same height and its own width, its pixels lie row after row and
/// line after line, and a pixel has all its channels together – so a batch is one matrix for the products.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Level {
    height: usize,
    widths: Vec<usize>,
    /// the first pixel of every line, and the count of all pixels
    offsets: Vec<usize>,
}

impl Level {
    pub fn new(height: usize, widths: impl IntoIterator<Item = usize>) -> Self {
        let mut level = Self {
            height,
            ..Self::default()
        };
        let mut pixels = 0;
        for width in widths {
            level.widths.push(width);
            level.offsets.push(pixels);
            pixels += height * width;
        }
        level.offsets.push(pixels);
        level
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn widths(&self) -> &[usize] {
        &self.widths
    }

    pub fn pixels(&self) -> usize {
        self.pixel(self.widths.len(), 0, 0)
    }

    /// The number of a pixel of a line; of the line after the last one the count of all pixels.
    #[inline(always)]
    pub fn pixel(&self, line: usize, y: usize, x: usize) -> usize {
        match self.widths.get(line) {
            Some(width) => self.offsets[line] + y * width + x,
            None => self.offsets.last().copied().unwrap_or(0),
        }
    }

    /// Line, row and column of a pixel.
    fn place(&self, pixel: usize) -> (usize, usize, usize) {
        let line = self.offsets.partition_point(|&first| first <= pixel) - 1;
        let (local, width) = (pixel - self.offsets[line], self.widths[line]);
        (line, local / width, local % width)
    }

    /// Rows of all lines.
    fn rows(&self) -> usize {
        self.height * self.widths.len()
    }

    /// The line of one of [`Level::rows`] and its row in it.
    fn row(&self, row: usize) -> (usize, usize) {
        (row / self.height, row % self.height)
    }
}

/// How a layer computes its convolution.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Way {
    First,
    Winograd,
    General,
}

/// One block. It keeps its output and – except for the first one – its convolution for the way back; the input stays with
/// its owner, who gives it again.
pub struct ConvLayer {
    path: KernelPath,
    pad: usize,
    pool: (usize, usize),
    way: Way,
    input: Level,
    conv: Level,
    out: Level,
    z: Buffer,
    output: Buffer,
    input_gradient: Buffer,
    /// the turned filters of Winograd's way, from the way there for the way back
    filters: Buffer,
    normal: Normal,
    /// the sums of the picture for the gradient of the first convolution
    neighbours: Option<first::Neighbours>,
}

impl ConvLayer {
    /// A layer for parameters of these sizes, padded with `pad` zeros at every side, with a pooling of height × width.
    pub fn new(path: KernelPath, p: &ConvParameters, pad: usize, pool: (usize, usize)) -> Self {
        assert!(
            pool.0 >= 1 && pool.1 >= 1,
            "a window of the pooling has at least one value"
        );
        let way = if first::fits(p, pad, pool) {
            Way::First
        } else if winograd::fits(p, pad, pool) {
            Way::Winograd
        } else {
            Way::General
        };
        Self::with_way(path, pad, pool, way)
    }

    fn with_way(path: KernelPath, pad: usize, pool: (usize, usize), way: Way) -> Self {
        Self {
            path,
            pad,
            pool,
            way,
            input: Level::default(),
            conv: Level::default(),
            out: Level::default(),
            z: Buffer::default(),
            output: Buffer::default(),
            input_gradient: Buffer::default(),
            filters: Buffer::default(),
            normal: Normal::default(),
            neighbours: None,
        }
    }

    /// The lines after the block.
    pub fn out(&self) -> &Level {
        &self.out
    }

    /// The output of the last pass, [`ConvLayer::out`] pixels × outputs.
    pub fn output(&self) -> &[f32] {
        &self.output
    }

    /// The gradient of the input from the last [`ConvLayer::backward`] that was asked for it.
    pub fn input_gradient(&self) -> &[f32] {
        &self.input_gradient
    }

    /// Bytes of memory the layer holds.
    pub fn bytes(&self) -> usize {
        self.z.bytes() + self.output.bytes() + self.input_gradient.bytes() + self.filters.bytes()
    }

    /// Forward in learning: x has the pixels of `level` × inputs. Normalizes by the statistics of the batch (all pixels of
    /// all lines) and moves the running ones.
    pub fn learn(&mut self, p: &mut ConvParameters, x: &[f32], level: &Level, work: &mut Workspace) {
        clocked!("conv forward", self.learn_timed(p, x, level, work))
    }

    fn learn_timed(&mut self, p: &mut ConvParameters, x: &[f32], level: &Level, work: &mut Workspace) {
        self.neighbours = (self.way == Way::First).then(|| first::Neighbours::new(x, level));
        self.set_levels(p, x, level);
        let moments = match &self.neighbours {
            Some(neighbours) => neighbours.moments(&p.weight),
            None => {
                let gathered = self.convolve(p, x, true, work);
                let of = || clocked!("conv moments", norm::Moments::of(self.path, &self.z, &p.mean));
                gathered.unwrap_or_else(of)
            }
        };
        self.normal.learn(p, &moments);
        self.activate(p, x);
    }

    /// Forward in use: normalizes by the running statistics. There is no way back from it.
    pub fn read(&mut self, p: &ConvParameters, x: &[f32], level: &Level, work: &mut Workspace) {
        self.neighbours = None;
        self.set_levels(p, x, level);
        self.convolve(p, x, false, work);
        self.normal.read(p);
        self.activate(p, x);
    }

    fn set_levels(&mut self, p: &ConvParameters, x: &[f32], level: &Level) {
        assert_eq!(x.len(), level.pixels() * p.inputs, "the size of the input");
        let after = |size: usize, kernel: usize| (size + 2 * self.pad + 1).saturating_sub(kernel);
        let conv = Level::new(
            after(level.height, p.kernel.0),
            level.widths.iter().map(|&width| after(width, p.kernel.1)),
        );
        let widths = conv.widths.iter().map(|width| width / self.pool.1);
        self.out = Level::new(conv.height / self.pool.0, widths);
        (self.input, self.conv) = (level.clone(), conv);
    }

    /// The convolution into z (the first layer has none), and its moments if the way there gathers them.
    fn convolve(
        &mut self,
        p: &ConvParameters,
        x: &[f32],
        learning: bool,
        work: &mut Workspace,
    ) -> Option<norm::Moments> {
        let z = match self.way {
            Way::First => return None,
            _ => self.z.sized(self.conv.pixels() * p.outputs),
        };
        if self.way == Way::Winograd {
            let filters = &mut self.filters;
            return winograd::convolve(self.path, p, x, &self.conv, z, learning, filters, work);
        }
        clocked!(
            "general",
            general::convolve(self.path, p, self.pad, x, &self.input, &self.conv, z)
        );
        None
    }

    fn activate(&mut self, p: &ConvParameters, x: &[f32]) {
        let output = self.output.sized(self.out.pixels() * p.outputs);
        let (path, normal, pool, conv) = (self.path, &self.normal, self.pool, &self.conv);
        if self.way == Way::First {
            clocked!(
                "first forward",
                first::forward(path, p, x, conv, normal, pool, &self.out, output)
            );
        } else {
            clocked!(
                "conv activate",
                norm::activate(path, normal, pool, &self.z, conv, &self.out, output)
            );
        }
    }

    /// Backward after [`ConvLayer::learn`] with the same x: from the gradient of the output adds the gradients of the
    /// parameters to `g`, and works out the gradient of the input when asked for it. The first convolution has none to
    /// give: nothing is learned before it.
    pub fn backward(
        &mut self,
        p: &ConvParameters,
        x: &[f32],
        gradient: &[f32],
        g: &mut ConvParameters,
        input_gradient: bool,
        work: &mut Workspace,
    ) {
        clocked!(
            "conv backward",
            self.backward_timed(p, x, gradient, g, input_gradient, work)
        )
    }

    fn backward_timed(
        &mut self,
        p: &ConvParameters,
        x: &[f32],
        gradient: &[f32],
        g: &mut ConvParameters,
        input_gradient: bool,
        work: &mut Workspace,
    ) {
        assert_eq!(x.len(), self.input.pixels() * p.inputs, "the size of the input");
        assert_eq!(
            gradient.len(),
            self.out.pixels() * p.outputs,
            "the size of the gradient"
        );
        let (path, conv, normal) = (self.path, &self.conv, &self.normal);
        if self.way == Way::First {
            assert!(
                !input_gradient,
                "the first convolution gives no gradient of the picture"
            );
            let neighbours = self.neighbours.as_ref().expect("backward follows learn");
            clocked!("first backward", {
                first::backward(path, p, x, conv, neighbours, normal, self.pool, &self.out, gradient, g)
            });
            return;
        }
        let back = Back {
            path,
            normal,
            pool: self.pool,
            conv,
            out: &self.out,
            z: &self.z,
            output: &self.output,
            gradient,
        };
        let sums = clocked!("conv back sums", back.sums(&p.beta));
        let slopes = normal.slopes(&sums, conv.pixels(), g);
        let dx = input_gradient.then(|| self.input_gradient.sized(x.len()));
        if self.way == Way::Winograd {
            let filters = &mut self.filters;
            winograd::backward(path, p, x, &back, &slopes, &mut g.weight, dx, filters, work);
            return;
        }
        clocked!("general back", {
            let mut dz = Buffer::default();
            let dz = dz.sized(self.z.len());
            back.whole(&slopes, dz);
            general::weight_gradient(path, p, self.pad, x, &self.input, conv, dz, &mut g.weight);
            if let Some(dx) = dx {
                general::input_gradient(path, p, self.pad, &self.input, conv, dz, dx, work.gathered());
            }
        })
    }
}
