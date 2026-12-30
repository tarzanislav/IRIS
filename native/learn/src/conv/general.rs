//! Any other convolution, here the one that collapses the rows that are left into one: a single product with the matrix of
//! neighbourhoods (a row per output pixel, a column per value of its neighbourhood). That matrix never exists: it is read
//! from the map while the product packs its panels.

use super::lanes::{dispatch, Kernel, Lanes};
use super::norm::each_vector;
use super::{share, Buffer, ConvParameters, KernelPath, Level, Shared};
use crate::gemm::{multiply, multiply_long, Columns, PackA, PackB, PackedB, Rows, MR, NR};

/// The neighbourhoods of a map.
struct Neighbourhoods<'a> {
    map: &'a [f32],
    channels: usize,
    kernel: (usize, usize),
    pad: usize,
    input: &'a Level,
    output: &'a Level,
}

impl Neighbourhoods<'_> {
    /// The place in the map of the pixel under a tap of an output pixel (line, y, x); none in the padding.
    #[inline(always)]
    fn source(&self, (line, y, x): (usize, usize, usize), tap: usize) -> Option<usize> {
        let y = (y + tap / self.kernel.1).wrapping_sub(self.pad);
        let x = (x + tap % self.kernel.1).wrapping_sub(self.pad);
        let inside = y < self.input.height() && x < self.input.widths()[line];
        inside.then(|| self.input.pixel(line, y, x))
    }

    /// Calls `work` for every run of the neighbourhood values `from .. from + count` under one tap: the tap, the first
    /// channel, the length and how many values were before.
    #[inline(always)]
    fn runs(&self, from: usize, count: usize, mut work: impl FnMut(usize, usize, usize, usize)) {
        let mut done = 0;
        while done < count {
            let (tap, channel) = ((from + done) / self.channels, (from + done) % self.channels);
            let length = (self.channels - channel).min(count - done);
            work(tap, channel, length, done);
            done += length;
        }
    }
}

impl PackA for Neighbourhoods<'_> {
    fn pack(&self, target: &mut [f32], m0: usize, rows: usize, k0: usize, depth: usize) {
        let places: [_; MR] = std::array::from_fn(|i| if i < rows { self.output.place(m0 + i) } else { (0, 0, 0) });
        self.runs(k0, depth, |tap, channel, length, done| {
            let target = &mut target[done * MR..(done + length) * MR];
            let sources: [_; MR] = std::array::from_fn(|i| if i < rows { self.source(places[i], tap) } else { None });
            // mostly pixels side by side: then this is a piece of an ordinary matrix
            if let Some(first) = sources[0] {
                if (1..rows).all(|i| sources[i] == Some(first + i)) {
                    let map = Rows {
                        data: self.map,
                        stride: self.channels,
                    };
                    return PackA::pack(&map, target, first, rows, channel, length);
                }
            }
            for (i, source) in sources.into_iter().enumerate() {
                let values = source.map(|pixel| &self.map[pixel * self.channels + channel..][..length]);
                for (k, column) in target.as_chunks_mut::<MR>().0.iter_mut().enumerate() {
                    column[i] = values.map_or(0.0, |v| v[k]);
                }
            }
        });
    }
}

impl PackB for Neighbourhoods<'_> {
    fn pack(&self, target: &mut [f32], n0: usize, columns: usize, k0: usize, depth: usize) {
        for (k, row) in target.as_chunks_mut::<NR>().0.iter_mut().take(depth).enumerate() {
            let place = self.output.place(k0 + k);
            self.runs(n0, columns, |tap, channel, length, done| {
                let row = &mut row[done..done + length];
                match self.source(place, tap) {
                    Some(pixel) => row.copy_from_slice(&self.map[pixel * self.channels + channel..][..length]),
                    None => row.fill(0.0),
                }
            });
            row[columns..].fill(0.0);
        }
    }
}

/// z = the convolution of x.
pub(super) fn convolve(
    path: KernelPath,
    p: &ConvParameters,
    pad: usize,
    x: &[f32],
    level: &Level,
    conv: &Level,
    z: &mut [f32],
) {
    let neighbourhoods = Neighbourhoods {
        map: x,
        channels: p.inputs,
        kernel: p.kernel,
        pad,
        input: level,
        output: conv,
    };
    let weight = Columns {
        data: &p.weight,
        stride: p.features(),
    };
    let weight = PackedB::new(&weight, p.features(), p.outputs);
    multiply(path, &neighbourhoods, &weight, conv.pixels(), z, p.outputs, false);
}

/// Adds the gradient of the weights to `gw`, from the gradient dz of the convolution.
#[allow(clippy::too_many_arguments)]
pub(super) fn weight_gradient(
    path: KernelPath,
    p: &ConvParameters,
    pad: usize,
    x: &[f32],
    level: &Level,
    conv: &Level,
    dz: &[f32],
    gw: &mut [f32],
) {
    let neighbourhoods = Neighbourhoods {
        map: x,
        channels: p.inputs,
        kernel: p.kernel,
        pad,
        input: level,
        output: conv,
    };
    let dz = Columns {
        data: dz,
        stride: p.outputs,
    };
    let size = (p.outputs, p.features(), conv.pixels());
    multiply_long(path, &dz, &neighbourhoods, size, gw, p.features());
}

/// Writes the gradient of the input: the gradients of all neighbourhoods, each value added to the pixel it came from.
#[allow(clippy::too_many_arguments)]
pub(super) fn input_gradient(
    path: KernelPath,
    p: &ConvParameters,
    pad: usize,
    level: &Level,
    conv: &Level,
    dz: &[f32],
    dx: &mut [f32],
    gathered: &mut Buffer,
) {
    let features = p.features();
    let gathered = gathered.sized(conv.pixels() * features);
    let weight = Rows {
        data: &p.weight,
        stride: features,
    };
    let weight = PackedB::new(&weight, p.outputs, features);
    let dz = Rows {
        data: dz,
        stride: p.outputs,
    };
    multiply(path, &dz, &weight, conv.pixels(), gathered, features, false);
    let neighbourhoods = Neighbourhoods {
        map: &[],
        channels: p.inputs,
        kernel: p.kernel,
        pad,
        input: level,
        output: conv,
    };
    let (gathered, inputs) = (&*gathered, p.inputs);
    let dx = Shared::new(dx);
    share(level.widths().len(), gathered.len(), |line| {
        let (start, end) = (level.pixel(line, 0, 0), level.pixel(line + 1, 0, 0));
        // SAFETY: every line has pixels of its own
        let dx = unsafe { dx.part(start * inputs..end * inputs) };
        dx.fill(0.0);
        for pixel in conv.pixel(line, 0, 0)..conv.pixel(line + 1, 0, 0) {
            let (place, gathered) = (conv.place(pixel), &gathered[pixel * features..][..features]);
            for (tap, values) in gathered.chunks_exact(inputs).enumerate() {
                if let Some(source) = neighbourhoods.source(place, tap) {
                    let sum = &mut dx[(source - start) * inputs..][..inputs];
                    dispatch(path, Add { sum, values });
                }
            }
        }
    });
}

/// sum += values.
struct Add<'a> {
    sum: &'a mut [f32],
    values: &'a [f32],
}

impl Kernel for Add<'_> {
    #[inline(always)]
    unsafe fn run<L: Lanes>(self) {
        let count = self.sum.len().min(self.values.len());
        let (sum, values) = (self.sum.as_mut_ptr(), self.values.as_ptr());
        each_vector!(L, count, |k, n| {
            let total = L::add(L::load_first(sum.add(k), n), L::load_first(values.add(k), n));
            L::store_first(sum.add(k), total, n);
        });
    }
}
