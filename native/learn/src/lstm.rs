//! A bidirectional LSTM layer for learning (gates i, f, g, o, two biases – exactly PyTorch's LSTM), as `LstmLayer.cs`.
//! Every line runs over its own frames only, like a packed sequence in PyTorch and like the reader: the backward direction
//! starts at the real end of each line.
//!
//! The work is cut into [`Run`]s: one direction over a [`GROUP`] of neighbouring lines. A run keeps its frames in the order
//! in which it computes them – step after step, in each the lines still running, the longest first – and goes through them
//! in blocks that stay in the cache: the input part of the gates of a block is one product, every step then adds the part
//! of the state before right to its rows and turns them into gates in place; on the way back the gradients of the weights
//! and of the input are products over the rows of the same block. Nothing is copied between these. The team takes the runs
//! by turns, a block at a time and the longest first ([`by_turns`]), so fast and slow cores finish together.
//!
//! What the way back needs of a cell are not its gates but products of them that are known on the way forward
//! ([`cell`]); they take the place of the gates, and the gradients of the gates later take theirs. The way back so has
//! no e^x and touches half the memory.

use std::ops::Range;
use std::sync::{Mutex, PoisonError};

use iris_core::kernels::{add_to, KernelPath};
use iris_core::team;

use crate::gemm::{interleave, long_part, multiply, Columns, PackA, PackB, PackedB, Precision, Rows, KC, MC, MR, NR};
use crate::lanes::{kernel, Register, Unit};

/// Lines of one run. Three fill the registers of the narrow kernels, so a run of so few costs no more than a wider one, and
/// there are enough runs for the threads of new computers. The gradients of the weights are summed run by run, so this
/// number belongs to the result.
const GROUP: usize = 3;

/// One direction of a layer – its weights, or their gradients (the order of PyTorch, gates i, f, g, o).
#[derive(Clone, Debug, PartialEq)]
pub struct LstmParameters {
    pub inputs: usize,
    pub hidden: usize,
    /// `[4 · hidden, inputs]`
    pub input_weight: Vec<f32>,
    /// `[4 · hidden, hidden]`
    pub hidden_weight: Vec<f32>,
    /// `[4 · hidden]`
    pub input_bias: Vec<f32>,
    /// `[4 · hidden]`
    pub hidden_bias: Vec<f32>,
}

impl LstmParameters {
    /// All zeros.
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

/// The frames of the lines of a batch, one line after another, from the longest line to the shortest – so at every step the
/// lines still running are the first ones.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sequences {
    frames: Vec<usize>,
    total: usize,
}

impl Sequences {
    /// `frames[i]` = how many frames the line i has.
    pub fn new(frames: Vec<usize>) -> Self {
        assert!(
            frames.is_sorted_by(|a, b| a >= b),
            "the lines of a batch go from the longest to the shortest"
        );
        let total = frames.iter().sum();
        Self { frames, total }
    }

    /// Frames of each line.
    pub fn frames(&self) -> &[usize] {
        &self.frames
    }

    /// Frames of all the lines.
    pub fn total(&self) -> usize {
        self.total
    }
}

/// The weights of one direction packed for the products of the way forward and of the way back, in the precision of the
/// layer; the gradients of the weights take it too.
#[derive(Default)]
struct Packed {
    input: PackedB,
    hidden: PackedB,
    input_back: PackedB,
    hidden_back: PackedB,
}

impl Packed {
    fn new(precision: Precision) -> Self {
        Self {
            input: PackedB::empty(precision),
            hidden: PackedB::empty(precision),
            input_back: PackedB::empty(precision),
            hidden_back: PackedB::empty(precision),
        }
    }

    fn precision(&self) -> Precision {
        self.input.precision()
    }
}

/// The layer: its memory, used again for every batch. The weights stay outside, with the optimizer. Its products – of the
/// input, of the state before, of the gradients – go in its [`Precision`]; the cells, the states and the sums of the
/// biases always in floats.
#[derive(Default)]
pub struct LstmLayer {
    sequences: Sequences,
    packed: [Packed; 2],
    /// forward and backward direction of the first group of lines, then of the next one …
    runs: Vec<Run>,
    output: Vec<f32>,
    input_gradient: Vec<f32>,
}

impl LstmLayer {
    pub fn new() -> Self {
        Self::default()
    }

    /// A layer whose products go in the given precision.
    pub fn new_in(precision: Precision) -> Self {
        Self {
            packed: [Packed::new(precision), Packed::new(precision)],
            ..Self::default()
        }
    }

    pub fn precision(&self) -> Precision {
        self.packed[0].precision()
    }

    /// The states h of every frame, `[frames, 2 · hidden]`, the forward direction and then the backward one, from the
    /// `input` `[frames, inputs]`; `p` has the weights of the two directions.
    pub fn forward(&mut self, path: KernelPath, p: &[LstmParameters; 2], input: &[f32], lines: &Sequences) -> &[f32] {
        let (inputs, hidden) = (p[0].inputs, p[0].hidden);
        assert_eq!((inputs, hidden), (p[1].inputs, p[1].hidden));
        assert_eq!(input.len(), lines.total * inputs, "input: frames × inputs");
        let gates = 4 * hidden;
        let packs = self.packed.iter_mut().zip(p);
        let packs = packs.flat_map(|(to, p)| {
            [
                (&mut to.input, &p.input_weight, inputs),
                (&mut to.hidden, &p.hidden_weight, hidden),
            ]
        });
        team::each(packs, |_, (to, data, stride)| {
            to.set(&Columns { data, stride }, stride, gates);
        });

        if self.sequences != *lines {
            self.sequences.clone_from(lines);
            self.runs
                .resize_with(2 * lines.frames.len().div_ceil(GROUP), Run::default);
            let mut first = 0;
            for (runs, lines) in self
                .runs
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(lines.frames.chunks(GROUP))
            {
                runs[0].plan(lines, first, false);
                runs[1].plan(lines, first, true);
                first += lines.iter().sum::<usize>();
            }
        }
        let packed = &self.packed;
        let bias = p.each_ref().map(|p| -> Vec<f32> {
            let both = p.input_bias.iter().zip(&p.hidden_bias);
            both.map(|(a, b)| a + b).collect()
        });
        self.runs.iter_mut().for_each(|run| run.start_forward(hidden));
        by_turns(&mut self.runs, |i, run| {
            run.forward(path, &packed[i % 2], &bias[i % 2], input, inputs);
        });

        // the states back to the order of the lines, both directions side by side
        let output = room(&mut self.output, lines.total * 2 * hidden);
        let runs = &self.runs;
        team::each(by_line(output, lines, 2 * hidden), |line, output| {
            for d in 0..2 {
                let run = &runs[line / GROUP * 2 + d];
                for (row, output) in run.rows_of(line % GROUP).zip(output.chunks_exact_mut(2 * hidden)) {
                    output[d * hidden..][..hidden].copy_from_slice(&run.hidden[row * hidden..][..hidden]);
                }
            }
        });
        output
    }

    /// What the last [`Self::forward`] gave.
    pub fn output(&self) -> &[f32] {
        &self.output[..self.runs.first().map_or(0, |r| 2 * r.width) * self.sequences.total]
    }

    /// The way back from the gradient of the output: adds to the gradients of the weights in `g` and returns the gradient of
    /// the input (empty when `with_input` is false). Once after each [`Self::forward`], with the same weights and input.
    pub fn backward(
        &mut self,
        path: KernelPath,
        p: &[LstmParameters; 2],
        input: &[f32],
        gradient: &[f32],
        g: &mut [LstmParameters; 2],
        with_input: bool,
    ) -> &[f32] {
        let (inputs, hidden) = (p[0].inputs, p[0].hidden);
        let (gates, total) = (4 * hidden, self.sequences.total);
        assert_eq!(input.len(), total * inputs, "input: frames × inputs");
        assert_eq!(gradient.len(), total * 2 * hidden, "gradient: frames × 2 · hidden");
        assert!(g.iter().all(|g| (g.inputs, g.hidden) == (inputs, hidden)));
        assert!(
            self.runs.iter().all(|r| r.ready),
            "the way back goes once after a way forward"
        );
        let packs = self.packed.iter_mut().zip(p);
        let packs = packs.flat_map(|(to, p)| {
            [
                (&mut to.hidden_back, &p.hidden_weight, hidden),
                (&mut to.input_back, &p.input_weight, inputs),
            ]
        });
        team::each(packs, |_, (to, data, stride)| {
            to.set(&Rows { data, stride }, gates, stride);
        });
        let packed = &self.packed;
        self.runs
            .iter_mut()
            .for_each(|run| run.start_backward(inputs, with_input));
        by_turns(&mut self.runs, |i, run| {
            run.backward(path, &packed[i % 2], input, inputs, gradient, with_input);
        });

        for (d, g) in g.iter_mut().enumerate() {
            let runs = || self.runs.iter().skip(d).step_by(2);
            // by rows of a gate, the runs in their order
            let parts = g.input_weight.chunks_mut(MR * NR * inputs);
            let parts = parts.zip(g.hidden_weight.chunks_mut(MR * NR * hidden));
            team::each(parts, |part, (input, hidden_part)| {
                for run in runs() {
                    let sums = run.gradient[part * MR * NR * (inputs + hidden)..].chunks_exact(inputs + hidden);
                    let rows = input.chunks_exact_mut(inputs).zip(hidden_part.chunks_exact_mut(hidden));
                    for ((input, hidden), sums) in rows.zip(sums) {
                        add_to(input, &sums[..inputs]);
                        add_to(hidden, &sums[inputs..]);
                    }
                }
            });
            for (k, (a, b)) in g.input_bias.iter_mut().zip(&mut g.hidden_bias).enumerate() {
                let sum = runs().map(|r| r.bias[k]).sum::<f64>() as f32;
                *a += sum;
                *b += sum;
            }
        }
        if !with_input {
            return &[];
        }
        let dx = room(&mut self.input_gradient, total * inputs);
        let runs = &self.runs;
        team::each(by_line(dx, &self.sequences, inputs), |line, dx| {
            let [forward, backward] = [0, 1].map(|d| &runs[line / GROUP * 2 + d]);
            let rows = forward.rows_of(line % GROUP).zip(backward.rows_of(line % GROUP));
            for ((a, b), dx) in rows.zip(dx.chunks_exact_mut(inputs)) {
                let [a, b] =
                    [(forward, a), (backward, b)].map(|(run, row)| &run.input_gradient[row * inputs..][..inputs]);
                dx.iter_mut().zip(a.iter().zip(b)).for_each(|(dx, (a, b))| *dx = a + b);
            }
        });
        dx
    }
}

/// The first `length` values of a memory that only grows.
fn room(memory: &mut Vec<f32>, length: usize) -> &mut [f32] {
    if memory.len() < length {
        memory.resize(length, 0.0);
    }
    &mut memory[..length]
}

/// The values of each line (`width` of a frame).
fn by_line<'a>(mut values: &'a mut [f32], lines: &'a Sequences, width: usize) -> impl Iterator<Item = &'a mut [f32]> {
    lines.frames.iter().map(move |frames| {
        let (line, rest) = std::mem::take(&mut values).split_at_mut(frames * width);
        values = rest;
        line
    })
}

/// One direction over a group of lines. A row is one frame of one line, in the order of computing: the rows of the step t
/// are `steps[t] .. steps[t + 1]`, one for each line that still runs.
#[derive(Default)]
struct Run {
    /// frames of the lines
    lines: Vec<usize>,
    backward: bool,
    steps: Vec<usize>,
    /// which frame of the batch a row reads
    frames: Vec<usize>,
    /// the row of the same line one step before
    before: Vec<Option<usize>>,

    /// hidden size
    width: usize,
    /// `[rows, 4 · width]`: the gates before activation, then what [`cell`] leaves for the way back, then the gradient of
    /// the gates
    gates: Vec<f32>,
    /// h, `[rows, width]`
    hidden: Vec<f32>,
    /// how much of the gradient of c goes to the step before (the forget gate) and how much of that of h goes to c
    keep: Vec<f32>,
    open: Vec<f32>,
    /// c on the way forward, the gradients of c and h on the way back, `[lines, width]`
    cells: Vec<f32>,
    states: Vec<f32>,
    /// gradient of the weights, `[4 · width, inputs + width]`, and of the biases
    gradient: Vec<f32>,
    bias: Vec<f64>,
    /// `[rows, inputs]`
    input_gradient: Vec<f32>,
    /// the memory above is from a way forward
    ready: bool,
    /// rows still to do (twice on the way back), and those whose gradients wait for a turn
    left: usize,
    open_block: Option<Range<usize>>,
}

impl Run {
    /// The order of rows for these lines, the first of which starts at the frame `first`.
    fn plan(&mut self, lines: &[usize], first: usize, backward: bool) {
        (self.lines, self.backward) = (lines.to_vec(), backward);
        let offsets = lines
            .iter()
            .scan(first, |next, frames| Some(std::mem::replace(next, *next + frames)));
        let offsets: Vec<usize> = offsets.collect();
        self.steps = vec![0];
        self.frames.clear();
        self.before.clear();
        for step in 0..lines.first().copied().unwrap_or(0) {
            let running = lines.partition_point(|&frames| frames > step);
            for (line, (offset, frames)) in offsets.iter().zip(lines).take(running).enumerate() {
                self.frames
                    .push(offset + if backward { frames - 1 - step } else { step });
                self.before.push(step.checked_sub(1).map(|b| self.steps[b] + line));
            }
            self.steps.push(self.frames.len());
        }
    }

    /// The rows of a line in the order of its frames.
    fn rows_of(&self, line: usize) -> impl Iterator<Item = usize> + '_ {
        let frames = self.lines[line];
        (0..frames).map(move |frame| self.steps[if self.backward { frames - 1 - frame } else { frame }] + line)
    }

    /// Makes the memory ready for the way forward.
    fn start_forward(&mut self, h: usize) {
        let rows = self.frames.len();
        (self.width, self.ready, self.left) = (h, true, rows);
        room(&mut self.gates, rows * 4 * h);
        for states in [&mut self.hidden, &mut self.keep, &mut self.open] {
            room(states, rows * h);
        }
        room(&mut self.cells, self.lines.len() * h).fill(0.0);
    }

    /// One block of steps of the way forward.
    fn forward(&mut self, path: KernelPath, w: &Packed, bias: &[f32], input: &[f32], inputs: usize) {
        let (h, g4, steps) = (self.width, 4 * self.width, &self.steps);
        let from = self.frames.len() - self.left;
        let block = block_from(steps, steps.partition_point(|&row| row < from), MC);
        let to = steps[block.end];
        self.left = self.frames.len() - to;
        // the input part of all the gates of the block: they stay in the cache until the steps below finish them
        let x = Picked {
            data: input,
            stride: inputs,
            rows: &self.frames[from..to],
        };
        multiply(path, &x, &w.input, to - from, &mut self.gates[from * g4..], g4, false);
        let unit = Unit::new(path);
        for t in block {
            let (from, to) = (steps[t], steps[t + 1]);
            if t > 0 {
                let before = Rows {
                    data: &self.hidden[steps[t - 1] * h..],
                    stride: h,
                };
                multiply(
                    path,
                    &before,
                    &w.hidden,
                    to - from,
                    &mut self.gates[from * g4..],
                    g4,
                    true,
                );
            }
            for (line, row) in (from..to).enumerate() {
                let own = row * h..(row + 1) * h;
                Cell {
                    gates: &mut self.gates[row * g4..(row + 1) * g4],
                    c: &mut self.cells[line * h..(line + 1) * h],
                    h: &mut self.hidden[own.clone()],
                    keep: &mut self.keep[own.clone()],
                    open: &mut self.open[own],
                }
                .forward(unit, bias);
            }
        }
    }

    /// Makes the memory ready for the way back.
    fn start_backward(&mut self, inputs: usize, with_input: bool) {
        let (h, rows) = (self.width, self.frames.len());
        // a block goes back twice: through its steps, then into the gradients of the weights
        (self.ready, self.left, self.open_block) = (false, 2 * rows, None);
        room(&mut self.states, self.lines.len() * h);
        room(&mut self.cells, self.lines.len() * h).fill(0.0);
        room(&mut self.gradient, 4 * h * (inputs + h));
        room(&mut self.input_gradient, if with_input { rows * inputs } else { 0 });
        self.bias.clear();
        self.bias.resize(4 * h, 0.0);
    }

    /// One turn of the way back: the steps of a block, or the gradients of the weights from the block done before.
    fn backward(
        &mut self,
        path: KernelPath,
        w: &Packed,
        input: &[f32],
        inputs: usize,
        gradient: &[f32],
        with_input: bool,
    ) {
        let (h, g4, rows) = (self.width, 4 * self.width, self.frames.len());
        if let Some(block) = self.open_block.take() {
            self.left -= block.len();
            let read = Read {
                input: Picked {
                    data: input,
                    stride: inputs,
                    rows: &self.frames,
                },
                hidden: Rows {
                    data: &self.hidden,
                    stride: h,
                },
                before: &self.before,
            };
            let dz = Columns {
                data: &self.gates,
                stride: g4,
            };
            let more = block.end < rows;
            return long_part(
                w.precision(),
                path,
                &dz,
                &read,
                (g4, inputs + h),
                block,
                &mut self.gradient,
                inputs + h,
                more,
            );
        }
        let steps = &self.steps;
        let block = block_to(steps, steps.partition_point(|&row| row < self.left / 2), KC);
        let (first, last) = (steps[block.start], steps[block.end]);
        self.left -= last - first;
        let side = if self.backward { h } else { 0 };
        let unit = Unit::new(path);
        // the bias is summed in float inside a block and in double between them
        let mut bias = vec![0f32; g4];
        for t in block.rev() {
            let (from, to) = (steps[t], steps[t + 1]);
            for (state, frame) in self.states.chunks_exact_mut(h).zip(&self.frames[from..to]) {
                state.copy_from_slice(&gradient[frame * 2 * h + side..][..h]);
            }
            if let Some(&end) = steps.get(t + 2) {
                // what the step after gives to h of this one: dz · W
                let after = Rows {
                    data: &self.gates[to * g4..],
                    stride: g4,
                };
                multiply(path, &after, &w.hidden_back, end - to, &mut self.states, h, true);
            }
            for (line, row) in (from..to).enumerate() {
                let own = row * h..(row + 1) * h;
                Cell {
                    gates: &mut self.gates[row * g4..(row + 1) * g4],
                    c: &mut self.cells[line * h..(line + 1) * h],
                    h: &mut self.states[line * h..(line + 1) * h],
                    keep: &mut self.keep[own.clone()],
                    open: &mut self.open[own],
                }
                .backward(unit, &mut bias);
            }
        }
        for (sum, part) in self.bias.iter_mut().zip(bias) {
            *sum += f64::from(part);
        }
        if with_input {
            let dz = Rows {
                data: &self.gates[first * g4..],
                stride: g4,
            };
            let dx = &mut self.input_gradient[first * inputs..];
            multiply(path, &dz, &w.input_back, last - first, dx, inputs, false);
        }
        self.open_block = Some(first..last);
    }
}

/// Lets the team work on the runs in turns until none has any rows left: who is free takes the run with the most work
/// before it and does one block of it. So the long lines are never left to the end, a slow core holds nobody up for longer
/// than a block, and what comes out does not depend on who did what.
fn by_turns(runs: &mut [Run], turn: impl Fn(usize, &mut Run) + Sync) {
    let count = runs.len();
    if !team::has_team() {
        for (i, run) in runs.iter_mut().enumerate() {
            while run.left > 0 {
                turn(i, run);
            }
        }
        return;
    }
    let waiting = Mutex::new(runs.iter_mut().enumerate().collect::<Vec<_>>());
    let lock = || waiting.lock().unwrap_or_else(PoisonError::into_inner);
    let next = || {
        let mut waiting = lock();
        let longest = (0..waiting.len()).max_by_key(|&i| waiting[i].1.left)?;
        Some(waiting.swap_remove(longest))
    };
    team::run(count, &|_| {
        while let Some((i, run)) = next() {
            if run.left > 0 {
                turn(i, run);
                lock().push((i, run));
            }
        }
    });
}

/// The steps from `start` on that have at most `most` rows together (at least one step).
fn block_from(steps: &[usize], start: usize, most: usize) -> Range<usize> {
    let end = steps.partition_point(|&row| row <= steps[start] + most) - 1;
    start..end.max(start + 1)
}

/// The same for the steps before `end`.
fn block_to(steps: &[usize], end: usize, most: usize) -> Range<usize> {
    let start = steps.partition_point(|&row| row + most < steps[end]);
    start.min(end - 1)..end
}

/// Rows of a matrix picked in any order.
#[derive(Clone, Copy)]
struct Picked<'a> {
    data: &'a [f32],
    stride: usize,
    rows: &'a [usize],
}

impl PackA for Picked<'_> {
    fn pack(&self, target: &mut [f32], m0: usize, rows: usize, k0: usize, depth: usize) {
        let sources: [&[f32]; MR] = std::array::from_fn(|i| {
            let start = self.rows[m0 + i.min(rows - 1)] * self.stride + k0;
            &self.data[start..start + depth]
        });
        interleave::<MR>(target, &sources[..rows], depth);
    }
}

/// What the gates read at every row: the input of the frame and h of the step before, side by side.
struct Read<'a> {
    input: Picked<'a>,
    hidden: Rows<'a>,
    before: &'a [Option<usize>],
}

impl PackB for Read<'_> {
    fn pack(&self, target: &mut [f32], n0: usize, columns: usize, k0: usize, depth: usize) {
        let inputs = self.input.stride;
        // columns of this panel that come from the input
        let from_input = inputs.saturating_sub(n0).min(columns);
        for (k, row) in (k0..k0 + depth).zip(target.as_chunks_mut::<NR>().0.iter_mut()) {
            row[columns..].fill(0.0);
            let (x, h) = row[..columns].split_at_mut(from_input);
            if !x.is_empty() {
                x.copy_from_slice(&self.input.data[self.input.rows[k] * inputs + n0..][..x.len()]);
            }
            if !h.is_empty() {
                let column = n0 + from_input - inputs;
                match self.before[k] {
                    Some(before) => {
                        h.copy_from_slice(&self.hidden.data[before * self.hidden.stride + column..][..h.len()]);
                    }
                    None => h.fill(0.0),
                }
            }
        }
    }
}

/// One frame of one line: the gates (four times the width of the others) and the states.
struct Cell<'a> {
    gates: &'a mut [f32],
    c: &'a mut [f32],
    h: &'a mut [f32],
    keep: &'a mut [f32],
    open: &'a mut [f32],
}

impl Cell<'_> {
    fn forward(self, unit: Unit, bias: &[f32]) {
        let width = self.width();
        assert_eq!(bias.len(), 4 * width);
        let (gates, c, h) = (self.gates.as_mut_ptr(), self.c.as_mut_ptr(), self.h.as_mut_ptr());
        let (keep, open) = (self.keep.as_mut_ptr(), self.open.as_mut_ptr());
        // SAFETY: the unit is one of this processor, the lengths are checked
        unsafe { cell(unit, width, bias.as_ptr(), gates, c, h, keep, open) }
    }

    fn backward(self, unit: Unit, bias: &mut [f32]) {
        let width = self.width();
        assert_eq!(bias.len(), 4 * width);
        let (gates, c, h) = (self.gates.as_mut_ptr(), self.c.as_mut_ptr(), self.h.as_ptr());
        let (keep, open) = (self.keep.as_ptr(), self.open.as_ptr());
        // SAFETY: as above
        unsafe { cell_back(unit, width, bias.as_mut_ptr(), gates, c, h, keep, open) }
    }

    fn width(&self) -> usize {
        let width = self.c.len();
        assert_eq!(self.gates.len(), 4 * width);
        assert!([self.h.len(), self.keep.len(), self.open.len()] == [width; 3]);
        width
    }
}

kernel! {
    /// The way forward through a cell: c' = f · c + i · g, h = o · tanh c'. In the place of the gates before activation it
    /// leaves what their gradients are multiples of: g · i(1 − i), c · f(1 − f), i · (1 − g²) of the gradient of c' and
    /// tanh c' · o(1 − o) of that of h; `keep` = f and `open` = o · (1 − tanh² c') carry the gradients on to c and from h
    /// to c'.
    ///
    /// # Safety
    /// The unit is one of this processor; `bias` and `gates` have 4 · width values, the others width.
    cell = cell_on(width: usize, bias: *const f32, gates: *mut f32, c: *mut f32, h: *mut f32, keep: *mut f32, open: *mut f32)
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn cell_on<R: Register>(
    width: usize,
    bias: *const f32,
    gates: *mut f32,
    c: *mut f32,
    h: *mut f32,
    keep: *mut f32,
    open: *mut f32,
) {
    let one = R::splat(1.0);
    for k in (0..width).step_by(R::LANES) {
        let count = width - k;
        let mut z = [one; 4];
        for (gate, z) in z.iter_mut().enumerate() {
            let at = gate * width + k;
            *z = R::load_part(gates.add(at), count).add(R::load_part(bias.add(at), count));
        }
        let (i, f, g, o) = (z[0].sigmoid(), z[1].sigmoid(), z[2].tanh(), z[3].sigmoid());
        let before = R::load_part(c.add(k), count);
        let after = f.mul_add(before, i.mul(g));
        let t = after.tanh();
        let out = o.mul(t);
        after.store_part(c.add(k), count);
        out.store_part(h.add(k), count);
        f.store_part(keep.add(k), count);
        o.mul(one.sub(t.mul(t))).store_part(open.add(k), count);
        let left = [
            g.mul(i).mul(one.sub(i)),
            before.mul(f).mul(one.sub(f)),
            i.mul(one.sub(g.mul(g))),
            out.mul(one.sub(o)),
        ];
        for (gate, v) in left.iter().enumerate() {
            v.store_part(gates.add(gate * width + k), count);
        }
    }
}

kernel! {
    /// The way back: from the gradients of h (`h`) and of c' (`c`, from the step after) to those of the gates (`gates`, in
    /// the place of what [`cell`] left; also added to `bias`) and of c for the step before (`c`).
    ///
    /// # Safety
    /// As [`cell`].
    cell_back = cell_back_on(width: usize, bias: *mut f32, gates: *mut f32, c: *mut f32, h: *const f32, keep: *const f32, open: *const f32)
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn cell_back_on<R: Register>(
    width: usize,
    bias: *mut f32,
    gates: *mut f32,
    c: *mut f32,
    h: *const f32,
    keep: *const f32,
    open: *const f32,
) {
    for k in (0..width).step_by(R::LANES) {
        let count = width - k;
        let dh = R::load_part(h.add(k), count);
        let dc = dh.mul_add(R::load_part(open.add(k), count), R::load_part(c.add(k), count));
        dc.mul(R::load_part(keep.add(k), count)).store_part(c.add(k), count);
        for (gate, d) in [dc, dc, dc, dh].iter().enumerate() {
            let at = gate * width + k;
            let dz = d.mul(R::load_part(gates.add(at), count));
            dz.store_part(gates.add(at), count);
            R::load_part(bias.add(at), count)
                .add(dz)
                .store_part(bias.add(at), count);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{golden, same_bits, Numbers};

    /// Plain f64 LSTM written straight from the equations: Σ weight · output over all frames.
    fn exact(p: &[Vec<f64>; 8], (inputs, hidden): (usize, usize), x: &[f64], frames: &[usize], weight: &[f64]) -> f64 {
        let sigmoid = |v: f64| 1.0 / (1.0 + (-v).exp());
        let (mut sum, mut first) = (0.0, 0);
        for &frames in frames {
            for d in 0..2 {
                let [wi, wh, bi, bh] = &p[d * 4..d * 4 + 4] else {
                    unreachable!()
                };
                let (mut h, mut c) = (vec![0.0; hidden], vec![0.0; hidden]);
                for step in 0..frames {
                    let frame = first + if d == 0 { step } else { frames - 1 - step };
                    let z = |k: usize| {
                        let x: f64 = (0..inputs).map(|j| wi[k * inputs + j] * x[frame * inputs + j]).sum();
                        let h: f64 = (0..hidden).map(|j| wh[k * hidden + j] * h[j]).sum();
                        x + h + bi[k] + bh[k]
                    };
                    let z: Vec<f64> = (0..4 * hidden).map(z).collect();
                    for k in 0..hidden {
                        c[k] = sigmoid(z[hidden + k]) * c[k] + sigmoid(z[k]) * z[2 * hidden + k].tanh();
                        h[k] = sigmoid(z[3 * hidden + k]) * c[k].tanh();
                        sum += weight[(frame * 2 + d) * hidden + k] * h[k];
                    }
                }
            }
            first += frames;
        }
        sum
    }

    struct Case {
        p: [LstmParameters; 2],
        x: Vec<f32>,
        lines: Sequences,
        weight: Vec<f32>,
    }

    fn case(inputs: usize, hidden: usize, frames: &[usize]) -> Case {
        let mut numbers = Numbers(5);
        let p = [0, 1].map(|_| LstmParameters {
            input_weight: numbers.take(4 * hidden * inputs),
            hidden_weight: numbers.take(4 * hidden * hidden),
            input_bias: numbers.take(4 * hidden),
            hidden_bias: numbers.take(4 * hidden),
            ..LstmParameters::new(inputs, hidden)
        });
        let lines = Sequences::new(frames.to_vec());
        let (x, weight) = (
            numbers.take(lines.total() * inputs),
            numbers.take(lines.total() * 2 * hidden),
        );
        Case { p, x, lines, weight }
    }

    fn tensors(p: &[LstmParameters; 2]) -> [&[f32]; 8] {
        std::array::from_fn(|i| {
            let p = &p[i / 4];
            [&p.input_weight, &p.hidden_weight, &p.input_bias, &p.hidden_bias][i % 4].as_slice()
        })
    }

    /// Output, gradients of the weights and of the input.
    fn learn(path: KernelPath, case: &Case) -> Vec<Vec<f32>> {
        learn_in(Precision::Float, path, case)
    }

    fn learn_in(precision: Precision, path: KernelPath, case: &Case) -> Vec<Vec<f32>> {
        let Case { p, x, lines, weight } = case;
        let mut layer = LstmLayer::new_in(precision);
        assert_eq!(layer.precision(), precision);
        // the second time in memory that is not empty
        layer.forward(path, p, x, lines);
        let mut g = [0, 1].map(|d| LstmParameters::new(p[d].inputs, p[d].hidden));
        let output = layer.forward(path, p, x, lines).to_vec();
        let dx = layer.backward(path, p, x, weight, &mut g, true).to_vec();
        let mut all: Vec<Vec<f32>> = tensors(&g).iter().map(|t| t.to_vec()).collect();
        all.extend([dx, output]);
        all
    }

    #[test]
    fn gradients_are_those_of_exact_differences() {
        let case = case(3, 5, &[7, 6, 6, 5, 4, 4, 4, 3, 3, 2, 2, 1, 1, 1, 0]);
        let Case { p, x, lines, weight } = &case;
        let wide = |v: &[f32]| v.iter().map(|&v| f64::from(v)).collect::<Vec<_>>();
        let (p64, x64, w64) = (tensors(p).map(wide), wide(x), wide(weight));
        let value = |p: &[Vec<f64>; 8], x: &[f64]| exact(p, (3, 5), x, lines.frames(), &w64);
        const STEP: f64 = 1e-5;
        let mut expected: Vec<Vec<f64>> = Vec::new();
        for t in 0..9 {
            let count = if t < 8 { p64[t].len() } else { x64.len() };
            let slope = |i: usize| {
                let moved = |by: f64| {
                    let (mut p, mut x) = (p64.clone(), x64.clone());
                    *(if t < 8 { &mut p[t][i] } else { &mut x[i] }) += by;
                    value(&p, &x)
                };
                (moved(STEP) - moved(-STEP)) / (2.0 * STEP)
            };
            expected.push((0..count).map(slope).collect());
        }
        for path in KernelPath::available() {
            let got = learn(path, &case);
            let sum: f64 = got[9].iter().zip(&w64).map(|(&a, b)| f64::from(a) * b).sum();
            assert!((sum - value(&p64, &x64)).abs() < 1e-4, "{}: output", path.name());
            for (t, (got, expected)) in got.iter().zip(&expected).enumerate() {
                assert_eq!(got.len(), expected.len());
                for (i, (&g, e)) in got.iter().zip(expected).enumerate() {
                    let error = (f64::from(g) - e).abs();
                    assert!(
                        error < 2e-5 * (1.0 + e.abs()),
                        "{} tensor {t} [{i}]: {g} {e}",
                        path.name()
                    );
                }
            }
        }
    }

    #[test]
    fn same_bits_for_any_threads_and_on_paths_of_one_arithmetic() {
        let frames: Vec<usize> = (0..29).map(|i| 90 - 3 * i).collect();
        let case = case(20, 19, &frames);
        let reference = learn(KernelPath::Reference, &case);
        for path in KernelPath::available() {
            let alone = learn(path, &case);
            for threads in [2, 3] {
                let shared = team::with_team(threads, || learn(path, &case));
                assert!(same_bits(&alone, &shared), "{}, {threads} threads", path.name());
            }
            if path != KernelPath::B {
                assert!(same_bits(&alone, &reference), "{} and the reference", path.name());
            }
        }
    }

    /// In fixed16 the products give the same bits on every unit, so the layer is the same for any threads and on the paths
    /// of one arithmetic of the cells, and close to floats: every tensor points the same way.
    #[test]
    fn fixed16_is_close_to_floats_and_the_same_for_any_threads() {
        let frames: Vec<usize> = (0..29).map(|i| 150 - 5 * i).collect();
        let case = case(70, 40, &frames);
        let floats = learn(KernelPath::Reference, &case);
        let reference = learn_in(Precision::Fixed16, KernelPath::Reference, &case);
        for (t, (fixed, float)) in reference.iter().zip(&floats).enumerate() {
            let cosine = crate::tests::cosine(fixed, float);
            assert!(cosine > 0.99999, "tensor {t}: cosine {cosine}");
        }
        for path in KernelPath::available() {
            let alone = learn_in(Precision::Fixed16, path, &case);
            for threads in [2, 3] {
                let shared = team::with_team(threads, || learn_in(Precision::Fixed16, path, &case));
                assert!(same_bits(&alone, &shared), "{}, {threads} threads", path.name());
            }
            if path != KernelPath::B {
                assert!(same_bits(&alone, &reference), "{} and the reference", path.name());
            }
        }
    }

    #[test]
    fn empty_and_repeated_batches() {
        let mut layer = LstmLayer::new();
        let p = [LstmParameters::new(3, 4), LstmParameters::new(3, 4)];
        let mut g = p.clone();
        let none = Sequences::new(vec![]);
        assert!(layer.forward(KernelPath::preferred(), &p, &[], &none).is_empty());
        assert!(layer
            .backward(KernelPath::preferred(), &p, &[], &[], &mut g, true)
            .is_empty());
        assert_eq!(p, g);
    }

    /// The same as the C# layer (see testdata/README.md).
    #[test]
    fn as_in_csharp() {
        let mut data = golden("lstm.bin");
        let sizes: Vec<usize> = data.next().iter().map(|&v| v as usize).collect();
        let (inputs, hidden) = (sizes[0], sizes[1]);
        let p = [0, 1].map(|_| LstmParameters {
            input_weight: data.next(),
            hidden_weight: data.next(),
            input_bias: data.next(),
            hidden_bias: data.next(),
            ..LstmParameters::new(inputs, hidden)
        });
        let case = Case {
            p,
            lines: Sequences::new(sizes[2..].to_vec()),
            x: data.next(),
            weight: data.next(),
        };
        let expected: Vec<Vec<f32>> = (0..10).map(|_| data.next()).collect();
        for path in KernelPath::available() {
            for (t, (got, expected)) in learn(path, &case).iter().zip(&expected).enumerate() {
                let error = crate::tests::difference(got, expected);
                assert!(error < 1e-5, "{} tensor {t}: {error}", path.name());
            }
        }
    }
}
