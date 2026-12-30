//! The 3 × 3 convolutions ("same", padding 1) by the minimal filtering of Winograd, F(4 × 4, 3 × 3): a 6 × 6 piece of the
//! input and the kernel are both turned into 6 × 6 values (V = Bᵀ x B, U = G w Gᵀ), multiplied value by value – which for
//! all channels at once are 36 products of matrices, M = V · U – and turned back into 4 × 4 outputs (z = Aᵀ M A). That is
//! 36 multiplications for 16 outputs instead of 144. The points are 0, ±1, ±2 and ∞; in float32 the error stays near 10⁻⁵
//! of the largest value, far below what learning notices.
//!
//! The way back is the exact reverse of the same steps: dM = A dz Aᵀ, dU = dMᵀ · V and dV = dM · Uᵀ, dw = Gᵀ dU G and
//! dx = B dV Bᵀ. So one turned gradient serves the weights and the input, and the gradient of the convolution itself is
//! never written to memory: each tile makes its own 4 × 4 pixels of it out of z when it needs them.
//!
//! Tiles are worked in chunks: the tiles of a chunk are turned, then come the 36 products, then the chunk is turned back.
//! Each of the three steps is divided among the threads, and all threads together work on one chunk. So the kernels, for
//! wide layers larger than a cache, are read once per chunk and not once per thread, and there are no copies of dU to add
//! up: the result cannot depend on the number of threads.

// the turned pieces are kept column after column and read by rows, so the row is an index
#![allow(clippy::needless_range_loop)]

use iris_core::team;

use super::lanes::{dispatch, Kernel, Lanes};
use super::norm::{add_to_run, Back, Block, Moments, Slopes, RUN_VALUES};
use super::{share, with_scratch, Buffer, ConvParameters, KernelPath, Level, Shared};
use crate::gemm::{multiply, Columns, PackedB, Rows};

/// Values of a turned tile and of a turned kernel.
const VALUES: usize = 36;
/// Side of the input piece and of the outputs of a tile.
const PIECE: usize = 6;
const SIDE: usize = 4;
/// Tiles side by side that one thread turns at a time.
const GROUP: usize = 8;

/// Whether a layer can use it. Its channels come in whole vectors, so a tile needs no special end.
pub(super) fn fits(p: &ConvParameters, pad: usize, pool: (usize, usize)) -> bool {
    let whole = |channels: usize| channels.is_multiple_of(8);
    p.kernel == (3, 3)
        && pad == 1
        && whole(p.inputs)
        && whole(p.outputs)
        && SIDE.is_multiple_of(pool.0)
        && SIDE.is_multiple_of(pool.1)
}

/// Tiles in a chunk. The kernels U of a layer are read once per chunk, so a chunk of a wide layer has more tiles: then
/// their reading weighs less than the products. A narrow layer is cheap to turn and has many tiles, whose values should
/// stay in the cache.
fn chunk(inputs: usize, outputs: usize) -> usize {
    if inputs * outputs >= 1 << 13 {
        96
    } else {
        48
    }
}

/// Memory for the convolutions of one network: one layer at a time uses it, so all of them share it.
#[derive(Default)]
pub struct Workspace {
    /// V of a chunk (on the way back dV takes its place), M, U and dU
    v: Buffer,
    m: Buffer,
    u: Buffer,
    du: Buffer,
    packed: Vec<PackedB>,
    /// the gradients of the neighbourhoods of another convolution
    gathered: Buffer,
}

impl Workspace {
    pub(super) fn gathered(&mut self) -> &mut Buffer {
        &mut self.gathered
    }

    /// Bytes of memory it holds, without the packed kernels (as many again as the kernels).
    pub fn bytes(&self) -> usize {
        [&self.v, &self.m, &self.u, &self.du, &self.gathered]
            .iter()
            .map(|b| b.bytes())
            .sum()
    }
}

/// The step between the 36 matrices of a chunk (or of the kernels), each with `length` values. Kernels write all 36 side
/// by side; if they were whole pages apart, all these places would fight for the same few lines of the first cache.
fn apart(length: usize) -> usize {
    length.next_multiple_of(16) + 32
}

/// The tiles of a level: row of tiles after row, in every row line after line. So the tiles of a chunk that is not cut
/// out of two rows never touch each other but side by side.
struct Tiles<'a> {
    level: &'a Level,
    /// the first tile of every line in a row, and the tiles of the whole row at the end
    first: Vec<usize>,
}

/// Tiles side by side in one line.
#[derive(Clone, Copy)]
struct Group {
    line: usize,
    row: usize,
    /// column of the first tile
    column: usize,
    count: usize,
    /// place of the first tile in the chunk
    place: usize,
    /// every other group of a line: no two of these touch
    odd: bool,
}

impl<'a> Tiles<'a> {
    fn new(level: &'a Level) -> Self {
        let mut first = vec![0];
        let mut count = 0;
        for width in level.widths() {
            count += width.div_ceil(SIDE);
            first.push(count);
        }
        Self { level, first }
    }

    /// Calls `work` with the groups of every chunk of at most `size` tiles, and the number of tiles in it.
    fn chunks(&self, size: usize, mut work: impl FnMut(&[Group], usize)) {
        let in_row = self.first[self.first.len() - 1];
        let mut groups = Vec::new();
        for row in 0..self.level.height().div_ceil(SIDE) {
            for start in (0..in_row).step_by(size) {
                let end = in_row.min(start + size);
                groups.clear();
                let mut line = self.first.partition_point(|&first| first <= start) - 1;
                let mut tile = start;
                let mut odd = false;
                while tile < end {
                    while tile >= self.first[line + 1] {
                        line += 1;
                    }
                    let count = GROUP.min(self.first[line + 1] - tile).min(end - tile);
                    groups.push(Group {
                        line,
                        row,
                        column: tile - self.first[line],
                        count,
                        place: tile - start,
                        odd,
                    });
                    odd = !odd;
                    tile += count;
                }
                work(&groups, end - start);
            }
        }
    }
}

/// z = the convolution of x [pixels, inputs] with the weights; the moments of z are gathered on the way when asked for.
#[allow(clippy::too_many_arguments)]
pub(super) fn convolve(
    path: KernelPath,
    p: &ConvParameters,
    x: &[f32],
    level: &Level,
    z: &mut [f32],
    learning: bool,
    work: &mut Workspace,
) -> Option<Moments> {
    let (inputs, outputs) = (p.inputs, p.outputs);
    assert!(x.len() == level.pixels() * inputs && z.len() == level.pixels() * outputs);
    turn_kernels(path, p, work, false);
    let size = chunk(inputs, outputs);
    let (v_step, m_step) = (apart(size * inputs), apart(size * outputs));
    let v = Shared::new(work.v.sized(VALUES * v_step));
    let m = Shared::new(work.m.sized(VALUES * m_step));
    let packed = &work.packed;
    let z = Shared::new(z);
    let zeros = vec![0.0; inputs];
    let mut moments = learning.then(|| Moments::new(outputs));
    let mut runs = Vec::new();
    Tiles::new(level).chunks(size, |groups, tiles| {
        share(groups.len(), tiles * VALUES * inputs, |i| {
            let input = Input {
                x,
                zeros: &zeros,
                level,
                group: groups[i],
                inputs,
                v,
                step: v_step,
            };
            dispatch(path, input);
        });
        share(VALUES, tiles * VALUES * inputs * outputs, |xi| {
            // SAFETY: V is only read now, and every product writes its own part of M
            let (v, m) = unsafe {
                (
                    v.part(xi * v_step..xi * v_step + tiles * inputs),
                    m.part(xi * m_step..xi * m_step + tiles * outputs),
                )
            };
            let v = Rows {
                data: v,
                stride: inputs,
            };
            multiply(path, &v, &packed[xi], tiles, m, outputs, false);
        });
        let run = RUN_VALUES * outputs;
        runs.resize(groups.len() * run, 0.0);
        let places = Shared::new(&mut runs);
        share(groups.len(), tiles * VALUES * outputs, |i| {
            let output = Output {
                m,
                step: m_step,
                level,
                group: groups[i],
                outputs,
                z,
                // SAFETY: every group has a place of its own
                run: learning.then(|| unsafe { places.part(i * run..(i + 1) * run) }),
            };
            dispatch(path, output);
        });
        if let Some(moments) = &mut moments {
            for (group, run) in groups.iter().zip(runs.chunks_exact(run)) {
                moments.add(run, group.pixels(level));
            }
        }
    });
    moments
}

/// Adds the gradient of the weights to `gw`, and writes the gradient of the input into `dx` when it is given.
#[allow(clippy::too_many_arguments)]
pub(super) fn backward(
    path: KernelPath,
    p: &ConvParameters,
    x: &[f32],
    back: &Back,
    slopes: &Slopes,
    gw: &mut [f32],
    dx: Option<&mut [f32]>,
    work: &mut Workspace,
) {
    let (inputs, outputs, level) = (p.inputs, p.outputs, back.conv);
    assert!(x.len() == level.pixels() * inputs && gw.len() == p.weight.len());
    assert!(dx.as_ref().is_none_or(|dx| dx.len() == x.len()));
    if dx.is_some() {
        turn_kernels(path, p, work, true);
    }
    let size = chunk(inputs, outputs);
    let (v_step, m_step, u_step) = (apart(size * inputs), apart(size * outputs), apart(inputs * outputs));
    let v = Shared::new(work.v.sized(VALUES * v_step));
    let m = Shared::new(work.m.sized(VALUES * m_step));
    let du = work.du.sized(VALUES * u_step);
    du.fill(0.0);
    let du = Shared::new(du);
    let packed = &work.packed;
    let dx = dx.map(Shared::new);
    let zeros = vec![0.0; inputs];
    Tiles::new(level).chunks(size, |groups, tiles| {
        share(groups.len(), tiles * VALUES * (inputs + outputs), |i| {
            let group = groups[i];
            if let Some(dx) = dx {
                // SAFETY: groups of a chunk clear pixels of their own, before anything is added to them
                unsafe { group.clear(level, inputs, dx) };
            }
            let input = Input {
                x,
                zeros: &zeros,
                level,
                group,
                inputs,
                v,
                step: v_step,
            };
            dispatch(path, input);
            with_scratch(SIDE * SIDE * outputs, |dz| {
                let gradient = Gradient {
                    back,
                    slopes,
                    group,
                    dz,
                    m,
                    step: m_step,
                };
                dispatch(path, gradient);
            });
        });
        share(VALUES, tiles * VALUES * inputs * outputs, |xi| {
            // SAFETY: every value has its own matrices
            let (v, m, du) = unsafe {
                (
                    v.part(xi * v_step..xi * v_step + tiles * inputs),
                    m.part(xi * m_step..xi * m_step + tiles * outputs),
                    du.part(xi * u_step..xi * u_step + inputs * outputs),
                )
            };
            PACKED.with_borrow_mut(|b| {
                let source = Rows {
                    data: v,
                    stride: inputs,
                };
                b.set(&source, tiles, inputs);
                let turned = Columns {
                    data: m,
                    stride: outputs,
                };
                multiply(path, &turned, b, outputs, du, inputs, true);
            });
            if dx.is_some() {
                let m = Rows {
                    data: m,
                    stride: outputs,
                };
                multiply(path, &m, &packed[xi], tiles, v, inputs, false);
            }
        });
        let Some(dx) = dx else { return };
        // neighbours in a line add to the same pixels, so every other group waits (and the order stays the same)
        for odd in [false, true] {
            let turn: Vec<Group> = groups.iter().filter(|g| g.odd == odd).copied().collect();
            share(turn.len(), tiles * VALUES * inputs, |i| {
                let input = InputGradient {
                    v,
                    step: v_step,
                    level,
                    group: turn[i],
                    inputs,
                    dx,
                };
                dispatch(path, input);
            });
        }
    });
    let gw = Shared::new(gw);
    share(outputs, VALUES * inputs * outputs, |o| {
        // SAFETY: every output has weights of its own, and dU is only read now
        let (du, gw) = unsafe { (du.part(0..du.len()), gw.part(o * 9 * inputs..(o + 1) * 9 * inputs)) };
        let kernel = KernelGradient {
            du: &du[o * inputs..],
            step: u_step,
            gw,
        };
        dispatch(path, kernel);
    });
}

thread_local! {
    /// V packed for the gradient of the kernels
    static PACKED: std::cell::RefCell<PackedB> = std::cell::RefCell::default();
}

/// U packed for the products: [inputs, outputs], or for the way back Uᵀ.
fn turn_kernels(path: KernelPath, p: &ConvParameters, work: &mut Workspace, back: bool) {
    let (inputs, outputs) = (p.inputs, p.outputs);
    let step = apart(inputs * outputs);
    let u = Shared::new(work.u.sized(VALUES * step));
    share(outputs, VALUES * inputs * outputs, |o| {
        let kernel = TurnedKernel {
            w: &p.weight[o * 9 * inputs..(o + 1) * 9 * inputs],
            u,
            place: o * inputs,
            step,
        };
        dispatch(path, kernel);
    });
    let u = &work.u[..];
    work.packed.resize_with(VALUES, PackedB::default);
    team::each(work.packed.iter_mut(), |xi, packed| {
        // U is kept with a row per output, as the weights are
        let (data, stride) = (&u[xi * step..xi * step + inputs * outputs], inputs);
        if back {
            packed.set(&Rows { data, stride }, outputs, inputs);
        } else {
            packed.set(&Columns { data, stride }, inputs, outputs);
        }
    });
}

impl Group {
    /// Height and width of the outputs of tile `t` that lie in the picture.
    #[inline(always)]
    fn inside(&self, level: &Level, t: usize) -> (usize, usize) {
        let (y, x) = (self.row * SIDE, (self.column + t) * SIDE);
        (SIDE.min(level.height() - y), SIDE.min(level.widths()[self.line] - x))
    }

    fn pixels(&self, level: &Level) -> usize {
        let (rows, _) = self.inside(level, 0);
        let x = self.column * SIDE;
        rows * (self.count * SIDE).min(level.widths()[self.line] - x)
    }

    /// Sets to zero the pixels of a map to which the row of tiles is the first to add something. The pieces of tiles
    /// overlap by a pixel, and so the group clears from one pixel after its left side to one after its right side.
    unsafe fn clear(&self, level: &Level, channels: usize, map: Shared) {
        let width = level.widths()[self.line];
        let edge = |tile: usize| if tile == 0 { 0 } else { width.min(tile * SIDE + 1) };
        let (from, to) = (edge(self.column), edge(self.column + self.count));
        for y in edge_row(self.row)..level.height().min(edge_row(self.row + 1)) {
            let start = level.pixel(self.line, y, 0);
            map.part((start + from) * channels..(start + to) * channels).fill(0.0);
        }
    }
}

/// The first row of pixels no row of tiles before this one has added to.
fn edge_row(row: usize) -> usize {
    if row == 0 {
        0
    } else {
        row * SIDE + 1
    }
}

/// Six vectors.
type Six<L> = [<L as Lanes>::V; 6];
type Four<L> = [<L as Lanes>::V; 4];

/// The vectors number `$i`, `$i + $step` … of an array.
macro_rules! every {
    ($a:ident, $i:expr, $step:expr; $($n:literal)*) => { [$($a[$i + $n * $step]),*] };
}

/// Calls a function for the numbers and makes an array of the results.
macro_rules! array {
    ($i:ident in $($n:literal)* => $body:expr) => { [$({ let $i = $n; $body }),*] };
}

/// Bᵀ · d: one row or column of an input piece.
#[inline(always)]
unsafe fn input_line<L: Lanes>(d: Six<L>) -> Six<L> {
    let (four, two) = (L::splat(4.0), L::splat(2.0));
    let (minus_four, minus_five, minus_two) = (L::splat(-4.0), L::splat(-5.0), L::splat(-2.0));
    let p = L::mul_add(minus_four, d[2], d[4]);
    let q = L::mul_add(minus_four, d[1], d[3]);
    let r = L::sub(d[4], d[2]);
    let s = L::sub(d[3], d[1]);
    [
        L::mul_add(four, d[0], L::mul_add(minus_five, d[2], d[4])), // 4 d0 − 5 d2 + d4
        L::add(p, q),                                               // −4 d1 − 4 d2 + d3 + d4
        L::sub(p, q),                                               // 4 d1 − 4 d2 − d3 + d4
        L::mul_add(two, s, r),                                      // −2 d1 − d2 + 2 d3 + d4
        L::mul_add(minus_two, s, r),                                // 2 d1 − d2 − 2 d3 + d4
        L::mul_add(four, d[1], L::mul_add(minus_five, d[3], d[5])), // 4 d1 − 5 d3 + d5
    ]
}

/// B · t: the reverse of [`input_line`].
#[inline(always)]
unsafe fn input_line_back<L: Lanes>(t: Six<L>) -> Six<L> {
    let (four, two) = (L::splat(4.0), L::splat(2.0));
    let (minus_four, minus_five, minus_two) = (L::splat(-4.0), L::splat(-5.0), L::splat(-2.0));
    let (sum1, difference1) = (L::add(t[1], t[2]), L::sub(t[1], t[2]));
    let (sum2, difference2) = (L::add(t[3], t[4]), L::sub(t[3], t[4]));
    [
        L::mul(four, t[0]),
        // 4 (t5 − t1 + t2) − 2 (t3 − t4)
        L::mul_add(four, L::sub(t[5], difference1), L::mul(minus_two, difference2)),
        // −5 t0 − 4 (t1 + t2) − (t3 + t4)
        L::sub(L::mul_add(minus_five, t[0], L::mul(minus_four, sum1)), sum2),
        // t1 − t2 + 2 (t3 − t4) − 5 t5
        L::mul_add(minus_five, t[5], L::mul_add(two, difference2, difference1)),
        L::add(t[0], L::add(sum1, sum2)),
        t[5],
    ]
}

/// Aᵀ · m: four outputs from six values.
#[inline(always)]
unsafe fn output_line<L: Lanes>(m: Six<L>) -> Four<L> {
    let (sum1, difference1) = (L::add(m[1], m[2]), L::sub(m[1], m[2]));
    let (sum2, difference2) = (L::add(m[3], m[4]), L::sub(m[3], m[4]));
    [
        L::add(L::add(m[0], sum1), sum2),
        L::mul_add(L::splat(2.0), difference2, difference1),
        L::mul_add(L::splat(4.0), sum2, sum1),
        L::add(L::mul_add(L::splat(8.0), difference2, difference1), m[5]),
    ]
}

/// A · y: the reverse of [`output_line`].
#[inline(always)]
unsafe fn output_line_back<L: Lanes>(y: Four<L>) -> Six<L> {
    let (even, odd) = (L::add(y[0], y[2]), L::add(y[1], y[3]));
    let even4 = L::mul_add(L::splat(4.0), y[2], y[0]);
    let odd8 = L::mul_add(L::splat(8.0), y[3], L::add(y[1], y[1]));
    [
        y[0],
        L::add(even, odd),
        L::sub(even, odd),
        L::add(even4, odd8),
        L::sub(even4, odd8),
        y[3],
    ]
}

/// G · w: six values of one row or column of a kernel.
#[inline(always)]
unsafe fn kernel_line<L: Lanes>([a, b, c]: [L::V; 3]) -> Six<L> {
    let (sixth, minus_sixth) = (L::splat(1.0 / 6.0), L::splat(-1.0 / 6.0));
    let outer = L::add(a, c);
    let middle = L::mul_add(L::splat(1.0 / 24.0), a, L::mul(c, sixth));
    let twelfth = L::mul(b, L::splat(1.0 / 12.0));
    [
        L::mul(a, L::splat(0.25)),
        L::mul(L::add(outer, b), minus_sixth),
        L::mul(L::sub(b, outer), sixth),
        L::add(middle, twelfth),
        L::sub(middle, twelfth),
        c,
    ]
}

/// Gᵀ · q: the reverse of [`kernel_line`].
#[inline(always)]
unsafe fn kernel_line_back<L: Lanes>(q: Six<L>) -> [L::V; 3] {
    let sixth = L::splat(1.0 / 6.0);
    let (sum1, difference1) = (L::add(q[1], q[2]), L::sub(q[2], q[1]));
    let (sum2, difference2) = (L::add(q[3], q[4]), L::sub(q[3], q[4]));
    let outer = L::mul_add(L::splat(0.25), q[0], L::mul(L::splat(-1.0 / 6.0), sum1));
    [
        L::mul_add(L::splat(1.0 / 24.0), sum2, outer),
        L::mul_add(L::splat(1.0 / 12.0), difference2, L::mul(sixth, difference1)),
        L::mul_add(sixth, L::sub(sum2, sum1), q[5]),
    ]
}

/// V of the tiles of a group.
struct Input<'a> {
    x: &'a [f32],
    /// a pixel outside the picture
    zeros: &'a [f32],
    level: &'a Level,
    group: Group,
    inputs: usize,
    v: Shared<'a>,
    step: usize,
}

impl Kernel for Input<'_> {
    #[inline(always)]
    unsafe fn run<L: Lanes>(self) {
        let Self {
            level, group, inputs, ..
        } = self;
        let (height, width) = (level.height(), level.widths()[group.line]);
        let map = self.x.as_ptr().add(level.pixel(group.line, 0, 0) * inputs);
        for t in 0..group.count {
            let mut pixels = [self.zeros.as_ptr(); VALUES];
            for (i, pixel) in pixels.iter_mut().enumerate() {
                // from one pixel above and left of the tile; those before the picture wrap around to very large numbers
                let y = (group.row * SIDE + i / PIECE).wrapping_sub(1);
                let x = ((group.column + t) * SIDE + i % PIECE).wrapping_sub(1);
                if y < height && x < width {
                    *pixel = map.add((y * width + x) * inputs);
                }
            }
            let place = (group.place + t) * inputs;
            debug_assert!(35 * self.step + place + inputs <= self.v.len());
            let target = self.v.as_ptr().add(place);
            for k in (0..inputs).step_by(L::N) {
                // Bᵀ x: column by column
                let t = array!(c in 0 1 2 3 4 5 => {
                    input_line::<L>(array!(r in 0 1 2 3 4 5 => L::load(pixels[r * PIECE + c].add(k))))
                });
                // (Bᵀ x) B: row by row
                for r in 0..PIECE {
                    let row = input_line::<L>(array!(c in 0 1 2 3 4 5 => t[c][r]));
                    for (c, value) in row.into_iter().enumerate() {
                        L::store(target.add((r * PIECE + c) * self.step + k), value);
                    }
                }
            }
        }
    }
}

/// z of the tiles of a group from M, and its run of moments.
struct Output<'a> {
    m: Shared<'a>,
    step: usize,
    level: &'a Level,
    group: Group,
    outputs: usize,
    z: Shared<'a>,
    run: Option<&'a mut [f32]>,
}

impl Kernel for Output<'_> {
    #[inline(always)]
    unsafe fn run<L: Lanes>(mut self) {
        let Self {
            level, group, outputs, ..
        } = self;
        let stride = level.widths()[group.line] * outputs;
        for t in 0..group.count {
            let (rows, columns) = group.inside(level, t);
            let first = level.pixel(group.line, group.row * SIDE, (group.column + t) * SIDE) * outputs;
            debug_assert!(first + (rows - 1) * stride + columns * outputs <= self.z.len());
            let z = self.z.as_ptr().add(first);
            let m = self.m.as_ptr().add((group.place + t) * outputs);
            for k in (0..outputs).step_by(L::N) {
                // Aᵀ M: column by column
                let s = array!(c in 0 1 2 3 4 5 => {
                    output_line::<L>(array!(r in 0 1 2 3 4 5 => L::load(m.add((r * PIECE + c) * self.step + k))))
                });
                // (Aᵀ M) A: row by row
                for r in 0..rows {
                    let row = output_line::<L>(array!(c in 0 1 2 3 4 5 => s[c][r]));
                    if columns == SIDE {
                        for (c, value) in row.into_iter().enumerate() {
                            L::store(z.add(r * stride + c * outputs + k), value);
                        }
                    } else {
                        for (c, value) in row.into_iter().enumerate().take(columns) {
                            L::store(z.add(r * stride + c * outputs + k), value);
                        }
                    }
                }
            }
            if let Some(run) = &mut self.run {
                let block = Block {
                    at: z,
                    rows,
                    columns,
                    stride,
                    channels: outputs,
                };
                add_to_run::<L>(run.as_mut_ptr(), block, t == 0);
            }
        }
    }
}

/// dM of the tiles of a group: the gradient of the convolution is made for one tile after another.
struct Gradient<'a> {
    back: &'a Back<'a>,
    slopes: &'a Slopes,
    group: Group,
    /// room for the 4 × 4 pixels of a tile
    dz: &'a mut [f32],
    m: Shared<'a>,
    step: usize,
}

impl Kernel for Gradient<'_> {
    #[inline(always)]
    unsafe fn run<L: Lanes>(self) {
        let Self { back, group, dz, .. } = self;
        let outputs = dz.len() / (SIDE * SIDE);
        for t in 0..group.count {
            let size = group.inside(back.conv, t);
            if size != (SIDE, SIDE) {
                dz.fill(0.0); // outside the picture
            }
            let corner = (group.line, group.row * SIDE, (group.column + t) * SIDE);
            back.block::<L>(self.slopes, corner, size, dz.as_mut_ptr(), SIDE * outputs);
            let place = (group.place + t) * outputs;
            debug_assert!(35 * self.step + place + outputs <= self.m.len());
            let target = self.m.as_ptr().add(place);
            let dz = dz.as_ptr();
            for k in (0..outputs).step_by(L::N) {
                // A dz: column by column
                let p = array!(c in 0 1 2 3 => {
                    output_line_back::<L>(array!(r in 0 1 2 3 => L::load(dz.add((r * SIDE + c) * outputs + k))))
                });
                // (A dz) Aᵀ: row by row
                for r in 0..PIECE {
                    let row = output_line_back::<L>(array!(c in 0 1 2 3 => p[c][r]));
                    for (c, value) in row.into_iter().enumerate() {
                        L::store(target.add((r * PIECE + c) * self.step + k), value);
                    }
                }
            }
        }
    }
}

/// Adds B dV Bᵀ of the tiles of a group to the gradient of the input.
struct InputGradient<'a> {
    v: Shared<'a>,
    step: usize,
    level: &'a Level,
    group: Group,
    inputs: usize,
    dx: Shared<'a>,
}

impl Kernel for InputGradient<'_> {
    #[inline(always)]
    unsafe fn run<L: Lanes>(self) {
        let Self {
            level, group, inputs, ..
        } = self;
        let (height, width) = (level.height(), level.widths()[group.line]);
        let map = self.dx.as_ptr().add(level.pixel(group.line, 0, 0) * inputs);
        for t in 0..group.count {
            // the part of the 6 × 6 piece that lies in the picture; the piece starts a pixel above and left of the tile
            let (y, x) = (group.row * SIDE, (group.column + t) * SIDE);
            let rows = usize::from(y == 0)..PIECE.min(height + 1 - y);
            let columns = usize::from(x == 0)..PIECE.min(width + 1 - x);
            let v = self.v.as_ptr().add((group.place + t) * inputs);
            for k in (0..inputs).step_by(L::N) {
                // B dV: column by column
                let s = array!(c in 0 1 2 3 4 5 => {
                    input_line_back::<L>(array!(r in 0 1 2 3 4 5 => L::load(v.add((r * PIECE + c) * self.step + k))))
                });
                // (B dV) Bᵀ: row by row
                for r in rows.clone() {
                    let row = input_line_back::<L>(array!(c in 0 1 2 3 4 5 => s[c][r]));
                    for c in columns.clone() {
                        let at = map.add(((y + r - 1) * width + x + c - 1) * inputs + k);
                        L::store(at, L::add(L::load(at), row[c]));
                    }
                }
            }
        }
    }
}

/// U = G w Gᵀ of the kernels of one output, all its inputs.
struct TurnedKernel<'a> {
    /// [3, 3, inputs]
    w: &'a [f32],
    u: Shared<'a>,
    place: usize,
    step: usize,
}

impl Kernel for TurnedKernel<'_> {
    #[inline(always)]
    unsafe fn run<L: Lanes>(self) {
        let inputs = self.w.len() / 9;
        debug_assert!(35 * self.step + self.place + inputs <= self.u.len());
        let (w, u) = (self.w.as_ptr(), self.u.as_ptr().add(self.place));
        for k in (0..inputs).step_by(L::N) {
            let w = array!(tap in 0 1 2 3 4 5 6 7 8 => L::load(w.add(tap * inputs + k)));
            // G w: column by column
            let g = array!(c in 0 1 2 => kernel_line::<L>(every!(w, c, 3; 0 1 2)));
            // (G w) Gᵀ: row by row
            for r in 0..PIECE {
                let row = kernel_line::<L>([g[0][r], g[1][r], g[2][r]]);
                for (c, value) in row.into_iter().enumerate() {
                    L::store(u.add((r * PIECE + c) * self.step + k), value);
                }
            }
        }
    }
}

/// Adds Gᵀ dU G of the kernels of one output to the gradient of its weights.
struct KernelGradient<'a> {
    /// from the row of the output in the first of the 36 matrices
    du: &'a [f32],
    step: usize,
    /// [3, 3, inputs]
    gw: &'a mut [f32],
}

impl Kernel for KernelGradient<'_> {
    #[inline(always)]
    unsafe fn run<L: Lanes>(self) {
        let inputs = self.gw.len() / 9;
        debug_assert!(35 * self.step + inputs <= self.du.len());
        let (du, gw) = (self.du.as_ptr(), self.gw.as_mut_ptr());
        for k in (0..inputs).step_by(L::N) {
            // Gᵀ dU: column by column
            let q = array!(c in 0 1 2 3 4 5 => {
                kernel_line_back::<L>(array!(r in 0 1 2 3 4 5 => L::load(du.add((r * PIECE + c) * self.step + k))))
            });
            // (Gᵀ dU) G: row by row
            for r in 0..3 {
                let row = kernel_line_back::<L>(array!(c in 0 1 2 3 4 5 => q[c][r]));
                for (c, value) in row.into_iter().enumerate() {
                    let at = gw.add((r * 3 + c) * inputs + k);
                    L::store(at, L::add(L::load(at), value));
                }
            }
        }
    }
}
