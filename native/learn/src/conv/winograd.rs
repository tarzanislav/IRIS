//! The 3 × 3 convolutions ("same", padding 1) by the minimal filtering of Winograd: a tile of outputs and the piece of the
//! input it depends on, one pixel larger at each side, are taken to values at some points (V = Bᵀ x B), the filters too
//! (U = G w Gᵀ), these are multiplied value by value – which for all channels at once is one product of matrices per value
//! – and the outputs come back from the products (z = Aᵀ M A). The larger the tile, the fewer multiplications per output:
//! a plain convolution needs 9, tiles of 4 × 4 (as in `Winograd.cs`) 2.25, the tiles of 8 × 8 here 1.56, and those of
//! 4 × 8 for the lowest maps 1.88. What the larger tiles cost in rounding is won back by better points (see [`points`]).
//!
//! The way back is the exact reverse of the same steps: dM = A dz Aᵀ, dU = dMᵀ · V and dV = dM · Uᵀ, dw = Gᵀ dU G and
//! dx = B dV Bᵀ. So one turned gradient serves the weights and the input, and the gradient of the convolution itself is
//! never written to memory: each tile makes its own few pixels of it out of z when it needs them.
//!
//! Tiles are worked in chunks: the tiles of a chunk are turned, then come the products, then the chunk is turned back.
//! Each of the three steps is divided among the threads, and all threads together work on one chunk. So the filters, for
//! wide layers larger than a cache, are read once per chunk and not once per thread, and there are no copies of dU to add
//! up. A chunk is larger for more threads, but it always consists of the same blocks, and the sums are made block by block
//! and in one order – so no result depends on the number of threads.

// the turned pieces are kept column after column and read by rows, so the row is an index
#![allow(clippy::needless_range_loop)]

mod points;

use std::ops::Range;
use std::sync::atomic::{
    AtomicBool,
    Ordering::{Acquire, Release},
};

use iris_core::team;

use super::lanes::{dispatch, prefetch, Kernel, Lanes};
use super::norm::{Back, Moments, Slopes};
use super::{share, Buffer, ConvParameters, KernelPath, Level, Shared};
use crate::clock::clocked;
use crate::gemm::{multiply, multiply_long_in, Columns, PackedB, Precision, Rows};
use points::*;

/// Columns of a tile, and the points it is taken to in this direction.
const WIDE: usize = 8;
const WIDE_POINTS: usize = WIDE + 2;
/// Tiles side by side that one thread turns at a time.
const GROUP: usize = 4;
/// Tiles per thread in a chunk, so that every thread has some groups to turn; more would leave the last cache.
const PER_THREAD: usize = 2 * GROUP;
/// Threads that share the products of a chunk evenly enough without cutting them.
const FEW: usize = 4;

/// Whether a layer can use it. Its channels come in whole vectors, so a tile needs no special end.
pub(super) fn fits(p: &ConvParameters, pad: usize, pool: (usize, usize)) -> bool {
    let whole = |channels: usize| channels.is_multiple_of(8);
    p.kernel == (3, 3)
        && pad == 1
        && whole(p.inputs)
        && whole(p.outputs)
        && 4usize.is_multiple_of(pool.0)
        && WIDE.is_multiple_of(pool.1)
}

/// Memory for the convolutions of one network: one layer at a time uses it, so all of them share it. It also tells the
/// [`Precision`] of the products of the points (the three products of every point, there and back); the turns, the
/// filters and their gradients stay in floats.
#[derive(Default)]
pub struct Workspace {
    threads: usize,
    precision: Precision,
    /// V of a chunk (on the way back dV takes its place), M and dU
    v: Buffer,
    m: Buffer,
    du: Buffer,
    packed: Vec<PackedB>,
    /// the gradients of the neighbourhoods of another convolution
    gathered: Buffer,
}

impl Workspace {
    /// For a team of so many threads: more of them get more work at a time. The results are the same.
    pub fn new(threads: usize) -> Self {
        Self::new_in(Precision::Float, threads)
    }

    /// The same with the products of the points in the given precision.
    pub fn new_in(precision: Precision, threads: usize) -> Self {
        Self {
            threads,
            precision,
            ..Self::default()
        }
    }

    pub fn precision(&self) -> Precision {
        self.precision
    }

    pub(super) fn gathered(&mut self) -> &mut Buffer {
        &mut self.gathered
    }

    /// Bytes of memory it holds, without the packed filters (as many again as the filters).
    pub fn bytes(&self) -> usize {
        let buffers = [&self.v, &self.m, &self.du, &self.gathered];
        buffers.iter().map(|b| b.bytes()).sum()
    }
}

/// The step between the matrices of the points, each with `length` values. Kernels write to all of them side by side; if
/// they were whole pages apart, all these places would fight for the same few lines of the first cache.
fn apart(length: usize) -> usize {
    length.next_multiple_of(16) + 32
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
}

/// Some blocks of tiles, no two of them from the same line but in one row.
#[derive(Default)]
struct Chunk {
    groups: Vec<Group>,
    /// the places of the tiles of every block
    blocks: Vec<Range<usize>>,
    tiles: usize,
}

/// Tiles of a block. The products read the filters and add to dU once per block, so a block of a wide layer has many tiles
/// and that weighs little against the multiplications; a narrow layer has small filters, and its blocks stay in the second
/// cache.
fn block(p: &ConvParameters) -> usize {
    (p.inputs * p.outputs / 128).clamp(4 * GROUP, 24 * GROUP)
}

/// Calls `work` with all tiles of a level, `high` pixels high, in chunks of blocks of about `size` tiles, and at least
/// `least` tiles together where there are so many. They come row after row, in every row line after line, so the tiles of a
/// chunk touch each other only side by side.
///
/// Where two groups touch, both add to the same pixels of the gradient of the input, first the one with the even number.
/// So a block ends only behind such a one (or with the line): then its chunk comes first too, and the order of the sums is
/// the same however the blocks are put together.
fn chunks(level: &Level, high: usize, size: usize, least: usize, mut work: impl FnMut(&Chunk)) {
    let mut chunk = Chunk::default();
    for row in 0..level.height().div_ceil(high) {
        let mut start = 0;
        for (line, width) in level.widths().iter().enumerate() {
            let tiles = width.div_ceil(WIDE);
            for column in (0..tiles).step_by(GROUP) {
                let group = Group {
                    line,
                    row,
                    column,
                    count: GROUP.min(tiles - column),
                    place: chunk.tiles,
                };
                chunk.groups.push(group);
                chunk.tiles += group.count;
                let may_end = !group.odd() || column + group.count == tiles;
                if may_end && chunk.tiles - start >= size {
                    chunk.blocks.push(start..chunk.tiles);
                    start = chunk.tiles;
                    if chunk.tiles >= least {
                        work(&std::mem::take(&mut chunk));
                        start = 0;
                    }
                }
            }
        }
        if chunk.tiles > start {
            chunk.blocks.push(start..chunk.tiles);
        }
        if chunk.tiles > 0 {
            work(&std::mem::take(&mut chunk));
        }
    }
}

/// What a pass of either direction needs.
struct Pass<'a> {
    path: KernelPath,
    p: &'a ConvParameters,
    x: &'a [f32],
    /// of x and of the convolution
    level: &'a Level,
}

/// The products of a chunk with the filters, for all points: in one piece each, or cut by tiles for many threads. (A row of
/// a product does not depend on the others, so the cut changes nothing.)
struct Products {
    points: usize,
    tiles: usize,
    size: usize,
}

impl Products {
    fn new(high: usize, tiles: usize, threads: usize) -> Self {
        // a multiple of the 6 rows the product computes together
        let size = if threads <= FEW { tiles } else { 48 };
        Self {
            points: high * WIDE_POINTS,
            tiles,
            size: size.max(1),
        }
    }

    fn count(&self) -> usize {
        self.points * self.tiles.div_ceil(self.size)
    }

    /// The point and the tiles of a piece; those of one point are not neighbours.
    fn piece(&self, i: usize) -> (usize, Range<usize>) {
        let start = i / self.points * self.size;
        (i % self.points, start..self.tiles.min(start + self.size))
    }
}

/// Tells the others that something is done when it is dropped – also by a panic, or they would wait for ever.
struct Ready<'a>(&'a AtomicBool);

impl Drop for Ready<'_> {
    fn drop(&mut self) {
        self.0.store(true, Release);
    }
}

/// Calls a pass with the numbers of its tiles: pairs of points, rows of a tile, points in this direction. 8 rows need
/// fewer products per row than 4, but not when half of them are outside the picture.
macro_rules! with_tiles {
    ($pass:ident . $method:ident ($($a:expr),*)) => {{
        let height = $pass.level.height();
        if height.div_ceil(8) * 10 < height.div_ceil(4) * 6 {
            $pass.$method::<4, 8, 10>(Points::eight(), $($a),*)
        } else {
            $pass.$method::<2, 4, 6>(Points::four(), $($a),*)
        }
    }};
}

/// z = the convolution of x [pixels, inputs] with the weights; the moments of z are gathered on the way when asked for. The
/// turned filters are left in `filters` for the way back.
#[allow(clippy::too_many_arguments)]
pub(super) fn convolve(
    path: KernelPath,
    p: &ConvParameters,
    x: &[f32],
    level: &Level,
    z: &mut [f32],
    learning: bool,
    filters: &mut Buffer,
    work: &mut Workspace,
) -> Option<Moments> {
    assert!(x.len() == level.pixels() * p.inputs && z.len() == level.pixels() * p.outputs);
    let pass = Pass { path, p, x, level };
    with_tiles!(pass.convolve(z, learning, filters, work))
}

/// Adds the gradient of the weights to `gw`, and writes the gradient of the input into `dx` when it is given; `filters`
/// are those that [`convolve`] turned, with the same weights.
#[allow(clippy::too_many_arguments)]
pub(super) fn backward(
    path: KernelPath,
    p: &ConvParameters,
    x: &[f32],
    back: &Back,
    slopes: &Slopes,
    gw: &mut [f32],
    dx: Option<&mut [f32]>,
    filters: &mut Buffer,
    work: &mut Workspace,
) {
    let level = back.conv;
    assert!(x.len() == level.pixels() * p.inputs && gw.len() == p.weight.len());
    assert!(dx.as_ref().is_none_or(|dx| dx.len() == x.len()));
    let pass = Pass { path, p, x, level };
    with_tiles!(pass.backward(back, slopes, gw, dx, filters, work));
}

impl Pass<'_> {
    fn convolve<const K: usize, const M: usize, const N: usize>(
        &self,
        points: &Points<f32, K>,
        z: &mut [f32],
        learning: bool,
        filters: &mut Buffer,
        work: &mut Workspace,
    ) -> Option<Moments> {
        let (inputs, outputs) = (self.p.inputs, self.p.outputs);
        clocked!("wino filters", {
            let u = self.turn_filters::<K, N>(points, filters);
            self.pack_filters::<N>(u, work, false);
        });
        let z = Shared::new(z);
        let zeros = vec![0.0; inputs];
        let mut sums = vec![0f64; 2 * outputs];
        let mut parts = Vec::new();
        chunks(self.level, M, block(self.p), PER_THREAD * work.threads, |chunk| {
            let (tiles, groups) = (chunk.tiles, &chunk.groups);
            let v = Turned::new(&mut work.v, N, tiles, inputs);
            let m = Turned::new(&mut work.m, N, tiles, outputs);
            let packed = &work.packed;
            let values = N * WIDE_POINTS * tiles;
            clocked!(
                "wino input",
                share(groups.len(), values * inputs, |i| {
                    self.turn_group::<K, N>(points, &zeros, groups[i], v);
                })
            );
            let products = Products::new(N, tiles, work.threads);
            clocked!(
                "wino mul",
                share(products.count(), values * inputs * outputs, |i| {
                    let (point, rows) = products.piece(i);
                    // SAFETY: V is only read now, and every product writes its own part of M
                    let (v, m) = unsafe { (v.rows(point, rows.clone()), m.rows(point, rows.clone())) };
                    let v = Rows {
                        data: v,
                        stride: inputs,
                    };
                    multiply(self.path, &v, &packed[point], rows.len(), m, outputs, false);
                })
            );
            parts.clear();
            parts.resize(groups.len() * 2 * outputs, 0.0);
            let places = Shared::new(&mut parts);
            clocked!(
                "wino output",
                share(groups.len(), values * outputs, |i| {
                    let output = Output::<K, M, N> {
                        points,
                        m,
                        level: self.level,
                        group: groups[i],
                        z,
                        center: &self.p.mean,
                        // SAFETY: every group has a place of its own
                        sums: learning.then(|| unsafe { places.part(i * 2 * outputs..(i + 1) * 2 * outputs) }),
                    };
                    dispatch(self.path, output);
                })
            );
            for part in parts.chunks_exact(2 * outputs) {
                sums.iter_mut().zip(part).for_each(|(sum, &v)| *sum += f64::from(v));
            }
        });
        learning.then(|| Moments::around(&self.p.mean, &sums, self.level.pixels()))
    }

    fn turn_group<const K: usize, const N: usize>(
        &self,
        points: &Points<f32, K>,
        zeros: &[f32],
        group: Group,
        v: Turned,
    ) {
        let input = Input::<K, N> {
            points,
            x: self.x,
            zeros,
            level: self.level,
            group,
            v,
        };
        dispatch(self.path, input);
    }

    #[allow(clippy::too_many_arguments)]
    fn backward<const K: usize, const M: usize, const N: usize>(
        &self,
        points: &Points<f32, K>,
        back: &Back,
        slopes: &Slopes,
        gw: &mut [f32],
        dx: Option<&mut [f32]>,
        filters: &mut Buffer,
        work: &mut Workspace,
    ) {
        let (inputs, outputs, level) = (self.p.inputs, self.p.outputs, self.level);
        if dx.is_some() {
            let u = Turned::new(filters, N, outputs, inputs);
            clocked!("wino filters", self.pack_filters::<N>(u, work, true));
        }
        let du = Turned::new(&mut work.du, N, outputs, inputs);
        let dx = dx.map(Shared::new);
        let zeros = vec![0.0; inputs];
        let mut first = true;
        chunks(level, M, block(self.p), PER_THREAD * work.threads, |chunk| {
            let (tiles, groups) = (chunk.tiles, &chunk.groups);
            let v = Turned::new(&mut work.v, N, tiles, inputs);
            let m = Turned::new(&mut work.m, N, tiles, outputs);
            let (packed, precision) = (&work.packed, work.precision);
            let values = N * WIDE_POINTS * tiles;
            clocked!(
                "wino back turn",
                share(groups.len(), values * (inputs + outputs), |i| {
                    let group = groups[i];
                    if let Some(dx) = dx {
                        // SAFETY: groups of a chunk clear pixels of their own, before anything is added to them
                        unsafe { group.clear::<M>(level, inputs, dx) };
                    }
                    self.turn_group::<K, N>(points, &zeros, group, v);
                    let gradient = Gradient::<K, M, N> {
                        points,
                        back,
                        slopes,
                        group,
                        m,
                    };
                    dispatch(self.path, gradient);
                })
            );
            let add_to_filters = |point: usize| {
                // SAFETY: every point has its own dU; V and M are only read until it is ready
                let (v, m, du) = unsafe { (v.matrix(point), m.matrix(point), du.matrix(point)) };
                if first {
                    du.fill(0.0);
                }
                for block in &chunk.blocks {
                    let gradient = Columns {
                        data: &m[block.start * outputs..],
                        stride: outputs,
                    };
                    let input = Rows {
                        data: &v[block.start * inputs..],
                        stride: inputs,
                    };
                    let size = (outputs, inputs, block.len());
                    multiply_long_in(precision, self.path, &gradient, &input, size, du, inputs);
                }
            };
            let to_input = |point: usize, rows: Range<usize>| {
                // SAFETY: V of these tiles is not needed any more, and every product writes its own part
                let (v, m) = unsafe { (v.rows(point, rows.clone()), m.rows(point, rows.clone())) };
                let gradient = Rows {
                    data: m,
                    stride: outputs,
                };
                multiply(self.path, &gradient, &packed[point], rows.len(), v, inputs, false);
            };
            let all = N * WIDE_POINTS;
            let work_of_all = 2 * values * inputs * outputs;
            clocked!(
                "wino back mul",
                if work.threads <= FEW {
                    // both products of a point at once, while its matrices are in the cache
                    share(all, work_of_all, |point| {
                        add_to_filters(point);
                        if dx.is_some() {
                            to_input(point, 0..tiles);
                        }
                    });
                } else {
                    // many small pieces, so that nobody waits long for the last one: first all dU, then all dV
                    let products = Products::new(N, tiles, work.threads);
                    let ready: Vec<AtomicBool> = (0..all).map(|_| AtomicBool::new(false)).collect();
                    let more = if dx.is_some() { products.count() } else { 0 };
                    share(all + more, work_of_all, |i| {
                        if i < all {
                            let _ready = Ready(&ready[i]);
                            return add_to_filters(i);
                        }
                        let (point, rows) = products.piece(i - all);
                        // pieces are taken in order, so another thread is at this dU already, if it is not done yet
                        while !ready[point].load(Acquire) {
                            std::thread::yield_now();
                        }
                        to_input(point, rows);
                    });
                }
            );
            first = false;
            let Some(dx) = dx else { return };
            // neighbours in a line add to the same pixels, so every other group waits (see `chunks`)
            for odd in [false, true] {
                let turn = groups.iter().filter(|g| g.odd() == odd);
                let turn: Vec<Group> = turn.copied().collect();
                clocked!(
                    "wino back dx",
                    share(turn.len(), values * inputs, |i| {
                        let input = InputGradient::<K, M, N> {
                            points,
                            v,
                            level,
                            group: turn[i],
                            dx,
                        };
                        dispatch(self.path, input);
                    })
                );
            }
        });
        if first {
            return; // no pixels
        }
        let gw = Shared::new(gw);
        clocked!(
            "wino back dw",
            share(outputs, N * WIDE_POINTS * inputs * outputs, |output| {
                // SAFETY: every output has weights of its own
                let gw = unsafe { gw.part(output * 9 * inputs..(output + 1) * 9 * inputs) };
                dispatch(self.path, FilterGradient::<K, N> { points, du, output, gw });
            })
        );
    }

    /// U of the filters, kept with a row per output, as the weights are.
    fn turn_filters<'a, const K: usize, const N: usize>(
        &self,
        points: &Points<f32, K>,
        filters: &'a mut Buffer,
    ) -> Turned<'a> {
        let (inputs, outputs) = (self.p.inputs, self.p.outputs);
        let u = Turned::new(filters, N, outputs, inputs);
        share(outputs, N * WIDE_POINTS * inputs * outputs, |output| {
            let w = &self.p.weight[output * 9 * inputs..(output + 1) * 9 * inputs];
            dispatch(self.path, Filter::<K, N> { points, w, u, output });
        });
        u
    }

    /// U packed for the products, in their precision: [inputs, outputs], or for the way back Uᵀ.
    fn pack_filters<const N: usize>(&self, u: Turned, work: &mut Workspace, back: bool) {
        let (inputs, outputs) = (self.p.inputs, self.p.outputs);
        let all = N * WIDE_POINTS;
        if work.packed.len() < all {
            let precision = work.precision;
            work.packed.resize_with(all, || PackedB::empty(precision));
        }
        team::each(work.packed[..all].iter_mut(), |point, packed| {
            // SAFETY: U is only read now
            let (data, stride) = (&*unsafe { u.matrix(point) }, inputs);
            if back {
                packed.set(&Rows { data, stride }, outputs, inputs);
            } else {
                packed.set(&Columns { data, stride }, inputs, outputs);
            }
        });
    }
}

/// Channels of a tile turned at a time, and most values they have.
const STRETCH: usize = 64;
const DESK: usize = WIDE_POINTS * WIDE_POINTS * STRETCH;

/// Room for the values of a stretch of channels of one tile, point after point, in the first cache.
#[repr(align(64))]
struct Desk([std::mem::MaybeUninit<f32>; DESK]);

impl Desk {
    #[inline(always)]
    fn new() -> Self {
        Self([const { std::mem::MaybeUninit::uninit() }; DESK])
    }

    #[inline(always)]
    fn as_ptr(&mut self) -> *mut f32 {
        self.0.as_mut_ptr().cast()
    }
}

/// A matrix `[rows, columns]` for each of the points of a tile (row after row of points). The turns write there directly;
/// but they do not read from there value by value: their next value is in another matrix each time, and loads from so
/// many pages wait for each other. They read from a [`Desk`], to which whole stretches of a row are moved.
#[derive(Clone, Copy)]
struct Turned<'a> {
    values: Shared<'a>,
    points: usize,
    rows: usize,
    columns: usize,
}

impl<'a> Turned<'a> {
    fn new(memory: &'a mut Buffer, high: usize, rows: usize, columns: usize) -> Self {
        let memory = memory.sized(high * WIDE_POINTS * apart(rows * columns));
        Self {
            values: Shared::new(memory),
            points: high * WIDE_POINTS,
            rows,
            columns,
        }
    }

    /// # Safety
    /// As [`Turned::rows`].
    #[inline(always)]
    unsafe fn matrix(&self, point: usize) -> &'a mut [f32] {
        self.rows(point, 0..self.rows)
    }

    /// Some rows of the matrix of a point.
    ///
    /// # Safety
    /// Nobody else writes to these rows, or uses them at all when they are written to.
    #[inline(always)]
    unsafe fn rows(&self, point: usize, rows: Range<usize>) -> &'a mut [f32] {
        assert!(rows.end <= self.rows);
        let start = point * apart(self.rows * self.columns);
        self.values
            .part(start + rows.start * self.columns..start + rows.end * self.columns)
    }

    /// Where a vector of the channels from `k` of a row lies for the first point, and the distance of the points. The
    /// turns write their values there straight away: the stores go on while they compute.
    #[inline(always)]
    fn at<L: Lanes>(&self, row: usize, k: usize) -> (*mut f32, usize) {
        self.row(row, k, L::N)
    }

    /// Moves the channels `from .. from + count` of a row from the matrices of all points to the desk.
    ///
    /// # Safety
    /// The desk has [`STRETCH`] values for each point, and nobody writes to the row.
    #[inline(always)]
    unsafe fn take<L: Lanes>(&self, row: usize, from: usize, count: usize, desk: *mut f32) {
        let (first, step) = self.row(row, from, count);
        for point in 0..self.points {
            for k in (0..count).step_by(L::N) {
                L::store(desk.add(point * STRETCH + k), L::load(first.add(point * step + k)));
            }
        }
    }

    /// Some values of a row for the first point, and the distance of the points.
    #[inline(always)]
    fn row(&self, row: usize, from: usize, count: usize) -> (*mut f32, usize) {
        assert!(row < self.rows && from + count <= self.columns);
        let step = apart(self.rows * self.columns);
        debug_assert!(self.points * step <= self.values.len());
        (self.values.as_ptr().wrapping_add(row * self.columns + from), step)
    }
}

impl Group {
    /// Height and width of the outputs of tile `t` that lie in the picture.
    #[inline(always)]
    fn inside<const M: usize>(&self, level: &Level, t: usize) -> (usize, usize) {
        let (y, x) = (self.row * M, (self.column + t) * WIDE);
        (M.min(level.height() - y), WIDE.min(level.widths()[self.line] - x))
    }

    /// Whether it waits for its neighbours in the line to add to the pixels they share.
    fn odd(&self) -> bool {
        self.column / GROUP % 2 == 1
    }

    /// Sets to zero the pixels of a map to which the group is the first to add something. The pieces of tiles overlap by a
    /// pixel: the first row and the first column under the tiles have been begun already, the ones behind them are new.
    unsafe fn clear<const M: usize>(&self, level: &Level, channels: usize, map: Shared) {
        let begun = |tile: usize, size: usize| if tile == 0 { 0 } else { tile * size + 1 };
        let width = level.widths()[self.line];
        let (from, to) = (begun(self.column, WIDE), begun(self.column + self.count, WIDE));
        for y in begun(self.row, M)..level.height().min(begun(self.row + 1, M)) {
            let start = level.pixel(self.line, y, 0);
            map.part((start + from) * channels..(start + width.min(to)) * channels)
                .fill(0.0);
        }
    }
}

/// V of the tiles of a group.
struct Input<'a, const K: usize, const N: usize> {
    points: &'a Points<f32, K>,
    x: &'a [f32],
    /// a pixel outside the picture
    zeros: &'a [f32],
    level: &'a Level,
    group: Group,
    v: Turned<'a>,
}

impl<const K: usize, const N: usize> Kernel for Input<'_, K, N> {
    #[inline(always)]
    unsafe fn run<L: Lanes>(self) {
        let Self { level, group, .. } = self;
        let (high, wide) = (self.points.vectors::<L>(), Points::eight().vectors::<L>());
        let inputs = self.zeros.len();
        let (height, width) = (level.height(), level.widths()[group.line]);
        let map = self.x.as_ptr().add(level.pixel(group.line, 0, 0) * inputs);
        for t in 0..group.count {
            let mut pixels = [[self.zeros.as_ptr(); WIDE_POINTS]; N];
            for (r, row) in pixels.iter_mut().enumerate() {
                // from one pixel above and left of the tile; those before the picture wrap around to very large numbers
                let y = (group.row * (N - 2) + r).wrapping_sub(1);
                for (c, pixel) in row.iter_mut().enumerate() {
                    let x = ((group.column + t) * WIDE + c).wrapping_sub(1);
                    if y < height && x < width {
                        *pixel = map.add((y * width + x) * inputs);
                    }
                }
            }
            for from in (0..inputs).step_by(STRETCH) {
                let count = STRETCH.min(inputs - from);
                for row in &pixels {
                    prefetch::<L>(row[1].wrapping_add(WIDE * inputs + from), WIDE, inputs, count);
                }
                for j in (0..count).step_by(L::N) {
                    let k = from + j;
                    let (v, step) = self.v.at::<L>(group.place + t, k);
                    // Bᵀ x: column by column
                    let half = array!(WIDE_POINTS, |c| {
                        turn_input::<L, K, N>(&high, array!(N, |r| L::load(pixels[r][c].add(k))))
                    });
                    // (Bᵀ x) B: row by row
                    for r in 0..N {
                        let row = turn_input::<L, 4, WIDE_POINTS>(&wide, array!(WIDE_POINTS, |c| half[c][r]));
                        for c in 0..WIDE_POINTS {
                            L::store(v.add((r * WIDE_POINTS + c) * step), row[c]);
                        }
                    }
                }
            }
        }
    }
}

/// z of the tiles of a group from M, and its sums around the center for the statistics.
struct Output<'a, const K: usize, const M: usize, const N: usize> {
    points: &'a Points<f32, K>,
    m: Turned<'a>,
    level: &'a Level,
    group: Group,
    z: Shared<'a>,
    center: &'a [f32],
    /// Σ (z − center) and Σ (z − center)² of every output
    sums: Option<&'a mut [f32]>,
}

impl<const K: usize, const M: usize, const N: usize> Kernel for Output<'_, K, M, N> {
    #[inline(always)]
    unsafe fn run<L: Lanes>(self) {
        let Self { level, group, .. } = self;
        let (high, wide) = (self.points.vectors::<L>(), Points::eight().vectors::<L>());
        let mut desk = Desk::new();
        let desk = desk.as_ptr();
        let outputs = self.center.len();
        let stride = level.widths()[group.line] * outputs;
        // nobody reads the sums that nobody asks for, but they cost nothing worth a second kernel
        let mut unused = Vec::new();
        let sums = match self.sums {
            Some(sums) => sums.as_mut_ptr(),
            None => {
                unused.resize(2 * outputs, 0.0);
                unused.as_mut_ptr()
            }
        };
        for t in 0..group.count {
            let (rows, columns) = group.inside::<M>(level, t);
            let first = level.pixel(group.line, group.row * M, (group.column + t) * WIDE) * outputs;
            debug_assert!(first + (rows - 1) * stride + columns * outputs <= self.z.len());
            let z = self.z.as_ptr().add(first);
            for from in (0..outputs).step_by(STRETCH) {
                let count = STRETCH.min(outputs - from);
                self.m.take::<L>(group.place + t, from, count, desk);
                for r in 0..rows {
                    let next = z.wrapping_add(r * stride + WIDE * outputs + from);
                    prefetch::<L>(next, WIDE, outputs, count);
                }
                for j in (0..count).step_by(L::N) {
                    let k = from + j;
                    // Aᵀ M: column by column
                    let half = array!(WIDE_POINTS, |c| {
                        let column = array!(N, |r| L::load(desk.add((r * WIDE_POINTS + c) * STRETCH + j)));
                        turn_output::<L, K, M, N>(&high, column)
                    });
                    // (Aᵀ M) A: row by row
                    let center = L::load(self.center.as_ptr().add(k));
                    let (offsets, squares) = (sums.add(k), sums.add(outputs + k));
                    let (mut offset, mut square) = (L::load(offsets), L::load(squares));
                    for r in 0..rows {
                        let row = array!(WIDE_POINTS, |c| half[c][r]);
                        let row = turn_output::<L, 4, WIDE, WIDE_POINTS>(&wide, row);
                        for c in 0..columns {
                            L::store(z.add(r * stride + c * outputs + k), row[c]);
                            let d = L::sub(row[c], center);
                            offset = L::add(offset, d);
                            square = L::mul_add(d, d, square);
                        }
                    }
                    L::store(offsets, offset);
                    L::store(squares, square);
                }
            }
        }
    }
}

/// dM of the tiles of a group: the gradient of the convolution is made for one tile after another.
struct Gradient<'a, const K: usize, const M: usize, const N: usize> {
    points: &'a Points<f32, K>,
    back: &'a Back<'a>,
    slopes: &'a Slopes,
    group: Group,
    m: Turned<'a>,
}

impl<const K: usize, const M: usize, const N: usize> Kernel for Gradient<'_, K, M, N> {
    #[inline(always)]
    unsafe fn run<L: Lanes>(self) {
        let Self { back, group, .. } = self;
        let (high, wide) = (self.points.vectors::<L>(), Points::eight().vectors::<L>());
        let mut dz = Desk::new();
        let dz = dz.as_ptr();
        let outputs = self.m.columns;
        for t in 0..group.count {
            let size = group.inside::<M>(back.conv, t);
            let corner = (group.line, group.row * M, (group.column + t) * WIDE);
            for from in (0..outputs).step_by(STRETCH) {
                let count = STRETCH.min(outputs - from);
                if size != (M, WIDE) {
                    std::ptr::write_bytes(dz, 0, M * WIDE * STRETCH); // outside the picture
                }
                back.block::<L>(
                    self.slopes,
                    corner,
                    size,
                    from..from + count,
                    dz,
                    (STRETCH, WIDE * STRETCH),
                    true,
                );
                for k in (0..count).step_by(L::N) {
                    let (m, step) = self.m.at::<L>(group.place + t, from + k);
                    // A dz: column by column
                    let half = array!(WIDE, |c| {
                        let column = array!(M, |r| L::load(dz.add((r * WIDE + c) * STRETCH + k)));
                        turn_output_back::<L, K, M, N>(&high, column)
                    });
                    // (A dz) Aᵀ: row by row
                    for r in 0..N {
                        let row = turn_output_back::<L, 4, WIDE, WIDE_POINTS>(&wide, array!(WIDE, |c| half[c][r]));
                        for c in 0..WIDE_POINTS {
                            L::store(m.add((r * WIDE_POINTS + c) * step), row[c]);
                        }
                    }
                }
            }
        }
    }
}

/// Adds B dV Bᵀ of the tiles of a group to the gradient of the input.
struct InputGradient<'a, const K: usize, const M: usize, const N: usize> {
    points: &'a Points<f32, K>,
    v: Turned<'a>,
    level: &'a Level,
    group: Group,
    dx: Shared<'a>,
}

impl<const K: usize, const M: usize, const N: usize> Kernel for InputGradient<'_, K, M, N> {
    #[inline(always)]
    unsafe fn run<L: Lanes>(self) {
        let Self { level, group, .. } = self;
        let (high, wide) = (self.points.vectors::<L>(), Points::eight().vectors::<L>());
        let mut desk = Desk::new();
        let desk = desk.as_ptr();
        let inputs = self.v.columns;
        let (height, width) = (level.height(), level.widths()[group.line]);
        let map = self.dx.as_ptr().add(level.pixel(group.line, 0, 0) * inputs);
        for t in 0..group.count {
            // the part of the piece that lies in the picture; it starts a pixel above and left of the tile
            let (y, x) = (group.row * M, (group.column + t) * WIDE);
            let rows = usize::from(y == 0)..N.min(height + 1 - y);
            let columns = usize::from(x == 0)..WIDE_POINTS.min(width + 1 - x);
            for from in (0..inputs).step_by(STRETCH) {
                let count = STRETCH.min(inputs - from);
                self.v.take::<L>(group.place + t, from, count, desk);
                for j in (0..count).step_by(L::N) {
                    let k = from + j;
                    // B dV: column by column
                    let half = array!(WIDE_POINTS, |c| {
                        let column = array!(N, |r| L::load(desk.add((r * WIDE_POINTS + c) * STRETCH + j)));
                        turn_input_back::<L, K, N>(&high, column)
                    });
                    // (B dV) Bᵀ: row by row
                    for r in rows.clone() {
                        let row = array!(WIDE_POINTS, |c| half[c][r]);
                        let row = turn_input_back::<L, 4, WIDE_POINTS>(&wide, row);
                        for c in columns.clone() {
                            let at = map.add(((y + r - 1) * width + x + c - 1) * inputs + k);
                            L::store(at, L::add(L::load(at), row[c]));
                        }
                    }
                }
            }
        }
    }
}

/// U = G w Gᵀ of the filters of one output, all its inputs.
struct Filter<'a, const K: usize, const N: usize> {
    points: &'a Points<f32, K>,
    /// [3, 3, inputs]
    w: &'a [f32],
    u: Turned<'a>,
    output: usize,
}

impl<const K: usize, const N: usize> Kernel for Filter<'_, K, N> {
    #[inline(always)]
    unsafe fn run<L: Lanes>(self) {
        let (high, wide) = (self.points.vectors::<L>(), Points::eight().vectors::<L>());
        let inputs = self.w.len() / 9;
        let w = self.w.as_ptr();
        for from in (0..inputs).step_by(STRETCH) {
            let count = STRETCH.min(inputs - from);
            for j in (0..count).step_by(L::N) {
                let k = from + j;
                let (u, step) = self.u.at::<L>(self.output, k);
                // G w: column by column
                let half = array!(3, |c| {
                    turn_filter::<L, K, N>(&high, array!(3, |r| L::load(w.add((r * 3 + c) * inputs + k))))
                });
                // (G w) Gᵀ: row by row
                for r in 0..N {
                    let row = turn_filter::<L, 4, WIDE_POINTS>(&wide, array!(3, |c| half[c][r]));
                    for c in 0..WIDE_POINTS {
                        L::store(u.add((r * WIDE_POINTS + c) * step), row[c]);
                    }
                }
            }
        }
    }
}

/// Adds Gᵀ dU G of the filters of one output to the gradient of its weights.
struct FilterGradient<'a, const K: usize, const N: usize> {
    points: &'a Points<f32, K>,
    du: Turned<'a>,
    output: usize,
    /// [3, 3, inputs]
    gw: &'a mut [f32],
}

impl<const K: usize, const N: usize> Kernel for FilterGradient<'_, K, N> {
    #[inline(always)]
    unsafe fn run<L: Lanes>(self) {
        let (high, wide) = (self.points.vectors::<L>(), Points::eight().vectors::<L>());
        let mut desk = Desk::new();
        let desk = desk.as_ptr();
        let inputs = self.gw.len() / 9;
        let gw = self.gw.as_mut_ptr();
        for from in (0..inputs).step_by(STRETCH) {
            let count = STRETCH.min(inputs - from);
            self.du.take::<L>(self.output, from, count, desk);
            for j in (0..count).step_by(L::N) {
                let k = from + j;
                // Gᵀ dU: column by column
                let half = array!(WIDE_POINTS, |c| {
                    let column = array!(N, |r| L::load(desk.add((r * WIDE_POINTS + c) * STRETCH + j)));
                    turn_filter_back::<L, K, N>(&high, column)
                });
                // (Gᵀ dU) G: row by row
                for r in 0..3 {
                    let row = array!(WIDE_POINTS, |c| half[c][r]);
                    let row = turn_filter_back::<L, 4, WIDE_POINTS>(&wide, row);
                    for c in 0..3 {
                        let at = gw.add((r * 3 + c) * inputs + k);
                        L::store(at, L::add(L::load(at), row[c]));
                    }
                }
            }
        }
    }
}
