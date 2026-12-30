//! Memory of the layers: buffers that only grow, and views that let threads write to places of their own.

use std::cell::RefCell;
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut, Range};

use iris_core::team;

/// Floats in one cache line, so that no vector of a buffer lies across two of them.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Line([f32; 16]);

/// Floats from the start of a cache line. A buffer only grows and keeps its memory from step to step: the maps of a batch
/// take hundreds of megabytes, and asking the system for them anew every time costs more than writing them.
#[derive(Default)]
pub struct Buffer {
    lines: Vec<Line>,
    length: usize,
}

impl Buffer {
    /// The first `length` floats, in which anything may be left from before.
    pub fn sized(&mut self, length: usize) -> &mut [f32] {
        let lines = length.div_ceil(16);
        if lines > self.lines.len() {
            // the smaller memory goes back before the larger one is asked for; a little more, for a slightly wider batch
            let room = lines.max(self.lines.len() + self.lines.len() / 4);
            self.lines = Vec::new();
            self.lines = vec![Line([0.0; 16]); room];
        }
        self.length = length;
        self
    }

    /// Bytes of memory it holds.
    pub fn bytes(&self) -> usize {
        size_of_val(self.lines.as_slice())
    }
}

impl Deref for Buffer {
    type Target = [f32];

    fn deref(&self) -> &[f32] {
        // SAFETY: the lines are floats without gaps, and there are at least `length` of them
        unsafe { std::slice::from_raw_parts(self.lines.as_ptr().cast(), self.length) }
    }
}

impl DerefMut for Buffer {
    fn deref_mut(&mut self) -> &mut [f32] {
        // SAFETY: as in `deref`
        unsafe { std::slice::from_raw_parts_mut(self.lines.as_mut_ptr().cast(), self.length) }
    }
}

/// An array the pieces of one work write together, each to its own places.
#[derive(Clone, Copy)]
pub(crate) struct Shared<'a> {
    values: *mut f32,
    length: usize,
    owner: PhantomData<&'a mut [f32]>,
}

// SAFETY: the places are given out only by the unsafe functions, whose callers keep the pieces apart
unsafe impl Send for Shared<'_> {}
// SAFETY: as above
unsafe impl Sync for Shared<'_> {}

impl<'a> Shared<'a> {
    pub fn new(values: &'a mut [f32]) -> Self {
        Self {
            values: values.as_mut_ptr(),
            length: values.len(),
            owner: PhantomData,
        }
    }

    /// A part of the array.
    ///
    /// # Safety
    /// Nobody else uses these places as long as the slice lives.
    #[inline(always)]
    pub unsafe fn part(&self, range: Range<usize>) -> &'a mut [f32] {
        assert!(range.start <= range.end && range.end <= self.length);
        std::slice::from_raw_parts_mut(self.values.add(range.start), range.len())
    }

    /// The first value; the caller keeps to places of its own inside [`Shared::len`].
    #[inline(always)]
    pub fn as_ptr(&self) -> *mut f32 {
        self.values
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.length
    }
}

thread_local! {
    static SCRATCH: RefCell<Buffer> = RefCell::default();
}

/// Gives `work` some floats of the thread's own scratch memory (with anything in them). Not to be nested.
pub(crate) fn with_scratch<R>(length: usize, work: impl FnOnce(&mut [f32]) -> R) -> R {
    SCRATCH.with_borrow_mut(|scratch| work(scratch.sized(length)))
}

/// Values below which one thread is done before others would come.
const SMALL: usize = 1 << 15;

/// Calls `task(i)` for every piece, on the threads of the team when there is enough work (`values` in all of them).
pub(crate) fn share(pieces: usize, values: usize, task: impl Fn(usize) + Sync) {
    if values < SMALL {
        (0..pieces).for_each(task);
    } else {
        team::run(pieces, &task);
    }
}
