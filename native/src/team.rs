//! A small team of threads for one sentence: the products of a layer are divided among them, dozens of times per word of
//! the translation, so handing out work has to cost microseconds. Members wait for the next piece of work awake for a
//! moment and fall asleep only when none comes. What a piece computes does not depend on who computes it, so the result
//! is the same to the bit with any number of threads.

use std::cell::{Cell, UnsafeCell};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::{Mutex, PoisonError};
use std::thread::{self, Thread};
use std::time::{Duration, Instant};

/// How long a member waits awake: longer than the parts of a step that one thread computes alone.
const AWAKE: Duration = Duration::from_micros(300);

/// Work for the team: `task(i)` for every piece i.
type Task<'a> = &'a (dyn Fn(usize) + Sync);

struct Shared {
    /// threads of the team, the leader included
    threads: usize,
    /// the task of the leader; valid only while `open`
    task: UnsafeCell<Task<'static>>,
    pieces: AtomicUsize,
    /// next piece to take
    next: AtomicUsize,
    /// members may join the work
    open: AtomicBool,
    /// members that have come to look at the work and have not left yet
    inside: AtomicUsize,
    /// a piece has panicked
    failed: AtomicBool,
    finished: AtomicBool,
    /// members asleep, and all of them to be woken
    asleep: AtomicUsize,
    members: Mutex<Vec<Thread>>,
}

// SAFETY: `task` is written only by the leader while no member is inside and the work is closed (see `Shared::run`)
unsafe impl Sync for Shared {}

thread_local! {
    /// the team this thread leads now
    static TEAM: Cell<Option<&'static Shared>> = const { Cell::new(None) };
}

/// Runs `work` with a team of `threads` (this one included): [`run`] called inside divides its pieces among them.
pub(crate) fn with_team<R>(threads: usize, work: impl FnOnce() -> R) -> R {
    if threads <= 1 {
        return work();
    }
    let shared = Shared {
        threads,
        task: UnsafeCell::new(&|_| {}),
        pieces: AtomicUsize::new(0),
        next: AtomicUsize::new(0),
        open: AtomicBool::new(false),
        inside: AtomicUsize::new(0),
        failed: AtomicBool::new(false),
        finished: AtomicBool::new(false),
        asleep: AtomicUsize::new(0),
        members: Mutex::default(),
    };
    /// Lets the members go when the work ends, also by a panic, and puts back the team that was here before.
    struct Leading<'a>(&'a Shared, Option<&'static Shared>);
    impl Drop for Leading<'_> {
        fn drop(&mut self) {
            TEAM.set(self.1);
            self.0.finished.store(true, SeqCst);
            self.0.wake();
        }
    }
    thread::scope(|scope| {
        for _ in 1..threads {
            // fewer members are no error, only slower
            let _ = thread::Builder::new().spawn_scoped(scope, || shared.serve());
        }
        // SAFETY: the reference is taken back by `Leading` before `shared` ends, and it never leaves this thread
        let lasting = unsafe { std::mem::transmute::<&Shared, &'static Shared>(&shared) };
        let _leading = Leading(&shared, TEAM.replace(Some(lasting)));
        work()
    })
}

/// Threads of the team this thread leads now (itself included), 1 without a team.
pub(crate) fn threads() -> usize {
    TEAM.get().map_or(1, |team| team.threads)
}

/// Whether this thread leads a team now.
pub(crate) fn has_team() -> bool {
    TEAM.get().is_some()
}

/// Calls `task(i)` for every i < pieces, on the threads of the team of this thread, or here when it has none.
pub(crate) fn run(pieces: usize, task: Task) {
    match TEAM.get() {
        Some(team) if pieces > 1 => {
            // a task that itself calls `run` computes that part alone
            let _alone = Alone(TEAM.replace(None));
            team.run(pieces, task);
        }
        _ => (0..pieces).for_each(task),
    }
}

/// Calls `work(i, item)` for every item, the items divided among the threads of the team; the results in their order.
pub(crate) fn each<T: Send, R: Send>(items: impl Iterator<Item = T>, work: impl Fn(usize, T) -> R + Sync) -> Vec<R> {
    if !has_team() {
        return items.enumerate().map(|(i, item)| work(i, item)).collect();
    }
    // each item has a piece of its own, so nobody ever waits for these locks
    let places: Vec<Mutex<(Option<T>, Option<R>)>> = items.map(|item| Mutex::new((Some(item), None))).collect();
    run(places.len(), &|i| {
        let mut place = places[i].lock().unwrap_or_else(PoisonError::into_inner);
        place.1 = place.0.take().map(|item| work(i, item));
    });
    let results = places
        .into_iter()
        .map(|p| p.into_inner().unwrap_or_else(PoisonError::into_inner).1);
    results.map(|r| r.expect("every piece is done")).collect()
}

struct Alone(Option<&'static Shared>);

impl Drop for Alone {
    fn drop(&mut self) {
        TEAM.set(self.0);
    }
}

impl Shared {
    fn run(&self, pieces: usize, task: Task) {
        // SAFETY: the work is closed and nobody is inside (the end of the run before waited for that), so nobody reads the
        // task; the reference is not used after this function, because it closes the work and waits for everybody again
        unsafe { *self.task.get() = std::mem::transmute::<Task, Task<'static>>(task) };
        self.pieces.store(pieces, SeqCst);
        self.next.store(0, SeqCst);
        /// Closes the work also when a piece of the leader panics.
        struct Open<'a>(&'a Shared);
        impl Drop for Open<'_> {
            fn drop(&mut self) {
                self.0.open.store(false, SeqCst);
                let mut turns = 0u32;
                while self.0.inside.load(SeqCst) != 0 {
                    turns += 1;
                    pause(turns);
                }
            }
        }
        {
            self.open.store(true, SeqCst);
            let _open = Open(self);
            if self.asleep.load(SeqCst) > 0 {
                self.wake();
            }
            self.take_pieces(task);
        }
        // taken back, so that the next work of the team does not fail because of this one
        assert!(!self.failed.swap(false, SeqCst), "a thread of the team failed");
    }

    fn take_pieces(&self, task: Task) {
        let pieces = self.pieces.load(SeqCst);
        loop {
            let i = self.next.fetch_add(1, SeqCst);
            if i >= pieces {
                return;
            }
            task(i);
        }
    }

    fn wake(&self) {
        let members = self.members.lock().unwrap_or_else(PoisonError::into_inner);
        members.iter().for_each(Thread::unpark);
    }

    /// The life of a member.
    fn serve(&self) {
        self.members
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(thread::current());
        let mut idle: Option<Instant> = None;
        let mut turns = 0u32;
        while !self.finished.load(SeqCst) {
            if self.open.load(SeqCst) && self.next.load(SeqCst) < self.pieces.load(SeqCst) {
                self.inside.fetch_add(1, SeqCst);
                // the work may have been closed before the leader could see this member; then it may not touch the task
                if self.open.load(SeqCst) {
                    // SAFETY: the work is open and the leader waits for `inside` before it closes it for good
                    let task = unsafe { *self.task.get() };
                    let pieces = std::panic::AssertUnwindSafe(|| self.take_pieces(task));
                    if std::panic::catch_unwind(pieces).is_err() {
                        self.failed.store(true, SeqCst);
                    }
                }
                self.inside.fetch_sub(1, SeqCst);
                idle = None;
                continue;
            }
            turns = turns.wrapping_add(1);
            pause(turns);
            if turns.is_multiple_of(64) && idle.get_or_insert_with(Instant::now).elapsed() > AWAKE {
                self.asleep.fetch_add(1, SeqCst);
                // work opened after this look finds the member among those asleep and wakes it
                if !self.open.load(SeqCst) && !self.finished.load(SeqCst) {
                    thread::park();
                }
                self.asleep.fetch_sub(1, SeqCst);
                idle = None;
            }
        }
    }
}

/// Waits a moment awake, and every now and then lets another thread have the processor: when it has fewer free cores than
/// the team has members, the one that is waited for may be the one that does not run.
fn pause(turns: u32) {
    if turns.is_multiple_of(32) {
        thread::yield_now();
    } else {
        std::hint::spin_loop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_piece_is_done_once() {
        for threads in [1, 2, 3, 8] {
            with_team(threads, || {
                assert_eq!(has_team(), threads > 1);
                for round in 0..2000usize {
                    let pieces = round % 17;
                    let counts: Vec<AtomicUsize> = (0..pieces).map(|_| AtomicUsize::new(0)).collect();
                    run(pieces, &|i| {
                        counts[i].fetch_add(1, SeqCst);
                    });
                    assert!(counts.iter().all(|c| c.load(SeqCst) == 1), "round {round}");
                    if round.is_multiple_of(500) {
                        thread::sleep(Duration::from_millis(2)); // the members fall asleep and wake again
                    }
                }
            });
            assert!(!has_team());
        }
    }

    #[test]
    fn work_inside_work_and_panics() {
        let sum = AtomicUsize::new(0);
        let add = |i| {
            sum.fetch_add(i, SeqCst);
        };
        with_team(3, || {
            run(4, &|_| run(5, &|i| add(i)));
            assert_eq!(sum.load(SeqCst), 40);
            with_team(2, || run(3, &|i| add(i)));
            assert_eq!(sum.load(SeqCst), 43);
            assert!(has_team(), "the outer team is back");
        });
        let result = std::panic::catch_unwind(|| with_team(3, || run(50, &|i| assert_ne!(i, 7, "piece"))));
        assert!(
            result.is_err(),
            "a panic of a piece reaches the leader and nobody hangs"
        );
        assert!(!has_team());
    }
}
