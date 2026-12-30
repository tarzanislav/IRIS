//! Where the time of a step goes, for measuring only: with the feature `clock` every [`clocked!`] part adds its time to a
//! table that [`take`] empties. Without the feature the parts are just their code.
//!
//! The time is that of the calling thread on a processor (from Linux; elsewhere the time on the clock): others at the
//! same computer then change little of it, and the work of the team counts once, at the calling thread.

#[cfg(feature = "clock")]
use std::sync::Mutex;
use std::sync::OnceLock;
use std::time::Instant;

/// Seconds the calling thread has spent on a processor (Linux); elsewhere seconds on the clock.
pub fn thread_seconds() -> f64 {
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    {
        #[repr(C)]
        struct Time {
            seconds: i64,
            nanoseconds: i64,
        }
        extern "C" {
            fn clock_gettime(clock: i32, time: *mut Time) -> i32;
        }
        const THREAD_ON_PROCESSOR: i32 = 3;
        let mut time = Time {
            seconds: 0,
            nanoseconds: 0,
        };
        // SAFETY: the function of the C library of the system only writes the time
        if unsafe { clock_gettime(THREAD_ON_PROCESSOR, &mut time) } == 0 {
            return time.seconds as f64 + time.nanoseconds as f64 * 1e-9;
        }
    }
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64()
}

/// Seconds and calls of every part, in the order they were first seen.
#[cfg(feature = "clock")]
static TABLE: Mutex<Vec<(&'static str, f64, usize)>> = Mutex::new(Vec::new());

/// Runs `$body` as the part `$name`.
macro_rules! clocked {
    ($name:expr, $body:expr) => {{
        #[cfg(feature = "clock")]
        let _watch = $crate::clock::Watch::new($name);
        $body
    }};
}
pub(crate) use clocked;

/// Adds the time from its making to its dropping to a part.
#[cfg(feature = "clock")]
pub(crate) struct Watch(&'static str, f64);

#[cfg(feature = "clock")]
impl Watch {
    pub fn new(name: &'static str) -> Self {
        Self(name, thread_seconds())
    }
}

#[cfg(feature = "clock")]
impl Drop for Watch {
    fn drop(&mut self) {
        let seconds = thread_seconds() - self.1;
        let mut table = TABLE.lock().unwrap_or_else(|e| e.into_inner());
        match table.iter_mut().find(|(name, ..)| *name == self.0) {
            Some(part) => (part.1, part.2) = (part.1 + seconds, part.2 + 1),
            None => table.push((self.0, seconds, 1)),
        }
    }
}

/// The parts measured since the last call: name, seconds and calls.
#[cfg(feature = "clock")]
pub fn take() -> Vec<(&'static str, f64, usize)> {
    std::mem::take(&mut *TABLE.lock().unwrap_or_else(|e| e.into_inner()))
}
