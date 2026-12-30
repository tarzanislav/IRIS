//! Where the time of a step goes, for measuring only: with the feature `clock` every [`clocked!`] part adds its time (on
//! the calling thread, so the whole team's work of a part counts once) to a table that [`take`] empties. Without the
//! feature the parts are just their code.

#[cfg(feature = "clock")]
use std::sync::Mutex;
#[cfg(feature = "clock")]
use std::time::Instant;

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
pub(crate) struct Watch(&'static str, Instant);

#[cfg(feature = "clock")]
impl Watch {
    pub fn new(name: &'static str) -> Self {
        Self(name, Instant::now())
    }
}

#[cfg(feature = "clock")]
impl Drop for Watch {
    fn drop(&mut self) {
        let seconds = self.1.elapsed().as_secs_f64();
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
