//! The grain of paper: noise from the generator xorshift64 (13, 7, 17), one step for each pixel, row after row. A step
//! needs the step before it, so the generator cannot be computed side by side as it is. But its steps are linear over the
//! numbers modulo 2, so it can also leap: `n` steps are the polynomial `xⁿ` modulo the characteristic polynomial of
//! the generator, some sixty steps with a few additions. Eight rows are therefore computed at once, each from its own place
//! in the one sequence, and every pixel gets the same number as if they came one by one.

use super::lanes::Lanes;

/// The characteristic polynomial of the generator without its x⁶⁴ (bit i = the coefficient of xⁱ).
const CHARACTERISTIC: u64 = 0x013E_D4A3_5891_3201;

/// One step of the generator.
#[inline(always)]
pub fn step(mut state: u64) -> u64 {
    state ^= state << 13;
    state ^= state >> 7;
    state ^ state << 17
}

/// A fixed number of steps made at once.
#[derive(Clone, Copy)]
pub struct Leap(u64);

impl Leap {
    pub fn new(steps: usize) -> Self {
        let by_x = |p: u64| p << 1 ^ if p >> 63 == 1 { CHARACTERISTIC } else { 0 };
        let square = |p: u64| {
            (0..64)
                .rev()
                .fold(0, |sum, i| by_x(sum) ^ if p >> i & 1 == 1 { p } else { 0 })
        };
        let bits = usize::BITS - steps.leading_zeros();
        Self((0..bits).rev().fold(1, |p, i| {
            let p = square(p);
            if steps >> i & 1 == 1 {
                by_x(p)
            } else {
                p
            }
        }))
    }

    pub fn one(self, mut state: u64) -> u64 {
        let mut sum = 0;
        for i in 0..64 {
            sum ^= if self.0 >> i & 1 == 1 { state } else { 0 };
            state = step(state);
        }
        sum
    }

    /// The same for eight generators.
    #[inline(always)]
    pub fn eight<L: Lanes>(self, l: L, mut state: L::U) -> L::U {
        let mut sum = l.load_u(&[0; 8]);
        for i in 0..64 {
            if self.0 >> i & 1 == 1 {
                sum = l.xor_u(sum, state);
            }
            state = l.step_u(state);
        }
        sum
    }
}

#[cfg(test)]
mod tests {
    use super::super::lanes::{Job, Level, Plain};
    use super::*;

    #[test]
    fn a_leap_is_its_steps() {
        struct Eight(Leap, [u64; 8]);
        impl Job for Eight {
            type Out = [u64; 8];
            #[inline(always)]
            fn run<L: Lanes>(self, l: L) -> [u64; 8] {
                let mut to = [0; 8];
                l.store_u(self.0.eight(l, l.load_u(&self.1)), &mut to);
                to
            }
        }
        let start: [u64; 8] = std::array::from_fn(|i| 0x9E37_79B9_7F4A_7C15 >> i | 1);
        for steps in [0, 1, 2, 63, 64, 65, 1000, 12_345] {
            let slow = start.map(|s| (0..steps).fold(s, |s, _| step(s)));
            let leap = Leap::new(steps);
            assert_eq!(start.map(|s| leap.one(s)), slow, "{steps}");
            assert_eq!(Level::Plain(Plain).run(Eight(leap, start)), slow, "{steps}");
        }
    }
}
