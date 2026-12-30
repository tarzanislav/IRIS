//! The random numbers of .NET for a given seed (`new Random(seed)`), so that lines drawn here can be compared to the lines
//! of the C# learning number by number. It is the subtractive generator of D. E. Knuth (The Art of Computer Programming,
//! vol. 2, 3.2.2): each number is the difference of the numbers 55 and 34 places back, modulo 2³¹ − 1.

const MODULUS: i32 = i32::MAX;

/// Numbers that depend on the seed alone.
#[derive(Clone)]
pub struct Random {
    last: [i32; 55],
    /// the place of the oldest number
    at: usize,
}

fn difference(a: i32, b: i32) -> i32 {
    let d = a.wrapping_sub(b);
    if d < 0 {
        d.wrapping_add(MODULUS)
    } else {
        d
    }
}

impl Random {
    pub fn new(seed: i32) -> Self {
        let mut last = [0; 55];
        let mut newer = 161_803_398i32.wrapping_sub(seed.checked_abs().unwrap_or(i32::MAX));
        last[54] = newer;
        let mut value = 1;
        for i in 1..55 {
            let place = 21 * i % 55 - 1;
            last[place] = value;
            value = difference(newer, value);
            newer = last[place];
        }
        for _ in 0..4 {
            for i in 0..55 {
                last[i] = difference(last[i], last[(i + 31) % 55]);
            }
        }
        Self { last, at: 0 }
    }

    /// The next whole number, 0 … 2³¹ − 2.
    pub fn sample(&mut self) -> i32 {
        let other = if self.at < 34 { self.at + 21 } else { self.at - 34 };
        let mut value = self.last[self.at].wrapping_sub(self.last[other]);
        if value == MODULUS {
            value -= 1;
        }
        if value < 0 {
            value += MODULUS;
        }
        self.last[self.at] = value;
        self.at = if self.at == 54 { 0 } else { self.at + 1 };
        value
    }

    /// From 0 up to 1 (without it).
    pub fn unit(&mut self) -> f64 {
        f64::from(self.sample()) * (1.0 / f64::from(MODULUS))
    }

    /// `true` with the given probability.
    pub fn chance(&mut self, probability: f64) -> bool {
        self.unit() < probability
    }

    /// From 0 up to `end` (without it).
    pub fn below(&mut self, end: usize) -> usize {
        (self.unit() * end as f64) as usize
    }

    /// From `start` up to `end` (without it).
    pub fn between(&mut self, start: i32, end: i32) -> i32 {
        (self.unit() * f64::from(end - start)) as i32 + start
    }

    /// 63 random bits.
    pub fn long(&mut self) -> u64 {
        loop {
            let low = self.below(1 << 22) as u64;
            let middle = self.below(1 << 22) as u64;
            let high = self.below(1 << 20) as u64;
            let value = (low | middle << 22 | high << 44) >> 1;
            if value != i64::MAX as u64 {
                return value;
            }
        }
    }

    pub fn pick<'a, T>(&mut self, from: &'a [T]) -> &'a T {
        &from[self.below(from.len())]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numbers written down from .NET 10: `Next()`, `Next(100)`, `Next(-5, 300)`, `NextDouble()`, `NextInt64()` twice, `Next()`.
    #[test]
    fn numbers_of_dotnet() {
        let known = [
            (
                0,
                1_559_595_546,
                81,
                229,
                0.5581611914365372,
                8_356_627_538_633_988_050,
                2_524_478_499_898_402_386,
                626_863_973,
            ),
            (
                1,
                534_011_718,
                11,
                137,
                0.7716041220219825,
                3_265_843_612_360_182_373,
                5_925_603_304_370_222_110,
                61_497_087,
            ),
            (
                -5,
                726_643_700,
                28,
                75,
                0.6253758443637638,
                1_349_478_369_251_480_749,
                1_083_376_040_725_605_200,
                2_094_996_837,
            ),
            (
                i32::MIN,
                1_559_595_546,
                81,
                229,
                0.5581611914365372,
                8_356_627_538_633_988_050,
                2_524_478_499_898_402_386,
                626_863_973,
            ),
            (
                161_803_398,
                1_639_093_931,
                17,
                235,
                0.005964376500791114,
                668_645_433_333_091_929,
                8_194_488_584_285_278_662,
                264_508_410,
            ),
        ];
        for (seed, first, below, between, unit, long, longer, last) in known {
            let mut r = Random::new(seed);
            assert_eq!(
                (r.sample(), r.below(100), r.between(-5, 300)),
                (first, below, between),
                "seed {seed}"
            );
            assert_eq!(
                (r.unit(), r.long(), r.long(), r.sample()),
                (unit, long, longer, last),
                "seed {seed}"
            );
        }
    }
}
