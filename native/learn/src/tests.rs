//! What the tests of the parts have in common.

/// Made-up numbers between −1 and 1.
pub struct Numbers(pub u32);

impl Numbers {
    pub fn take(&mut self, count: usize) -> Vec<f32> {
        let next = |_| {
            self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (self.0 >> 8) as f32 / (1 << 23) as f32 - 1.0
        };
        (0..count).map(next).collect()
    }
}

pub fn same_bits(a: &[Vec<f32>], b: &[Vec<f32>]) -> bool {
    let bits = |v: &[Vec<f32>]| {
        v.iter()
            .map(|v| v.iter().map(|v| v.to_bits()).collect())
            .collect::<Vec<Vec<u32>>>()
    };
    bits(a) == bits(b)
}

/// The greatest difference, relative to the greatest value.
pub fn difference(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let greatest = b.iter().fold(1e-30f32, |m, v| m.max(v.abs()));
    a.iter().zip(b).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / greatest
}

/// The cosine of the angle between two vectors, in f64 (1 for two zeros).
pub fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (&a, &b) in a.iter().zip(b) {
        let (a, b) = (f64::from(a), f64::from(b));
        (ab, aa, bb) = (ab + a * b, aa + a * a, bb + b * b);
    }
    if aa == 0.0 && bb == 0.0 {
        1.0
    } else {
        ab / (aa * bb).sqrt()
    }
}

/// Arrays of one file of testdata: a count (u32) and the values (f32), one array after another.
pub struct Arrays(std::vec::IntoIter<u8>);

pub fn golden(name: &str) -> Arrays {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("testdata")
        .join(name);
    Arrays(std::fs::read(path).expect("golden data").into_iter())
}

impl Arrays {
    fn four(&mut self) -> [u8; 4] {
        std::array::from_fn(|_| self.0.next().expect("the file goes on"))
    }

    pub fn next(&mut self) -> Vec<f32> {
        let count = u32::from_le_bytes(self.four());
        (0..count).map(|_| f32::from_le_bytes(self.four())).collect()
    }

    pub fn is_empty(&self) -> bool {
        self.0.len() == 0
    }
}
