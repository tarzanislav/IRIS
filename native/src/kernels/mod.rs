//! Kernels of the translator – the arithmetic of a Marian model exactly as in C# (`Numerics/Kernels.cs`, `RowKernels.cs`,
//! `Matrix.cs`), so that a translation comes out the same to the bit.
//!
//! IRIS has two arithmetics by processor, and so has this core:
//! - **A** (AVX2 + FMA, the usual x64 release): dense layers have one accumulator of 8 lanes with FMA per output, the lanes
//!   are summed in the order ((0+1)+(2+3))+((4+5)+(6+7)), the rest of the row one by one without FMA, at last
//!   `sum·scale + bias` without FMA; the dot product of attention (`Dot`) has 8 lanes without FMA; the e^x of log-softmax
//!   fuses multiplication and addition.
//! - **B** (the -compat release, x64 without AVX2): 4 lanes without FMA, an int8 row is widened to float first.
//!
//! Paths ([`KernelPath`]): A with AVX2 + FMA (`avx2`, x86-64, detected at run time), A with NEON (`neon`, ARM64 – the same
//! arithmetic of 2 × 4 lanes with `vfmaq_f32`), A without intrinsics (the reference – an array of lanes and `mul_add`, the
//! same to the bit, for tests and need) and B with SSE2 (`sse2`, x64 without AVX2) or in
//! plain Rust (elsewhere, for tests). The variable
//! `IRIS_CORE_KERNELS=a|b|ref` forces a path. Rust never fuses multiplication and addition by itself, `mul_add` is only
//! where the C# code has FMA. int8 weights are widened to float in the register (no integer arithmetic). Every output of a
//! dense layer is computed the same way alone and in a batch, so a row gives the same result for one sentence, in a beam
//! and in a batch of sentences.
//!
//! The softmax of attention and the rest of log-softmax call `expf` of libm (as C# through `MathF.Exp`), LayerNorm sums in
//! double, positions are computed in double through `sin`, `cos`, `pow`.

mod exp;

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(target_arch = "x86_64")]
mod sse2;

use std::ops::Range;
use std::sync::OnceLock;

use super::matrix::{Matrix, Weights};
use super::team;

#[cfg(target_arch = "x86_64")]
use exp::exp_a4;
pub(crate) use exp::{exp_a, exp_b};

/// Environment variable that forces the kernels: `a` (vector A), `b`, `ref` (A without intrinsics).
pub const VARIABLE: &str = "IRIS_CORE_KERNELS";

/// Arithmetic of the computation (see the module).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arithmetic {
    /// AVX2 + FMA
    A,
    /// the -compat release (no AVX2)
    B,
}

/// Which code computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KernelPath {
    /// A with AVX2 + FMA (x86-64)
    Avx2,
    /// A with NEON (ARM64)
    Neon,
    /// A without intrinsics (an array of lanes and `mul_add`)
    Reference,
    /// B: 4 lanes without FMA
    B,
}

impl KernelPath {
    /// The path for this processor: A with AVX2 + FMA or NEON, else B; the variable [`VARIABLE`] can force another. Found once
    /// per run of the program.
    pub fn preferred() -> KernelPath {
        static PATH: OnceLock<KernelPath> = OnceLock::new();
        *PATH.get_or_init(|| {
            let forced = std::env::var(VARIABLE).ok();
            match forced.as_deref().map(str::trim) {
                Some("b" | "B") => KernelPath::B,
                Some("ref" | "REF") => KernelPath::Reference,
                Some("a" | "A") => KernelPath::vector_a().unwrap_or(KernelPath::Reference),
                _ => KernelPath::vector_a().unwrap_or(KernelPath::B),
            }
        })
    }

    /// The vector path of arithmetic A when the processor has it.
    pub fn vector_a() -> Option<KernelPath> {
        #[cfg(target_arch = "x86_64")]
        {
            (is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")).then_some(KernelPath::Avx2)
        }
        #[cfg(target_arch = "aarch64")]
        {
            Some(KernelPath::Neon)
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            None
        }
    }

    /// Paths that run on this processor (for tests).
    pub fn available() -> Vec<KernelPath> {
        let mut paths: Vec<KernelPath> = KernelPath::vector_a().into_iter().collect();
        paths.extend([KernelPath::Reference, KernelPath::B]);
        paths
    }

    pub fn arithmetic(self) -> Arithmetic {
        match self {
            KernelPath::B => Arithmetic::B,
            _ => Arithmetic::A,
        }
    }

    /// Name of the path ("AVX2 + FMA", "NEON", "reference", "B").
    pub fn name(self) -> &'static str {
        match self {
            KernelPath::Avx2 => "AVX2 + FMA",
            KernelPath::Neon => "NEON",
            KernelPath::Reference => "reference",
            KernelPath::B => "B (no FMA)",
        }
    }

    /// The path that really runs: a vector path the processor does not have is replaced by the reference.
    fn effective(self) -> KernelPath {
        match self {
            KernelPath::Avx2 | KernelPath::Neon if KernelPath::vector_a() != Some(self) => KernelPath::Reference,
            other => other,
        }
    }
}

/// A weight of a dense layer (float32 or int8) and how it is widened to float – one by one and by eight into a register of
/// the vector path.
pub(crate) trait Weight: Copy + Send + Sync {
    fn f(self) -> f32;
    #[cfg(target_arch = "x86_64")]
    unsafe fn load_avx(p: *const Self) -> std::arch::x86_64::__m256;
    #[cfg(target_arch = "aarch64")]
    unsafe fn load_neon(p: *const Self) -> (std::arch::aarch64::float32x4_t, std::arch::aarch64::float32x4_t);
}

impl Weight for f32 {
    #[inline(always)]
    fn f(self) -> f32 {
        self
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load_avx(p: *const f32) -> std::arch::x86_64::__m256 {
        avx2::load_f32(p)
    }
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn load_neon(p: *const f32) -> (std::arch::aarch64::float32x4_t, std::arch::aarch64::float32x4_t) {
        neon::load_f32(p)
    }
}

impl Weight for i8 {
    #[inline(always)]
    fn f(self) -> f32 {
        f32::from(self)
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load_avx(p: *const i8) -> std::arch::x86_64::__m256 {
        avx2::load_i8(p)
    }
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn load_neon(p: *const i8) -> (std::arch::aarch64::float32x4_t, std::arch::aarch64::float32x4_t) {
        neon::load_i8(p)
    }
}

/// Sum of eight lanes in the order of .NET (`Vector256.Sum`): ((0+1)+(2+3))+((4+5)+(6+7)).
#[inline(always)]
pub(crate) fn sum8(e: [f32; 8]) -> f32 {
    ((e[0] + e[1]) + (e[2] + e[3])) + ((e[4] + e[5]) + (e[6] + e[7]))
}

/// Sum of four lanes in the order of .NET (`Vector128.Sum`): (0+1)+(2+3).
#[inline(always)]
fn sum4(e: [f32; 4]) -> f32 {
    (e[0] + e[1]) + (e[2] + e[3])
}

/// y[t, o] = (x[t] · W[o]) × scale[o] + b[o] for all `n` rows of x; W is `[outputs, inputs]` (as in PyTorch), x has
/// `n × inputs` values, y `n × outputs`.
pub fn linear(path: KernelPath, x: &[f32], n: usize, w: &Matrix, bias: Option<&[f32]>, y: &mut [f32]) {
    let (inputs, outputs) = (w.columns(), w.rows());
    assert!(
        x.len() >= n * inputs && y.len() >= n * outputs && bias.is_none_or(|b| b.len() >= outputs),
        "dense layer: sizes do not match (n {n}, inputs {inputs}, outputs {outputs})"
    );
    let path = path.effective();
    let y = Output::new(y);
    let compute = |range: Range<usize>| {
        let v = Layer {
            inputs,
            outputs,
            range,
            bias,
        };
        match w.weights() {
            Weights::F32(values) => linear_s(path, x, n, values, None, &v, &y),
            Weights::I8 { values, scales } => linear_s(path, x, n, values, Some(scales), &v, &y),
        }
    };
    let work = n * inputs * outputs;
    if work < 2 * PIECE || !team::has_team() {
        return compute(0..outputs);
    }
    // each piece computes its own outputs (whole tiles of 8), so no two threads write the same value
    let step = (outputs * PIECE).div_ceil(work).next_multiple_of(8).max(8);
    team::run(outputs.div_ceil(step), &|i| {
        compute(i * step..((i + 1) * step).min(outputs))
    });
}

/// Multiplications in one piece of work for a thread: some 10 µs, so that sharing them out costs little and a thread
/// that is slower or busy with something else takes fewer of them.
const PIECE: usize = 1 << 18;

/// Where the results of a dense layer go: shared by the threads that compute it, each of which writes other places.
pub(crate) struct Output<'a> {
    values: *mut f32,
    length: usize,
    owner: std::marker::PhantomData<&'a mut [f32]>,
}

// SAFETY: threads only write, each the outputs of its own range (see `linear`)
unsafe impl Sync for Output<'_> {}

impl<'a> Output<'a> {
    fn new(y: &'a mut [f32]) -> Self {
        Self {
            values: y.as_mut_ptr(),
            length: y.len(),
            owner: std::marker::PhantomData,
        }
    }

    #[inline(always)]
    fn set(&self, i: usize, value: f32) {
        assert!(i < self.length);
        // SAFETY: inside the array, and no other thread writes this place (see above)
        unsafe { self.values.add(i).write(value) }
    }
}

/// Sizes and bias of a dense layer.
pub(crate) struct Layer<'a> {
    pub inputs: usize,
    pub outputs: usize,
    /// the outputs to compute now
    pub range: Range<usize>,
    pub bias: Option<&'a [f32]>,
}

impl Layer<'_> {
    #[inline(always)]
    pub fn offset(&self, o: usize) -> f32 {
        self.bias.map_or(0.0, |b| b[o])
    }
}

#[inline(always)]
pub(crate) fn scale(scales: Option<&[f32]>, o: usize) -> f32 {
    scales.map_or(1.0, |m| m[o])
}

fn linear_s<V: Weight>(path: KernelPath, x: &[f32], n: usize, w: &[V], scales: Option<&[f32]>, v: &Layer, y: &Output) {
    assert!(w.len() >= v.inputs * v.outputs && v.range.end <= v.outputs);
    match path {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the path Avx2 only when AVX2 and FMA were detected (`effective`); sizes checked above
        KernelPath::Avx2 => unsafe { avx2::linear(x, n, w, scales, v, y) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: every ARM64 processor has NEON; sizes checked above
        KernelPath::Neon => unsafe { neon::linear(x, n, w, scales, v, y) },
        #[cfg(target_arch = "x86_64")]
        KernelPath::B => sse2::linear(x, n, w, scales, v, y),
        #[cfg(not(target_arch = "x86_64"))]
        KernelPath::B => linear_b(x, n, w, scales, v, y),
        _ => linear_ref(x, n, w, scales, v, y),
    }
}

/// A without intrinsics: one accumulator of 8 lanes with FMA per output.
fn linear_ref<V: Weight>(x: &[f32], n: usize, w: &[V], scales: Option<&[f32]>, v: &Layer, y: &Output) {
    for o in v.range.clone() {
        let row = &w[o * v.inputs..(o + 1) * v.inputs];
        let (m, b) = (scale(scales, o), v.offset(o));
        for t in 0..n {
            let s = dot_fma8(&x[t * v.inputs..(t + 1) * v.inputs], row);
            y.set(t * v.outputs + o, s * m + b);
        }
    }
}

/// Σ x·w: 8 lanes with FMA, lanes summed in the order of .NET, the rest one by one without FMA.
#[inline(always)]
fn dot_fma8<V: Weight>(x: &[f32], w: &[V]) -> f32 {
    let (xs, _) = x.as_chunks::<8>();
    let whole = xs.len() * 8;
    let mut acc = [0f32; 8];
    for (xc, wc) in xs.iter().zip(w[..whole].as_chunks::<8>().0) {
        for l in 0..8 {
            acc[l] = xc[l].mul_add(wc[l].f(), acc[l]);
        }
    }
    let mut s = sum8(acc);
    for (a, b) in x[whole..].iter().zip(&w[whole..]) {
        s += a * b.f();
    }
    s
}

/// B: an int8 row is widened to float, then `Dot` of 4 lanes without FMA; float32 without a scale.
#[cfg(any(test, not(target_arch = "x86_64")))]
fn linear_b<V: Weight>(x: &[f32], n: usize, w: &[V], scales: Option<&[f32]>, v: &Layer, y: &Output) {
    let mut row = vec![0f32; v.inputs];
    for o in v.range.clone() {
        for (r, h) in row.iter_mut().zip(&w[o * v.inputs..(o + 1) * v.inputs]) {
            *r = h.f();
        }
        let b = v.offset(o);
        for t in 0..n {
            let s = dot_b(&x[t * v.inputs..(t + 1) * v.inputs], &row);
            // C#: float32 `Dot + bias`, int8 `Dot × scale + bias`
            y.set(t * v.outputs + o, scales.map_or(s + b, |m| s * m[o] + b));
        }
    }
}

/// `Kernels.Dot` – dot product without FMA (attention): A 8 lanes, B 4 lanes.
pub fn dot(path: KernelPath, a: &[f32], b: &[f32]) -> f32 {
    let b = &b[..a.len()];
    match path.effective() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the path Avx2 only when AVX2 was detected (`effective`); equal lengths
        KernelPath::Avx2 => unsafe { avx2::dot(a, b) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: every ARM64 processor has NEON; equal lengths
        KernelPath::Neon => unsafe { neon::dot(a, b) },
        #[cfg(target_arch = "x86_64")]
        KernelPath::B => sse2::dot(a, b),
        #[cfg(not(target_arch = "x86_64"))]
        KernelPath::B => dot_b(a, b),
        _ => dot8(a, b),
    }
}

/// A: 8 lanes without FMA.
#[inline(always)]
fn dot8(a: &[f32], b: &[f32]) -> f32 {
    let (asx, _) = a.as_chunks::<8>();
    let whole = asx.len() * 8;
    let mut acc = [0f32; 8];
    for (ac, bc) in asx.iter().zip(b[..whole].as_chunks::<8>().0) {
        for l in 0..8 {
            acc[l] += ac[l] * bc[l];
        }
    }
    let mut s = sum8(acc);
    for (x, y) in a[whole..].iter().zip(&b[whole..]) {
        s += x * y;
    }
    s
}

/// B: 4 lanes without FMA.
#[cfg(any(test, not(target_arch = "x86_64")))]
#[inline(always)]
fn dot_b(a: &[f32], b: &[f32]) -> f32 {
    let (asx, _) = a.as_chunks::<4>();
    let whole = asx.len() * 4;
    let mut acc = [0f32; 4];
    for (ac, bc) in asx.iter().zip(b[..whole].as_chunks::<4>().0) {
        for l in 0..4 {
            acc[l] += ac[l] * bc[l];
        }
    }
    let mut s = sum4(acc);
    for (x, y) in a[whole..].iter().zip(&b[whole..]) {
        s += x * y;
    }
    s
}

/// `Math.Max` / `MathF.Max` of .NET: NaN wins, +0 is greater than −0 (the result does not depend on the order).
#[inline(always)]
pub(crate) fn max_net(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        a
    } else if b.is_nan() {
        b
    } else if a > b {
        a
    } else if b > a || a.is_sign_negative() {
        b
    } else {
        a
    }
}

/// The greatest value of a row as `max_net` folds it in order.
fn maximum(path: KernelPath, row: &[f32]) -> f32 {
    let in_order = || row.iter().fold(f32::NEG_INFINITY, |m, &v| max_net(m, v));
    match path.effective() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the path Avx2 only when AVX2 was detected
        KernelPath::Avx2 => unsafe { avx2::maximum(row) }.unwrap_or_else(in_order),
        _ => in_order(),
    }
}

/// Σ exp(x − max): e^x by eight as `Vector256.Exp` of .NET into two groups of four doubles, the rest `expf`.
#[inline(always)]
pub(super) fn sum_exp_with(row: &[f32], max: f32, exp: impl Fn(f32) -> f32) -> f64 {
    let (eights, rest) = row.as_chunks::<8>();
    let mut acc = [0f64; 8];
    for c in eights {
        for k in 0..8 {
            acc[k] += f64::from(exp(c[k] - max));
        }
    }
    let t = [acc[0] + acc[4], acc[1] + acc[5], acc[2] + acc[6], acc[3] + acc[7]];
    let mut sum = (t[0] + t[1]) + (t[2] + t[3]);
    for &v in rest {
        sum += f64::from((v - max).exp());
    }
    sum
}

fn sum_exp(path: KernelPath, row: &[f32], max: f32) -> f64 {
    match path.effective() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the path Avx2 only when AVX2 and FMA were detected
        KernelPath::Avx2 => unsafe { avx2::sum_exp(row, max) },
        KernelPath::B => sum_exp_with(row, max, exp_b),
        _ => sum_exp_with(row, max, exp_a),
    }
}

/// Log-softmax of a row in place; the sum of exponentials in double (`Kernels.LogSoftmax`).
pub fn log_softmax(path: KernelPath, row: &mut [f32]) {
    let max = maximum(path, row);
    let log = sum_exp(path, row, max).ln() as f32;
    for v in row.iter_mut() {
        *v = *v - max - log;
    }
}

/// log Σ exp(x), the sum in double (`Kernels.LogSumExp`).
pub fn log_sum_exp(path: KernelPath, row: &[f32]) -> f64 {
    let max = maximum(path, row);
    if max == f32::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    f64::from(max) + sum_exp(path, row, max).ln()
}

/// Softmax of a row in place (attention): `expf`, the sum in float in order.
pub fn softmax(row: &mut [f32]) {
    let max = row.iter().fold(f32::NEG_INFINITY, |m, &v| max_net(m, v));
    let mut sum = 0f32;
    for v in row.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in row.iter_mut() {
        *v /= sum;
    }
}

/// LayerNorm of each of `n` rows in place: mean and variance in double, then
/// `(x − m) · scale · gain + bias` in float.
pub fn layer_norm(x: &mut [f32], n: usize, width: usize, gain: &[f32], bias: &[f32], eps: f32) {
    for row in x[..n * width].chunks_exact_mut(width) {
        let mut sum = 0f64;
        for &v in row.iter() {
            sum += f64::from(v);
        }
        let mean = sum / width as f64;
        let mut squares = 0f64;
        for &v in row.iter() {
            let d = f64::from(v) - mean;
            squares += d * d;
        }
        let m = mean as f32;
        let scale = (1.0 / (squares / width as f64 + f64::from(eps)).sqrt()) as f32;
        for ((v, &g), &b) in row.iter_mut().zip(gain).zip(bias) {
            *v = (*v - m) * scale * g + b;
        }
    }
}

/// a += b by elements.
pub fn add_to(a: &mut [f32], b: &[f32]) {
    for (x, y) in a.iter_mut().zip(b) {
        *x += y;
    }
}

/// y += a · x by elements (without FMA).
pub fn add_scaled(y: &mut [f32], x: &[f32], a: f32) {
    for (v, w) in y.iter_mut().zip(x) {
        *v += a * w;
    }
}

/// SiLU ("swish"): x · σ(x) in place, as `x / (1 + e^−x)` in C#.
pub fn silu(x: &mut [f32]) {
    for v in x {
        *v /= 1.0 + (-*v).exp();
    }
}

/// ReLU: max(0, x) in place (`MathF.Max`).
pub fn relu(x: &mut [f32]) {
    for v in x {
        *v = max_net(0.0, *v);
    }
}

/// Index of the greatest value; of equals the first (as argmax of PyTorch).
pub fn argmax(x: &[f32]) -> usize {
    let mut best = 0;
    for i in 1..x.len() {
        if x[i] > x[best] {
            best = i;
        }
    }
    best
}

/// Sinusoidal positions of Marian: sin(pos / 10000^(2k/dim)) in the first half of the vector, cos of the same angles in the
/// second; in double, rounded to float (as C# and the reference).
pub fn positions(count: usize, dim: usize) -> Vec<f32> {
    let mut t = vec![0f32; count * dim];
    let sine_count = dim.div_ceil(2);
    let angle = |p: f64, k: usize| p / 10000f64.powf(2.0 * k as f64 / dim as f64);
    for (pos, row) in t.chunks_exact_mut(dim).enumerate() {
        let p = pos as f64;
        let (sines, cosines) = row.split_at_mut(sine_count);
        for (k, v) in sines.iter_mut().enumerate() {
            *v = angle(p, k).sin() as f32;
        }
        for (k, v) in cosines.iter_mut().enumerate() {
            *v = angle(p, k).cos() as f32;
        }
    }
    t
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    /// The plain sum of exponentials as the path Avx2 computed it before it had vectors of its own.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn plain_fma(row: &[f32], max: f32) -> f64 {
        sum_exp_with(row, max, exp_a)
    }

    /// The vector greatest value and sum of exponentials of AVX2 give to the bit what the plain code gives – also with
    /// infinities, zeros of both signs, NaN and values outside the bounds of e^x, at every length of the rest of a row.
    #[test]
    fn avx2_softmax_parts_equal_plain() {
        if KernelPath::vector_a() != Some(KernelPath::Avx2) {
            return;
        }
        let mut seed = 11u32;
        let mut number = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed
        };
        let odd = [
            f32::NEG_INFINITY,
            f32::INFINITY,
            0.0,
            -0.0,
            f32::NAN,
            120.0,
            -150.0,
            88.5,
            -103.5,
        ];
        for round in 0..3000 {
            let length = 1 + (number() % 300) as usize;
            let mut row: Vec<f32> = (0..length).map(|_| (number() >> 8) as f32 / 4e5 - 20.0).collect();
            // some rows with odd values in odd places, some with all values the same
            for _ in 0..round % 4 {
                let place = number() as usize % length;
                row[place] = odd[number() as usize % odd.len()];
            }
            if round % 10 == 0 {
                let same = odd[number() as usize % odd.len()];
                row.iter_mut().for_each(|v| *v = same);
            }
            let plain = row.iter().fold(f32::NEG_INFINITY, |m, &v| max_net(m, v));
            let max = maximum(KernelPath::Avx2, &row);
            assert_eq!(max.to_bits(), plain.to_bits(), "maximum, round {round}");
            for max in [plain, row[0], f32::NAN] {
                // SAFETY: AVX2 and FMA were detected above
                let vector = unsafe { avx2::sum_exp(&row, max) };
                // SAFETY: as above
                let plain = unsafe { plain_fma(&row, max) };
                assert_eq!(vector.to_bits(), plain.to_bits(), "sum of exponentials, round {round}");
            }
        }
    }

    /// SSE2 gives to the bit what the plain Rust of arithmetic B does, for every size of tile and rest of a row.
    #[test]
    fn sse2_equals_plain_b() {
        let mut seed = 7u32;
        let mut number = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as i32 as f32 / 8e6 - 1.0
        };
        for (inputs, outputs) in [(1, 1), (3, 9), (4, 8), (7, 3), (16, 17), (45, 11)] {
            for n in 1..=9 {
                let x: Vec<f32> = (0..n * inputs).map(|_| number()).collect();
                let w: Vec<f32> = (0..outputs * inputs).map(|_| number()).collect();
                let w8: Vec<i8> = w.iter().map(|v| (v * 127.0) as i8).collect();
                let more: Vec<f32> = (0..outputs).map(|_| number()).collect();
                for bias in [None, Some(&more[..])] {
                    let v = Layer {
                        inputs,
                        outputs,
                        range: 0..outputs,
                        bias,
                    };
                    let mut y = vec![vec![0f32; n * outputs]; 4];
                    linear_b(&x, n, &w, None, &v, &Output::new(&mut y[0]));
                    sse2::linear(&x, n, &w, None, &v, &Output::new(&mut y[1]));
                    linear_b(&x, n, &w8, Some(&more), &v, &Output::new(&mut y[2]));
                    sse2::linear(&x, n, &w8, Some(&more), &v, &Output::new(&mut y[3]));
                    let bits = |y: &[f32]| y.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(&y[0]), bits(&y[1]), "f32 {inputs}→{outputs}, n {n}");
                    assert_eq!(bits(&y[2]), bits(&y[3]), "int8 {inputs}→{outputs}, n {n}");
                }
            }
        }
    }
}
