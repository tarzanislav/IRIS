//! The numbers of Winograd's filtering F(m, 3) – m outputs of a filter of 3 weights from n = m + 2 inputs and n products –
//! and the turns made of them, for one row or column of vectors.
//!
//! The filter and the reversed outputs are taken as polynomials and multiplied by their values at n points: 0, ∞ and the
//! pairs ±p. In a pair everything comes twice, once with the signs of the odd powers turned, so a turn first sums the even
//! and the odd powers by themselves and then adds and subtracts them: half the work.
//!
//! How much of the rounding of float32 is left in the result depends on the points alone. The usual ones (1, 2, ½ …) are
//! convenient on paper; for a processor any number is as good as another, and so these are the ones with the smallest error
//! that was found. With 8 outputs a side, the error is about 10⁻⁵ of the result (root of the mean square, two thirds of
//! what the usual points would give), with 4 it is under 10⁻⁶.

use std::sync::OnceLock;

use crate::conv::Lanes;

/// Makes an array of `$length` values, `$value` for every `$i`. (Not set to zeros before: the compiler would do that, in a
/// loop that runs for every few pixels.)
macro_rules! array {
    ($length:expr, |$i:ident| $value:expr) => {{
        let mut a = [const { std::mem::MaybeUninit::uninit() }; $length];
        for $i in 0..$length {
            a[$i].write($value);
        }
        // SAFETY: every value has been written
        $crate::conv::winograd::points::written(&a)
    }};
}
pub(super) use array;

/// # Safety
/// All the values have been written.
#[inline(always)]
pub(super) unsafe fn written<T: Copy, const N: usize>(a: &[std::mem::MaybeUninit<T>; N]) -> [T; N] {
    a.as_ptr().cast::<[T; N]>().read()
}

/// The turns of F(2K, 3): numbers of the pairs of points i in rows, of the even and odd powers j in columns.
pub(super) struct Points<T, const K: usize> {
    /// B: input 2j + 2 and 2j + 1 at the point p
    x_even: [[T; K]; K],
    x_odd: [[T; K]; K],
    /// the same at 0 (and input 0 once) and at ∞ (and the last input once)
    x_zero: [T; K],
    x_infinity: [T; K],
    /// A: output 2j and 2j + 1 at the point p
    z_even: [[T; K]; K],
    z_odd: [[T; K]; K],
    /// G: weight 0, 1 and 2 at the point p
    w: [[T; 3]; K],
}

impl Points<f32, 2> {
    /// F(4, 3)
    pub fn four() -> &'static Self {
        static POINTS: OnceLock<Points<f32, 2>> = OnceLock::new();
        POINTS.get_or_init(|| Self::new([0.7, 1.4]))
    }
}

impl Points<f32, 4> {
    /// F(8, 3)
    pub fn eight() -> &'static Self {
        static POINTS: OnceLock<Points<f32, 4>> = OnceLock::new();
        POINTS.get_or_init(|| Self::new([0.4, 0.8, 1.3, 2.2]))
    }
}

impl<const K: usize> Points<f32, K> {
    /// A and G hold the powers of the points; B is the inverse of all n powers, turned: a row of it has the coefficients of
    /// the polynomial that is 1 at its point and 0 at the others. Every row of A and G is divided by its largest value and
    /// the row of B multiplied by it, so that no point weighs more than another.
    fn new(points: [f64; K]) -> Self {
        /// Π (s − p²) over the points, without one of them, as coefficients of the powers of s.
        fn product<const K: usize>(points: &[f64; K], without: Option<usize>) -> Vec<f64> {
            let mut c = vec![1.0];
            for (_, p) in points.iter().enumerate().filter(|(q, _)| Some(*q) != without) {
                c.push(0.0);
                for j in (0..c.len()).rev() {
                    c[j] = if j > 0 { c[j - 1] } else { 0.0 } - p * p * c[j];
                }
            }
            c
        }
        let mut t = Self {
            x_even: [[0.0; K]; K],
            x_odd: [[0.0; K]; K],
            x_zero: [0.0; K],
            x_infinity: [0.0; K],
            z_even: [[0.0; K]; K],
            z_odd: [[0.0; K]; K],
            w: [[0.0; 3]; K],
        };
        let all = product(&points, None);
        for j in 0..K {
            t.x_zero[j] = (all[j + 1] / all[0]) as f32;
            t.x_infinity[j] = all[j] as f32;
        }
        for (i, p) in points.into_iter().enumerate() {
            // (s + p √s) · Π (s − q²) over the other points, 1 at √s = p
            let others = product(&points, Some(i));
            let value: f64 = others.iter().rev().fold(0.0, |sum, c| sum * p * p + c);
            let largest_z = p.powi(2 * K as i32 - 1).max(1.0);
            let largest_w = (p * p).max(1.0);
            let scale = largest_z * largest_w / (2.0 * p * p * value);
            for j in 0..K {
                t.x_even[i][j] = (scale * others[j]) as f32;
                t.x_odd[i][j] = (scale * p * others[j]) as f32;
                t.z_even[i][j] = (p.powi(2 * j as i32) / largest_z) as f32;
                t.z_odd[i][j] = (p.powi(2 * j as i32 + 1) / largest_z) as f32;
            }
            t.w[i] = [1.0, p, p * p].map(|power| (power / largest_w) as f32);
        }
        t
    }

    /// Every number in all lanes of a vector.
    #[inline(always)]
    pub unsafe fn vectors<L: Lanes>(&self) -> Points<L::V, K> {
        Points {
            x_even: array!(K, |i| array!(K, |j| L::splat(self.x_even[i][j]))),
            x_odd: array!(K, |i| array!(K, |j| L::splat(self.x_odd[i][j]))),
            x_zero: array!(K, |j| L::splat(self.x_zero[j])),
            x_infinity: array!(K, |j| L::splat(self.x_infinity[j])),
            z_even: array!(K, |i| array!(K, |j| L::splat(self.z_even[i][j]))),
            z_odd: array!(K, |i| array!(K, |j| L::splat(self.z_odd[i][j]))),
            w: array!(K, |i| array!(3, |j| L::splat(self.w[i][j]))),
        }
    }
}

/// Σ c · v for 2 or 4 values, written out so that no loop is left of it.
#[inline(always)]
unsafe fn dot<L: Lanes, const K: usize>(c: [L::V; K], v: [L::V; K]) -> L::V {
    let mut sum = L::mul_add(c[1], v[1], L::mul(c[0], v[0]));
    if K > 2 {
        sum = L::mul_add(c[3], v[3], L::mul_add(c[2], v[2], sum));
    }
    sum
}

/// The vectors `first`, `first` + 2 …
#[inline(always)]
unsafe fn every_other<L: Lanes, const K: usize, const N: usize>(v: &[L::V; N], first: usize) -> [L::V; K] {
    array!(K, |i| v[first + 2 * i])
}

/// The values at 0, at every pair of points from the sums of its even and odd powers, and at ∞.
#[inline(always)]
unsafe fn values<L: Lanes, const K: usize, const N: usize>(
    zero: L::V,
    even: [L::V; K],
    odd: [L::V; K],
    infinity: L::V,
) -> [L::V; N] {
    array!(N, |i| {
        if i == 0 {
            zero
        } else if i == N - 1 {
            infinity
        } else if i % 2 == 1 {
            L::add(even[i / 2], odd[i / 2])
        } else {
            L::sub(even[i / 2 - 1], odd[i / 2 - 1])
        }
    })
}

/// Sums and differences of the values at p and −p.
#[inline(always)]
unsafe fn pairs<L: Lanes, const K: usize, const N: usize>(v: &[L::V; N]) -> ([L::V; K], [L::V; K]) {
    (
        array!(K, |i| L::add(v[2 * i + 1], v[2 * i + 2])),
        array!(K, |i| L::sub(v[2 * i + 1], v[2 * i + 2])),
    )
}

/// Column `j` of a matrix.
#[inline(always)]
unsafe fn column<V: Copy, const K: usize, const W: usize>(matrix: &[[V; W]; K], j: usize) -> [V; K] {
    array!(K, |i| matrix[i][j])
}

/// The input at the points: `N` = 2K + 2 values in the order 0, p₁, −p₁, p₂ … ∞.
#[inline(always)]
pub(super) unsafe fn turn_input<L: Lanes, const K: usize, const N: usize>(
    p: &Points<L::V, K>,
    x: [L::V; N],
) -> [L::V; N] {
    let (even, odd) = (every_other::<L, K, N>(&x, 2), every_other::<L, K, N>(&x, 1));
    values::<L, K, N>(
        L::add(x[0], dot::<L, K>(p.x_zero, even)),
        array!(K, |i| dot::<L, K>(p.x_even[i], even)),
        array!(K, |i| dot::<L, K>(p.x_odd[i], odd)),
        L::add(x[N - 1], dot::<L, K>(p.x_infinity, odd)),
    )
}

/// The reverse of [`turn_input`] (its matrix turned), for the gradients.
#[inline(always)]
pub(super) unsafe fn turn_input_back<L: Lanes, const K: usize, const N: usize>(
    p: &Points<L::V, K>,
    v: [L::V; N],
) -> [L::V; N] {
    let (even, odd) = pairs::<L, K, N>(&v);
    array!(N, |i| {
        if i == 0 {
            v[0]
        } else if i == N - 1 {
            v[N - 1]
        } else if i % 2 == 0 {
            let j = i / 2 - 1;
            L::mul_add(p.x_zero[j], v[0], dot::<L, K>(column(&p.x_even, j), even))
        } else {
            let j = i / 2;
            L::mul_add(p.x_infinity[j], v[N - 1], dot::<L, K>(column(&p.x_odd, j), odd))
        }
    })
}

/// The `M` = 2K outputs from the products at the points.
#[inline(always)]
pub(super) unsafe fn turn_output<L: Lanes, const K: usize, const M: usize, const N: usize>(
    p: &Points<L::V, K>,
    m: [L::V; N],
) -> [L::V; M] {
    let (even, odd) = pairs::<L, K, N>(&m);
    array!(M, |i| {
        let j = i / 2;
        if i == 0 {
            L::add(dot::<L, K>(column(&p.z_even, j), even), m[0])
        } else if i == M - 1 {
            L::add(dot::<L, K>(column(&p.z_odd, j), odd), m[N - 1])
        } else if i % 2 == 0 {
            dot::<L, K>(column(&p.z_even, j), even)
        } else {
            dot::<L, K>(column(&p.z_odd, j), odd)
        }
    })
}

/// The reverse of [`turn_output`]: the gradients of the outputs at the points.
#[inline(always)]
pub(super) unsafe fn turn_output_back<L: Lanes, const K: usize, const M: usize, const N: usize>(
    p: &Points<L::V, K>,
    z: [L::V; M],
) -> [L::V; N] {
    let (even, odd) = (every_other::<L, K, M>(&z, 0), every_other::<L, K, M>(&z, 1));
    values::<L, K, N>(
        z[0],
        array!(K, |i| dot::<L, K>(p.z_even[i], even)),
        array!(K, |i| dot::<L, K>(p.z_odd[i], odd)),
        z[M - 1],
    )
}

/// A row or column of a filter at the points.
#[inline(always)]
pub(super) unsafe fn turn_filter<L: Lanes, const K: usize, const N: usize>(
    p: &Points<L::V, K>,
    w: [L::V; 3],
) -> [L::V; N] {
    values::<L, K, N>(
        w[0],
        array!(K, |i| L::mul_add(p.w[i][0], w[0], L::mul(p.w[i][2], w[2]))),
        array!(K, |i| L::mul(p.w[i][1], w[1])),
        w[2],
    )
}

/// The reverse of [`turn_filter`].
#[inline(always)]
pub(super) unsafe fn turn_filter_back<L: Lanes, const K: usize, const N: usize>(
    p: &Points<L::V, K>,
    u: [L::V; N],
) -> [L::V; 3] {
    let (even, odd) = pairs::<L, K, N>(&u);
    [
        L::add(u[0], dot::<L, K>(column(&p.w, 0), even)),
        dot::<L, K>(column(&p.w, 1), odd),
        L::add(u[N - 1], dot::<L, K>(column(&p.w, 2), even)),
    ]
}
