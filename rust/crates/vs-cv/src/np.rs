//! numpy's arithmetic, in numpy's order. A sum of floats depends on the order
//! it is taken in; these take it as numpy does, so limits set in the Python
//! app fall on the same side here.
use crate::mat::Mat;

pub trait Float: Copy + PartialOrd + std::ops::Add<Output = Self> + std::ops::Sub<Output = Self>
    + std::ops::Mul<Output = Self> + std::ops::Div<Output = Self> + std::ops::Neg<Output = Self> {
    const ZERO: Self;
    fn of(v: f64) -> Self;
    fn f64(self) -> f64;
    fn root(self) -> Self;
    fn size(self) -> Self;
}
macro_rules! float { ($($t:ty),*) => { $(impl Float for $t {
    const ZERO: Self = 0.0;
    fn of(v: f64) -> Self { v as $t }
    fn f64(self) -> f64 { self as f64 }
    fn root(self) -> Self { self.sqrt() }
    fn size(self) -> Self { self.abs() }
})* } }
float!(f32, f64);

/// numpy's pairwise sum over one contiguous run.
pub fn sum<T: Float>(a: &[T]) -> T {
    let n = a.len();
    if n < 8 {
        return a.iter().fold(T::ZERO, |s, v| s + *v);
    }
    if n <= 128 {
        let mut r: [T; 8] = a[..8].try_into().expect("8 items");
        let whole = n - n % 8;
        for c in a[8..whole].chunks_exact(8) {
            for (s, v) in r.iter_mut().zip(c) {
                *s = *s + *v;
            }
        }
        let head = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        return a[whole..].iter().fold(head, |s, v| s + *v);
    }
    let half = n / 2 - (n / 2) % 8;
    sum(&a[..half]) + sum(&a[half..])
}
pub fn mean<T: Float>(a: &[T]) -> T {
    T::of(sum(a).f64() / a.len() as f64)
}
/// `a.var(ddof=ddof)`
pub fn var<T: Float>(a: &[T], ddof: usize) -> T {
    let m = mean(a);
    let sq: Vec<T> = a.iter().map(|v| (*v - m) * (*v - m)).collect();
    T::of(sum(&sq).f64() / a.len().saturating_sub(ddof) as f64)
}
pub fn std<T: Float>(a: &[T], ddof: usize) -> T {
    var(a, ddof).root()
}
/// `np.linalg.norm` of a short vector
pub fn norm<T: Float>(a: &[T]) -> T {
    a.iter().fold(T::ZERO, |s, v| s + *v * *v).root()
}

/// `np.dot(a, b)` of 32-bit numbers. numpy leaves it to the computer's own
/// library, so its last digits differ between computers; on a Mac that library
/// is Accelerate, elsewhere the exact sum is used.
pub fn dot32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    #[cfg(target_os = "macos")]
    {
        extern "C" {
            fn cblas_sdot(n: i32, x: *const f32, dx: i32, y: *const f32, dy: i32) -> f32;
        }
        // SAFETY: both slices hold n numbers.
        unsafe { cblas_sdot(a.len() as i32, a.as_ptr(), 1, b.as_ptr(), 1) }
    }
    #[cfg(not(target_os = "macos"))]
    {
        a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum::<f64>() as f32
    }
}

/// `a @ b.T`: every row of `a` with every row of `b`, both `d` wide.
pub fn products(a: &[f32], b: &[f32], d: usize) -> Vec<f32> {
    let (n, m) = (a.len() / d, b.len() / d);
    assert!(a.len() == n * d && b.len() == m * d);
    let mut out = vec![0f32; n * m];
    #[cfg(target_os = "macos")]
    {
        #[allow(clippy::too_many_arguments)]
        extern "C" {
            fn cblas_sgemm(order: i32, ta: i32, tb: i32, n: i32, m: i32, k: i32, alpha: f32, a: *const f32, la: i32,
                           b: *const f32, lb: i32, beta: f32, c: *mut f32, lc: i32);
        }
        let (ni, mi, di) = (n as i32, m as i32, d as i32);
        // SAFETY: row order, b turned; the three lengths were checked above.
        unsafe {
            cblas_sgemm(101, 111, 112, ni, mi, di, 1.0, a.as_ptr(), di, b.as_ptr(), di, 0.0, out.as_mut_ptr(), mi.max(1));
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let (di, mi) = (d as isize, m as isize);
        // SAFETY: strides of row-order a and out, and of b read by columns.
        unsafe {
            matrixmultiply::sgemm(n, d, m, 1.0, a.as_ptr(), di, 1, b.as_ptr(), 1, di, 0.0, out.as_mut_ptr(), mi, 1);
        }
    }
    out
}

/// mean and std of an 8-bit picture, every channel together
pub fn mean_u8(m: &Mat) -> f64 {
    let total: u64 = (0..m.rows()).map(|y| m.row::<u8>(y).iter().map(|v| *v as u64).sum::<u64>()).sum();
    total as f64 / (m.rows() * m.cols() * m.channels()) as f64
}
pub fn std_u8(m: &Mat) -> f64 {
    let mean = mean_u8(m);
    let sq: Vec<f64> = (0..m.rows())
        .flat_map(|y| m.row::<u8>(y).iter().map(|v| (*v as f64 - mean) * (*v as f64 - mean)))
        .collect();
    (sum(&sq) / sq.len() as f64).sqrt()
}

/// `np.gradient(a)`, half differences inside and one-sided ones at the ends.
pub fn gradient(a: &[f32]) -> Vec<f32> {
    let n = a.len();
    let mut d = vec![0f32; n];
    if n < 2 {
        return d;
    }
    for i in 1..n - 1 {
        d[i] = (a[i + 1] - a[i - 1]) / 2.0;
    }
    d[0] = a[1] - a[0];
    d[n - 1] = a[n - 1] - a[n - 2];
    d
}

fn virtual_index(n: usize, q: f64) -> (usize, usize, f64) {
    let v = (n - 1) as f64 * (q / 100.0);
    let lo = v.floor();
    let i = (lo as usize).min(n - 1);
    (i, (i + 1).min(n - 1), v - lo)
}
fn two<T: Copy + PartialOrd>(a: &mut [T], i: usize, j: usize) -> (T, T) {
    let cmp = |x: &T, y: &T| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal);
    let (_, lo, rest) = a.select_nth_unstable_by(i, cmp);
    let lo = *lo;
    let hi = if j == i { lo } else { *rest.iter().min_by(|x, y| cmp(x, y)).expect("j > i") };
    (lo, hi)
}
/// `np.percentile(a, q)`
pub fn percentile_u8(a: &[u8], q: f64) -> f64 {
    let (i, j, t) = virtual_index(a.len(), q);
    let (lo, hi) = two(&mut a.to_vec(), i, j);
    // the difference is taken in 8 bits
    let d = hi.wrapping_sub(lo) as f64;
    if t >= 0.5 { hi as f64 - d * (1.0 - t) } else { lo as f64 + d * t }
}
/// `np.percentile(a, q)` for one plain number q: the answer keeps 32 bits.
pub fn percentile_f32(a: &[f32], q: f64) -> f32 {
    let (i, j, t) = virtual_index(a.len(), q);
    let (lo, hi) = two(&mut a.to_vec(), i, j);
    let (d, t32) = (hi - lo, t as f32);
    if t >= 0.5 { hi - d * ((1.0 - t) as f32) } else { lo + d * t32 }
}
/// `np.percentile(a, (q, ...))`: several at once are taken in 64 bits.
pub fn percentiles_f32(a: &[f32], qs: &[f64]) -> Vec<f64> {
    let mut v = a.to_vec();
    qs.iter()
        .map(|q| {
            let (i, j, t) = virtual_index(v.len(), *q);
            let (lo, hi) = two(&mut v, i, j);
            let d = (hi - lo) as f64;
            if t >= 0.5 { hi as f64 - d * (1.0 - t) } else { lo as f64 + d * t }
        })
        .collect()
}
pub fn percentile_f64(a: &[f64], q: f64) -> f64 {
    let (i, j, t) = virtual_index(a.len(), q);
    let (lo, hi) = two(&mut a.to_vec(), i, j);
    let d = hi - lo;
    if t >= 0.5 { hi - d * (1.0 - t) } else { lo + d * t }
}
pub fn median_f64(a: &[f64]) -> f64 {
    let mut v = a.to_vec();
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
}
pub fn median_f32(a: &[f32]) -> f32 {
    let mut v = a.to_vec();
    v.sort_by(f32::total_cmp);
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
}
/// The median of whole numbers 0-255: a half when it falls between two.
pub fn median_u8(a: &[u8]) -> f64 {
    let mut h = [0usize; 256];
    a.iter().for_each(|v| h[*v as usize] += 1);
    let nth = |k: usize| {
        let mut seen = 0;
        h.iter().position(|c| { seen += c; seen > k }).unwrap_or(0) as f64
    };
    let n = a.len();
    if n % 2 == 1 { nth(n / 2) } else { (nth(n / 2 - 1) + nth(n / 2)) / 2.0 }
}

/// `np.linspace(a, b, n)`
pub fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    if n == 1 {
        return vec![a];
    }
    let step = (b - a) / (n - 1) as f64;
    let mut v: Vec<f64> = (0..n).map(|i| i as f64 * step + a).collect();
    if let Some(l) = v.last_mut() {
        *l = b;
    }
    v
}
/// `np.arange(a, b, step)`
pub fn arange(a: f64, b: f64, step: f64) -> Vec<f64> {
    let n = ((b - a) / step).ceil().max(0.0) as usize;
    let delta = (a + step) - a;
    (0..n).map(|i| if i == 1 { a + step } else { a + i as f64 * delta }).collect()
}
pub fn argmax<T: PartialOrd + Copy>(a: &[T]) -> usize {
    let mut b = 0;
    for (i, v) in a.iter().enumerate() {
        if *v > a[b] {
            b = i;
        }
    }
    b
}
pub fn argmin<T: PartialOrd + Copy>(a: &[T]) -> usize {
    let mut b = 0;
    for (i, v) in a.iter().enumerate() {
        if *v < a[b] {
            b = i;
        }
    }
    b
}

/// `a.argsort()`: numpy's quicksort, whose order among equals is its own.
pub fn argsort<T: PartialOrd + Copy>(v: &[T]) -> Vec<usize> {
    let mut t: Vec<usize> = (0..v.len()).collect();
    if v.is_empty() {
        return t;
    }
    let (mut l, mut r) = (0isize, v.len() as isize - 1);
    let mut stack: Vec<(isize, isize, i32)> = vec![];
    let mut depth = 2 * v.len().ilog2() as i32;
    let val = |t: &[usize], i: isize| v[t[i as usize]];
    loop {
        if depth < 0 {
            heap(v, &mut t[l as usize..=r as usize]);
        } else {
            while r - l > 15 {
                let m = l + ((r - l) >> 1);
                if val(&t, m) < val(&t, l) {
                    t.swap(m as usize, l as usize);
                }
                if val(&t, r) < val(&t, m) {
                    t.swap(r as usize, m as usize);
                }
                if val(&t, m) < val(&t, l) {
                    t.swap(m as usize, l as usize);
                }
                let p = val(&t, m);
                let (mut i, mut j) = (l, r - 1);
                t.swap(m as usize, j as usize);
                loop {
                    i += 1;
                    while val(&t, i) < p {
                        i += 1;
                    }
                    j -= 1;
                    while p < val(&t, j) {
                        j -= 1;
                    }
                    if i >= j {
                        break;
                    }
                    t.swap(i as usize, j as usize);
                }
                t.swap(i as usize, (r - 1) as usize);
                depth -= 1;
                if i - l < r - i {
                    stack.push((i + 1, r, depth));
                    r = i - 1;
                } else {
                    stack.push((l, i - 1, depth));
                    l = i + 1;
                }
            }
            for i in l + 1..=r {
                let (vi, vp) = (t[i as usize], val(&t, i));
                let mut j = i;
                while j > l && vp < val(&t, j - 1) {
                    t[j as usize] = t[j as usize - 1];
                    j -= 1;
                }
                t[j as usize] = vi;
            }
        }
        let Some((a, b, d)) = stack.pop() else { return t };
        (l, r, depth) = (a, b, d);
    }
}
fn heap<T: PartialOrd + Copy>(v: &[T], t: &mut [usize]) {
    let n = t.len();
    let sift = |t: &mut [usize], mut i: usize, n: usize| {
        let tmp = t[i - 1];
        let mut j = i * 2;
        while j <= n {
            if j < n && v[t[j - 1]] < v[t[j]] {
                j += 1;
            }
            if v[tmp] < v[t[j - 1]] {
                t[i - 1] = t[j - 1];
                i = j;
                j += j;
            } else {
                break;
            }
        }
        t[i - 1] = tmp;
    };
    for l in (1..=n / 2).rev() {
        sift(t, l, n);
    }
    for k in (1..n).rev() {
        t.swap(0, k);
        sift(t, 1, k);
    }
}

/// a * b + c as numpy's own C code is compiled: in one rounding on ARM, in two
/// on a PC. The last digit of a drawn number differs between the two.
fn times_plus(a: f64, b: f64, c: f64) -> f64 {
    if cfg!(target_arch = "aarch64") { a.mul_add(b, c) } else { a * b + c }
}

/// `np.random.default_rng(seed)`
pub struct Rng {
    state: u128,
    inc: u128,
    half: Option<u32>,
}
const PCG_MUL: u128 = 0x2360_ED05_1FC6_5DA4_4385_DF64_9FCC_F645;
impl Rng {
    pub fn new(seed: u32) -> Self {
        // numpy's SeedSequence: the seed stirred into a pool of four words
        let mut k = 0x43b0_d7e5u32;
        let mut stir = |v: u32| {
            let v = v ^ k;
            k = k.wrapping_mul(0x931e_8875);
            let v = v.wrapping_mul(k);
            v ^ v >> 16
        };
        let mut pool = [seed, 0, 0, 0].map(&mut stir);
        for from in 0..4 {
            for to in (0..4).filter(|to| *to != from) {
                let v = pool[to].wrapping_mul(0xca01_f9dd).wrapping_sub(stir(pool[from]).wrapping_mul(0x4973_f715));
                pool[to] = v ^ v >> 16;
            }
        }
        let mut k = 0x8b51_f9ddu32;
        let w: [u64; 8] = std::array::from_fn(|i| {
            let v = pool[i % 4] ^ k;
            k = k.wrapping_mul(0x58f3_8ded);
            let v = v.wrapping_mul(k);
            (v ^ v >> 16) as u64
        });
        let q = |i: usize| ((w[i] | w[i + 1] << 32) as u128) << 64 | (w[i + 2] | w[i + 3] << 32) as u128;
        let inc = q(4) << 1 | 1;
        let state = inc.wrapping_add(q(0)).wrapping_mul(PCG_MUL).wrapping_add(inc);
        Rng { state, inc, half: None }
    }
    pub fn seed0() -> Self {
        Self::new(0)
    }
    fn next64(&mut self) -> u64 {
        self.state = self.state.wrapping_mul(PCG_MUL).wrapping_add(self.inc);
        let x = (self.state >> 64) as u64 ^ self.state as u64;
        x.rotate_right((self.state >> 122) as u32)
    }
    fn next32(&mut self) -> u32 {
        if let Some(h) = self.half.take() {
            return h;
        }
        let v = self.next64();
        self.half = Some((v >> 32) as u32);
        v as u32
    }
    /// A whole number 0 ..= top.
    fn upto(&mut self, top: u32) -> u32 {
        if top == 0 {
            return 0;
        }
        let n = top as u64 + 1;
        let mut m = self.next32() as u64 * n;
        if (m as u32 as u64) < n {
            let floor = (u32::MAX - top) as u64 % n;
            while (m as u32 as u64) < floor {
                m = self.next32() as u64 * n;
            }
        }
        (m >> 32) as u32
    }
    /// `rng.integers(n)`
    pub fn below(&mut self, n: usize) -> usize {
        self.upto(n as u32 - 1) as usize
    }
    /// `rng.shuffle(v)`
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            // drawn under the next power of two until it fits
            let mask = u32::MAX >> (i as u32).leading_zeros();
            let j = loop {
                let j = (self.next32() & mask) as usize;
                if j <= i {
                    break j;
                }
            };
            v.swap(i, j);
        }
    }
    /// `rng.random()`
    pub fn random(&mut self) -> f64 {
        self.next_double()
    }
    fn next_double(&mut self) -> f64 {
        (self.next64() >> 11) as f64 * (1.0 / 9007199254740992.0)
    }
    /// `rng.uniform(lo, hi)`
    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        times_plus(hi - lo, self.next_double(), lo)
    }
    /// `rng.normal(mean, spread)`
    pub fn normal(&mut self, mean: f64, spread: f64) -> f64 {
        times_plus(spread, self.standard_normal(), mean)
    }
    fn standard_normal(&mut self) -> f64 {
        use crate::normal::{FI, INV_R, KI, R, WI};
        loop {
            let r = self.next64();
            let i = (r & 0xff) as usize;
            let r = r >> 8;
            let size = (r >> 1) & 0x000f_ffff_ffff_ffff;
            let x = size as f64 * WI[i];
            let x = if r & 1 == 1 { -x } else { x };
            if size < KI[i] {
                return x;
            }
            if i == 0 {
                loop {
                    let a = -INV_R * (-self.next_double()).ln_1p();
                    let b = -(-self.next_double()).ln_1p();
                    if b + b > a * a {
                        return if (size >> 8) & 1 == 1 { -(R + a) } else { R + a };
                    }
                }
            } else if (FI[i - 1] - FI[i]) * self.next_double() + FI[i] < (-0.5 * x * x).exp() {
                return x;
            }
        }
    }
    /// `rng.choice(n, size=k, replace=False)`
    pub fn choose(&mut self, n: usize, k: usize) -> Vec<usize> {
        if n > 10000 && k > n / 50 {
            // most of many: the end of a shuffled list
            let mut v: Vec<usize> = (0..n).collect();
            for i in ((n - k).max(1)..n).rev() {
                let j = self.upto(i as u32) as usize;
                v.swap(i, j);
            }
            return v.split_off(n - k);
        }
        let mut v: Vec<usize> = Vec::with_capacity(k);
        for j in n - k..n {
            let x = self.upto(j as u32) as usize;
            v.push(if v.contains(&x) { j } else { x });
        }
        for i in (1..k).rev() {
            let j = self.upto(i as u32) as usize;
            v.swap(i, j);
        }
        v
    }
}

/// The direction of the longest spread of centred points: `svd(p)[2][0]`,
/// with LAPACK's sign. The sign reaches angles the operator reads.
pub fn main_direction(p: &[[f64; 2]]) -> [f64; 2] {
    // the triangle of a Householder QR
    let head = p[0][0];
    let below: f64 = p[1..].iter().map(|v| v[0] * v[0]).sum::<f64>().sqrt();
    let (f, g, h);
    if below == 0.0 {
        f = head;
        g = p[0][1];
        h = second(p.iter().skip(1).map(|v| v[1]).collect());
    } else {
        let beta = -head.hypot(below).copysign(head);
        let tau = (beta - head) / beta;
        let w: Vec<f64> = p[1..].iter().map(|v| v[0] / (head - beta)).collect();
        let dot = p[0][1] + w.iter().zip(&p[1..]).map(|(a, v)| a * v[1]).sum::<f64>();
        f = beta;
        g = p[0][1] - tau * dot;
        h = second(w.iter().zip(&p[1..]).map(|(a, v)| v[1] - tau * dot * a).collect());
    }
    let (smax, cosr, sinr) = lasv2(f, g, h);
    if smax < 0.0 { [-cosr, -sinr] } else { [cosr, sinr] }
}
fn second(c: Vec<f64>) -> f64 {
    let below: f64 = c[1..].iter().map(|v| v * v).sum::<f64>().sqrt();
    if below == 0.0 { c[0] } else { -c[0].hypot(below).copysign(c[0]) }
}
/// LAPACK dlasv2 for the triangle [[f, g], [0, h]]: the larger singular
/// value with its sign, and the right vector.
fn lasv2(f: f64, g: f64, h: f64) -> (f64, f64, f64) {
    let (mut ft, mut fa, mut ht, mut ha) = (f, f.abs(), h, h.abs());
    let swap = ha > fa;
    if swap {
        std::mem::swap(&mut ft, &mut ht);
        std::mem::swap(&mut fa, &mut ha);
    }
    let (gt, ga) = (g, g.abs());
    let mut pmax = if swap { 3 } else { 1 };
    let (clt, crt, slt, srt, ssmax);
    if ga == 0.0 {
        (clt, crt, slt, srt, ssmax) = (1.0, 1.0, 0.0, 0.0, fa);
    } else {
        let mut small = true;
        if ga > fa {
            pmax = 2;
            small = fa / ga >= f64::EPSILON / 2.0;
        }
        if small {
            let d = fa - ha;
            let mut l = if d == fa { 1.0 } else { d / fa };
            let m = gt / ft;
            let mut t = 2.0 - l;
            let (mm, tt) = (m * m, t * t);
            let s = (tt + mm).sqrt();
            let r = if l == 0.0 { m.abs() } else { (l * l + mm).sqrt() };
            let a = 0.5 * (s + r);
            ssmax = fa * a;
            t = if mm == 0.0 {
                if l == 0.0 { 2f64.copysign(ft) * 1f64.copysign(gt) } else { gt / d.copysign(ft) + m / t }
            } else {
                (m / (s + t) + m / (r + l)) * (1.0 + a)
            };
            l = (t * t + 4.0).sqrt();
            crt = 2.0 / l;
            srt = t / l;
            clt = (crt + srt * m) / a;
            slt = (ht / ft) * srt / a;
        } else {
            ssmax = ga;
            clt = 1.0;
            slt = ht / gt;
            srt = 1.0;
            crt = ft / gt;
        }
    }
    let (csl, snl, csr, snr) = if swap { (srt, crt, slt, clt) } else { (clt, slt, crt, srt) };
    let one = |v: f64| 1f64.copysign(v);
    let sign = match pmax {
        1 => one(csr) * one(csl) * one(f),
        2 => one(snr) * one(csl) * one(g),
        _ => one(snr) * one(snl) * one(h),
    };
    (ssmax.copysign(sign), csr, snr)
}

/// Least squares: x with the smallest |a x - b|, by Householder QR.
pub fn lstsq<const N: usize>(a: &[[f64; N]], b: &[f64]) -> [f64; N] {
    let (mut a, mut b) = (a.to_vec(), b.to_vec());
    let m = a.len();
    let mut x = [0.0; N];
    for k in 0..N.min(m) {
        let len = a[k..].iter().map(|r| r[k] * r[k]).sum::<f64>().sqrt();
        if len == 0.0 {
            continue;
        }
        let alpha = -len.copysign(a[k][k]);
        let mut v: Vec<f64> = a[k..].iter().map(|r| r[k]).collect();
        v[0] -= alpha;
        let vv: f64 = v.iter().map(|q| q * q).sum();
        if vv == 0.0 {
            continue;
        }
        for c in k..N {
            let s = 2.0 * v.iter().zip(&a[k..]).map(|(q, r)| q * r[c]).sum::<f64>() / vv;
            for (q, r) in v.iter().zip(&mut a[k..]) {
                r[c] -= s * q;
            }
        }
        let s = 2.0 * v.iter().zip(&b[k..]).map(|(q, r)| q * r).sum::<f64>() / vv;
        for (q, r) in v.iter().zip(&mut b[k..]) {
            *r -= s * q;
        }
    }
    for k in (0..N.min(m)).rev() {
        let s: f64 = (k + 1..N).map(|c| a[k][c] * x[c]).sum();
        x[k] = if a[k][k].abs() < 1e-300 { 0.0 } else { (b[k] - s) / a[k][k] };
    }
    x
}

#[cfg(test)]
mod rng_tests {
    use super::Rng;

    #[test]
    fn seed_0_starts_where_numpy_does() {
        // np.random.default_rng(0).bit_generator.state
        let r = Rng::new(0);
        assert_eq!((r.state, r.inc), (35399562948360463058890781895381311971, 87136372517582989555478159403783844777));
    }
}
