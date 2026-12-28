//! Path tracer for the CPU, and the noise filter for both. trace.metal is the same tracer for Apple GPUs: next-event estimation with MIS, GGX metal, glass and clearcoat, and a guided blur for noise.
use crate::draw::{Plane, Px};
use crate::fx::fbm;
use crate::nature::Dome;
use crate::mesh::{Tri, V3, add, cross, dot, len, lerp, mul, sub, unit};
use std::f32::consts::{PI, TAU};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

type Box3 = [V3; 2];
const EMPTY: Box3 = [[f32::MAX; 3], [f32::MIN; 3]];
fn join(a: Box3, b: Box3) -> Box3 { [std::array::from_fn(|i| a[0][i].min(b[0][i])), std::array::from_fn(|i| a[1][i].max(b[1][i]))] }
fn surface(b: Box3) -> f32 { let d = sub(b[1], b[0]); if d[0] < 0.0 { 0.0 } else { d[0] * d[1] + d[1] * d[2] + d[2] * d[0] } }

struct Node { b: Box3, at: u32, n: u32 }

/// Bounding volume tree over boxes.
pub struct Bvh { wide: Vec<Wide>, all: Box3, pub order: Vec<u32> }

impl Bvh {
    pub fn new(boxes: &[Box3]) -> Bvh {
        let mut t = Bvh { wide: vec![], all: EMPTY, order: (0..boxes.len() as u32).collect() };
        // Children of a node sit next to each other.
        let mut nodes = vec![Node { b: EMPTY, at: 0, n: boxes.len() as u32 }];
        let mut todo = vec![0];
        while let Some(i) = todo.pop() {
            let (at, n) = (nodes[i].at as usize, nodes[i].n as usize);
            let items = &mut t.order[at..at + n];
            let mid = |k: u32| { let b = boxes[k as usize]; mul(add(b[0], b[1]), 0.5) };
            let b = items.iter().fold(EMPTY, |a, k| join(a, boxes[*k as usize]));
            nodes[i].b = b;
            if n <= 2 { continue }
            let c = items.iter().fold(EMPTY, |a, k| join(a, [mid(*k), mid(*k)]));
            const BINS: usize = 12;
            let mut best = (surface(b) * n as f32, 0, 0);
            for (axis, w) in sub(c[1], c[0]).into_iter().enumerate() {
                if w <= 0.0 { continue }
                let mut bins = [(EMPTY, 0usize); BINS];
                for k in items.iter() {
                    let j = (((mid(*k)[axis] - c[0][axis]) / w * BINS as f32) as usize).min(BINS - 1);
                    bins[j] = (join(bins[j].0, boxes[*k as usize]), bins[j].1 + 1);
                }
                let mut right = [(EMPTY, 0); BINS];
                let mut r = (EMPTY, 0);
                for j in (1..BINS).rev() { r = (join(r.0, bins[j].0), r.1 + bins[j].1); right[j] = r }
                let mut l = (EMPTY, 0);
                for j in 1..BINS {
                    l = (join(l.0, bins[j - 1].0), l.1 + bins[j - 1].1);
                    let cost = surface(l.0) * l.1 as f32 + surface(right[j].0) * right[j].1 as f32 + surface(b);
                    if l.1 > 0 && right[j].1 > 0 && cost < best.0 { best = (cost, j, axis) }
                }
            }
            let cut = if best.1 > 0 {
                let (_, j, axis) = best;
                let w = c[1][axis] - c[0][axis];
                let mut k = 0;
                for m in 0..n {
                    if (((mid(items[m])[axis] - c[0][axis]) / w * BINS as f32) as usize).min(BINS - 1) < j { items.swap(k, m); k += 1 }
                }
                k
            } else if n > 8 { n / 2 } else { continue };
            let left = nodes.len();
            nodes.push(Node { b: EMPTY, at: at as u32, n: cut as u32 });
            nodes.push(Node { b: EMPTY, at: (at + cut) as u32, n: (n - cut) as u32 });
            nodes[i].at = left as u32;
            nodes[i].n = 0;
            todo.extend([left, left + 1]);
        }
        t.all = nodes[0].b;
        if !boxes.is_empty() { t.widen(&nodes) }
        t
    }

    /// Calls `leaf` for every item whose box the ray may enter before `far`; true stops the walk.
    #[inline]
    fn walk<F: FnMut(usize, &mut f32) -> bool>(&self, start: u32, o: V3, inv: V3, far: &mut f32, leaf: &mut F) -> bool {
        let mut stack = [(0f32, start, 0u32); 40];
        let mut top = 1;
        while top > 0 {
            top -= 1;
            let (enter, at, n) = stack[top];
            if enter >= *far { continue }
            if n > 0 {
                for k in at..at + n { if leaf(k as usize, far) { return true } }
                continue;
            }
            let w = &self.wide[at as usize];
            let (mut a, mut b) = ([0f32; 4], [*far; 4]);
            // Plain comparisons compile to four lanes at once.
            for i in 0..3 {
                let (near, back) = if inv[i] < 0.0 { (&w.hi[i], &w.lo[i]) } else { (&w.lo[i], &w.hi[i]) };
                let (p, q): ([f32; 4], [f32; 4]) = (std::array::from_fn(|k| (near[k] - o[i]) * inv[i]), std::array::from_fn(|k| (back[k] - o[i]) * inv[i] * 1.000_001));
                a = std::array::from_fn(|k| if p[k] > a[k] { p[k] } else { a[k] });
                b = std::array::from_fn(|k| if q[k] < b[k] { q[k] } else { b[k] });
            }
            // Nearest child on top of the stack.
            let from = top;
            for k in 0..4 {
                if a[k] > b[k] || w.at[k] == u32::MAX { continue }
                if top == 40 {
                    // Very deep trees go on with a new stack.
                    if if w.n[k] > 0 { (w.at[k]..w.at[k] + w.n[k]).any(|i| leaf(i as usize, far)) } else { self.walk(w.at[k], o, inv, far, leaf) } { return true }
                    continue;
                }
                let mut j = top;
                while j > from && stack[j - 1].0 < a[k] { stack[j] = stack[j - 1]; j -= 1 }
                stack[j] = (a[k], w.at[k], w.n[k]);
                top += 1;
            }
        }
        false
    }

    /// Merges pairs of levels into nodes with four children.
    fn widen(&mut self, nodes: &[Node]) {
        let mut todo = vec![(0usize, 0usize)];
        self.wide.push(Wide::default());
        while let Some((from, to)) = todo.pop() {
            let mut kids: Vec<usize> = if nodes[from].n > 0 { vec![from] } else { vec![nodes[from].at as usize, nodes[from].at as usize + 1] };
            while kids.len() < 4 {
                let Some(k) = (0..kids.len()).filter(|k| nodes[kids[*k]].n == 0).max_by(|a, b| surface(nodes[kids[*a]].b).total_cmp(&surface(nodes[kids[*b]].b))) else { break };
                let at = nodes[kids[k]].at as usize;
                kids[k] = at;
                kids.push(at + 1);
            }
            for (k, i) in kids.into_iter().enumerate() {
                let n = &nodes[i];
                let at = if n.n > 0 { n.at } else { self.wide.push(Wide::default()); todo.push((i, self.wide.len() - 1)); self.wide.len() as u32 - 1 };
                let w = &mut self.wide[to];
                for c in 0..3 { w.lo[c][k] = n.b[0][c]; w.hi[c][k] = n.b[1][c] }
                (w.at[k], w.n[k]) = (at, n.n);
            }
        }
    }
}

struct Wide { lo: [[f32; 4]; 3], hi: [[f32; 4]; 3], at: [u32; 4], n: [u32; 4] }
impl Default for Wide { fn default() -> Self { Wide { lo: [[f32::MAX; 4]; 3], hi: [[f32::MIN; 4]; 3], at: [u32::MAX; 4], n: [0; 4] } } }

/// The search tree is only made when the CPU traces.
pub struct Geo { tris: Vec<Tri>, all: Box3, tree: OnceLock<Tree> }
/// The first corner and two edges of every triangle, in the order of the search tree.
struct Tree { bvh: Bvh, edges: Vec<[V3; 3]> }

impl Geo {
    pub fn new(m: &[Tri]) -> Geo {
        Geo { tris: m.to_vec(), all: m.iter().flat_map(|t| t.p).fold(EMPTY, |b, p| join(b, [p, p])), tree: OnceLock::new() }
    }
    fn tree(&self) -> &Tree {
        self.tree.get_or_init(|| {
            let bvh = Bvh::new(&self.tris.iter().map(|t| t.p.iter().fold(EMPTY, |b, p| join(b, [*p, *p]))).collect::<Vec<_>>());
            Tree { edges: bvh.order.iter().map(|i| { let t = &self.tris[*i as usize]; [t.p[0], sub(t.p[1], t.p[0]), sub(t.p[2], t.p[0])] }).collect(), bvh }
        })
    }
    pub fn tris(&self) -> &[Tri] { &self.tris }
}

/// Rows of a 3x3 matrix and a shift, with the inverse.
#[derive(Clone, Copy, PartialEq)]
pub struct Place { pub m: [V3; 3], pub at: V3, pub inv: [V3; 3] }
pub fn rows(m: &[V3; 3], v: V3) -> V3 { [dot(m[0], v), dot(m[1], v), dot(m[2], v)] }
fn cols(m: &[V3; 3], v: V3) -> V3 { add(add(mul(m[0], v[0]), mul(m[1], v[1])), mul(m[2], v[2])) }

#[derive(Clone)]
pub struct Material {
    pub color: V3, pub color2: V3, pub pattern: u8, pub scale: f32, pub image: Option<std::sync::Arc<Vec<Plane>>>,
    pub metal: f32, pub rough: f32, pub ior: f32, pub glass: f32, pub thin: f32, pub coat: f32, pub coat_rough: f32, pub bump: f32, pub glow: V3,
}

pub enum Light {
    /// Center, half edges, normal, radiance.
    Area(V3, V3, V3, V3, V3),
    Sphere(V3, f32, V3),
    /// Direction to the sun, cosine of its half angle, radiance.
    Sun(V3, f32, V3),
}

pub struct Camera { pub eye: V3, pub right: V3, pub up: V3, pub ahead: V3, pub tan: f32, pub lens: f32, pub focus: f32 }

/// Everything at one moment of the shutter.
pub struct Moment { pub camera: Camera, pub places: Vec<Place>, pub lights: Vec<(Light, bool)>, pub sky: V3, pub sky_top: V3 }

/// Smoke: density and heat on a grid, whose first cell has its middle at `lo`.
pub struct Fog { pub lo: V3, pub s: f32, pub n: [usize; 3], pub v: Vec<[f32; 2]>, pub color: V3, /** Weight of density 1 a meter. */ pub thick: f32, pub fire: f32, /** At least the weight of the thickest spot. */ pub most: f32 }

/// Light of hot gas, from dark red over orange to nearly white.
fn flame(h: f32) -> V3 { let k = h * h; [k, k * (0.08 + 0.5 * h), k * (0.01 + 0.25 * k)] }

impl Fog {
    pub fn new(lo: V3, s: f32, n: [usize; 3], v: Vec<[f32; 2]>, color: V3, thick: f32, fire: f32) -> Fog {
        let long = n.iter().max().map_or(1, |n| *n) as f32 * s;
        let most = (v.iter().map(|v| v[0]).fold(0.0, f32::max) * thick).max(if fire > 0.0 { 24.0 / long } else { 1e-6 });
        Fog { lo, s, n, v, color, thick, fire, most }
    }
    fn at(&self, p: V3) -> [f32; 2] {
        let g: V3 = std::array::from_fn(|i| ((p[i] - self.lo[i]) / self.s).clamp(0.0, self.n[i] as f32 - 1.001));
        let c = g.map(|v| v as usize);
        let i = (c[2] * self.n[1] + c[1]) * self.n[0] + c[0];
        std::array::from_fn(|a| {
            let x = |i: usize| self.v[i][a] + (self.v[i + 1][a] - self.v[i][a]) * (g[0] - c[0] as f32);
            let y = |i: usize| x(i) + (x(i + self.n[0]) - x(i)) * (g[1] - c[1] as f32);
            y(i) + (y(i + self.n[0] * self.n[1]) - y(i)) * (g[2] - c[2] as f32)
        })
    }
    /// Where a ray is inside the box.
    fn span(&self, o: V3, d: V3, far: f32) -> [f32; 2] {
        (0..3).fold([0.0, far], |s, i| {
            let k = 1.0 / if d[i].abs() < 1e-12 { 1e-12 } else { d[i] };
            let (a, b) = ((self.lo[i] - o[i]) * k, (self.lo[i] + (self.n[i] - 1) as f32 * self.s - o[i]) * k);
            [s[0].max(a.min(b)), s[1].min(a.max(b))]
        })
    }
    /// Follows a ray until it hits smoke, and collects the light of the flames on the way (delta tracking).
    fn walk(&self, o: V3, d: V3, far: f32, roll: &mut u32) -> (Option<f32>, V3) {
        let ([mut t, end], mut glow) = (self.span(o, d, far), [0.0; 3]);
        for _ in 0..4096 {
            t -= (1.0 - next(roll)).ln() / self.most;
            if t >= end || t.is_nan() { break }
            let [k, h] = self.at(add(o, mul(d, t)));
            if self.fire > 0.0 { glow = add(glow, mul(flame(h), self.fire / self.most)) }
            if next(roll) * self.most < k * self.thick { return (Some(t), glow) }
        }
        (None, glow)
    }
    /// Share of the light that gets through (ratio tracking).
    fn through(&self, o: V3, d: V3, far: f32, roll: &mut u32) -> f32 {
        let ([mut t, end], mut k) = (self.span(o, d, far), 1.0);
        for _ in 0..4096 {
            t -= (1.0 - next(roll)).ln() / self.most;
            if t >= end || t.is_nan() || k < 1e-4 { break }
            k *= 1.0 - self.at(add(o, mul(d, t)))[0] * self.thick / self.most;
        }
        k
    }
}
fn next(roll: &mut u32) -> f32 { *roll = roll.wrapping_mul(747796405).wrapping_add(2891336453); (hash(*roll) >> 8) as f32 / 16777216.0 }

pub struct World<'a> {
    pub geos: Vec<&'a Geo>, pub mats: Vec<Material>, pub objects: Vec<(usize, usize)>, pub moments: Vec<Moment>,
    pub sky_visible: bool, pub bounces: usize, pub clamp: f32, pub seed: u32, tree: Option<Bvh>, pub glass: bool, pub fog: Option<Fog>, /** Takes the place of the sky colors. */ pub dome: Option<Dome>,
}

#[derive(Clone, Copy)]
struct Hit { t: f32, obj: usize, tri: usize, u: f32, v: f32 }

// Owen-scrambled Sobol points (Laine and Karras 2011, Burley 2020).
fn hash(mut x: u32) -> u32 { x ^= x >> 16; x = x.wrapping_mul(0x85ebca6b); x ^= x >> 13; x = x.wrapping_mul(0xc2b2ae35); x ^ x >> 16 }
fn scramble(x: u32, seed: u32) -> u32 {
    let mut x = x.reverse_bits().wrapping_add(seed);
    for k in [0x6c50b47c, 0xb82f1e52, 0xc7afe638, 0x8d22f6e6u32] { x ^= x.wrapping_mul(k) }
    x.reverse_bits()
}
struct Dice { i: u32, seed: u32, dim: u32 }
impl Dice {
    fn two(&mut self) -> [f32; 2] {
        self.dim += 1;
        let s = hash(self.seed ^ self.dim.wrapping_mul(0x9e3779b1));
        let i = scramble(self.i, s);
        let x = i.reverse_bits();
        // The second Sobol dimension is a polynomial shift by one, done here in halves.
        let y = [(16, 0xffff), (8, 0x00ff00ff), (4, 0x0f0f0f0f), (2, 0x33333333), (1, 0x55555555u32)].iter().fold(i, |i, (n, k)| i ^ (i >> n & k)).reverse_bits();
        let f = |x: u32| (x >> 8) as f32 / 16777216.0;
        [f(scramble(x, hash(s ^ 1))), f(scramble(y, hash(s ^ 2)))]
    }
}

fn frame(n: V3) -> [V3; 3] {
    let s = 1f32.copysign(n[2]);
    let a = -1.0 / (s + n[2]);
    let b = n[0] * n[1] * a;
    [[1.0 + s * n[0] * n[0] * a, s * b, -s * n[0]], [b, s + n[1] * n[1] * a, -n[1]], n]
}

fn ggx_d(h: V3, a: f32) -> f32 { let k = (h[0] * h[0] + h[1] * h[1]) / (a * a) + h[2] * h[2]; 1.0 / (PI * a * a * k * k) }
fn lambda(c: f32, a: f32) -> f32 { let c2 = c * c; ((1.0 + a * a * (1.0 - c2) / c2.max(1e-12)).sqrt() - 1.0) * 0.5 }
/// Visible normals by spherical caps (Dupuy and Benyoub 2023).
fn ggx_sample(o: V3, a: f32, u: [f32; 2]) -> V3 {
    let w = unit([a * o[0], a * o[1], o[2]]);
    let z = (1.0 - u[1]) * (1.0 + w[2]) - w[2];
    let s = (1.0 - z * z).max(0.0).sqrt();
    let (sn, cs) = (TAU * u[0]).sin_cos();
    let h = add([s * cs, s * sn, z], w);
    unit([a * h[0], a * h[1], h[2].max(1e-6)])
}
fn ggx_pdf(o: V3, h: V3, a: f32) -> f32 { ggx_d(h, a) / (1.0 + lambda(o[2], a)) / (4.0 * o[2]) }
fn schlick(f0: V3, c: f32) -> V3 { let k = (1.0 - c).clamp(0.0, 1.0).powi(5); f0.map(|f| f + (1.0 - f) * k) }
fn fresnel(c: f32, eta: f32) -> f32 {
    let s2 = (1.0 - c * c) / (eta * eta);
    if s2 >= 1.0 { return 1.0 }
    let t = (1.0 - s2).sqrt();
    let (a, b) = ((c - eta * t) / (c + eta * t), (eta * c - t) / (eta * c + t));
    (a * a + b * b) * 0.5
}

const LUT: usize = 24;
/// Energy of the specular lobe by angle and roughness, split into the parts with and without F0.
pub fn lut() -> &'static [[f32; 2]] {
    static T: OnceLock<Vec<[f32; 2]>> = OnceLock::new();
    T.get_or_init(|| (0..LUT * LUT).map(|i| {
        let c = ((i % LUT) as f32 / (LUT - 1) as f32).max(0.02);
        let a = alpha((i / LUT) as f32 / (LUT - 1) as f32);
        let o = [(1.0 - c * c).sqrt(), 0.0, c];
        let mut sum = [0.0; 2];
        let mut dice = Dice { i: 0, seed: 7, dim: 0 };
        for k in 0..256 {
            (dice.i, dice.dim) = (k, 0);
            let h = ggx_sample(o, a, dice.two());
            let i = sub(mul(h, 2.0 * dot(o, h)), o);
            if i[2] <= 0.0 { continue }
            let g = (1.0 + lambda(o[2], a)) / (1.0 + lambda(o[2], a) + lambda(i[2], a));
            let f = (1.0 - dot(o, h)).clamp(0.0, 1.0).powi(5);
            sum = [sum[0] + g * (1.0 - f) / 256.0, sum[1] + g * f / 256.0];
        }
        sum
    }).collect())
}
fn energy(c: f32, rough: f32) -> [f32; 2] {
    let t = lut();
    let (x, y) = (c.clamp(0.0, 1.0) * (LUT - 1) as f32, rough.clamp(0.0, 1.0) * (LUT - 1) as f32);
    let (i, j) = ((x as usize).min(LUT - 2), (y as usize).min(LUT - 2));
    let (f, g) = (x - i as f32, y - j as f32);
    std::array::from_fn(|k| {
        let v = |a: usize, b: usize| t[(j + b) * LUT + i + a][k];
        (v(0, 0) * (1.0 - f) + v(1, 0) * f) * (1.0 - g) + (v(0, 1) * (1.0 - f) + v(1, 1) * f) * g
    })
}
fn alpha(rough: f32) -> f32 { (rough * rough).max(0.0015) }

/// The opaque part of a surface, ready for one outgoing direction.
struct Surface { f0: V3, boost: V3, diffuse: V3, a: f32, coat: f32, ca: f32, under: f32, thin: f32, pick: [f32; 3] }

impl Surface {
    fn new(m: &Material, color: V3, o: V3) -> Surface {
        let r = ((m.ior - 1.0) / (m.ior + 1.0)).powi(2);
        let f0 = lerp([r; 3], color, m.metal);
        let [a, b] = energy(o[2], m.rough);
        let [ca, cb] = energy(o[2], m.coat_rough);
        let under = 1.0 - m.coat * (0.04 * ca + cb);
        // Rough metal loses light that would bounce between facets, so it is put back.
        let whole = (a + b).max(0.05);
        let boost = f0.map(|f| 1.0 + f * (1.0 - whole) / whole);
        let spec: V3 = std::array::from_fn(|i| (f0[i] * a + b) * boost[i]);
        let diffuse: V3 = std::array::from_fn(|i| color[i] * (1.0 - m.metal) * (1.0 - spec[i]).max(0.0));
        let lum = |c: V3| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        let w = [m.coat * (0.04 * ca + cb), lum(spec) * under, lum(diffuse) * under];
        let sum = (w[0] + w[1] + w[2]).max(1e-9);
        Surface { f0, boost, diffuse, a: alpha(m.rough), coat: m.coat, ca: alpha(m.coat_rough), under, thin: m.thin, pick: w.map(|v| v / sum) }
    }
    /// Reflected share times cosine, and the density of `sample`.
    fn eval(&self, o: V3, i: V3) -> (V3, f32) {
        if o[2] > 0.0 && i[2] < 0.0 && self.thin > 0.0 { let c = -i[2] * self.thin / PI; return (mul(self.diffuse, self.under * c), self.pick[2] * c) }
        if i[2] <= 0.0 || o[2] <= 0.0 { return ([0.0; 3], 0.0) }
        let h = unit(add(o, i));
        let c = dot(o, h);
        let lobe = |a: f32| ggx_d(h, a) / (1.0 + lambda(o[2], a) + lambda(i[2], a)) / (4.0 * o[2]);
        let f = schlick(self.f0, c);
        let s = lobe(self.a) * self.under;
        let mut v: V3 = std::array::from_fn(|k| f[k] * self.boost[k] * s + self.diffuse[k] * self.under * (1.0 - self.thin) * i[2] / PI);
        let mut pdf = self.pick[1] * ggx_pdf(o, h, self.a) + self.pick[2] * (1.0 - self.thin) * i[2] / PI;
        if self.coat > 0.0 {
            let k = self.coat * schlick([0.04; 3], c)[0] * lobe(self.ca);
            v = v.map(|x| x + k);
            pdf += self.pick[0] * ggx_pdf(o, h, self.ca);
        }
        (v, pdf)
    }
    fn sample(&self, o: V3, lobe: f32, u: [f32; 2]) -> V3 {
        if lobe >= self.pick[0] + self.pick[1] {
            let (r, (s, c)) = (u[0].sqrt(), (TAU * u[1]).sin_cos());
            let z = (1.0 - u[0]).max(0.0).sqrt();
            return [r * c, r * s, if lobe - self.pick[0] - self.pick[1] < self.thin * self.pick[2] { -z } else { z }];
        }
        let h = ggx_sample(o, if lobe < self.pick[0] { self.ca } else { self.a }, u);
        sub(mul(h, 2.0 * dot(o, h)), o)
    }
}

impl Light {
    /// Direction, distance, radiance and density toward a point on the light.
    fn sample(&self, p: V3, u: [f32; 2]) -> Option<(V3, f32, V3, f32)> {
        let cone = |axis: V3, cos: f32| {
            let z = 1.0 - u[0] * (1.0 - cos);
            let (s, c) = (TAU * u[1]).sin_cos();
            let r = (1.0 - z * z).max(0.0).sqrt();
            unit(cols(&frame(axis), [r * c, r * s, z]))
        };
        match self {
            Light::Area(at, a, b, n, e) => {
                let q = add(*at, add(mul(*a, 2.0 * u[0] - 1.0), mul(*b, 2.0 * u[1] - 1.0)));
                let v = sub(q, p);
                let d = len(v);
                let w = mul(v, 1.0 / d);
                (dot(w, *n) < -1e-6).then(|| (w, d, *e, self.pdf(p, w, d)))
            }
            Light::Sphere(at, r, e) => {
                let v = sub(*at, p);
                let d = len(v);
                if d <= *r * 1.0001 { return None }
                let w = cone(mul(v, 1.0 / d), (1.0 - (r / d).powi(2)).sqrt());
                let t = self.hit(p, w)?;
                Some((w, t, *e, self.pdf(p, w, t)))
            }
            Light::Sun(dir, cos, e) => { let w = cone(*dir, *cos); Some((w, f32::MAX, *e, self.pdf(p, w, 1.0))) }
        }
    }
    fn hit(&self, o: V3, d: V3) -> Option<f32> {
        match self {
            Light::Area(at, a, b, n, _) => {
                let c = dot(d, *n);
                if c > -1e-6 { return None }
                let t = dot(sub(*at, o), *n) / c;
                let q = sub(add(o, mul(d, t)), *at);
                (t > 1e-4 && dot(q, *a).abs() <= dot(*a, *a) && dot(q, *b).abs() <= dot(*b, *b)).then_some(t)
            }
            Light::Sphere(at, r, _) => {
                let v = sub(*at, o);
                let b = dot(v, d);
                // Distance from the center to the ray, which stays exact for small far lights.
                let off = sub(v, mul(d, b));
                let k = r * r - dot(off, off);
                let t = b - k.max(0.0).sqrt();
                (k >= -1e-5 * r * r && t > 1e-4).then_some(t)
            }
            Light::Sun(dir, cos, _) => (dot(*dir, d) >= *cos).then_some(f32::MAX),
        }
    }
    fn pdf(&self, p: V3, w: V3, t: f32) -> f32 {
        // Written so that a narrow cone keeps its precision.
        let cone = |sin2: f32| 1.0 / (TAU * sin2 / (1.0 + (1.0 - sin2).max(0.0).sqrt()));
        match self {
            Light::Area(_, a, b, n, _) => t * t / (-dot(w, *n)).max(1e-6) / (4.0 * len(*a) * len(*b)),
            Light::Sphere(at, r, _) => { let v = sub(*at, p); cone((r * r / dot(v, v)).min(1.0)) }
            Light::Sun(_, cos, _) => cone(1.0 - cos * cos),
        }
    }
    fn radiance(&self) -> V3 { match self { Light::Area(.., e) | Light::Sphere(.., e) | Light::Sun(.., e) => *e } }
}

/// Sums over the paths of one pixel: light, coverage, the first hit's color, normal and position, and two moments of the brightness.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Dot { c: V3, a: f32, albedo: V3, n: V3, p: V3, m1: f32, m2: f32 }

impl<'a> World<'a> {
    pub fn new(geos: Vec<&'a Geo>, mats: Vec<Material>, objects: Vec<(usize, usize)>, moments: Vec<Moment>, sky_visible: bool, bounces: usize, clamp: f32, seed: u32, fog: Option<Fog>) -> Self {
        let boxes: Vec<Box3> = objects.iter().enumerate().map(|(i, (g, _))| {
            let b = geos[*g].all;
            moments.iter().fold(EMPTY, |a, m| (0..8).fold(a, |a, k| {
                let c: V3 = std::array::from_fn(|i| b[k >> i & 1][i]);
                let q = add(rows(&m.places[i].m, c), m.places[i].at);
                join(a, [q, q])
            }))
        }).collect();
        let glass = objects.iter().any(|o| mats[o.1].glass > 0.0);
        World { geos, mats, objects, moments, sky_visible, bounces, clamp, seed, tree: (!boxes.is_empty()).then(|| Bvh::new(&boxes)), glass, fog, dome: None }
    }

    fn cast(&self, m: &Moment, o: V3, d: V3, mut far: f32, any: bool) -> Option<Hit> {
        let tree = self.tree.as_ref()?;
        let safe = |d: V3| d.map(|v| 1.0 / if v.abs() < 1e-20 { 1e-20f32.copysign(v) } else { v });
        let mut best = None;
        tree.walk(0, o, safe(d), &mut far, &mut |k, far| {
            let obj = tree.order[k] as usize;
            let (p, g) = (&m.places[obj], self.geos[self.objects[obj].0]);
            let (o, d) = (rows(&p.inv, sub(o, p.at)), rows(&p.inv, d));
            let g = g.tree();
            g.bvh.walk(0, o, safe(d), far, &mut |k, far| {
                let [p, e1, e2] = g.edges[k];
                let q = cross(d, e2);
                let det = dot(e1, q);
                if det == 0.0 { return false }
                let s = sub(o, p);
                let u = dot(s, q) / det;
                if !(0.0..=1.0).contains(&u) { return false }
                let r = cross(s, e1);
                let v = dot(d, r) / det;
                if v < 0.0 || u + v > 1.0 { return false }
                let h = dot(e2, r) / det;
                if h <= 0.0 || h >= *far { return false }
                *far = h;
                best = Some(Hit { t: h, obj, tri: g.bvh.order[k] as usize, u, v });
                any
            })
        });
        best
    }

    /// Light that gets through to `far`; clear glass tints it instead of blocking it.
    fn clear(&self, m: &Moment, o: V3, d: V3, far: f32, roll: &mut u32) -> V3 {
        let k = self.open(m, o, d, far);
        match &self.fog { Some(f) if k != [0.0; 3] => mul(k, f.through(o, d, far, roll)), _ => k }
    }
    fn open(&self, m: &Moment, mut o: V3, d: V3, far: f32) -> V3 {
        if !self.glass { return if self.cast(m, o, d, far, true).is_some() { [0.0; 3] } else { [1.0; 3] } }
        let (mut left, mut k) = (far, [1.0f32; 3]);
        for _ in 0..12 {
            let Some(h) = self.cast(m, o, d, left, false) else { return k };
            let mat = &self.mats[self.objects[h.obj].1];
            let g = mat.glass * (1.0 - mat.metal);
            if g <= 0.0 { return [0.0; 3] }
            let (n, ..) = self.shape(m, &h);
            let f = schlick([((mat.ior - 1.0) / (mat.ior + 1.0)).powi(2); 3], dot(n, d).abs())[0];
            k = std::array::from_fn(|i| k[i] * g * (1.0 - f) * mat.color[i].sqrt());
            let step = h.t + 1e-4;
            o = add(o, mul(d, step));
            left -= step;
        }
        [0.0; 3]
    }

    /// Flat and smooth normals, uv and the point in object space.
    fn shape(&self, m: &Moment, h: &Hit) -> (V3, V3, [f32; 2], V3) {
        let t = &self.geos[self.objects[h.obj].0].tris[h.tri];
        let p = &m.places[h.obj];
        let w = [1.0 - h.u - h.v, h.u, h.v];
        let blend = |a: &[V3; 3]| add(add(mul(a[0], w[0]), mul(a[1], w[1])), mul(a[2], w[2]));
        let ng = unit(cols(&p.inv, cross(sub(t.p[1], t.p[0]), sub(t.p[2], t.p[0]))));
        let ns = unit(cols(&p.inv, blend(&t.n)));
        (ng, ns, std::array::from_fn(|i| t.uv[0][i] * w[0] + t.uv[1][i] * w[1] + t.uv[2][i] * w[2]), blend(&t.p))
    }

    fn sky(&self, m: &Moment, d: V3) -> V3 { if let Some(s) = &self.dome { return s.at(d) } lerp(m.sky, m.sky_top, d[1].clamp(0.0, 1.0).sqrt()) }

    fn color(&self, m: &Material, p: V3, uv: [f32; 2]) -> V3 {
        let q = mul(p, 1.0 / m.scale);
        match m.pattern {
            1 => if q.iter().map(|v| (v + 1e-4).floor() as i64).sum::<i64>() & 1 == 0 { m.color } else { m.color2 },
            2 => lerp(m.color, m.color2, (0.5 + 0.9 * fbm(q, 11, 5)).clamp(0.0, 1.0)),
            3 => { let s = (q[0] + 0.35 * fbm(mul(q, 0.7), 5, 3)).rem_euclid(1.0); lerp(m.color, m.color2, ((s - 0.5).abs() * 8.0 - 1.5).clamp(0.0, 1.0)) }
            4 => m.image.as_ref().map_or(m.color, |l| {
                let i = &l[0];
                let c = i.bilinear(uv[0].rem_euclid(1.0) * i.w as f32 - 0.5, uv[1].rem_euclid(1.0) * i.h as f32 - 0.5, true);
                [c[0] * m.color[0], c[1] * m.color[1], c[2] * m.color[2]]
            }),
            _ => m.color,
        }
    }

    /// One path. Returns light, coverage, and the first hit's color, normal and position for the denoiser.
    fn path(&self, m: &Moment, mut o: V3, mut d: V3, dice: &mut Dice) -> (V3, f32, V3, V3, V3) {
        let (mut sum, mut k) = ([0f32; 3], [1f32; 3]);
        let mut guide = ([1.0; 3], [0.0; 3], add(o, mul(d, 1e4)));
        let mut solid = 1.0;
        // Density of the last scattering, or none after the camera and glass.
        let mut last: Option<(f32, f32)> = None;
        // Light already counted through glass by a shadow ray must not count again.
        let (mut lit, mut twice) = (false, false);
        let mut put = |k: V3, e: V3, depth: usize| {
            let v: V3 = std::array::from_fn(|i| k[i] * e[i]);
            let top = v[0].max(v[1]).max(v[2]);
            let fit = if self.clamp > 0.0 && depth > 0 && top > self.clamp { self.clamp / top } else { 1.0 };
            if top.is_finite() { sum = add(sum, mul(v, fit)) }
        };
        // The way through smoke takes many random numbers, so they come from a stream of their own.
        let mut roll = hash(dice.seed ^ dice.i.wrapping_mul(0x9e3779b1));
        for depth in 0..=self.bounces {
            let hit = self.cast(m, o, d, f32::MAX, false);
            let far = hit.map_or(f32::MAX, |h| h.t);
            let light = m.lights.iter().filter(|l| depth > 0 || l.1).filter_map(|l| Some((l.0.hit(o, d)?, &l.0))).filter(|l| l.0 < far || (hit.is_none() && l.0 == f32::MAX)).min_by(|a, b| a.0.total_cmp(&b.0));
            if let Some(fog) = &self.fog {
                let (at, glow) = fog.walk(o, d, light.map_or(far, |l| l.0.min(far)), &mut roll);
                if glow != [0.0; 3] { put(k, glow, depth); if depth == 0 && at.is_none() && hit.is_none() && light.is_none() && !self.sky_visible { solid = glow[0].min(1.0); break } }
                if let Some(t) = at {
                    let p = add(o, mul(d, t));
                    // The filter goes by what is behind the smoke: smoke has no edges of its own.
                    if let (0, Some(h)) = (depth, hit) {
                        let (mat, (_, n, uv, local)) = (&self.mats[self.objects[h.obj].1], self.shape(m, &h));
                        guide = (if mat.glass * (1.0 - mat.metal) > 0.5 { [1.0; 3] } else { self.color(mat, local, uv) }, if dot(n, d) > 0.0 { mul(n, -1.0) } else { n }, add(o, mul(d, h.t)));
                    }
                    if depth == self.bounces { break }
                    k = std::array::from_fn(|i| k[i] * fog.color[i]);
                    // Smoke scatters the same in all directions.
                    let pdf = 0.25 / PI;
                    let share = 1.0 / m.lights.len() as f32;
                    let one = ((dice.two()[0] * m.lights.len() as f32) as usize).min(m.lights.len().max(1) - 1);
                    if let Some((w, t, e, q)) = m.lights.get(one).and_then(|l| l.0.sample(p, dice.two())) {
                        let q = q * share;
                        let through = self.clear(m, p, w, if t == f32::MAX { t } else { t * 0.9999 }, &mut roll);
                        put(k, std::array::from_fn(|i| pdf * e[i] * through[i] * q / (q * q + pdf * pdf)), depth.max(1));
                    }
                    (lit, twice) = (true, false);
                    let u = dice.two();
                    let z = 1.0 - 2.0 * u[0];
                    let (sn, cs) = (TAU * u[1]).sin_cos();
                    let r = (1.0 - z * z).max(0.0).sqrt();
                    (o, d, last) = (p, [r * cs, r * sn, z], Some((pdf, share)));
                    continue;
                }
            }
            if let Some((t, l)) = light {
                let w = last.map_or(1.0, |(p, share)| { let q = l.pdf(o, d, t) * share; p * p / (p * p + q * q) });
                if !twice { put(k, mul(l.radiance(), w), depth) }
                if t < f32::MAX { break }
            }
            let Some(h) = hit else {
                if depth > 0 || self.sky_visible { put(k, self.sky(m, d), depth) } else if light.is_none() { solid = 0.0 }
                break;
            };
            let mat = &self.mats[self.objects[h.obj].1];
            let (ng, mut n, uv, local) = self.shape(m, &h);
            let p = add(o, mul(d, h.t));
            let out = mul(d, -1.0);
            let front = dot(ng, out) > 0.0;
            let ng = if front { ng } else { mul(ng, -1.0) };
            if dot(n, ng) < 0.0 { n = mul(n, -1.0) }
            if mat.bump > 0.0 {
                let q = mul(local, 4.0 / mat.scale);
                let base = fbm(q, 3, 4);
                let g: V3 = std::array::from_fn(|i| { let mut s = q; s[i] += 0.05; (fbm(s, 3, 4) - base) / 0.05 });
                let g = cols(&m.places[h.obj].inv, g);
                n = unit(sub(n, mul(sub(g, mul(n, dot(g, n))), mat.bump * 0.5)));
            }
            if dot(n, out) < 1e-3 { n = unit(add(ng, mul(out, 1e-3))) }
            let color = self.color(mat, local, uv);
            if depth == 0 { guide = (if mat.glass * (1.0 - mat.metal) > 0.5 { [1.0; 3] } else { color }, n, p) }
            if mat.glow != [0.0; 3] { put(k, mat.glow, depth) }
            if depth == self.bounces { break }
            let eps = 2e-5 * p.iter().fold(1f32, |a, v| a.max(v.abs()));
            let f = frame(n);
            let wo = rows(&f, out);
            let [u0, u1] = dice.two();
            let u = dice.two();
            if u1 < mat.glass * (1.0 - mat.metal) {
                let a = if mat.rough < 0.03 { 0.0 } else { alpha(mat.rough) };
                let mic = if a == 0.0 { [0.0, 0.0, 1.0] } else { ggx_sample(wo, a, u) };
                let c = dot(wo, mic);
                let eta = if front { mat.ior } else { 1.0 / mat.ior };
                let r = fresnel(c, eta);
                let wi = if u0 < r { sub(mul(mic, 2.0 * c), wo) } else {
                    let t = (1.0 - (1.0 - c * c) / (eta * eta)).max(0.0).sqrt();
                    k = std::array::from_fn(|i| k[i] * color[i].sqrt());
                    twice |= lit;
                    sub(mul(mic, c / eta - t), mul(wo, 1.0 / eta))
                };
                if a > 0.0 { k = mul(k, (1.0 + lambda(wo[2], a)) / (1.0 + lambda(wo[2], a) + lambda(wi[2].abs().max(1e-4), a))) }
                d = unit(cols(&f, wi));
                o = add(p, mul(ng, eps.copysign(dot(d, ng))));
                last = None;
            } else {
                let s = Surface::new(mat, color, wo);
                // Light that goes through starts on the other side.
                let start = |w: V3| add(p, mul(ng, eps.copysign(dot(w, ng))));
                // All lights at the first hit, one picked at random after it.
                let all = depth == 0 && m.lights.len() <= 4;
                let share = if all { 1.0 } else { 1.0 / m.lights.len() as f32 };
                let v = dice.two();
                let one = ((v[0] * m.lights.len() as f32) as usize).min(m.lights.len().max(1) - 1);
                for (i, (l, _)) in m.lights.iter().enumerate() {
                    if !all && i != one { continue }
                    let Some((w, t, e, q)) = l.sample(p, dice.two()) else { continue };
                    let i = rows(&f, w);
                    if dot(w, ng) * i[2] <= 0.0 { continue }
                    let (b, pdf) = s.eval(wo, i);
                    if b == [0.0; 3] { continue }
                    let q = q * share;
                    let weight = q / (q * q + pdf * pdf);
                    let through = self.clear(m, start(w), w, if t == f32::MAX { t } else { t * 0.9999 - eps }, &mut roll);
                    put(k, std::array::from_fn(|i| b[i] * e[i] * through[i] * weight), depth);
                }
                (lit, twice) = (true, false);
                let wi = s.sample(wo, u0, u);
                let (b, pdf) = s.eval(wo, wi);
                d = unit(cols(&f, wi));
                if pdf <= 0.0 || dot(d, ng) * wi[2] <= 0.0 { break }
                k = std::array::from_fn(|i| k[i] * b[i] / pdf);
                o = start(d);
                last = Some((pdf, share));
            }
            if depth > 1 {
                let keep = k[0].max(k[1]).max(k[2]).min(0.95);
                if dice.two()[0] >= keep { break }
                k = mul(k, 1.0 / keep);
            }
        }
        (sum, solid, guide.0, guide.1, guide.2)
    }

    /// Sums of `spp` paths per pixel.
    pub fn render(&self, w: usize, h: usize, spp: usize, threads: usize) -> Vec<Dot> {
        let next = AtomicUsize::new(0);
        let row = |y: usize| -> Vec<Dot> {
            (0..w).map(|x| {
                let seed = hash(hash(self.seed ^ x as u32).wrapping_add(y as u32).wrapping_mul(0x9e3779b1));
                let mut s = Dot::default();
                for i in 0..spp {
                    let mut dice = Dice { i: i as u32, seed, dim: 0 };
                    let (j, l, t) = (dice.two(), dice.two(), dice.two());
                    let m = &self.moments[((t[0] * self.moments.len() as f32) as usize).min(self.moments.len() - 1)];
                    let c = &m.camera;
                    // A tent as wide as two pixels softens edges.
                    let tent = |u: f32| if u < 0.5 { (2.0 * u).sqrt() - 1.0 } else { 1.0 - (2.0 - 2.0 * u).sqrt() };
                    let sx = (x as f32 + 0.5 + 0.75 * tent(j[0]) - w as f32 * 0.5) / (h as f32 * 0.5) * c.tan;
                    let sy = (h as f32 * 0.5 - y as f32 - 0.5 - 0.75 * tent(j[1])) / (h as f32 * 0.5) * c.tan;
                    let ray = add(c.ahead, add(mul(c.right, sx), mul(c.up, sy)));
                    let (r, (sn, cs)) = (c.lens * l[0].sqrt(), (TAU * l[1]).sin_cos());
                    let shift = add(mul(c.right, r * cs), mul(c.up, r * sn));
                    let (rgb, a, al, n, p) = self.path(m, add(c.eye, shift), unit(sub(mul(ray, c.focus), shift)), &mut dice);
                    let l = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
                    (s.m1, s.m2) = (s.m1 + l, s.m2 + l * l);
                    s.c = add(s.c, rgb);
                    s.a += a;
                    s.albedo = add(s.albedo, al);
                    s.n = add(s.n, n);
                    s.p = add(s.p, p);
                }
                s
            }).collect()
        };
        let mut all: Vec<(usize, Vec<Dot>)> = std::thread::scope(|s| {
            let run = || { let mut v = vec![]; loop { let y = next.fetch_add(1, Ordering::Relaxed); if y >= h { break v } v.push((y, row(y))) } };
            let t: Vec<_> = (1..threads).map(|_| s.spawn(run)).collect();
            let mut v = run();
            for t in t { v.extend(t.join().unwrap_or_default()) }
            v
        });
        all.sort_by_key(|r| r.0);
        all.into_iter().flat_map(|r| r.1).collect()
    }

    /// Linear radiance with coverage, before exposure and tone mapping.
    pub fn finish(&self, mut dots: Vec<Dot>, w: usize, h: usize, spp: usize, denoise: usize, threads: usize) -> Plane {
        let n = spp as f32;
        for s in &mut dots {
            let var = ((s.m2 / n - (s.m1 / n).powi(2)) / (n - 1.0).max(1.0)).max(if spp == 1 { s.m2 } else { 0.0 });
            *s = Dot { c: mul(s.c, 1.0 / n), a: s.a / n, albedo: mul(s.albedo, 1.0 / n), n: mul(s.n, 1.0 / n), p: mul(s.p, 1.0 / n), m1: 0.0, m2: var };
        }
        // The guided blur works on light without surface color, so textures stay sharp.
        let base: Vec<V3> = dots.iter().map(|d| d.albedo.map(|v| v.max(0.02))).collect();
        let mut c: Vec<[f32; 4]> = dots.iter().zip(&base).map(|(d, b)| {
            let l = (0.2126 * b[0] + 0.7152 * b[1] + 0.0722 * b[2]).max(0.02);
            [d.c[0] / b[0], d.c[1] / b[1], d.c[2] / b[2], d.m2 / (l * l)]
        }).collect();
        let lum = |c: &[f32; 4]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        for pass in 0..denoise {
            let step = 1i64 << pass;
            let src = c.clone();
            let next = AtomicUsize::new(0);
            let line = |y: usize| -> Vec<[f32; 4]> {
                (0..w).map(|x| {
                    let i = y * w + x;
                    let at = |dx: i64, dy: i64| { let (a, b) = (x as i64 + dx, y as i64 + dy); (a >= 0 && b >= 0 && a < w as i64 && b < h as i64).then(|| b as usize * w + a as usize) };
                    let (mut v, mut n) = (0.0, 0.0);
                    for dy in -1..=1 { for dx in -1..=1 { if let Some(j) = at(dx, dy) { let k = if dx * dy != 0 { 1.0 } else if dx + dy != 0 { 2.0 } else { 4.0 }; v += src[j][3] * k; n += k } } }
                    let sigma = 3.0 * (v / n).max(0.0).sqrt() + 1e-4;
                    let me = &dots[i];
                    let near = len(sub(me.p, self.moments[0].camera.eye)) * 0.004 * step as f32 + 1e-6;
                    let (mut sum, mut weight, mut var) = ([0.0f32; 3], 0.0, 0.0);
                    for dy in -2..=2i64 { for dx in -2..=2i64 {
                        let Some(j) = at(dx * step, dy * step) else { continue };
                        let o = &dots[j];
                        const K: [f32; 3] = [0.375, 0.25, 0.0625];
                        let plane = dot(me.n, sub(o.p, me.p)).abs() / near;
                        let k = K[dx.unsigned_abs() as usize] * K[dy.unsigned_abs() as usize]
                            * dot(me.n, o.n).clamp(0.0, 1.0).powi(48)
                            * (-plane - (lum(&src[j]) - lum(&src[i])).abs() / sigma - 8.0 * (o.a - me.a).abs()).exp();
                        let k = if i == j { K[0] * K[0] } else { k };
                        for c in 0..3 { sum[c] += src[j][c] * k }
                        weight += k;
                        var += src[j][3] * k * k;
                    } }
                    [sum[0] / weight, sum[1] / weight, sum[2] / weight, var / (weight * weight)]
                }).collect()
            };
            let mut rows: Vec<(usize, Vec<[f32; 4]>)> = std::thread::scope(|s| {
                let run = || { let mut v = vec![]; loop { let y = next.fetch_add(1, Ordering::Relaxed); if y >= h { break v } v.push((y, line(y))) } };
                let t: Vec<_> = (1..threads).map(|_| s.spawn(run)).collect();
                let mut v = run();
                for t in t { v.extend(t.join().unwrap_or_default()) }
                v
            });
            rows.sort_by_key(|r| r.0);
            c = rows.into_iter().flat_map(|r| r.1).collect();
        }
        Plane { w, h, v: c.iter().zip(&base).zip(&dots).map(|((c, b), d)| [c[0] * b[0], c[1] * b[1], c[2] * b[2], d.a.min(1.0)]).collect::<Vec<Px>>() }
    }
}

/// AgX view transform (Troy Sobotka), as display-linear light.
pub fn agx(c: V3) -> V3 {
    const IN: [V3; 3] = [[0.84247906, 0.0784336, 0.07922375], [0.04232824, 0.87846864, 0.07916613], [0.04237565, 0.0784336, 0.87914297]];
    const OUT: [V3; 3] = [[1.196879, -0.09802088, -0.09902974], [-0.05289685, 1.151903, -0.09896118], [-0.05297164, -0.09804345, 1.151074]];
    let v = rows(&IN, c).map(|v| {
        let x = ((v.max(1e-7).log2() + 12.47393) / 16.5).clamp(0.0, 1.0);
        let (x2, x4) = (x * x, x * x * x * x);
        15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232
    });
    rows(&OUT, v).map(|v| v.clamp(0.0, 1.0).powf(2.2))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{film::Reader, mesh};
    use serde_json::json;

    fn ball(mat: Material, lights: Vec<(Light, bool)>, sky: V3) -> V3 {
        let g = Geo::new(&mesh::build(&mut Reader::bare(), "", &json!({"type": "sphere", "radius": 1, "segments": 96})));
        let one = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let m = Moment {
            camera: Camera { eye: [0.0, 0.0, 5.0], right: one[0], up: one[1], ahead: [0.0, 0.0, -1.0], tan: 0.15, lens: 0.0, focus: 5.0 },
            places: vec![Place { m: one, at: [0.0; 3], inv: one }], lights, sky, sky_top: sky,
        };
        let w = World::new(vec![&g], vec![mat], vec![(0, 0)], vec![m], true, 24, 0.0, 1, None);
        let p = w.finish(w.render(24, 24, 64, 4), 24, 24, 64, 0, 4);
        let s = p.v.iter().fold([0.0; 3], |a, c| add(a, [c[0], c[1], c[2]]));
        mul(s, 1.0 / p.v.len() as f32)
    }
    fn white() -> Material {
        Material { color: [1.0; 3], color2: [0.0; 3], pattern: 0, scale: 1.0, image: None, metal: 0.0, rough: 0.5, ior: 1.5, glass: 0.0, thin: 0.0, coat: 0.0, coat_rough: 0.1, bump: 0.0, glow: [0.0; 3] }
    }

    #[test]
    fn deep_trees_keep_every_item() {
        // Boxes that double in size make a very lopsided tree.
        let boxes: Vec<Box3> = (0..120).map(|i| { let r = 1.3f32.powi(i); [[-r; 3], [r; 3]] }).collect();
        let mut seen = vec![false; boxes.len()];
        let t = Bvh::new(&boxes);
        t.walk(0, [0.0; 3], [1.0; 3], &mut 1e30, &mut |k, _| { seen[t.order[k] as usize] = true; false });
        assert!(seen.iter().all(|s| *s));
    }

    #[test]
    fn white_furnace() {
        // A white object in white light must vanish: no surface may lose or make energy.
        for (name, m) in [
            ("matte", Material { rough: 1.0, ..white() }), ("plastic", Material { rough: 0.2, ..white() }),
            ("mirror", Material { metal: 1.0, rough: 0.05, ..white() }), ("rough metal", Material { metal: 1.0, rough: 0.8, ..white() }),
            ("glass", Material { glass: 1.0, rough: 0.0, ..white() }), ("coated", Material { coat: 1.0, rough: 0.6, ..white() }),
        ] {
            let v = ball(m, vec![], [1.0; 3])[1];
            println!("{name:12} {v:.4}");
            assert!((0.96..1.02).contains(&v), "{name}: {v}");
        }
    }

    #[test]
    fn fog_dims_by_its_thickness() {
        // Black fog, 2 m deep, in front of a white sky: exp(-0.6 * 2) of the light is left.
        let fog = |thick: f32, color: V3| Fog::new([-1.0; 3], 0.5, [5; 3], vec![[1.0, 0.0]; 125], color, thick, 0.0);
        let see = |f: Fog| {
            let c = Camera { eye: [0.0, 0.0, 5.0], right: [1.0, 0.0, 0.0], up: [0.0, 1.0, 0.0], ahead: [0.0, 0.0, -1.0], tan: 0.01, lens: 0.0, focus: 1.0 };
            let m = Moment { camera: c, places: vec![], lights: vec![], sky: [1.0; 3], sky_top: [1.0; 3] };
            let w = World::new(vec![], vec![], vec![], vec![m], true, 200, 0.0, 1, Some(f));
            w.render(16, 16, 64, 4).iter().map(|d| d.c[0]).sum::<f32>() / 256.0 / 64.0
        };
        let v = see(fog(0.6, [0.0; 3]));
        assert!((v - (-1.2f32).exp()).abs() < 0.01, "{v}");
        // White fog under an even white sky can't be seen.
        let v = see(fog(3.0, [1.0; 3]));
        assert!((v - 1.0).abs() < 0.01, "{v}");
    }

    #[test]
    fn light_sampling_agrees_with_the_answer() {
        // A white matte sphere, seen head on, facing a small far light: radiance = E / pi at the middle.
        let e = 3.0;
        let (r, d) = (0.5f32, 40.0f32);
        let radiance = e / (PI * (r / d).powi(2));
        let m = Material { ior: 1.0, rough: 1.0, ..white() };
        let v = ball(m.clone(), vec![(Light::Sphere([0.0, 0.0, d + 1.0], r, [radiance; 3]), false)], [0.0; 3])[1];
        // The view covers |x| < 0.7 on the ball, where the average cosine is lower.
        let n = 200;
        let want = (0..n * n).map(|i| { let (x, y) = (((i % n) as f32 + 0.5) / n as f32 * 2.0 - 1.0, ((i / n) as f32 + 0.5) / n as f32 * 2.0 - 1.0); let k = 0.15 * 4.1; (1.0 - (x * k).powi(2) - (y * k).powi(2)).max(0.0).sqrt() }).sum::<f32>() / (n * n) as f32 * e / PI;
        // Grazing reflections send a few percent away from the camera.
        assert!((0.95..1.01).contains(&(v / want)), "{v} {want}");
        let sun = ball(m, vec![(Light::Sun([0.0, 0.0, 1.0], 0.99999, [e / (TAU * 1e-5); 3]), false)], [0.0; 3])[1];
        assert!((sun / v - 1.0).abs() < 0.03, "{sun} {v}");
    }
}
