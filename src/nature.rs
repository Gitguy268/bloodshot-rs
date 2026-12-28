//! Things from outside: a sky with a sun and clouds, waves, trees, and hair, fur or grass.
use crate::film::Props;
use crate::fx::{fbm, pcg};
use crate::mesh::{Mesh, Tri, V3, add, cross, dot, grid, len, lerp, mul, sub, unit};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

/// The upper half of the sky as a picture: around by up, with more rows near the horizon.
pub struct Dome { pub w: usize, pub h: usize, pub v: Vec<[f32; 4]> }

impl Dome {
    fn way(&self, x: usize, y: usize) -> V3 {
        let (a, u) = ((x as f32 + 0.5) / self.w as f32 * TAU, (y as f32 + 0.5) / self.h as f32);
        let e = u * u * FRAC_PI_2;
        [a.sin() * e.cos(), e.sin(), a.cos() * e.cos()]
    }
    pub fn at(&self, d: V3) -> V3 {
        let x = (d[0].atan2(d[2]) / TAU).rem_euclid(1.0) * self.w as f32 - 0.5;
        let y = ((d[1].clamp(0.0, 1.0).asin() / FRAC_PI_2).sqrt() * self.h as f32 - 0.5).clamp(0.0, self.h as f32 - 1.0);
        let (i, j) = (x.floor(), y as usize);
        let (a, b) = (x - i, y - j as f32);
        let get = |i: f32, j: usize| { let c = self.v[j.min(self.h - 1) * self.w + i.rem_euclid(self.w as f32) as usize % self.w]; [c[0], c[1], c[2]] };
        lerp(lerp(get(i, j), get(i + 1.0, j), a), lerp(get(i, j + 1), get(i + 1.0, j + 1), a), b)
    }
}

pub fn sun_way(p: &Props, t: f64) -> V3 {
    let (e, a) = (p.f("elevation", t).to_radians(), p.f("azimuth", t).to_radians());
    [a.sin() * e.cos(), e.sin(), a.cos() * e.cos()]
}

/// Radii of the ground and the top of the air, in kilometers.
const GROUND: f32 = 6360.0;
const TOP: f32 = 6420.0;
/// Light from the sun above the air. Chosen so that a clear noon needs no exposure.
const SUN: f32 = 6.0;

/// Air, haze and ozone at a height: how much each scatters or swallows per kilometer.
fn air(p: V3) -> [f32; 3] {
    let h = (len(p) - GROUND).max(0.0);
    [(-h / 8.0).exp(), (-h / 1.2).exp(), (1.0 - (h - 25.0).abs() / 15.0).max(0.0)]
}
const BLUE: V3 = [0.005802, 0.013558, 0.0331];
fn fade(sum: [f32; 3], haze: f32) -> V3 {
    let ozone = [0.00065, 0.001881, 0.000085];
    std::array::from_fn(|k| (-(BLUE[k] * sum[0] + 0.0044 * haze * sum[1] + ozone[k] * sum[2])).exp())
}
/// Distance to a sphere around the center of the earth, from inside or outside.
fn reach(p: V3, d: V3, r: f32) -> Option<f32> {
    let b = dot(p, d);
    let q = b * b - dot(p, p) + r * r;
    (q >= 0.0).then(|| if len(p) < r { -b + q.sqrt() } else { -b - q.sqrt() }).filter(|t| *t > 0.0)
}
fn through(p: V3, d: V3, n: usize) -> [f32; 3] {
    let far = reach(p, d, TOP).unwrap_or(0.0);
    let mut sum = [0.0; 3];
    for i in 0..n { let a = air(add(p, mul(d, (i as f32 + 0.5) / n as f32 * far))); for k in 0..3 { sum[k] += a[k] * far / n as f32 } }
    sum
}

/// The sky, the light of the sun on a surface that faces it and the share that clouds hide, after Nishita et al. (1993) with one bounce in the air.
pub fn sky(p: &Props, t: f64, seconds: f64, wind: V3) -> (Dome, V3, f32) {
    let (haze, cover, seed) = (p.f("haze", t), p.f("clouds", t), p.n("seed", 0.0) as u32);
    let sun = sun_way(p, t);
    let eye = [0.0, GROUND + 0.05, 0.0];
    let lit = |at: V3| if reach(at, sun, GROUND).is_some() { [0.0; 3] } else { mul(fade(through(at, sun, 8), haze), SUN) };
    // Light that is bounced around in the air reaches further than the direct beam, and is bluer.
    let around = mul([0.55, 0.8, 1.0], 0.035 * SUN * (sun[1] * 1.6 + 0.12).clamp(0.0, 1.0).powf(1.5));
    let clear = |d: V3| {
        let far = reach(eye, d, TOP).unwrap_or(0.0);
        let c = dot(d, sun);
        let (thin, g) = (3.0 / (16.0 * PI) * (1.0 + c * c), 0.76f32);
        let thick = 3.0 / (8.0 * PI) * (1.0 - g * g) * (1.0 + c * c) / ((2.0 + g * g) * (1.0 + g * g - 2.0 * g * c).powf(1.5));
        let (mut sum, mut out) = ([0.0; 3], [0.0; 3]);
        const N: usize = 20;
        for i in 0..N {
            // Short steps near the ground, where the air is dense.
            let (a, b) = ((i as f32 / N as f32).powi(2) * far, ((i as f32 + 1.0) / N as f32).powi(2) * far);
            let at = add(eye, mul(d, (a + b) / 2.0));
            let m = air(at);
            for k in 0..3 { sum[k] += m[k] * (b - a) / 2.0 }
            let (seen, l) = (fade(sum, haze), lit(at));
            for k in 0..3 { sum[k] += m[k] * (b - a) / 2.0 }
            for k in 0..3 {
                // Light that bounced more than once comes from everywhere.
                let (r, h) = (BLUE[k] * m[0], 0.004 * haze * m[1]);
                out[k] += (b - a) * (seen[k] * l[k] * (r * (thin + 0.03) + h * (thick + 0.03)) + seen[k].powf(0.45) * around[k] * (r + h));
            }
        }
        out
    };
    let mut dome = Dome { w: 128, h: 48, v: vec![] };
    let (w, h) = (dome.w, dome.h);
    dome.v = (0..w * h).map(|i| { let c = clear(dome.way(i % w, i / w)); [c[0], c[1], c[2], 1.0] }).collect();
    let mut beam = lit(eye);
    if cover <= 0.0 { return (dome, beam, 0.0) }
    // A thin layer of clouds that the wind carries along.
    let size = p.f("cloud_size", 0.0);
    let drift = mul(wind, seconds as f32 * 0.004);
    let edge = 0.62 - 1.05 * cover;
    let depth = |d: V3| {
        let k = 1.6 / (d[1].max(0.0) + 0.12) / size;
        let q = [d[0] * k - drift[0], seconds as f32 * 0.006, d[2] * k - drift[2]];
        ((fbm(q, seed, 6) * 1.7 - edge) * 1.8).clamp(0.0, 1.0)
    };
    let low = [0, w / 4, w / 2, w * 3 / 4].map(|x| dome.v[(h / 3) * w + x]).iter().fold([0.0; 3], |s, c| add(s, mul([c[0], c[1], c[2]], 0.25)));
    let mut out = Dome { w: 2048, h: 512, v: vec![] };
    let rows: Vec<usize> = (0..out.h).collect();
    out.v = crate::sim::many(&rows, |y| (0..out.w).map(|x| {
        let d = out.way(x, *y);
        let blue = dome.at(d);
        let a = depth(d);
        if a <= 0.0 { return [blue[0], blue[1], blue[2], 1.0] }
        // Shadow from the clouds between here and the sun.
        let near = unit(lerp(d, sun, 0.06));
        let dark = (-1.6 * (a + depth(near))).exp();
        let c = dot(d, sun);
        let rim = 0.09 + 0.25 * (1.0 - 0.6f32.powi(2)) / (1.36 - 1.2 * c).powf(1.5) * 0.35;
        let cloud: V3 = std::array::from_fn(|k| beam[k] * rim * (0.25 + 1.5 * dark) + low[k] * (0.75 + 0.35 * d[1]));
        // Far clouds sink into the haze.
        let full = (1.0 - (-4.5 * a).exp()) * (1.0 - (-d[1].max(0.0) * 9.0).exp());
        let v = lerp(blue, cloud, full);
        [v[0], v[1], v[2], 1.0]
    }).collect::<Vec<_>>()).concat();
    let shade = 1.0 - (-4.5 * depth(sun)).exp();
    beam = mul(beam, 1.0 - 0.97 * shade);
    (out, beam, shade)
}

fn dice(seed: &mut u32) -> f32 { *seed = pcg(*seed); *seed as f32 / u32::MAX as f32 }

/// Waves of Gerstner (1802): 56 of them, spread around one direction.
pub fn ocean(p: &Props, seconds: f64) -> Mesh {
    let (size, height, long, chop) = (p.v3("size", 0.0), p.f("height", 0.0), p.f("length", 0.0), p.f("chop", 0.0));
    let (heading, n) = (p.f("heading", 0.0).to_radians(), p.n("segments", 0.0) as usize);
    let mut seed = p.n("seed", 0.0) as u32 ^ 0x5ea;
    const WAVES: usize = 56;
    let mut waves = vec![];
    for i in 0..WAVES {
        let u = (i as f32 + dice(&mut seed)) / WAVES as f32;
        let l = long * 1.6 * (0.012f32).powf(u);
        // Short waves are lower and come from more directions.
        let rise = (l / long).powf(0.78) * (-1.2 * (l / long / 1.25).powi(4)).exp();
        let turn = heading + (dice(&mut seed) + dice(&mut seed) - 1.0) * (0.5 + 0.9 * u);
        waves.push((l, rise, [turn.sin(), turn.cos()], dice(&mut seed) * TAU));
    }
    // Four times the spread of the water is the height that sailors report.
    let k = height / 4.0 / (waves.iter().map(|w| w.1 * w.1 / 2.0).sum::<f32>()).sqrt().max(1e-9);
    let steep: f32 = waves.iter().map(|w| w.1 * k * TAU / w.0).sum();
    let push = chop / steep.max(1.0);
    // Finer in the middle, where the camera is.
    let spot = |i: usize| { let s = i as f32 / n as f32 * 2.0 - 1.0; s * (0.18 + 0.82 * s * s) };
    let points: Vec<(V3, V3)> = (0..(n + 1) * (n + 1)).map(|i| {
        let (x, z) = (i % (n + 1), n - i / (n + 1));
        let at = [spot(x) * size[0] / 2.0, spot(z) * size[2] / 2.0];
        let step = |i: usize, s: f32| { let j = i.clamp(1, n) ; (spot(j) - spot(j - 1)) * s / 2.0 };
        let gap = step(x, size[0]).max(step(z, size[2]));
        let (mut p, mut dx, mut dz) = ([at[0], 0.0, at[1]], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
        for (l, rise, d, start) in &waves {
            // Waves that the grid can't carry are left out smoothly.
            let keep = ((l / gap - 3.0) / 3.0).clamp(0.0, 1.0);
            if keep <= 0.0 { continue }
            let (a, k) = (rise * k * keep, TAU / l);
            let (s, c) = (k * (d[0] * at[0] + d[1] * at[1]) - (9.81 * k).sqrt() * (seconds % 1e5) as f32 + start).sin_cos();
            // One wave alone may roll as far as it is high.
            let q = push * a;
            p = add(p, [q * d[0] * c, a * s, q * d[1] * c]);
            for (e, o) in [(&mut dx, d[0]), (&mut dz, d[1])] { *e = add(*e, [-q * k * o * d[0] * s, a * k * o * c, -q * k * o * d[1] * s]) }
        }
        (p, unit(cross(dz, dx)))
    }).collect();
    let mut m = grid(n, n, |x, y| points[y * (n + 1) + x].0);
    // The grid keeps its corners in the texture position.
    for t in &mut m { t.n = t.uv.map(|u| points[(u[1] * n as f32).round() as usize * (n + 1) + (u[0] * n as f32).round() as usize].1) }
    m
}

/// How a kind of tree grows.
struct Habit { trunk: f32, bare: f32, count: [usize; 3], angle: [f32; 3], length: [f32; 3], /** Bends up or down per level. */ lift: [f32; 3], wander: f32, thick: f32, leaf: [f32; 2], leaves: f32 }

const HABITS: [(&str, Habit); 4] = [
    ("oak", Habit { trunk: 0.72, bare: 0.26, count: [17, 9, 6], angle: [66.0, 50.0, 48.0], length: [0.5, 0.52, 0.45], lift: [0.1, 0.12, 0.05], wander: 0.22, thick: 0.03, leaf: [0.021, 0.6], leaves: 34.0 }),
    ("birch", Habit { trunk: 0.95, bare: 0.25, count: [30, 8, 5], angle: [50.0, 48.0, 42.0], length: [0.29, 0.5, 0.5], lift: [0.05, -0.12, -0.2], wander: 0.12, thick: 0.014, leaf: [0.014, 0.7], leaves: 24.0 }),
    ("pine", Habit { trunk: 1.0, bare: 0.12, count: [80, 11, 0], angle: [86.0, 50.0, 0.0], length: [0.24, 0.36, 0.0], lift: [0.02, 0.04, 0.0], wander: 0.03, thick: 0.02, leaf: [0.02, 0.07], leaves: 60.0 }),
    ("bush", Habit { trunk: 0.05, bare: 0.0, count: [26, 9, 5], angle: [52.0, 48.0, 48.0], length: [0.85, 0.48, 0.42], lift: [0.05, 0.05, 0.0], wander: 0.22, thick: 0.014, leaf: [0.036, 0.55], leaves: 24.0 }),
];

pub struct Tree { wood: Mesh, leaves: Mesh, height: f32 }

/// A vector turned away from `d` by an angle, at some place around it.
fn aside(d: V3, angle: f32, around: f32) -> V3 {
    let u = unit(cross(d, if d[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] }));
    let side = add(mul(u, around.cos()), mul(cross(d, u), around.sin()));
    add(mul(d, angle.cos()), mul(side, angle.sin()))
}

fn blade(out: &mut Mesh, at: V3, d: V3, long: f32, wide: f32, around: f32) {
    let side = mul(sub(aside(d, FRAC_PI_2, around), [0.0; 3]), wide * long * 0.5);
    let up = unit(cross(side, d));
    let (mid, tip) = (add(at, add(mul(d, long * 0.45), mul(up, long * 0.06))), add(at, mul(d, long)));
    let (a, b) = (add(mid, add(side, mul(up, -0.05 * long))), sub(mid, add(side, mul(up, 0.05 * long))));
    for p in [[at, a, tip], [at, tip, b]] {
        let n = unit(cross(sub(p[1], p[0]), sub(p[2], p[0])));
        out.push(Tri { p, n: [n; 3], uv: [[0.5, 0.0], [1.0, 0.5], [0.5, 1.0]] });
    }
}

impl Tree {
    pub fn new(p: &Props) -> Tree {
        let mut t = Tree { wood: vec![], leaves: vec![], height: p.f("height", 0.0) };
        let mut seed = pcg(p.n("seed", 0.0) as u32 ^ 0x7ee);
        let h = &HABITS.iter().find(|h| h.0 == p.s("kind")).unwrap_or(&HABITS[0]).1;
        let (size, many) = (t.height, p.f("leaves", 0.0));
        t.grow(h, [0.0; 3], [0.0, 1.0, 0.0], size * h.trunk, size * h.thick, 0, many, &mut seed);
        t
    }

    fn grow(&mut self, h: &Habit, from: V3, way: V3, long: f32, thick: f32, level: usize, many: f32, seed: &mut u32) {
        let steps = [14, 7, 5, 3][level];
        let (mut path, mut d) = (vec![(from, way)], way);
        for _ in 0..steps {
            let lift = if level == 0 { 0.05 } else { h.lift[level - 1] };
            d = unit(add(add(d, [0.0, lift, 0.0]), std::array::from_fn(|_| (dice(seed) - 0.5) * h.wander * if level == 0 { 0.7 } else { 1.6 })));
            let at = path[path.len() - 1].0;
            path.push((add(at, mul(d, long / steps as f32)), d));
        }
        let spot = |u: f32| { let x = u * steps as f32; let i = (x as usize).min(steps - 1); (lerp(path[i].0, path[i + 1].0, x - i as f32), unit(lerp(path[i].1, path[i + 1].1, x - i as f32))) };
        // The foot of the trunk is wider.
        let wide = |u: f32| thick * (1.0 - 0.8 * u) * if level == 0 { 1.0 + 0.9 * (-u * 22.0).exp() } else { 1.0 };
        let sides = [14, 7, 5, 3][level];
        let ring = |x: usize, y: usize| {
            let (at, d) = path[y];
            let u = unit(cross(d, [0.31, 0.02, 0.95]));
            let a = (x % sides) as f32 / sides as f32 * TAU;
            let out = add(mul(u, a.cos()), mul(cross(d, u), -a.sin()));
            (add(at, mul(out, wide(y as f32 / steps as f32))), out)
        };
        let mut m = grid(sides, steps, |x, y| ring(x, y).0);
        for t in &mut m { t.n = t.uv.map(|u| ring((u[0] * sides as f32).round() as usize, (u[1] * steps as f32).round() as usize).1) }
        for t in &mut m { t.uv = t.uv.map(|u| [u[0], u[1] * long / thick / 6.0]) }
        self.wood.extend(m);
        let count = if level < 3 { h.count[level] } else { 0 };
        for i in 0..count {
            let u = (i as f32 + 0.3 + 0.6 * dice(seed)) / count as f32;
            let u = if level == 0 { h.bare + (0.99 - h.bare) * u } else { 0.18 + 0.82 * u };
            let (at, d) = spot(u);
            // The golden angle keeps branches out of each other's way.
            let around = i as f32 * 2.39996 + dice(seed) * 0.6;
            let low = (u - h.bare) / (1.0 - h.bare);
            // Crowns are widest below the middle; the top of a pine is a point.
            let shape = if level > 0 { 1.0 - 0.55 * u } else if h.trunk >= 1.0 { 1.0 - 0.93 * low } else { (0.55 + 1.3 * low * (1.0 - low) - 0.25 * low).max(0.2) };
            let sub = if level == 0 { self.height } else { long } * h.length[level] * shape * (0.8 + 0.4 * dice(seed));
            let angle = (h.angle[level] * if level == 0 { 1.1 - 0.45 * low } else { 1.0 } + (dice(seed) - 0.5) * 16.0).to_radians();
            self.grow(h, at, unit(aside(d, angle, around)), sub, (wide(u) * 0.62).min(sub * 0.05), level + 1, many, seed);
        }
        let last = h.count.iter().take_while(|c| **c > 0).count();
        if level + 1 < last || level == 0 { return }
        let n = h.leaves * many * if level < last { 0.4 } else { 1.0 };
        let n = n as usize + usize::from(dice(seed) < n.fract());
        for i in 0..n {
            let u = 0.1 + 0.9 * (i as f32 + dice(seed)) / n as f32;
            let (at, d) = spot(u.min(1.0));
            let way = unit(add(aside(d, (35.0 + 45.0 * dice(seed)).to_radians(), i as f32 * 2.39996), [0.0, -0.15, 0.0]));
            let big = self.height * h.leaf[0] * (0.7 + 0.6 * dice(seed));
            blade(&mut self.leaves, at, way, big, h.leaf[1], dice(seed) * TAU);
        }
    }

    pub fn tris(&self) -> usize { self.wood.len() + self.leaves.len() }

    /// Wood and leaves, bent by the wind.
    pub fn parts(&self, wind: V3, gust: f32, seconds: f64) -> [Mesh; 2] {
        if wind == [0.0; 3] { return [self.wood.clone(), self.leaves.clone()] }
        let t = seconds as f32;
        let bend = |p: V3, loose: f32| {
            let k = (p[1] / self.height).clamp(0.0, 1.2).powf(1.6) * self.height;
            let blow = 1.0 + gust * 2.0 * fbm(sub(mul(p, 0.12), mul(wind, 0.12 * t)), 5, 2) + gust * 0.35 * (t * 1.9 + p[0] * 0.4).sin();
            let shake = loose * (t * 9.0 + p[0] * 7.0 + p[1] * 5.0 + p[2] * 6.0).sin() * len(wind).sqrt() * 0.006;
            // Even a storm bends a tree by a third of its height at most.
            add(p, add(mul(wind, (0.011 * k * blow).min(0.33 * k / len(wind))), [shake, shake * 0.7, -shake]))
        };
        let moved = |m: &Mesh, loose: f32| m.iter().map(|t| { let mut t = *t; t.p = t.p.map(|p| bend(p, loose)); t }).collect();
        [moved(&self.wood, 0.0), moved(&self.leaves, 1.0)]
    }
}

/// Triangle, place in it, chance and length of a hair.
type Root = (u32, [f32; 3], [f32; 4], f32);

/// Where hairs stand on a mesh, chosen once so they stay in place when the mesh moves.
pub struct Hair { roots: Vec<Root>, long: f32, wide: f32, curl: f32, droop: f32, lie: f32, joints: usize }

/// What hair can't grow through: a center, half sizes and the way from the resting place.
pub type Skull = (V3, V3, [V3; 3], V3);

impl Hair {
    pub fn new(p: &Props, m: &[Tri], grow: impl Fn(V3, V3) -> f32) -> Hair {
        let long: Vec<f32> = m.iter().map(|t| grow(mul(add(add(t.p[0], t.p[1]), t.p[2]), 1.0 / 3.0), unit(add(add(t.n[0], t.n[1]), t.n[2])))).collect();
        let area: Vec<f32> = m.iter().zip(&long).map(|(t, l)| if *l > 0.0 { len(cross(sub(t.p[1], t.p[0]), sub(t.p[2], t.p[0]))) } else { 0.0 }).collect();
        let sum: f32 = area.iter().sum();
        let n = if sum > 0.0 { p.n("count", 0.0) as usize } else { 0 };
        let mut seed = pcg(p.n("seed", 0.0) as u32 ^ 0xa1);
        let (mut at, mut i, mut roots) = (area.first().copied().unwrap_or(0.0), 0, Vec::with_capacity(n));
        for k in 0..n {
            let want = (k as f32 + dice(&mut seed)) / n as f32 * sum;
            while at < want && i + 1 < m.len() { i += 1; at += area[i] }
            let (a, b) = (dice(&mut seed).sqrt(), dice(&mut seed));
            roots.push((i as u32, [1.0 - a, a * (1.0 - b), a * b], std::array::from_fn(|_| dice(&mut seed)), long[i]));
        }
        let f = |n: &str| p.f(n, 0.0);
        Hair { roots, long: f("length"), wide: f("width"), curl: f("curl"), droop: f("droop"), lie: f("lie"), joints: p.n("joints", 0.0) as usize }
    }

    pub fn shrink(&mut self, k: f32) { self.long *= k; self.wide *= k }
    pub fn tris(&self) -> usize { self.roots.len() * self.joints * 6 }

    pub fn mesh(&self, m: &[Tri], down: V3, blow: &(dyn Fn(V3) -> V3 + Sync), skull: Option<&Skull>) -> Mesh {
        let parts: Vec<_> = self.roots.chunks(1000).collect();
        crate::sim::many(&parts, |roots| self.strands(roots, m, down, blow, skull)).concat()
    }

    fn strands(&self, roots: &[Root], m: &[Tri], down: V3, blow: &dyn Fn(V3) -> V3, skull: Option<&Skull>) -> Mesh {
        let n = self.joints;
        let mut out = Vec::with_capacity(roots.len() * n * 6);
        for (i, w, r, l) in roots {
            let t = &m[*i as usize];
            let mix = |v: &[V3; 3]| add(add(mul(v[0], w[0]), mul(v[1], w[1])), mul(v[2], w[2]));
            let (root, normal) = (mix(&t.p), unit(mix(&t.n)));
            let long = self.long * l * (0.75 + 0.5 * r[0]);
            let step = long / n as f32;
            let lean = aside(normal, FRAC_PI_2, r[1] * TAU);
            // Lying hair follows the surface downwards.
            let along = sub(down, mul(normal, dot(down, normal)));
            let mut d = unit(add(mul(normal, 1.0 - 0.95 * self.lie), add(mul(lean, 0.3), mul(along, self.lie))));
            let wind = blow(root);
            let mut line = vec![root];
            let mut at = root;
            for k in 0..n {
                let u = (k as f32 + 1.0) / n as f32;
                d = unit(add(d, add(mul(down, self.droop * 1.6 / n as f32), mul(wind, 0.5 * u / n as f32))));
                let mut next = add(at, mul(d, step));
                if let Some((c, size, turn, shift)) = skull {
                    // Back to the resting place, out of the head, and forth again.
                    let q = sub(next, *shift);
                    let q = sub(std::array::from_fn(|k| turn[0][k] * q[0] + turn[1][k] * q[1] + turn[2][k] * q[2]), *c);
                    let far = len(std::array::from_fn(|k| q[k] / size[k]));
                    let least = 1.0 + 0.05 * (0.3 + 0.7 * r[2]) * (1.0 + u);
                    if far < least {
                        let q = add(mul(q, least / far.max(0.2)), *c);
                        next = add([dot(turn[0], q), dot(turn[1], q), dot(turn[2], q)], *shift);
                        d = unit(sub(next, at));
                    }
                }
                at = next;
                let (s, c) = (u * self.curl * TAU + r[3] * TAU).sin_cos();
                let x = unit(cross(d, lean));
                let o = if self.curl > 0.0 { long * 0.09 * u.sqrt() } else { 0.0 };
                line.push(add(at, add(mul(x, o * c), mul(cross(d, x), o * s))));
            }
            let mut side = lean;
            let rings: Vec<[V3; 3]> = (0..=n).map(|k| {
                let d = unit(sub(line[(k + 1).min(n)], line[k.saturating_sub(1)]));
                side = unit(sub(side, mul(d, dot(side, d))));
                let other = cross(d, side);
                [0.0, 1.0, 2.0].map(|a| { let (s, c) = (a * TAU / 3.0f32).sin_cos(); add(mul(side, c), mul(other, s)) })
            }).collect();
            let thick = |k: usize| self.wide * 0.5 * (1.0 - (k as f32 / n as f32).powi(3));
            for k in 0..n {
                let p = |k: usize, a: usize| (add(line[k], mul(rings[k][a % 3], thick(k))), rings[k][a % 3], [r[0], k as f32 / n as f32]);
                for a in 0..3 {
                    for c in [[(k, a), (k, a + 1), (k + 1, a + 1)], [(k, a), (k + 1, a + 1), (k + 1, a)]] {
                        // The last ring is a point.
                        if k + 1 == n && c[1].0 == n { continue }
                        let c = c.map(|(k, a)| p(k, a));
                        out.push(Tri { p: c.map(|c| c.0), n: c.map(|c| c.1), uv: c.map(|c| c.2) });
                    }
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::film::Reader;
    use serde_json::json;

    fn props(topic: &str, v: serde_json::Value) -> Props { let mut r = Reader::bare(); let p = r.props(topic, "", &v); assert!(r.issues.is_empty(), "{:?}", r.issues); p }

    #[test]
    fn skies_have_the_right_colors() {
        let look = |e: f64| sky(&props("sun", json!({"elevation": e, "azimuth": 0})), 0.0, 0.0, [0.0; 3]);
        let (noon, beam, _) = look(60.0);
        let top = noon.at([0.0, 1.0, 0.0]);
        assert!(top[2] > 2.0 * top[0] && beam[0] < 1.4 * beam[2] && beam[1] > 2.5, "{top:?} {beam:?}");
        let (dusk, beam, _) = look(2.0);
        let (near, away) = (dusk.at([0.0, 0.05, 1.0]), dusk.at([0.0, 0.05, -1.0]));
        assert!(beam[0] > 4.0 * beam[2] && near[0] > 1.5 * near[2] && near[0] > 2.0 * away[0], "{near:?} {away:?} {beam:?}");
    }

    #[test]
    fn waves_have_the_asked_height_and_roll_on() {
        let p = props("ocean", json!({"type": "ocean", "height": 2, "length": 20, "size": [60, 1, 60], "chop": 0}));
        let mut all = vec![];
        for t in 0..40 { all.extend(ocean(&p, t as f64 * 3.7).iter().filter(|t| t.p[0][0].abs() < 8.0 && t.p[0][2].abs() < 8.0).map(|t| t.p[0][1])) }
        let n = all.len() as f32;
        let mean = all.iter().sum::<f32>() / n;
        let spread = (all.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n).sqrt();
        assert!((spread * 4.0 - 2.0).abs() < 0.5 && mean.abs() < 0.15, "{spread} {mean}");
        assert!(ocean(&p, 1.0).iter().all(|t| t.n.iter().all(|n| n[1] > 0.0)));
    }

    #[test]
    fn trees_fit_their_height() {
        for (kind, _) in &HABITS {
            let t = Tree::new(&props("tree", json!({"type": "tree", "kind": kind, "height": 8})));
            let [wood, leaves] = t.parts([0.0; 3], 0.0, 0.0);
            let top = leaves.iter().flat_map(|t| t.p).map(|p| p[1]).fold(0.0, f32::max);
            assert!((6.0..11.0).contains(&top) && wood.len() + leaves.len() < 400_000, "{kind} {top} {} {}", wood.len(), leaves.len());
            let [blown, _] = t.parts([12.0, 0.0, 0.0], 0.4, 1.0);
            assert!(blown.iter().zip(&wood).all(|(a, b)| len(sub(a.p[0], b.p[0])) < 4.0));
        }
    }
}
