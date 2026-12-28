//! Smoke and liquid on one kind of grid: velocities on cell faces, made free of divergence by a pressure solve.
//! Smoke is carried by the grid, liquid by particles that borrow their speed from it (FLIP).
#![allow(clippy::needless_range_loop)] // Axes and cells are numbers here.
use crate::film::Props;
use crate::mesh::{self, Mesh, V3, add, cross, dot, len, lerp, mul, sub, unit};
use crate::sim::{Field, Pose, many, matrix};
use crate::trace::rows;

/// Steps a second.
pub const RATE: usize = 60;
pub const MAX_CELLS: usize = 6_000_000;
pub const MAX_DROPS: usize = 1_500_000;
const AIR: u8 = 0;
const FULL: u8 = 1;
const SOLID: u8 = 2;

pub struct Fluid {
    pub liquid: bool, lo: V3, pub dx: f32, /** Cells with one more on every side. */ m: [usize; 3], pub sources: Vec<Props>, pub blocks: Vec<[V3; 2]>, pub fps: f64, pub seed: u32,
    pub rise: f32, pub fade: f32, pub cool: f32, pub swirl: f32,
}

#[derive(Clone, Default)]
pub struct State { v: [Vec<f32>; 3], kind: Vec<u8>, p: Vec<f32>, dens: Vec<f32>, heat: Vec<f32>, at: Vec<V3>, go: Vec<V3>, step: usize }

/// What a frame needs: smoke as bytes in the box that holds any, or the drops.
pub enum Kept { Smoke { from: [usize; 3], n: [usize; 3], v: Vec<[u8; 2]> }, Drops(Vec<[u16; 3]>) }

/// One solid thing in the way: its shape, pose, speed and turning.
pub struct Wall<'a> { pub field: &'a Field, pub lo: V3, pub hi: V3, pub pose: Pose, pub x: V3, pub v: V3, pub w: V3 }

fn weights(q: V3, m: [usize; 3]) -> ([usize; 3], V3) {
    let q: V3 = std::array::from_fn(|i| q[i].clamp(0.0, m[i] as f32 - 1.001));
    let c = q.map(|v| v as usize);
    (c, std::array::from_fn(|i| q[i] - c[i] as f32))
}

/// `f` for every part, on cores of their own when there is enough to do.
fn slabs<T: Send, R: Send>(parts: Vec<T>, cells: usize, f: impl Fn(usize, T) -> R + Sync) -> Vec<R> {
    if cells < 40_000 { return parts.into_iter().enumerate().map(|(k, p)| f(k, p)).collect() }
    let f = &f;
    std::thread::scope(|s| {
        let jobs: Vec<_> = parts.into_iter().enumerate().map(|(k, p)| s.spawn(move || f(k, p))).collect();
        jobs.into_iter().map(|j| j.join().unwrap_or_else(|e| std::panic::resume_unwind(e))).collect()
    })
}

impl Fluid {
    pub fn new(liquid: bool, pos: V3, size: V3, cells: usize) -> Fluid {
        let dx = size[0].max(size[1]).max(size[2]) / cells as f32;
        let n = size.map(|s| (s / dx).round().max(4.0) as usize);
        let lo = std::array::from_fn(|i| pos[i] - n[i] as f32 * dx / 2.0 - dx);
        Fluid { liquid, lo, dx, m: n.map(|n| n + 2), sources: vec![], blocks: vec![], fps: 60.0, seed: 1, rise: 0.0, fade: 0.0, cool: 0.0, swirl: 0.0 }
    }
    pub fn cells(&self) -> usize { self.m.iter().product() }
    fn step_of(&self, a: usize) -> usize { [1, self.m[0], self.m[0] * self.m[1]][a] }
    fn ix(&self, c: [usize; 3]) -> usize { (c[2] * self.m[1] + c[1]) * self.m[0] + c[0] }
    fn of(&self, i: usize) -> [usize; 3] { [i % self.m[0], i / self.m[0] % self.m[1], i / self.m[0] / self.m[1]] }
    fn grid(&self, p: V3) -> V3 { std::array::from_fn(|i| (p[i] - self.lo[i]) / self.dx) }
    /// Trilinear value at grid point `g` of something kept `shift` from the cell corners.
    fn value(&self, f: &[f32], g: V3, shift: V3) -> f32 {
        let (c, t) = weights(sub(g, shift), self.m);
        let (i, a, b) = (self.ix(c), self.m[0], self.m[0] * self.m[1]);
        let x = |i: usize| f[i] + (f[i + 1] - f[i]) * t[0];
        let y = |i: usize| { let u = x(i); u + (x(i + a) - u) * t[1] };
        let u = y(i);
        u + (y(i + b) - u) * t[2]
    }
    fn speed(&self, v: &[Vec<f32>; 3], g: V3) -> V3 { std::array::from_fn(|a| self.value(&v[a], g, std::array::from_fn(|i| if i == a { 0.0 } else { 0.5 }))) }

    /// Fills `f(cell)` for all cells, on all cores.
    fn all<T: Send + Clone>(&self, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
        let layer = self.m[0] * self.m[1];
        let k: Vec<usize> = (0..self.m[2]).collect();
        many(&k, |k| (k * layer..(k + 1) * layer).map(&f).collect::<Vec<_>>()).concat()
    }

    pub fn start(&self) -> State {
        let n = self.cells();
        let zero = vec![0f32; n];
        let mut s = State { v: [zero.clone(), zero.clone(), zero.clone()], kind: vec![AIR; n], p: zero.clone(), dens: vec![], heat: vec![], at: vec![], go: vec![], step: 0 };
        if self.liquid {
            for [c, size] in &self.blocks {
                let (a, b) = (sub(*c, mul(*size, 0.5)), add(*c, mul(*size, 0.5)));
                self.pour(&mut s, a, b, |p| (0..3).all(|i| p[i] >= a[i] && p[i] <= b[i]), [0.0; 3]);
            }
        } else { (s.dens, s.heat) = (zero.clone(), zero) }
        s
    }

    fn dice(&self, i: usize, step: usize) -> f32 { crate::fx::pcg(crate::fx::pcg(i as u32) ^ self.seed.wrapping_add(step as u32 * 7919)) as f32 / 4294967296.0 }

    /// Eight drops for every cell inside `test` that still has room.
    fn pour(&self, s: &mut State, a: V3, b: V3, test: impl Fn(V3) -> bool, go: V3) {
        let mut count = vec![0u8; self.cells()];
        for p in &s.at { let i = self.ix(self.grid(*p).map(|v| v as usize)); count[i] = count[i].saturating_add(1) }
        let (from, to) = (self.grid(a).map(|v| (v.max(1.0)) as usize), self.grid(b));
        for k in from[2]..=(to[2].max(0.0) as usize).min(self.m[2] - 2) { for j in from[1]..=(to[1].max(0.0) as usize).min(self.m[1] - 2) { for i in from[0]..=(to[0].max(0.0) as usize).min(self.m[0] - 2) {
            let c = self.ix([i, j, k]);
            for e in count[c] as usize..8 {
                let g: V3 = std::array::from_fn(|a| [i, j, k][a] as f32 + ((e >> a & 1) as f32 + 0.1 + 0.8 * self.dice(c * 24 + e * 3 + a, s.step)) * 0.5);
                let p = add(self.lo, mul(g, self.dx));
                if s.at.len() < MAX_DROPS && s.kind[c] != SOLID && test(p) { s.at.push(p); s.go.push(go) }
            }
        } } }
    }

    /// One step of 1/`RATE` second, cut further when the liquid is fast.
    pub fn step(&self, s: &mut State, now: f64, gravity: V3, wind: V3, walls: &[Wall]) {
        let h = 1.0 / RATE as f32;
        let fast = s.go.iter().map(|v| dot(*v, *v)).fold(0.0, f32::max).sqrt() + len(gravity) * h;
        let n = if self.liquid { (fast * h / (2.0 * self.dx)).ceil().clamp(1.0, 6.0) as usize } else { 1 };
        let solid = self.solids(s, walls);
        for k in 0..n {
            self.feed(s, now + f64::from(h) * k as f64 / n as f64);
            if self.liquid { self.wet(s, h / n as f32, gravity, walls, &solid) } else { self.puff(s, h, wind, &solid) }
            s.step += 1;
        }
    }

    /// Marks cells inside solids and gives the speed of the solid there.
    fn solids(&self, s: &mut State, walls: &[Wall]) -> Vec<(usize, V3)> {
        for i in 0..s.kind.len() {
            let c = self.of(i);
            // A tank is closed, a box of smoke is open.
            s.kind[i] = if self.liquid && (0..3).any(|a| c[a] == 0 || c[a] == self.m[a] - 1) { SOLID } else { AIR };
        }
        let mut out = vec![];
        for w in walls {
            let m = matrix(w.pose.1);
            let (c, half) = (add(w.pose.0, rows(&m, lerp(w.lo, w.hi, 0.5))), mul(sub(w.hi, w.lo), 0.5));
            let e: V3 = std::array::from_fn(|k| (0..3).map(|j| m[k][j].abs() * half[j]).sum());
            let (a, b) = (self.grid(sub(c, e)), self.grid(add(c, e)));
            if (0..3).any(|i| b[i] < 0.0 || a[i] > self.m[i] as f32) { continue }
            let (a, b): ([usize; 3], [usize; 3]) = (a.map(|v| v.max(0.0) as usize), std::array::from_fn(|i| (b[i] as usize).min(self.m[i] - 1)));
            for k in a[2]..=b[2] { for j in a[1]..=b[1] { for i in a[0]..=b[0] {
                let p: V3 = std::array::from_fn(|x| self.lo[x] + ([i, j, k][x] as f32 + 0.5) * self.dx);
                let d = sub(p, w.pose.0);
                if w.field.at(std::array::from_fn(|x| m[0][x] * d[0] + m[1][x] * d[1] + m[2][x] * d[2])).0 < 0.0 {
                    let c = self.ix([i, j, k]);
                    s.kind[c] = SOLID;
                    let v = add(w.v, cross(w.w, sub(p, w.x)));
                    if dot(v, v) > 0.0 { out.push((c, v)) }
                }
            } } }
        }
        out
    }

    fn feed(&self, s: &mut State, now: f64) {
        for o in &self.sources {
            let t = now * self.fps;
            if t < o.n("from", 0.0) || o.opt("to", 0.0).is_some_and(|e| t >= e) { continue }
            let (p, r, v, amount) = (o.v3("pos", t), o.f("radius", t), o.v3("velocity", t), o.f("amount", t));
            if amount <= 0.0 { continue }
            if self.liquid { self.pour(s, p.map(|v| v - r), p.map(|v| v + r), |q| len(sub(q, p)) < r, v); continue }
            let (a, b) = (self.grid(p.map(|v| v - r)), self.grid(p.map(|v| v + r)));
            let (a, b): ([usize; 3], [usize; 3]) = (a.map(|v| v.max(1.0) as usize), std::array::from_fn(|i| (b[i].max(0.0) as usize).min(self.m[i] - 2)));
            for k in a[2]..=b[2] { for j in a[1]..=b[1] { for i in a[0]..=b[0] {
                let q: V3 = std::array::from_fn(|x| self.lo[x] + ([i, j, k][x] as f32 + 0.5) * self.dx);
                let d = len(sub(q, p)) / r;
                if d >= 1.0 { continue }
                // Uneven sources make billows where a smooth one makes a column.
                let rough = (1.0 + 1.2 * crate::fx::fbm(add(mul(q, 3.0 / r), [0.0, -3.0 * now as f32, now as f32]), self.seed, 3)).clamp(0.0, 1.0);
                let (c, k) = (self.ix([i, j, k]), ((1.0 - d) * 4.0).min(1.0) * rough * amount);
                s.dens[c] = s.dens[c].max(k);
                s.heat[c] = s.heat[c].max(k);
                for (a, v) in v.iter().enumerate() { if *v != 0.0 { s.v[a][c] += (v - s.v[a][c]) * k; let n = c + self.step_of(a); s.v[a][n] += (v - s.v[a][n]) * k } }
            } } }
        }
    }

    /// Sets the speed on the faces of solids, then removes divergence. `extra` is divergence that is wanted.
    fn project(&self, s: &mut State, solid: &[(usize, V3)], extra: &[f32]) {
        let st = [self.step_of(0), self.step_of(1), self.step_of(2)];
        let n = self.cells();
        for a in 0..3 { for i in st[a]..n { if s.kind[i] == SOLID || s.kind[i - st[a]] == SOLID { s.v[a][i] = 0.0 } } }
        for (c, v) in solid { for a in 0..3 { s.v[a][*c] = v[a]; if c + st[a] < n { s.v[a][c + st[a]] = v[a] } } }
        // The matrix: how many neighbors are not solid. All links are 1.
        let open = |i: usize| (0..3).map(|a| f32::from(s.kind[i - st[a]] != SOLID) + f32::from(s.kind[i + st[a]] != SOLID)).sum::<f32>();
        let mut rhs = vec![0f32; n];
        let mut diag = vec![0f32; n];
        let mut most = 0f32;
        for i in (0..n).filter(|i| s.kind[*i] == FULL) {
            // A pocket shut in by solids has no answer for a wall that moves in; giving way a little makes one.
            diag[i] = open(i) * 1.0002;
            rhs[i] = (0..3).map(|a| s.v[a][i] - s.v[a][i + st[a]]).sum::<f32>() + extra.get(i).copied().unwrap_or(0.0);
            if diag[i] == 0.0 { rhs[i] = 0.0 }
            most = most.max(rhs[i].abs());
        }
        for i in 0..n { if s.kind[i] != FULL { s.p[i] = 0.0 } }
        if most > 0.0 {
            // Conjugate gradients with an incomplete Cholesky factor (Bridson, "Fluid Simulation for Computer Graphics").
            // The factor is cut into slabs that don't know each other, always the same ones, so any number of cores gives the same.
            let kind = &s.kind;
            let slab = st[2] * self.m[2].div_ceil(8);
            let mut pre = vec![0f32; n];
            slabs(pre.chunks_mut(slab).collect(), n, |k, pre| for c in 0..pre.len() {
                let i = k * slab + c;
                if kind[i] != FULL { continue }
                let mut e = diag[i];
                for a in 0..3 {
                    let j = i - st[a];
                    if c < st[a] || kind[j] != FULL { continue }
                    let l = pre[c - st[a]];
                    let others = (0..3).filter(|b| *b != a && kind[j + st[*b]] == FULL && c - st[a] + st[*b] < pre.len()).count() as f32;
                    e -= l * l * (1.0 + 0.97 * others);
                }
                pre[c] = 1.0 / (if e < 0.25 * diag[i] { diag[i] } else { e }).max(1e-6).sqrt();
            });
            // Each of these also returns the dot product or maximum that comes next.
            let times = |x: &[f32], out: &mut [f32]| slabs(out.chunks_mut(slab).collect(), n, |k, out| {
                let mut sum = 0f64;
                for (c, o) in out.iter_mut().enumerate() {
                    let i = k * slab + c;
                    if kind[i] != FULL { continue }
                    *o = diag[i] * x[i] - x[i - st[0]] - x[i + st[0]] - x[i - st[1]] - x[i + st[1]] - x[i - st[2]] - x[i + st[2]];
                    sum += f64::from(*o * x[i]);
                }
                sum
            }).iter().sum::<f64>();
            let solve = |r: &[f32], z: &mut [f32]| slabs(z.chunks_mut(slab).collect(), n, |k, z| {
                let (kind, pre, r) = (&kind[k * slab..], &pre[k * slab..], &r[k * slab..]);
                for i in 0..z.len() {
                    if kind[i] != FULL { continue }
                    let mut t = r[i];
                    for s in st { if i >= s { t += pre[i - s] * z[i - s] } }
                    z[i] = t * pre[i];
                }
                let mut sum = 0f64;
                for i in (0..z.len()).rev() {
                    if kind[i] != FULL { continue }
                    let mut t = 0.0;
                    for s in st { if i + s < z.len() { t += z[i + s] } }
                    z[i] = (z[i] + pre[i] * t) * pre[i];
                    sum += f64::from(z[i] * r[i]);
                }
                sum
            }).iter().sum::<f64>();
            let (mut z, mut q) = (vec![0f32; n], vec![0f32; n]);
            // Start from the last answer.
            times(&s.p, &mut q);
            let mut r = rhs;
            for (r, q) in r.iter_mut().zip(&q) { *r -= q }
            let mut rz = solve(&r, &mut z);
            let mut d = z.clone();
            for _ in 0..200 {
                let dq = times(&d, &mut q);
                if dq.is_nan() || dq <= 0.0 || rz == 0.0 { break }
                let k = (rz / dq) as f32;
                let left = slabs(s.p.chunks_mut(slab).zip(r.chunks_mut(slab)).collect(), n, |j, (p, r)| {
                    let mut left = 0f32;
                    for (c, (p, r)) in p.iter_mut().zip(r).enumerate() { *p += k * d[j * slab + c]; *r -= k * q[j * slab + c]; left = left.max(r.abs()) }
                    left
                }).into_iter().fold(0.0, f32::max);
                if left < most * if self.liquid { 2e-3 } else { 1e-2 } || !left.is_finite() { break }
                let new = solve(&r, &mut z);
                let b = (new / rz) as f32;
                rz = new;
                slabs(d.chunks_mut(slab).collect(), n, |j, d| for (c, d) in d.iter_mut().enumerate() { *d = z[j * slab + c] + b * *d });
            }
        }
        if s.p.iter().any(|p| !p.is_finite()) { s.p.fill(0.0) }
        for a in 0..3 { for i in st[a]..n {
            let (x, y) = (s.kind[i - st[a]], s.kind[i]);
            if x != SOLID && y != SOLID && (x == FULL || y == FULL) { s.v[a][i] = (s.v[a][i] + s.p[i - st[a]] - s.p[i]).clamp(-1000.0, 1000.0) }
        } }
    }

    fn puff(&self, s: &mut State, h: f32, wind: V3, solid: &[(usize, V3)]) {
        let edge = |i: usize| { let c = self.of(i); (0..3).any(|a| c[a] == 0 || c[a] == self.m[a] - 1) };
        // Air counts when it can be reached from the edge; pockets shut in by solids would only slow the solver.
        let mut todo: Vec<usize> = (0..s.kind.len()).filter(|i| edge(*i) && s.kind[*i] == AIR).collect();
        let mut seen = vec![false; s.kind.len()];
        while let Some(i) = todo.pop() {
            for st in [self.step_of(0), self.step_of(1), self.step_of(2)] {
                for j in [i.wrapping_sub(st), i + st] {
                    if j < seen.len() && !seen[j] && !edge(j) && s.kind[j] == AIR { seen[j] = true; todo.push(j) }
                }
            }
        }
        for (k, seen) in s.kind.iter_mut().zip(&seen) { if *seen { *k = FULL } }
        for i in 0..s.kind.len() { if s.kind[i] == AIR && !edge(i) { s.kind[i] = SOLID } }
        let up = self.step_of(1);
        for i in up..s.dens.len() { s.v[1][i] += h * self.rise * (s.heat[i] + s.heat[i - up]) / 2.0 }
        if len(wind) > 0.0 { for i in 0..s.dens.len() { if s.kind[i] == FULL { let k = (h * 2.0 * s.dens[i]).min(1.0); for (a, w) in wind.iter().enumerate() { s.v[a][i] += (w - s.v[a][i]) * k } } } }
        if self.swirl > 0.0 { self.curl(s, h) }
        self.project(s, solid, &[]);
        // Carry everything along, twice there and back to find the error (MacCormack), kept within what was nearby.
        let old = std::mem::take(&mut s.v);
        let k = h / self.dx;
        let corner = |i: usize, shift: V3| -> V3 { let c = self.of(i); std::array::from_fn(|a| c[a] as f32 + shift[a]) };
        // Where the air at each point came from.
        let paths = |shift: V3| -> Vec<V3> { self.all(|i| { let g = corner(i, shift); let mid = sub(g, mul(self.speed(&old, g), k * 0.5)); sub(g, mul(self.speed(&old, mid), k)) }) };
        let carry = |f: &[f32], from: &[V3], shift: V3| -> Vec<f32> {
            let there = self.all(|i| self.value(f, from[i], shift));
            self.all(|i| {
                // Air moves freely over the edge of the box, but brings nothing in.
                if edge(i) { return if shift == [0.5; 3] { 0.0 } else { there[i] } }
                let g = corner(i, shift);
                let v = there[i] + 0.5 * (f[i] - self.value(&there, sub(mul(g, 2.0), from[i]), shift));
                let c = self.ix(weights(sub(from[i], shift), self.m).0);
                let (mut lo, mut hi) = (f32::MAX, f32::MIN);
                for e in 0..8 { let v = f[c + (e & 1) + (e >> 1 & 1) * self.m[0] + (e >> 2) * self.m[0] * self.m[1]]; (lo, hi) = (lo.min(v), hi.max(v)) }
                v.max(lo).min(hi)
            })
        };
        s.v = std::array::from_fn(|a| { let shift = std::array::from_fn(|i| if i == a { 0.0 } else { 0.5 }); carry(&old[a], &paths(shift), shift) });
        let mid = paths([0.5; 3]);
        let (fade, cool) = ((-self.fade * h).exp(), (-self.cool * h).exp());
        s.dens = carry(&s.dens, &mid, [0.5; 3]).into_iter().map(|v| v * fade).collect();
        s.heat = carry(&s.heat, &mid, [0.5; 3]).into_iter().map(|v| v * cool).collect();
        for i in 0..s.dens.len() { if s.kind[i] != FULL { (s.dens[i], s.heat[i]) = (0.0, 0.0) } }
    }

    /// Gives back small whirls that the grid smooths away.
    fn curl(&self, s: &mut State, h: f32) {
        let st = [self.step_of(0), self.step_of(1), self.step_of(2)];
        let mid = |i: usize| -> V3 { std::array::from_fn(|a| (s.v[a][i] + s.v[a][i + st[a]]) / 2.0) };
        let inner = |i: usize| { let c = self.of(i); (0..3).all(|a| c[a] > 1 && c[a] < self.m[a] - 3) };
        let full: Vec<usize> = (0..s.dens.len()).filter(|i| inner(*i) && s.dens[*i] > 1e-3).collect();
        let whirl = |i: usize| -> V3 {
            let d: [V3; 3] = std::array::from_fn(|a| sub(mid(i + st[a]), mid(i - st[a])));
            [d[1][2] - d[2][1], d[2][0] - d[0][2], d[0][1] - d[1][0]].map(|v| v / (2.0 * self.dx))
        };
        let push = many(&full, |i| {
            let w = whirl(*i);
            let n: V3 = std::array::from_fn(|a| len(whirl(i + st[a])) - len(whirl(i - st[a])));
            if len(n) < 1e-9 { [0.0; 3] } else { mul(cross(unit(n), w), self.swirl * 8.0 * self.dx * h) }
        });
        for (i, f) in full.iter().zip(push) { for a in 0..3 { s.v[a][*i] += f[a] / 2.0; s.v[a][i + st[a]] += f[a] / 2.0 } }
    }

    fn wet(&self, s: &mut State, h: f32, gravity: V3, walls: &[Wall], solid: &[(usize, V3)]) {
        let n = self.cells();
        for k in &mut s.kind { if *k == FULL { *k = AIR } }
        let mut count = vec![0f32; n];
        let shift = |a: usize| -> V3 { std::array::from_fn(|i| if i == a { 0.0 } else { 0.5 }) };
        // Speeds of the drops, spread over the faces around them.
        let faces: Vec<(Vec<f32>, Vec<f32>)> = many(&[0usize, 1, 2], |a| {
            let (mut v, mut w) = (vec![0f32; n], vec![0f32; n]);
            for (p, u) in s.at.iter().zip(&s.go) {
                let (c, t) = weights(sub(self.grid(*p), shift(*a)), self.m);
                let i = self.ix(c);
                for e in 0..8 {
                    let k = (0..3).map(|b| if e >> b & 1 == 1 { t[b] } else { 1.0 - t[b] }).product::<f32>();
                    let j = i + (e & 1) + (e >> 1 & 1) * self.m[0] + (e >> 2) * self.m[0] * self.m[1];
                    v[j] += k * u[*a];
                    w[j] += k;
                }
            }
            for (v, w) in v.iter_mut().zip(&w) { if *w > 0.0 { *v /= w } }
            (v, w)
        });
        for p in &s.at { let i = self.ix(self.grid(*p).map(|v| v as usize)); count[i] += 1.0; if s.kind[i] == AIR { s.kind[i] = FULL } }
        let (vel, seen): (Vec<_>, Vec<_>) = faces.into_iter().unzip();
        let old: [Vec<f32>; 3] = vel.try_into().unwrap_or_default();
        s.v = old.clone();
        for (a, g) in gravity.iter().enumerate() { for v in &mut s.v[a] { *v += g * h } }
        // Crowded cells push out a little and sparse ones draw in, so the liquid keeps its volume.
        let st = [self.step_of(0), self.step_of(1), self.step_of(2)];
        let extra: Vec<f32> = (0..n).map(|i| {
            if s.kind[i] != FULL { return 0.0 }
            let inner = st.iter().all(|a| s.kind[i - a] != AIR && s.kind[i + a] != AIR);
            (count[i] / 8.0 - 1.0).clamp(if inner { -0.5 } else { 0.0 }, 1.0) * 0.2 * self.dx / h
        }).collect();
        self.project(s, solid, &extra);
        // Speeds also just outside the liquid, for the drops near its surface.
        for a in 0..3 {
            let mut known: Vec<bool> = (0..n).map(|i| seen[a][i] > 0.0 && (s.kind[i] == FULL || i >= st[a] && s.kind[i - st[a]] == FULL)).collect();
            for _ in 0..2 {
                let add: Vec<(usize, f32)> = (st[2]..n - st[2]).filter(|i| !known[*i]).filter_map(|i| {
                    let (mut sum, mut c) = (0.0, 0.0);
                    for b in st { for j in [i - b, i + b] { if known[j] { sum += s.v[a][j]; c += 1.0 } } }
                    (c > 0.0).then(|| (i, sum / c))
                }).collect();
                for (i, v) in add { s.v[a][i] = v; known[i] = true }
            }
        }
        let delta: [Vec<f32>; 3] = std::array::from_fn(|a| s.v[a].iter().zip(&old[a]).zip(&seen[a]).map(|((v, o), w)| if *w > 0.0 { v - o } else { 0.0 }).collect());
        let mats: Vec<[V3; 3]> = walls.iter().map(|w| matrix(w.pose.1)).collect();
        let drops: Vec<(V3, V3)> = s.at.iter().copied().zip(s.go.iter().copied()).collect();
        let (lo, hi): (V3, V3) = (self.lo.map(|v| v + self.dx * 1.01), std::array::from_fn(|i| self.lo[i] + (self.m[i] as f32 - 1.01) * self.dx));
        let moved = many(&drops, |(p, u)| {
            let g = self.grid(*p);
            let now = self.speed(&s.v, g);
            let u = lerp(now, add(*u, self.speed(&delta, g)), 0.97);
            let mid = add(g, mul(now, h / self.dx * 0.5));
            let mut q: V3 = add(*p, mul(self.speed(&s.v, mid), h));
            let mut u = u;
            for (w, m) in walls.iter().zip(&mats) {
                let d = sub(q, w.pose.0);
                let l: V3 = std::array::from_fn(|x| m[0][x] * d[0] + m[1][x] * d[1] + m[2][x] * d[2]);
                if (0..3).any(|a| l[a] < w.lo[a] || l[a] > w.hi[a]) { continue }
                let (d, n) = w.field.at(l);
                if d >= 0.0 { continue }
                let n = rows(m, n);
                q = add(q, mul(n, 0.05 * self.dx - d));
                let into = dot(sub(u, add(w.v, cross(w.w, sub(q, w.x)))), n);
                if into < 0.0 { u = sub(u, mul(n, into)) }
            }
            for a in 0..3 {
                if q[a] < lo[a] { q[a] = lo[a]; u[a] = u[a].max(0.0) } else if q[a] > hi[a] { q[a] = hi[a]; u[a] = u[a].min(0.0) }
            }
            if !q.iter().chain(&u).all(|v| v.is_finite()) { (q, u) = (lo, [0.0; 3]) }
            (q, u)
        });
        (s.at, s.go) = moved.into_iter().unzip();
    }

    /// The inside of the tank.
    pub fn tank(&self) -> [V3; 2] { [self.lo.map(|v| v + self.dx), std::array::from_fn(|i| self.lo[i] + (self.m[i] as f32 - 1.0) * self.dx)] }

    /// Whether there is liquid at a point, and how fast it goes.
    pub fn wet_at(&self, s: &State, p: V3) -> Option<V3> {
        let g = self.grid(p);
        if (0..3).any(|i| g[i] < 0.0 || g[i] >= self.m[i] as f32) || s.kind[self.ix(g.map(|v| v as usize))] != FULL { return None }
        Some(self.speed(&s.v, g))
    }

    pub fn keep(&self, s: &State) -> Kept {
        if self.liquid { return Kept::Drops(s.at.iter().map(|p| { let g = self.grid(*p); std::array::from_fn(|i| (g[i] / self.m[i] as f32 * 65535.0) as u16) }).collect()) }
        let (mut a, mut b) = (self.m, [0; 3]);
        for i in 0..s.dens.len() { if s.dens[i] > 0.004 || s.heat[i] > 0.004 { let c = self.of(i); for k in 0..3 { a[k] = a[k].min(c[k]); b[k] = b[k].max(c[k] + 1) } } }
        let n: [usize; 3] = std::array::from_fn(|k| b[k].saturating_sub(a[k]));
        let mut v = Vec::with_capacity(n.iter().product());
        for z in 0..n[2] { for y in 0..n[1] { for x in 0..n[0] { let i = self.ix([a[0] + x, a[1] + y, a[2] + z]); v.push([s.dens[i], s.heat[i]].map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8)) } } }
        Kept::Smoke { from: a, n, v }
    }

    /// Density and heat between two kept steps, with an empty rim, and where the first cell's middle is.
    pub fn cloud(&self, a: &Kept, b: &Kept, t: f32) -> (V3, f32, [usize; 3], Vec<[f32; 2]>) {
        let (Kept::Smoke { from: fa, n: na, v: va }, Kept::Smoke { from: fb, n: nb, v: vb }) = (a, b) else { return ([0.0; 3], self.dx, [0; 3], vec![]) };
        if va.is_empty() && vb.is_empty() { return ([0.0; 3], self.dx, [0; 3], vec![]) }
        let lo: [usize; 3] = std::array::from_fn(|i| fa[i].min(fb[i]));
        let n: [usize; 3] = std::array::from_fn(|i| (fa[i] + na[i]).max(fb[i] + nb[i]) - lo[i] + 2);
        let mut out = vec![[0f32; 2]; n.iter().product()];
        for (from, size, v, k) in [(fa, na, va, 1.0 - t), (fb, nb, vb, t)] {
            for (i, v) in v.iter().enumerate() {
                let c = [i % size[0], i / size[0] % size[1], i / size[0] / size[1]];
                let j: [usize; 3] = std::array::from_fn(|a| c[a] + from[a] - lo[a] + 1);
                let o = &mut out[(j[2] * n[1] + j[1]) * n[0] + j[0]];
                for a in 0..2 { o[a] += f32::from(v[a]) / 255.0 * k }
            }
        }
        (std::array::from_fn(|i| self.lo[i] + (lo[i] as f32 - 0.5) * self.dx), self.dx, n, out)
    }

    /// The surface around the drops between two kept steps.
    pub fn skin(&self, a: &Kept, b: &Kept, t: f32) -> Mesh {
        let (Kept::Drops(a), Kept::Drops(b)) = (a, b) else { return vec![] };
        let at = |v: &[u16; 3]| -> V3 { std::array::from_fn(|i| f32::from(v[i]) / 65535.0 * self.m[i] as f32 + 1.0) };
        let drops: Vec<V3> = b.iter().enumerate().map(|(i, q)| a.get(i).map_or(at(q), |p| lerp(at(p), at(q), t))).collect();
        // Distance to the mean of the drops around (Zhu and Bridson 2005), on a grid one cell wider, then smoothed.
        const R: f32 = 1.7;
        let n = self.m.map(|m| m + 3);
        let ix = |c: [usize; 3]| (c[2] * n[1] + c[1]) * n[0] + c[0];
        let mut sum = vec![[0f32; 4]; n.iter().product()];
        for p in &drops {
            let (lo, hi): ([usize; 3], [usize; 3]) = (p.map(|v| (v - R).ceil().max(0.0) as usize), std::array::from_fn(|i| ((p[i] + R) as usize).min(n[i] - 1)));
            for k in lo[2]..=hi[2] { for j in lo[1]..=hi[1] { for i in lo[0]..=hi[0] {
                let d = sub([i as f32, j as f32, k as f32], *p);
                let w = 1.0 - dot(d, d) / (R * R);
                if w <= 0.0 { continue }
                let (w, s) = (w * w * w, &mut sum[ix([i, j, k])]);
                for a in 0..3 { s[a] += w * p[a] }
                s[3] += w;
            } } }
        }
        let mut d: Vec<f32> = sum.iter().enumerate().map(|(i, s)| {
            if s[3] <= 0.0 { return 0.8 }
            let g = [(i % n[0]) as f32, (i / n[0] % n[1]) as f32, (i / n[0] / n[1]) as f32];
            (len(sub(g, std::array::from_fn(|a| s[a] / s[3]))) - 0.75).min(0.8)
        }).collect();
        for _ in 0..2 { for st in [1, n[0], n[0] * n[1]] {
            let old = d.clone();
            for i in st..d.len() - st { d[i] = 0.25 * (old[i - st] + old[i + st]) + 0.5 * old[i] }
        } }
        // Nothing sticks out of the grid, so the surface is always closed.
        for (i, d) in d.iter_mut().enumerate() { let c = [i % n[0], i / n[0] % n[1], i / n[0] / n[1]]; if (0..3).any(|a| c[a] == 0 || c[a] == n[a] - 1) { *d = d.max(0.05) } }
        let mut m = mesh::nets(&d, n, self.lo.map(|v| v - self.dx), self.dx, &|p| p);
        mesh::smooth(&mut m, 180.0);
        m
    }
}
