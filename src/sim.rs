//! Rigid bodies that fall, stack and break. Every piece has a distance field and a set of surface points;
//! a contact is a point of one piece inside, or close to, the field of another.
//! The whole run is kept, so a frame only looks up poses and stays independent of the frames before it.
use crate::cloth::{Around, Cloth, State};
use crate::fluid::{self, Fluid, Kept, Wall};
use crate::mesh::{V3, add, cross, dot, len, lerp, mul, sub, unit};
use crate::trace::rows;
use std::collections::{HashMap, HashSet};

pub type Quat = [f32; 4];
/// Contacts are found this many times a second, and solved `SUB` times in between.
pub const RATE: usize = 240;
const SUB: usize = 4;
pub const MAX_PIECES: usize = 4000;
/// Bytes a run may keep. After that everything stands still.
const BUDGET: usize = 3 << 30;

fn turn(q: Quat, v: V3) -> V3 { let u = [q[0], q[1], q[2]]; let t = mul(cross(u, v), 2.0); add(add(v, mul(t, q[3])), cross(u, t)) }
fn back(q: Quat, v: V3) -> V3 { turn([-q[0], -q[1], -q[2], q[3]], v) }
fn norm(q: Quat) -> Quat { let l = q.iter().map(|v| v * v).sum::<f32>().sqrt(); q.map(|v| v / l) }
/// Turns `q` further by the rotation vector `w`.
fn spin(q: Quat, w: V3) -> Quat {
    let h = [w[0] * 0.5, w[1] * 0.5, w[2] * 0.5];
    let (u, c) = ([q[0], q[1], q[2]], cross(h, [q[0], q[1], q[2]]));
    norm([q[0] + h[0] * q[3] + c[0], q[1] + h[1] * q[3] + c[1], q[2] + h[2] * q[3] + c[2], q[3] - dot(h, u)])
}
pub fn matrix(q: Quat) -> [V3; 3] {
    let c = [turn(q, [1.0, 0.0, 0.0]), turn(q, [0.0, 1.0, 0.0]), turn(q, [0.0, 0.0, 1.0])];
    std::array::from_fn(|i| std::array::from_fn(|j| c[j][i]))
}
pub fn quat(m: [V3; 3]) -> Quat {
    let t = m[0][0] + m[1][1] + m[2][2];
    if t > 0.0 { return norm([m[2][1] - m[1][2], m[0][2] - m[2][0], m[1][0] - m[0][1], 1.0 + t]) }
    let i = (0..3).max_by(|a, b| m[*a][*a].total_cmp(&m[*b][*b])).unwrap_or(0);
    let (j, k) = ((i + 1) % 3, (i + 2) % 3);
    let mut q = [0.0; 4];
    q[i] = 1.0 + m[i][i] - m[j][j] - m[k][k];
    q[j] = m[j][i] + m[i][j];
    q[k] = m[k][i] + m[i][k];
    q[3] = m[k][j] - m[j][k];
    norm(q)
}
pub fn mix(a: Pose, b: Pose, t: f32) -> Pose {
    let s = if (0..4).map(|i| a.1[i] * b.1[i]).sum::<f32>() < 0.0 { -1.0 } else { 1.0 };
    (lerp(a.0, b.0, t), norm(std::array::from_fn(|i| a.1[i] + (b.1[i] * s - a.1[i]) * t)))
}
pub fn invert(m: [V3; 3]) -> [V3; 3] {
    let c = [cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1])];
    let d = dot(m[0], c[0]);
    if d.abs() < 1e-30 { return [[0.0; 3]; 3] }
    std::array::from_fn(|i| std::array::from_fn(|j| c[j][i] / d))
}

/// Where the origin of a piece's object is, and how it is turned.
pub type Pose = (V3, Quat);

pub enum Field { Ball(V3, f32), Block(V3, V3, f32), Grid { lo: V3, s: V3, n: [usize; 3], d: Vec<f32> } }

fn nearest(p: V3, t: &[V3; 3]) -> V3 {
    let [a, b, c] = *t;
    let (ab, ac, ap) = (sub(b, a), sub(c, a), sub(p, a));
    let (d1, d2) = (dot(ab, ap), dot(ac, ap));
    if d1 <= 0.0 && d2 <= 0.0 { return a }
    let bp = sub(p, b);
    let (d3, d4) = (dot(ab, bp), dot(ac, bp));
    if d3 >= 0.0 && d4 <= d3 { return b }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 { return add(a, mul(ab, d1 / (d1 - d3).max(1e-30))) }
    let cp = sub(p, c);
    let (d5, d6) = (dot(ab, cp), dot(ac, cp));
    if d6 >= 0.0 && d5 <= d6 { return c }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 { return add(a, mul(ac, d2 / (d2 - d6).max(1e-30))) }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 { return add(b, mul(sub(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-30))) }
    let k = 1.0 / (va + vb + vc).max(1e-30);
    add(a, add(mul(ab, vb * k), mul(ac, vc * k)))
}

pub fn bounds(p: impl Iterator<Item = V3>) -> [V3; 2] {
    p.fold([[f32::MAX; 3], [f32::MIN; 3]], |b, p| [std::array::from_fn(|i| b[0][i].min(p[i])), std::array::from_fn(|i| b[1][i].max(p[i]))])
}

impl Field {
    /// Signed distance of a closed mesh on a grid with `res` cells along its longest side.
    pub fn grid(m: &[[V3; 3]], res: usize) -> Field {
        let [lo, hi] = bounds(m.iter().flatten().copied());
        let ext = sub(hi, lo);
        let long = ext[0].max(ext[1]).max(ext[2]).max(1e-6);
        let cells = ext.map(|e| ((res as f32 * e / long).ceil()).max(8.0));
        let s: V3 = std::array::from_fn(|i| ext[i].max(long * 1e-3) / cells[i]);
        // An odd offset keeps the grid rows away from the edges of the mesh.
        let lo: V3 = std::array::from_fn(|i| lo[i] - s[i] * [2.3719, 2.4173, 2.3391][i]);
        let n = cells.map(|c| c as usize + 6);
        let ix = |i: usize, j: usize, k: usize| (k * n[1] + j) * n[0] + i;
        let at = |i: usize, j: usize, k: usize| [lo[0] + i as f32 * s[0], lo[1] + j as f32 * s[1], lo[2] + k as f32 * s[2]];
        let mut best = vec![(f32::MAX, 0u32); n[0] * n[1] * n[2]];
        let mut hits: Vec<Vec<(f32, i32)>> = vec![vec![]; n[1] * n[2]];
        for (id, t) in m.iter().enumerate() {
            let [a, b] = bounds(t.iter().copied());
            let from: [usize; 3] = std::array::from_fn(|i| ((a[i] - lo[i]) / s[i]).floor().max(0.0) as usize);
            let to: [usize; 3] = std::array::from_fn(|i| (((b[i] - lo[i]) / s[i]).ceil() as usize).min(n[i] - 1));
            let edge = |u: V3, v: V3, y: f32, z: f32| (v[1] - u[1]) * (z - u[2]) - (v[2] - u[2]) * (y - u[1]);
            for k in from[2]..=to[2] { for j in from[1]..=to[1] {
                for i in from[0]..=to[0] {
                    let p = at(i, j, k);
                    let d = len(sub(p, nearest(p, t)));
                    let c = &mut best[ix(i, j, k)];
                    if d < c.0 { *c = (d, id as u32) }
                }
                let [_, y, z] = at(0, j, k);
                let w = [edge(t[1], t[2], y, z), edge(t[2], t[0], y, z), edge(t[0], t[1], y, z)];
                let sum = w[0] + w[1] + w[2];
                if sum != 0.0 && (w.iter().all(|v| *v > 0.0) || w.iter().all(|v| *v < 0.0)) {
                    hits[k * n[1] + j].push(((w[0] * t[0][0] + w[1] * t[1][0] + w[2] * t[2][0]) / sum, if sum > 0.0 { 1 } else { -1 }));
                }
            } }
        }
        // Hand the nearest triangle on to the neighbors, once along every diagonal and back again.
        for turn in 0..16 {
            let go = |a: usize, i: usize, n: usize| if turn >> a & 1 == 0 { i } else { n - 1 - i };
            for k in 0..n[2] { for j in 0..n[1] { for i in 0..n[0] {
                let c = [go(0, i, n[0]), go(1, j, n[1]), go(2, k, n[2])];
                let p = at(c[0], c[1], c[2]);
                for a in 0..3 {
                    let mut o = c;
                    if turn >> a & 1 == 0 { if c[a] == 0 { continue } o[a] -= 1 } else { if c[a] + 1 == n[a] { continue } o[a] += 1 }
                    let (d, id) = best[ix(o[0], o[1], o[2])];
                    let me = &mut best[ix(c[0], c[1], c[2])];
                    if d == f32::MAX || id == me.1 && me.0 < f32::MAX { continue }
                    let d = len(sub(p, nearest(p, &m[id as usize])));
                    if d < me.0 { *me = (d, id) }
                }
            } } }
        }
        let d = (0..best.len()).map(|c| {
            let x = lo[0] + (c % n[0]) as f32 * s[0];
            let inside = hits[c / n[0]].iter().filter(|h| h.0 > x).map(|h| h.1).sum::<i32>() != 0;
            if inside { -best[c].0 } else { best[c].0 }
        }).collect();
        Field::Grid { lo, s, n, d }
    }

    /// Distance and direction away from the solid.
    pub fn at(&self, p: V3) -> (f32, V3) {
        match self {
            Field::Ball(c, r) => { let v = sub(p, *c); (len(v) - r, unit(v)) }
            Field::Block(c, h, r) => {
                let v = sub(p, *c);
                let q: V3 = std::array::from_fn(|i| v[i].abs() - (h[i] - r));
                let sign = v.map(|v| if v < 0.0 { -1.0 } else { 1.0 });
                let out = q.map(|q| q.max(0.0));
                let l = len(out);
                if l > 0.0 { return (l - r, std::array::from_fn(|i| out[i] / l * sign[i])) }
                let i = (0..3).max_by(|a, b| q[*a].total_cmp(&q[*b])).unwrap_or(0);
                let mut n = [0.0; 3];
                n[i] = sign[i];
                (q[i] - r, n)
            }
            Field::Grid { lo, s, n, d } => {
                let g: V3 = std::array::from_fn(|i| ((p[i] - lo[i]) / s[i]).clamp(0.0, n[i] as f32 - 1.001));
                let c = g.map(|v| v as usize);
                let f: V3 = std::array::from_fn(|i| g[i] - c[i] as f32);
                let v = |i: usize, j: usize, k: usize| d[((c[2] + k) * n[1] + c[1] + j) * n[0] + c[0] + i];
                let x = |j: usize, k: usize| v(0, j, k) + (v(1, j, k) - v(0, j, k)) * f[0];
                let y = |k: usize| x(0, k) + (x(1, k) - x(0, k)) * f[1];
                let (a, b) = (y(0), y(1));
                let val = a + (b - a) * f[2];
                let blend = |h: &dyn Fn(usize, usize) -> f32, u: f32, w: f32| { let (a, b) = (h(0, 0) + (h(1, 0) - h(0, 0)) * u, h(0, 1) + (h(1, 1) - h(0, 1)) * u); a + (b - a) * w };
                let grad = unit([
                    blend(&|j, k| v(1, j, k) - v(0, j, k), f[1], f[2]) / s[0],
                    blend(&|i, k| v(i, 1, k) - v(i, 0, k), f[0], f[2]) / s[1],
                    blend(&|i, j| v(i, j, 1) - v(i, j, 0), f[0], f[1]) / s[2],
                ]);
                let out = sub(p, std::array::from_fn(|i| lo[i] + g[i] * s[i]));
                if dot(out, out) < 1e-12 { return (val, grad) }
                let v = add(out, mul(grad, val.max(0.0)));
                (len(v), unit(v))
            }
        }
    }
}

/// Corners first, then points along edges and faces, no two closer than a gap that leaves at most `cap`.
fn points(m: &[[V3; 3]], cap: usize) -> Vec<V3> {
    let [lo, hi] = bounds(m.iter().flatten().copied());
    let long = len(sub(hi, lo)).max(1e-9);
    let mut far = vec![];
    for i in 0..27 {
        let d = [(i % 3) as f32 - 1.0, (i / 3 % 3) as f32 - 1.0, (i / 9) as f32 - 1.0];
        if i == 13 { continue }
        if let Some(p) = m.iter().flatten().copied().reduce(|a, b| if dot(b, d) > dot(a, d) + long * 1e-6 { b } else { a }) { far.push(p) }
    }
    let mut gap = long / 9.0;
    loop {
        let key = |p: V3| p.map(|v| (v / gap).floor() as i32);
        let (mut out, mut seen): (Vec<V3>, HashMap<[i32; 3], Vec<V3>>) = (vec![], HashMap::new());
        let mut put = |p: V3, gap: f32| {
            let k = key(p);
            let clear = (0..27).all(|i| seen.get(&[k[0] + i % 3 - 1, k[1] + i / 3 % 3 - 1, k[2] + i / 9 - 1]).is_none_or(|l| l.iter().all(|q| len(sub(*q, p)) >= gap)));
            if clear { seen.entry(k).or_default().push(p); out.push(p) }
        };
        for p in &far { put(*p, long * 1e-4) }
        for p in m.iter().flatten() { put(*p, gap) }
        for t in m {
            let n = ((0..3).map(|i| len(sub(t[i], t[(i + 1) % 3]))).fold(0.0, f32::max) / gap).ceil().clamp(1.0, 40.0) as usize;
            for i in 0..=n { for j in 0..=n - i { put(add(t[0], add(mul(sub(t[1], t[0]), i as f32 / n as f32), mul(sub(t[2], t[0]), j as f32 / n as f32))), gap) } }
        }
        if out.len() <= cap.max(far.len()) { return out }
        gap *= 1.25;
    }
}

/// One solid part, described in the frame of its object.
pub struct Piece { pub field: Field, pts: Vec<V3>, /** Radius of the points: balls are one thick point. */ thick: f32, pub lo: V3, pub hi: V3, pub mass: f32, volume: f32, com: V3, spread: [V3; 3], pub radius: f32, group: usize, pub friction: f32 }

impl Piece {
    pub fn new(m: &[crate::mesh::Tri], field: Option<Field>, res: usize, cap: usize, shrink: f32, density: f32, group: usize) -> Piece {
        let (v, com, spread) = crate::mesh::solid(m);
        let tris: Vec<[V3; 3]> = m.iter().map(|t| t.p).collect();
        let [lo, hi] = bounds(tris.iter().flatten().copied());
        let field = field.unwrap_or_else(|| Field::grid(&tris, res));
        let (pts, thick) = if let Field::Ball(c, r) = &field { (vec![*c], *r) } else { (points(&tris, cap).into_iter().map(|p| lerp(com, p, shrink)).collect(), 0.0) };
        Piece { field, pts, thick, lo, hi, mass: v * density, volume: v, com, spread: spread.map(|r| mul(r, density)), radius: len(sub(hi, lo)) / 2.0, group, friction: 0.0 }
    }
}

/// Points inside a solid to cut it around, closer together near `focus`.
pub fn sites(m: &[crate::mesh::Tri], field: &Field, n: usize, seed: u32, focus: Option<V3>) -> Vec<V3> {
    let [lo, hi] = bounds(m.iter().flat_map(|t| t.p));
    let mut at = 0;
    let mut dice = || { at += 1; crate::fx::pcg(crate::fx::pcg(at) ^ seed) as f32 / 4294967296.0 };
    let (mut out, mut tries) = (vec![], 0);
    while out.len() < n {
        tries += 1;
        let mut p: V3 = std::array::from_fn(|i| lo[i] + (hi[i] - lo[i]) * dice());
        if let Some(f) = focus { p = lerp(f, p, dice()) }
        // Thin shells are hard to hit, so after a while any place will do: the cells still cut the shell.
        if field.at(p).0 < 0.0 || tries > n * 200 { out.push(p) }
    }
    out
}

/// `f` for every item, on all cores, in order.
pub fn many<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let n = items.len().div_ceil(std::thread::available_parallelism().map_or(1, |n| n.get())).max(1);
    std::thread::scope(|s| {
        let jobs: Vec<_> = items.chunks(n).map(|c| s.spawn(|| c.iter().map(&f).collect::<Vec<_>>())).collect();
        jobs.into_iter().flat_map(|j| j.join().unwrap_or_else(|e| std::panic::resume_unwind(e))).collect()
    })
}

/// What the pieces of one object share.
#[derive(Clone, Default)]
pub struct Group {
    pub object: usize, pub fixed: bool, /** Second at which it is let go. */ pub start: f32, pub friction: f32, pub bounce: f32, pub velocity: V3, pub spin: V3, pub drag: f32,
    /// Speed of a hit that breaks it, and a second at which it breaks anyway.
    pub strength: Option<f32>, pub at: Option<f32>, pub burst: f32,
}

#[derive(Clone)]
struct Body { x: V3, q: Quat, v: V3, w: V3, com: V3, pieces: Vec<usize>, inv: f32, inertia: [V3; 3], fixed: bool, held: bool, /** Movement within this step. */ dx: V3, dr: V3, spin: [V3; 3] }

struct Contact { a: usize, b: usize, key: u64, n: V3, t: [V3; 2], ra: V3, rb: V3, gap: f32, mass: [f32; 3], push: [f32; 3], most: f32, speed: f32, mu: f32, bounce: f32, stiff: bool }

struct Touch { a: usize, b: usize, key: u64, p: V3, n: V3, d: f32 }

pub struct Sim { pub pieces: Vec<Piece>, pub groups: Vec<Group>, near: Vec<Vec<usize>>, anchored: Vec<bool>, pub gravity: V3, pub cloths: Vec<Cloth>, pub gust: f32, pub fluids: Vec<Fluid> }

/// What moves by keys: the pose of an object, and the wind, both at a second.
pub struct Keys<'a> { pub pose: &'a dyn Fn(usize, f64) -> Pose, pub wind: &'a dyn Fn(f64) -> V3 }

/// Two neighbors in a list of kept steps, and where `k` is between them.
pub fn between<T>(list: &[T], k: f64) -> (&T, &T, f32) {
    let i = (k as usize).min(list.len() - 1);
    (&list[i], &list[(i + 1).min(list.len() - 1)], k.fract() as f32)
}

/// The part that moves on, with the poses of all pieces for every second step.
#[derive(Default)]
pub struct Run { bytes: usize, full: bool,  fluids: Vec<fluid::State>, /** Every fluid, for every second step of it. */ pub kept: Vec<Vec<Kept>>, cloths: Vec<State>, /** Points of all cloths, for every fourth step. */ pub points: Vec<Vec<Box<[V3]>>>, bodies: Vec<Body>, of: Vec<usize>, old: Vec<(u64, [f32; 3])>, step: usize, pub log: Vec<Box<[Pose]>> }

impl Sim {
    /// `anchor` says for every piece whether it stays in place when its fixed object breaks.
    pub fn new(pieces: Vec<Piece>, groups: Vec<Group>, anchored: Vec<bool>, gravity: V3, cloths: Vec<Cloth>, gust: f32, fluids: Vec<Fluid>) -> Sim {
        let mut pieces = pieces;
        for p in &mut pieces { p.friction = groups[p.group].friction }
        let mut near = vec![vec![]; pieces.len()];
        for a in 0..pieces.len() { for b in a + 1..pieces.len() {
            let (p, q) = (&pieces[a], &pieces[b]);
            if p.group != q.group { break }
            let gap = p.radius.min(q.radius) * 0.12;
            if (0..3).any(|i| p.lo[i] > q.hi[i] + gap || q.lo[i] > p.hi[i] + gap) { continue }
            if p.pts.iter().any(|v| q.field.at(*v).0 < gap) || q.pts.iter().any(|v| p.field.at(*v).0 < gap) { near[a].push(b); near[b].push(a) }
        } }
        Sim { pieces, groups, near, anchored, gravity, cloths, gust, fluids }
    }

    fn body(&self, pieces: Vec<usize>, pose: Pose, fixed: bool, held: bool) -> Body {
        let mass: f32 = pieces.iter().map(|i| self.pieces[*i].mass).sum();
        let com = mul(pieces.iter().fold([0.0; 3], |c, i| add(c, mul(self.pieces[*i].com, self.pieces[*i].mass))), 1.0 / mass.max(1e-30));
        let mut s = [[0f32; 3]; 3];
        for i in &pieces {
            let (p, d) = (&self.pieces[*i], sub(self.pieces[*i].com, com));
            for (a, row) in s.iter_mut().enumerate() { for (b, v) in row.iter_mut().enumerate() { *v += p.spread[a][b] + p.mass * d[a] * d[b] } }
        }
        let t = s[0][0] + s[1][1] + s[2][2];
        let inertia = invert(std::array::from_fn(|a| std::array::from_fn(|b| if a == b { t - s[a][b] } else { -s[a][b] })));
        Body { x: add(pose.0, turn(pose.1, com)), q: pose.1, v: [0.0; 3], w: [0.0; 3], com, pieces, inv: 1.0 / mass.max(1e-30), inertia, fixed, held, dx: [0.0; 3], dr: [0.0; 3], spin: [[0.0; 3]; 3] }
    }

    /// Runs until the poses at second `t` are known.
    pub fn until(&self, r: &mut Run, t: f64, keys: &Keys) {
        if r.log.is_empty() {
            r.of = vec![0; self.pieces.len()];
            for g in 0..self.groups.len() {
                let own: Vec<usize> = (0..self.pieces.len()).filter(|i| self.pieces[*i].group == g).collect();
                for i in &own { r.of[*i] = r.bodies.len() }
                let gr = &self.groups[g];
                r.bodies.push(self.body(own, (keys.pose)(gr.object, 0.0), gr.fixed, true));
            }
            r.log.push(self.poses(r));
            r.cloths = self.cloths.iter().map(|c| c.start((keys.pose)(c.object, 0.0))).collect();
            r.points.push(r.cloths.iter().map(|c| c.x.clone().into()).collect());
            r.fluids = self.fluids.iter().map(Fluid::start).collect();
            r.kept.push(self.fluids.iter().zip(&r.fluids).map(|(f, s)| f.keep(s)).collect());
        }
        // Always one step further than `t`, so a frame sees the same whether or not later ones came first.
        let behind = |n: usize, rate: usize| (n - 1) as f64 <= t * rate as f64;
        while behind(r.log.len(), RATE / 2) || !r.cloths.is_empty() && behind(r.points.len(), RATE / 4) || !r.fluids.is_empty() && behind(r.kept.len(), fluid::RATE / 2) {
            if r.bytes > BUDGET {
                if !r.full { eprintln!("the simulation stops at {:.1} s: it needs more than 3 GB", r.step as f64 / RATE as f64); r.full = true }
                break;
            }
            self.step(r, keys);
            self.step(r, keys);
            r.bytes += r.of.len() * size_of::<Pose>();
            r.log.push(self.poses(r));
            if !r.cloths.is_empty() && r.step.is_multiple_of(4) {
                r.bytes += r.cloths.iter().map(|c| c.x.len() * 12).sum::<usize>();
                r.points.push(r.cloths.iter().map(|c| c.x.clone().into()).collect()) }
        }
    }

    fn poses(&self, r: &Run) -> Box<[Pose]> { r.of.iter().map(|b| { let b = &r.bodies[*b]; (sub(b.x, turn(b.q, b.com)), b.q) }).collect() }

    /// Frees the pieces in `gone` and turns what no longer hangs together into bodies of its own.
    fn split(&self, r: &mut Run, body: usize, gone: &HashSet<usize>, burst: f32) {
        let old = r.bodies[body].clone();
        let pose = (sub(old.x, turn(old.q, old.com)), old.q);
        let mut left: HashSet<usize> = old.pieces.iter().copied().filter(|i| !gone.contains(i)).collect();
        let mut parts: Vec<(Vec<usize>, bool)> = vec![];
        for i in &old.pieces {
            if gone.contains(i) { parts.push((vec![*i], false)); continue }
            if !left.remove(i) { continue }
            let (mut part, mut k) = (vec![*i], 0);
            while k < part.len() { for j in &self.near[part[k]] { if left.remove(j) { part.push(*j) } } k += 1 }
            let stays = old.fixed && part.iter().any(|i| self.anchored[*i]);
            part.sort_unstable();
            parts.push((part, stays));
        }
        for (k, (part, stays)) in parts.into_iter().enumerate() {
            let mut b = self.body(part, pose, stays, stays);
            if !stays {
                let arm = sub(b.x, old.x);
                b.v = add(add(old.v, cross(old.w, arm)), if burst > 0.0 { mul(unit(arm), burst) } else { [0.0; 3] });
                b.w = old.w;
            }
            let id = if k == 0 { body } else { r.bodies.push(b.clone()); r.bodies.len() - 1 };
            for i in &b.pieces { r.of[*i] = id }
            r.bodies[id] = b;
        }
    }

    fn touches(&self, r: &Run, h: f32) -> Vec<Touch> {
        let turned: Vec<[V3; 3]> = r.bodies.iter().map(|b| matrix(b.q)).collect();
        // Boxes in the world, sorted along x.
        let mut boxes: Vec<(V3, V3, usize)> = self.pieces.iter().enumerate().map(|(i, p)| {
            let (b, m) = (&r.bodies[r.of[i]], &turned[r.of[i]]);
            let c = add(b.x, rows(m, sub(lerp(p.lo, p.hi, 0.5), b.com)));
            let half = mul(sub(p.hi, p.lo), 0.5);
            let reach = p.radius * 0.02 + (len(b.v) + len(b.w) * p.radius) * h;
            let e: V3 = std::array::from_fn(|k| (0..3).map(|j| m[k][j].abs() * half[j]).sum::<f32>() + reach);
            (sub(c, e), add(c, e), i)
        }).collect();
        boxes.sort_by(|a, b| a.0[0].total_cmp(&b.0[0]).then(a.2.cmp(&b.2)));
        let mut out = vec![];
        for (k, a) in boxes.iter().enumerate() {
            for b in &boxes[k + 1..] {
                if b.0[0] > a.1[0] { break }
                if a.0[1] > b.1[1] || b.0[1] > a.1[1] || a.0[2] > b.1[2] || b.0[2] > a.1[2] { continue }
                let (i, j) = (a.2.min(b.2), a.2.max(b.2));
                let (x, y) = (&r.bodies[r.of[i]], &r.bodies[r.of[j]]);
                if r.of[i] == r.of[j] || x.held && y.held { continue }
                let (p, q) = (&self.pieces[i], &self.pieces[j]);
                let reach = p.radius.min(q.radius) * 0.02 + (len(sub(x.v, y.v)) + len(x.w) * p.radius + len(y.w) * q.radius) * h;
                let mut all = vec![];
                for (side, (from, to, f, t)) in [(p, q, x, y), (q, p, y, x)].into_iter().enumerate() {
                    let (mf, mt) = (&turned[r.of[if side == 0 { i } else { j }]], &turned[r.of[if side == 0 { j } else { i }]]);
                    let near = reach + from.thick;
                    for (id, v) in from.pts.iter().enumerate() {
                        let w = add(f.x, rows(mf, sub(*v, f.com)));
                        let d = sub(w, t.x);
                        let l = add([mt[0][0] * d[0] + mt[1][0] * d[1] + mt[2][0] * d[2], mt[0][1] * d[0] + mt[1][1] * d[1] + mt[2][1] * d[2], mt[0][2] * d[0] + mt[1][2] * d[1] + mt[2][2] * d[2]], t.com);
                        if (0..3).any(|a| l[a] < to.lo[a] - near || l[a] > to.hi[a] + near) { continue }
                        let (d, n) = to.field.at(l);
                        if d > near { continue }
                        let n = rows(mt, n);
                        // The normal always points from `j` to `i`, the point lies halfway.
                        let p = sub(w, mul(n, from.thick + (d - from.thick) * 0.5));
                        all.push(Touch { a: i, b: j, key: (i as u64) << 40 | (j as u64) << 16 | (side as u64) << 15 | id as u64, p, n: if side == 0 { n } else { mul(n, -1.0) }, d: d - from.thick });
                    }
                }
                thin(all, &r.old, &mut out);
            }
        }
        out
    }

    /// Breaks what is hit hard enough. The hit is judged before it is solved, so it only moves the pieces it frees.
    fn breaks(&self, r: &mut Run, touches: &[Touch], h: f32) -> bool {
        let mut gone: Vec<(usize, HashSet<usize>)> = vec![];
        for c in touches {
            let (i, j) = (r.of[c.a], r.of[c.b]);
            let (x, y) = (&r.bodies[i], &r.bodies[j]);
            let speed = |b: &Body| add(b.v, cross(b.w, sub(c.p, b.x)));
            let closing = -dot(sub(speed(x), speed(y)), c.n);
            if closing <= 0.0 || c.d > closing * h { continue }
            for (piece, own, other) in [(c.a, i, y), (c.b, j, x)] {
                let Some(strength) = self.groups[self.pieces[piece].group].strength else { continue };
                if r.bodies[own].pieces.len() < 2 { continue }
                let p = &self.pieces[piece];
                let hit = closing * if other.held { 1.0 } else { let m = 1.0 / other.inv; m / (m + p.mass) };
                if hit < strength { continue }
                let far = p.radius * (hit / strength.max(1e-3)).min(20.0);
                let b = &r.bodies[own];
                let at = add(back(b.q, sub(c.p, b.x)), b.com);
                let set = b.pieces.iter().copied().filter(|k| *k == piece || len(sub(self.pieces[*k].com, at)) < far);
                match gone.iter_mut().find(|g| g.0 == own) { Some(g) => g.1.extend(set), None => gone.push((own, set.collect())) }
            }
        }
        for (b, set) in &gone { self.split(r, *b, set, 0.0) }
        !gone.is_empty()
    }

    fn step(&self, r: &mut Run, keys: &Keys) {
        let pose = keys.pose;
        if !self.fluids.is_empty() { self.float(r) }
        if self.cloths.is_empty() { self.rigid(r, pose); return self.flow(r, keys) }
        let from = self.poses(r);
        self.rigid(r, pose);
        let moved: Vec<(Pose, Pose)> = from.iter().copied().zip(self.poses(r)).collect();
        let near: Vec<[V3; 2]> = self.pieces.iter().zip(&moved).map(|(p, m)| {
            let (c, half, r) = (lerp(p.lo, p.hi, 0.5), mul(sub(p.hi, p.lo), 0.5), matrix(m.1.1));
            let c = add(m.1.0, rows(&r, c));
            let e: V3 = std::array::from_fn(|k| (0..3).map(|j| r[k][j].abs() * half[j]).sum());
            [sub(c, e), add(c, e)]
        }).collect();
        let (h, now) = (1.0 / RATE as f32, (r.step - 1) as f64 / RATE as f64);
        let around = Around { now, h, gravity: self.gravity, wind: (keys.wind)(now), gust: self.gust, pieces: &self.pieces, moved: &moved, near: &near };
        let jobs: Vec<_> = self.cloths.iter().zip(&mut r.cloths).map(|(c, s)| (c, s, (pose(c.object, now), pose(c.object, now + h as f64)))).collect();
        std::thread::scope(|t| for (c, s, p) in jobs { let a = &around; t.spawn(move || c.step(s, p, a)); });
        self.flow(r, keys);
    }

    /// Moves smoke and liquid, which need fewer steps than the bodies.
    fn flow(&self, r: &mut Run, keys: &Keys) {
        let each = RATE / fluid::RATE;
        if self.fluids.is_empty() || !r.step.is_multiple_of(each) { return }
        let now = (r.step - each) as f64 / RATE as f64;
        let poses = self.poses(r);
        let walls: Vec<Wall> = self.pieces.iter().enumerate().map(|(i, p)| { let b = &r.bodies[r.of[i]]; Wall { field: &p.field, lo: p.lo, hi: p.hi, pose: poses[i], x: b.x, v: b.v, w: b.w } }).collect();
        for (f, s) in self.fluids.iter().zip(&mut r.fluids) { f.step(s, now, self.gravity, (keys.wind)(now), &walls) }
        if r.step.is_multiple_of(2 * each) { 
            let new: Vec<Kept> = self.fluids.iter().zip(&r.fluids).map(|(f, s)| f.keep(s)).collect();
            r.bytes += new.iter().map(|k| match k { Kept::Smoke { v, .. } => v.len() * 2, Kept::Drops(v) => v.len() * 6 }).sum::<usize>();
            r.kept.push(new);
        }
    }

    /// Lift and drag of the liquid on free bodies, judged by 26 points just outside each piece.
    fn float(&self, r: &mut Run) {
        let h = 1.0 / RATE as f32;
        for (i, p) in self.pieces.iter().enumerate() {
            let b = &mut r.bodies[r.of[i]];
            if b.held { continue }
            for (f, s) in self.fluids.iter().zip(&r.fluids).filter(|f| f.0.liquid) {
                // Walls and bottom of the tank hold what is in it.
                let (m, [lo, hi]) = (matrix(b.q), f.tank());
                let c = add(b.x, rows(&m, sub(lerp(p.lo, p.hi, 0.5), b.com)));
                if (0..3).all(|a| c[a] > lo[a] && c[a] < hi[a]) {
                    for a in 0..3 {
                        let e: f32 = (0..3).map(|j| m[a][j].abs() * (p.hi[j] - p.lo[j]) / 2.0).sum();
                        let (low, high) = (lo[a] - c[a] + e, c[a] + e - hi[a]);
                        if low > 0.0 { b.v[a] = b.v[a].max(low * 10.0) } else if high > 0.0 && a != 1 { b.v[a] = b.v[a].min(-high * 10.0) }
                    }
                }
                let (mut wet, mut at, mut flow) = (0.0, [0.0; 3], [0.0; 3]);
                for k in (0..27).filter(|k| *k != 13) {
                    let d = unit([(k % 3) as f32 - 1.0, (k / 3 % 3) as f32 - 1.0, (k / 9) as f32 - 1.0]);
                    let half = mul(sub(p.hi, p.lo), 0.5);
                    let q = add(lerp(p.lo, p.hi, 0.5), std::array::from_fn(|a| d[a] * (half[a] + 1.8 * f.dx)));
                    let q = add(b.x, turn(b.q, sub(q, b.com)));
                    if let Some(v) = f.wet_at(s, q) { wet += 1.0; at = add(at, q); flow = add(flow, v) }
                }
                if wet == 0.0 { continue }
                let share = wet / 26.0;
                let arm = mul(sub(mul(at, 1.0 / wet), b.x), 0.5);
                let water = 1000.0 * p.volume * share;
                // Drag takes over the speed of the water within a time that grows with the size of the body.
                let there = add(b.v, cross(b.w, arm));
                let slow = (h * (2.0 + len(sub(there, mul(flow, 1.0 / wet))) / p.radius)).min(0.5);
                let j = add(mul(self.gravity, -water * h), mul(sub(mul(flow, 1.0 / wet), there), water * slow));
                // The water that moves along makes the body slower to move, for this force and for gravity alike.
                let fall = mul(self.gravity, h);
                b.v = add(b.v, sub(mul(add(mul(j, b.inv), fall), 1.0 / (1.0 + 0.5 * water * b.inv)), fall));
                let l = back(b.q, cross(arm, j));
                b.w = mul(add(b.w, rows(&m, rows(&b.inertia, mul(l, 0.6)))), 1.0 - 2.0 * share * h);
            }
        }
    }

    fn rigid(&self, r: &mut Run, pose: &dyn Fn(usize, f64) -> Pose) {
        let h = 1.0 / RATE as f32;
        let now = r.step as f64 / RATE as f64;
        r.step += 1;
        for g in 0..self.groups.len() {
            let gr = &self.groups[g];
            // Until it is let go, an object follows its keys.
            if r.bodies[g].held && r.bodies[g].pieces.len() == self.pieces.iter().filter(|p| p.group == g).count() {
                let (a, b) = (pose(gr.object, now), pose(gr.object, now + h as f64));
                let body = &mut r.bodies[g];
                (body.q, body.x) = (a.1, add(a.0, turn(a.1, body.com)));
                body.v = mul(sub(add(b.0, turn(b.1, body.com)), body.x), 1.0 / h);
                let d = mix((b.0, a.1), b, 1.0).1;
                let s = if (0..4).map(|i| a.1[i] * d[i]).sum::<f32>() < 0.0 { -1.0 } else { 1.0 };
                let (q, p) = (a.1, d.map(|v| v * s));
                // Twice the vector part of p times the inverse of q.
                let (u, w) = ([q[0], q[1], q[2]], [p[0], p[1], p[2]]);
                body.w = mul(add(sub(mul(w, q[3]), mul(u, p[3])), cross(u, w)), 2.0 / h);
                if !gr.fixed && now >= gr.start as f64 - 1e-9 {
                    body.held = false;
                    body.v = add(body.v, gr.velocity);
                    body.w = add(body.w, gr.spin);
                }
            }
            if gr.at.is_some_and(|t| t as f64 >= now && (t as f64) < now + h as f64) {
                let own: HashSet<usize> = (0..r.bodies.len()).filter(|b| self.pieces[r.bodies[*b].pieces[0]].group == g).collect();
                let mut own: Vec<usize> = own.into_iter().collect();
                own.sort_unstable();
                for b in own { let all = r.bodies[b].pieces.iter().copied().collect(); self.split(r, b, &all, gr.burst) }
            }
        }
        let mut touches = self.touches(r, h);
        for _ in 0..4 { if !self.breaks(r, &touches, h) { break } touches = self.touches(r, h) }
        for b in &mut r.bodies {
            let m = matrix(b.q);
            let half: [V3; 3] = std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| m[i][k] * b.inertia[k][j]).sum()));
            b.spin = if b.held { [[0.0; 3]; 3] } else { std::array::from_fn(|i| std::array::from_fn(|j| dot(half[i], m[j]))) };
            (b.dx, b.dr) = ([0.0; 3], [0.0; 3]);
        }
        let mut contacts: Vec<Contact> = touches.iter().map(|c| {
            let (a, b) = (r.of[c.a], r.of[c.b]);
            let (x, y) = (&r.bodies[a], &r.bodies[b]);
            let (ga, gb) = (&self.groups[self.pieces[c.a].group], &self.groups[self.pieces[c.b].group]);
            let (ra, rb) = (sub(c.p, x.x), sub(c.p, y.x));
            let t = unit(cross(if c.n[0].abs() > 0.7 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] }, c.n));
            let t = [t, cross(c.n, t)];
            let im = |b: &Body| if b.held { 0.0 } else { b.inv };
            let mass = [c.n, t[0], t[1]].map(|d| {
                let (u, v) = (cross(ra, d), cross(rb, d));
                1.0 / (im(x) + im(y) + dot(u, rows(&x.spin, u)) + dot(v, rows(&y.spin, v))).max(1e-30)
            });
            let speed = dot(sub(add(x.v, cross(x.w, ra)), add(y.v, cross(y.w, rb))), c.n);
            let push = r.old.binary_search_by_key(&c.key, |o| o.0).map_or([0.0; 3], |i| r.old[i].1);
            Contact { a, b, key: c.key, n: c.n, t, ra, rb, gap: c.d, mass, push, most: 0.0, speed, mu: (ga.friction * gb.friction).sqrt(), bounce: ga.bounce.max(gb.bounce), stiff: x.held || y.held }
        }).collect();
        let dt = h / SUB as f32;
        for _ in 0..SUB {
            for b in &mut r.bodies {
                if b.held { continue }
                let k = 1.0 / (1.0 + self.groups[self.pieces[b.pieces[0]].group].drag * dt);
                b.v = mul(add(b.v, mul(self.gravity, dt)), k);
                b.w = mul(b.w, k);
            }
            for c in &contacts { let j = add(mul(c.n, c.push[0]), add(mul(c.t[0], c.push[1]), mul(c.t[1], c.push[2]))); apply(&mut r.bodies, c, j) }
            for c in &mut contacts { solve(&mut r.bodies, c, dt, true) }
            for b in &mut r.bodies { b.dx = add(b.dx, mul(b.v, dt)); b.dr = add(b.dr, mul(b.w, dt)) }
            for c in &mut contacts { solve(&mut r.bodies, c, dt, false) }
        }
        let floor = len(self.gravity) * h * 4.0;
        for c in &mut contacts {
            if c.bounce == 0.0 || c.speed > -floor || c.most == 0.0 { continue }
            let v = dot(relative(&r.bodies, c), c.n) + c.bounce * c.speed;
            let new = (c.push[0] - c.mass[0] * v).max(0.0);
            let j = new - c.push[0];
            c.push[0] = new;
            apply(&mut r.bodies, c, mul(c.n, j));
        }
        for b in &mut r.bodies {
            b.x = add(b.x, b.dx);
            b.q = spin(b.q, b.dr);
            // Whatever a wrong mesh or absurd speed does, it must not spread as NaN.
            if !b.x.iter().chain(&b.q).chain(&b.v).chain(&b.w).all(|v| v.is_finite() && v.abs() < 1e7) { (b.x, b.q, b.v, b.w, b.held) = ([0.0, -1e6, 0.0], [0.0, 0.0, 0.0, 1.0], [0.0; 3], [0.0; 3], true) }
        }
        r.old = contacts.iter().map(|c| (c.key, c.push)).collect();
        r.old.sort_unstable_by_key(|o| o.0);
    }
}

/// Keeps up to four far apart contacts for each direction of push.
fn thin(mut all: Vec<Touch>, old: &[(u64, [f32; 3])], out: &mut Vec<Touch>) {
    for _ in 0..6 {
        if all.is_empty() { return }
        // A contact that was there before is worth a little more, which stops them from flickering.
        let kept = |c: &Touch| old.binary_search_by_key(&c.key, |o| o.0).is_ok();
        let first = all.iter().map(|c| c.d).fold(f32::MAX, f32::min);
        let lead = all.iter().position(|c| c.d == first).unwrap_or(0);
        let n = all[lead].n;
        let (mut same, rest): (Vec<Touch>, Vec<Touch>) = all.into_iter().partition(|c| dot(c.n, n) > 0.94);
        all = rest;
        let mut take = |score: &dyn Fn(&Touch) -> f32| -> Option<V3> {
            let (mut best, mut at) = (1e-12, None);
            for (i, c) in same.iter().enumerate() { let s = score(c) * if kept(c) { 1.1 } else { 1.0 }; if s > best { (best, at) = (s, Some(i)) } }
            let c = same.swap_remove(at?);
            let p = c.p;
            out.push(c);
            Some(p)
        };
        let Some(a) = take(&|c| 1.0 / (1.0 + (c.d - first).abs() * 1e3)) else { continue };
        let Some(b) = take(&|c| len(sub(c.p, a))) else { continue };
        let side = |p: V3| dot(cross(sub(b, a), sub(p, a)), n);
        let Some(c) = take(&|c| side(c.p).abs()) else { continue };
        let s = side(c).signum();
        take(&|c| -side(c.p) * s);
    }
}

fn relative(b: &[Body], c: &Contact) -> V3 { let (x, y) = (&b[c.a], &b[c.b]); sub(add(x.v, cross(x.w, c.ra)), add(y.v, cross(y.w, c.rb))) }

fn apply(b: &mut [Body], c: &Contact, j: V3) {
    for (i, r, s) in [(c.a, c.ra, 1.0), (c.b, c.rb, -1.0)] {
        let x = &mut b[i];
        if x.held { continue }
        let j = mul(j, s);
        x.v = add(x.v, mul(j, x.inv));
        x.w = add(x.w, rows(&x.spin, cross(r, j)));
    }
}

/// One pass over one contact. With `soft`, overlap is pushed out like a stiff, damped spring.
fn solve(b: &mut [Body], c: &mut Contact, dt: f32, soft: bool) {
    let (x, y) = (&b[c.a], &b[c.b]);
    let gap = c.gap + dot(sub(add(x.dx, cross(x.dr, c.ra)), add(y.dx, cross(y.dr, c.rb))), c.n);
    let (mut bias, mut scale, mut ease) = (0.0, 1.0, 0.0);
    if gap > 0.0 { bias = gap / dt } else if soft {
        let w = std::f32::consts::TAU * if c.stiff { 2.0 } else { 1.0 } * (0.125 / dt).min(60.0);
        let a1 = 20.0 + dt * w;
        let a2 = dt * w * a1;
        ease = 1.0 / (1.0 + a2);
        scale = a2 * ease;
        bias = (gap * w / a1).max(-3.0);
    }
    let v = dot(relative(b, c), c.n);
    let new = (c.push[0] - c.mass[0] * scale * (v + bias) - ease * c.push[0]).max(0.0);
    let j = new - c.push[0];
    c.push[0] = new;
    c.most = c.most.max(new);
    apply(b, c, mul(c.n, j));
    let v = relative(b, c);
    let mut t = [c.push[1] - c.mass[1] * dot(v, c.t[0]), c.push[2] - c.mass[2] * dot(v, c.t[1])];
    let (l, max) = (t[0].hypot(t[1]), c.mu * c.push[0]);
    if l > max { t = t.map(|t| t * max / l) }
    let j = add(mul(c.t[0], t[0] - c.push[1]), mul(c.t[1], t[1] - c.push[2]));
    [c.push[1], c.push[2]] = t;
    apply(b, c, j);
}
