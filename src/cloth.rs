//! Cloth: points held together by threads, moved in many small steps (XPBD). It bends around the rigid bodies,
//! which don't feel it.
#![allow(clippy::needless_range_loop)] // Points are numbers here.
use crate::mesh::{Mesh, Tri, V3, add, cross, dot, len, mul, sub, unit};
use crate::sim::{Piece, Pose, matrix, mix};
use crate::trace::rows;
use std::collections::HashMap;

/// Steps for each step of the rigid bodies.
const SUB: usize = 8;
pub const MAX_POINTS: usize = 40_000;

/// kg/m2; N/m along the threads, across and in shear; N m in bending; friction. The first four are measured,
/// taken from Physika's table with its sources (physika_fabrics.py, MIT). Rubber is reckoned there, not measured.
pub const FABRICS: [(&str, [f32; 6]); 5] = [
    ("cotton", [0.081, 3726.0, 1557.0, 31.538, 3.825e-6, 0.45]),
    ("denim", [0.3536, 5810.0, 5810.0, 197.2, 26.77e-6, 0.207]),
    ("jersey", [0.1255, 2363.0, 2363.0, 26.4, 0.6472e-6, 0.205]),
    ("silk", [0.088, 2582.0, 1762.0, 13.717, 2.3e-6, 0.22]),
    ("rubber", [1.1, 2000.0, 2000.0, 667.0, 222e-6, 0.8]),
];

pub struct Cloth {
    pub object: usize, tris: Vec<[u32; 3]>, uv: Vec<[[f32; 2]; 3]>, pub rest: Vec<V3>, inv: Vec<f32>, pinned: Vec<bool>,
    /// Two points, their distance and how much the thread gives.
    links: Vec<([u32; 2], f32, f32)>,
    bends: Vec<([u32; 4], [f32; 4], f32, f32)>,
    /// Second at which the pins let go.
    pub release: f32, pub friction: f32, pub pressure: f32, volume: f32,
    /// Distance kept from bodies, and between points of the cloth itself.
    skin: f32, own: f32,
}

#[derive(Clone)]
pub struct State { pub x: Vec<V3>, v: Vec<V3> }

/// What a step needs to know about the world around it.
pub struct Around<'a> { pub now: f64, pub h: f32, pub gravity: V3, pub wind: V3, pub gust: f32, pub pieces: &'a [Piece], pub moved: &'a [(Pose, Pose)], pub near: &'a [[V3; 2]] }

/// A sheet of `n` by `m` cells in the plane of x and z.
pub fn sheet(size: V3, cells: usize) -> Mesh {
    let long = size[0].max(size[2]);
    let n = [size[0], size[2]].map(|s| (s / long * cells as f32).round().max(1.0) as usize);
    let mut out = vec![];
    for y in 0..n[1] { for x in 0..n[0] {
        let c = |i: usize, j: usize| { let u = [(x + i) as f32 / n[0] as f32, (y + j) as f32 / n[1] as f32]; ([(u[0] - 0.5) * size[0], 0.0, (0.5 - u[1]) * size[2]], u) };
        let q = [c(0, 0), c(1, 0), c(1, 1), c(0, 1)];
        // Diagonals alternate, so the sheet has no favorite direction to fold.
        for t in if (x + y) % 2 == 0 { [[0, 1, 2], [0, 2, 3]] } else { [[0, 1, 3], [1, 2, 3]] } { out.push(Tri { p: t.map(|i| q[i].0), n: [[0.0, 1.0, 0.0]; 3], uv: t.map(|i| q[i].1) }) }
    } }
    out
}

/// Halves every edge longer than `size` until none is left. Both sides of an edge decide alike, so no gaps open.
pub fn finer(m: &[Tri], size: f32) -> Mesh {
    let (mut todo, mut out) = (m.to_vec(), vec![]);
    while let Some(t) = todo.pop() {
        let l: [f32; 3] = std::array::from_fn(|i| len(sub(t.p[i], t.p[(i + 1) % 3])));
        let cut = l.map(|l| l > size);
        if out.len() + todo.len() > MAX_POINTS * 2 || cut == [false; 3] { out.push(t); continue }
        let own = |i: usize| (t.p[i], t.n[i], t.uv[i]);
        let half = |i: usize| { let j = (i + 1) % 3; (mul(add(t.p[i], t.p[j]), 0.5), unit(add(t.n[i], t.n[j])), std::array::from_fn(|k| (t.uv[i][k] + t.uv[j][k]) / 2.0)) };
        let mut put = |q: [(V3, V3, [f32; 2]); 3]| todo.push(Tri { p: q.map(|q| q.0), n: q.map(|q| q.1), uv: q.map(|q| q.2) });
        match cut.iter().filter(|c| **c).count() {
            3 => { for i in 0..3 { put([own(i), half(i), half((i + 2) % 3)]) } put([half(0), half(1), half(2)]) }
            1 => { let i = cut.iter().position(|c| *c).unwrap_or(0); let far = own((i + 2) % 3); put([own(i), half(i), far]); put([half(i), own((i + 1) % 3), far]) }
            // The edge that stays whole runs from `i` to the next corner.
            _ => { let i = cut.iter().position(|c| !*c).unwrap_or(0); let (j, k) = ((i + 1) % 3, (i + 2) % 3); put([own(i), own(j), half(j)]); put([own(i), half(j), half(k)]); put([half(j), own(k), half(k)]) }
        }
    }
    out
}

impl Cloth {
    /// `pins` says which points are held. The mesh is in the frame of its object, already scaled.
    pub fn new(m: &[Tri], object: usize, fabric: &[f32; 6], flat: bool, pins: impl Fn(V3) -> bool) -> Cloth {
        let mut at: HashMap<[i64; 3], u32> = HashMap::new();
        let mut rest = vec![];
        let (mut tris, mut uv) = (vec![], vec![]);
        for t in m {
            let c = t.p.map(|p| *at.entry(p.map(|v| (v as f64 * 1e5).round() as i64)).or_insert_with(|| { rest.push(p); rest.len() as u32 - 1 }));
            if c[0] != c[1] && c[1] != c[2] && c[2] != c[0] { tris.push(c); uv.push(t.uv) }
        }
        let p = |i: u32| rest[i as usize];
        let area = |t: &[u32; 3]| len(cross(sub(p(t[1]), p(t[0])), sub(p(t[2]), p(t[0])))) / 2.0;
        let mut mass = vec![0f32; rest.len()];
        let mut edges: HashMap<[u32; 2], usize> = HashMap::new();
        let mut list: Vec<([u32; 2], Vec<(u32, f32)>)> = vec![];
        for t in &tris {
            for k in 0..3 {
                mass[t[k] as usize] += area(t) * fabric[0] / 3.0;
                let (a, b) = (t[k].min(t[(k + 1) % 3]), t[k].max(t[(k + 1) % 3]));
                let i = *edges.entry([a, b]).or_insert_with(|| { list.push(([a, b], vec![])); list.len() - 1 });
                list[i].1.push((t[(k + 2) % 3], area(t)));
            }
        }
        let (mut links, mut bends, mut long) = (vec![], vec![], vec![]);
        for ([a, b], sides) in &list {
            let d = sub(p(*b), p(*a));
            let l = len(d);
            long.push(l);
            let along = d[0].abs() > l * 0.9;
            let slant = flat && !along && d[2].abs() <= l * 0.9;
            links.push(([*a, *b], l, 1.0 / if slant { fabric[3] } else if !flat { (fabric[1] + fabric[2]) / 2.0 } else if along { fabric[1] } else { fabric[2] }));
            let [(c, u), (e, v)] = sides[..] else { continue };
            if slant { links.push(([c, e], len(sub(p(c), p(e))), 1.0 / fabric[3])) }
            // Bending after Bergou et al., "A quadratic bending model for inextensible surfaces" (2006).
            let cot = |o: u32, s: u32, t: u32| { let (x, y) = (sub(p(s), p(o)), sub(p(t), p(o))); dot(x, y) / len(cross(x, y)).max(1e-12) };
            let (c1, c2, c3, c4) = (cot(*a, *b, c), cot(*a, *b, e), cot(*b, *a, c), cot(*b, *a, e));
            let k = [c3 + c4, c1 + c2, -c1 - c3, -c2 - c4];
            let ix = [*a, *b, c, e];
            bends.push((ix, k, len((0..4).fold([0.0; 3], |s, i| add(s, mul(p(ix[i]), k[i])))), (u + v) / (3.0 * fabric[4])));
        }
        let volume = tris.iter().map(|t| dot(p(t[0]), cross(p(t[1]), p(t[2]))) / 6.0).sum();
        long.sort_by(f32::total_cmp);
        let short = long.get(long.len() / 2).copied().unwrap_or(1.0);
        let pinned: Vec<bool> = rest.iter().map(|p| pins(*p)).collect();
        Cloth { object, inv: mass.iter().map(|m| 1.0 / m.max(1e-12)).collect(), pinned, tris, uv, links, bends, release: f32::MAX, friction: fabric[5], pressure: 0.0, volume, skin: short * 0.12, own: short * 0.75, rest }
    }

    pub fn start(&self, pose: Pose) -> State {
        let m = matrix(pose.1);
        State { x: self.rest.iter().map(|p| add(pose.0, rows(&m, *p))).collect(), v: vec![[0.0; 3]; self.rest.len()] }
    }

    /// `pose` is where the object's keys are before and after the step; pinned points go along.
    pub fn step(&self, s: &mut State, pose: (Pose, Pose), w: &Around) {
        let n = s.x.len();
        let dt = w.h / SUB as f32;
        let held = |i: usize| self.pinned[i] && w.now < self.release as f64;
        // Wind presses on every triangle that faces it; without wind this is the drag of still air.
        let mut force = vec![[0f32; 3]; n];
        for t in &self.tris {
            let [a, b, c] = t.map(|i| i as usize);
            let area = mul(cross(sub(s.x[b], s.x[a]), sub(s.x[c], s.x[a])), 0.5);
            let mid = mul(add(s.x[a], add(s.x[b], s.x[c])), 1.0 / 3.0);
            let blow = if w.gust > 0.0 {
                // Gusts travel with the wind.
                let q = sub(mid, mul(w.wind, w.now as f32));
                mul(w.wind, (1.0 + w.gust * 2.0 * crate::fx::fbm(mul(q, 0.8), 11, 3)).max(0.0))
            } else { w.wind };
            let v = sub(blow, mul(add(s.v[a], add(s.v[b], s.v[c])), 1.0 / 3.0));
            let l = len(area);
            if l < 1e-12 { continue }
            let head = dot(v, area) / l;
            let f = mul(area, (0.6 * head * head.abs()).clamp(-5000.0, 5000.0));
            for i in [a, b, c] { force[i] = add(force[i], mul(f, 1.0 / 3.0)) }
        }
        // Pairs of points, and of points with bodies, that may meet in this step.
        let fast = s.v.iter().map(|v| len(*v)).fold(0.0, f32::max).min(self.own * 0.5 / dt);
        let reach = self.skin + (fast + len(w.gravity) * w.h) * w.h * 1.5;
        let mats: Vec<[[V3; 3]; 2]> = w.moved.iter().map(|m| [matrix(m.0.1), matrix(m.1.1)]).collect();
        let [lo, hi] = s.x.iter().fold([[f32::MAX; 3], [f32::MIN; 3]], |b, p| [std::array::from_fn(|i| b[0][i].min(p[i])), std::array::from_fn(|i| b[1][i].max(p[i]))]);
        let mut hits: Vec<(usize, [u32; 3])> = vec![];
        for (k, b) in w.near.iter().enumerate() {
            if (0..3).any(|i| b[0][i] > hi[i] + reach || b[1][i] < lo[i] - reach) { continue }
            let near = |q: V3| (0..3).all(|i| q[i] > b[0][i] - reach && q[i] < b[1][i] + reach);
            let (pose, m) = (&w.moved[k].1, &mats[k][1]);
            let close = |q: V3| near(q) && { let d = sub(q, pose.0); w.pieces[k].field.at(std::array::from_fn(|i| m[0][i] * d[0] + m[1][i] * d[1] + m[2][i] * d[2])).0 < reach };
            for i in 0..n { if close(s.x[i]) { hits.push((k, [i as u32; 3])) } }
            // The middles of the triangles keep corners and edges from poking through.
            for t in &self.tris { if close(mul(t.iter().fold([0.0; 3], |c, i| add(c, s.x[*i as usize])), 1.0 / 3.0)) { hits.push((k, *t)) } }
        }
        let own = self.pairs(s, self.own * 1.5);
        let mut old = s.x.clone();
        for sub_step in 0..SUB {
            let k = (sub_step + 1) as f32 / SUB as f32;
            let goal = held_pose(pose, k);
            old.copy_from_slice(&s.x);
            for i in 0..n {
                if held(i) { s.x[i] = add(goal.0, rows(&goal.1, self.rest[i])); continue }
                s.v[i] = add(s.v[i], mul(add(w.gravity, mul(force[i], self.inv[i])), dt));
                let l = len(s.v[i]);
                // Faster than this, points would jump through each other.
                let most = self.own * 0.5 / dt;
                if l > most { s.v[i] = mul(s.v[i], most / l) }
                s.x[i] = add(s.x[i], mul(s.v[i], dt));
            }
            let inv = |i: usize| if held(i) { 0.0 } else { self.inv[i] };
            for ([a, b], l, give) in &self.links {
                let (a, b) = (*a as usize, *b as usize);
                let (wa, wb) = (inv(a), inv(b));
                if wa + wb == 0.0 { continue }
                let d = sub(s.x[b], s.x[a]);
                let now = len(d).max(1e-9);
                let k = mul(d, (now - l) / now / (wa + wb + give / (dt * dt)));
                s.x[a] = add(s.x[a], mul(k, wa));
                s.x[b] = sub(s.x[b], mul(k, wb));
            }
            for (ix, k, rest, give) in &self.bends {
                let g = (0..4).fold([0.0; 3], |g, i| add(g, mul(s.x[ix[i] as usize], k[i])));
                let l = len(g);
                if l < 1e-9 { continue }
                let w: f32 = (0..4).map(|i| k[i] * k[i] * inv(ix[i] as usize)).sum();
                if w == 0.0 { continue }
                let step = mul(g, -(l - rest) / l / (w + give / (dt * dt)));
                for i in 0..4 { let j = ix[i] as usize; s.x[j] = add(s.x[j], mul(step, k[i] * inv(j))) }
            }
            if self.pressure > 0.0 {
                // Air of 1 bar and `pressure` more, shut in at the start: one spring on the whole volume.
                let mut g = vec![[0f32; 3]; n];
                let mut v = 0.0;
                for t in &self.tris {
                    let [a, b, c] = t.map(|i| s.x[i as usize]);
                    let (x, y, z) = (cross(b, c), cross(c, a), cross(a, b));
                    v += dot(a, x) / 6.0;
                    for (i, d) in t.iter().zip([x, y, z]) { g[*i as usize] = add(g[*i as usize], mul(d, 1.0 / 6.0)) }
                }
                let w: f32 = g.iter().enumerate().map(|(i, g)| dot(*g, *g) * inv(i)).sum();
                let l = (self.volume * (1.0 + self.pressure / 101325.0) - v) / (w + self.volume / 101325.0 / (dt * dt));
                for i in 0..n { s.x[i] = add(s.x[i], mul(g[i], l * inv(i))) }
            }
            for (a, b) in &own {
                let (a, b) = (*a as usize, *b as usize);
                let (wa, wb) = (inv(a), inv(b));
                let d = sub(s.x[b], s.x[a]);
                let now = len(d);
                if now >= self.own || wa + wb == 0.0 { continue }
                let k = mul(unit(d), (self.own - now) / (wa + wb));
                s.x[a] = sub(s.x[a], mul(k, wa));
                s.x[b] = add(s.x[b], mul(k, wb));
                // Layers rub: take away part of the difference in their paths.
                let rub = mul(sub(sub(s.x[a], old[a]), sub(s.x[b], old[b])), 0.5 * self.friction.min(1.0) / (wa + wb));
                s.x[a] = sub(s.x[a], mul(rub, wa));
                s.x[b] = add(s.x[b], mul(rub, wb));
            }
            for (piece, ix) in &hits {
                let (from, to) = w.moved[*piece];
                let m = &mats[*piece];
                let at: V3 = std::array::from_fn(|i| from.0[i] + (to.0[i] - from.0[i]) * k);
                let r: [V3; 3] = std::array::from_fn(|i| std::array::from_fn(|j| m[0][i][j] + (m[1][i][j] - m[0][i][j]) * k));
                let one = ix[0] == ix[1];
                let mean = |x: &[V3]| if one { x[ix[0] as usize] } else { mul(ix.iter().fold([0.0; 3], |c, i| add(c, x[*i as usize])), 1.0 / 3.0) };
                let q = mean(&s.x);
                let d = sub(q, at);
                let l: V3 = std::array::from_fn(|i| r[0][i] * d[0] + r[1][i] * d[1] + r[2][i] * d[2]);
                let (gap, n) = w.pieces[*piece].field.at(l);
                let deep = self.skin - gap;
                if deep <= 0.0 { continue }
                let n = rows(&r, n);
                // Friction holds a point back against the surface, which may move itself.
                let kb = 1.0 / SUB as f32;
                let was: V3 = std::array::from_fn(|i| at[i] - (to.0[i] - from.0[i]) * kb + (0..3).map(|j| (r[i][j] - (m[1][i][j] - m[0][i][j]) * kb) * l[j]).sum::<f32>());
                let slip = sub(sub(q, mean(&old)), sub(q, was));
                let flat = sub(slip, mul(n, dot(slip, n)));
                let f = len(flat);
                let hold = if f > 1e-9 { ((self.friction * w.pieces[*piece].friction).sqrt() * deep / f).min(1.0) } else { 0.0 };
                let push = sub(mul(n, deep), mul(flat, hold));
                for i in if one { &ix[..1] } else { &ix[..] } { let i = *i as usize; if !held(i) { s.x[i] = add(s.x[i], push) } }
            }
            for i in 0..n {
                s.v[i] = mul(sub(s.x[i], old[i]), 1.0 / dt);
                if !s.x[i].iter().all(|v| v.is_finite() && v.abs() < 1e7) { (s.x[i], s.v[i]) = (old[i], [0.0; 3]) }
            }
        }
    }

    /// Points closer than `reach` that are not neighbors in the cloth.
    fn pairs(&self, s: &State, reach: f32) -> Vec<(u32, u32)> {
        let key = |p: V3| p.map(|v| (v / reach).floor() as i32);
        let hash = |k: [i32; 3]| (k[0].wrapping_mul(73856093) ^ k[1].wrapping_mul(19349663) ^ k[2].wrapping_mul(83492791)) as u32 as usize % (s.x.len() * 2);
        let mut start = vec![0u32; s.x.len() * 2 + 1];
        for p in &s.x { start[hash(key(*p)) + 1] += 1 }
        for i in 1..start.len() { start[i] += start[i - 1] }
        let (mut fill, mut list) = (start.clone(), vec![0u32; s.x.len()]);
        for (i, p) in s.x.iter().enumerate() { let h = hash(key(*p)); list[fill[h] as usize] = i as u32; fill[h] += 1 }
        let mut out = vec![];
        for (i, p) in s.x.iter().enumerate() {
            let k = key(*p);
            let mut cells: [usize; 27] = std::array::from_fn(|c| { let c = c as i32; hash([k[0] + c % 3 - 1, k[1] + c / 3 % 3 - 1, k[2] + c / 9 - 1]) });
            cells.sort_unstable();
            for (c, h) in cells.iter().enumerate() {
                if c > 0 && cells[c - 1] == *h { continue }
                for j in &list[start[*h] as usize..start[*h + 1] as usize] {
                    let near = |x: &[V3], l: f32| { let d = sub(x[*j as usize], x[i]); dot(d, d) < l * l };
                    // Neighbors are held apart by their threads.
                    if *j as usize <= i || !near(&s.x, reach) || near(&self.rest, reach) { continue }
                    out.push((i as u32, *j));
                }
            }
        }
        out
    }

    /// The cloth as a mesh with smooth normals.
    pub fn mesh(&self, x: &[V3]) -> Mesh {
        let mut n = vec![[0f32; 3]; x.len()];
        for t in &self.tris {
            let [a, b, c] = t.map(|i| x[i as usize]);
            let f = cross(sub(b, a), sub(c, a));
            for i in t { n[*i as usize] = add(n[*i as usize], f) }
        }
        self.tris.iter().zip(&self.uv).map(|(t, uv)| Tri { p: t.map(|i| x[i as usize]), n: t.map(|i| unit(n[i as usize])), uv: *uv }).collect()
    }
}

fn held_pose(p: (Pose, Pose), k: f32) -> (V3, [V3; 3]) { let p = mix(p.0, p.1, k); (p.0, matrix(p.1)) }
