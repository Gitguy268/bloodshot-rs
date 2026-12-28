//! Triangle meshes: builders, file import and GLB export. Right-handed, y up.
use crate::draw::{Mat, Outline, P2};
use crate::film::{Props, Reader, read_limited};
use serde_json::{Value, json};
use std::collections::HashMap;

pub type V3 = [f32; 3];
pub fn add(a: V3, b: V3) -> V3 { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
pub fn sub(a: V3, b: V3) -> V3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
pub fn mul(a: V3, s: f32) -> V3 { [a[0] * s, a[1] * s, a[2] * s] }
pub fn dot(a: V3, b: V3) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
pub fn cross(a: V3, b: V3) -> V3 { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
pub fn len(a: V3) -> f32 { dot(a, a).sqrt() }
pub fn unit(a: V3) -> V3 { let l = len(a); if l > 1e-20 { mul(a, 1.0 / l) } else { [0.0, 1.0, 0.0] } }
pub fn lerp(a: V3, b: V3, t: f32) -> V3 { add(a, mul(sub(b, a), t)) }

/// The GPU reads these as they are, so the layout is fixed.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Tri { pub p: [V3; 3], pub n: [V3; 3], pub uv: [[f32; 2]; 3] }

pub type Mesh = Vec<Tri>;
pub const MAX_TRIS: usize = 5_000_000;

fn tri(p: [V3; 3], uv: [[f32; 2]; 3]) -> Tri { Tri { p, n: [[0.0; 3]; 3], uv } }

/// Corner normals, averaged over neighbors that meet at less than `crease` degrees.
pub fn smooth(m: &mut Mesh, crease: f32) {
    let key = |p: V3| p.map(|v| (v as f64 * 1e5).round() as i64);
    let face: Vec<V3> = m.iter().map(|t| cross(sub(t.p[1], t.p[0]), sub(t.p[2], t.p[0]))).collect();
    let mut at: HashMap<[i64; 3], Vec<u32>> = HashMap::with_capacity(m.len());
    for (i, t) in m.iter().enumerate() { for p in t.p { at.entry(key(p)).or_default().push(i as u32) } }
    let limit = crease.to_radians().cos() - 1e-4;
    for (i, t) in m.iter_mut().enumerate() {
        let own = unit(face[i]);
        for k in 0..3 {
            let mut n = [0.0; 3];
            for j in &at[&key(t.p[k])] {
                let f = face[*j as usize];
                if dot(own, unit(f)) >= limit { n = add(n, f) }
            }
            t.n[k] = unit(n);
        }
    }
}

/// Joins a grid of points into triangles, leaving out the ones without area.
pub fn grid(w: usize, h: usize, at: impl Fn(usize, usize) -> V3) -> Mesh {
    let mut out = vec![];
    for y in 0..h { for x in 0..w {
        let c = |i: usize, j: usize| (at(x + i, y + j), [(x + i) as f32 / w as f32, (y + j) as f32 / h as f32]);
        let q = [c(0, 0), c(1, 0), c(1, 1), c(0, 1)];
        for [a, b, d] in [[0, 1, 2], [0, 2, 3]] {
            let t = tri([q[a].0, q[b].0, q[d].0], [q[a].1, q[b].1, q[d].1]);
            if len(cross(sub(t.p[1], t.p[0]), sub(t.p[2], t.p[0]))) > 1e-14 { out.push(t) }
        }
    } }
    out
}

fn lathe(points: &[[f32; 2]], segments: usize) -> Mesh {
    grid(segments, points.len() - 1, |x, y| {
        let a = (x % segments) as f32 / segments as f32 * std::f32::consts::TAU;
        let [r, h] = points[y];
        [r * a.sin(), h, r * a.cos()]
    })
}

/// Quarter circle from a radius `r - b` at `h` to `r` at `h - b`, or its mirror.
fn corner(out: &mut Vec<[f32; 2]>, r: f32, h: f32, b: f32, up: bool) {
    for i in 0..=6 {
        let a = i as f32 / 6.0 * std::f32::consts::FRAC_PI_2;
        let (s, c) = if up { (a.cos(), a.sin()) } else { (a.sin(), a.cos()) };
        out.push([r - b + b * s, if up { h - b + b * c } else { h + b - b * c }]);
    }
}

fn rounded_box(size: V3, b: f32) -> Mesh {
    let half = mul(size, 0.5);
    let b = b.min(half[0]).min(half[1]).min(half[2]);
    let steps = if b > 0.0 { 5 } else { 0 };
    let line = |h: f32| -> Vec<f32> {
        let mut v: Vec<f32> = (0..steps).map(|i| -h + b * (1.0 - ((1.0 - i as f32 / steps as f32) * std::f32::consts::FRAC_PI_4).tan())).collect();
        v.push(-h + b);
        let back: Vec<f32> = v.iter().rev().map(|x| -x).collect();
        v.extend(back);
        v
    };
    let mut out = vec![];
    for axis in 0..3 { for side in [-1.0f32, 1.0] {
        let (u, w) = ((axis + 1) % 3, (axis + 2) % 3);
        let (lu, lw) = (line(half[u]), line(half[w]));
        let n = lu.len() - 1;
        out.extend(grid(n, lw.len() - 1, |x, y| {
            let mut q = [0.0; 3];
            q[axis] = side * half[axis];
            // Mirror one side so both faces wind outward.
            q[u] = lu[if side > 0.0 { x } else { n - x }];
            q[w] = lw[y];
            let inner: V3 = std::array::from_fn(|i| q[i].clamp(-half[i] + b, half[i] - b));
            if b > 0.0 { add(inner, mul(unit(sub(q, inner)), b)) } else { q }
        }));
    } }
    out
}

/// A round tube along points, with a frame that does not twist.
fn sweep(p: &[V3], r0: f32, r1: f32, segments: usize, closed: bool) -> Mesh {
    let n = p.len();
    // Catmull-Rom between the given points.
    let get = |i: i64| if closed { p[i.rem_euclid(n as i64) as usize] } else { p[i.clamp(0, n as i64 - 1) as usize] };
    let spans = if closed { n } else { n - 1 };
    let steps = if n == 2 { 1 } else { 12 };
    let mut c: Vec<V3> = vec![];
    for i in 0..spans as i64 { for s in 0..steps {
        let t = s as f32 / steps as f32;
        let q = [-1, 0, 1, 2].map(|o| get(i + o));
        c.push(std::array::from_fn(|k| q[1][k] + 0.5 * t * (q[2][k] - q[0][k] + t * (2.0 * q[0][k] - 5.0 * q[1][k] + 4.0 * q[2][k] - q[3][k] + t * (3.0 * (q[1][k] - q[2][k]) + q[3][k] - q[0][k])))));
    } }
    c.push(if closed { c[0] } else { p[n - 1] });
    let m = c.len();
    let way = |i: usize| unit(if closed && (i == 0 || i == m - 1) { sub(c[1], c[m - 2]) } else { sub(c[(i + 1).min(m - 1)], c[i.saturating_sub(1)]) });
    let first = way(0);
    let mut u = unit(cross(first, if first[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] }));
    let start = u;
    let mut frames = vec![];
    for (i, at) in c.iter().enumerate().take(m) {
        let w = way(i);
        u = unit(sub(u, mul(w, dot(u, w))));
        frames.push((*at, u, cross(w, u)));
    }
    // A closed loop spreads the leftover twist over its whole length.
    let (_, e, ev) = frames[m - 1];
    let twist = if closed { -dot(start, ev).atan2(dot(start, e)) } else { 0.0 };
    let ring = |x: usize, y: usize| {
        let (o, u, v) = frames[y];
        let k = y as f32 / (m - 1) as f32;
        let a = (x % segments) as f32 / segments as f32 * std::f32::consts::TAU - twist * k;
        add(o, mul(add(mul(u, a.cos()), mul(v, a.sin())), r0 + (r1 - r0) * k))
    };
    let mut out = grid(segments, m - 1, ring);
    if !closed {
        for x in 0..segments {
            out.push(tri([c[0], ring(x + 1, 0), ring(x, 0)], [[0.5; 2]; 3]));
            out.push(tri([c[m - 1], ring(x, m - 1), ring(x + 1, m - 1)], [[0.5; 2]; 3]));
        }
    }
    out.retain(|t| len(cross(sub(t.p[1], t.p[0]), sub(t.p[2], t.p[0]))) > 1e-14);
    out
}

fn area(p: &[P2]) -> f64 { (0..p.len()).map(|i| { let (a, b) = (p[i], p[(i + 1) % p.len()]); a[0] * b[1] - b[0] * a[1] }).sum::<f64>() / 2.0 }
fn turn(a: P2, b: P2, c: P2) -> f64 { (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) }
fn inside(q: P2, p: &[P2]) -> bool {
    (0..p.len()).filter(|i| { let (a, b) = (p[*i], p[(i + 1) % p.len()]); (a[1] > q[1]) != (b[1] > q[1]) && q[0] < (b[0] - a[0]) * (q[1] - a[1]) / (b[1] - a[1]) + a[0] }).count() % 2 == 1
}

/// Ear clipping of a counter-clockwise outline whose holes run clockwise. Returns points and triangles, also the ones without area:
/// they keep the edges matched for the next cut.
fn triangulate(outer: &[P2], holes: &[&Vec<P2>]) -> (Vec<P2>, Vec<[usize; 3]>) {
    let mut p = outer.to_vec();
    let mut holes: Vec<&Vec<P2>> = holes.to_vec();
    let right = |h: &[P2]| h.iter().map(|q| q[0]).fold(f64::MIN, f64::max);
    holes.sort_by(|a, b| right(b).total_cmp(&right(a)));
    for h in holes {
        // Bridge from the hole's rightmost point to the nearest outline point it can see.
        let i = (0..h.len()).max_by(|a, b| h[*a][0].total_cmp(&h[*b][0])).unwrap_or(0);
        let q = h[i];
        let far = |a: P2| (a[0] - q[0]).powi(2) + (a[1] - q[1]).powi(2);
        let mut order: Vec<usize> = (0..p.len()).filter(|j| p[*j][0] >= q[0]).collect();
        order.sort_by(|a, b| far(p[*a]).total_cmp(&far(p[*b])));
        let clear = |j: usize| (0..p.len()).all(|k| {
            let (a, b) = (p[k], p[(k + 1) % p.len()]);
            a == p[j] || b == p[j] || turn(q, p[j], a) * turn(q, p[j], b) >= 0.0 || turn(a, b, q) * turn(a, b, p[j]) >= 0.0
        }) && { let (a, b, c) = (p[(j + p.len() - 1) % p.len()], p[j], p[(j + 1) % p.len()]); if turn(a, b, c) >= 0.0 { turn(a, b, q) >= 0.0 && turn(b, c, q) >= 0.0 } else { turn(a, b, q) >= 0.0 || turn(b, c, q) >= 0.0 } };
        let Some(j) = order.iter().copied().find(|j| clear(*j)).or(order.first().copied()) else { continue };
        let mut add: Vec<P2> = (0..=h.len()).map(|k| h[(i + k) % h.len()]).collect();
        add.push(p[j]);
        p.splice(j + 1..j + 1, add);
    }
    let mut ring: Vec<usize> = (0..p.len()).collect();
    let mut out = vec![];
    let mut stuck = 0;
    let mut i = 0;
    while ring.len() > 3 {
        let n = ring.len();
        i %= n;
        let (a, b, c) = (ring[(i + n - 1) % n], ring[i], ring[(i + 1) % n]);
        let t = turn(p[a], p[b], p[c]);
        let ear = t > 0.0 && ring.iter().all(|k| {
            let q = p[*k];
            q == p[a] || q == p[b] || q == p[c] || !(turn(p[a], p[b], q) >= 0.0 && turn(p[b], p[c], q) >= 0.0 && turn(p[c], p[a], q) >= 0.0)
        });
        // After a full round without an ear, take the corner anyway: rounding made a sliver.
        if ear || t == 0.0 || stuck > n {
            out.push([a, b, c]);
            ring.remove(i);
            stuck = 0;
        } else { i += 1; stuck += 1 }
    }
    if ring.len() == 3 { out.push([ring[0], ring[1], ring[2]]) }
    (p, out)
}

/// Cleans outlines, turns solid ones left and holes right, and counts how many others each lies in.
fn nest(lines: Vec<Vec<P2>>) -> (Vec<Vec<P2>>, Vec<usize>) {
    let mut loops: Vec<Vec<P2>> = lines.into_iter().map(|mut l| {
        l.dedup_by(|a, b| (a[0] - b[0]).hypot(a[1] - b[1]) < 1e-9);
        while l.len() > 1 && { let (a, b) = (l[0], l[l.len() - 1]); (a[0] - b[0]).hypot(a[1] - b[1]) < 1e-9 } { l.pop(); }
        l
    }).filter(|l| l.len() > 2 && area(l).abs() > 1e-12).collect();
    let level: Vec<usize> = (0..loops.len()).map(|i| (0..loops.len()).filter(|j| *j != i && inside(loops[i][0], &loops[*j])).count()).collect();
    for (l, n) in loops.iter_mut().zip(&level) { if (area(l) > 0.0) == (n % 2 == 1) { l.reverse() } }
    (loops, level)
}

/// Triangles for every solid outline without its holes. `caps` are the outlines to fill, one for each loop.
fn fill(loops: &[Vec<P2>], level: &[usize], caps: &[Vec<P2>]) -> Vec<(Vec<P2>, Vec<[usize; 3]>)> {
    (0..loops.len()).filter(|i| level[*i].is_multiple_of(2)).map(|i| {
        let holes: Vec<&Vec<P2>> = (0..loops.len()).filter(|j| level[*j] == level[i] + 1 && inside(loops[*j][0], &loops[i])).map(|j| &caps[j]).collect();
        triangulate(&caps[i], &holes)
    }).collect()
}

/// Keeps the part of a closed mesh where `n . p <= d`. `skin` is the old surface, `cut` the faces made by cutting.
fn clip(skin: &mut Mesh, cut: &mut Mesh, n: V3, d: f32) {
    let bits = |p: V3| p.map(|v| (v + 0.0).to_bits());
    let mut open: Vec<[V3; 2]> = vec![];
    for m in [&mut *skin, &mut *cut] {
        let mut out = Vec::with_capacity(m.len());
        for t in m.iter() {
            let s = t.p.map(|p| dot(n, p) - d);
            let kept = s.iter().filter(|s| **s <= 0.0).count();
            if kept == 3 { out.push(*t) }
            if kept == 0 || kept == 3 { continue }
            // Corner `a` is alone on its side; the plane crosses the edges to `b` and `c`.
            let a = (0..3).find(|i| (s[*i] <= 0.0) == (kept == 1)).unwrap_or(0);
            let (b, c) = ((a + 1) % 3, (a + 2) % 3);
            // Both triangles at an edge must find the very same point, so the edge always runs one way.
            let cross_at = |i: usize, j: usize| {
                let (i, j) = if t.p[i] < t.p[j] { (i, j) } else { (j, i) };
                let k = s[i] / (s[i] - s[j]);
                (lerp(t.p[i], t.p[j], k), lerp(t.n[i], t.n[j], k), std::array::from_fn(|u| t.uv[i][u] + (t.uv[j][u] - t.uv[i][u]) * k))
            };
            let (x, y) = (cross_at(a, b), cross_at(a, c));
            let own = |i: usize| (t.p[i], t.n[i], t.uv[i]);
            let mut add = |q: [(V3, V3, [f32; 2]); 3]| if q[0].0 != q[1].0 && q[1].0 != q[2].0 && q[2].0 != q[0].0 { out.push(Tri { p: q.map(|q| q.0), n: q.map(|q| q.1), uv: q.map(|q| q.2) }) };
            if kept == 1 { add([own(a), x, y]) } else { add([x, own(b), own(c)]); add([x, own(c), y]) }
            if x.0 != y.0 { open.push(if kept == 1 { [y.0, x.0] } else { [x.0, y.0] }) }
        }
        *m = out;
    }
    // Join the cut edges into outlines and fill them.
    let u = unit(cross(if n[0].abs() > 0.8 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] }, n));
    let v = cross(n, u);
    let mut from: HashMap<[u32; 3], Vec<usize>> = HashMap::new();
    for (i, e) in open.iter().enumerate() { from.entry(bits(e[0])).or_default().push(i) }
    let mut used = vec![false; open.len()];
    let (mut lines, mut back) = (vec![], HashMap::new());
    for i in 0..open.len() {
        if used[i] { continue }
        let (mut line, mut at) = (vec![], i);
        loop {
            used[at] = true;
            let p = open[at][0];
            let q: P2 = [dot(u, p) as f64, dot(v, p) as f64];
            back.insert(q.map(f64::to_bits), p);
            line.push(q);
            let Some(next) = from.get(&bits(open[at][1])).and_then(|l| l.iter().copied().find(|j| !used[*j])) else { break };
            at = next;
        }
        lines.push(line);
    }
    let (loops, level) = nest(lines);
    for (p, t) in fill(&loops, &level, &loops) {
        for t in t { cut.push(Tri { p: t.map(|i| back[&p[i].map(f64::to_bits)]), n: [n; 3], uv: t.map(|i| p[i].map(|v| v as f32)) }) }
    }
}

/// Splits parts that don't touch.
fn islands(skin: Mesh, cut: Mesh) -> Vec<[Mesh; 2]> {
    fn root(up: &mut [usize], mut i: usize) -> usize { while up[i] != i { up[i] = up[up[i]]; i = up[i] } i }
    let mut up: Vec<usize> = (0..skin.len() + cut.len()).collect();
    let mut at: HashMap<[i64; 3], usize> = HashMap::new();
    for (i, t) in skin.iter().chain(&cut).enumerate() {
        for p in t.p {
            let j = *at.entry(p.map(|v| (v as f64 * 1e5).round() as i64)).or_insert(i);
            let (a, b) = (root(&mut up, i), root(&mut up, j));
            up[a.max(b)] = a.min(b);
        }
    }
    let mut out: Vec<(usize, [Mesh; 2])> = vec![];
    for i in 0..up.len() {
        let r = root(&mut up, i);
        let k = out.iter().position(|o| o.0 == r).unwrap_or_else(|| { out.push((r, Default::default())); out.len() - 1 });
        if i < skin.len() { out[k].1[0].push(skin[i]) } else { out[k].1[1].push(cut[i - skin.len()]) }
    }
    out.into_iter().map(|o| o.1).collect()
}

/// Breaks a closed mesh into the cells around `sites`. Every piece is [old surface, broken faces].
pub fn shatter(m: &Mesh, sites: &[V3]) -> Vec<[Mesh; 2]> {
    let mut out = vec![];
    for (i, s) in sites.iter().enumerate() {
        let mut near: Vec<(f32, V3)> = sites.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, q)| (len(sub(*q, *s)), *q)).filter(|q| q.0 > 1e-6).collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (mut skin, mut cut) = (m.clone(), vec![]);
        for (l, q) in near {
            // Cells farther than this can't reach what is left.
            if l / 2.0 > skin.iter().chain(&cut).flat_map(|t| t.p).map(|p| len(sub(p, *s))).fold(0.0, f32::max) { break }
            let n = unit(sub(q, *s));
            clip(&mut skin, &mut cut, n, dot(n, lerp(*s, q, 0.5)));
        }
        out.extend(islands(skin, cut));
    }
    out
}

/// The solid under a plane, for collisions.
pub fn slab(half: V3) -> Mesh { rounded_box(mul(half, 2.0), 0.0).into_iter().map(|mut t| { t.p = t.p.map(|p| [p[0], p[1] - half[1], p[2]]); t }).collect() }

/// Volume, center of mass and the moments `sum of x_i x_j` around it, for density 1.
pub fn solid(m: &[Tri]) -> (f32, V3, [V3; 3]) {
    let (mut v, mut c, mut s) = (0f64, [0f64; 3], [[0f64; 3]; 3]);
    for t in m {
        let p = t.p.map(|p| p.map(f64::from));
        let d = p[0][0] * (p[1][1] * p[2][2] - p[1][2] * p[2][1]) - p[0][1] * (p[1][0] * p[2][2] - p[1][2] * p[2][0]) + p[0][2] * (p[1][0] * p[2][1] - p[1][1] * p[2][0]);
        let sum: [f64; 3] = std::array::from_fn(|i| p[0][i] + p[1][i] + p[2][i]);
        v += d / 6.0;
        for i in 0..3 {
            c[i] += d / 24.0 * sum[i];
            for j in 0..3 { s[i][j] += d / 120.0 * (sum[i] * sum[j] + p.iter().map(|p| p[i] * p[j]).sum::<f64>()) }
        }
    }
    if v <= 1e-12 { return (0.0, [0.0; 3], [[0.0; 3]; 3]) }
    let c = c.map(|c| c / v);
    (v as f32, c.map(|c| c as f32), std::array::from_fn(|i| std::array::from_fn(|j| (s[i][j] - v * c[i] * c[j]) as f32)))
}

fn extrude(lines: Vec<Vec<P2>>, depth: f32, bevel: f32) -> Mesh {
    let (loops, level) = nest(lines);
    let bevel = bevel.min(depth / 2.0);
    let inset = |l: &[P2], d: f64| -> Vec<P2> {
        let n = l.len();
        (0..n).map(|i| {
            let (a, b, c) = (l[(i + n - 1) % n], l[i], l[(i + 1) % n]);
            let e = |p: P2, q: P2| { let m = (q[0] - p[0]).hypot(q[1] - p[1]).max(1e-12); [-(q[1] - p[1]) / m, (q[0] - p[0]) / m] };
            let (u, v) = (e(a, b), e(b, c));
            let k = d / (1.0 + u[0] * v[0] + u[1] * v[1]).max(0.35);
            [b[0] + (u[0] + v[0]) * k, b[1] + (u[1] + v[1]) * k]
        }).collect()
    };
    let steps = if bevel > 0.0 { 4 } else { 0 };
    let ring = |k: usize| -> (f32, f64) {
        let a = k as f32 / steps.max(1) as f32 * std::f32::consts::FRAC_PI_2;
        (depth / 2.0 - bevel * (1.0 - a.sin()), (bevel * (1.0 - a.cos())) as f64)
    };
    let caps: Vec<Vec<P2>> = loops.iter().map(|l| inset(l, bevel as f64)).collect();
    let mut out = vec![];
    let z3 = |p: P2, z: f32| [p[0] as f32, p[1] as f32, z];
    let map = |p: P2| [p[0] as f32, p[1] as f32];
    for (p, t) in fill(&loops, &level, &caps) {
        for [a, b, c] in t {
            if turn(p[a], p[b], p[c]) == 0.0 { continue }
            let z = depth / 2.0;
            out.push(tri([z3(p[a], z), z3(p[b], z), z3(p[c], z)], [map(p[a]), map(p[b]), map(p[c])]));
            out.push(tri([z3(p[a], -z), z3(p[c], -z), z3(p[b], -z)], [map(p[a]), map(p[c]), map(p[b])]));
        }
    }
    for l in &loops {
        // Rows from the front edge to the back edge.
        let mut rows: Vec<(f32, Vec<P2>)> = (0..=steps).rev().map(|k| { let (z, d) = ring(k); (z, inset(l, d)) }).collect();
        rows.extend((0..=steps).map(|k| { let (z, d) = ring(k); (-z, inset(l, d)) }));
        if depth <= 0.0 { continue }
        let n = l.len();
        out.extend(grid(n, rows.len() - 1, |x, y| z3(rows[y].1[x % n], rows[y].0)).into_iter().map(|mut t| { t.p.swap(1, 2); t.uv.swap(1, 2); t }));
    }
    out
}

/// Signed distance of a solid made of simple shapes.
pub enum Sdf { Shape(String, V3, f32, f32, f32, f32, V3, [V3; 3]), Join(u8, f32, Vec<Sdf>) }

/// Rotation rows for degrees around x, then y, then z.
pub fn rotation(d: V3) -> [V3; 3] {
    let [(sx, cx), (sy, cy), (sz, cz)] = d.map(|v| v.to_radians().sin_cos());
    [[cy * cz, sx * sy * cz - cx * sz, cx * sy * cz + sx * sz], [cy * sz, sx * sy * sz + cx * cz, cx * sy * sz - sx * cz], [-sy, sx * cy, cx * cy]]
}

impl Sdf {
    fn parse(r: &mut Reader, path: &str, v: &Value, depth: usize) -> Sdf {
        let p = r.props("sdf", path, v);
        let blend = p.f("blend", 0.0);
        if p.get("op").is_some() {
            let list = p.any("of").and_then(Value::as_array).cloned().unwrap_or_default();
            if list.len() < 2 || depth > 16 { r.bad(&format!("{path}.of"), "expected two or more nodes, at most 16 levels deep"); return Sdf::Join(0, 0.0, vec![]) }
            let op = ["union", "subtract", "intersect"].iter().position(|o| *o == p.s("op")).unwrap_or(0) as u8;
            return Sdf::Join(op, blend, list.iter().enumerate().map(|(i, v)| Sdf::parse(r, &format!("{path}.of[{i}]"), v, depth + 1)).collect());
        }
        if p.get("shape").is_none() { r.bad(path, "set shape, or op with of") }
        Sdf::Shape(p.s("shape").into(), p.v3("size", 0.0), p.f("radius", 0.0), p.f("radius2", 0.0), p.f("height", 0.0), p.f("round", 0.0), p.v3("pos", 0.0), rotation(p.v3("rot", 0.0)))
    }
    fn at(&self, q: V3) -> f32 {
        match self {
            Sdf::Shape(kind, size, r, r2, h, round, pos, m) => {
                let d = sub(q, *pos);
                // The transpose undoes a rotation.
                let q: V3 = std::array::from_fn(|i| m[0][i] * d[0] + m[1][i] * d[1] + m[2][i] * d[2]);
                let flat = |a: f32, b: f32| a.max(0.0).hypot(b.max(0.0)) + a.max(b).min(0.0);
                let v = match kind.as_str() {
                    "box" => { let e: V3 = std::array::from_fn(|i| q[i].abs() - size[i] / 2.0 + round); len(e.map(|v| v.max(0.0))) + e[0].max(e[1]).max(e[2]).min(0.0) }
                    "cylinder" => flat(q[0].hypot(q[2]) - r + round, q[1].abs() - h / 2.0 + round),
                    "torus" => (q[0].hypot(q[2]) - r).hypot(q[1]) - r2,
                    "capsule" => len([q[0], q[1] - q[1].clamp(-h / 2.0, h / 2.0), q[2]]) - r,
                    _ => return len(q) - r,
                };
                if matches!(kind.as_str(), "box" | "cylinder") { v - round } else { v }
            }
            Sdf::Join(op, k, of) => {
                let soft = |a: f32, b: f32| if *k > 0.0 { let h = (k - (a - b).abs()).max(0.0) / k; a.min(b) - h * h * k / 4.0 } else { a.min(b) };
                let mut it = of.iter().map(|s| s.at(q));
                let first = it.next().unwrap_or(1e9);
                match op { 0 => it.fold(first, soft), 1 => it.fold(first, |a, b| -soft(-a, b)), _ => it.fold(first, |a, b| -soft(-a, -b)) }
            }
        }
    }
    /// A box that surely holds the solid.
    fn bounds(&self) -> [V3; 2] {
        match self {
            Sdf::Shape(kind, size, r, r2, h, _, pos, _) => {
                let e = match kind.as_str() { "box" => len(*size) / 2.0, "cylinder" => r.hypot(h / 2.0), "torus" => r + r2, "capsule" => h / 2.0 + r, _ => *r };
                [pos.map(|v| v - e), pos.map(|v| v + e)]
            }
            Sdf::Join(op, k, of) => {
                let mut b = of.iter().map(Sdf::bounds);
                let first = b.next().unwrap_or([[0.0; 3]; 2]);
                if *op > 0 { return first }
                let b = b.fold(first, |a, b| [std::array::from_fn(|i| a[0][i].min(b[0][i])), std::array::from_fn(|i| a[1][i].max(b[1][i]))]);
                [b[0].map(|v| v - k), b[1].map(|v| v + k)]
            }
        }
    }
    fn mesh(&self, cells: usize) -> Mesh {
        let [lo, hi] = self.bounds();
        let span = sub(hi, lo);
        let s = span[0].max(span[1]).max(span[2]).max(1e-6) / cells as f32;
        let lo = lo.map(|v| v - 1.5 * s);
        let n = span.map(|v| (v / s).ceil() as usize + 4);
        let pos = |i: usize, j: usize, k: usize| add(lo, [i as f32 * s, j as f32 * s, k as f32 * s]);
        let mut d = Vec::with_capacity(n[0] * n[1] * n[2]);
        for k in 0..n[2] { for j in 0..n[1] { for i in 0..n[0] { d.push(self.at(pos(i, j, k))) } } }
        // Every vertex is pulled onto the surface.
        nets(&d, n, lo, s, &|home| {
            let mut p = home;
            for _ in 0..4 {
                let e = s * 0.01;
                let g: V3 = std::array::from_fn(|a| { let mut q = p; q[a] += e; let up = self.at(q); q[a] -= 2.0 * e; (up - self.at(q)) / (2.0 * e) });
                p = sub(p, mul(g, self.at(p) / dot(g, g).max(0.25)));
            }
            if len(sub(p, home)) < s { p } else { home }
        })
    }
}

/// Surface nets: the surface where the values `d` on a grid change sign. `pull` may move each vertex.
pub fn nets(d: &[f32], n: [usize; 3], lo: V3, s: f32, pull: &dyn Fn(V3) -> V3) -> Mesh {
    let pos = |i: usize, j: usize, k: usize| add(lo, [i as f32 * s, j as f32 * s, k as f32 * s]);
    let ix = |i: usize, j: usize, k: usize| (k * n[1] + j) * n[0] + i;
    let mut at = vec![[0f32; 3]; d.len()];
    for k in 0..n[2] - 1 { for j in 0..n[1] - 1 { for i in 0..n[0] - 1 {
        let (mut sum, mut hits) = ([0.0; 3], 0.0);
        for a in 0..8usize { for bit in [1, 2, 4] {
            if a & bit != 0 { continue }
            let c = |m: usize| (i + (m & 1), j + (m >> 1 & 1), k + (m >> 2));
            let (p, q) = (c(a), c(a | bit));
            let (u, v) = (d[ix(p.0, p.1, p.2)], d[ix(q.0, q.1, q.2)]);
            if (u < 0.0) != (v < 0.0) { sum = add(sum, lerp(pos(p.0, p.1, p.2), pos(q.0, q.1, q.2), u / (u - v))); hits += 1.0 }
        } }
        if hits > 0.0 {
            at[ix(i, j, k)] = pull(mul(sum, 1.0 / hits));
        }
    } } }
    let mut out = vec![];
    for k in 1..n[2] - 1 { for j in 1..n[1] - 1 { for i in 1..n[0] - 1 {
        let a = d[ix(i, j, k)];
        for (axis, b) in [d[ix(i + 1, j, k)], d[ix(i, j + 1, k)], d[ix(i, j, k + 1)]].into_iter().enumerate() {
            if (a < 0.0) == (b < 0.0) { continue }
            let back = |u: usize, v: usize| match axis { 0 => at[ix(i, j - u, k - v)], 1 => at[ix(i - v, j, k - u)], _ => at[ix(i - u, j - v, k)] };
            let mut q = [back(1, 1), back(0, 1), back(0, 0), back(1, 0)];
            if a >= 0.0 { q.reverse() }
            for t in [[0, 1, 2], [0, 2, 3]] {
                let p = t.map(|c| q[c]);
                if len(cross(sub(p[1], p[0]), sub(p[2], p[0]))) > 1e-16 { out.push(tri(p, p.map(|p| [p[0], p[1]]))) }
            }
        }
    } } }
    out
}

fn obj(s: &str) -> Result<Mesh, String> {
    let (mut v, mut vt, mut vn, mut out): (Vec<V3>, Vec<[f32; 2]>, Vec<V3>, Mesh) = (vec![], vec![], vec![], vec![]);
    for (n, l) in s.lines().enumerate() {
        fn nums<const K: usize>(l: &str, n: usize) -> Result<[f32; K], String> {
            let v: Vec<f32> = l.split_whitespace().skip(1).take(K).filter_map(|x| x.parse().ok()).filter(|x: &f32| x.is_finite()).collect();
            v.try_into().map_err(|_| format!("line {}: expected {K} numbers", n + 1))
        }
        match l.split_whitespace().next() {
            Some("v") => v.push(nums(l, n)?),
            Some("vn") => vn.push(nums(l, n)?),
            Some("vt") => vt.push(nums(l, n)?),
            Some("f") => {
                let mut c = vec![];
                for word in l.split_whitespace().skip(1) {
                    let ix: Vec<Option<i64>> = word.split('/').map(|x| x.parse().ok()).collect();
                    let pick = |k: usize, n: usize| ix.get(k).copied().flatten().and_then(|i| usize::try_from(if i < 0 { n as i64 + i } else { i - 1 }).ok()).filter(|i| *i < n);
                    let p = pick(0, v.len()).ok_or(format!("line {}: a face uses a missing vertex", n + 1))?;
                    c.push((v[p], pick(1, vt.len()).map_or([0.0; 2], |i| vt[i]), pick(2, vn.len()).map_or([0.0; 3], |i| vn[i])));
                }
                for i in 1..c.len().saturating_sub(1) {
                    let q = [c[0], c[i], c[i + 1]];
                    out.push(Tri { p: q.map(|c| c.0), uv: q.map(|c| c.1), n: q.map(|c| c.2) });
                }
            }
            _ => {}
        }
        if out.len() > MAX_TRIS { return Err("more than 5 million triangles".into()) }
    }
    Ok(out)
}

fn stl(b: &[u8]) -> Result<Mesh, String> {
    let n = b.get(80..84).map_or(0, |c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize);
    if b.len() == 84 + n * 50 && n > 0 {
        if n > MAX_TRIS { return Err("more than 5 million triangles".into()) }
        return Ok(b[84..].chunks_exact(50).map(|c| {
            let f = |i: usize| f32::from_le_bytes([c[i], c[i + 1], c[i + 2], c[i + 3]]);
            tri([0, 1, 2].map(|k| [0, 1, 2].map(|a| f(12 + k * 12 + a * 4))), [[0.0; 2]; 3])
        }).collect());
    }
    let s = String::from_utf8_lossy(b);
    let v: Vec<V3> = s.lines().filter_map(|l| l.trim().strip_prefix("vertex")).filter_map(|l| l.split_whitespace().filter_map(|x| x.parse().ok()).collect::<Vec<f32>>().try_into().ok()).collect();
    if v.len() < 3 { return Err("no triangles in the STL file".into()) }
    Ok(v.chunks_exact(3).map(|c| tri([c[0], c[1], c[2]], [[0.0; 2]; 3])).collect())
}

pub type M4 = [[f32; 4]; 4];
/// `a` after `b`, by columns.
pub fn times(a: &M4, b: &M4) -> M4 { std::array::from_fn(|c| std::array::from_fn(|r| (0..4).map(|k| a[k][r] * b[c][k]).sum())) }

/// An opened .glb file.
pub struct Glb<'a> { pub doc: Value, bin: &'a [u8] }

impl<'a> Glb<'a> {
    pub fn open(b: &'a [u8]) -> Option<Glb<'a>> {
        let word = |i: usize| b.get(i..i + 4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize);
        if b.get(..4) != Some(b"glTF") { return None }
        let json_len = word(12)?;
        let doc = serde_json::from_slice(b.get(20..20usize.saturating_add(json_len))?).ok()?;
        Some(Glb { doc, bin: b.get(28 + json_len..).unwrap_or(&[]) })
    }
    pub fn read(&self, ix: &Value, want: usize) -> Option<Vec<Vec<f32>>> {
        let a = &self.doc["accessors"][ix.as_u64()? as usize];
        let v = &self.doc["bufferViews"][a["bufferView"].as_u64()? as usize];
        let n = match a["type"].as_str()? { "SCALAR" => 1, "VEC2" => 2, "VEC3" => 3, "VEC4" => 4, "MAT4" => 16, _ => return None };
        let kind = a["componentType"].as_u64()?;
        let size = match kind { 5121 => 1, 5123 => 2, 5125 | 5126 => 4, _ => return None };
        let stride = v["byteStride"].as_u64().map_or(n * size, |s| s as usize);
        let from = v["byteOffset"].as_u64().unwrap_or(0).checked_add(a["byteOffset"].as_u64().unwrap_or(0))? as usize;
        let count = a["count"].as_u64()? as usize;
        if n < want || count > MAX_TRIS * 3 { return None }
        (0..count).map(|i| (0..want).map(|k| {
            let at = from.checked_add(i.checked_mul(stride)?)?.checked_add(k * size)?;
            let c = self.bin.get(at..at.checked_add(size)?)?;
            Some(match kind { 5121 => c[0] as f32, 5123 => u16::from_le_bytes([c[0], c[1]]) as f32, 5125 => f32::from_bits(u32::from_le_bytes([c[0], c[1], c[2], c[3]])), _ => f32::from_le_bytes([c[0], c[1], c[2], c[3]]) })
        }).collect()).collect()
    }
    /// The corners of a primitive with `count` points.
    pub fn corners(&self, prim: &Value, count: usize) -> Option<Vec<usize>> {
        let ix = &prim["indices"];
        if ix.is_null() { return Some((0..count).collect()) }
        // Whole numbers of 32 bits travel through `read` as raw bits.
        let wide = self.doc["accessors"][ix.as_u64()? as usize]["componentType"] == 5125;
        Some(self.read(ix, 1)?.iter().map(|v| if wide { v[0].to_bits() as usize } else { v[0] as usize }).collect())
    }
}

/// Moved, turned and scaled, as a .glb file writes it.
pub fn placed(t: V3, q: [f32; 4], s: V3) -> M4 {
    let [x, y, z, w] = q;
    let r = [[1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + z * w), 2.0 * (x * z - y * w)], [2.0 * (x * y - z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + x * w)], [2.0 * (x * z + y * w), 2.0 * (y * z - x * w), 1.0 - 2.0 * (x * x + y * y)]];
    [[r[0][0] * s[0], r[0][1] * s[0], r[0][2] * s[0], 0.0], [r[1][0] * s[1], r[1][1] * s[1], r[1][2] * s[1], 0.0], [r[2][0] * s[2], r[2][1] * s[2], r[2][2] * s[2], 0.0], [t[0], t[1], t[2], 1.0]]
}

/// Place, turn and scale of a node.
pub fn local(n: &Value) -> (V3, [f32; 4], V3) {
    let f = |v: &Value, i: usize, d: f32| v[i].as_f64().map_or(d, |v| v as f32);
    (std::array::from_fn(|i| f(&n["translation"], i, 0.0)), std::array::from_fn(|i| f(&n["rotation"], i, if i == 3 { 1.0 } else { 0.0 })), std::array::from_fn(|i| f(&n["scale"], i, 1.0)))
}

/// The way from a node to its parent.
pub fn to_parent(n: &Value) -> M4 {
    if n["matrix"].is_array() { return std::array::from_fn(|c| std::array::from_fn(|r| n["matrix"][c * 4 + r].as_f64().unwrap_or(0.0) as f32)) }
    let (t, q, s) = local(n);
    placed(t, q, s)
}

fn glb(b: &[u8]) -> Result<Mesh, String> {
    let bad = || "not a usable .glb file (uncompressed, with its data inside)".to_string();
    let file = Glb::open(b).ok_or_else(bad)?;
    let doc = &file.doc;
    let read = |ix: &Value, want: usize| file.read(ix, want);
    let one: M4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
    let empty = vec![];
    let nodes = doc["nodes"].as_array().unwrap_or(&empty);
    let roots = doc["scenes"][doc["scene"].as_u64().unwrap_or(0) as usize]["nodes"].as_array().unwrap_or(&empty);
    let mut todo: Vec<(usize, M4)> = roots.iter().filter_map(|r| Some((r.as_u64()? as usize, one))).collect();
    let (mut out, mut seen) = (vec![], 0);
    while let Some((i, up)) = todo.pop() {
        seen += 1;
        if seen > 100_000 { return Err("the .glb node tree is too large".into()) }
        let Some(n) = nodes.get(i) else { continue };
        let m = times(&up, &to_parent(n));
        todo.extend(n["children"].as_array().unwrap_or(&empty).iter().filter_map(|c| Some((c.as_u64()? as usize, m))));
        let Some(mesh) = n["mesh"].as_u64() else { continue };
        for prim in doc["meshes"][mesh as usize]["primitives"].as_array().unwrap_or(&empty) {
            if prim["mode"].as_u64().unwrap_or(4) != 4 || !prim["extensions"].is_null() { return Err(bad()) }
            let pos = read(&prim["attributes"]["POSITION"], 3).ok_or_else(bad)?;
            let nrm = read(&prim["attributes"]["NORMAL"], 3);
            let uv = read(&prim["attributes"]["TEXCOORD_0"], 2);
            let ix = file.corners(prim, pos.len()).ok_or_else(bad)?;
            // Normals follow the inverse transpose, here built from cross products.
            let a: [V3; 3] = std::array::from_fn(|c| [m[c][0], m[c][1], m[c][2]]);
            let co = [cross(a[1], a[2]), cross(a[2], a[0]), cross(a[0], a[1])];
            let flip = dot(a[0], co[0]) < 0.0;
            let place = |b: &[V3; 3], v: &[f32]| add(add(mul(b[0], v[0]), mul(b[1], v[1])), mul(b[2], v[2]));
            for c in ix.chunks_exact(3) {
                if c.iter().any(|i| *i >= pos.len()) { return Err(bad()) }
                let c = if flip { [c[0], c[2], c[1]] } else { [c[0], c[1], c[2]] };
                out.push(Tri {
                    p: c.map(|i| add(place(&a, &pos[i]), [m[3][0], m[3][1], m[3][2]])),
                    n: c.map(|i| nrm.as_ref().and_then(|n| n.get(i)).map_or([0.0; 3], |n| unit(mul(place(&co, n), if flip { -1.0 } else { 1.0 })))),
                    uv: c.map(|i| uv.as_ref().and_then(|t| t.get(i)).map_or([0.0; 2], |t| [t[0], t[1]])),
                });
            }
            if out.len() > MAX_TRIS { return Err("more than 5 million triangles".into()) }
        }
    }
    Ok(out)
}

/// One mesh with one simple material per part.
pub fn write_glb(parts: &[(String, Mesh, [f32; 4], f32, f32)]) -> Vec<u8> {
    let (mut bin, mut views, mut acc, mut meshes, mut nodes, mut mats) = (Vec::<u8>::new(), vec![], vec![], vec![], vec![], vec![]);
    for (i, (name, m, color, metal, rough)) in parts.iter().enumerate() {
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for p in m.iter().flat_map(|t| t.p) { for k in 0..3 { lo[k] = lo[k].min(p[k]); hi[k] = hi[k].max(p[k]) } }
        let mut put = |data: Vec<f32>, kind: &str, n: usize| {
            views.push(json!({"buffer": 0, "byteOffset": bin.len(), "byteLength": data.len() * 4, "target": 34962}));
            acc.push(json!({"bufferView": views.len() - 1, "componentType": 5126, "count": data.len() / n, "type": kind}));
            bin.extend(data.iter().flat_map(|v| v.to_le_bytes()));
            acc.len() - 1
        };
        let p = put(m.iter().flat_map(|t| t.p.concat()).collect(), "VEC3", 3);
        let n = put(m.iter().flat_map(|t| t.n.concat()).collect(), "VEC3", 3);
        let u = put(m.iter().flat_map(|t| t.uv.concat()).collect(), "VEC2", 2);
        acc[p]["min"] = json!(lo);
        acc[p]["max"] = json!(hi);
        mats.push(json!({"name": name, "pbrMetallicRoughness": {"baseColorFactor": color, "metallicFactor": metal, "roughnessFactor": rough}}));
        meshes.push(json!({"name": name, "primitives": [{"attributes": {"POSITION": p, "NORMAL": n, "TEXCOORD_0": u}, "material": i}]}));
        nodes.push(json!({"name": name, "mesh": i}));
    }
    let doc = json!({"asset": {"version": "2.0", "generator": "bloodshot-rs"}, "scene": 0, "scenes": [{"nodes": (0..nodes.len()).collect::<Vec<_>>()}], "nodes": nodes, "meshes": meshes, "materials": mats, "accessors": acc, "bufferViews": views, "buffers": [{"byteLength": bin.len()}]});
    let mut text = doc.to_string().into_bytes();
    while !text.len().is_multiple_of(4) { text.push(b' ') }
    let mut out = b"glTF\x02\0\0\0".to_vec();
    out.extend(((28 + text.len() + bin.len()) as u32).to_le_bytes());
    out.extend((text.len() as u32).to_le_bytes());
    out.extend(b"JSON");
    out.extend(text);
    out.extend((bin.len() as u32).to_le_bytes());
    out.extend(b"BIN\0");
    out.extend(bin);
    out
}

pub fn build(r: &mut Reader, path: &str, v: &Value) -> Mesh {
    let p: Props = r.props("mesh", path, v);
    let f = |n: &str| p.f(n, 0.0);
    let at = |n: &str| format!("{path}.{n}");
    let (radius, r2, h, bevel, seg) = (f("radius"), f("radius2"), f("height"), f("bevel"), p.n("segments", 0.0) as usize);
    let kind = p.s("type").to_string();
    let need: &[&str] = match kind.as_str() { "lathe" | "sweep" => &["points"], "extrude" => &["commands"], "text" => &["text"], "file" => &["path"], "sdf" => &["sdf"], _ => &[] };
    for n in need { if p.get(n).is_none() { r.bad(&at(n), format!("a {kind} mesh needs {n}")) } }
    let points = |r: &mut Reader, n: usize| -> Vec<Vec<f32>> {
        let l: Vec<Vec<f32>> = p.any("points").and_then(Value::as_array).into_iter().flatten().map(|q| q.as_array().into_iter().flatten().filter_map(Value::as_f64).map(|v| v as f32).collect()).collect();
        if l.len() < 2 || l.len() > 4096 || l.iter().any(|q| q.len() != n || q.iter().any(|v| v.abs() > 1e5)) { r.bad(&at("points"), format!("expected 2..4096 points of {n} numbers")); return vec![] }
        l
    };
    let mut crease = f("smooth");
    let mut m = match kind.as_str() {
        "box" => { crease = crease.max(if bevel > 0.0 { 30.0 } else { 0.0 }); rounded_box(p.v3("size", 0.0), bevel) }
        "plane" => { let s = p.v3("size", 0.0); grid(1, 1, |x, y| [(x as f32 - 0.5) * s[0], 0.0, (0.5 - y as f32) * s[2]]) }
        "sphere" => lathe(&(0..=seg / 2).map(|i| { let a = i as f32 / (seg / 2) as f32 * std::f32::consts::PI; [radius * a.sin().max(0.0) * f32::from(i != seg / 2), -radius * a.cos()] }).collect::<Vec<_>>(), seg),
        "cylinder" | "cone" => {
            let (b, half) = (bevel.min(radius).min(h / 2.0), h / 2.0);
            let top = if kind == "cone" { r2 } else { radius };
            let mut l = vec![[0.0, -half]];
            if b > 0.0 && kind == "cylinder" { corner(&mut l, radius, -half, b, false); corner(&mut l, radius, half, b, true) } else { l.extend([[radius, -half], [top, half]]) }
            l.push([0.0, half]);
            lathe(&l, seg)
        }
        "torus" => { let t = if r2 > 0.0 { r2 } else { radius * 0.3 }; let k = (seg / 2).max(8); lathe(&(0..=k).map(|i| { let a = (i % k) as f32 / k as f32 * std::f32::consts::TAU; [radius + t * a.cos(), t * a.sin()] }).collect::<Vec<_>>(), seg) }
        "lathe" => { let l: Vec<[f32; 2]> = points(r, 2).iter().map(|q| [q[0].max(0.0), q[1]]).collect(); if l.is_empty() { vec![] } else { lathe(&l, seg) } }
        "sweep" => { let l: Vec<V3> = points(r, 3).iter().map(|q| [q[0], q[1], q[2]]).collect(); if l.is_empty() { vec![] } else { sweep(&l, radius, if r2 > 0.0 { r2 } else { radius }, seg.min(128), p.b("closed")) } }
        "extrude" => {
            let (_, o) = crate::film::commands(r, &at("commands"), p.any("commands").unwrap_or(&Value::Null)).swap_remove(0);
            // Flatten large, since the tolerance is meant for pixels.
            let l = flat(&o, 200.0);
            extrude(l, h, bevel)
        }
        "text" => {
            let face = crate::film::face(r, &at("font"), p.s("font"));
            let line = face.line(p.s("text"), 1.0, 0.0);
            let k = p.v3("size", 0.0)[1] as f64;
            let ink = face.ink(&line, 1.0).unwrap_or([0.0; 4]);
            let mid = [(ink[0] + ink[2]) / 2.0, (ink[1] + ink[3]) / 2.0];
            let mut out = vec![];
            for g in &line.glyphs {
                let (o, em) = face.outline(g.id, 1.0);
                let place = Mat::scale(200.0, 200.0).then(Mat::shift(g.x - mid[0], -mid[1])).then(em);
                out.extend(extrude(o.flatten(place).into_iter().map(|l| l.into_iter().map(|q| [q[0] / 200.0 * k, -q[1] / 200.0 * k]).collect()).collect(), h, bevel));
            }
            out
        }
        "file" => {
            let file = r.file(&at("path"), p.s("path"));
            let ext = p.s("path").rsplit('.').next().unwrap_or("").to_ascii_lowercase();
            let got = read_limited(&file).and_then(|b| match ext.as_str() { "obj" => obj(&String::from_utf8_lossy(&b)), "glb" => glb(&b), "stl" => stl(&b), _ => Err("use .obj, .glb or .stl".into()) });
            got.unwrap_or_else(|e| { r.bad(&at("path"), e); vec![] })
        }
        "sdf" => { let s = Sdf::parse(r, &at("sdf"), p.any("sdf").unwrap_or(&Value::Null), 0); if r.issues.is_empty() { s.mesh(p.n("resolution", 0.0) as usize) } else { vec![] } }
        _ => vec![],
    };
    // Smoothing hides facets, so files that bring their own normals keep them.
    if m.iter().any(|t| t.n.iter().any(|n| dot(*n, *n) < 0.5)) { smooth(&mut m, crease) }
    if m.is_empty() && r.issues.is_empty() { r.bad(path, "this mesh has no triangles") }
    m
}

fn flat(o: &Outline, k: f64) -> Vec<Vec<P2>> {
    o.flatten(Mat::scale(k, k)).into_iter().map(|l| l.into_iter().map(|p| [p[0] / k, -p[1] / k]).collect()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn volume(m: &Mesh) -> f32 { m.iter().map(|t| dot(t.p[0], cross(t.p[1], t.p[2])) / 6.0).sum() }
    fn make(v: Value) -> Mesh {
        let mut r = Reader::bare();
        let m = build(&mut r, "mesh", &v);
        assert!(r.issues.is_empty(), "{:?}", r.issues);
        m
    }
    /// Every edge is shared by two triangles that run it in opposite ways.
    fn closed(m: &Mesh) -> bool {
        let key = |p: V3| p.map(|v| (v as f64 * 1e4).round() as i64);
        let mut e: HashMap<_, i32> = HashMap::new();
        for t in m { for k in 0..3 { let (a, b) = (key(t.p[k]), key(t.p[(k + 1) % 3])); *e.entry((a, b)).or_default() += 1; *e.entry((b, a)).or_default() -= 1 } }
        e.values().all(|n| *n == 0)
    }

    #[test]
    fn builders_make_closed_solids_with_the_right_volume() {
        let pi = std::f32::consts::PI;
        for (v, want, off) in [
            (json!({"type": "box", "size": [1, 2, 3]}), 6.0, 1e-4),
            (json!({"type": "box", "size": [1, 1, 1], "bevel": 0.5}), pi / 6.0, 0.02),
            (json!({"type": "sphere", "radius": 1, "segments": 128}), 4.0 / 3.0 * pi, 0.01),
            (json!({"type": "cylinder", "radius": 1, "height": 2, "segments": 128}), 2.0 * pi, 0.01),
            (json!({"type": "cone", "radius": 1, "height": 3, "segments": 128}), pi, 0.01),
            (json!({"type": "torus", "radius": 1, "radius2": 0.25, "segments": 128}), 2.0 * pi * pi * 0.0625, 0.01),
            (json!({"type": "extrude", "commands": "M0 0H2V2H0Z M0.5 0.5V1.5H1.5V0.5Z", "height": 0.5}), 1.5, 1e-3),
            (json!({"type": "sweep", "points": [[0, 0, 0], [0, 2, 0]], "radius": 0.5, "segments": 96}), pi * 0.5, 0.01),
            (json!({"type": "sdf", "sdf": {"op": "subtract", "of": [{"shape": "box", "size": [2, 2, 2]}, {"shape": "cylinder", "radius": 0.5, "height": 3}]}, "resolution": 96}), 8.0 - pi * 0.5, 0.02),
        ] {
            let m = make(v.clone());
            let got = volume(&m);
            assert!((got - want).abs() / want < off, "{v}: volume {got}, expected {want}");
            assert!(closed(&m), "{v} is not closed");
        }
    }

    #[test]
    fn broken_solids_stay_closed_and_keep_their_volume() {
        for v in [json!({"type": "box", "size": [2, 1, 0.5]}), json!({"type": "torus", "radius": 1, "radius2": 0.3, "segments": 48}), json!({"type": "text", "text": "B8", "bevel": 0.02})] {
            let m = make(v.clone());
            let mut x = 7u32;
            let mut dice = || { x = x.wrapping_mul(747796405).wrapping_add(2891336453); (x >> 8) as f32 / 16777216.0 };
            let sites: Vec<V3> = (0..30).map(|_| [dice() * 2.6 - 1.3, dice() * 2.0 - 1.0, dice() * 0.6 - 0.3]).collect();
            let parts: Vec<Mesh> = shatter(&m, &sites).into_iter().map(|[a, b]| [a, b].concat()).collect();
            assert!(parts.len() > 10 && parts.iter().all(|p| closed(p) && volume(p) > 0.0), "{v}");
            let sum: f32 = parts.iter().map(volume).sum();
            assert!((sum / volume(&m) - 1.0).abs() < 1e-3, "{v}: {sum}");
        }
        let (v, c, s) = solid(&make(json!({"type": "box", "size": [2, 1, 0.5]})));
        assert!((v - 1.0).abs() < 1e-5 && len(c) < 1e-5 && (s[0][0] - 4.0 / 12.0).abs() < 1e-4 && s[0][1].abs() < 1e-5);
    }

    #[test]
    fn text_with_holes_is_closed() {
        let m = make(json!({"type": "text", "text": "B8Ra&%@", "height": 0.2, "bevel": 0.01}));
        assert!(volume(&m) > 0.05);
        assert!(closed(&m));
    }

    #[test]
    fn glb_survives_a_round_trip() {
        let m = make(json!({"type": "torus", "radius": 1, "radius2": 0.25}));
        let b = glb(&write_glb(&[("ring".into(), m.clone(), [1.0; 4], 0.0, 0.5)])).unwrap();
        assert_eq!(m.len(), b.len());
        assert!(m.iter().zip(&b).all(|(a, b)| a.p == b.p && a.uv == b.uv && a.n.iter().zip(&b.n).all(|(a, b)| len(sub(*a, *b)) < 1e-6)));
        assert!(glb(b"glTF\x02\0\0\0\xff\xff\xff\xff\xff\xff\xff\xffJSON").is_err());
    }

    #[test]
    fn obj_reads_quads_and_rejects_bad_faces() {
        assert_eq!(obj("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4").unwrap().len(), 2);
        assert!(obj("v 0 0 0\nf 1 2 3").is_err());
    }
}
