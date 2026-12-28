//! Follows points, objects, surfaces and the camera in a video, and takes things out of it.
use crate::draw::P2;
use crate::fx::{M3, invert3, mul3, pcg};
use crate::media::Video;
use serde_json::{Value, json};
use std::path::Path;
use std::rc::Rc;

pub const ID: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
/// Longest side of the pictures that are searched.
const LOOK: f64 = 960.0;
const MAX_VIDEO: i64 = 20_000;

pub fn by(a: &M3, b: &M3) -> M3 {
    let m: M3 = std::array::from_fn(|r| std::array::from_fn(|c| (0..3).map(|k| a[r][k] * b[k][c]).sum()));
    let k = if m[2][2].abs() > 1e-12 { m[2][2] } else { 1.0 };
    m.map(|r| r.map(|v| v / k))
}

pub fn at(m: &M3, p: P2) -> P2 {
    let q = mul3(m, [p[0], p[1], 1.0]);
    [q[0] / q[2], q[1] / q[2]]
}

fn lerp(a: &M3, b: &M3, t: f64) -> M3 { std::array::from_fn(|r| std::array::from_fn(|c| a[r][c] + (b[r][c] - a[r][c]) * t)) }

fn area(q: &[P2; 4]) -> f64 { (0..4).map(|i| q[i][0] * q[(i + 1) % 4][1] - q[(i + 1) % 4][0] * q[i][1]).sum::<f64>() / 2.0 }

/// Above 0 when the shape bends clockwise after corner `i`, as it should.
pub fn turn(q: &[P2; 4], i: usize) -> f64 {
    let [a, b, c] = [q[i], q[(i + 1) % 4], q[(i + 2) % 4]];
    (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
}

/// Distance outside a convex four-corner shape; negative inside.
fn outside(q: &[P2; 4], p: P2) -> f64 {
    let side = area(q).signum();
    (0..4).map(|i| {
        let (a, b) = (q[i], q[(i + 1) % 4]);
        let d = [b[0] - a[0], b[1] - a[1]];
        (d[1] * (p[0] - a[0]) - d[0] * (p[1] - a[1])) * side / d[0].hypot(d[1]).max(1e-9)
    }).fold(f64::MIN, f64::max)
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Model { Shift, Similar, Plane }

impl Model {
    fn few(self) -> usize { match self { Model::Shift => 1, Model::Similar => 2, Model::Plane => 4 } }
    fn need(self) -> usize { match self { Model::Shift => 1, Model::Similar => 3, Model::Plane => 6 } }
    pub fn name(self) -> &'static str { match self { Model::Shift => "shift", Model::Similar => "similar", Model::Plane => "plane" } }
    pub fn of(s: &str) -> Option<Model> { [Model::Shift, Model::Similar, Model::Plane].into_iter().find(|m| m.name() == s) }
}

/// Where something was in the key frame, and the way from there to every frame, in pixels of the video.
#[derive(Clone)]
pub struct Track { pub size: [usize; 2], pub fps: f64, pub key: i64, pub region: [P2; 4], pub camera: bool, pub way: Vec<M3>, pub score: Vec<f64> }

impl Track {
    pub fn at(&self, frame: f64) -> M3 {
        let f = frame.clamp(0.0, self.way.len() as f64 - 1.0);
        let i = f as usize;
        if f.fract() == 0.0 { self.way[i] } else { lerp(&self.way[i], &self.way[i + 1], f.fract()) }
    }
    pub fn quad(&self, frame: f64) -> [P2; 4] { let m = self.at(frame); self.region.map(|p| at(&m, p)) }

    pub fn json(&self, model: Model) -> Value {
        // Eight digits are far below a thousandth of a pixel.
        let n = |v: f64| format!("{v:.8e}").parse::<f64>().unwrap_or(v);
        json!({
            "track": 1, "size": self.size, "fps": self.fps, "key": self.key, "model": model.name(), "camera": self.camera, "region": self.region,
            "score": self.score.iter().map(|s| (s * 100.0).round() / 100.0).collect::<Vec<_>>(),
            "way": self.way.iter().map(|m| m.as_flattened().iter().map(|v| n(*v)).collect::<Vec<_>>()).collect::<Vec<_>>(),
        })
    }

    pub fn load(file: &Path) -> Result<Track, String> {
        let bad = || format!("{}: not a track file; make one with: bloodshot-rs track", file.display());
        let v: Value = serde_json::from_slice(&crate::film::read_limited(file)?).map_err(|_| bad())?;
        let list = |v: &Value| v.as_array().map(|a| a.iter().filter_map(Value::as_f64).filter(|n| n.abs() < 1e12).collect::<Vec<f64>>());
        let read = || -> Option<Track> {
            let size = list(&v["size"]).filter(|s| s.len() == 2 && s.iter().all(|s| *s >= 1.0 && *s <= 65536.0))?;
            let corners: Vec<P2> = v["region"].as_array()?.iter().filter_map(|p| list(p)?.try_into().ok()).collect();
            let way: Vec<M3> = v["way"].as_array()?.iter().map(|m| {
                let m = list(m).filter(|m| m.len() == 9)?;
                let m: M3 = std::array::from_fn(|r| std::array::from_fn(|c| m[r * 3 + c]));
                // Every step must be reversible.
                invert3(&m).as_flattened().iter().all(|v| v.is_finite()).then_some(m)
            }).collect::<Option<_>>()?;
            let t = Track {
                size: [size[0] as usize, size[1] as usize], fps: v["fps"].as_f64().filter(|f| *f > 0.0 && *f <= 240.0)?, key: v["key"].as_i64()?,
                region: corners.try_into().ok()?, camera: v["camera"] == true, way, score: list(&v["score"])?,
            };
            (!t.way.is_empty() && t.way.len() <= MAX_VIDEO as usize && t.score.len() == t.way.len() && (0..t.way.len() as i64).contains(&t.key)).then_some(t)
        };
        read().ok_or_else(bad)
    }

    /// Spans of frames where nothing was recognized.
    pub fn lost(&self) -> Vec<[usize; 2]> {
        let mut out: Vec<[usize; 2]> = vec![];
        for (i, _) in self.score.iter().enumerate().filter(|(_, s)| **s <= 0.0) {
            match out.last_mut() { Some(l) if l[1] + 1 == i => l[1] = i, _ => out.push([i, i]) }
        }
        out
    }
}

/// A gray picture and its halves.
struct Pic(Vec<(usize, usize, Vec<f32>)>);

impl Pic {
    fn new(w: usize, h: usize, b: &[u8]) -> Pic {
        // A light blur takes out the noise of the compression.
        let mut v = vec![0f32; w * h];
        for (y, row) in v.chunks_mut(w).enumerate() {
            let line = |k: usize| &b[k * w..][..w];
            let (up, on, low) = (line(y.saturating_sub(1)), line(y), line((y + 1).min(h - 1)));
            let sum = |x: usize| f32::from(up[x]) + 2.0 * f32::from(on[x]) + f32::from(low[x]);
            for (x, v) in row.iter_mut().enumerate() { *v = (sum(x.saturating_sub(1)) + 2.0 * sum(x) + sum((x + 1).min(w - 1))) / 16.0 }
        }
        let mut l = vec![(w, h, v)];
        while l.len() < 5 {
            let (w, h, v) = &l[l.len() - 1];
            let (hw, hh) = (w / 2, h / 2);
            if hw.min(hh) < 24 { break }
            let half = (0..hw * hh).map(|i| { let j = i / hw * 2 * w + i % hw * 2; (v[j] + v[j + 1] + v[j + w] + v[j + w + 1]) / 4.0 }).collect();
            l.push((hw, hh, half));
        }
        Pic(l)
    }
    fn get(&self, l: usize, x: f64, y: f64) -> f32 {
        let (w, h, v) = &self.0[l];
        let (x, y) = ((x - 0.5).clamp(0.0, *w as f64 - 1.001), (y - 0.5).clamp(0.0, *h as f64 - 1.001));
        let (i, j) = (x as usize, y as usize);
        let (a, b) = ((x - i as f64) as f32, (y - j as f64) as f32);
        let k = j * w + i;
        (v[k] * (1.0 - a) + v[k + 1] * a) * (1.0 - b) + (v[k + w] * (1.0 - a) + v[k + w + 1] * a) * b
    }
    fn holds(&self, p: P2, edge: f64) -> bool { p[0] >= edge && p[1] >= edge && p[0] <= self.0[0].0 as f64 - edge && p[1] <= self.0[0].1 as f64 - edge }
}

/// Half the width of the patch around a point.
const R: i32 = 8;

/// Moves `q` until the patch around it in `b` looks like the one around `p` in `a` (Lucas and Kanade 1981, in steps
/// that keep the first patch fixed). `j` turns steps in `b` into steps in `a`. Returns how alike they are, up to 1.
fn slide(a: &Pic, p: P2, j: [[f64; 2]; 2], b: &Pic, q: &mut P2, l: usize) -> Option<f64> {
    let k = 0.5f64.powi(l as i32);
    let n = (2 * R + 1) as usize;
    let look = |x: i32, y: i32| {
        let (x, y) = (f64::from(x), f64::from(y));
        a.get(l, p[0] * k + j[0][0] * x + j[0][1] * y, p[1] * k + j[1][0] * x + j[1][1] * y)
    };
    let mut t = vec![(0f32, 0f32, 0f32); n * n];
    let (mut mean, mut mx, mut my) = (0.0, 0.0, 0.0);
    for (i, t) in t.iter_mut().enumerate() {
        let (x, y) = ((i % n) as i32 - R, (i / n) as i32 - R);
        *t = (look(x, y), (look(x + 1, y) - look(x - 1, y)) / 2.0, (look(x, y + 1) - look(x, y - 1)) / 2.0);
        mean += t.0; mx += t.1; my += t.2;
    }
    let c = (n * n) as f32;
    let (mut xx, mut xy, mut yy, mut size) = (0.0, 0.0, 0.0, 0.0);
    for t in &mut t {
        *t = (t.0 - mean / c, t.1 - mx / c, t.2 - my / c);
        xx += f64::from(t.1 * t.1); xy += f64::from(t.1 * t.2); yy += f64::from(t.2 * t.2); size += t.0 * t.0;
    }
    let det = xx * yy - xy * xy;
    if size < c || det < 1e-3 * f64::from(c) { return None }
    let mut at = [q[0] * k, q[1] * k];
    let mut seen = vec![0f32; n * n];
    let mut alike = 0.0;
    for _ in 0..15 {
        let mut mean = 0.0;
        for (i, s) in seen.iter_mut().enumerate() {
            *s = b.get(l, at[0] + f64::from((i % n) as i32 - R), at[1] + f64::from((i / n) as i32 - R));
            mean += *s;
        }
        mean /= c;
        let (mut s2, mut dot) = (0.0, 0.0);
        for (s, t) in seen.iter_mut().zip(&t) { *s -= mean; s2 += *s * *s; dot += *s * t.0 }
        if s2 < c * 0.25 { return None }
        alike = f64::from(dot / (s2 * size).sqrt());
        let gain = (size / s2).sqrt();
        let (mut ex, mut ey) = (0.0, 0.0);
        for (s, t) in seen.iter().zip(&t) { let e = f64::from(s * gain - t.0); ex += e * f64::from(t.1); ey += e * f64::from(t.2) }
        let d = [(yy * ex - xy * ey) / det, (xx * ey - xy * ex) / det];
        at = [at[0] - d[0], at[1] - d[1]];
        if d[0].abs() + d[1].abs() > 2.0 * f64::from(R) { return None }
        if d[0].hypot(d[1]) < 0.005 { break }
    }
    *q = [at[0] / k, at[1] / k];
    Some(alike)
}

/// Corners that are easy to find again (Shi and Tomasi 1994), spread over the area where `ok` holds.
fn corners(p: &Pic, ok: impl Fn(P2) -> bool, area: f64) -> Vec<P2> {
    let (w, h, v) = &p.0[0];
    let cell = (area / 300.0).sqrt().clamp(5.0, 60.0);
    let cols = (*w as f64 / cell) as usize + 1;
    let mut best: std::collections::BTreeMap<usize, (f32, P2)> = Default::default();
    for y in (5..h.saturating_sub(5)).step_by(2) {
        for x in (5..w.saturating_sub(5)).step_by(2) {
            let at = [x as f64 + 0.5, y as f64 + 0.5];
            if !ok(at) { continue }
            let (mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0);
            for j in y - 3..=y + 3 { for i in x - 3..=x + 3 {
                let k = j * w + i;
                let (gx, gy) = (v[k + 1] - v[k - 1], v[k + w] - v[k - w]);
                xx += gx * gx; xy += gx * gy; yy += gy * gy;
            } }
            let e = (xx + yy) / 2.0 - ((xx - yy).powi(2) / 4.0 + xy * xy).sqrt();
            let slot = best.entry((at[1] / cell) as usize * cols + (at[0] / cell) as usize).or_insert((0.0, at));
            if e > slot.0 { *slot = (e, at) }
        }
    }
    let top = best.values().map(|b| b.0).fold(0.0, f32::max);
    best.into_values().filter(|b| b.0 > (top * 0.001).max(40.0)).map(|b| b.1).collect()
}

/// The motion that fits the pairs best, by weighted least squares.
fn fit(model: Model, pairs: &[(P2, P2)], weight: &[f64]) -> Option<M3> {
    let sum: f64 = weight.iter().sum();
    if sum <= 0.0 { return None }
    let mean = |f: &dyn Fn(&(P2, P2)) -> f64| pairs.iter().zip(weight).map(|(p, w)| f(p) * w).sum::<f64>() / sum;
    let (ma, mb) = ([mean(&|p| p.0[0]), mean(&|p| p.0[1])], [mean(&|p| p.1[0]), mean(&|p| p.1[1])]);
    if model == Model::Shift { return Some([[1.0, 0.0, mb[0] - ma[0]], [0.0, 1.0, mb[1] - ma[1]], [0.0, 0.0, 1.0]]) }
    let ka = mean(&|p| (p.0[0] - ma[0]).hypot(p.0[1] - ma[1])).max(1e-9);
    let kb = mean(&|p| (p.1[0] - mb[0]).hypot(p.1[1] - mb[1])).max(1e-9);
    let unit = |p: &(P2, P2)| ([(p.0[0] - ma[0]) / ka, (p.0[1] - ma[1]) / ka], [(p.1[0] - mb[0]) / kb, (p.1[1] - mb[1]) / kb]);
    let m: M3 = if model == Model::Similar {
        let (mut re, mut im, mut size) = (0.0, 0.0, 0.0);
        for (p, w) in pairs.iter().zip(weight) {
            let (a, b) = unit(p);
            re += w * (a[0] * b[0] + a[1] * b[1]);
            im += w * (a[0] * b[1] - a[1] * b[0]);
            size += w * (a[0] * a[0] + a[1] * a[1]);
        }
        if size < 1e-9 { return None }
        [[re / size, -im / size, 0.0], [im / size, re / size, 0.0], [0.0, 0.0, 1.0]]
    } else {
        let mut m = [[0f64; 9]; 8];
        for (p, w) in pairs.iter().zip(weight) {
            let (a, b) = unit(p);
            for (row, v) in [([a[0], a[1], 1.0, 0.0, 0.0, 0.0, -a[0] * b[0], -a[1] * b[0]], b[0]), ([0.0, 0.0, 0.0, a[0], a[1], 1.0, -a[0] * b[1], -a[1] * b[1]], b[1])] {
                for i in 0..8 { for j in 0..8 { m[i][j] += w * row[i] * row[j] } m[i][8] += w * row[i] * v }
            }
        }
        for i in 0..8 {
            let top = (i..8).max_by(|a, b| m[*a][i].abs().total_cmp(&m[*b][i].abs()))?;
            m.swap(i, top);
            if m[i][i].abs() < 1e-9 { return None }
            let row = m[i];
            for (r, line) in m.iter_mut().enumerate().filter(|(r, _)| *r != i) {
                let k = line[i] / row[i];
                debug_assert!(r != i);
                for c in i..9 { line[c] -= k * row[c] }
            }
        }
        let v: [f64; 8] = std::array::from_fn(|i| m[i][8] / m[i][i]);
        [[v[0], v[1], v[2]], [v[3], v[4], v[5]], [v[6], v[7], 1.0]]
    };
    let out = by(&by(&[[kb, 0.0, mb[0]], [0.0, kb, mb[1]], [0.0, 0.0, 1.0]], &m), &[[1.0 / ka, 0.0, -ma[0] / ka], [0.0, 1.0 / ka, -ma[1] / ka], [0.0, 0.0, 1.0]]);
    out.as_flattened().iter().all(|v| v.is_finite()).then_some(out)
}

/// The motion most pairs agree on (RANSAC, Fischler and Bolles 1981), and which pairs those are.
fn agree(model: Model, pairs: &[(P2, P2)], tol: f64) -> Option<(M3, Vec<bool>)> {
    let miss = |m: &M3, p: &(P2, P2)| { let q = at(m, p.0); (q[0] - p.1[0]).hypot(q[1] - p.1[1]) };
    let k = model.few();
    if pairs.len() < k { return None }
    let mut seed = 7u32;
    let mut best: Option<(f64, M3)> = None;
    for _ in 0..300 {
        let mut pick = [pairs[0]; 4];
        for p in &mut pick[..k] { seed = pcg(seed); *p = pairs[seed as usize % pairs.len()] }
        let Some(m) = fit(model, &pick[..k], &[1.0; 4][..k]) else { continue };
        let cost = pairs.iter().map(|p| miss(&m, p).powi(2).min(tol * tol)).sum::<f64>();
        if cost.is_finite() && best.as_ref().is_none_or(|b| cost < b.0) { best = Some((cost, m)) }
    }
    let mut m = best?.1;
    for _ in 0..4 {
        let w: Vec<f64> = pairs.iter().map(|p| { let e = miss(&m, p) / tol; if e < 1.0 { (1.0 - e * e).powi(2) } else { 0.0 } }).collect();
        if w.iter().filter(|w| **w > 0.0).count() < k { return None }
        m = fit(model, pairs, &w)?;
    }
    let near = pairs.iter().map(|p| miss(&m, p) < tol).collect();
    Some((m, near))
}

/// Pixels of the mark with contrast, for one level of the picture.
struct Grain { p: P2, value: f32, slope: [f32; 2] }

fn grains(pic: &Pic, q: &[P2; 4], l: usize, hidden: impl Fn(P2) -> bool) -> Vec<Grain> {
    let (w, h, v) = &pic.0[l];
    let k = (1 << l) as f64;
    // The strongest of every part, so a faint edge counts as much as a bright one.
    let side = |i: usize| q.iter().fold((f64::MAX, f64::MIN), |a, p| (a.0.min(p[i]), a.1.max(p[i])));
    let (sx, sy) = (side(0), side(1));
    let cell = |p: P2, s: (f64, f64), i: usize| ((p[i] - s.0) / (s.1 - s.0) * 10.0).clamp(0.0, 9.0) as usize;
    let mut parts: Vec<Vec<Grain>> = (0..100).map(|_| vec![]).collect();
    for y in 1..h - 1 { for x in 1..w - 1 {
        let i = y * w + x;
        let slope = [(v[i + 1] - v[i - 1]) / 2.0, (v[i + w] - v[i - w]) / 2.0];
        if slope[0].hypot(slope[1]) < 2.0 { continue }
        let p = [(x as f64 + 0.5) * k, (y as f64 + 0.5) * k];
        if outside(q, p) < 2.0 * k && !hidden(p) { parts[cell(p, sy, 1) * 10 + cell(p, sx, 0)].push(Grain { p, value: v[i], slope }) }
    } }
    for p in &mut parts {
        p.sort_by(|a, b| b.slope[0].hypot(b.slope[1]).total_cmp(&a.slope[0].hypot(a.slope[1])));
        p.truncate(60);
    }
    parts.into_iter().flatten().collect()
}

/// Fits a whole surface at once, so edges count for the direction they do show (inverse compositional
/// alignment, Baker and Matthews 2004, with weights against things in front). Improves `m` and returns the share that fits.
fn align(model: Model, grains: &[Grain], l: usize, pic: &Pic, m: &mut M3, rounds: usize, hidden: &dyn Fn(P2) -> bool) -> f64 {
    if grains.len() < 30 { return 0.0 }
    let k = 0.5f64.powi(l as i32);
    let n = grains.len() as f64;
    let mid = [0, 1].map(|i| grains.iter().map(|g| g.p[i]).sum::<f64>() / n);
    let size = grains.iter().map(|g| (g.p[0] - mid[0]).hypot(g.p[1] - mid[1])).sum::<f64>() / n;
    let (to, back) = ([[1.0 / size, 0.0, -mid[0] / size], [0.0, 1.0 / size, -mid[1] / size], [0.0, 0.0, 1.0]], [[size, 0.0, mid[0]], [0.0, size, mid[1]], [0.0, 0.0, 1.0]]);
    let few = match model { Model::Shift => 2, Model::Similar => 4, Model::Plane => 8 };
    let (mut gain, mut lift) = (0.0, 0.0);
    let mut share = 0.0;
    let mut off = vec![0f64; grains.len()];
    let mut sum = [0f64; 10];
    for round in 0..=rounds {
        for (o, g) in off.iter_mut().zip(grains) {
            let q = at(m, g.p);
            *o = if pic.holds(q, 1.0) && !hidden(q) { f64::from(pic.get(l, q[0] * k, q[1] * k) - g.value) } else { f64::NAN };
        }
        // About how many pixels of this level a grain is off.
        let firm = |g: &Grain| f64::from(g.slope[0].hypot(g.slope[1])) + 2.0;
        let left = |o: f64, g: &Grain| (o - gain * f64::from(g.value - 128.0) - lift) / firm(g);
        let mut sizes: Vec<f64> = off.iter().zip(grains).map(|(o, g)| left(*o, g).abs()).filter(|o| o.is_finite()).collect();
        if sizes.len() < 30 { return 0.0 }
        // Faint grain fits everywhere, so it hardly counts.
        let trust = |g: &Grain| { let s = f64::from(g.slope[0].hypot(g.slope[1])).powi(2); s / (s + 16.0) };
        let (mut fits, mut all) = (0.0, 0.0);
        for (o, g) in off.iter().zip(grains).filter(|(o, _)| o.is_finite()) { let t = trust(g); all += t; if left(*o, g).abs() < 0.35 { fits += t } }
        share = fits / all;
        if round == rounds { break }
        let half = sizes.len() / 2;
        let soft = (2.0 * *sizes.select_nth_unstable_by(half, f64::total_cmp).1).max(0.15);
        let c = few + 2;
        let mut a = [[0f64; 11]; 10];
        for (o, g) in off.iter().zip(grains).filter(|(o, _)| o.is_finite()) {
            let weight = 1.0 / (1.0 + (left(*o, g) / soft).powi(2)).powi(2) * trust(g) / firm(g).powi(2);
            let (u, v) = ((g.p[0] - mid[0]) / size, (g.p[1] - mid[1]) / size);
            let (gx, gy) = (f64::from(g.slope[0]) * size * k, f64::from(g.slope[1]) * size * k);
            let mut row = [0f64; 10];
            match model {
                Model::Shift => row[..2].copy_from_slice(&[gx, gy]),
                Model::Similar => row[..4].copy_from_slice(&[gx * u + gy * v, gy * u - gx * v, gx, gy]),
                Model::Plane => row[..8].copy_from_slice(&[gx * u, gx * v, gx, gy * u, gy * v, gy, -(gx * u + gy * v) * u, -(gx * u + gy * v) * v]),
            }
            row[few] = f64::from(g.value - 128.0);
            row[few + 1] = 1.0;
            for i in 0..c { for j in 0..c { a[i][j] += weight * row[i] * row[j] } a[i][10] += weight * row[i] * o }
        }
        if model == Model::Plane {
            // A side that is covered could go anywhere. A weak pull keeps the shape near that of the frame before.
            let pull = 2e-3 * (a[2][2] + a[5][5]);
            for (p, sign) in [([0, 4], -1.0), ([1, 3], 1.0), ([6, 6], 0.0), ([7, 7], 0.0)] {
                let far = sum[p[0]] + sign * sum[p[1]];
                for (i, si) in [(p[0], 1.0), (p[1], sign)] {
                    for (j, sj) in [(p[0], 1.0), (p[1], sign)] { a[i][j] += pull * si * sj }
                    a[i][10] -= pull * si * far;
                }
            }
        }
        for (i, r) in a.iter_mut().enumerate().take(c) { r[i] *= 1.0 + 1e-6; r[i] += 1e-6 }
        for i in 0..c {
            let row = a[i];
            if row[i].abs() < 1e-12 { return 0.0 }
            for (_, line) in a[..c].iter_mut().enumerate().filter(|(r, _)| *r != i) { let k = line[i] / row[i]; for j in i..11 { line[j] -= k * row[j] } }
        }
        let d: [f64; 10] = std::array::from_fn(|i| if i < c { a[i][10] / a[i][i] } else { 0.0 });
        let step: M3 = match model {
            Model::Shift => [[1.0, 0.0, d[0]], [0.0, 1.0, d[1]], [0.0, 0.0, 1.0]],
            Model::Similar => [[1.0 + d[0], -d[1], d[2]], [d[1], 1.0 + d[0], d[3]], [0.0, 0.0, 1.0]],
            Model::Plane => [[1.0 + d[0], d[1], d[2]], [d[3], 1.0 + d[4], d[5]], [d[6], d[7], 1.0]],
        };
        (gain, lift) = (d[few], d[few + 1]);
        for (s, d) in sum.iter_mut().zip(d) { *s += d }
        let new = by(m, &by(&back, &by(&invert3(&step), &to)));
        if !new.as_flattened().iter().all(|v| v.is_finite()) || d[..few].iter().any(|d| d.abs() > 0.5) { return 0.0 }
        *m = new;
    }
    share
}

/// The picture that others are compared with, the way to it from the key frame, its points and its contrast.
struct Mark { pic: Rc<Pic>, way: M3, pts: Vec<P2>, grains: Vec<Vec<Grain>> }

#[derive(Clone)]
struct Follower<'a> { model: Model, region: Option<[P2; 4]>, hide: Option<(&'a Track, [f64; 2])>, mark: Rc<Mark>, first: Rc<Mark>, prev: Rc<Pic>, last: i64, way: M3, seen: bool }

impl<'a> Follower<'a> {
    fn hidden(&self, frame: i64, p: P2) -> bool {
        // A few pixels more, because patches have a width.
        self.hide.is_some_and(|(t, k)| outside(&t.quad(frame as f64).map(|q| [q[0] * k[0], q[1] * k[1]]), p) < f64::from(R))
    }

    fn mark(&self, pic: &Rc<Pic>, way: M3, frame: i64) -> Mark {
        let quad = self.region.map(|r| r.map(|p| at(&way, p)));
        let (w, h) = (pic.0[0].0 as f64, pic.0[0].1 as f64);
        let size = quad.map_or(w * h, |q| area(&q).abs());
        // The outline counts too: a blank screen has nothing else.
        let pts = corners(pic, |p| quad.is_none_or(|q| outside(&q, p) < 3.0) && !self.hidden(frame, p), size.min(w * h));
        // The camera has points enough.
        let grains = quad.map_or(vec![], |q| (0..pic.0.len().min(4)).map(|l| grains(pic, &q, l, |p| self.hidden(frame, p))).collect());
        Mark { pic: pic.clone(), way, pts, grains }
    }

    fn step(&mut self, pic: Pic, frame: i64) -> (M3, f64) {
        let pic = Rc::new(pic);
        let mut found = self.seek(&pic, frame, &self.mark.clone());
        if found.is_none() && self.region.is_some() {
            // Faces turn and clothes fold: compare with the last frame that was right. After a gap, with the first one.
            let other = if self.seen { Rc::new(self.mark(&self.prev, self.way, self.last)) } else { self.first.clone() };
            found = self.seek(&pic, frame, &other);
            if found.is_some() { self.mark = other }
        }
        self.prev = pic.clone();
        self.last = frame;
        self.seen = found.is_some();
        let Some((way, score, renew)) = found else { return (self.way, 0.0) };
        self.way = way;
        if renew {
            let new = self.mark(&pic, way, frame);
            if new.pts.len() >= self.model.need().max(self.mark.pts.len() / 4) || new.grains.first().is_some_and(|g| g.len() > 200) { self.mark = Rc::new(new) }
        }
        (way, score)
    }

    /// The way to `pic`, how sure that is, and whether it is time for a new mark.
    fn seek(&self, pic: &Rc<Pic>, frame: i64, mark: &Mark) -> Option<(M3, f64, bool)> {
        let old = by(&self.way, &invert3(&mark.way));
        let near = |m: &M3, p: P2| {
            // The local stretch of a motion, turned around.
            let (o, x, y) = (at(m, p), at(m, [p[0] + 1.0, p[1]]), at(m, [p[0], p[1] + 1.0]));
            let [a, c, b, d] = [x[0] - o[0], x[1] - o[1], y[0] - o[0], y[1] - o[1]];
            let det = a * d - b * c;
            (det.abs() > 0.05 && det.is_finite()).then(|| [[d / det, -b / det], [-c / det, a / det]])
        };
        // First from the previous picture, for large moves. After a gap, from the mark.
        let mut pairs = vec![];
        for p in &mark.pts {
            let start = at(&old, *p);
            let mut q = start;
            let (from, j) = if self.seen { (&self.prev, Some([[1.0, 0.0], [0.0, 1.0]])) } else { (&mark.pic, near(&old, *p)) };
            let Some(j) = j else { continue };
            let base = if self.seen { start } else { *p };
            if !pic.holds(start, -20.0) || !from.holds(base, 1.0) { continue }
            let mut alike = None;
            for l in (0..pic.0.len()).rev() { if let Some(a) = slide(from, base, j, pic, &mut q, l) { alike = Some(a) } else if l == 0 { alike = None } }
            if alike.is_some_and(|a| a > 0.6) && pic.holds(q, 2.0) { pairs.push((*p, q)) }
        }
        let first = agree(self.model, &pairs, 2.5);
        let steady = first.as_ref().map_or(0, |f| f.1.iter().filter(|n| **n).count());
        let guess = first.map_or(old, |f| f.0);
        // Then against the mark, so errors do not add up.
        let (mut pairs, mut alike, mut visible, mut there) = (vec![], vec![], 0, 0);
        for p in &mark.pts {
            let start = at(&guess, *p);
            if !pic.holds(start, 3.0) { continue }
            there += 1;
            if self.hidden(frame, start) { continue }
            visible += 1;
            let Some(j) = near(&guess, *p) else { continue };
            let mut q = start;
            if let Some(a) = slide(&mark.pic, *p, j, pic, &mut q, 0) && a > 0.7 && (q[0] - start[0]).hypot(q[1] - start[1]) < 5.0 { pairs.push((*p, q)); alike.push(a) }
        }
        let found = agree(self.model, &pairs, 1.2).map(|(m, near)| {
            let mut a: Vec<f64> = near.iter().zip(&alike).filter(|(n, _)| **n).map(|(_, a)| *a).collect();
            a.sort_by(f64::total_cmp);
            (m, a.len(), a.get(a.len() / 2).copied().unwrap_or(0.0))
        });
        let need = self.model.need();
        let part = if self.seen { 0.15 } else { 0.35 };
        let ok = found.filter(|f| f.1 >= need && f.1 as f64 >= part * f64::from(visible));
        let mut best = ok.map(|(m, n, alike)| (m, n as f64 / f64::from(visible), alike));
        if let Some(fine) = mark.grains.first() {
            let hidden = |p: P2| self.hidden(frame, p);
            let mut top = best.map_or((old, 0.0), |b| { let mut m = b.0; (b.0, align(self.model, fine, 0, pic, &mut m, 0, &hidden)) });
            for start in [Some(top.0), Some(old)].into_iter().flatten() {
                let mut m = start;
                for (l, g) in mark.grains.iter().enumerate().skip(1).rev() { let keep = m; if align(self.model, g, l, pic, &mut m, 8, &hidden) == 0.0 { m = keep } }
                let share = align(self.model, fine, 0, pic, &mut m, 10, &hidden);
                if share > top.1 + 0.02 { top = (m, share) }
            }
            best = (top.1 > if self.seen { 0.4 } else { 0.6 }).then_some((top.0, top.1, 1.0));
        }
        // No surface turns inside out or doubles in size from one frame to the next.
        let whole = |m: &M3| self.region.is_none_or(|r| {
            let (a, b) = (r.map(|p| at(&self.way, p)), r.map(|p| at(&by(m, &mark.way), p)));
            (0..4).all(|i| turn(&b, i) > 0.0) && (0.5..2.0).contains(&(area(&b) / area(&a)))
        });
        let (m, share, alike) = best.filter(|b| whole(&b.0))?;
        let grown = near(&m, [pic.0[0].0 as f64 / 2.0, pic.0[0].1 as f64 / 2.0]).map_or(1.0, |j| (j[0][0] * j[1][1] - j[0][1] * j[1][0]).abs().sqrt());
        // A new mark when the old one has another size or has left the picture. Not when something merely covers it.
        let worn = mark.grains.is_empty() && share < 0.5 && steady as f64 > 0.7 * f64::from(visible);
        let renew = (mark.grains.is_empty() || share > 0.7) && (!(0.7..1.4).contains(&grown) || there < mark.pts.len() / 2) || worn;
        Some((by(&m, &mark.way), (share.sqrt() * alike).clamp(0.01, 1.0), renew))
    }
}

/// Follows `region`, or the whole picture for the camera, from frame `key` to both ends of the video.
pub fn track(v: &Video, key: i64, region: Option<[P2; 4]>, model: Model, hide: Option<&Track>) -> Result<Track, String> {
    let k = (LOOK / v.w.max(v.h) as f64).min(1.0);
    let small = [(v.w as f64 * k).round().max(16.0) as usize, (v.h as f64 * k).round().max(16.0) as usize];
    let k = [small[0] as f64 / v.w as f64, small[1] as f64 / v.h as f64];
    let pic = |b: &[u8]| Pic::new(small[0], small[1], b);
    let mut start: Option<Follower> = None;
    let mut run: Option<Follower> = None;
    let (mut after, mut before) = (vec![], vec![]);
    v.each(key, i64::MAX, small, "gray", |n, b| {
        if n >= MAX_VIDEO { return Err(format!("the video is longer than {MAX_VIDEO} frames")) }
        let p = pic(b);
        if let Some(f) = &mut run { after.push(f.step(p, n)); return Ok(()) }
        let p = Rc::new(p);
        let empty = Rc::new(Mark { pic: p.clone(), way: ID, pts: vec![], grains: vec![] });
        let mut f = Follower { model, region: region.map(|r| r.map(|p| [p[0] * k[0], p[1] * k[1]])), hide: hide.map(|t| (t, k)), mark: empty.clone(), first: empty, prev: p.clone(), last: n, way: ID, seen: true };
        f.mark = Rc::new(f.mark(&p, ID, n));
        f.first = f.mark.clone();
        let need = model.need();
        if f.mark.pts.len() < need && f.mark.grains.first().is_none_or(|g| g.len() < 100) { return Err(format!("only {} points to hold on to in the first picture; take a larger box or one with more texture", f.mark.pts.len())) }
        if let (Model::Plane, Some(q)) = (model, &f.region) {
            let span = |v: &[P2], k: usize| v.iter().map(|p| p[k]).fold(f64::MIN, f64::max) - v.iter().map(|p| p[k]).fold(f64::MAX, f64::min);
            if (0..2).any(|i| span(&f.mark.pts, i) < 0.4 * span(q, i)) { return Err("the points to hold on to sit in one part of the box; take a larger box, or --model similar".into()) }
        }
        start = Some(f.clone());
        run = Some(f);
        after.push((ID, 1.0));
        Ok(())
    })?;
    let mut f = start.ok_or(format!("the video has no frame {key}"))?;
    // Backwards in pieces, because video can only be read forwards.
    let mut end = key;
    while end > 0 {
        let from = (end - 24).max(0);
        let mut piece = vec![];
        v.each(from, end, small, "gray", |_, b| { piece.push(b.to_vec()); Ok(()) })?;
        if piece.is_empty() { return Err(format!("cannot read frame {from} of the video")) }
        for (i, b) in piece.iter().enumerate().rev() { before.push(f.step(pic(b), from + i as i64)) }
        end = from;
    }
    before.reverse();
    let mut all = before;
    let key = all.len() as i64;
    all.extend(after);
    // Gaps are bridged in a straight line.
    let good: Vec<usize> = (0..all.len()).filter(|i| all[*i].1 > 0.0).collect();
    for g in good.windows(2) {
        for i in g[0] + 1..g[1] { all[i].0 = lerp(&all[g[0]].0, &all[g[1]].0, (i - g[0]) as f64 / (g[1] - g[0]) as f64) }
    }
    let big = |m: &M3| by(&by(&[[1.0 / k[0], 0.0, 0.0], [0.0, 1.0 / k[1], 0.0], [0.0, 0.0, 1.0]], m), &[[k[0], 0.0, 0.0], [0.0, k[1], 0.0], [0.0, 0.0, 1.0]]);
    let (w, h) = (v.w as f64, v.h as f64);
    Ok(Track {
        size: [v.w, v.h], fps: v.fps, key, region: region.unwrap_or([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]]), camera: region.is_none(),
        way: all.iter().map(|a| big(&a.0)).collect(), score: all.iter().map(|a| a.1).collect(),
    })
}

/// A calmer camera for the frames `used`: for every frame of the track the way from the picture to its steady place.
/// It zooms in just enough to hide the edges. When that would take more than `most`, it steadies less.
pub fn steady(t: &Track, used: [usize; 2], smooth: f64, most: f64, lock: bool) -> Vec<M3> {
    let (w, h) = (t.size[0] as f64, t.size[1] as f64);
    let n = t.way.len();
    let (from, to) = (used[0].min(n - 1), used[1].min(n - 1));
    let mut strength = 1.0;
    let mut out = vec![ID; n];
    for round in 0..12 {
        let sigma = (smooth * strength).max(1e-3);
        let reach = (3.0 * sigma).ceil() as usize;
        for (i, out) in out.iter_mut().enumerate().take(to + 1).skip(from) {
            let back = invert3(&t.way[i]);
            if lock { *out = lerp(&ID, &by(&t.way[from], &back), strength); continue }
            let (mut m, mut sum) = ([[0.0; 3]; 3], 0.0);
            for (j, way) in t.way.iter().enumerate().take((i + reach).min(to) + 1).skip(i.saturating_sub(reach).max(from)) {
                let g = (-0.5 * ((j as f64 - i as f64) / sigma).powi(2)).exp();
                let rel = by(way, &back);
                for r in 0..3 { for c in 0..3 { m[r][c] += g * rel[r][c] } }
                sum += g;
            }
            *out = m.map(|r| r.map(|v| v / sum));
        }
        let zoom = |z: f64| [[z, 0.0, w / 2.0 * (1.0 - z)], [0.0, z, h / 2.0 * (1.0 - z)], [0.0, 0.0, 1.0]];
        let covers = |z: f64| out[from..=to].iter().all(|m| {
            let back = invert3(&by(&zoom(z), m));
            [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]].iter().all(|p| { let q = at(&back, *p); q[0] >= -0.01 && q[1] >= -0.01 && q[0] <= w + 0.01 && q[1] <= h + 0.01 })
        });
        if !covers(most) && round < 11 { strength *= 0.7; continue }
        let (mut lo, mut hi) = (1.0, most);
        for _ in 0..24 { let z = (lo + hi) / 2.0; if covers(z) { hi = z } else { lo = z } }
        for m in &mut out[from..=to] { *m = by(&zoom(hi), m) }
        break;
    }
    for i in 0..from { out[i] = out[from] }
    for i in to + 1..n { out[i] = out[to] }
    out
}

type Rgbw = [f32; 4];

/// Fills cells of weight 0 smoothly from the others (push-pull, Gortler et al. 1996). Colors are multiplied by their weight.
fn spread(v: &mut [Rgbw], w: usize, h: usize) {
    if w.min(h) < 2 && w.max(h) < 3 { return }
    let (hw, hh) = (w.div_ceil(2), h.div_ceil(2));
    let mut half = vec![[0f32; 4]; hw * hh];
    for (i, c) in v.iter().enumerate() { let o = &mut half[i / w / 2 * hw + i % w / 2]; for k in 0..4 { o[k] += c[k] } }
    for c in &mut half { if c[3] > 1.0 { *c = c.map(|v| v / c[3]) } }
    spread(&mut half, hw, hh);
    for (i, c) in v.iter_mut().enumerate().filter(|(_, c)| c[3] < 1.0) {
        let (x, y) = (((i % w) as f32 - 0.5) / 2.0, ((i / w) as f32 - 0.5) / 2.0);
        let (a, b) = (x - x.floor(), y - y.floor());
        let get = |dx: i32, dy: i32| half[(y.floor() as i32 + dy).clamp(0, hh as i32 - 1) as usize * hw + (x.floor() as i32 + dx).clamp(0, hw as i32 - 1) as usize];
        let mut s = [0f32; 4];
        for (q, k) in [(get(0, 0), (1.0 - a) * (1.0 - b)), (get(1, 0), a * (1.0 - b)), (get(0, 1), (1.0 - a) * b), (get(1, 1), a * b)] { for i in 0..4 { s[i] += q[i] * k } }
        let k = (1.0 - c[3]) / s[3].max(1e-6);
        for i in 0..4 { c[i] += s[i] * k }
    }
}

pub struct Removal<'a> { pub object: &'a Track, pub camera: &'a Track, pub grow: f64, pub feather: f64, pub copy: Option<P2> }

/// Writes the video without the object. The hole is filled with what other frames show there, or with a copy from
/// beside it, matched in brightness and color at the edge. Returns the share of the hole that no frame shows.
pub fn remove(v: &Video, o: &Removal, mut write: impl FnMut(&[u8]) -> Result<(), String>) -> Result<f64, String> {
    const EDGE: f64 = 12.0;
    let (w, h) = (v.w, v.h);
    let reach = o.grow + o.feather + EDGE;
    let cam = |f: i64| o.camera.at(f as f64);
    let inside = |p: P2| p[0] >= 1.0 && p[1] >= 1.0 && p[0] <= w as f64 - 1.0 && p[1] <= h as f64 - 1.0;
    let last = o.object.way.len() as i64;
    // Pixels of `frame` within `reach` of the object.
    let block = |frame: i64| {
        let q = o.object.quad(frame as f64);
        let span = |k: usize, max: usize| {
            let (lo, hi) = q.iter().fold((f64::MAX, f64::MIN), |a, p| (a.0.min(p[k]), a.1.max(p[k])));
            ((lo - reach).floor().clamp(0.0, max as f64) as usize, (hi + reach).ceil().clamp(0.0, max as f64) as usize)
        };
        (q, span(0, w), span(1, h))
    };
    // The background as the key frame of the camera track sees it, only as large as the object ever covers.
    let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
    for f in 0..last {
        let (_, (x0, x1), (y0, y1)) = block(f);
        if x0 >= x1 || y0 >= y1 { continue }
        let back = invert3(&cam(f));
        for p in [[x0, y0], [x1, y0], [x1, y1], [x0, y1]] {
            let q = at(&back, p.map(|v| v as f64));
            for k in 0..2 { lo[k] = lo[k].min(q[k].floor() - 2.0); hi[k] = hi[k].max(q[k].ceil() + 2.0) }
        }
    }
    let (pw, ph) = ((hi[0] - lo[0]).max(1.0), (hi[1] - lo[1]).max(1.0));
    if o.copy.is_none() && !(pw * ph).is_finite() || o.copy.is_none() && pw * ph > 24e6 { return Err("the camera moves too much for one background; use --copy, or cut the video into shots".into()) }
    let (pw, ph) = (pw as usize, ph as usize);
    let mut plate: Vec<Rgbw> = vec![];
    if o.copy.is_none() && lo[0] < hi[0] {
        let most = (600_000_000 / (pw * ph * 3)).clamp(5, 31);
        let step = (last as usize).div_ceil(most).max(1) as i64;
        let mut seen = vec![0u8; pw * ph * 3 * most];
        let mut count = vec![0u8; pw * ph];
        v.each(0, last, [w, h], "rgba", |f, b| {
            if f % step != 0 || o.camera.score.get(f as usize).is_none_or(|s| *s <= 0.0) { return Ok(()) }
            let (m, q) = (cam(f), o.object.quad(f as f64));
            for (i, n) in count.iter_mut().enumerate() {
                let p = at(&m, [lo[0] + (i % pw) as f64 + 0.5, lo[1] + (i / pw) as f64 + 0.5]);
                if !inside(p) || outside(&q, p) < o.grow || usize::from(*n) >= most { continue }
                let c = sample(b, w, h, p);
                for k in 0..3 { seen[(i * most + usize::from(*n)) * 3 + k] = c[k].round() as u8 }
                *n += 1;
            }
            Ok(())
        })?;
        plate = count.iter().enumerate().map(|(i, n)| {
            let n = usize::from(*n);
            if n == 0 { return [0.0; 4] }
            // The middle value ignores whatever passes by.
            let c: [f32; 3] = std::array::from_fn(|k| {
                let mut v: Vec<u8> = (0..n).map(|j| seen[(i * most + j) * 3 + k]).collect();
                v.sort_unstable();
                (f32::from(v[(n - 1) / 2]) + f32::from(v[n / 2])) / 2.0
            });
            [c[0], c[1], c[2], 1.0]
        }).collect();
    }
    let known: Vec<bool> = plate.iter().map(|c| c[3] > 0.0).collect();
    if !plate.is_empty() { spread(&mut plate, pw, ph) }
    let (mut hole, mut guessed) = (0usize, 0usize);
    v.each(0, i64::MAX, [w, h], "rgba", |f, b| {
        let mut b = b.to_vec();
        let (q, (x0, x1), (y0, y1)) = block(f);
        let (bw, bh) = (x1.saturating_sub(x0), y1.saturating_sub(y0));
        if f < last && bw > 0 && bh > 0 {
            let back = invert3(&cam(f));
            let shift = o.copy.map(|c| by(&cam(f), &by(&[[1.0, 0.0, c[0]], [0.0, 1.0, c[1]], [0.0, 0.0, 1.0]], &back)));
            let mut donor = vec![[0f32; 4]; bw * bh];
            let mut diff = vec![[0f32; 4]; bw * bh];
            let mut far = vec![0f64; bw * bh];
            for i in 0..bw * bh {
                let (x, y) = (x0 + i % bw, y0 + i / bw);
                let p = [x as f64 + 0.5, y as f64 + 0.5];
                far[i] = outside(&q, p);
                if far[i] > reach { continue }
                let d = if let Some(m) = &shift {
                    let s = at(m, p);
                    if inside(s) && outside(&q, s) > o.grow { sample(&b, w, h, s) } else { if far[i] < o.grow { guessed += 1 } [0.0; 4] }
                } else {
                    let s = at(&back, p);
                    let s = [s[0] - lo[0], s[1] - lo[1]];
                    let j = (s[1].max(0.0) as usize).min(ph - 1) * pw + (s[0].max(0.0) as usize).min(pw - 1);
                    if far[i] < o.grow && !known[j] { guessed += 1 }
                    soft(&plate, pw, ph, s)
                };
                if far[i] < o.grow { hole += 1 }
                donor[i] = d;
                if far[i] >= o.grow + o.feather && d[3] > 0.0 {
                    let c = &b[(y * w + x) * 4..];
                    diff[i] = [f32::from(c[0]) - d[0], f32::from(c[1]) - d[1], f32::from(c[2]) - d[2], 1.0];
                }
            }
            if shift.is_some() { spread(&mut donor, bw, bh) }
            spread(&mut diff, bw, bh);
            for i in 0..bw * bh {
                let a = ((o.grow + o.feather - far[i]) / o.feather.max(1e-6)).clamp(0.0, 1.0) as f32;
                if a <= 0.0 { continue }
                let c = &mut b[((y0 + i / bw) * w + x0 + i % bw) * 4..][..3];
                for k in 0..3 { c[k] = (f32::from(c[k]) + (donor[i][k] + diff[i][k] - f32::from(c[k])) * a).round().clamp(0.0, 255.0) as u8 }
            }
        }
        write(&b)
    })?;
    Ok(guessed as f64 / hole.max(1) as f64)
}

fn sample(b: &[u8], w: usize, h: usize, p: P2) -> Rgbw {
    let (x, y) = ((p[0] - 0.5).clamp(0.0, w as f64 - 1.0), (p[1] - 0.5).clamp(0.0, h as f64 - 1.0));
    let (i, j) = (x as usize, y as usize);
    let (i1, j1) = ((i + 1).min(w - 1), (j + 1).min(h - 1));
    let (a, c) = (x.fract() as f32, y.fract() as f32);
    let get = |i: usize, j: usize, k: usize| f32::from(b[(j * w + i) * 4 + k]);
    let m = |k| (get(i, j, k) * (1.0 - a) + get(i1, j, k) * a) * (1.0 - c) + (get(i, j1, k) * (1.0 - a) + get(i1, j1, k) * a) * c;
    [m(0), m(1), m(2), 1.0]
}

fn soft(v: &[Rgbw], w: usize, h: usize, p: P2) -> Rgbw {
    let (x, y) = ((p[0] - 0.5).clamp(0.0, w as f64 - 1.0), (p[1] - 0.5).clamp(0.0, h as f64 - 1.0));
    let (i, j) = (x as usize, y as usize);
    let (i1, j1) = ((i + 1).min(w - 1), (j + 1).min(h - 1));
    let (a, c) = (x.fract() as f32, y.fract() as f32);
    std::array::from_fn(|k| (v[j * w + i][k] * (1.0 - a) + v[j * w + i1][k] * a) * (1.0 - c) + (v[j1 * w + i][k] * (1.0 - a) + v[j1 * w + i1][k] * a) * c)
}
