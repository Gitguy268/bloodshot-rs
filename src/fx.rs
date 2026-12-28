//! Clip effects on premultiplied linear planes. The math follows Bloodshot's CPU reference (MIT).
use crate::draw::{Mat, P2, Plane, Px, add, luma, mix, over, scale};
use crate::film::{Fx, srgb_decode, srgb_encode};

fn unit(v: f32) -> f32 { v.clamp(0.0, 1.0) }
fn smooth(d: f32, width: f32) -> f32 {
    if width <= 0.0 { return f32::from(d > 0.0) }
    let x = unit(d / width);
    x * x * (3.0 - 2.0 * x)
}
fn hi(c: Px) -> f32 { c[0].max(c[1]).max(c[2]) }
fn lo(c: Px) -> f32 { c[0].min(c[1]).min(c[2]) }
fn rgb(c: Px, f: impl Fn(f32) -> f32) -> Px { [f(c[0]), f(c[1]), f(c[2]), c[3]] }
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }

fn each(p: &mut Plane, f: impl Fn(usize, usize, Px) -> Px) {
    let w = p.w;
    for (i, c) in p.v.iter_mut().enumerate() { *c = f(i % w, i / w, *c) }
}

pub fn blur(p: &mut Plane, sigma: f32, clamp: bool) {
    if sigma < 0.05 { return }
    let r = (3.0 * sigma).ceil() as usize;
    let mut k: Vec<f32> = (0..=r).map(|i| (-0.5 * (i * i) as f32 / (sigma * sigma)).exp()).collect();
    let mass = 2.0 * k.iter().sum::<f32>() - k[0];
    k.iter_mut().for_each(|v| *v /= mass);
    let (w, h) = (p.w, p.h);
    let mut line = vec![[0f32; 4]; w + 2 * r];
    for row in p.v.chunks_mut(w) {
        line[r..r + w].copy_from_slice(row);
        let (a, b) = if clamp { (row[0], row[w - 1]) } else { ([0.0; 4], [0.0; 4]) };
        line[..r].fill(a);
        line[r + w..].fill(b);
        for (x, out) in row.iter_mut().enumerate() {
            let mut c = scale(line[x + r], k[0]);
            for (j, k) in k.iter().enumerate().skip(1) {
                let (a, b) = (line[x + r - j], line[x + r + j]);
                for i in 0..4 { c[i] += (a[i] + b[i]) * k }
            }
            *out = c;
        }
    }
    let src = p.v.clone();
    let get = |y: i64| -> Option<&[Px]> {
        if !clamp && (y < 0 || y >= h as i64) { return None }
        Some(&src[y.clamp(0, h as i64 - 1) as usize * w..][..w])
    };
    for (y, out) in p.v.chunks_mut(w).enumerate() {
        out.iter_mut().for_each(|c| *c = scale(*c, k[0]));
        for (j, k) in k.iter().enumerate().skip(1) {
            for row in [get(y as i64 - j as i64), get(y as i64 + j as i64)].into_iter().flatten() {
                for (o, s) in out.iter_mut().zip(row) { for i in 0..4 { o[i] += s[i] * k } }
            }
        }
    }
}

/// Reach along a line: every pixel center crossing is integrated exactly.
fn directional(p: &mut Plane, length: f64, angle: f64, bias: f64, clamp: bool) {
    if length <= 0.0 { return }
    let (dy, dx) = angle.to_radians().sin_cos();
    let clean = |v: f64| if v.abs() < 1e-12 { 0.0 } else { v };
    let (dx, dy) = (clean(dx), clean(dy));
    let (begin, end) = (-0.5 * length * (1.0 + bias), 0.5 * length * (1.0 - bias));
    let mut cuts = vec![begin, end];
    for s in [dx, dy] {
        if s != 0.0 { cuts.extend((-161..=161).map(|i| i as f64 / s).filter(|t| *t > begin && *t < end)) }
    }
    cuts.sort_by(f64::total_cmp);
    let mut taps: Vec<(i64, i64, f32)> = vec![];
    for c in cuts.windows(2) {
        let (dt, mid) = (c[1] - c[0], (c[0] + c[1]) * 0.5);
        let (px, py) = (dx * mid, dy * mid);
        let (x, y) = (px.floor(), py.floor());
        let (f, g, k, m) = (px - x, py - y, dx * dy * dt * dt / 12.0, dt / length);
        let (x, y) = (x as i64, y as i64);
        for (x, y, v) in [
            (x, y, (1.0 - f) * (1.0 - g) + k), (x + 1, y, f * (1.0 - g) - k),
            (x, y + 1, (1.0 - f) * g - k), (x + 1, y + 1, f * g + k),
        ] {
            let v = (v * m) as f32;
            if v <= 0.0 { continue }
            match taps.iter_mut().find(|t| t.0 == x && t.1 == y) { Some(t) => t.2 += v, None => taps.push((x, y, v)) }
        }
    }
    let src = p.clone();
    let (w, h) = (p.w as i64, p.h as i64);
    for (i, out) in p.v.iter_mut().enumerate() {
        let (x, y) = (i as i64 % w, i as i64 / w);
        let mut c = [0.0; 4];
        for t in &taps {
            let (sx, sy) = (x + t.0, y + t.1);
            if clamp || (sx >= 0 && sy >= 0 && sx < w && sy < h) { c = add(c, scale(src.at(sx, sy), t.2)) }
        }
        *out = c;
    }
}

/// Grows or shrinks alpha within a disc; new area takes the color of the pixel it came from.
fn choke(p: &mut Plane, amount: f32) {
    let r = amount.abs();
    if r == 0.0 { return }
    let grow = amount < 0.0;
    let (rad, inner) = (r.ceil() as i64, r.floor() as i64);
    let src = p.clone();
    let w = p.w as i64;
    // Rows of the disc, nearest first, with whether they fall in the inner one.
    let taps: Vec<(i64, i64, bool)> = (-rad..=rad).flat_map(|y| (-rad..=rad).map(move |x| (x, y)))
        .filter(|(x, y)| x * x + y * y <= rad * rad && (*x, *y) != (0, 0))
        .map(|(x, y)| (x, y, x * x + y * y <= inner * inner)).collect();
    let beats = |a: f32, b: f32| if grow { a > b } else { a < b };
    for (i, out) in p.v.iter_mut().enumerate() {
        let (x, y) = (i as i64 % w, i as i64 / w);
        let c = *out;
        let (mut a, mut b) = (c, c);
        for t in &taps {
            let v = src.at(x + t.0, y + t.1);
            if t.2 && beats(v[3], a[3]) { a = v }
            if beats(v[3], b[3]) { b = v }
        }
        *out = mix(cover(c, a[3], a), cover(c, b[3], b), if inner == rad { 0.0 } else { r.fract() });
    }
}

fn cover(c: Px, alpha: f32, donor: Px) -> Px {
    if c[3] == alpha { return c }
    if alpha <= 0.0 { return [0.0; 4] }
    let mut o = if alpha < c[3] { scale(c, alpha / c[3]) } else { add(c, scale(donor, (alpha - c[3]) / donor[3].max(1e-20))) };
    o[3] = alpha;
    o
}

fn feather(p: &mut Plane, amount: f32, protect: f32) {
    if amount <= 0.0 { return }
    let sigma = 0.5 * amount.max(1.0);
    let rad = (3.0 * sigma).ceil() as i64;
    let tail = (-4.5f32).exp();
    let taps: Vec<(i64, i64, f32)> = (-rad..=rad).flat_map(|y| (-rad..=rad).map(move |x| (x, y))).filter_map(|(x, y)| {
        let d = (x * x + y * y) as f32;
        let k = ((-0.5 * d / (sigma * sigma)).exp() - tail) / (1.0 - tail);
        (d > 0.0 && k > 0.0).then_some((x, y, k))
    }).collect();
    let src = p.clone();
    let w = p.w as i64;
    for (i, out) in p.v.iter_mut().enumerate() {
        let (x, y) = (i as i64 % w, i as i64 / w);
        let c = *out;
        let (mut mass, mut change, mut donor) = (1.0, 0.0, [0.0; 4]);
        for t in &taps {
            let v = src.at(x + t.0, y + t.1);
            let d = v[3] - c[3];
            let range = 1.0 - protect * d * d;
            let k = t.2 * range * range;
            mass += k;
            change += k * d;
            if d > 0.0 { donor = add(donor, scale(v, k)) }
        }
        *out = cover(c, unit(c[3] + amount.min(1.0) * change / mass), donor);
    }
}

struct Glow { threshold: f32, knee: f32, tint: Px, radius: f32, decay: f32, intensity: f32, falloff: f32, mix: f32 }

struct Luma { w: usize, h: usize, v: Vec<f32> }
const TAPS: [f32; 7] = [1.0, 6.0, 15.0, 20.0, 15.0, 6.0, 1.0];

/// Binomial pyramid of the bright parts, laid back over the untouched picture.
fn glow(p: &mut Plane, g: &Glow) {
    let octaves = 0.5 * (1.0 + g.radius * g.radius * 0.25).log2();
    let mut tint = g.tint.map(unit);
    tint[3] = 0.0;
    let peak = hi(tint);
    tint[3] = peak;
    let tint = scale(tint, unit(g.tint[3]));
    if octaves <= 0.0 || tint[3] <= 0.0 || g.intensity <= 0.0 { return }
    let gain = g.intensity * octaves.min(1.0);
    let knee = g.knee.min(g.threshold);
    let bright = p.v.iter().map(|c| {
        let d = c[3].min(hi(*c)) - c[3] * g.threshold;
        let k = c[3] * knee;
        let t = (d + k).clamp(0.0, 2.0 * k);
        d.max(t * t / (4.0 * k).max(1e-20))
    }).collect();
    let mut grid = vec![Luma { w: p.w, h: p.h, v: bright }];
    // Every level keeps a border so light can leave the frame and come back.
    let pad = [(p.w / 24).min(4), (p.h / 24).min(4)];
    let border = |n: usize| if n == 0 { [2 * pad[0], 2 * pad[1]] } else { pad };
    let (mut w, mut h) = (p.w, p.h);
    let mut weights = vec![];
    let (mut energy, ratio) = (1.0, (1.0 - 2.0 * unit(g.decay)).exp2());
    while grid.len() <= 8 && ((grid.len() - 1) as f32) < octaves {
        let n = grid.len() - 1;
        (w, h) = (w.div_ceil(2), h.div_ceil(2));
        let (cw, ch) = (w + 2 * pad[0], h + 2 * pad[1]);
        let fine = &grid[n];
        let [px, py] = border(n);
        let mut rows = vec![0f32; cw * fine.h];
        for (out, src) in rows.chunks_mut(cw).zip(fine.v.chunks(fine.w)) {
            for (i, o) in out.iter_mut().enumerate() {
                for (k, t) in TAPS.iter().enumerate() {
                    if let Some(v) = (2 * i + k).checked_sub(px + 3).and_then(|j| src.get(j)) { *o += t * v }
                }
            }
        }
        let mut coarse = vec![0f32; cw * ch];
        for (y, out) in coarse.chunks_mut(cw).enumerate() {
            for (k, t) in TAPS.iter().enumerate() {
                let Some(j) = (2 * y + k).checked_sub(py + 3).filter(|j| *j < fine.h) else { continue };
                for (o, v) in out.iter_mut().zip(&rows[j * cw..]) { *o += t / 4096.0 * v }
            }
        }
        weights.push(energy * (octaves - n as f32).min(1.0));
        energy *= ratio;
        grid.push(Luma { w: cw, h: ch, v: coarse });
        if w == 1 && h == 1 { break }
    }
    let expand = |s: &Luma, x: usize, y: usize| {
        const K: [[f32; 4]; 2] = [[6.0, 20.0, 6.0, 0.0], [1.0, 15.0, 15.0, 1.0]];
        let mut sum = 0.0;
        for (j, ky) in K[y & 1].iter().enumerate() {
            let Some(r) = (y / 2 + j).checked_sub(1).filter(|r| *r < s.h) else { continue };
            for (i, kx) in K[x & 1].iter().enumerate() {
                if let Some(t) = (x / 2 + i).checked_sub(1).filter(|t| *t < s.w) { sum += s.v[r * s.w + t] * kx * ky }
            }
        }
        sum / 1024.0
    };
    let mut total = 0.0;
    for n in (1..weights.len()).rev() {
        total += weights[n];
        let k = total / (total + weights[n - 1]);
        let Some(coarse) = grid.pop() else { return };
        let fine = &mut grid[n];
        for (i, v) in fine.v.iter_mut().enumerate() {
            *v += (expand(&coarse, i % fine.w + pad[0], i / fine.w + pad[1]) - *v) * k;
        }
    }
    let coarse = &grid[1];
    let w = p.w;
    for (i, c) in p.v.iter_mut().enumerate() {
        let light = gain * expand(coarse, i % w + 2 * pad[0], i / w + 2 * pad[1]);
        if light <= 0.0 { continue }
        let k = (light / (1.0 + light)).powf(g.falloff);
        let dry = rgb(*c, |v| v.clamp(0.0, c[3]));
        *c = mix(*c, std::array::from_fn(|i| dry[i] + (1.0 - dry[i]) * tint[i] * k), g.mix);
    }
}

fn box_sdf(x: f32, y: f32, w: f32, h: f32, r: f32) -> f32 {
    let (x, y) = (x.abs() - w + r, y.abs() - h + r);
    x.max(0.0).hypot(y.max(0.0)) + x.max(y).min(0.0) - r
}

fn ellipse_sdf(mut x: f32, mut y: f32, mut a: f32, mut b: f32, reach: f32) -> f32 {
    if a == b { return x.hypot(y) - a }
    if a < b { (a, b, x, y) = (b, a, y, x) }
    let near = (x * (b / a)).hypot(y) - b;
    if near.abs() >= reach { return near }
    let k = (a - b) * (a + b);
    let (l, u, v) = (a * x - k, a * x + k, b * y);
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..23 {
        let t: f32 = (lo + hi) * 0.5;
        if 2.0 * t * (l + t * t * u) < v * (1.0 - t * t * t * t) { lo = t } else { hi = t }
    }
    let t = (lo + hi) * 0.5;
    (x - a * (1.0 - t * t) / (1.0 + t * t)).hypot(y - 2.0 * b * t / (1.0 + t * t)).copysign(near)
}

pub fn pcg(v: u32) -> u32 {
    let v = v.wrapping_mul(747796405).wrapping_add(2891336453);
    let u = (v ^ (v >> ((v >> 28) + 4))).wrapping_mul(277803737);
    (u >> 22) ^ u
}
const HX: u32 = 0x9e3779b1;
const HY: u32 = 0x85ebca77;
const HZ: u32 = 0xc2b2ae3d;

/// Smooth noise in -1..1 with up to eight octaves.
pub fn fbm(mut p: [f32; 3], seed: u32, count: u32) -> f32 {
    let knot = |i: u32| (pcg(seed ^ i) >> 8) as f32 / 8388608.0 - 1.0;
    let (mut sum, mut weight, mut amp) = (0.0, 0.0, 1.0);
    for _ in 0..count {
        let cell = p.map(f32::floor);
        let t: [f32; 3] = std::array::from_fn(|i| { let f = p[i] - cell[i]; f * f * f * (f * (f * 6.0 - 15.0) + 10.0) });
        let k = cell.map(|c| c as i64 as u32);
        let h = k[0].wrapping_mul(HX).wrapping_add(k[1].wrapping_mul(HY)).wrapping_add(k[2].wrapping_mul(HZ));
        let sheet = |h: u32| {
            let row = |h: u32| { let a = knot(h); a + (knot(h.wrapping_add(HX)) - a) * t[0] };
            let a = row(h);
            a + (row(h.wrapping_add(HY)) - a) * t[1]
        };
        let mut v = sheet(h);
        if t[2] != 0.0 { v += (sheet(h.wrapping_add(HZ)) - v) * t[2] }
        sum += amp * v;
        weight += amp;
        amp *= 0.5;
        p = p.map(|v| v * 2.0);
    }
    if weight > 0.0 { sum / weight } else { 0.0 }
}

fn emulsion(x: f32, y: f32, seed: u32) -> [f32; 3] {
    let (i, j) = (x.floor(), y.floor());
    let (x, y) = (x - i, y - j);
    let h = (i as i64 as u32).wrapping_mul(HX).wrapping_add((j as i64 as u32).wrapping_mul(HY));
    let grain = |h: u32| -> [f32; 3] {
        let (a, b) = (pcg(seed ^ h), pcg(seed ^ 0x6c8e9cf5 ^ h));
        std::array::from_fn(|k| ((a >> (10 * k) & 1023) as f32 - (b >> (10 * k) & 1023) as f32) * 0.002392081)
    };
    let (a, b, c, d) = (grain(h), grain(h.wrapping_add(HX)), grain(h.wrapping_add(HY)), grain(h.wrapping_add(HY).wrapping_add(HX)));
    let norm = ((1.0 - 2.0 * x * (1.0 - x)) * (1.0 - 2.0 * y * (1.0 - y))).sqrt();
    std::array::from_fn(|k| ((1.0 - y) * ((1.0 - x) * a[k] + x * b[k]) + y * ((1.0 - x) * c[k] + x * d[k])) / norm)
}

pub type M3 = [[f64; 3]; 3];
pub fn mul3(m: &M3, v: [f64; 3]) -> [f64; 3] { m.map(|r| r[0] * v[0] + r[1] * v[1] + r[2] * v[2]) }

/// Gains in a cone space for a new white point; 6500 K without tint changes nothing.
fn white_balance(kelvin: f64, tint: f64) -> impl Fn([f64; 3]) -> [f64; 3] {
    const TO: M3 = [[0.448977469, 0.521954013, 0.029068517], [0.053526386, 0.92418549, 0.022288124], [0.019618184, 0.080424489, 0.899957327]];
    // The daylight curve of the Planckian locus (Kim et al. 2002).
    let locus = |k: f64| {
        let t = 1000.0 / k;
        let x = if k <= 4000.0 { ((-0.2661239 * t - 0.2343589) * t + 0.8776956) * t + 0.179910 } else { ((-3.0258469 * t + 2.1070379) * t + 0.2226347) * t + 0.240390 };
        let y = if k <= 2222.0 { ((-1.1063814 * x - 1.34811020) * x + 2.18555832) * x - 0.20219683 }
            else if k <= 4000.0 { ((-0.9549476 * x - 1.37418593) * x + 2.09137015) * x - 0.16748867 }
            else { ((3.0817580 * x - 5.87338670) * x + 3.75112997) * x - 0.37001483 };
        [x, y]
    };
    let (a, b) = (locus(kelvin), locus(6500.0));
    let (x, y) = (0.3127 + a[0] - b[0], 0.3290 + a[1] - b[1]);
    let y1 = y + 0.03 * tint;
    let x1 = x * (1.0 - y1) / (1.0 - y);
    let cones = |x: f64, y: f64| {
        let (x, z) = (x / y, (1.0 - x - y) / y);
        [0.8951 * x + 0.2664 - 0.1614 * z, -0.7502 * x + 1.7135 + 0.0367 * z, 0.0389 * x - 0.0685 + 1.0296 * z]
    };
    let (w, d) = (cones(x1, y1), cones(0.3127, 0.3290));
    let gain = [d[0] / w[0], d[1] / w[1], d[2] / w[2]];
    let inv = invert3(&TO);
    let same = kelvin == 6500.0 && tint == 0.0;
    move |c| {
        if same { return c }
        let l = mul3(&TO, c);
        mul3(&inv, [l[0] * gain[0], l[1] * gain[1], l[2] * gain[2]])
    }
}

pub fn invert3(m: &M3) -> M3 {
    let c = |a: usize, b: usize, d: usize, e: usize| m[a][b] * m[d][e] - m[a][e] * m[d][b];
    let det = m[0][0] * c(1, 1, 2, 2) - m[0][1] * c(1, 0, 2, 2) + m[0][2] * c(1, 0, 2, 1);
    let k = 1.0 / det;
    [
        [c(1, 1, 2, 2) * k, -c(0, 1, 2, 2) * k, c(0, 1, 1, 2) * k],
        [-c(1, 0, 2, 2) * k, c(0, 0, 2, 2) * k, -c(0, 0, 1, 2) * k],
        [c(1, 0, 2, 1) * k, -c(0, 0, 2, 1) * k, c(0, 0, 1, 1) * k],
    ]
}

fn saturate_ok(c: [f32; 3], s: f32) -> [f32; 3] {
    if s == 1.0 { return c }
    let v = [
        dot3(c, [0.41222147, 0.53633254, 0.05144599]).cbrt(),
        dot3(c, [0.2119035, 0.68069955, 0.10739696]).cbrt(),
        dot3(c, [0.08830246, 0.28171884, 0.6299787]).cbrt(),
    ];
    let l = dot3(v, [0.21045426, 0.793_617_8, -0.00407205]);
    let v = v.map(|v| (l + (v - l) * s).powi(3));
    [dot3(v, [4.076_741_7, -3.307_711_6, 0.23096993]), dot3(v, [-1.268438, 2.6097574, -0.3413194]), dot3(v, [-0.00419609, -0.703_418_6, 1.7076147])]
}

fn chromaticity(c: [f32; 3], alpha: f32) -> [f32; 3] {
    let k = (c[0] + c[1] + c[2]).max(alpha / 255.0).max(1e-12);
    [(c[0] - c[1]) / k, (c[1] - c[2]) / k, (c[2] - c[0]) / k]
}

struct Key { screen: [f32; 3], axis: [f32; 3], tolerance: f32, feather: f32, spill: f32, strength: f32 }

fn chroma_key(c: Px, k: &Key) -> Px {
    let c = rgb(c, |v| v.clamp(0.0, c[3]));
    let v = [c[0], c[1], c[2]];
    let d: [f32; 3] = { let a = chromaticity(v, c[3]); std::array::from_fn(|i| a[i] - k.screen[i]) };
    let keep = 1.0 - k.strength * (1.0 - smooth(unit((dot3(d, d) / 6.0).sqrt()) - k.tolerance, k.feather));
    let a = k.axis;
    let excess = dot3(v, a) - (dot3(v, [a[1] - a[2], a[2] - a[0], a[0] - a[1]]) / 3f32.sqrt()).abs();
    let mut out = c;
    if excess > 0.0 && k.spill > 0.0 {
        let base = dot3(a, [0.2126, 0.7152, 0.0722]);
        let y = luma(c);
        let clean: [f32; 3] = std::array::from_fn(|i| v[i] - excess * (a[i] - base));
        let mut fit = 1f32;
        for v in clean {
            if v < 0.0 { fit = fit.min(y / (y - v)) }
            if v > c[3] { fit = fit.min((c[3] - y) / (v - y)) }
        }
        for i in 0..3 { out[i] += (y + (clean[i] - y) * fit - out[i]) * k.spill * k.strength }
    }
    scale(out, keep)
}

pub struct Cube { n: usize, lo: [f32; 3], hi: [f32; 3], v: Vec<[f32; 3]> }

impl Cube {
    pub fn parse(text: &str) -> Result<Cube, String> {
        let mut c = Cube { n: 0, lo: [0.0; 3], hi: [1.0; 3], v: vec![] };
        for l in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
            let mut w = l.split_whitespace();
            let head = w.next().unwrap_or("");
            let three = |w: &mut dyn Iterator<Item = &str>| -> Option<[f32; 3]> {
                let v: Vec<f32> = w.filter_map(|s| s.parse().ok()).filter(|v: &f32| v.is_finite()).collect();
                v.try_into().ok()
            };
            match head {
                "TITLE" => {}
                "LUT_3D_SIZE" => c.n = w.next().and_then(|s| s.parse().ok()).filter(|n| (2..=129).contains(n)).ok_or("LUT_3D_SIZE must be 2..129")?,
                "LUT_1D_SIZE" => return Err("1D .cube files are not supported".into()),
                "DOMAIN_MIN" => c.lo = three(&mut w).ok_or("bad DOMAIN_MIN")?,
                "DOMAIN_MAX" => c.hi = three(&mut w).ok_or("bad DOMAIN_MAX")?,
                _ => c.v.push(three(&mut l.split_whitespace()).ok_or_else(|| format!("cannot read .cube line \"{l}\""))?),
            }
        }
        if c.n == 0 || c.v.len() != c.n.pow(3) || (0..3).any(|i| c.hi[i] <= c.lo[i]) { return Err("the .cube file is incomplete".into()) }
        Ok(c)
    }

    /// Tetrahedral lookup; red runs fastest.
    fn at(&self, c: [f32; 3]) -> [f32; 3] {
        let stride = [1, self.n, self.n * self.n];
        let mut f = [(0.0, 0); 3];
        let mut i = 0;
        for k in 0..3 {
            let t = unit((c[k] - self.lo[k]) / (self.hi[k] - self.lo[k])) * (self.n - 1) as f32;
            let cell = (t as usize).min(self.n - 2);
            i += cell * stride[k];
            f[k] = (t - cell as f32, stride[k]);
        }
        f.sort_by(|a, b| b.0.total_cmp(&a.0));
        let (b, c, d) = (i + f[0].1, i + f[0].1 + f[1].1, i + stride.iter().sum::<usize>());
        std::array::from_fn(|k| (1.0 - f[0].0) * self.v[i][k] + (f[0].0 - f[1].0) * self.v[b][k] + (f[1].0 - f[2].0) * self.v[c][k] + f[2].0 * self.v[d][k])
    }
}

/// Homography from a rectangle to four corners, as rows.
pub fn quad_map([x, y, w, h]: [f64; 4], q: [P2; 4]) -> M3 {
    let [a, b, c, d] = q;
    let s = [0, 1].map(|k| a[k] - b[k] + c[k] - d[k]);
    let (u, v) = ([b[0] - c[0], b[1] - c[1]], [d[0] - c[0], d[1] - c[1]]);
    let det = u[0] * v[1] - v[0] * u[1];
    let (g, i) = ((s[0] * v[1] - v[0] * s[1]) / det, (u[0] * s[1] - s[0] * u[1]) / det);
    let m = [
        [b[0] - a[0] + g * b[0], d[0] - a[0] + i * d[0], a[0]],
        [b[1] - a[1] + g * b[1], d[1] - a[1] + i * d[1], a[1]],
        [g, i, 1.0],
    ];
    m.map(|r| [r[0] / w, r[1] / h, r[2] - r[0] * x / w - r[1] * y / h])
}

fn light_wrap(p: &mut Plane, strength: f32, radius: f32, edge: f32, bias: f32, lighten: bool, show: bool, back: &Plane, pose: Mat) {
    let strength = if edge > 0.0 { strength * unit(radius) } else { 0.0 };
    let reach = radius.max(edge).ceil() as usize;
    let slope = (-2.0 * bias).exp2();
    let kernel = |r: f32| -> Vec<f32> {
        let k: Vec<f32> = (0..=reach).map(|i| { let t = i as f32 / (1.0 + r); (1.0 - t * t).max(0.0).powi(2) }).collect();
        let sum = 2.0 * k.iter().sum::<f32>() - k[0];
        k.iter().map(|v| v / sum).collect()
    };
    let (kr, ke) = (kernel(radius), kernel(edge));
    let (w, h) = (p.w, p.h);
    // Light from the backdrop, with the empty area in one plane and the subject's alpha in the other.
    let mut light = Plane::new(w, h, [0.0; 4]);
    let mut mass = Plane::new(w, h, [0.0; 4]);
    for (i, c) in p.v.iter().enumerate() {
        let a = unit(c[3]);
        if a < 1.0 {
            let q = pose.at([(i % w) as f64 + 0.5, (i / w) as f64 + 0.5]);
            light.v[i] = scale(back.bilinear(q[0] as f32 - 0.5, q[1] as f32 - 0.5, false), 1.0 - a);
        }
        mass.v[i] = [1.0 - a, a, 0.0, 0.0];
    }
    let pass = |src: &Plane, dx: i64, dy: i64, ks: [&[f32]; 4]| {
        let mut out = src.clone();
        for (i, o) in out.v.iter_mut().enumerate() {
            let (x, y) = ((i % w) as i64, (i / w) as i64);
            *o = std::array::from_fn(|c| o[c] * ks[c][0]);
            for j in 1..=reach as i64 {
                let s = add(src.at(x - j * dx, y - j * dy), src.at(x + j * dx, y + j * dy));
                for c in 0..4 { o[c] += s[c] * ks[c][j as usize] }
            }
        }
        out
    };
    let all = [&kr[..]; 4];
    let split = [&kr[..], &ke[..], &kr[..], &kr[..]];
    let light = pass(&pass(&light, 1, 0, all), 0, 1, all);
    let mass = pass(&pass(&mass, 1, 0, split), 0, 1, split);
    for (i, c) in p.v.iter_mut().enumerate() {
        if c[3] <= 0.0 { continue }
        let (l, m) = (light.v[i], mass.v[i]);
        let mut e = unit(2.0 * (c[3] - m[1]));
        if e < 4e-6 { e = 0.0 }
        let gain = strength * e / (e + (1.0 - e) * slope) / m[0].max(l[3]).max(1.0 / 32.0);
        for k in 0..3 {
            let d = c[3] * l[k] - c[k] * l[3];
            c[k] = if show { c[3] * gain * l[3] } else { c[k] + gain * if lighten { d.max(0.0) } else { d } };
        }
    }
}

/// `t` counts from the clip start and `frame` is the film frame, which moves the grain.
pub fn apply(p: &mut Plane, fx: &Fx, t: f64, frame: i64, rect: [f64; 4], back: Option<(&Plane, Mat)>) {
    let (f, o) = (|n: &str| fx.p.f(n, t), &fx.p);
    let clamp = o.s("edge") != "transparent";
    let show = o.b("matte");
    match fx.kind.as_str() {
        "blur" => blur(p, f("radius") * 0.5, clamp),
        "directional_blur" => directional(p, o.n("length", t), o.n("angle", t), o.n("bias", t), clamp),
        "drop_shadow" => {
            let (r, spread) = (f("radius"), f("spread"));
            let pad = (1.5 * r).ceil() as usize + spread.ceil() as usize + 1;
            let mut s = Plane::new(p.w + 2 * pad, p.h + 2 * pad, [0.0; 4]);
            for y in 0..p.h { s.v[(y + pad) * s.w + pad..][..p.w].copy_from_slice(&p.v[y * p.w..][..p.w]) }
            choke(&mut s, -spread);
            blur(&mut s, r * 0.5, false);
            let tint = crate::draw::premul(o.rgba("tint"), f("opacity"));
            let (dx, dy, pad, only) = (f("dx"), f("dy"), pad as f32, o.b("shadow_only"));
            each(p, |x, y, c| {
                let a = s.bilinear(x as f32 + pad - dx, y as f32 + pad - dy, false)[3];
                over(if only { [0.0; 4] } else { c }, scale(tint, if only { a * (1.0 - c[3]) } else { a }))
            });
        }
        "glow" => {
            let threshold = f("threshold");
            glow(p, &Glow {
                threshold, knee: o.opt("knee", t).map_or(threshold.min(0.2), |v| v as f32), tint: o.rgba("tint"), radius: f("radius"),
                decay: f("decay"), intensity: f("intensity"), falloff: f("alpha_falloff"), mix: f("mix"),
            });
        }
        "mask" => {
            let (cx, cy, w, h) = (f("center_x"), f("center_y"), f("half_width"), f("half_height"));
            let (sn, cs) = f("angle").to_radians().sin_cos();
            let inner = f("feather").max(0.5);
            let outer = o.opt("outer_feather", t).map_or(inner, |v| (v as f32).max(0.5));
            let (r, grow, rounded) = (f("radius").min(w).min(h), f("expansion"), o.s("shape") == "rounded_box");
            let (invert, opacity) = (o.b("invert"), f("opacity"));
            each(p, |x, y, c| {
                let mut m = 0.0;
                if w > 0.0 && h > 0.0 {
                    let (i, j) = (x as f32 + 0.5 - cx, y as f32 + 0.5 - cy);
                    let (s, t) = ((i * cs + j * sn).abs(), (j * cs - i * sn).abs());
                    let d = if rounded { box_sdf(s, t, w, h, r) } else { ellipse_sdf(s, t, w, h, grow.abs() + inner.max(outer)) } - grow;
                    let k = if d < 0.0 { inner } else { outer };
                    m = smooth(k - d, 2.0 * k);
                }
                scale(c, opacity * if invert { 1.0 - m } else { m })
            });
        }
        "frame" => {
            let r = o.vec::<4>("rect", t).unwrap_or(rect).map(|v| v as f32);
            let (w, h) = (r[2] * 0.5, r[3] * 0.5);
            let (cx, cy) = (r[0] + w, r[1] + h);
            let radius = f("radius").min(w).min(h);
            let line = f("border_width").min(w).min(h);
            let border = o.rgba("border");
            let (sa, dx, dy, soft) = (f("shadow_alpha"), f("shadow_dx"), f("shadow_dy"), f("shadow_softness"));
            let area = |x: f32, y: f32, w: f32, h: f32, r: f32| {
                if r > 0.0 { return unit(0.5 - box_sdf(x, y, w, h, r)) }
                let span = |v: f32, w: f32| ((v + 0.5).min(w) - (v - 0.5).max(-w)).max(0.0);
                span(x, w) * span(y, h)
            };
            each(p, |x, y, c| {
                let (i, j) = (x as f32 + 0.5 - cx, y as f32 + 0.5 - cy);
                let a = area(i, j, w, h, radius);
                let ink = if line > 0.0 { (a - area(i, j, w - line, h - line, (radius - line).max(0.0))).max(0.0) * border[3] } else { 0.0 };
                let mut c = add(scale(c, a - ink), [border[0] * ink, border[1] * ink, border[2] * ink, ink]);
                if sa > 0.0 {
                    let span = soft.max(1.0);
                    c[3] += (1.0 - c[3]) * sa * smooth(span - box_sdf(i - dx, j - dy, w, h, radius), 2.0 * span);
                }
                c
            });
        }
        "grade" => {
            let white = white_balance(o.n("kelvin", t), o.n("tint", t));
            let (exposure, m) = (f("stops").exp2(), f("mix"));
            let (lift, gamma, gain) = (o.v3("lift", t), o.v3("gamma", t), o.v3("gain", t));
            let (contrast, pivot, sat) = (f("contrast"), f("pivot"), f("saturation"));
            each(p, |_, _, c| {
                if c[3] <= 0.0 { return c }
                let v = white([c[0], c[1], c[2]].map(|v| (v / c[3]) as f64)).map(|v| v as f32 * exposure);
                let v: [f32; 3] = std::array::from_fn(|i| {
                    let x = v[i] * (gain[i] - lift[i]) + lift[i];
                    let x = if gamma[i] == 1.0 { x } else { x.abs().powf(1.0 / gamma[i]).copysign(x) };
                    x * contrast + (1.0 - contrast) * pivot
                });
                let v = saturate_ok(v, sat);
                mix(c, [v[0] * c[3], v[1] * c[3], v[2] * c[3], c[3]], m)
            });
        }
        "hsl_secondary" => {
            let fall = |d: f32, w: f32| if w > 0.0 { 1.0 - smooth(d, w) } else { f32::from(d <= 1e-4) };
            let (center, hw, hf) = (f("center"), f("radius"), f("feather"));
            let (slo, shi, sf) = (f("sat_min"), f("sat_max"), f("sat_feather"));
            let (elo, ehi, ef) = (f("ev_min"), f("ev_max"), f("ev_feather"));
            let (turn, sat, gain, m) = (f("hue") / 60.0, f("saturation"), f("stops").exp2(), f("mix"));
            let invert = o.b("invert");
            each(p, |_, _, c| {
                if c[3] <= 0.0 { return c }
                let base = lo(c).min(0.0);
                let y = luma(c);
                let v = rgb(c, |v| (v - base).max(0.0).sqrt());
                let (top, low) = (hi(v), lo(v));
                let range = top - low;
                let (mut mask, mut h, mut s) = (0.0, 0.0, 0.0);
                if range > top * 1e-6 && y > 0.0 {
                    s = unit(range / (top + low));
                    h = if top == v[0] { (v[1] - v[2]) / range } else if top == v[1] { 2.0 + (v[2] - v[0]) / range } else { 4.0 + (v[0] - v[1]) / range };
                    let d = (60.0 * h - center + 180.0).rem_euclid(360.0) - 180.0;
                    let ev = (y / (0.18 * c[3])).max(1e-20).log2();
                    mask = fall(d.abs() - hw, hf) * fall(slo - s, sf.min(slo)) * fall(s - shi, sf);
                    if elo > -24.0 { mask *= fall(elo - ev, ef) }
                    if ehi < 24.0 { mask *= fall(ev - ehi, ef) }
                }
                if invert { mask = 1.0 - mask }
                if show { return rgb(c, |_| mask * c[3]) }
                let mut wet = c;
                if s > 0.0 && (turn != 0.0 || sat != 1.0) {
                    let k: [f32; 3] = std::array::from_fn(|k| {
                        let x = ((h + turn) / 6.0 + [0.0, 2.0 / 3.0, 1.0 / 3.0][k]).rem_euclid(1.0);
                        (1.0 + unit(s * sat) * (2.0 * unit((6.0 * x - 3.0).abs() - 1.0) - 1.0)).powi(2)
                    });
                    let n = (y - base) / dot3(k, [0.2126, 0.7152, 0.0722]);
                    wet = [base + k[0] * n, base + k[1] * n, base + k[2] * n, c[3]];
                }
                mix(c, rgb(wet, |v| v * gain), mask * m)
            });
        }
        "lut" => if let Some(cube) = &fx.lut {
            let (k, srgb) = (f("strength"), o.s("space") == "srgb");
            let code = |v: f32, g: fn(f32) -> f32| if srgb { g(v.abs()).copysign(v) } else { v };
            each(p, |_, _, c| {
                if c[3] <= 0.0 { return c }
                let from = [c[0], c[1], c[2]].map(|v| code(v / c[3], srgb_encode));
                let to = cube.at(from);
                let v: [f32; 3] = std::array::from_fn(|i| code(from[i] + (to[i] - from[i]) * k, srgb_decode) * c[3]);
                [v[0], v[1], v[2], c[3]]
            });
        },
        "invert" => each(p, |_, _, c| rgb(c, |v| (c[3] - v).max(0.0))),
        "chroma_key" => {
            let screen = chromaticity(o.v3("screen", t), 1.0);
            let a = [screen[0] - screen[2], screen[1] - screen[0], screen[2] - screen[1]];
            let n = dot3(a, a).sqrt().max(1e-6);
            let k = Key { screen, axis: a.map(|v| v / n), tolerance: f("tolerance"), feather: f("feather"), spill: f("spill"), strength: f("strength") };
            each(p, |_, _, c| { let c = chroma_key(c, &k); if show { [c[3], c[3], c[3], 1.0] } else { c } });
        }
        "luma_key" => {
            let (level, tol, fe, k) = (f("level"), f("tolerance"), f("feather"), f("strength"));
            each(p, |_, _, c| {
                let c = rgb(c, |v| v.clamp(0.0, c[3]));
                let y = unit(luma(c) / c[3].max(1e-12));
                let c = scale(c, 1.0 - k * (1.0 - smooth((y - level).abs() - tol, fe)));
                if show { [c[3], c[3], c[3], 1.0] } else { c }
            });
        }
        "film_grain" => {
            let (amount, lum, chroma, size) = (f("amount"), f("luma"), f("chroma"), 1.0 / f("size"));
            let (fine, coarse) = ((1.0 - f("coarse")).sqrt(), f("coarse").sqrt());
            let (shadows, highs, resp) = (f("shadows"), f("highlights"), f("response"));
            let seed = o.n("seed", t) as u32 ^ pcg(frame as u32);
            if amount == 0.0 { return }
            each(p, |x, y, c| {
                if c[3] <= 0.0 { return c }
                let v = rgb(c, |v| v / c[3]);
                let room = lo(v).min(1.0 - hi(v));
                if room <= 0.0 { return c }
                let (u, w) = ((x as f32 + 0.5) * size, (y as f32 + 0.5) * size);
                let a = emulsion(0.92387953 * u - 0.38268343 * w, 0.92387953 * w + 0.38268343 * u, seed);
                let b = emulsion((0.79335334 * u + 0.60876143 * w) / 2.4, (0.79335334 * w - 0.60876143 * u) / 2.4, seed ^ 0xb5297a4d);
                let n: [f32; 3] = std::array::from_fn(|i| fine * a[i] + coarse * b[i]);
                let y = luma(v);
                let q = y / (y + 0.18);
                let k = (y / 0.18).sqrt() * (1.0 - resp + resp * 4.0 * q * (1.0 - q)) * (1.0 - shadows * (1.0 - smooth(y, 0.18))) * (1.0 - highs * smooth(y - 0.18, 0.82));
                let dye = [n[1], -(0.2126 * n[1] + 0.0722 * n[2]) / 0.7152, n[2]];
                let d: [f32; 3] = std::array::from_fn(|i| (lum * n[0] + chroma * dye[i]) * amount * k);
                let fit = c[3] * (room / d[0].abs().max(d[1].abs()).max(d[2].abs()).max(1e-20)).min(1.0);
                [c[0] + d[0] * fit, c[1] + d[1] * fit, c[2] + d[2] * fit, c[3]]
            });
        }
        "fractal_noise" | "turbulent_displace" => {
            let (sx, sy, z) = (1.0 / f("scale_x"), 1.0 / f("scale_y"), f("evolution"));
            let (seed, n) = (o.n("seed", t) as u32, o.n("octaves", t) as u32);
            if n == 0 { return }
            let at = |x: usize, y: usize| [sx * (x as f32 + 0.5), sy * (y as f32 + 0.5), z];
            if fx.kind == "fractal_noise" {
                let k = f("amount");
                each(p, |x, y, c| { let v = unit(0.5 + 0.5 * fbm(at(x, y), seed, n)) * c[3]; mix(c, [v, v, v, c[3]], k) });
            } else {
                let (dx, dy) = (f("dx"), f("dy"));
                let src = p.clone();
                each(p, |x, y, _| {
                    let u = if dx != 0.0 { dx * fbm(at(x, y), seed, n) } else { 0.0 };
                    let v = if dy != 0.0 { dy * fbm(at(x, y), seed ^ 0x68bc21eb, n) } else { 0.0 };
                    src.bilinear(x as f32 + u, y as f32 + v, clamp)
                });
            }
        }
        "corner_pin" => {
            let r = o.vec::<4>("src", t).unwrap_or(rect);
            let m = quad_map(r, fx.corners);
            let inv = invert3(&m);
            let lines = [fx.corners.to_vec()];
            let mask = crate::draw::fill(&lines, [p.w, p.h]);
            let src = std::mem::replace(p, Plane::new(p.w, p.h, [0.0; 4]));
            let Some(mask) = mask else { return };
            for (i, c) in mask.v.iter().enumerate().filter(|(_, c)| **c > 0.0) {
                let (x, y) = (i % mask.w + mask.x, i / mask.w + mask.y);
                // Four taps keep a shrunken far edge calm.
                let mut sum = [0.0; 4];
                for (a, b) in [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)] {
                    let q = mul3(&inv, [x as f64 + a, y as f64 + b, 1.0]);
                    let q = [(q[0] / q[2]).clamp(r[0] + 0.5, r[0] + r[2] - 0.5), (q[1] / q[2]).clamp(r[1] + 0.5, r[1] + r[3] - 0.5)];
                    sum = add(sum, src.bilinear(q[0] as f32 - 0.5, q[1] as f32 - 0.5, false));
                }
                p.v[y * src.w + x] = scale(sum, c * 0.25);
            }
        }
        "difference_key" => if let Some((plate, _)) = back {
            let (tol, fe, k) = (f("tolerance"), f("feather"), f("strength"));
            let off: Vec<f32> = p.v.iter().zip(&plate.v).map(|(a, b)| (0..3).map(|i| (srgb_encode(a[i].clamp(0.0, 1.0)) - srgb_encode(b[i].clamp(0.0, 1.0))).abs()).fold(0.0, f32::max)).collect();
            let (w, h) = (p.w, p.h);
            each(p, |x, y, c| {
                if c[3] <= 0.0 { return c }
                // The mean of nine pixels, so noise doesn't make holes.
                let (mut sum, mut n) = (0.0, 0.0);
                for j in y.saturating_sub(1)..(y + 2).min(h) { for i in x.saturating_sub(1)..(x + 2).min(w) { sum += off[j * w + i]; n += 1.0 } }
                let c = scale(c, 1.0 - k * (1.0 - smooth(sum / n - tol, fe)));
                if show { [c[3], c[3], c[3], 1.0] } else { c }
            });
        },
        "matte_cleanup" => { choke(p, f("choke")); feather(p, f("feather"), f("edge_protection")) }
        "light_wrap" => if let Some((back, pose)) = back {
            light_wrap(p, f("strength"), f("radius"), f("edge_width"), f("bias"), o.b("only_lighten"), show, back, pose);
        },
        k => unreachable!("effect {k}"),
    }
}

/// Final 8-bit picture. The dither hides steps in dark gradients and is the same on every frame.
pub fn encode(p: &Plane, out: &mut [u8], n: usize) {
    let code = |v: f32| if v <= 0.0 { 0.0 } else if v >= 1.0 { 255.0 } else { srgb_encode(v) * 255.0 };
    for (i, (c, o)) in p.v.iter().zip(out.chunks_exact_mut(n)).enumerate() {
        let noise = (pcg(pcg(pcg((i % p.w) as u32).wrapping_add((i / p.w) as u32))) >> 8) as f32 / 16777216.0;
        let a = if n == 4 { unit(c[3]) } else { 1.0 };
        for k in 0..3 {
            let v = code(if n == 4 && a > 0.0 { c[k] / a } else { c[k] });
            let near = v.round();
            o[k] = if (v - near).abs() < 1.0 / 16.0 { near } else { (v + noise).floor() } as u8;
        }
        if n == 4 { o[3] = (a * 255.0 + 0.5) as u8 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dot(w: usize) -> Plane {
        let mut p = Plane::new(w, w, [0.0; 4]);
        p.v[w * (w / 2) + w / 2] = [1.0; 4];
        p
    }
    fn sum(p: &Plane) -> f32 { p.v.iter().map(|c| c[3]).sum() }

    #[test]
    fn blurs_keep_their_energy() {
        let mut p = dot(41);
        blur(&mut p, 3.0, false);
        assert!((sum(&p) - 1.0).abs() < 1e-3);
        let mut p = dot(41);
        directional(&mut p, 12.0, 33.0, 0.0, false);
        assert!((sum(&p) - 1.0).abs() < 1e-4);
    }

    #[test]
    fn spread_and_choke_are_inverse_on_a_box() {
        let mut p = Plane::new(20, 20, [0.0; 4]);
        for y in 8..12 { for x in 8..12 { p.v[y * 20 + x] = [0.5, 0.2, 0.1, 1.0] } }
        let before = p.v.clone();
        choke(&mut p, -2.0);
        assert_eq!(p.v[8 * 20 + 6], [0.5, 0.2, 0.1, 1.0]);
        choke(&mut p, 2.0);
        assert_eq!(p.v[9 * 20 + 9], before[9 * 20 + 9]);
        assert_eq!(p.v[9 * 20 + 6][3], 0.0);
    }

    #[test]
    fn white_balance_is_neutral_at_6500() {
        assert_eq!(white_balance(6500.0, 0.0)([0.2, 0.3, 0.4]), [0.2, 0.3, 0.4]);
        let cool = white_balance(3200.0, 0.0)([0.5; 3]);
        assert!(cool[0] < cool[2], "lower is cooler: {cool:?}");
    }

    #[test]
    fn corner_pin_hits_its_corners() {
        let q = [[10.0, 5.0], [90.0, 20.0], [80.0, 95.0], [0.0, 70.0]];
        let m = quad_map([20.0, 30.0, 40.0, 50.0], q);
        for (p, want) in [([20.0, 30.0], q[0]), ([60.0, 30.0], q[1]), ([60.0, 80.0], q[2]), ([20.0, 80.0], q[3])] {
            let r = mul3(&m, [p[0], p[1], 1.0]);
            assert!((r[0] / r[2] - want[0]).abs() < 1e-9 && (r[1] / r[2] - want[1]).abs() < 1e-9);
        }
    }

    #[test]
    fn cube_identity() {
        let mut s = String::from("LUT_3D_SIZE 3\n");
        for b in 0..3 { for g in 0..3 { for r in 0..3 { s += &format!("{} {} {}\n", r as f32 / 2.0, g as f32 / 2.0, b as f32 / 2.0) } } }
        let c = Cube::parse(&s).unwrap().at([0.3, 0.71, 0.05]);
        assert!((c[0] - 0.3).abs() < 1e-6 && (c[1] - 0.71).abs() < 1e-6 && (c[2] - 0.05).abs() < 1e-6);
        assert!(Cube::parse("LUT_3D_SIZE 2\n0 0 0").is_err());
    }
}
