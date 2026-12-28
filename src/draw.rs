//! Pixels, outlines, coverage and blending. Colors are premultiplied linear light.
use serde_json::Value;

pub type Px = [f32; 4];
pub type P2 = [f64; 2];

#[derive(Clone, Default)]
pub struct Plane { pub w: usize, pub h: usize, pub v: Vec<Px> }

pub fn mix(a: Px, b: Px, t: f32) -> Px {
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t)
}
pub fn scale(a: Px, s: f32) -> Px { a.map(|v| v * s) }
pub fn add(a: Px, b: Px) -> Px { std::array::from_fn(|i| a[i] + b[i]) }
pub fn over(top: Px, below: Px) -> Px { add(top, scale(below, 1.0 - top[3])) }
pub fn luma(c: Px) -> f32 { 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2] }
pub fn premul(c: Px, alpha: f32) -> Px {
    let a = c[3] * alpha;
    [c[0] * a, c[1] * a, c[2] * a, a]
}

impl Plane {
    pub fn new(w: usize, h: usize, c: Px) -> Self { Plane { w, h, v: vec![c; w * h] } }
    pub fn at(&self, x: i64, y: i64) -> Px {
        self.v[y.clamp(0, self.h as i64 - 1) as usize * self.w + x.clamp(0, self.w as i64 - 1) as usize]
    }
    /// Pixel centers sit on whole numbers. Outside is transparent, or the edge pixel with `clamp`.
    pub fn bilinear(&self, x: f32, y: f32, clamp: bool) -> Px {
        let (i, j) = (x.floor(), y.floor());
        let (a, b) = (x - i, y - j);
        let get = |x: i64, y: i64| {
            if clamp || (x >= 0 && y >= 0 && x < self.w as i64 && y < self.h as i64) { self.at(x, y) } else { [0.0; 4] }
        };
        let (i, j) = (i as i64, j as i64);
        mix(mix(get(i, j), get(i + 1, j), a), mix(get(i, j + 1), get(i + 1, j + 1), a), b)
    }
    /// Catmull-Rom with clamped edges. Whole positions return the pixel itself.
    pub fn cubic(&self, x: f32, y: f32) -> Px {
        let (i, j) = (x.floor(), y.floor());
        let (a, b) = (x - i, y - j);
        if a == 0.0 && b == 0.0 { return self.at(i as i64, j as i64) }
        let w = |t: f32| [t * (-0.5 + t * (1.0 - 0.5 * t)), 1.0 + t * t * (-2.5 + 1.5 * t), t * (0.5 + t * (2.0 - 1.5 * t)), t * t * (-0.5 + 0.5 * t)];
        let (wx, wy) = (w(a), w(b));
        let mut out = [0.0; 4];
        for (r, wy) in wy.iter().enumerate() {
            for (c, wx) in wx.iter().enumerate() {
                out = add(out, scale(self.at(i as i64 + c as i64 - 1, j as i64 + r as i64 - 1), wx * wy));
            }
        }
        out.map(|v| v.max(0.0))
    }
    fn half(&self) -> Plane {
        let (w, h) = (self.w.div_ceil(2), self.h.div_ceil(2));
        let mut v = Vec::with_capacity(w * h);
        for y in 0..h as i64 {
            for x in 0..w as i64 {
                let row = |y| add(self.at(2 * x, y), self.at(2 * x + 1, y));
                v.push(scale(add(row(2 * y), row(2 * y + 1)), 0.25));
            }
        }
        Plane { w, h, v }
    }
}

/// Halved copies for clean shrinking, `levels` at most.
pub fn mips(p: Plane, levels: usize) -> Vec<Plane> {
    let mut out = vec![p];
    while out.len() <= levels && out[out.len() - 1].w.min(out[out.len() - 1].h) > 1 {
        out.push(out[out.len() - 1].half());
    }
    out
}

/// x' = a x + c y + e, y' = b x + d y + f
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Mat(pub [f64; 6]);

impl Mat {
    pub const ID: Mat = Mat([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
    pub fn shift(x: f64, y: f64) -> Mat { Mat([1.0, 0.0, 0.0, 1.0, x, y]) }
    pub fn scale(x: f64, y: f64) -> Mat { Mat([x, 0.0, 0.0, y, 0.0, 0.0]) }
    pub fn turn(degrees: f64) -> Mat {
        let (s, c) = degrees.to_radians().sin_cos();
        Mat([c, s, -s, c, 0.0, 0.0])
    }
    /// Applies `o` first, then self.
    pub fn then(self, o: Mat) -> Mat {
        let ([a, b, c, d, e, f], o) = (self.0, o.0);
        Mat([a * o[0] + c * o[1], b * o[0] + d * o[1], a * o[2] + c * o[3], b * o[2] + d * o[3], a * o[4] + c * o[5] + e, b * o[4] + d * o[5] + f])
    }
    pub fn at(self, p: P2) -> P2 {
        let [a, b, c, d, e, f] = self.0;
        [a * p[0] + c * p[1] + e, b * p[0] + d * p[1] + f]
    }
    pub fn det(self) -> f64 { self.0[0] * self.0[3] - self.0[1] * self.0[2] }
    pub fn inverse(self) -> Option<Mat> {
        let [a, b, c, d, e, f] = self.0;
        let k = self.det();
        if k.abs() < 1e-12 || !k.is_finite() { return None }
        Some(Mat([d / k, -b / k, -c / k, a / k, (c * f - d * e) / k, (b * e - a * f) / k]))
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Cmd { M(P2), L(P2), C(P2, P2, P2), Z }

#[derive(Clone, Default, PartialEq, Debug)]
pub struct Outline(pub Vec<Cmd>);

impl Outline {
    pub fn same_shape(&self, o: &Outline) -> bool {
        self.0.len() == o.0.len() && self.0.iter().zip(&o.0).all(|(a, b)| std::mem::discriminant(a) == std::mem::discriminant(b))
    }
    pub fn morph(&self, o: &Outline, t: f64) -> Outline {
        let m = |a: P2, b: P2| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
        Outline(self.0.iter().zip(&o.0).map(|p| match p {
            (Cmd::M(a), Cmd::M(b)) => Cmd::M(m(*a, *b)),
            (Cmd::L(a), Cmd::L(b)) => Cmd::L(m(*a, *b)),
            (Cmd::C(a, b, c), Cmd::C(d, e, f)) => Cmd::C(m(*a, *d), m(*b, *e), m(*c, *f)),
            (a, _) => *a,
        }).collect())
    }
    pub fn round_rect([x, y, w, h]: [f64; 4], r: f64) -> Outline {
        let r = r.min(w * 0.5).min(h * 0.5);
        if r <= 0.0 { return Outline(vec![Cmd::M([x, y]), Cmd::L([x + w, y]), Cmd::L([x + w, y + h]), Cmd::L([x, y + h]), Cmd::Z]) }
        let k = r * (1.0 - 0.552_284_75);
        let (x1, y1) = (x + w, y + h);
        Outline(vec![
            Cmd::M([x + r, y]), Cmd::L([x1 - r, y]), Cmd::C([x1 - k, y], [x1, y + k], [x1, y + r]),
            Cmd::L([x1, y1 - r]), Cmd::C([x1, y1 - k], [x1 - k, y1], [x1 - r, y1]),
            Cmd::L([x + r, y1]), Cmd::C([x + k, y1], [x, y1 - k], [x, y1 - r]),
            Cmd::L([x, y + r]), Cmd::C([x, y + k], [x + k, y], [x + r, y]), Cmd::Z,
        ])
    }
    /// Polylines through `m`, within about 0.02 pixels of the curve.
    pub fn flatten(&self, m: Mat) -> Vec<Vec<P2>> {
        let mut out: Vec<Vec<P2>> = vec![];
        let mut last = [0.0; 2];
        for c in &self.0 {
            match *c {
                Cmd::M(p) => { last = m.at(p); out.push(vec![last]) }
                Cmd::L(p) => { last = m.at(p); if let Some(l) = out.last_mut() { l.push(last) } }
                Cmd::C(a, b, c) => {
                    let (a, b, c) = (m.at(a), m.at(b), m.at(c));
                    let bend = |p: P2, q: P2, r: P2| (p[0] - 2.0 * q[0] + r[0]).hypot(p[1] - 2.0 * q[1] + r[1]);
                    let n = (0.75 * bend(last, a, b).max(bend(a, b, c)) / 0.02).sqrt().ceil().clamp(1.0, 256.0);
                    if let Some(l) = out.last_mut() {
                        for i in 1..=n as usize {
                            let t = i as f64 / n;
                            let s = 1.0 - t;
                            let w = [s * s * s, 3.0 * s * s * t, 3.0 * s * t * t, t * t * t];
                            l.push([0, 1].map(|k| w[0] * last[k] + w[1] * a[k] + w[2] * b[k] + w[3] * c[k]));
                        }
                    }
                    last = c;
                }
                Cmd::Z => if let Some(l) = out.last_mut() { let p = l[0]; l.push(p); last = p; }
            }
        }
        out
    }
}

/// Keeps the part of the lines between two fractions of their total length.
pub fn trim(lines: &[Vec<P2>], from: f64, to: f64) -> Vec<Vec<P2>> {
    let len = |a: P2, b: P2| (b[0] - a[0]).hypot(b[1] - a[1]);
    let total: f64 = lines.iter().flat_map(|l| l.windows(2)).map(|w| len(w[0], w[1])).sum();
    let (lo, hi) = (from * total, to * total);
    let (mut at, mut out) = (0.0, vec![]);
    for l in lines {
        let mut cur: Vec<P2> = vec![];
        for w in l.windows(2) {
            let n = len(w[0], w[1]);
            let (a, b) = ((lo - at).max(0.0), (hi - at).min(n));
            if n > 0.0 && a < b {
                let p = |d: f64| [0, 1].map(|k| w[0][k] + (w[1][k] - w[0][k]) * d / n);
                if cur.is_empty() { cur.push(p(a)) }
                cur.push(p(b));
            }
            at += n;
        }
        if !cur.is_empty() { out.push(cur) }
    }
    out
}

struct Pen { out: Vec<Cmd>, at: P2, start: P2, last: Option<(u8, P2)> }

impl Pen {
    fn run(&mut self, op: u8, a: &[f64]) -> Result<(), String> {
        let rel = op.is_ascii_lowercase();
        let up = op.to_ascii_uppercase();
        if self.out.is_empty() && up != b'M' { return Err("a path must start with M".into()) }
        let o = if rel { self.at } else { [0.0; 2] };
        let p = |i: usize| [a[i] + o[0], a[i + 1] + o[1]];
        let mirror = |kind: u8| match self.last {
            Some((k, c)) if k == kind => [2.0 * self.at[0] - c[0], 2.0 * self.at[1] - c[1]],
            _ => self.at,
        };
        let quad = |c: P2, e: P2| {
            let m = |a: P2| [0, 1].map(|k| a[k] + 2.0 / 3.0 * (c[k] - a[k]));
            Cmd::C(m(self.at), m(e), e)
        };
        let mut hold = None;
        let cmd = match up {
            b'M' => Cmd::M(p(0)),
            b'L' => Cmd::L(p(0)),
            b'H' => Cmd::L([a[0] + o[0], self.at[1]]),
            b'V' => Cmd::L([self.at[0], a[0] + o[1]]),
            b'C' => { hold = Some((b'C', p(2))); Cmd::C(p(0), p(2), p(4)) }
            b'S' => { hold = Some((b'C', p(0))); Cmd::C(mirror(b'C'), p(0), p(2)) }
            b'Q' => { hold = Some((b'Q', p(0))); quad(p(0), p(2)) }
            b'T' => { let c = mirror(b'Q'); hold = Some((b'Q', c)); quad(c, p(0)) }
            _ => Cmd::Z,
        };
        match cmd {
            Cmd::M(e) => { self.at = e; self.start = e }
            Cmd::L(e) | Cmd::C(_, _, e) => self.at = e,
            Cmd::Z => self.at = self.start,
        }
        self.last = hold;
        self.out.push(cmd);
        if self.out.len() > 65536 { return Err("a path can hold 65536 commands".into()) }
        Ok(())
    }
}

fn arity(op: u8) -> Option<usize> {
    Some(match op.to_ascii_uppercase() { b'M' | b'L' | b'T' => 2, b'H' | b'V' => 1, b'C' => 6, b'S' | b'Q' => 4, b'Z' => 0, _ => return None })
}
const NEW: fn() -> Pen = || Pen { out: vec![], at: [0.0; 2], start: [0.0; 2], last: None };

pub fn svg_path(s: &str) -> Result<Outline, String> {
    let b = s.as_bytes();
    let (mut pen, mut i, mut op) = (NEW(), 0, 0u8);
    let skip = |mut i: usize| { while i < b.len() && (b[i].is_ascii_whitespace() || b[i] == b',') { i += 1 } i };
    loop {
        i = skip(i);
        if i >= b.len() { break }
        if b[i].is_ascii_alphabetic() { op = b[i]; i += 1 }
        else if op.eq_ignore_ascii_case(&b'Z') { return Err("numbers after Z in the path".into()) }
        let n = arity(op).ok_or_else(|| format!("path command \"{}\" is not supported; use M L H V C S Q T Z", op as char))?;
        let mut a = [0.0; 6];
        for v in a.iter_mut().take(n) {
            i = skip(i);
            let from = i;
            let (mut dot, mut exp) = (false, false);
            while i < b.len() {
                match b[i] {
                    b'0'..=b'9' => {}
                    b'+' | b'-' if i == from || matches!(b[i - 1], b'e' | b'E') => {}
                    b'.' if !dot && !exp => dot = true,
                    b'e' | b'E' if !exp && i > from => exp = true,
                    _ => break,
                }
                i += 1;
            }
            *v = s.get(from..i).and_then(|t| t.parse::<f64>().ok()).filter(|v| v.abs() <= 1e6).ok_or_else(|| format!("expected a number in the path at character {from}"))?;
        }
        pen.run(op, &a[..n])?;
        // More number pairs after M are lines.
        op = match op { b'M' => b'L', b'm' => b'l', o => o };
    }
    if pen.out.is_empty() { return Err("the path is empty".into()) }
    Ok(Outline(pen.out))
}

pub fn path_commands(list: &[Value]) -> Result<Outline, String> {
    let mut pen = NEW();
    for c in list {
        let op = c[0].as_str().filter(|s| s.len() == 1).map_or(0, |s| s.as_bytes()[0]);
        let n = arity(op).ok_or_else(|| format!("unknown path command {c}; use [\"M\",x,y], [\"L\",x,y], [\"C\",x1,y1,x2,y2,x,y] or [\"Z\"]"))?;
        let a: Vec<f64> = c.as_array().into_iter().flatten().skip(1).filter_map(Value::as_f64).filter(|v| v.abs() <= 1e6).collect();
        if a.len() != n || c.as_array().is_none_or(|c| c.len() != n + 1) { return Err(format!("{c} needs {n} numbers")) }
        pen.run(op, &a)?;
    }
    if pen.out.is_empty() { return Err("the path is empty".into()) }
    Ok(Outline(pen.out))
}

/// Coverage 0..1 inside a clipped box of the canvas.
pub struct Mask { pub x: usize, pub y: usize, pub w: usize, pub h: usize, pub v: Vec<f32> }

impl Mask {
    fn over(b: [f64; 4], size: [usize; 2]) -> Option<Mask> {
        let lo = |v: f64, n: usize| v.floor().clamp(0.0, n as f64) as usize;
        let hi = |v: f64, n: usize| v.ceil().clamp(0.0, n as f64) as usize;
        let (x, y, x1, y1) = (lo(b[0], size[0]), lo(b[1], size[1]), hi(b[2], size[0]), hi(b[3], size[1]));
        (x < x1 && y < y1).then(|| Mask { x, y, w: x1 - x, h: y1 - y, v: vec![0.0; (x1 - x) * (y1 - y)] })
    }
}

fn bounds(lines: &[Vec<P2>], grow: f64) -> [f64; 4] {
    let mut b = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
    for p in lines.iter().flatten() {
        b = [b[0].min(p[0] - grow), b[1].min(p[1] - grow), b[2].max(p[0] + grow), b[3].max(p[1] + grow)];
    }
    b
}

/// Exact pixel areas by signed accumulation; contours close themselves.
pub fn fill(lines: &[Vec<P2>], size: [usize; 2]) -> Option<Mask> {
    let mut m = Mask::over(bounds(lines, 0.0), size)?;
    let (w, h) = (m.w as f64, m.h as f64);
    let stride = m.w + 2;
    let mut acc = vec![0f32; stride * m.h];
    for l in lines {
        for i in 0..l.len() {
            let (p, q) = (l[i], l[(i + 1) % l.len()]);
            let (mut a, mut b) = ([p[0] - m.x as f64, p[1] - m.y as f64], [q[0] - m.x as f64, q[1] - m.y as f64]);
            if a[1] == b[1] { continue }
            let dir = if a[1] < b[1] { 1.0 } else { std::mem::swap(&mut a, &mut b); -1.0 };
            let slope = (b[0] - a[0]) / (b[1] - a[1]);
            let (y0, y1) = (a[1].max(0.0), b[1].min(h));
            if y0 >= y1 { continue }
            // Cut where the edge crosses the left and right side, then clamp each piece.
            let mut cuts = [y0, y1, y1, y1];
            if slope != 0.0 {
                let mut c = [a[1] - a[0] / slope, a[1] + (w - a[0]) / slope];
                if c[0] > c[1] { c.swap(0, 1) }
                cuts = [y0, c[0].clamp(y0, y1), c[1].clamp(y0, y1), y1];
            }
            for k in 0..3 {
                let (from, to) = (cuts[k], cuts[k + 1]);
                if from >= to { continue }
                let x_at = |y: f64| (a[0] + (y - a[1]) * slope).clamp(0.0, w);
                let mut y = from;
                while y < to {
                    let row = y.floor();
                    let next = (row + 1.0).min(to);
                    let dy = (next - y) * dir;
                    let (mut xa, mut xb) = (x_at(y), x_at(next));
                    if xa > xb { std::mem::swap(&mut xa, &mut xb) }
                    let line = &mut acc[row as usize * stride..][..stride];
                    let (i0, i1) = (xa.floor(), xb.ceil());
                    if i1 <= i0 + 1.0 {
                        let part = (xa + xb) * 0.5 - i0;
                        line[i0 as usize] += (dy * (1.0 - part)) as f32;
                        line[i0 as usize + 1] += (dy * part) as f32;
                    } else {
                        let per = dy / (xb - xa);
                        let mut done = 0.0;
                        // Area right of the edge in each cell, spread as differences.
                        for c in i0 as usize..i1 as usize {
                            let (l, r) = (xa.max(c as f64), xb.min(c as f64 + 1.0));
                            let cover = per * (r - l);
                            let part = (l + r) * 0.5 - c as f64;
                            line[c] += (cover * (1.0 - part)) as f32;
                            line[c + 1] += (cover * part) as f32;
                            done += cover;
                        }
                        debug_assert!((done - dy).abs() < 1e-9);
                    }
                    y = next;
                }
            }
        }
    }
    for (row, out) in acc.chunks(stride).zip(m.v.chunks_mut(m.w)) {
        let mut sum = 0f32;
        for (o, a) in out.iter_mut().zip(row) {
            sum += a;
            *o = if sum.abs() < 1e-5 { 0.0 } else { sum.abs().min(1.0) };
        }
    }
    Some(m)
}

/// Round strokes by distance. `lines` are in path units, `m` maps them to pixels.
pub fn stroke(lines: &[Vec<P2>], width: f64, m: Mat, size: [usize; 2]) -> Option<Mask> {
    let inv = m.inverse()?;
    let half = width * 0.5;
    let big = m.0[..4].iter().map(|v| v * v).sum::<f64>().sqrt();
    let mapped: Vec<Vec<P2>> = lines.iter().map(|l| l.iter().map(|p| m.at(*p)).collect()).collect();
    let mut mask = Mask::over(bounds(&mapped, half * big + 1.0), size)?;
    let thin = (width * m.det().abs().sqrt()).min(1.0) as f32;
    let [ia, ib, ic, id, ..] = inv.0;
    for (l, px) in lines.iter().zip(&mapped) {
        for i in 0..l.len().max(2) - 1 {
            let (a, b) = (l[i], l[(i + 1).min(l.len() - 1)]);
            let seg = vec![vec![px[i], px[(i + 1).min(px.len() - 1)]]];
            let r = bounds(&seg, half * big + 1.0);
            let d = [b[0] - a[0], b[1] - a[1]];
            let len2 = d[0] * d[0] + d[1] * d[1];
            let span = |v: f64, o: usize, n: usize| (v - o as f64).clamp(0.0, n as f64) as usize;
            for y in span(r[1].floor(), mask.y, mask.h)..span(r[3].ceil(), mask.y, mask.h) {
                for x in span(r[0].floor(), mask.x, mask.w)..span(r[2].ceil(), mask.x, mask.w) {
                    let p = inv.at([(x + mask.x) as f64 + 0.5, (y + mask.y) as f64 + 0.5]);
                    let v = [p[0] - a[0], p[1] - a[1]];
                    let t = if len2 > 0.0 { ((v[0] * d[0] + v[1] * d[1]) / len2).clamp(0.0, 1.0) } else { 0.0 };
                    let n = [v[0] - d[0] * t, v[1] - d[1] * t];
                    let dist = n[0].hypot(n[1]);
                    let slope = if dist > 1e-9 { ((ia * n[0] + ib * n[1]) / dist).hypot((ic * n[0] + id * n[1]) / dist) } else { ia.hypot(ic) };
                    let c = ((half - dist) / slope + 0.5).clamp(0.0, 1.0) as f32 * thin;
                    let o = &mut mask.v[y * mask.w + x];
                    *o = o.max(c);
                }
            }
        }
    }
    Some(mask)
}

pub enum Paint<'a> {
    Flat(Px),
    /// Start, per-pixel steps in x and y, and both colors.
    Linear([f32; 3], Px, Px),
    /// Maps a pixel to the unit circle.
    Radial(Mat, Px, Px),
    /// Maps a pixel to image pixels; the levels come from `mips`.
    Image(&'a [Plane], Mat),
    /// The same through a perspective map.
    Warp(&'a [Plane], crate::fx::M3),
}

fn blend_channel(mode: u8, b: f32, s: f32) -> f32 {
    let (x, y) = (b.clamp(0.0, 1.0), s.clamp(0.0, 1.0));
    match mode {
        1 => b * s,
        2 => 1.0 - (1.0 - x) * (1.0 - y),
        3 => if x <= 0.5 { 2.0 * x * y } else { 1.0 - 2.0 * (1.0 - x) * (1.0 - y) },
        4 => b + s,
        5 => (b - s).abs(),
        6 => {
            let d = if x <= 0.25 { ((16.0 * x - 12.0) * x + 4.0) * x } else { x.sqrt() };
            if y <= 0.5 { x - (1.0 - 2.0 * y) * x * (1.0 - x) } else { x + (2.0 * y - 1.0) * (d - x) }
        }
        7 => b.min(s),
        8 => b.max(s),
        _ => s,
    }
}

pub fn blend_mode(name: &str) -> u8 {
    ["normal", "multiply", "screen", "overlay", "add", "difference", "soft_light", "darken", "lighten"].iter().position(|n| *n == name).unwrap_or(0) as u8
}

pub fn blend(mode: u8, mut f: Px, b: Px) -> Px {
    if mode != 0 && f[3] * b[3] > 0.0 {
        for k in 0..3 { f[k] += b[3] * (f[3] * blend_channel(mode, b[k] / b[3], f[k] / f[3]) - f[k]) }
    }
    over(f, b)
}

pub fn paint(dst: &mut Plane, m: &Mask, p: &Paint, opacity: f32, mode: u8) {
    let level = if let Paint::Image(l, inv) = p {
        let k = inv.0;
        let shrink = k[0].hypot(k[1]).max(k[2].hypot(k[3])).max(1.0).log2() as f32;
        Some((l, inv, shrink.min(l.len() as f32 - 1.0)))
    } else { None };
    for y in 0..m.h {
        let row = &mut dst.v[(y + m.y) * dst.w + m.x..][..m.w];
        for (x, (d, c)) in row.iter_mut().zip(&m.v[y * m.w..][..m.w]).enumerate() {
            let c = c * opacity;
            if c <= 0.0 { continue }
            let at = [(x + m.x) as f64 + 0.5, (y + m.y) as f64 + 0.5];
            let ink = match p {
                Paint::Flat(c) => *c,
                Paint::Linear(k, a, b) => mix(*a, *b, (k[0] + k[1] * at[0] as f32 + k[2] * at[1] as f32).clamp(0.0, 1.0)),
                Paint::Radial(k, a, b) => { let q = k.at(at); mix(*a, *b, q[0].hypot(q[1]).min(1.0) as f32) }
                Paint::Image(..) => {
                    let (l, inv, shrink) = level.unwrap_or_else(|| unreachable!());
                    let q = inv.at(at);
                    let get = |i: usize| {
                        let s = 0.5f64.powi(i as i32);
                        l[i].cubic((q[0] * s - 0.5) as f32, (q[1] * s - 0.5) as f32)
                    };
                    let (i, f) = (shrink as usize, shrink.fract());
                    if f == 0.0 { get(i) } else { mix(get(i), get(i + 1), f) }
                }
                Paint::Warp(l, m) => {
                    let [u, v, w] = crate::fx::mul3(m, [at[0], at[1], 1.0]);
                    if w <= 1e-9 { continue }
                    let q = [u / w, v / w];
                    // How far one pixel here reaches in the picture, along x and along y.
                    let step = |k: usize| ((m[k][0] - q[k] * m[2][0]) / w).hypot((m[k][1] - q[k] * m[2][1]) / w);
                    // Soft over one pixel at the edge of the picture, nothing beyond it.
                    let edge = q[0].min(l[0].w as f64 - q[0]) / step(0).max(1e-9);
                    let edge = edge.min(q[1].min(l[0].h as f64 - q[1]) / step(1).max(1e-9)) + 0.5;
                    if edge <= 0.0 { continue }
                    let shrink = (step(0).max(step(1)).max(1.0).log2() as f32).min(l.len() as f32 - 1.0);
                    let get = |i: usize| {
                        let s = 0.5f64.powi(i as i32);
                        l[i].cubic((q[0] * s - 0.5) as f32, (q[1] * s - 0.5) as f32)
                    };
                    let (i, f) = (shrink as usize, shrink.fract());
                    scale(if f == 0.0 { get(i) } else { mix(get(i), get(i + 1), f) }, edge.min(1.0) as f32)
                }
            };
            *d = blend(mode, scale(ink, c), *d);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn area(o: &Outline, m: Mat) -> f64 {
        fill(&o.flatten(m), [200, 200]).map_or(0.0, |m| m.v.iter().map(|v| *v as f64).sum())
    }

    #[test]
    fn coverage_equals_area() {
        let r = Outline::round_rect([10.25, 20.5, 30.5, 40.25], 0.0);
        assert!((area(&r, Mat::ID) - 30.5 * 40.25).abs() < 0.01);
        let turned = Mat::shift(100.0, 100.0).then(Mat::turn(33.0)).then(Mat::shift(-25.0, -40.0));
        assert!((area(&r, turned) - 30.5 * 40.25).abs() < 0.02);
        let disc = Outline::round_rect([20.0, 20.0, 100.0, 100.0], 50.0);
        assert!((area(&disc, Mat::ID) - std::f64::consts::PI * 2500.0).abs() < 4.0);
        // Half of the shape is left of the canvas.
        assert!((area(&disc, Mat::shift(-70.0, 0.0)) - std::f64::consts::PI * 1250.0).abs() < 2.0);
    }

    #[test]
    fn stroke_is_as_wide_as_asked() {
        let l = vec![vec![[20.0, 50.0], [120.0, 50.0]]];
        let m = stroke(&l, 6.0, Mat::ID, [200, 200]).unwrap();
        let sum: f64 = m.v.iter().map(|v| *v as f64).sum();
        assert!((sum - (600.0 + std::f64::consts::PI * 9.0)).abs() < 2.0, "{sum}");
        let half = trim(&l, 0.25, 0.75);
        assert_eq!(half, vec![vec![[45.0, 50.0], [95.0, 50.0]]]);
    }

    #[test]
    fn svg_paths_parse() {
        let a = svg_path("M10-5l5 5H20v.5.5Q30,30 40,0T60 0z").unwrap();
        assert_eq!(a.0.len(), 8);
        assert_eq!(a.0[1], Cmd::L([15.0, 0.0]));
        assert_eq!(a.0[4], Cmd::L([20.0, 1.0]));
        assert!(svg_path("L 1 2").is_err() && svg_path("M 1").is_err() && svg_path("M0 0 A1 1 0 0 0 2 2").is_err());
    }

    #[test]
    fn matrix_inverse() {
        let m = Mat::shift(3.0, 4.0).then(Mat::turn(30.0)).then(Mat::scale(2.0, -0.5));
        let p = m.inverse().unwrap().at(m.at([7.0, 9.0]));
        assert!((p[0] - 7.0).abs() < 1e-9 && (p[1] - 9.0).abs() < 1e-9);
    }
}
