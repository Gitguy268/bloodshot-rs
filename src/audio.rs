//! Sound: clips and synthesized notes, mixed at 48 kHz stereo and leveled to BS.1770-4 loudness.
use crate::film::{Body, Clip, Film, Props};
use crate::media::{ffmpeg, input, missing};
use std::f64::consts::{PI, TAU};
use std::path::Path;
use std::process::Stdio;

pub const RATE: f64 = 48000.0;
pub type Frame = [f32; 2];

fn db(v: f64) -> f64 { 10f64.powf(v / 20.0) }

fn decode(file: &Path, seconds: f64) -> Result<Vec<Frame>, String> {
    let mut c = ffmpeg();
    input(&mut c, file);
    let out = c.args(["-t", &format!("{seconds:.3}"), "-map", "0:a:0", "-f", "f32le", "-ac", "2", "-ar", "48000", "-"]).stderr(Stdio::piped()).output().map_err(missing)?;
    if !out.status.success() { return Err(format!("no sound in {}", file.display())) }
    let num = |b: &[u8]| f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    Ok(out.stdout.chunks_exact(8).map(|b| [num(b), num(&b[4..])]).collect())
}

/// How far a speaking mouth is open (0..1) and how wide it is (-1 round, 1 wide), 60 times a second.
pub fn mouth(file: &Path) -> Result<Vec<[f32; 2]>, String> {
    let sound = decode(file, 600.0)?;
    let bands = [Biquad::pass(b'b', 500.0, 0.8), Biquad::pass(b'b', 1900.0, 0.9), Biquad::pass(b'h', 5000.0, 0.7)];
    let mut power: Vec<[f64; 3]> = vec![[0.0; 3]; sound.len() / 800 + 1];
    for (k, mut f) in bands.into_iter().enumerate() {
        for (i, s) in sound.iter().enumerate() { power[i / 800][k] += f.run(f64::from(s[0] + s[1])).powi(2) }
    }
    let mut loud: Vec<f64> = power.iter().map(|p| p[0].sqrt()).collect();
    loud.sort_by(f64::total_cmp);
    // Almost the loudest moment, so one click does not close the mouth for the rest.
    let top = loud[loud.len() * 97 / 100].max(1e-3);
    let raw: Vec<[f32; 2]> = power.iter().map(|p| {
        let hiss = p[2] / (p[0] + p[1] + p[2] + 1e-9);
        let open = ((p[0].sqrt() / top - 0.06) * 1.25).clamp(0.0, 1.0).powf(0.7) * (1.0 - 0.8 * hiss);
        // The second formant is high for "ee" and low for "oo".
        let front = p[1] / (p[0] + p[1] + 1e-9);
        [open as f32, ((front.sqrt() - 0.32) * 3.2).clamp(-1.0, 1.0) as f32 * (open * 4.0).min(1.0) as f32]
    }).collect();
    // Lips are a little slower than sound, and start a little before it.
    Ok((0..raw.len()).map(|i| std::array::from_fn(|k| [1.0, 2.0, 2.0, 1.0].iter().enumerate().map(|(j, w)| raw[(i + j).min(raw.len() - 1)][k] * w / 6.0).sum())).collect())
}

/// Second-order filter (Audio EQ Cookbook forms).
#[derive(Clone, Copy, Default)]
struct Biquad { b: [f64; 3], a: [f64; 2], z: [f64; 2] }

impl Biquad {
    fn new(b: [f64; 3], a: [f64; 3]) -> Self { Biquad { b: b.map(|v| v / a[0]), a: [a[1] / a[0], a[2] / a[0]], z: [0.0; 2] } }
    fn pass(kind: u8, freq: f64, q: f64) -> Self {
        let w = TAU * freq.clamp(10.0, 20000.0) / RATE;
        let (c, k) = (w.cos(), w.sin() / (2.0 * q));
        let a = [1.0 + k, -2.0 * c, 1.0 - k];
        Self::new(match kind {
            b'l' => [(1.0 - c) / 2.0, 1.0 - c, (1.0 - c) / 2.0],
            b'h' => [(1.0 + c) / 2.0, -1.0 - c, (1.0 + c) / 2.0],
            _ => [k, 0.0, -k],
        }, a)
    }
    fn run(&mut self, x: f64) -> f64 {
        let y = self.b[0] * x + self.z[0];
        self.z = [self.b[1] * x - self.a[0] * y + self.z[1], self.b[2] * x - self.a[1] * y];
        y
    }
}

struct Noise(u32);
impl Noise {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0 as f64 / 2147483648.0 - 1.0
    }
}

/// Smooths the step of a saw or square wave.
fn blep(p: f64, d: f64) -> f64 {
    if p < d { let t = p / d; t + t - t * t - 1.0 } else if p > 1.0 - d { let t = (p - 1.0) / d; t * t + t + t + 1.0 } else { 0.0 }
}

pub fn length(n: &Props, fps: f64) -> f64 {
    let own = match n.s("kind") {
        "kick" => 0.45, "snare" => 0.25, "hat" => 0.08, "tick" => 0.04, "riser" => 1.5, "whoosh" => 0.6, "pad" => 3.0, "bell" => 2.0, "pluck" => 1.0, _ => 0.4,
    };
    n.opt("dur", 0.0).map_or(own, |d| d / fps).max(0.001)
}

fn note(n: &Props, seed: u32, fps: f64) -> Vec<Frame> {
    let kind = n.s("kind");
    let dur = length(n, fps);
    let (f0, f1) = (n.n("freq", 0.0), n.opt("to_freq", 0.0));
    // Attack and release that suit the kind; percussion decays by itself.
    let (attack, release) = match kind { "pad" => (400.0, 900.0), "riser" => (0.0, 30.0), "whoosh" => (0.0, 5.0), "sine" | "triangle" | "saw" | "square" | "noise" => (4.0, 60.0), _ => (0.3, 10.0) };
    let attack = n.opt("attack_ms", 0.0).unwrap_or(attack) / 1000.0;
    let release = (n.opt("release_ms", 0.0).unwrap_or(release) / 1000.0).min(dur);
    let len = (dur * RATE).round() as usize;
    let mut rnd = Noise(seed.wrapping_mul(0x9e3779b1) | 1);
    let mut cut = n.opt("cutoff", 0.0).map(|c| Biquad::pass(b'l', c, 0.7));
    let mut tone = match kind {
        "hat" => Biquad::pass(b'h', 7500.0, 0.8),
        "snare" => Biquad::pass(b'b', 2600.0, 0.6),
        "tick" => Biquad::pass(b'b', f1.map_or(3200.0, |_| f0), 1.4),
        _ => Biquad::pass(b'l', 1400.0, 0.7),
    };
    let mut phase = [0.0f64; 5];
    let mut string: Vec<f64> = (0..(RATE / f0).round().max(2.0) as usize).map(|_| rnd.next()).collect();
    if kind == "pluck" {
        // One smoothing pass takes the harshness off the pick.
        for i in 1..string.len() { string[i] = 0.5 * (string[i] + string[i - 1]) }
    }
    let pan = n.n("pan", 0.0);
    let gain = db(n.n("gain_db", 0.0));
    let (gl, gr) = (gain * (1.0 - pan.max(0.0)).sqrt(), gain * (1.0 + pan.min(0.0)).sqrt());
    (0..len).map(|i| {
        let t = i as f64 / RATE;
        let u = t / dur;
        let f = f1.map_or(f0, |f1| f0 * (f1 / f0).powf(u));
        let d = (f / RATE).min(0.45);
        let mut osc = |k: usize, d: f64| { let p = phase[k]; phase[k] = (p + d).fract(); p };
        let saw = |p: f64, d: f64| 2.0 * p - 1.0 - blep(p, d);
        let v = match kind {
            "triangle" => 1.0 - 4.0 * (osc(0, d) - 0.5).abs(),
            "saw" => 0.6 * saw(osc(0, d), d),
            "square" => { let p = osc(0, d); 0.5 * (if p < 0.5 { 1.0 } else { -1.0 } + blep(p, d) - blep((p + 0.5).fract(), d)) }
            "noise" => 0.5 * rnd.next(),
            "pluck" => {
                let k = i % string.len();
                let v = string[k];
                string[k] = 0.4985 * (v + string[(k + 1) % string.len()]);
                v
            }
            "bell" => [(1.0, 1.0, 1.0), (2.0, 0.6, 0.8), (2.76, 0.45, 0.5), (5.4, 0.25, 0.25), (8.93, 0.12, 0.12)].iter().enumerate()
                .map(|(k, (r, a, life))| a * (TAU * osc(k, (f * r / RATE).min(0.49))).sin() * (-5.0 * t / (dur * life)).exp()).sum::<f64>() * 0.45,
            "kick" => {
                let sweep = f0.clamp(40.0, 120.0) * 0.5 + 180.0 * (-t * 38.0).exp();
                (TAU * osc(0, sweep / RATE)).sin() * (-6.0 * u).exp() + 0.25 * rnd.next() * (-t * 900.0).exp()
            }
            "snare" => 1.4 * tone.run(rnd.next()) * (-7.0 * u).exp() + 0.4 * (TAU * osc(0, 190.0 / RATE)).sin() * (-t * 28.0).exp(),
            "hat" => 0.6 * tone.run(rnd.next()) * (-6.0 * u).exp(),
            "tick" => 1.8 * tone.run(rnd.next()) * (-9.0 * u).exp(),
            "riser" => {
                let sweep = 200.0 * 30f64.powf(u);
                if i % 32 == 0 { let z = tone.z; tone = Biquad::pass(b'b', sweep, 1.2); tone.z = z }
                (1.2 * tone.run(rnd.next()) + 0.12 * saw(osc(0, sweep / 2.0 / RATE), sweep / 2.0 / RATE)) * u * u
            }
            "whoosh" => {
                let bell = (PI * u).sin();
                if i % 32 == 0 { let z = tone.z; tone = Biquad::pass(b'b', 250.0 + 2200.0 * bell, 0.9); tone.z = z }
                1.3 * tone.run(rnd.next()) * bell * bell
            }
            "pad" => tone.run([-0.006, -0.002, 0.0, 0.003, 0.007].iter().enumerate().map(|(k, c)| { let d = d * (1.0 + c); saw(osc(k, d), d) }).sum::<f64>() * 0.22),
            _ => (TAU * osc(0, d)).sin(),
        };
        let v = cut.as_mut().map_or(v, |c| c.run(v));
        let v = v * if attack > 0.0 { (t / attack).min(1.0) } else { 1.0 } * if release > 0.0 { ((dur - t) / release).min(1.0) } else { 1.0 };
        [(v * gl) as f32, (v * gr) as f32]
    }).collect()
}

fn add(dst: &mut Vec<Frame>, at: i64, src: &[Frame]) {
    let end = at + src.len() as i64;
    if end > dst.len() as i64 { dst.resize(end as usize, [0.0; 2]) }
    for (i, s) in src.iter().enumerate().skip((-at).max(0) as usize) {
        let d = &mut dst[(at + i as i64) as usize];
        *d = [d[0] + s[0], d[1] + s[1]];
    }
}

/// Eight damped echoes and four diffusers per side (Schroeder and Moorer).
fn reverb(dry: &[Frame], seconds: f64) -> Vec<Frame> {
    let mut out = vec![[0f32; 2]; dry.len() + (seconds * RATE) as usize];
    for side in 0..2 {
        let spread = side * 23;
        let mut combs: Vec<(Vec<f64>, usize, f64, f64)> = [1214, 1293, 1390, 1476, 1548, 1623, 1695, 1760].iter().map(|n| {
            let n = n + spread;
            (vec![0.0; n], 0, 0.0, 10f64.powf(-3.0 * n as f64 / RATE / seconds))
        }).collect();
        let mut pass: Vec<(Vec<f64>, usize)> = [605, 480, 371, 245].iter().map(|n| (vec![0.0; n + spread], 0)).collect();
        for (i, o) in out.iter_mut().enumerate() {
            let x = dry.get(i).map_or(0.0, |d| (d[0] + d[1]) as f64 * 0.5);
            let mut y = 0.0;
            for (b, at, low, k) in &mut combs {
                let v = b[*at];
                y += v;
                *low = v * 0.75 + *low * 0.25;
                b[*at] = x + *low * *k;
                *at = (*at + 1) % b.len();
            }
            y *= 0.16;
            for (b, at) in &mut pass {
                let v = b[*at];
                b[*at] = y + v * 0.5;
                y = v - y * 0.5;
                *at = (*at + 1) % b.len();
            }
            o[side] = y as f32;
        }
    }
    out
}

struct Stem { at: i64, v: Vec<Frame> }

fn stem(film: &Film, c: &Clip, fps: f64) -> Result<Option<Stem>, String> {
    let m = &film.media[c.src];
    if !c.p.b("audio") { return Ok(None) }
    let (start, end) = (c.source(c.at), c.source(c.at + c.dur));
    let last = start.max(end) / fps + 0.1;
    let src = match &m.body {
        Body::Audio(f) => decode(f, last)?,
        Body::Video(_) => decode(&film.base.join(m.p.s("path")), last).unwrap_or_default(),
        Body::Comp(f) => mix(f)?,
        Body::Synth(notes) => {
            let mut v = vec![];
            for (i, n) in notes.iter().enumerate() {
                let at = n.n("at", 0.0) / fps;
                if at <= last { add(&mut v, (at * RATE).round() as i64, &note(n, i as u32 + 1, fps)) }
            }
            v
        }
        _ => return Ok(None),
    };
    if src.is_empty() { return Ok(None) }
    let at = (c.at / fps * RATE).round() as i64;
    let n = (c.dur / fps * RATE).round() as usize;
    let (fade_in, fade_out) = (c.p.n("fade_in", 0.0), c.p.n("fade_out", 0.0));
    // A cut in running sound would click, so the last 3 ms always fade.
    let fade_out = fade_out.max(0.003 * fps);
    let get = |i: i64| -> Frame { usize::try_from(i).ok().and_then(|i| src.get(i)).copied().unwrap_or([0.0; 2]) };
    let plain = c.speed.is_static() && c.speed.at(0.0, 0) == 1.0;
    let mut gains = [1.0; 2];
    let v = (0..n).map(|i| {
        let l = i as f64 / RATE * fps;
        if i % 64 == 0 {
            let g = db(c.p.n("gain_db", l));
            let pan = c.p.n("pan", l);
            gains = [g * (1.0 - pan.max(0.0)).sqrt(), g * (1.0 + pan.min(0.0)).sqrt()];
        }
        let arc = |x: f64| (x.clamp(0.0, 1.0) * PI / 2.0).sin();
        let k = if fade_in > 0.0 { arc(l / fade_in) } else { 1.0 } * arc((c.dur - l) / fade_out);
        let s = if plain { get((start / fps * RATE).round() as i64 + i as i64) } else {
            let p = (c.from + c.speed.integral(l)) / fps * RATE;
            let (j, f) = (p.floor(), p.fract() as f32);
            let [a, b, c, d] = [-1, 0, 1, 2].map(|o| get(j as i64 + o));
            std::array::from_fn(|s| b[s] + 0.5 * f * (c[s] - a[s] + f * (2.0 * a[s] - 5.0 * b[s] + 4.0 * c[s] - d[s] + f * (3.0 * (b[s] - c[s]) + d[s] - a[s]))))
        };
        [s[0] * (k * gains[0]) as f32, s[1] * (k * gains[1]) as f32]
    }).collect();
    Ok(Some(Stem { at, v }))
}

/// Everything before the master stage, as long as the film.
pub fn mix(film: &Film) -> Result<Vec<Frame>, String> {
    let fps = film.fps.0 / film.fps.1;
    let stems: Vec<Option<Stem>> = film.clips.iter().map(|c| stem(film, c, fps)).collect::<Result<_, _>>()?;
    if stems.iter().all(Option::is_none) { return Ok(vec![]) }
    let len = (film.frames as f64 / fps * RATE).round() as usize;
    let mut out = vec![[0f32; 2]; len];
    for (c, s) in film.clips.iter().zip(&stems) {
        let Some(s) = s else { continue };
        let mut v = s.v.clone();
        if let Some((d, by)) = c.duck.as_ref().and_then(|d| Some((d, stems[d.by].as_ref()?))) {
            let step = |ms: f64| 1.0 - (-1000.0 / (ms * RATE)).exp();
            let (down, up) = (step(d.attack), step(d.release));
            let (mut level, mut g) = (0f64, 0.0);
            for (i, f) in v.iter_mut().enumerate() {
                let o = usize::try_from(s.at + i as i64 - by.at).ok().and_then(|i| by.v.get(i)).copied().unwrap_or([0.0; 2]);
                level = (o[0].abs().max(o[1].abs()) as f64).max(level * 0.9995);
                let want = if level > 0.01 { d.db } else { 0.0 };
                g += (want - g) * if want < g { down } else { up };
                let k = db(g) as f32;
                *f = [f[0] * k, f[1] * k];
            }
        }
        let wet = c.p.f("reverb", 0.0);
        if wet > 0.0 {
            let r = reverb(&v, c.p.n("reverb_s", 0.0));
            for f in &mut v { *f = f.map(|x| x * (1.0 - wet * 0.5)) }
            add(&mut out, s.at, &r.iter().map(|f| f.map(|x| x * wet)).collect::<Vec<_>>());
        }
        add(&mut out, s.at, &v);
    }
    out.truncate(len);
    Ok(out)
}

/// Integrated loudness in LUFS, or `None` for silence.
pub fn loudness(v: &[Frame]) -> Option<f64> {
    let mut power = vec![0f64; v.len() / 4800];
    for side in 0..2 {
        let mut shelf = Biquad::new([1.53512485958697, -2.69169618940638, 1.19839281085285], [1.0, -1.69065929318241, 0.73248077421585]);
        let mut high = Biquad::new([1.0, -2.0, 1.0], [1.0, -1.99004745483398, 0.99007225036621]);
        for (i, f) in v.iter().enumerate() {
            let y = high.run(shelf.run(f[side] as f64));
            if let Some(p) = power.get_mut(i / 4800) { *p += y * y / 4800.0 }
        }
    }
    let blocks: Vec<f64> = if power.len() < 4 { vec![power.iter().sum::<f64>() / power.len().max(1) as f64] } else { power.windows(4).map(|w| w.iter().sum::<f64>() / 4.0).collect() };
    let lufs = |p: f64| -0.691 + 10.0 * p.log10();
    let mean = |floor: f64| {
        let k: Vec<f64> = blocks.iter().copied().filter(|p| lufs(*p) > floor).collect();
        (!k.is_empty()).then(|| lufs(k.iter().sum::<f64>() / k.len() as f64))
    };
    mean(mean(-70.0)? - 10.0)
}

/// Highest level between samples, per sample, by four-times oversampling.
fn peaks(v: &[Frame]) -> Vec<f32> {
    let taps: [[f32; 12]; 3] = std::array::from_fn(|p| std::array::from_fn(|k| {
        let x = k as f64 - 5.0 - (p + 1) as f64 / 4.0;
        ((PI * x).sin() / (PI * x) * (0.5 + 0.5 * (PI * x / 6.5).cos())) as f32
    }));
    (0..v.len()).map(|i| {
        let mut top = v[i][0].abs().max(v[i][1].abs());
        if top > 0.05 {
            for t in &taps {
                let mut s = [0f32; 2];
                for (k, w) in t.iter().enumerate() {
                    if let Some(f) = (i + k).checked_sub(5).and_then(|j| v.get(j)) { s = [s[0] + f[0] * w, s[1] + f[1] * w] }
                }
                top = top.max(s[0].abs()).max(s[1].abs());
            }
        }
        top
    }).collect()
}

pub fn true_peak_db(v: &[Frame]) -> f64 { 20.0 * (peaks(v).into_iter().fold(0f32, f32::max) as f64).max(1e-9).log10() }

/// Look-ahead limiter: the gain is down before the peak arrives and recovers in about 80 ms.
fn limit(v: &mut [Frame], ceiling: f64) {
    const AHEAD: usize = 240;
    let p = peaks(v);
    let top = db(ceiling - 0.05) as f32;
    if p.iter().all(|p| *p <= top) { return }
    let want: Vec<f32> = p.iter().map(|p| if *p > top { top / p } else { 1.0 }).collect();
    // Lowest wanted gain in the next AHEAD samples, then an average over the same span.
    let mut low = vec![1f32; v.len()];
    let mut q = std::collections::VecDeque::new();
    for i in (0..v.len()).rev() {
        while q.back().is_some_and(|j: &usize| want[*j] >= want[i]) { q.pop_back(); }
        q.push_back(i);
        while q.front().is_some_and(|j| *j > i + AHEAD) { q.pop_front(); }
        low[i] = want[q[0]];
    }
    let back = 1.0 - (-1.0 / (0.08 * RATE)).exp() as f32;
    let mut g = 1f32;
    for l in &mut low { g = if *l < g { *l } else { g + (*l - g) * back }; *l = g }
    // The sound before the film counts as already turned down, so a hit on sample 0 is caught too.
    let mut sum = AHEAD as f64 * low[0] as f64;
    for i in 0..v.len() {
        sum += low[i] as f64 - low[i.saturating_sub(AHEAD)] as f64;
        let k = (sum / AHEAD as f64) as f32;
        v[i] = [v[i][0] * k, v[i][1] * k];
    }
}

pub fn master(film: &Film) -> Result<Vec<Frame>, String> {
    let mut v = mix(film)?;
    let ceiling = film.master.n("peak_db", 0.0);
    let gain = |v: &mut [Frame], by: f64| { let k = db(by) as f32; v.iter_mut().for_each(|f| *f = [f[0] * k, f[1] * k]) };
    if let Some(want) = film.master.opt("lufs", 0.0) {
        // Limiting lowers the loudness a little, so aim again from the clean mix.
        let clean = v.clone();
        let mut lift = 0.0;
        for _ in 0..6 {
            let Some(now) = loudness(&v) else { break };
            if (want - now).abs() < 0.05 && lift != 0.0 { break }
            lift = (lift + want - now).min(60.0);
            v.clone_from(&clean);
            gain(&mut v, lift);
            limit(&mut v, ceiling);
        }
    }
    limit(&mut v, ceiling);
    Ok(v)
}

pub fn wav(v: &[Frame]) -> Vec<u8> {
    let n = (v.len() * 8) as u32;
    let mut b = Vec::with_capacity(44 + v.len() * 8);
    b.extend(b"RIFF");
    b.extend((36 + n).to_le_bytes());
    b.extend(b"WAVEfmt \x10\0\0\0\x03\0\x02\0");
    b.extend(48000u32.to_le_bytes());
    b.extend(384000u32.to_le_bytes());
    b.extend([8, 0, 32, 0]);
    b.extend(b"data");
    b.extend(n.to_le_bytes());
    for f in v { b.extend(f[0].to_le_bytes()); b.extend(f[1].to_le_bytes()) }
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(level: f64, seconds: f64) -> Vec<Frame> {
        (0..(seconds * RATE) as usize).map(|i| [(level * (TAU * 997.0 * i as f64 / RATE).sin()) as f32; 2]).collect()
    }

    #[test]
    fn loudness_matches_the_standard() {
        // EBU Tech 3341, case 1: a stereo 1 kHz sine at -23 dBFS reads -23 LUFS.
        let l = loudness(&sine(db(-23.0), 20.0)).unwrap();
        assert!((l + 23.0).abs() < 0.1, "{l}");
        assert!(loudness(&sine(0.0, 5.0)).is_none());
    }

    #[test]
    fn limiter_holds_the_true_peak() {
        let mut v = sine(1.8, 1.0);
        for (i, f) in v.iter_mut().enumerate() { if i % 9000 > 4000 { *f = f.map(|x| x * 0.1) } }
        limit(&mut v, -1.0);
        let p = true_peak_db(&v);
        assert!(p <= -0.95 && p > -2.0, "{p}");
    }

    #[test]
    fn interpolated_peaks_are_found() {
        // A quarter-rate sine at 45 degrees peaks 3 dB above its samples.
        let v: Vec<Frame> = (0..4800).map(|i| [((i as f64 * PI / 2.0 + PI / 4.0).sin() * 0.5) as f32; 2]).collect();
        assert!((true_peak_db(&v) + 6.02).abs() < 0.3, "{}", true_peak_db(&v));
    }
}
