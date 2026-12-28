//! Finds what an agent cannot see from the JSON alone.
use crate::comp::Renderer;
use crate::draw::{Mat, Plane, luma};
use crate::film::{Body, Film, srgb_encode};
use crate::{audio, render, text};
use serde_json::{Value, json};

struct Words { clip: usize, bounds: [f64; 4], color: [f32; 4], name: String }

/// Ink boxes of all readable text in a frame.
fn words(r: &Renderer, film: &Film, n: f64) -> Vec<Words> {
    let mut out = vec![];
    for (i, c) in film.clips.iter().enumerate().filter(|(_, c)| c.live(n) && c.p.b("video") && !c.is_matte) {
        let m = &film.media[c.src];
        let s = c.source(n);
        let (face, string) = match &m.body {
            Body::Text(f, _, _) if m.p.get("text_path").is_none() => (f, m.p.s("text").to_string()),
            Body::Captions(f, cues) => match cues.iter().find(|q| s >= q.from && s < q.to) { Some(q) => (f, q.text.clone()), None => continue },
            _ => continue,
        };
        let (pose, opacity) = r.pose(i, None, n);
        let pin = r.pinned(i, n, n);
        if opacity < 0.5 { continue }
        let z = m.p.n("size", 0.0);
        let mut b = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
        for (l, at) in text::block(face, &string, z, m.p.n("tracking_em", s), m.p.opt("line_height", s), m.p.s("align"), m.p.s("valign"), c.rect) {
            let Some(k) = face.ink(&l, z) else { continue };
            for (x, y) in [(k[0], k[1]), (k[2], k[1]), (k[0], k[3]), (k[2], k[3])] {
                let p = pose.at([at[0] + x, at[1] + y]);
                let p = pin.map_or(p, |m| crate::footage::at(&m, p));
                b = [b[0].min(p[0]), b[1].min(p[1]), b[2].max(p[0]), b[3].max(p[1])];
            }
        }
        if b[0] < b[2] { out.push(Words { clip: i, bounds: b, color: m.p.color("color").unwrap_or_default(), name: string.replace('\n', " ").chars().take(24).collect() }) }
    }
    out
}

/// Scripts whose letters join, stack or run right to left.
fn needs_shaping(c: char) -> bool {
    matches!(c as u32, 0x0590..=0x08FF | 0x0900..=0x0DFF | 0x0E00..=0x109F | 0x1780..=0x17FF | 0x1800..=0x18AF | 0xFB1D..=0xFDFF | 0xFE70..=0xFEFF)
}

const GRID: usize = 16;
fn cells(p: &Plane) -> Vec<f32> {
    let mut v = vec![0.0; GRID * GRID];
    let mut n = vec![0f32; GRID * GRID];
    for (i, c) in p.v.iter().enumerate().step_by(3) {
        let k = (i / p.w * GRID / p.h) * GRID + i % p.w * GRID / p.w;
        v[k] += luma(*c).clamp(0.0, 1.0);
        n[k] += 1.0;
    }
    v.iter().zip(&n).map(|(v, n)| v / n.max(1.0)).collect()
}

pub fn run(film: &Film, threads: usize) -> Result<Value, String> {
    let fps = film.fps.0 / film.fps.1;
    let mut warn: Vec<Value> = vec![];
    let r = Renderer::new(film, 1, true);
    let name = |i: usize| &film.clips[i].id;

    for m in &film.media {
        let (Body::Text(f, ..) | Body::Captions(f, _)) = &m.body else { continue };
        let all: String = if let Body::Captions(_, q) = &m.body { q.iter().map(|q| q.text.as_str()).collect() } else { m.p.s("text").into() };
        let gone: String = f.line(&all.replace('\n', ""), 10.0, 0.0).glyphs.iter().filter(|g| g.id.is_none()).map(|g| g.ch).take(8).collect();
        if !gone.is_empty() { warn.push(json!({"at": format!("media.{}", m.id), "problem": format!("the font has no letters for \"{gone}\""), "fix": "set font to a file that has them"})) }
        if all.chars().any(needs_shaping) { warn.push(json!({"at": format!("media.{}", m.id), "problem": "this script needs shaping, which is not supported; letters will not join or order correctly", "fix": "use a picture of the text"})) }
    }
    for c in &film.clips {
        if let Body::Video(v) = &film.media[c.src].body {
            let end = c.source(c.at).max(c.source(c.at + c.dur)) / fps;
            if end > v.seconds + 1.5 / fps { warn.push(json!({"at": format!("clips.{}", c.id), "problem": format!("plays to {end:.2}s, but the video lasts {:.2}s; the last picture freezes", v.seconds), "fix": "shorten duration"})) }
        }
    }

    // Text is judged a third, half and two thirds into each clip, when it should be at rest.
    let mut seen: Vec<(usize, usize, &str)> = vec![];
    let mut looks: Vec<(usize, Words)> = vec![];
    for i in 0..film.clips.len() {
        let c = &film.clips[i];
        for u in [0.34, 0.5, 0.67] {
            let n = (c.at + c.dur * u).floor();
            let all = words(&r, film, n);
            let Some(w) = all.iter().find(|w| w.clip == i) else { continue };
            let b = w.bounds;
            let (sw, sh) = (film.size[0] as f64, film.size[1] as f64);
            let mut add = |other: usize, kind: &'static str, v: Value| if !seen.contains(&(i, other, kind)) { seen.push((i, other, kind)); warn.push(v) };
            if b[0] < -0.5 || b[1] < -0.5 || b[2] > sw + 0.5 || b[3] > sh + 0.5 {
                add(i, "out", json!({"at": format!("clips.{}", c.id), "frame": n, "problem": format!("text \"{}\" leaves the frame: ink box {:?}", w.name, b.map(f64::round)), "fix": "smaller size, a line break or another rect"}));
            }
            for o in all.iter().filter(|o| o.clip > i) {
                let q = o.bounds;
                let (x, y) = (b[2].min(q[2]) - b[0].max(q[0]), b[3].min(q[3]) - b[1].max(q[1]));
                let small = ((b[2] - b[0]) * (b[3] - b[1])).min((q[2] - q[0]) * (q[3] - q[1]));
                if x > 0.0 && y > 0.0 && x * y > small * 0.08 {
                    add(o.clip, "over", json!({"at": format!("clips.{}", c.id), "frame": n, "problem": format!("text \"{}\" overlaps \"{}\" ({})", w.name, o.name, name(o.clip)), "fix": "move one rect or change the timing"}));
                }
            }
        }
        let n = (c.at + c.dur * 0.5).floor();
        if let Some(w) = words(&r, film, n).into_iter().find(|w| w.clip == i) { looks.push((n as usize, w)) }
    }

    let step = film.frames.div_ceil(1800);
    let mut list: Vec<usize> = (0..film.frames).step_by(step).chain(looks.iter().map(|l| l.0)).collect();
    list.sort_unstable();
    list.dedup();
    let mut grid: Vec<(usize, Vec<f32>, f32)> = vec![];
    render::frames(film, &list, threads, true, |p| p, |n, p| {
        for (_, w) in looks.iter().filter(|l| l.0 == n) {
            // Compare the letters' color with the pixels in their box that look least like them.
            let b = w.bounds;
            let span = |v: f64, n: usize| v.clamp(0.0, n as f64) as usize;
            let mut around: Vec<f32> = vec![];
            for y in (span(b[1], p.h)..span(b[3], p.h)).step_by(2) { for x in (span(b[0], p.w)..span(b[2], p.w)).step_by(2) { around.push(luma(p.v[y * p.w + x]).clamp(0.0, 1.0)) } }
            if around.len() < 16 { continue }
            let ink = luma(w.color);
            around.sort_by(|a, b| (b - ink).abs().total_cmp(&(a - ink).abs()));
            let back = around[around.len() / 8];
            let ratio = (ink.max(back) + 0.05) / (ink.min(back) + 0.05);
            if ratio < 3.0 { warn.push(json!({"at": format!("clips.{}", name(w.clip)), "frame": n, "problem": format!("text \"{}\" has a contrast of {ratio:.1}:1", w.name), "fix": "aim for 4.5:1 with another color, a shadow or a plate behind it"})) }
        }
        let (lo, hi) = p.v.iter().step_by(7).fold((1f32, 0f32), |(a, b), c| { let l = srgb_encode(luma(*c).clamp(0.0, 1.0)); (a.min(l), b.max(l)) });
        if n % step == 0 { grid.push((n, cells(&p), hi - lo)) }
        Ok(())
    })?;

    // Empty pictures, apart from a short lead-in or tail.
    let mut run: Option<(usize, usize)> = None;
    for g in grid.iter().map(Some).chain([None]) {
        match (g.filter(|g| g.2 < 0.02), run) {
            (Some(g), Some((a, _))) => run = Some((a, g.0)),
            (Some(g), None) => run = Some((g.0, g.0)),
            (None, Some((a, b))) => {
                if (b + step - a) as f64 / fps > 0.4 { warn.push(json!({"frame": a, "problem": format!("the picture is empty from frame {a} to {b}"), "fix": "add a clip there or close the gap"})) }
                run = None;
            }
            _ => {}
        }
    }
    if step == 1 {
        // A lone large change away from any cut is usually a wrong key or a missing ease.
        let d: Vec<f32> = grid.windows(2).map(|w| w[0].1.iter().zip(&w[1].1).map(|(a, b)| (srgb_encode(*a) - srgb_encode(*b)).abs()).sum::<f32>() / (GRID * GRID) as f32).collect();
        let cut = |n: f64| film.clips.iter().any(|c| (c.at.ceil() - n).abs() < 1.5 || ((c.at + c.dur).ceil() - n).abs() < 1.5);
        let mut jumps = 0;
        for i in 1..d.len().saturating_sub(1) {
            if d[i] > 0.05 && d[i] > 6.0 * d[i - 1].max(d[i + 1]).max(0.003) && !cut(i as f64 + 1.0) {
                jumps += 1;
                if jumps <= 5 { warn.push(json!({"frame": i + 1, "problem": "the picture jumps between two frames without a cut", "fix": "look at stills around it; add an ease or more frames"})) }
            }
        }
        // General flashes: a quarter of the picture swings by a tenth of full brightness, over three times a second.
        let mut swings: Vec<(usize, bool)> = vec![];
        let mut last = grid.first().map(|g| g.1.clone()).unwrap_or_default();
        for g in &grid {
            let (mut up, mut down) = (0, 0);
            for (a, b) in g.1.iter().zip(&last).filter(|(a, b)| a.min(**b) < 0.8) {
                if a - b >= 0.1 { up += 1 }
                if b - a >= 0.1 { down += 1 }
            }
            if up.max(down) * 4 < GRID * GRID { continue }
            if swings.last().is_none_or(|s| s.1 != (up > down)) { swings.push((g.0, up > down)) }
            last.clone_from(&g.1);
        }
        if let Some(w) = swings.windows(7).find(|w| ((w[6].0 - w[0].0) as f64) < fps) {
            warn.push(json!({"frame": w[0].0, "problem": "more than three flashes in one second, a seizure risk", "fix": "flash less often, or make the flashes smaller or dimmer"}));
        }
    }

    let sound = audio::mix(film)?;
    let done = if sound.is_empty() { vec![] } else { audio::master(film)? };
    let level = audio::loudness(&done);
    if !sound.is_empty() {
        let peak = audio::true_peak_db(&sound);
        match audio::loudness(&sound) {
            None => warn.push(json!({"at": "sound", "problem": "the sound is silent", "fix": "check gain_db, in and the clip times"})),
            Some(l) => {
                if peak > 3.0 && film.master.get("lufs").is_none() { warn.push(json!({"at": "sound", "problem": format!("the mix peaks {peak:.1} dB over full scale and gets squashed"), "fix": "lower gain_db, or set master.lufs"})) }
                if film.master.get("lufs").is_none() && l < -30.0 { warn.push(json!({"at": "sound", "problem": format!("the mix is quiet: {l:.1} LUFS"), "fix": "set master.lufs to -14 for web video"})) }
                if let (Some(want), Some(got)) = (film.master.opt("lufs", 0.0), level) { if (want - got).abs() > 0.5 { warn.push(json!({"at": "sound", "problem": format!("the peaks keep the mix at {got:.1} LUFS instead of {want}"), "fix": "lower the loudest hits"})) } }
            }
        }
    }
    let round = |v: f64| (v * 10.0).round() / 10.0;
    Ok(json!({"ok": warn.is_empty(), "size": film.size, "fps": fps, "frames": film.frames, "seconds": round(film.frames as f64 / fps), "lufs": level.map(round), "warnings": warn}))
}

/// Tiles with their frame numbers, at most 1600 pixels wide.
pub fn sheet(film: [usize; 2], rate: f64, shots: &[(usize, Plane)]) -> Plane {
    let cols = (shots.len() as f64 * film[1] as f64 / film[0] as f64 * 1.6).sqrt().ceil().clamp(1.0, shots.len() as f64) as usize;
    let w = (1600 / cols - 8).min(film[0]);
    let h = w * film[1] / film[0];
    let bar = 22;
    let mut out = Plane::new(cols * (w + 8) + 8, shots.len().div_ceil(cols) * (h + 8 + bar) + 8, [0.03, 0.03, 0.03, 1.0]);
    let face = text::Face::builtin();
    let size = [out.w, out.h];
    for (i, (n, p)) in shots.iter().enumerate() {
        let (x, y) = ((8 + i % cols * (w + 8)) as f64, (8 + i / cols * (h + 8 + bar)) as f64);
        let k = w as f64 / p.w as f64;
        let l = crate::draw::mips(p.clone(), 8);
        let tile = crate::draw::Outline::round_rect([x, y, w as f64, h as f64], 0.0);
        let Some(m) = crate::draw::fill(&tile.flatten(Mat::ID), size) else { continue };
        crate::draw::paint(&mut out, &m, &crate::draw::Paint::Image(&l, Mat::scale(1.0 / k, 1.0 / k).then(Mat::shift(-x, -y))), 1.0, 0);
        let line = face.line(&format!("f{n}  {:.2}s", *n as f64 / rate), 15.0, 0.04);
        let ink: Vec<_> = line.glyphs.iter().flat_map(|g| { let (o, k) = face.outline(g.id, 15.0); o.flatten(Mat::shift(x + 2.0 + g.x, y + h as f64 + 17.0).then(k)) }).collect();
        if let Some(m) = crate::draw::fill(&ink, size) { crate::draw::paint(&mut out, &m, &crate::draw::Paint::Flat([0.8, 0.8, 0.8, 1.0]), 1.0, 0) }
    }
    out
}
