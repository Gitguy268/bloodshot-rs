//! Puts the clips of one frame together.
use crate::draw::{self, Cmd, Mask, Mat, Outline, P2, Paint, Plane, Px, blend_mode, fill, mips, paint, premul, stroke};
use crate::film::{Body, Clip, Film, Media, Props};
use crate::{footage, fx, media, text, three};
use std::collections::HashMap;
use std::f64::consts::TAU;
use std::sync::{Arc, Mutex, PoisonError};

/// Pictures that are the same in every frame, by clip. Holds up to 256 MB.
#[derive(Default)]
pub struct Cache { v: HashMap<usize, Arc<Vec<Plane>>>, bytes: usize }

pub struct Renderer<'a> {
    pub film: &'a Film,
    cache: Mutex<Cache>,
    children: HashMap<usize, Renderer<'a>>,
    order: Vec<usize>,
    /// Threads for one path-traced picture.
    threads: usize,
    /// Small and noisy 3D, for checks and quick looks.
    draft: bool,
}

type Sources = HashMap<usize, Arc<Vec<Plane>>>;

struct Shot { n: f64, src: Sources, shift: HashMap<usize, (Mat, f64, Option<([f64; 2], f64)>)> }

impl<'a> Renderer<'a> {
    pub fn new(film: &'a Film, threads: usize, draft: bool) -> Self {
        let mut order: Vec<usize> = (0..film.clips.len()).filter(|i| {
            let c = &film.clips[*i];
            c.p.b("video") && !matches!(film.media[c.src].body, Body::Audio(_) | Body::Synth(_))
        }).collect();
        order.sort_by_key(|i| film.clips[*i].track);
        let children = film.media.iter().enumerate().filter_map(|(i, m)| match &m.body {
            Body::Comp(f) => Some((i, Renderer::new(f, threads, draft))),
            _ => None,
        }).collect();
        Renderer { film, cache: Mutex::default(), children, order, threads, draft }
    }

    fn media(&self, c: &Clip) -> &'a Media { &self.film.media[c.src] }

    fn remember(&self, key: usize, make: impl FnOnce() -> Result<Vec<Plane>, String>) -> Result<Arc<Vec<Plane>>, String> {
        let lock = || self.cache.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(p) = lock().v.get(&key) { return Ok(p.clone()) }
        let p = Arc::new(make()?);
        let size: usize = p.iter().map(|p| p.v.len() * 16).sum();
        let mut c = lock();
        if c.bytes + size <= 256 << 20 && c.v.insert(key, p.clone()).is_none() { c.bytes += size }
        Ok(p)
    }

    fn taps(&self, n: f64) -> Vec<f64> {
        let k = self.film.taps.max(1) as f64;
        let open = self.film.shutter / 360.0;
        (0..self.film.taps.max(1)).map(|i| (n + open * ((i as f64 + 0.5) / k - 0.5)).max(0.0)).collect()
    }

    /// Whether the clip looks different during the shutter time.
    fn moves(&self, i: usize, shot: &Shot, from: f64, to: f64) -> bool {
        let c = &self.film.clips[i];
        let (a, b) = (from - c.at, to - c.at);
        let m = self.media(c);
        let mut g = c.parent;
        while let Some(k) = g {
            let group = &self.film.groups[k];
            if group.transform.moves(from, to) { return true }
            g = group.parent;
        }
        let gen_moves = || {
            let (s, e) = (c.source(from), c.source(to));
            let inner = match &m.body {
                Body::Particles(_) => s != e,
                Body::Text(_, a, sel) => [a, sel].into_iter().flatten().any(|p| p.moves(s, e)),
                Body::Path(k) => k.windows(2).any(|k| k[0].0 < s.max(e) && k[1].0 > s.min(e)),
                _ => false,
            };
            inner || (!matches!(m.body, Body::Scene(_)) && m.p.moves(s, e))
        };
        c.pin.is_some() || shot.shift.contains_key(&i) || c.transform.moves(a, b) || c.p.moves(a, b) || c.effects.iter().any(|f| f.p.moves(a, b)) || gen_moves()
            || c.matte.as_ref().is_some_and(|m| self.moves(m.clip, shot, from, to))
    }

    pub fn frame(&self, n: f64) -> Result<Plane, String> {
        let film = self.film;
        let live = |i: usize| film.clips[i].live(n);
        let list: Vec<usize> = self.order.iter().copied().filter(|i| live(*i) && (!film.clips[*i].is_matte || film.clips[*i].p.b("matte_visible"))).collect();
        let mut shot = Shot { n, src: HashMap::new(), shift: HashMap::new() };
        for i in self.order.iter().copied().filter(|i| live(*i)) {
            if let Some(p) = self.source(i, n)? { shot.src.insert(i, p); }
        }
        for (k, i) in list.iter().enumerate() {
            let c = &film.clips[*i];
            let Some(t) = c.transition.as_ref().filter(|t| n < c.at + t.dur) else { continue };
            let u = ((n - c.at) / t.dur).clamp(0.0, 1.0);
            let e = u * u * (3.0 - 2.0 * u);
            let [w, h] = film.size.map(|v| v as f64);
            let old = list[..k].iter().rev().find(|j| film.clips[**j].track < c.track);
            let zoom = |s: f64| Mat::shift(w / 2.0, h / 2.0).then(Mat::scale(s, s)).then(Mat::shift(-w / 2.0, -h / 2.0));
            let away = |k: f64| Mat::shift((t.dir[0] * w * k).round(), (t.dir[1] * h * k).round());
            let (new, prev) = match t.kind.as_str() {
                "dissolve" => ((Mat::ID, u, None), None),
                "push" => ((away(e - 1.0), 1.0, None), Some(away(e))),
                "wipe" => ((Mat::ID, 1.0, Some((t.dir, e))), None),
                _ => ((zoom(0.85 + 0.15 * e), e, None), Some(zoom(1.0 + 0.15 * e))),
            };
            shot.shift.insert(*i, new);
            if let (Some(m), Some(j)) = (prev, old) { shot.shift.insert(*j, (m, 1.0, None)); }
        }
        let taps = self.taps(n);
        let (a, b) = (taps[0], taps[taps.len() - 1]);
        // Grain on top of everything belongs to the finished exposure, so it is added once, after motion blur.
        let grain = |i: &usize| {
            let c = &film.clips[*i];
            matches!(self.media(c).body, Body::Adjustment) && c.effects.iter().all(|f| f.kind == "film_grain") && !self.moves(*i, &shot, a, b)
        };
        let (list, top) = list.split_at(list.iter().rposition(|i| !grain(i)).map_or(0, |i| i + 1));
        let finish = |mut p: Plane| self.stack(&mut p, top, None, n, &shot).map(|()| p);
        let first = list.iter().position(|i| self.moves(*i, &shot, a, b)).unwrap_or(list.len());
        // An isolated group is drawn as one, so it cannot be split between still and moving parts.
        let first = list[..first].iter().position(|i| self.isolated(*i, None).is_some()).unwrap_or(first);
        let mut base = Plane::new(film.size[0], film.size[1], premul(film.background.unwrap_or([0.0; 4]), 1.0));
        self.stack(&mut base, &list[..first], None, n, &shot)?;
        if first == list.len() { return finish(base) }
        let taps = if list.iter().any(|i| self.moves(*i, &shot, a, b)) { taps } else { vec![n] };
        let mut sum = Plane::new(base.w, base.h, [0.0; 4]);
        let k = 1.0 / taps.len() as f32;
        for t in &taps {
            let mut p = base.clone();
            self.stack(&mut p, &list[first..], None, *t, &shot)?;
            if taps.len() == 1 { return finish(p) }
            for (s, v) in sum.v.iter_mut().zip(&p.v) { for i in 0..4 { s[i] += v[i] * k } }
        }
        finish(sum)
    }

    /// Pictures made once per frame: video, nested films and 3D.
    fn source(&self, i: usize, n: f64) -> Result<Option<Arc<Vec<Plane>>>, String> {
        let c = &self.film.clips[i];
        let s = c.source(n);
        let m = self.media(c);
        let shrink = |w: usize, h: usize| ((w as f64 / c.rect[2]).max(h as f64 / c.rect[3]).log2().ceil().max(0.0)) as usize + 1;
        Ok(match &m.body {
            Body::Video(v) => {
                let b = v.frame(s)?;
                Some(Arc::new(mips(Plane { w: v.w, h: v.h, v: media::pixels(&b) }, shrink(v.w, v.h))))
            }
            Body::Comp(f) => {
                let k = (f.fps.0 / f.fps.1) / (self.film.fps.0 / self.film.fps.1);
                let child = self.children.get(&c.src).ok_or("nested film is missing")?;
                let p = child.frame((s * k + 1e-6).floor())?;
                let l = shrink(p.w, p.h);
                Some(Arc::new(mips(p, l)))
            }
            Body::Scene(scene) => {
                let size = m.p.vec::<2>("size", 0.0).unwrap_or([c.rect[2], c.rect[3]]).map(|v| (v.round() as usize).max(1));
                let open = self.film.shutter / 360.0 * c.speed.at(n - c.at, 0).abs();
                let make = || Ok(mips(three::render(scene, &m.p, s, open, size, self.threads, self.draft), shrink(size[0], size[1])));
                Some(if scene.is_static(&m.p) { self.remember(i, make)? } else { Arc::new(make()?) })
            }
            _ => None,
        })
    }

    fn isolated(&self, i: usize, inside: Option<usize>) -> Option<usize> {
        let (mut g, mut found) = (self.film.clips[i].parent, None);
        while let Some(k) = g {
            if Some(k) == inside { break }
            let group = &self.film.groups[k];
            if group.p.b("isolate") || group.p.s("blend") != "normal" { found = Some(k) }
            g = group.parent;
        }
        found
    }

    fn stack(&self, dst: &mut Plane, list: &[usize], inside: Option<usize>, t: f64, shot: &Shot) -> Result<(), String> {
        let mut done = vec![];
        for (k, i) in list.iter().enumerate() {
            let Some(g) = self.isolated(*i, inside) else { self.clip(dst, *i, inside, t, shot)?; continue };
            if done.contains(&g) { continue }
            done.push(g);
            let part: Vec<usize> = list[k..].iter().copied().filter(|j| self.isolated(*j, inside) == Some(g)).collect();
            let mut p = Plane::new(dst.w, dst.h, [0.0; 4]);
            self.stack(&mut p, &part, Some(g), t, shot)?;
            let (mut o, mut up) = (1.0, Some(g));
            while let Some(k) = up.filter(|k| Some(*k) != inside) {
                o *= self.film.groups[k].transform.f("opacity", t);
                up = self.film.groups[k].parent;
            }
            flat(dst, &p, o, blend_mode(self.film.groups[g].p.s("blend")));
        }
        Ok(())
    }

    /// Full matrix of a clip, and its opacity up to the group it is drawn in.
    pub fn pose(&self, i: usize, inside: Option<usize>, t: f64) -> (Mat, f64) {
        let c = &self.film.clips[i];
        let l = (t - c.at).max(0.0);
        let mid = |r: [f64; 4]| [r[0] + r[2] / 2.0, r[1] + r[3] / 2.0];
        let mut m = matrix(&c.transform, l, mid(c.rect));
        let mut o = c.transform.n("opacity", l) * c.p.n("opacity", l);
        let (mut g, mut open) = (c.parent, true);
        while let Some(k) = g {
            let group = &self.film.groups[k];
            open &= Some(k) != inside;
            if open { o *= group.transform.n("opacity", t) }
            m = matrix(&group.transform, t, self.film.size.map(|v| v as f64 / 2.0)).then(m);
            g = group.parent;
        }
        (m, o)
    }

    /// Where a picture of w × h lands in the film, before the clip's transform.
    fn fit(c: &Clip, w: f64, h: f64, t: f64) -> Mat {
        let r = c.rect;
        let (kx, ky) = (r[2] / w, r[3] / h);
        let (kx, ky) = match c.p.s("fit") { "contain" => (kx.min(ky), kx.min(ky)), "cover" => (kx.max(ky), kx.max(ky)), _ => (kx, ky) };
        let a = c.p.vec::<2>("fit_align", t - c.at).unwrap_or([0.5; 2]);
        Mat([kx, 0.0, 0.0, ky, r[0] + (r[2] - w * kx) * a[0], r[1] + (r[3] - h * ky) * a[1]])
    }

    /// For a pinned clip, the way from its place on the key frame to where it is now.
    pub fn pinned(&self, i: usize, t: f64, n: f64) -> Option<fx::M3> {
        let c = &self.film.clips[i];
        let pin = c.pin.as_ref()?;
        let to = &self.film.clips[pin.to];
        let Body::Video(v) = &self.media(to).body else { return None };
        let full = |m: Mat| { let [a, b, c, d, e, f] = m.0; [[a, c, e], [b, d, f], [0.0, 0.0, 1.0]] };
        // The video shows whole frames; only the shutter moves between them.
        let shown = v.number(to.source(n));
        let now = pin.track.at(shown + (to.source(t) - to.source(n)) / (self.film.fps.0 / self.film.fps.1) * v.fps);
        let fit = full(Self::fit(to, v.w as f64, v.h as f64, n));
        let start = if pin.corners { fx::quad_map(c.rect, pin.track.region) } else { fx::invert3(&fit) };
        let calm = to.steady.as_ref().map_or(footage::ID, |s| s[(shown as usize).min(s.len() - 1)]);
        Some([fit, calm, now, start].iter().fold(full(self.pose(pin.to, None, t).0), |a, b| footage::by(&a, b)))
    }

    fn clip(&self, dst: &mut Plane, i: usize, inside: Option<usize>, t: f64, shot: &Shot) -> Result<(), String> {
        let c = &self.film.clips[i];
        let m = self.media(c);
        let l = (t - c.at).max(0.0);
        let (mut pose, mut opacity) = self.pose(i, inside, t);
        let mut wipe = None;
        if let Some((m, o, w)) = shot.shift.get(&i) { pose = m.then(pose); opacity *= o; wipe = *w; }
        let opacity = opacity as f32;
        if opacity <= 0.0 { return Ok(()) }
        let mode = blend_mode(c.p.s("blend"));
        let mut weight: Option<Vec<f32>> = None;
        if let Some(mt) = &c.matte {
            let mut p = Plane::new(dst.w, dst.h, [0.0; 4]);
            if self.film.clips[mt.clip].live(shot.n) { self.clip(&mut p, mt.clip, None, t, shot)? }
            weight = Some(p.v.iter().map(|v| {
                let a = if mt.luma { draw::luma(*v) } else { v[3] }.clamp(0.0, 1.0);
                if mt.invert { 1.0 - a } else { a }
            }).collect());
        }
        if let Some((d, e)) = wipe {
            let (w, h) = (dst.w as f64, dst.h as f64);
            let (span, soft) = (if d[0] != 0.0 { w } else { h }, if d[0] != 0.0 { w } else { h } * 0.04);
            let v = weight.get_or_insert_with(|| vec![1.0; dst.v.len()]);
            for (k, v) in v.iter_mut().enumerate() {
                let p = [(k % dst.w) as f64 + 0.5, (k / dst.w) as f64 + 0.5];
                let along = d[0] * p[0] + d[1] * p[1] + if d[0] + d[1] < 0.0 { span } else { 0.0 };
                *v *= ((e * (span + soft) - along) / soft).clamp(0.0, 1.0) as f32;
            }
        }
        let area = Outline::round_rect(c.rect, 0.0);
        if matches!(m.body, Body::Adjustment) {
            let mut p = dst.clone();
            self.effects(&mut p, c, l, shot, None)?;
            let mut lines = area.flatten(pose);
            if let Some(m) = self.pinned(i, t, shot.n) { for p in lines.iter_mut().flatten() { *p = footage::at(&m, *p) } }
            let Some(mask) = fill(&lines, [dst.w, dst.h]) else { return Ok(()) };
            for (k, a) in mask.v.iter().enumerate() {
                let k = (k / mask.w + mask.y) * dst.w + k % mask.w + mask.x;
                dst.v[k] = draw::mix(dst.v[k], p.v[k], a * opacity * weight.as_ref().map_or(1.0, |w| w[k]));
            }
            return Ok(());
        }
        let blank = || Plane::new(dst.w, dst.h, [0.0; 4]);
        let pinned = self.pinned(i, t, shot.n);
        if c.effects.is_empty() && pinned.is_none() {
            let Some(w) = weight else { return self.draw(dst, i, t, pose, opacity, mode, shot) };
            let mut p = blank();
            self.draw(&mut p, i, t, pose, 1.0, 0, shot)?;
            for (v, w) in p.v.iter_mut().zip(&w) { *v = draw::scale(*v, *w) }
            flat(dst, &p, opacity, mode);
            return Ok(());
        }
        let still = m.p.is_static() && c.effects.iter().all(|f| f.p.is_static() && !matches!(f.kind.as_str(), "film_grain" | "light_wrap" | "difference_key"))
            && match &m.body {
                Body::Solid | Body::Gradient | Body::Image(_) => true,
                Body::Text(_, a, s) => [a, s].into_iter().flatten().all(Props::is_static),
                Body::Path(k) => k.len() == 1,
                _ => false,
            };
        let k = pose.0;
        let levels = if pinned.is_some() { 6 } else { (1.0 / k[0].hypot(k[1]).min(k[2].hypot(k[3])).max(1e-3)).log2().ceil().max(0.0) as usize };
        let make = || -> Result<Vec<Plane>, String> {
            let mut p = blank();
            self.draw(&mut p, i, t, Mat::ID, 1.0, 0, shot)?;
            self.effects(&mut p, c, l, shot, Some((dst, pose)))?;
            Ok(mips(p, if still { 6.min(if c.transform.is_static() && c.parent.is_none() { levels } else { 6 }) } else { levels }))
        };
        let layer = if still { self.remember(i, make)? } else { Arc::new(make()?) };
        let Some(inv) = pose.inverse() else { return Ok(()) };
        if let Some(m) = pinned {
            let mask = Mask { x: 0, y: 0, w: dst.w, h: dst.h, v: weight.unwrap_or_else(|| vec![1.0; dst.v.len()]) };
            let [a, b, c, d, e, f] = inv.0;
            paint(dst, &mask, &Paint::Warp(&layer, footage::by(&[[a, c, e], [b, d, f], [0.0, 0.0, 1.0]], &fx::invert3(&m))), opacity, mode);
            return Ok(());
        }
        if pose == Mat::ID && weight.is_none() { flat(dst, &layer[0], opacity, mode); return Ok(()) }
        let full = Outline::round_rect([0.0, 0.0, dst.w as f64, dst.h as f64], 0.0);
        let Some(mut mask) = fill(&full.flatten(pose), [dst.w, dst.h]) else { return Ok(()) };
        if let Some(w) = weight {
            for (k, a) in mask.v.iter_mut().enumerate() { *a *= w[(k / mask.w + mask.y) * dst.w + k % mask.w + mask.x] }
        }
        paint(dst, &mask, &Paint::Image(&layer, inv), opacity, mode);
        Ok(())
    }

    fn effects(&self, p: &mut Plane, c: &Clip, l: f64, shot: &Shot, back: Option<(&Plane, Mat)>) -> Result<(), String> {
        for f in &c.effects {
            let mut plate = None;
            if let Some(k) = f.plate.filter(|k| self.film.clips[*k].live(shot.n)) {
                let mut q = Plane::new(p.w, p.h, [0.0; 4]);
                self.draw(&mut q, k, shot.n, Mat::ID, 1.0, 0, shot)?;
                plate = Some(q);
            }
            let back = if f.kind == "difference_key" { plate.as_ref().map(|q| (q, Mat::ID)) } else { back };
            fx::apply(p, f, l, shot.n as i64, c.rect, back);
        }
        Ok(())
    }

    /// Draws the source itself through `m`.
    fn draw(&self, dst: &mut Plane, i: usize, t: f64, m: Mat, opacity: f32, mode: u8, shot: &Shot) -> Result<(), String> {
        let c = &self.film.clips[i];
        let media = self.media(c);
        let p = &media.p;
        let s = c.source(t.max(c.at));
        let size = [dst.w, dst.h];
        let r = c.rect;
        let Some(inv) = m.inverse() else { return Ok(()) };
        let put = |dst: &mut Plane, mask: Option<Mask>, ink: &Paint, o: f32| if let Some(mask) = mask { paint(dst, &mask, ink, o * opacity, mode) };
        let picture = |dst: &mut Plane, l: &[Plane]| {
            let (w, h) = (l[0].w as f64, l[0].h as f64);
            let fit = Self::fit(c, w, h, t);
            let [kx, _, _, ky, x, y] = fit.0;
            let (x0, y0) = (x.max(r[0]), y.max(r[1]));
            let (x1, y1) = ((x + w * kx).min(r[0] + r[2]), (y + h * ky).min(r[1] + r[3]));
            let shape = Outline::round_rect([x0, y0, x1 - x0, y1 - y0], 0.0);
            let Some(back) = m.then(fit).inverse() else { return };
            let ink = match (&media.body, &c.steady) {
                (Body::Video(v), Some(calm)) => {
                    let [a, b, c, d, e, f] = back.0;
                    Paint::Warp(l, footage::by(&fx::invert3(&calm[(v.number(s) as usize).min(calm.len() - 1)]), &[[a, c, e], [b, d, f], [0.0, 0.0, 1.0]]))
                }
                _ => Paint::Image(l, back),
            };
            put(dst, fill(&shape.flatten(m), size), &ink, 1.0);
        };
        match &media.body {
            Body::Solid => {
                let ink = Paint::Flat(premul(p.color("color").unwrap_or_default(), p.f("alpha", 0.0)));
                put(dst, fill(&Outline::round_rect(r, p.n("radius", 0.0)).flatten(m), size), &ink, 1.0);
            }
            Body::Gradient => {
                let a = p.f("alpha", 0.0);
                let (from, to) = (premul(p.color("from").unwrap_or_default(), a), premul(p.color("to").unwrap_or_default(), a));
                let mid = [r[0] + r[2] / 2.0, r[1] + r[3] / 2.0];
                let ink = if p.b("radial") {
                    Paint::Radial(Mat::scale(2.0 / r[2], 2.0 / r[3]).then(Mat::shift(-mid[0], -mid[1])).then(inv), from, to)
                } else {
                    let (sn, cs) = p.n("angle", 0.0).to_radians().sin_cos();
                    let span = (r[2] * cs).abs() + (r[3] * sn).abs();
                    let at = |q: P2| { let q = inv.at(q); ((q[0] - mid[0]) * cs + (q[1] - mid[1]) * sn) / span + 0.5 };
                    let o = at([0.0; 2]);
                    Paint::Linear([o as f32, (at([1.0, 0.0]) - o) as f32, (at([0.0, 1.0]) - o) as f32], from, to)
                };
                put(dst, fill(&Outline::round_rect(r, 0.0).flatten(m), size), &ink, 1.0);
            }
            Body::Image(l) => picture(dst, l),
            Body::Video(_) | Body::Comp(_) | Body::Scene(_) => if let Some(l) = shot.src.get(&i) { picture(dst, l) },
            Body::Captions(face, cues) => {
                let ink = Paint::Flat(premul(p.color("color").unwrap_or_default(), 1.0));
                for cue in cues.iter().filter(|q| s >= q.from && s < q.to) {
                    let z = p.n("size", 0.0);
                    let mut lines = vec![];
                    for (l, at) in text::block(face, &cue.text, z, 0.0, None, p.s("align"), p.s("valign"), r) { glyphs(&mut lines, face, &l, at, z, m) }
                    put(dst, fill(&lines, size), &ink, 1.0);
                }
            }
            Body::Text(face, anim, sel) => {
                let ink = Paint::Flat(premul(p.color("color").unwrap_or_default(), p.f("alpha", 0.0)));
                let z = p.n("size", 0.0);
                let block = text::block(face, p.s("text"), z, p.n("tracking_em", s), p.opt("line_height", s), p.s("align"), p.s("valign"), r);
                let track = self.film.media.iter().find(|o| p.get("text_path").is_some() && o.id == p.s("text_path"));
                let along = track.map(|o| path_lines(o, s, r));
                let mut lines = vec![];
                for (l, at) in &block {
                    if anim.is_none() && along.is_none() { glyphs(&mut lines, face, l, *at, z, m); continue }
                    let (rank, n) = text::ranks(l, sel.as_ref().map_or("characters", |q| q.s("basis")));
                    let len = along.as_ref().map(|a| length(&a[0]));
                    for (g, rank) in l.glyphs.iter().zip(rank) {
                        let mut place = Mat::shift(at[0] + g.x + g.w / 2.0, at[1]);
                        if let (Some(a), Some(len)) = (&along, len) {
                            let start = match p.s("align") { "left" => 0.0, "right" => len - l.w, _ => (len - l.w) / 2.0 };
                            let Some((q, angle)) = point_at(&a[0], start + p.n("path_offset", s) + g.x + g.w / 2.0) else { continue };
                            place = Mat::shift(q[0], q[1]).then(Mat::turn(angle));
                        }
                        let mut o = 1.0;
                        if let (Some(a), Some(q)) = (anim, sel) {
                            let shift = q.n("offset", s);
                            let k = rank.map_or(0.0, |i| text::weight(q.s("shape"), i, n, q.n("start", 0.0) + shift, q.n("end", 0.0) + shift)) * q.n("amount", s);
                            let v = |f: &str, rest: f64| rest + (a.n(f, s) - rest) * k;
                            place = place.then(Mat::shift(v("tx", 0.0), v("ty", 0.0))).then(Mat::turn(v("rotation", 0.0))).then(Mat::scale(v("scale_x", 1.0), v("scale_y", 1.0)));
                            o = v("opacity", 1.0).clamp(0.0, 1.0) as f32;
                        }
                        let (outline, k) = face.outline(g.id, z);
                        let part = outline.flatten(m.then(place).then(Mat::shift(-g.w / 2.0, 0.0)).then(k));
                        if o == 1.0 { lines.extend(part) } else { put(dst, fill(&part, size), &ink, o) }
                    }
                }
                put(dst, fill(&lines, size), &ink, 1.0);
            }
            Body::Path(_) => {
                let (shape, fit, box_len) = path_shape(media, s, r);
                let ink = |c: Px| Paint::Flat(premul(c, 1.0));
                if let Some(c) = p.color("fill") { put(dst, fill(&shape.flatten(m.then(fit)), size), &ink(c), 1.0) }
                if let Some(c) = p.color("stroke") {
                    // Flatten at the final scale, then measure the width in path units.
                    let k = (fit.0[0] * m.det().abs().sqrt()).max(1e-6);
                    let mut lines: Vec<Vec<P2>> = shape.flatten(Mat::scale(k, k)).into_iter().map(|l| l.into_iter().map(|p| [p[0] / k, p[1] / k]).collect()).collect();
                    let (a, b) = (p.n("trim_start", s) / 100.0, p.n("trim_end", s) / 100.0);
                    if a > 0.0 || b < 1.0 { lines = draw::trim(&lines, a, b) }
                    let w = p.n("stroke_width", s);
                    debug_assert!(box_len > 0.0);
                    if w > 0.0 { put(dst, stroke(&lines, w, m.then(fit), size), &ink(c), 1.0) }
                }
            }
            Body::Particles(bursts) => particles(dst, p, bursts, s, self.film.fps.0 / self.film.fps.1, r, m, opacity, mode),
            Body::Adjustment | Body::Audio(_) | Body::Synth(_) => {}
        }
        Ok(())
    }
}

fn flat(dst: &mut Plane, p: &Plane, opacity: f32, mode: u8) {
    for (d, s) in dst.v.iter_mut().zip(&p.v) {
        if s[3] > 0.0 || s[0] > 0.0 || s[1] > 0.0 || s[2] > 0.0 { *d = draw::blend(mode, draw::scale(*s, opacity), *d) }
    }
}

fn matrix(p: &Props, t: f64, anchor: P2) -> Mat {
    let a = [p.opt("anchor_x", t).unwrap_or(anchor[0]), p.opt("anchor_y", t).unwrap_or(anchor[1])];
    Mat::shift(p.n("tx", t) + a[0], p.n("ty", t) + a[1]).then(Mat::turn(p.n("rotation", t))).then(Mat::scale(p.n("scale_x", t), p.n("scale_y", t))).then(Mat::shift(-a[0], -a[1]))
}

/// A resting line sits on a whole pixel, which keeps its horizontal strokes sharp.
fn glyphs(out: &mut Vec<Vec<P2>>, face: &text::Face, l: &text::Line, at: P2, size: f64, m: Mat) {
    let at = [at[0], at[1].round()];
    for g in &l.glyphs {
        let (o, k) = face.outline(g.id, size);
        out.extend(o.flatten(m.then(Mat::shift(at[0] + g.x, at[1])).then(k)));
    }
}

fn path_shape(m: &Media, s: f64, r: [f64; 4]) -> (Outline, Mat, f64) {
    let Body::Path(keys) = &m.body else { return (Outline(vec![Cmd::M([0.0; 2])]), Mat::ID, 1.0) };
    let n = keys.partition_point(|k| k.0 <= s);
    let shape = match (n.checked_sub(1).map(|i| &keys[i]), keys.get(n)) {
        (Some(a), Some(b)) => a.1.morph(&b.1, (s - a.0) / (b.0 - a.0)),
        (Some(a), None) | (None, Some(a)) => a.1.clone(),
        (None, None) => Outline::default(),
    };
    let v = m.p.vec::<2>("viewbox", 0.0).unwrap_or([1.0; 2]);
    let k = (r[2] / v[0]).min(r[3] / v[1]);
    (shape, Mat([k, 0.0, 0.0, k, r[0] + (r[2] - v[0] * k) / 2.0, r[1] + (r[3] - v[1] * k) / 2.0]), v[0])
}

fn path_lines(m: &Media, s: f64, r: [f64; 4]) -> Vec<Vec<P2>> {
    let (shape, fit, _) = path_shape(m, s, r);
    shape.flatten(fit)
}

fn length(l: &[P2]) -> f64 { l.windows(2).map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1])).sum() }

fn point_at(l: &[P2], mut d: f64) -> Option<(P2, f64)> {
    if d < 0.0 { return None }
    for w in l.windows(2) {
        let v = [w[1][0] - w[0][0], w[1][1] - w[0][1]];
        let n = v[0].hypot(v[1]);
        if d <= n && n > 0.0 { return Some(([w[0][0] + v[0] * d / n, w[0][1] + v[1] * d / n], v[1].atan2(v[0]).to_degrees())) }
        d -= n;
    }
    None
}

/// Independent numbers in 0..1 for one particle.
fn dice(seed: u64, i: u64) -> impl FnMut() -> f64 {
    let mut s = seed ^ i.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    move || {
        s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ (z >> 31)) as f64 / 2f64.powi(64)
    }
}

fn particles(dst: &mut Plane, p: &Props, bursts: &[(f64, u32)], frame: f64, fps: f64, r: [f64; 4], m: Mat, opacity: f32, mode: u8) {
    let now = frame / fps;
    let seed = p.n("seed", 0.0) as u64;
    let (life, delay, rate) = (p.n("life_ms", 0.0) / 1000.0, p.n("delay_ms", 0.0) / 1000.0, p.n("rate", 0.0));
    // Birth time and stream number of everything that can still be alive.
    let mut alive: Vec<(f64, u64)> = vec![];
    let t = now - delay;
    if rate > 0.0 && t >= 0.0 {
        let first = ((t - life) * rate).floor().max(0.0) as u64;
        alive.extend((first..=(t * rate).floor() as u64).map(|i| (delay + i as f64 / rate, i)));
    }
    let mut id = 1u64 << 40;
    for (at, n) in bursts {
        let b = delay + at / fps;
        if now >= b && now - b < life { alive.extend((0..*n as u64).map(|k| (b, id + k))) }
        id += *n as u64;
    }
    let v2 = |n: &str| p.vec::<2>(n, 0.0).unwrap_or_default();
    let (origin, extent, push, gravity) = (v2("origin"), v2("extent"), v2("emitter_velocity"), v2("gravity"));
    let (drag, wind) = (p.n("drag", 0.0), [p.n("wind_x", 0.0), p.n("wind_y", 0.0)]);
    let floor = p.vec::<4>("plane", 0.0);
    let (size, fade) = (p.v3("size", 0.0), p.v3("fade", 0.0));
    let start = premul(p.color("color").unwrap_or_default(), 1.0);
    let last = p.color("end_color").map(|c| premul(c, 1.0));
    let mid = p.color("mid_color").map_or_else(|| draw::mix(start, last.unwrap_or(start), 0.5), |c| premul(c, 1.0));
    let last = last.unwrap_or(if p.color("mid_color").is_some() { mid } else { start });
    let curve = |v: [f32; 3], at: f32, u: f32| if u < at { v[0] + (v[1] - v[0]) * u / at } else { v[1] + (v[2] - v[1]) * (u - at) / (1.0 - at) };
    let grow = m.det().abs().sqrt();
    let glow = if p.s("blend") == "add" { 4 } else { mode };
    let inner = if p.s("blend") == "add" && mode != 0 { mode } else { glow };
    for (birth, i) in alive {
        let mut die = dice(seed, i);
        let d: [f64; 6] = std::array::from_fn(|_| die());
        let span = life * (1.0 - p.n("life_random", 0.0) * d[0]);
        let age = now - birth;
        if age < 0.0 || age >= span { continue }
        let key = birth * fps;
        let turn = |a: f64| [a.cos(), a.sin()];
        let ring = turn(d[1] * TAU);
        let (e, rad) = (extent, p.n("radius", 0.0));
        let offset = match p.s("shape") {
            "line" => [(d[1] - 0.5) * e[0], (d[1] - 0.5) * e[1]],
            "box" => [(d[1] - 0.5) * e[0], (d[2] - 0.5) * e[1]],
            "sphere" => ring.map(|v| v * rad * d[2].sqrt()),
            "shell" => ring.map(|v| v * rad),
            _ => [0.0; 2],
        };
        let from = [r[0] + origin[0] * r[2] + offset[0] + p.n("offset_x", key), r[1] + origin[1] * r[3] + offset[1] + p.n("offset_y", key)];
        let dir = turn((p.n("angle", key) + (d[3] * 2.0 - 1.0) * p.n("spread", 0.0)).to_radians());
        let v = p.n("speed", key) * (1.0 - p.n("speed_random", 0.0) * d[4]);
        let vel = [dir[0] * v + push[0], dir[1] * v + push[1]];
        let (pos, vel) = fly(from, vel, gravity, wind, drag, age, floor, p.n("bounce_damping", 0.0), p.n("friction", 0.0));
        let u = (age / span) as f32;
        let radius = curve(size, p.f("size_at", 0.0), u) as f64 * p.n("size_scale", frame) * grow;
        let a = curve(fade, p.f("fade_at", 0.0), u) * p.f("alpha", frame) * opacity;
        if radius <= 0.0 || a <= 0.0 { continue }
        let at = p.f("color_at", 0.0);
        let ink = if u < at { draw::mix(start, mid, u / at) } else { draw::mix(mid, last, (u - at) / (1.0 - at)) };
        let tail = p.n("streak_ms", frame) / 1000.0;
        let head = m.at(pos);
        let end = m.at([pos[0] - vel[0] * tail, pos[1] - vel[1] * tail]);
        dot(dst, head, end, radius, draw::scale(ink, a), inner);
    }
}

/// Position and velocity after `t` seconds. Closed form in free flight, small steps with a floor.
fn fly(mut p: P2, mut v: P2, g: P2, wind: P2, drag: f64, t: f64, floor: Option<[f64; 4]>, damping: f64, friction: f64) -> (P2, P2) {
    let step = |p: P2, v: P2, t: f64| {
        if drag < 1e-6 { return ([0, 1].map(|i| p[i] + v[i] * t + 0.5 * g[i] * t * t), [0, 1].map(|i| v[i] + g[i] * t)) }
        let e = (-drag * t).exp();
        let end = [0, 1].map(|i| wind[i] + g[i] / drag);
        ([0, 1].map(|i| p[i] + end[i] * t + (v[i] - end[i]) * (1.0 - e) / drag), [0, 1].map(|i| end[i] + (v[i] - end[i]) * e))
    };
    let Some([x0, y0, x1, y1]) = floor else { return step(p, v, t) };
    let len = (x1 - x0).hypot(y1 - y0).max(1e-9);
    let (along, up) = ([(x1 - x0) / len, (y1 - y0) / len], [(y1 - y0) / len, -(x1 - x0) / len]);
    let n = (t * 120.0).ceil().max(1.0);
    for _ in 0..n as usize {
        (p, v) = step(p, v, t / n);
        let q = [p[0] - x0, p[1] - y0];
        let (depth, s) = (q[0] * up[0] + q[1] * up[1], q[0] * along[0] + q[1] * along[1]);
        let (into, slide) = (v[0] * up[0] + v[1] * up[1], v[0] * along[0] + v[1] * along[1]);
        if depth < 0.0 && into < 0.0 && depth > -len * 0.05 - 32.0 && (0.0..=len).contains(&s) {
            let (b, f) = (-into * (1.0 - damping), slide * (1.0 - friction));
            p = [0, 1].map(|i| p[i] - up[i] * depth);
            v = [0, 1].map(|i| up[i] * b + along[i] * f);
        }
    }
    (p, v)
}

fn dot(dst: &mut Plane, a: P2, b: P2, r: f64, ink: Px, mode: u8) {
    let thin = (2.0 * r).min(1.0);
    let lo = |k: usize, n: usize| (a[k].min(b[k]) - r - 1.0).floor().clamp(0.0, n as f64) as usize;
    let hi = |k: usize, n: usize| (a[k].max(b[k]) + r + 1.0).ceil().clamp(0.0, n as f64) as usize;
    let d = [b[0] - a[0], b[1] - a[1]];
    let len2 = d[0] * d[0] + d[1] * d[1];
    for y in lo(1, dst.h)..hi(1, dst.h) {
        for x in lo(0, dst.w)..hi(0, dst.w) {
            let q = [x as f64 + 0.5 - a[0], y as f64 + 0.5 - a[1]];
            let u = if len2 > 0.0 { ((q[0] * d[0] + q[1] * d[1]) / len2).clamp(0.0, 1.0) } else { 0.0 };
            let dist = (q[0] - d[0] * u).hypot(q[1] - d[1] * u);
            let c = (r + 0.5 - dist).clamp(0.0, 1.0) * thin * (1.0 - u);
            if c > 0.0 {
                let o = &mut dst.v[y * dst.w + x];
                *o = draw::blend(mode, draw::scale(ink, c as f32), *o);
            }
        }
    }
}
