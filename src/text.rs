//! Fonts and lines of glyphs. One glyph per character, with pair kerning but no script shaping.
use crate::draw::{Cmd, Mat, Outline, P2};
use std::path::Path;
use std::sync::{Arc, OnceLock};
use ttf_parser::{GlyphId, gpos::{PairAdjustment, PositioningSubtable}};

static ANTON: &[u8] = include_bytes!("../fonts/anton.ttf");

pub struct Face { f: ttf_parser::Face<'static>, em: f64 }

pub struct Glyph { pub ch: char, pub id: Option<GlyphId>, pub x: f64, pub w: f64 }

pub struct Line { pub glyphs: Vec<Glyph>, pub w: f64 }

struct Pen { out: Vec<Cmd>, at: P2 }
impl ttf_parser::OutlineBuilder for Pen {
    fn move_to(&mut self, x: f32, y: f32) { self.at = [x as f64, y as f64]; self.out.push(Cmd::M(self.at)) }
    fn line_to(&mut self, x: f32, y: f32) { self.at = [x as f64, y as f64]; self.out.push(Cmd::L(self.at)) }
    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        let (c, e) = ([x1 as f64, y1 as f64], [x as f64, y as f64]);
        let m = |a: P2| [0, 1].map(|k| a[k] + 2.0 / 3.0 * (c[k] - a[k]));
        self.out.push(Cmd::C(m(self.at), m(e), e));
        self.at = e;
    }
    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        self.at = [x as f64, y as f64];
        self.out.push(Cmd::C([x1 as f64, y1 as f64], [x2 as f64, y2 as f64], self.at));
    }
    fn close(&mut self) { self.out.push(Cmd::Z) }
}

impl Face {
    pub fn builtin() -> Arc<Face> {
        static F: OnceLock<Arc<Face>> = OnceLock::new();
        F.get_or_init(|| Face::parse(ANTON, 0).expect("the built-in font parses")).clone()
    }

    fn parse(data: &'static [u8], ix: u32) -> Result<Arc<Face>, String> {
        let f = ttf_parser::Face::parse(data, ix).map_err(|e| format!("cannot read font: {e}"))?;
        let em = f.units_per_em() as f64;
        Ok(Arc::new(Face { f, em }))
    }

    pub fn open(base: &Path, name: &str) -> Result<Arc<Face>, String> {
        if name == "anton" { return Ok(Face::builtin()) }
        let (file, ix) = match name.rsplit_once('#') {
            Some((f, i)) => (f, i.parse().map_err(|_| "expected a face number after #".to_string())?),
            None => (name, 0),
        };
        // Fonts live as long as the process, which renders one film and exits.
        let data = crate::film::read_limited(&base.join(file))?;
        Face::parse(Box::leak(data.into_boxed_slice()), ix)
    }

    /// Ascent and descent above and below the baseline, both positive, in ems.
    pub fn metrics(&self) -> (f64, f64) {
        let h = self.f.tables().hhea;
        (h.ascender as f64 / self.em, -h.descender as f64 / self.em)
    }

    fn kern(&self, a: GlyphId, b: GlyphId) -> f64 {
        let t = self.f.tables();
        if let Some(g) = t.gpos {
            if let Some(feature) = g.features.into_iter().find(|f| f.tag == ttf_parser::Tag::from_bytes(b"kern")) {
                for lookup in feature.lookup_indices.into_iter().filter_map(|i| g.lookups.get(i)) {
                    for sub in lookup.subtables.into_iter::<PositioningSubtable>() {
                        let PositioningSubtable::Pair(p) = sub else { continue };
                        let found = match p {
                            PairAdjustment::Format1 { coverage, sets } => coverage.get(a).and_then(|i| sets.get(i)).and_then(|s| s.get(b)),
                            PairAdjustment::Format2 { coverage, classes, matrix } => coverage.get(a).and_then(|_| matrix.get((classes.0.get(a), classes.1.get(b)))),
                        };
                        if let Some((v, _)) = found { return v.x_advance as f64 }
                    }
                }
                return 0.0;
            }
        }
        t.kern.into_iter().flat_map(|k| k.subtables).filter(|s| s.horizontal && !s.variable).find_map(|s| s.glyphs_kerning(a, b)).unwrap_or(0) as f64
    }

    pub fn line(&self, text: &str, size: f64, tracking: f64) -> Line {
        let k = size / self.em;
        let (mut x, mut glyphs) = (0.0, Vec::<Glyph>::new());
        for ch in text.chars() {
            let ch = if ch == '\t' { ' ' } else { ch };
            let id = self.f.glyph_index(ch);
            if let Some(p) = glyphs.last() {
                x += tracking * size;
                if let (Some(a), Some(b)) = (p.id, id) { x += self.kern(a, b) * k }
            }
            let w = self.f.glyph_hor_advance(id.unwrap_or(GlyphId(0))).unwrap_or(0) as f64 * k;
            glyphs.push(Glyph { ch, id, x, w });
            x += w;
        }
        Line { glyphs, w: x }
    }

    /// Outline with the baseline at y = 0 and y pointing down.
    pub fn outline(&self, id: Option<GlyphId>, size: f64) -> (Outline, Mat) {
        let mut pen = Pen { out: vec![], at: [0.0; 2] };
        self.f.outline_glyph(id.unwrap_or(GlyphId(0)), &mut pen);
        (Outline(pen.out), Mat::scale(size / self.em, -size / self.em))
    }

    /// Ink box of a line: left, top, right, bottom around its baseline start.
    pub fn ink(&self, l: &Line, size: f64) -> Option<[f64; 4]> {
        let k = size / self.em;
        l.glyphs.iter().filter_map(|g| {
            let b = self.f.glyph_bounding_box(g.id?)?;
            Some([g.x + b.x_min as f64 * k, -b.y_max as f64 * k, g.x + b.x_max as f64 * k, -b.y_min as f64 * k])
        }).reduce(|a, b| [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])])
    }
}

pub const LINE: f64 = 16.0 / 13.0;

/// Baseline starts for each line of a block inside `rect`.
pub fn block(face: &Face, text: &str, size: f64, tracking: f64, height: Option<f64>, align: &str, valign: &str, rect: [f64; 4]) -> Vec<(Line, P2)> {
    let lh = height.unwrap_or(size * LINE);
    let lines: Vec<&str> = text.split('\n').collect();
    let total = lh * lines.len() as f64;
    let side = |s: &str, space: f64| match s { "left" | "top" => 0.0, "right" | "bottom" => space, _ => space * 0.5 };
    let top = rect[1] + side(valign, rect[3] - total);
    let (asc, desc) = face.metrics();
    lines.iter().enumerate().map(|(i, t)| {
        let l = face.line(t, size, tracking);
        let x = rect[0] + side(align, rect[2] - l.w);
        let y = top + (i as f64 + 0.5) * lh + (asc - desc) * size * 0.5;
        (l, [x, y])
    }).collect()
}

/// Weight of rank `i` of `n` in a range selector.
pub fn weight(shape: &str, i: usize, n: usize, lo: f64, hi: f64) -> f64 {
    let (a, b) = (lo.min(hi) * n as f64, lo.max(hi) * n as f64);
    let x = i as f64;
    if shape == "square" { return ((x + 1.0).min(b) - x.max(a)).max(0.0) }
    let mid = x + 0.5;
    let u = if mid >= b { 1.0 } else if mid <= a { 0.0 } else { (mid - a) / (b - a) };
    match shape {
        "ramp_up" => u,
        "ramp_down" => 1.0 - u,
        _ if u <= 0.0 || u >= 1.0 => 0.0,
        "triangle" => 1.0 - (2.0 * u - 1.0).abs(),
        "round" => 2.0 * (u * (1.0 - u)).sqrt(),
        _ => 0.5 - 0.5 * (std::f64::consts::TAU * u).cos(),
    }
}

/// Rank and count of every glyph in the chosen basis; `None` for skipped spaces.
pub fn ranks(l: &Line, basis: &str) -> (Vec<Option<usize>>, usize) {
    if basis == "characters" { return ((0..l.glyphs.len()).map(Some).collect(), l.glyphs.len()) }
    let (mut n, mut gap) = (0, true);
    let ranks = l.glyphs.iter().map(|g| {
        if g.ch.is_whitespace() { gap = true; return None }
        if basis != "words" || gap { n += 1 }
        gap = false;
        Some(n - 1)
    }).collect();
    (ranks, n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn built_in_font_kerns_and_measures() {
        let f = Face::builtin();
        let l = f.line("AVA", 100.0, 0.0);
        let loose: f64 = l.glyphs.iter().map(|g| g.w).sum();
        assert!(l.w < loose, "Anton kerns AV: {} {loose}", l.w);
        assert!((f.line("AVA", 100.0, 0.1).w - l.w - 20.0).abs() < 1e-9);
        assert!(f.line("\u{0635}", 10.0, 0.0).glyphs[0].id.is_none());
    }

    #[test]
    fn selectors() {
        let l = Face::builtin().line("ab cd", 10.0, 0.0);
        assert_eq!(ranks(&l, "words"), (vec![Some(0), Some(0), None, Some(1), Some(1)], 2));
        assert_eq!(ranks(&l, "characters_excluding_spaces").1, 4);
        assert_eq!(weight("square", 0, 4, 0.125, 1.0), 0.5);
        assert_eq!(weight("ramp_up", 3, 4, -0.45, 0.0), 1.0);
        assert_eq!(weight("ramp_up", 0, 4, 1.0, 1.45), 0.0);
    }
}
