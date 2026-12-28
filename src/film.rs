//! Reads a film file. `schema.txt` is the single source of field names, limits, defaults and help.
use crate::anim::{Ease, Key, Track};
use crate::draw::{Outline, Plane};
use crate::three::Scene;
use crate::{draw, footage, media::Video, text::Face, three};
use serde_json::{Map, Value, json};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const SCHEMA: &str = include_str!("schema.txt");
const MAX_FRAMES: f64 = 1_000_000.0;
const MAX_KEYS: usize = 65536;
const MAX_FILE: u64 = 64 << 20;

pub fn section(topic: &str) -> Option<&'static str> {
    let head = format!("## {topic}\n");
    let start = if SCHEMA.starts_with(&head) { head.len() } else { SCHEMA.find(&format!("\n{head}"))? + head.len() + 1 };
    let body = &SCHEMA[start..];
    Some(body[..body.find("\n## ").unwrap_or(body.len())].trim_end())
}

pub fn topics() -> Vec<&'static str> {
    SCHEMA.lines().filter_map(|l| l.strip_prefix("## ")).collect()
}

struct Field {
    name: &'static str,
    kind: &'static str,
    arg: &'static str,
    default: Option<&'static str>,
    optional: bool,
    keys: bool,
}

fn fields(topic: &str) -> impl Iterator<Item = Field> {
    let body = section(topic).unwrap_or_else(|| panic!("no schema topic {topic}"));
    body.lines().filter(|l| !l.starts_with('-') && !l.is_empty()).map(|l| {
        let mut w = l.split(" ; ").next().unwrap_or("").split_whitespace();
        let name = w.next().unwrap_or("");
        let mut kind = w.next().unwrap_or("any");
        let mut arg = "";
        if kind.contains("..") {
            (kind, arg) = ("num", kind);
        } else if kind.contains('|') {
            (kind, arg) = ("choice", kind);
        } else if matches!(kind, "int" | "vec2" | "vec3" | "vec4" | "rgba") {
            arg = w.next().unwrap_or("");
        }
        let mut f = Field { name, kind, arg, default: None, optional: false, keys: false };
        for t in w {
            match t {
                "?" => f.optional = true,
                "k" => f.keys = true,
                _ => f.default = t.strip_prefix('='),
            }
        }
        f
    })
}

#[derive(Clone, Debug)]
pub enum Val {
    Num(Track),
    Bool(bool),
    Str(String),
    Color([f32; 4]),
    Any(Value),
}

/// Checked fields of one object. Optional fields that were left out are absent.
#[derive(Clone, Debug, Default)]
pub struct Props(Vec<(&'static str, Val)>);

impl Props {
    pub fn get(&self, name: &str) -> Option<&Val> {
        self.0.iter().find(|(n, _)| *n == name).map(|(_, v)| v)
    }
    pub fn track(&self, name: &str) -> Option<&Track> {
        match self.get(name) {
            Some(Val::Num(t)) => Some(t),
            _ => None,
        }
    }
    pub fn opt(&self, name: &str, t: f64) -> Option<f64> {
        self.track(name).map(|k| k.at(t, 0))
    }
    pub fn n(&self, name: &str, t: f64) -> f64 {
        self.opt(name, t).unwrap_or(0.0)
    }
    pub fn f(&self, name: &str, t: f64) -> f32 {
        self.n(name, t) as f32
    }
    pub fn vec<const N: usize>(&self, name: &str, t: f64) -> Option<[f64; N]> {
        self.track(name).map(|k| std::array::from_fn(|i| k.at(t, i.min(k.0[0].v.len() - 1))))
    }
    pub fn v3(&self, name: &str, t: f64) -> [f32; 3] {
        self.vec::<3>(name, t).unwrap_or_default().map(|v| v as f32)
    }
    pub fn rgba(&self, name: &str) -> [f32; 4] {
        self.vec::<4>(name, 0.0).unwrap_or_default().map(|v| v as f32)
    }
    pub fn b(&self, name: &str) -> bool {
        matches!(self.get(name), Some(Val::Bool(true)))
    }
    pub fn s(&self, name: &str) -> &str {
        match self.get(name) {
            Some(Val::Str(s)) => s,
            _ => "",
        }
    }
    pub fn color(&self, name: &str) -> Option<[f32; 4]> {
        match self.get(name) {
            Some(Val::Color(c)) => Some(*c),
            _ => None,
        }
    }
    pub fn any(&self, name: &str) -> Option<&Value> {
        match self.get(name) {
            Some(Val::Any(v)) => Some(v),
            _ => None,
        }
    }
    /// Always zero.
    pub fn is_still(&self, name: &str) -> bool {
        self.track(name).is_none_or(|k| k.is_static() && k.0[0].v.iter().all(|v| *v == 0.0))
    }
    pub fn is_static(&self) -> bool {
        self.0.iter().all(|(_, v)| !matches!(v, Val::Num(t) if !t.is_static()))
    }
    pub fn moves(&self, from: f64, to: f64) -> bool {
        self.0.iter().any(|(_, v)| matches!(v, Val::Num(t) if t.moves(from, to)))
    }
}

#[derive(Debug)]
pub struct Issue {
    pub path: String,
    pub msg: String,
}

/// Collects every problem in a file, so an agent can fix them in one pass.
pub struct Reader {
    pub issues: Vec<Issue>,
    pub base: PathBuf,
    pub fps: f64,
    bpm: Option<f64>,
    markers: Vec<(String, f64)>,
    /// Film time of local frame 0. Marker and beat times are film times.
    origin: f64,
}

fn distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.chars().enumerate() {
        let mut diag = row[0];
        row[0] = i + 1;
        for j in 0..b.len() {
            let sub = diag + usize::from(x != b[j]);
            diag = row[j + 1];
            row[j + 1] = sub.min(diag + 1).min(row[j] + 1);
        }
    }
    row[b.len()]
}

pub fn nearest<'a>(word: &str, of: impl Iterator<Item = &'a str>) -> String {
    let best = of.map(|w| (distance(word, w), w)).min();
    match best {
        Some((d, w)) if d <= 1 + word.len() / 3 => format!("; did you mean \"{w}\"?"),
        _ => String::new(),
    }
}

pub fn srgb_decode(v: f32) -> f32 {
    if v <= 0.040448237 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}
pub fn srgb_encode(v: f32) -> f32 {
    if v <= 0.003_130_668_5 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }
}

/// Straight linear RGB plus alpha.
fn hex_color(s: &str) -> Option<[f32; 4]> {
    let h = s.strip_prefix('#')?;
    if !(h.len() == 6 || h.len() == 8) || !h.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let v = u32::from_str_radix(h, 16).ok()?;
    let v = if h.len() == 6 { v << 8 | 255 } else { v };
    let c = |shift: u32| (v >> shift & 255) as f32 / 255.0;
    Some([srgb_decode(c(24)), srgb_decode(c(16)), srgb_decode(c(8)), c(0)])
}

fn ratio(v: &Value) -> Option<(f64, f64)> {
    let num = |s: &str| s.trim().parse::<f64>().ok().filter(|v| v.is_finite());
    match v {
        Value::Number(n) => Some((n.as_f64()?, 1.0)),
        Value::String(s) => match s.split_once('/') {
            Some((a, b)) => Some((num(a)?, num(b).filter(|b| *b > 0.0)?)),
            None => Some((num(s)?, 1.0)),
        },
        _ => None,
    }
}

impl Reader {
    pub fn bad(&mut self, path: &str, msg: impl Into<String>) {
        if self.issues.len() < 64 {
            self.issues.push(Issue { path: path.into(), msg: msg.into() });
        }
    }

    /// Parses a time. `None` means the text is not a time at all.
    fn time_of(&self, v: &Value) -> Result<f64, String> {
        let s = match v {
            Value::Number(n) => return n.as_f64().ok_or_else(|| "expected a time".into()),
            Value::String(s) => s.trim(),
            _ => return Err("expected a time such as 90, \"1.5s\", \"250ms\", \"@marker\" or \"b3\"".into()),
        };
        let num = |s: &str| s.parse::<f64>().ok().filter(|v| v.is_finite());
        if let Some(m) = s.strip_prefix('@') {
            let cut = m.find(['+', '-']).unwrap_or(m.len());
            let (name, off) = m.split_at(cut);
            let Some((_, at)) = self.markers.iter().find(|(n, _)| n == name) else {
                return Err(format!("unknown marker \"{name}\"{}", nearest(name, self.markers.iter().map(|m| m.0.as_str()))));
            };
            let off = if off.is_empty() { 0.0 } else { num(off).ok_or("expected @marker+frames")? };
            return Ok(at + off - self.origin);
        }
        if let Some(b) = s.strip_prefix('b').and_then(num) {
            let bpm = self.bpm.ok_or("beat times need bpm at the top of the film")?;
            return Ok(b * 60.0 / bpm * self.fps - self.origin);
        }
        s.strip_prefix('f').unwrap_or(s).parse::<f64>().ok()
            .or_else(|| Some(num(s.strip_suffix("ms")?)? * self.fps / 1000.0))
            .or_else(|| Some(num(s.strip_suffix('s')?)? * self.fps))
            .filter(|v| v.is_finite())
            .ok_or_else(|| format!("cannot read time \"{s}\"; use 90, \"1.5s\", \"250ms\", \"@marker\" or \"b3\""))
    }

    #[cfg(test)]
    pub fn bare() -> Reader { Reader { issues: vec![], base: PathBuf::from("."), fps: 60.0, bpm: None, markers: vec![], origin: 0.0 } }

    /// For times on the command line.
    pub fn film_time(film: &Film, text: &str) -> Result<f64, String> {
        let r = Reader { issues: vec![], base: PathBuf::new(), fps: film.fps.0 / film.fps.1, bpm: film.bpm, markers: film.markers.clone(), origin: 0.0 };
        r.time_of(&json!(text))
    }

    pub fn time(&mut self, path: &str, v: &Value) -> f64 {
        match self.time_of(v) {
            Ok(t) if t.abs() <= MAX_FRAMES => t,
            Ok(_) => { self.bad(path, "time is too large"); 0.0 }
            Err(e) => { self.bad(path, e); 0.0 }
        }
    }

    fn numbers(&mut self, path: &str, v: &Value, f: &Field) -> Option<Vec<f64>> {
        let (lo, hi) = f.arg.split_once("..").and_then(|(a, b)| Some((a.parse::<f64>().ok()?, b.parse::<f64>().ok()?))).unwrap_or((f64::MIN, f64::MAX));
        let want = match f.kind { "vec2" => 2, "vec3" => 3, "vec4" | "rgba" => 4, _ => 1 };
        let mut out: Vec<f64> = match v {
            Value::Number(n) if want == 1 => vec![n.as_f64()?],
            Value::Array(a) if want > 1 => a.iter().filter_map(Value::as_f64).collect(),
            _ => vec![],
        };
        if f.kind == "rgba" && out.len() == 3 { out.push(1.0) }
        if out.len() != want || matches!(v, Value::Array(a) if a.iter().any(|x| !x.is_number())) {
            self.bad(path, if want == 1 { "expected a number".into() } else { format!("expected {want} numbers in a list") });
            return None;
        }
        if out.iter().any(|x| *x < lo || *x > hi) {
            self.bad(path, format!("outside {}", f.arg));
            return None;
        }
        if f.kind == "int" && out[0].fract() != 0.0 {
            self.bad(path, "expected a whole number");
            return None;
        }
        Some(out)
    }

    fn keyed(&mut self, path: &str, v: &Value, f: &Field) -> Option<Track> {
        let list = match v {
            Value::Array(a) if a.first().is_some_and(Value::is_object) => a,
            _ => return self.numbers(path, v, f).map(Track::constant),
        };
        if !f.keys {
            self.bad(path, "this field does not take keys");
            return None;
        }
        if list.len() > MAX_KEYS {
            self.bad(path, "too many keys");
            return None;
        }
        let mut out: Vec<Key> = vec![];
        for (i, k) in list.iter().enumerate() {
            let p = format!("{path}[{i}]");
            let Some(o) = k.as_object() else { self.bad(&p, "expected {\"at\":..., \"value\":...}"); continue };
            for name in o.keys() {
                if !["at", "value", "ease", "bezier", "spring"].contains(&name.as_str()) {
                    self.bad(&format!("{p}.{name}"), "unknown key field; use at, value, ease, bezier, spring");
                }
            }
            let at = self.time(&format!("{p}.at"), o.get("at").unwrap_or(&Value::Null));
            if out.last().is_some_and(|l| at <= l.at) { self.bad(&format!("{p}.at"), "key times must increase") }
            let pair = |name: &str, n: usize| -> Option<Vec<f64>> {
                let a = o.get(name)?.as_array()?;
                let v: Vec<f64> = a.iter().filter_map(Value::as_f64).collect();
                (v.len() == n && a.len() == n).then_some(v)
            };
            let ease = match o.get("ease").map_or(Some("linear"), Value::as_str) {
                Some("linear") => Ease::Linear,
                Some("hold") => Ease::Hold,
                Some("smooth") => Ease::Smooth,
                Some("bezier") => match pair("bezier", 4).filter(|b| (0.0..=1.0).contains(&b[0]) && (0.0..=1.0).contains(&b[2])) {
                    Some(b) => Ease::Bezier([b[0], b[1], b[2], b[3]]),
                    None => { self.bad(&format!("{p}.bezier"), "expected [x1,y1,x2,y2] with x in 0..1"); Ease::Linear }
                },
                Some("spring") => match (o.get("spring"), pair("spring", 2)) {
                    (None, _) => Ease::Spring(0.34 * self.fps, 0.0),
                    (_, Some(s)) if s[0] > 0.0 && (0.0..0.99).contains(&s[1]) => Ease::Spring(s[0] * self.fps, s[1]),
                    _ => { self.bad(&format!("{p}.spring"), "expected [seconds,bounce] with bounce in 0..0.99"); Ease::Linear }
                },
                _ => { self.bad(&format!("{p}.ease"), "use linear, hold, smooth, bezier or spring"); Ease::Linear }
            };
            if let Some(v) = self.numbers(&format!("{p}.value"), o.get("value").unwrap_or(&Value::Null), f) {
                out.push(Key { at, v, ease });
            }
        }
        (!out.is_empty()).then_some(Track(out))
    }

    fn value(&mut self, path: &str, v: &Value, f: &Field) -> Option<Val> {
        match f.kind {
            "num" | "int" | "vec2" | "vec3" | "vec4" | "rgba" => self.keyed(path, v, f).map(Val::Num),
            "time" => Some(Val::Num(Track::constant(vec![self.time(path, v)]))),
            "any" => Some(Val::Any(v.clone())),
            "bool" => v.as_bool().map(Val::Bool).or_else(|| { self.bad(path, "expected true or false"); None }),
            "color" => v.as_str().and_then(hex_color).map(Val::Color).or_else(|| { self.bad(path, "expected \"#RRGGBB\" or \"#RRGGBBAA\""); None }),
            _ => {
                let Some(s) = v.as_str() else { self.bad(path, "expected text"); return None };
                if f.kind == "choice" && !f.arg.split('|').any(|c| c == s) {
                    self.bad(path, format!("use one of {}", f.arg.replace('|', ", ")));
                    return None;
                }
                Some(Val::Str(s.into()))
            }
        }
    }

    /// A number or `[x,y,z]`, constant or keyed.
    pub fn scale(&mut self, path: &str, v: &Value) -> Track {
        let first = if v[0].is_object() { &v[0]["value"] } else { v };
        let f = Field { name: "scale", kind: if first.is_array() { "vec3" } else { "num" }, arg: "-100000..100000", default: None, optional: false, keys: true };
        self.keyed(path, v, &f).unwrap_or(Track::constant(vec![1.0]))
    }

    /// Three numbers or keys of them.
    pub fn triple(&mut self, path: &str, v: &Value) -> Track {
        let f = Field { name: "", kind: "vec3", arg: "-100000..100000", default: None, optional: false, keys: true };
        self.keyed(path, v, &f).unwrap_or(Track::constant(vec![0.0; 3]))
    }

    pub fn props(&mut self, topic: &str, path: &str, v: &Value) -> Props {
        let empty = Map::new();
        let o = v.as_object().unwrap_or_else(|| { self.bad(path, "expected an object"); &empty });
        let list: Vec<Field> = fields(topic).collect();
        let dot = |n: &str| if path.is_empty() { n.to_string() } else { format!("{path}.{n}") };
        for k in o.keys() {
            if !list.iter().any(|f| f.name == k) {
                self.bad(&dot(k), format!("unknown field{} See: schema {topic}", nearest(k, list.iter().map(|f| f.name))));
            }
        }
        let mut out = vec![];
        for f in &list {
            let given = o.get(f.name).filter(|v| !v.is_null());
            let val = match (given, f.default) {
                (Some(v), _) => self.value(&dot(f.name), v, f),
                (None, Some(d)) => {
                    let raw = match f.kind {
                        "num" | "int" | "time" | "any" => d.parse::<f64>().map_or_else(|_| json!(d), |n| json!(n)),
                        "bool" => json!(d == "true"),
                        "vec2" | "vec3" | "vec4" | "rgba" => json!(d.split(',').filter_map(|n| n.parse::<f64>().ok()).collect::<Vec<_>>()),
                        _ => json!(d),
                    };
                    self.value(&dot(f.name), &raw, f)
                }
                (None, None) => {
                    if !f.optional { self.bad(&dot(f.name), format!("missing. See: schema {topic}")) }
                    None
                }
            };
            if let Some(v) = val { out.push((f.name, v)) }
        }
        Props(out)
    }

    /// A path inside the film is relative to the film file.
    pub fn file(&mut self, path: &str, name: &str) -> PathBuf {
        let full = self.base.join(name);
        if !full.is_file() { self.bad(path, format!("file not found: {}", full.display())) }
        full
    }
}

pub fn read_limited(p: &Path) -> Result<Vec<u8>, String> {
    let size = std::fs::metadata(p).map_err(|e| format!("{}: {e}", p.display()))?.len();
    if size > MAX_FILE { return Err(format!("{}: larger than 64 MiB", p.display())) }
    std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))
}

pub struct Cue { pub from: f64, pub to: f64, pub text: String }

pub enum Body {
    Solid,
    Gradient,
    Text(Arc<Face>, Option<Props>, Option<Props>),
    Path(Vec<(f64, Outline)>),
    Particles(Vec<(f64, u32)>),
    Image(Vec<Plane>),
    Video(Video),
    Comp(Box<Film>),
    Captions(Arc<Face>, Vec<Cue>),
    Adjustment,
    Audio(PathBuf),
    Synth(Vec<Props>),
    Scene(Box<Scene>),
}

pub struct Media { pub id: String, pub p: Props, pub body: Body }

pub struct Fx {
    pub kind: String,
    pub p: Props,
    pub lut: Option<Arc<crate::fx::Cube>>,
    /// The clip that a difference key compares with.
    pub plate: Option<usize>,
    pub corners: [[f64; 2]; 4],
}

pub struct Matte { pub clip: usize, pub luma: bool, pub invert: bool }
pub struct Transition { pub kind: String, pub dur: f64, pub dir: [f64; 2] }
/// Moves a clip along with something in the video of clip `to`.
pub struct Pin { pub track: footage::Track, pub to: usize, pub corners: bool }
pub struct Duck { pub by: usize, pub db: f64, pub attack: f64, pub release: f64 }

pub struct Clip {
    pub id: String,
    pub src: usize,
    pub track: i64,
    pub at: f64,
    pub dur: f64,
    pub from: f64,
    pub speed: Track,
    pub rect: [f64; 4],
    pub p: Props,
    pub transform: Props,
    pub parent: Option<usize>,
    pub effects: Vec<Fx>,
    pub matte: Option<Matte>,
    pub is_matte: bool,
    pub transition: Option<Transition>,
    pub duck: Option<Duck>,
    pub pin: Option<Pin>,
    /// The way from a picture of the video to its steady place, by video frame.
    pub steady: Option<Vec<crate::fx::M3>>,
}

impl Clip {
    pub fn live(&self, t: f64) -> bool { t >= self.at && t < self.at + self.dur }
    pub fn source(&self, t: f64) -> f64 { self.from + self.speed.integral(t - self.at) }
}

pub struct Group { pub id: String, pub parent: Option<usize>, pub p: Props, pub transform: Props }

pub struct Film {
    pub base: PathBuf,
    pub size: [usize; 2],
    pub fps: (f64, f64),
    pub frames: usize,
    pub shutter: f64,
    pub taps: usize,
    pub background: Option<[f32; 4]>,
    pub media: Vec<Media>,
    pub clips: Vec<Clip>,
    pub groups: Vec<Group>,
    pub master: Props,
    pub markers: Vec<(String, f64)>,
    pub bpm: Option<f64>,
}

fn outline(r: &mut Reader, path: &str, v: &Value) -> Outline {
    let parsed = match v {
        Value::String(s) => draw::svg_path(s),
        Value::Array(a) => draw::path_commands(a),
        _ => Err("expected a list of commands or an SVG path string".into()),
    };
    parsed.unwrap_or_else(|e| { r.bad(path, e); Outline::default() })
}

pub fn commands(r: &mut Reader, path: &str, v: &Value) -> Vec<(f64, Outline)> {
    let mut out: Vec<(f64, Outline)> = vec![];
    match v.as_array() {
        Some(a) if a.first().is_some_and(Value::is_object) => {
            for (i, k) in a.iter().enumerate() {
                let p = format!("{path}[{i}]");
                let at = r.time(&format!("{p}.at"), &k["at"]);
                let o = outline(r, &format!("{p}.value"), &k["value"]);
                if out.last().is_some_and(|(t, prev)| *t >= at || !prev.same_shape(&o)) {
                    r.bad(&p, "morph keys need increasing times and the same command letters");
                }
                out.push((at, o));
            }
        }
        _ => out.push((0.0, outline(r, path, v))),
    }
    out
}

pub fn face(r: &mut Reader, path: &str, name: &str) -> Arc<Face> {
    match Face::open(&r.base, name) {
        Ok(f) => f,
        Err(e) => { r.bad(path, e); Face::builtin() }
    }
}

fn srt(r: &mut Reader, path: &str, file: &Path) -> Vec<Cue> {
    let text = read_limited(file).map(|b| String::from_utf8_lossy(&b).replace('\r', "")).unwrap_or_default();
    let stamp = |s: &str| -> Option<f64> {
        let mut t = 0.0;
        for part in s.trim().split(':') { t = t * 60.0 + part.replace(',', ".").parse::<f64>().ok()? }
        Some(t)
    };
    let mut out = vec![];
    for block in text.split("\n\n") {
        let mut lines = block.lines().skip_while(|l| !l.contains("-->"));
        let Some((a, b)) = lines.next().and_then(|l| l.split_once("-->")) else { continue };
        let text = lines.collect::<Vec<_>>().join("\n");
        match (stamp(a), stamp(b)) {
            (Some(a), Some(b)) => out.push(Cue { from: a * r.fps, to: b * r.fps, text }),
            _ => r.bad(path, format!("bad subtitle time: {a}-->{b}")),
        }
    }
    if out.is_empty() { r.bad(path, "no subtitles found") }
    out
}

fn media(r: &mut Reader, id: &str, v: &Value, path: &str, stack: &[PathBuf]) -> Option<Media> {
    let v = match v {
        Value::String(s) => {
            let ext = s.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
            let kind = match ext.as_str() {
                "png" | "jpg" | "jpeg" | "webp" | "tif" | "tiff" | "bmp" => "image",
                "mp4" | "mov" | "mkv" | "webm" | "gif" | "m4v" => "video",
                "wav" | "mp3" | "m4a" | "aac" | "flac" | "ogg" | "aif" | "aiff" | "opus" => "audio",
                "json" => "comp",
                "srt" => "captions",
                _ => { r.bad(path, "unknown file type; use an object with type and path"); return None }
            };
            json!({ "type": kind, "path": s })
        }
        v => v.clone(),
    };
    const KINDS: &str = "solid gradient text path particles image video comp captions adjustment audio synth scene3d";
    let kind = v["type"].as_str().unwrap_or("");
    let Some(kind) = KINDS.split(' ').find(|k| *k == kind) else {
        r.bad(&format!("{path}.type"), format!("use one of {}", KINDS.replace(' ', ", ")));
        return None;
    };
    let p = r.props(kind, path, &v);
    let at = |f: &str| format!("{path}.{f}");
    let before = r.issues.len();
    let file = if p.get("path").is_some() { r.file(&at("path"), p.s("path")) } else { PathBuf::new() };
    if r.issues.len() > before { return None }
    let body = match kind {
        "solid" => Body::Solid,
        "gradient" => Body::Gradient,
        "adjustment" => Body::Adjustment,
        "text" => {
            let f = face(r, &at("font"), p.s("font"));
            let anim = p.any("animator").map(|a| r.props("animator", &at("animator"), a));
            let sel = anim.as_ref().map(|a| r.props("selector", &at("animator.selector"), a.any("selector").unwrap_or(&json!({}))));
            if p.s("text").trim().is_empty() { r.bad(&at("text"), "text is empty") }
            if p.s("text").len() > 4096 { r.bad(&at("text"), "text is longer than 4096 bytes") }
            if (anim.is_some() || p.get("text_path").is_some()) && p.s("text").contains('\n') {
                r.bad(&at("text"), "animator and text_path take one line; use one source per line");
            }
            Body::Text(f, anim, sel)
        }
        "path" => {
            let c = commands(r, &at("commands"), p.any("commands").unwrap_or(&Value::Null));
            if p.color("fill").is_none() && p.color("stroke").is_none() { r.bad(path, "set fill, stroke or both") }
            Body::Path(c)
        }
        "particles" => {
            let mut bursts = vec![];
            match p.any("burst") {
                Some(Value::Array(a)) => for (i, b) in a.iter().enumerate() {
                    let t = r.time(&at(&format!("burst[{i}].at")), &b["at"]);
                    match b["value"].as_u64().filter(|n| *n <= 1_000_000) {
                        Some(n) => bursts.push((t, n as u32)),
                        None => r.bad(&at(&format!("burst[{i}].value")), "expected a count up to 1000000"),
                    }
                },
                Some(v) => match v.as_f64().filter(|n| (0.0..=1e6).contains(n)) {
                    Some(n) => bursts.push((0.0, n as u32)),
                    None => r.bad(&at("burst"), "expected a count or a list of {at,value}"),
                },
                None => {}
            }
            let live = bursts.iter().map(|b| b.1 as f64).sum::<f64>() + p.n("rate", 0.0) * p.n("life_ms", 0.0) / 1000.0;
            if live > 1_048_576.0 { r.bad(path, "more than 1048576 particles alive at once") }
            Body::Particles(bursts)
        }
        "image" => match crate::media::image(&file) {
            Ok(i) => Body::Image(i),
            Err(e) => { r.bad(&at("path"), e); return None }
        },
        "video" => match Video::open(&file, r.fps) {
            Ok(v) => Body::Video(v),
            Err(e) => { r.bad(&at("path"), e); return None }
        },
        "comp" => match load(&file, &[], stack) {
            Ok(f) => Body::Comp(Box::new(f)),
            Err(list) => {
                for i in list { r.bad(&format!("{path} -> {}", i.path), i.msg) }
                return None;
            }
        },
        "captions" => { let f = face(r, &at("font"), p.s("font")); let c = srt(r, &at("path"), &file); Body::Captions(f, c) }
        "audio" => Body::Audio(file),
        "synth" => {
            let list = p.any("notes").and_then(Value::as_array).cloned().unwrap_or_default();
            if list.is_empty() || list.len() > 20000 { r.bad(&at("notes"), "expected a list of 1..20000 notes") }
            Body::Synth(list.iter().take(20000).enumerate().map(|(i, n)| r.props("note", &at(&format!("notes[{i}]")), n)).collect())
        }
        _ => Body::Scene(Box::new(three::parse(r, path, &p))),
    };
    Some(Media { id: id.into(), p, body })
}

fn effect(r: &mut Reader, path: &str, v: &Value) -> Option<Fx> {
    let kind = v["type"].as_str().unwrap_or("");
    let names = section("effects").unwrap_or("").trim_start_matches("- ").split(". ").next().unwrap_or("");
    if !names.split(' ').any(|n| n == kind) {
        r.bad(&format!("{path}.type"), format!("unknown effect \"{kind}\"{} See: schema effects", nearest(kind, names.split(' '))));
        return None;
    }
    let p = r.props(kind, path, v);
    let mut lut = None;
    if kind == "lut" {
        let f = r.file(&format!("{path}.src"), p.s("src"));
        match read_limited(&f).and_then(|b| crate::fx::Cube::parse(&String::from_utf8_lossy(&b))) {
            Ok(c) => lut = Some(Arc::new(c)),
            Err(e) => r.bad(&format!("{path}.src"), e),
        }
    }
    let mut corners = [[0.0; 2]; 4];
    if kind == "corner_pin" {
        let ok = p.any("corners").and_then(Value::as_array).filter(|a| a.len() == 4).is_some_and(|a| {
            a.iter().zip(&mut corners).all(|(c, out)| match (c[0].as_f64(), c[1].as_f64()) {
                (Some(x), Some(y)) if x.abs() <= 65536.0 && y.abs() <= 65536.0 => { *out = [x, y]; true }
                _ => false,
            })
        });
        if !ok || (0..4).any(|i| footage::turn(&corners, i) <= 0.0) {
            r.bad(&format!("{path}.corners"), "expected four [x,y] corners of a convex shape: top left, top right, bottom right, bottom left");
            return None;
        }
    }
    Some(Fx { kind: kind.into(), p, lut, corners, plate: None })
}

/// `set` holds dotted overrides such as `media.title.text=Hi` or `clips.hero.opacity=0.5`.
fn override_value(doc: &mut Value, set: &str) -> Result<(), String> {
    let (path, raw) = set.split_once('=').ok_or("expected path=value")?;
    let value = serde_json::from_str(raw).unwrap_or_else(|_| json!(raw));
    let path = path.replace('[', ".").replace(']', "");
    let parts: Vec<&str> = path.split('.').collect();
    let mut at = doc;
    for (i, part) in parts.iter().enumerate() {
        let last = i + 1 == parts.len();
        at = match at {
            Value::Array(a) => {
                let ix = part.parse::<usize>().ok().or_else(|| a.iter().position(|v| v["id"] == **part));
                ix.and_then(|ix| a.get_mut(ix)).ok_or_else(|| format!("no item \"{part}\" in {path}"))?
            }
            Value::Object(o) => o.entry(part.to_string()).or_insert_with(|| if last { Value::Null } else { json!({}) }),
            _ => return Err(format!("\"{part}\" in {path} is not an object or list")),
        };
    }
    *at = value;
    Ok(())
}

fn one(path: &str, msg: impl Into<String>) -> Vec<Issue> {
    vec![Issue { path: path.into(), msg: msg.into() }]
}

pub fn load(file: &Path, sets: &[String], stack: &[PathBuf]) -> Result<Film, Vec<Issue>> {
    let full = file.canonicalize().map_err(|e| one("", format!("{}: {e}", file.display())))?;
    if stack.contains(&full) { return Err(one("", "this film includes itself")) }
    if stack.len() >= 4 { return Err(one("", "films can be nested four deep")) }
    let mut stack = stack.to_vec();
    stack.push(full.clone());
    let bytes = read_limited(&full).map_err(|e| one("", e))?;
    let mut doc: Value = serde_json::from_slice(&bytes).map_err(|e| one("", format!("not valid JSON: {e}")))?;
    for s in sets { override_value(&mut doc, s).map_err(|e| one("--set", e))? }

    let mut r = Reader { issues: vec![], base: full.parent().unwrap_or(Path::new(".")).into(), fps: 60.0, bpm: None, markers: vec![], origin: 0.0 };
    let top = r.props("film", "", &doc);
    let fps = top.any("rate").and_then(ratio).filter(|(a, b)| (1.0..=240.0).contains(&(a / b)));
    let fps = fps.unwrap_or_else(|| { r.bad("rate", "expected frames per second in 1..240, such as 24 or \"60000/1001\""); (60.0, 1.0) });
    r.fps = fps.0 / fps.1;
    r.bpm = top.opt("bpm", 0.0);
    if let Some(m) = top.any("markers") {
        let Some(m) = m.as_object() else { r.bad("markers", "expected {\"name\": time}"); return Err(r.issues) };
        for (k, v) in m {
            let t = r.time(&format!("markers.{k}"), v);
            r.markers.push((k.clone(), t));
        }
    }
    let size = top.vec::<2>("size", 0.0).unwrap_or([16.0, 16.0]).map(|v| v as usize);
    if size.iter().any(|v| v % 2 == 1) { r.bad("size", "width and height must be even") }

    let mut list = vec![];
    let empty = Map::new();
    for (id, v) in top.any("media").and_then(Value::as_object).unwrap_or(&empty) {
        if let Some(m) = media(&mut r, id, v, &format!("media.{id}"), &stack) { list.push(m) }
    }
    // Missing sources already have an error of their own, so clips may still name them.
    let known: Vec<String> = top.any("media").and_then(Value::as_object).unwrap_or(&empty).keys().cloned().collect();

    let raw = top.any("groups").and_then(Value::as_object).unwrap_or(&empty);
    let names: Vec<&String> = raw.keys().collect();
    let find = |r: &mut Reader, path: &str, name: &str| {
        let ix = names.iter().position(|n| *n == name);
        if ix.is_none() { r.bad(path, format!("unknown group \"{name}\"{}", nearest(name, names.iter().map(|s| s.as_str())))) }
        ix
    };
    let none = json!({});
    let mut groups = vec![];
    for (id, v) in raw {
        let path = format!("groups.{id}");
        let p = r.props("group", &path, v);
        let transform = r.props("transform", &format!("{path}.transform"), p.any("transform").unwrap_or(&none));
        let parent = if p.get("parent").is_some() { find(&mut r, &format!("{path}.parent"), p.s("parent")) } else { None };
        groups.push(Group { id: id.clone(), parent, p, transform });
    }
    for g in &groups {
        let (mut up, mut n) = (g.parent, 0);
        while let Some(i) = up { up = groups[i].parent; n += 1; if n > 64 { break } }
        if n > 64 { r.bad(&format!("groups.{}.parent", g.id), "group parents form a loop") }
    }

    let raw = top.any("clips").and_then(Value::as_array).cloned().unwrap_or_default();
    if raw.is_empty() || raw.len() > 4096 { r.bad("clips", "expected a list of 1..4096 clips") }
    let ids: Vec<&str> = raw.iter().map(|c| c["id"].as_str().unwrap_or("")).collect();
    let mut clips: Vec<Clip> = vec![];
    for (i, v) in raw.iter().take(4096).enumerate() {
        let path = if ids[i].is_empty() { format!("clips[{i}]") } else { format!("clips.{}", ids[i]) };
        let at = |f: &str| format!("{path}.{f}");
        r.origin = 0.0;
        if ids[..i].contains(&ids[i]) { r.bad(&at("id"), "this id is used twice") }
        r.origin = match v.get("at") { Some(t) => r.time_of(t).unwrap_or(0.0), None => 0.0 };
        let start = r.origin;
        // The clip's own start and markers are film times; its keys count from that start.
        let mut p = r.props("clip", &path, v);
        for (n, val) in &mut p.0 { if *n == "at" { *val = Val::Num(Track::constant(vec![start])) } }
        let dur = p.n("duration", 0.0);
        if dur <= 0.0 && p.get("duration").is_some() { r.bad(&at("duration"), "must be greater than 0") }
        if start < 0.0 { r.bad(&at("at"), "must not be negative") }
        let src = known.iter().position(|m| m == p.s("src"));
        if src.is_none() && p.get("src").is_some() {
            r.bad(&at("src"), format!("unknown media \"{}\"{}", p.s("src"), nearest(p.s("src"), known.iter().map(String::as_str))));
        }
        let src = list.iter().position(|m| m.id == p.s("src")).unwrap_or(0);
        let rect = p.vec::<4>("rect", 0.0).unwrap_or([0.0, 0.0, size[0] as f64, size[1] as f64]);
        if rect[2] <= 0.0 || rect[3] <= 0.0 { r.bad(&at("rect"), "width and height must be greater than 0") }
        let speed = match p.any("speed") {
            Some(s @ Value::Array(_)) => {
                let f = Field { name: "speed", kind: "num", arg: "-16..16", default: None, optional: false, keys: true };
                let t = r.keyed(&at("speed"), &s.clone(), &f).unwrap_or(Track::constant(vec![1.0]));
                if t.0.iter().any(|k| !matches!(k.ease, Ease::Linear | Ease::Hold)) { r.bad(&at("speed"), "speed keys take linear or hold only") }
                t
            }
            Some(s) => {
                let v = ratio(s).map(|(a, b)| a / b).filter(|v| v.abs() <= 16.0);
                Track::constant(vec![v.unwrap_or_else(|| { r.bad(&at("speed"), "expected -16..16, such as 1, \"1/2\", \"0\" or \"-1\""); 1.0 })])
            }
            None => Track::constant(vec![1.0]),
        };
        let transform = r.props("transform", &at("transform"), p.any("transform").unwrap_or(&none));
        let parent = if p.get("parent").is_some() { find(&mut r, &at("parent"), p.s("parent")) } else { None };
        let fx = p.any("effects").and_then(Value::as_array).cloned().unwrap_or_default();
        if fx.len() > 16 { r.bad(&at("effects"), "at most 16 effects") }
        let mut effects: Vec<Fx> = fx.iter().take(16).enumerate().filter_map(|(j, e)| effect(&mut r, &at(&format!("effects[{j}]")), e)).collect();
        let clip_ix = |r: &mut Reader, path: String, v: &Value| {
            let name = v.as_str().unwrap_or("");
            let ix = ids.iter().position(|n| *n == name && !n.is_empty()).filter(|ix| *ix != i);
            if name == ids[i] { r.bad(&path, "a clip cannot use itself") } else if ix.is_none() { r.bad(&path, format!("unknown clip \"{name}\"{}", nearest(name, ids.iter().copied()))) }
            ix
        };
        let only = |r: &mut Reader, field: &str, v: &Value, names: &[&str]| {
            for k in v.as_object().into_iter().flat_map(|o| o.keys()) {
                if !names.contains(&k.as_str()) { r.bad(&at(&format!("{field}.{k}")), format!("unknown field; use {}", names.join(", "))) }
            }
        };
        for (j, e) in effects.iter_mut().enumerate().filter(|(_, e)| e.kind == "difference_key") {
            e.plate = clip_ix(&mut r, at(&format!("effects[{j}].plate")), &json!(e.p.s("plate")));
        }
        let follow = |r: &mut Reader, path: String, name: &str| {
            let f = r.file(&path, name);
            if !f.is_file() { return None }
            footage::Track::load(&f).map_err(|e| r.bad(&path, e)).ok()
        };
        let mut pin = None;
        if let Some(v) = p.any("pin") {
            let q = r.props("pin", &at("pin"), v);
            let to = clip_ix(&mut r, at("pin.to"), &json!(q.s("to")));
            if let (Some(to), Some(track)) = (to, follow(&mut r, at("pin.track"), q.s("track"))) { pin = Some(Pin { track, to, corners: q.b("corners") }) }
        }
        let mut steady = None;
        if let Some(v) = p.any("stabilize") {
            let q = r.props("stabilize", &at("stabilize"), v);
            match (list.get(src).map(|m| &m.body), follow(&mut r, at("stabilize.track"), q.s("track"))) {
                (Some(Body::Video(v)), Some(t)) => if t.size != [v.w, v.h] { r.bad(&at("stabilize.track"), "this track belongs to a video of another size") } else {
                    let from = p.n("in", 0.0);
                    let ends = (0..=64).map(|i| v.number(from + speed.integral(dur * i as f64 / 64.0)) as usize);
                    let used = [ends.clone().min().unwrap_or(0), ends.max().unwrap_or(0)];
                    steady = Some(footage::steady(&t, used, q.n("smooth", 0.0) / r.fps * v.fps, q.n("max_zoom", 0.0), q.b("lock")));
                },
                (Some(Body::Video(_)), None) => {}
                _ => r.bad(&at("stabilize"), "only a video clip can be stabilized"),
            }
        }
        let mut matte = None;
        if let Some(m) = p.any("matte") {
            only(&mut r, "matte", m, &["clip", "mode", "invert"]);
            let mode = m["mode"].as_str().unwrap_or("alpha");
            if !["alpha", "luma"].contains(&mode) { r.bad(&at("matte.mode"), "use alpha or luma") }
            matte = clip_ix(&mut r, at("matte.clip"), &m["clip"]).map(|clip| Matte { clip, luma: mode == "luma", invert: m["invert"] == true });
        }
        let mut transition = None;
        if let Some(t) = p.any("transition") {
            only(&mut r, "transition", t, &["type", "duration", "direction"]);
            let kind = t["type"].as_str().unwrap_or("");
            if !["dissolve", "push", "wipe", "zoom"].contains(&kind) { r.bad(&at("transition.type"), "use dissolve, push, wipe or zoom") }
            r.origin = 0.0;
            let d = r.time(&at("transition.duration"), &t["duration"]);
            if d <= 0.0 { r.bad(&at("transition.duration"), "must be greater than 0") }
            let dir = match t["direction"].as_str().unwrap_or("left") {
                "left" => [-1.0, 0.0],
                "right" => [1.0, 0.0],
                "up" => [0.0, -1.0],
                "down" => [0.0, 1.0],
                _ => { r.bad(&at("transition.direction"), "use left, right, up or down"); [-1.0, 0.0] }
            };
            transition = Some(Transition { kind: kind.into(), dur: d.max(1e-9), dir });
        }
        let mut duck = None;
        if let Some(d) = p.any("duck") {
            only(&mut r, "duck", d, &["by", "db", "attack_ms", "release_ms"]);
            let n = |k: &str, def: f64| d[k].as_f64().unwrap_or(def);
            let (db, attack, release) = (n("db", -9.0), n("attack_ms", 20.0), n("release_ms", 250.0));
            if !(-60.0..=0.0).contains(&db) || !(1.0..=5000.0).contains(&attack) || !(1.0..=10000.0).contains(&release) {
                r.bad(&at("duck"), "expected db in -60..0, attack_ms in 1..5000, release_ms in 1..10000");
            }
            duck = clip_ix(&mut r, at("duck.by"), &d["by"]).map(|by| Duck { by, db, attack, release });
        }
        clips.push(Clip {
            id: ids[i].into(), src, track: p.n("track", 0.0) as i64, at: start, dur, from: p.n("in", 0.0),
            speed, rect, transform, parent, effects, matte, is_matte: false, transition, duck, pin, steady, p,
        });
    }
    r.origin = 0.0;
    for c in &clips {
        let Some(pin) = &c.pin else { continue };
        let path = format!("clips.{}.pin", c.id);
        match list.get(clips.get(pin.to).map_or(0, |t| t.src)).map(|m| &m.body) {
            Some(Body::Video(v)) if pin.track.size == [v.w, v.h] => {}
            Some(Body::Video(_)) => r.bad(&path, "this track belongs to a video of another size"),
            _ => r.bad(&path, "to must name a video clip"),
        }
    }
    for i in 0..clips.len() {
        if let Some(m) = clips[i].matte.as_ref().map(|m| m.clip).filter(|m| *m < clips.len()) {
            if clips[m].matte.is_some() { r.bad(&format!("clips.{}.matte", clips[i].id), "a matte clip cannot have a matte itself") }
            clips[m].is_matte = true;
        }
    }
    let visual = |c: &Clip| list.get(c.src).is_some_and(|m| !matches!(m.body, Body::Audio(_) | Body::Synth(_))) && c.p.b("video");
    let mut order: Vec<&Clip> = clips.iter().filter(|c| visual(c)).collect();
    order.sort_by(|a, b| (a.track, a.at).partial_cmp(&(b.track, b.at)).unwrap_or(std::cmp::Ordering::Equal));
    for w in order.windows(2) {
        if w[0].track == w[1].track && w[1].at < w[0].at + w[0].dur - 1e-6 {
            r.bad(&format!("clips.{}.track", w[1].id), format!("overlaps clip \"{}\" on track {}; use another track", w[0].id, w[0].track));
        }
    }
    for m in &list {
        if let Body::Text(..) = m.body && m.p.get("text_path").is_some() && !list.iter().any(|o| o.id == m.p.s("text_path") && matches!(o.body, Body::Path(_))) {
            r.bad(&format!("media.{}.text_path", m.id), "expected the ID of a path source");
        }
    }
    let end = clips.iter().map(|c| c.at + c.dur).fold(0.0, f64::max);
    let master = r.props("master", "master", top.any("master").unwrap_or(&none));
    if end / r.fps > 3600.0 { r.bad("clips", "a film can last one hour at most") }
    if !r.issues.is_empty() { return Err(r.issues) }
    Ok(Film {
        base: r.base,
        size, fps, frames: (end - 1e-6).ceil().max(1.0) as usize,
        shutter: top.n("shutter_deg", 0.0), taps: top.n("shutter_samples", 0.0) as usize,
        background: top.color("background"),
        media: list, clips, groups, master, markers: r.markers, bpm: r.bpm,
    })
}
