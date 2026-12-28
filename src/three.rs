//! The `scene3d` source: reads the scene and sets up one frame for the tracer.
use crate::anim::Track;
use crate::draw::Plane;
use crate::film::{Props, Reader};
use crate::mesh::{self, V3, add, cross, dot, len, mul, sub, unit};
use crate::trace::{Camera, Dot, Geo, Light, Material, Moment, Place, World, agx, rows};
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

struct Object { mesh: usize, mat: usize, p: Props, scale: Track, name: String }

pub struct Scene { camera: Props, lights: Vec<Props>, mats: Vec<Material>, objects: Vec<Object>, geos: Vec<Geo>, #[cfg(all(target_os = "macos", target_arch = "aarch64"))] model: std::sync::OnceLock<Option<crate::gpu::Model>> }

/// Trace on the CPU even where a GPU could do it. One switch for the whole program, set by `--cpu`.
pub static CPU: AtomicBool = AtomicBool::new(false);
/// Which tracers drew something: 1 CPU, 2 GPU.
pub static USED: AtomicU8 = AtomicU8::new(0);

fn rgb(c: Option<[f32; 4]>) -> V3 { c.map_or([0.0; 3], |c| [c[0], c[1], c[2]]) }

fn material(r: &mut Reader, path: &str, v: &Value) -> Material {
    let p = r.props("material", path, v);
    let f = |n: &str| p.f(n, 0.0);
    let image = (p.s("pattern") == "image").then(|| {
        let file = r.file(&format!("{path}.image"), p.s("image"));
        crate::media::image(&file).map(Arc::new).map_err(|e| r.bad(&format!("{path}.image"), e)).ok()
    }).flatten();
    if p.get("image").is_some() && p.s("pattern") != "image" { r.bad(&format!("{path}.pattern"), "set pattern to image to use a file") }
    Material {
        color: rgb(p.color("color")), color2: rgb(p.color("color2")), pattern: ["checker", "noise", "stripes", "image"].iter().position(|k| *k == p.s("pattern")).map_or(0, |i| i as u8 + 1),
        scale: f("pattern_scale"), image, metal: f("metallic"), rough: f("roughness"), ior: f("ior"), glass: f("transmission"), coat: f("clearcoat"), coat_rough: f("coat_roughness"),
        bump: f("bump"), glow: mul(rgb(p.color("emission")), f("emission_gain")),
    }
}

pub fn parse(r: &mut Reader, path: &str, p: &Props) -> Scene {
    let none = json!({});
    let camera = r.props("camera", &format!("{path}.camera"), p.any("camera").unwrap_or(&none));
    let list = |n: &str| p.any(n).and_then(Value::as_array).cloned().unwrap_or_default();
    let lights = list("lights").iter().enumerate().map(|(i, l)| r.props("light", &format!("{path}.lights[{i}]"), l)).collect::<Vec<_>>();
    let mut names: Vec<String> = vec![];
    let mut mats = vec![];
    for (k, v) in p.any("materials").and_then(Value::as_object).into_iter().flatten() {
        mats.push(material(r, &format!("{path}.materials.{k}"), v));
        names.push(k.clone());
    }
    if lights.is_empty() && p.color("sky").is_none() && mats.iter().all(|m| m.glow == [0.0; 3]) { r.bad(path, "the scene is dark; add lights, sky or a material with emission") }
    let grey = mats.len();
    mats.push(material(r, "", &json!({})));
    let raw = list("objects");
    if raw.is_empty() || raw.len() > 10000 { r.bad(&format!("{path}.objects"), "expected 1..10000 objects") }
    let (mut geos, mut seen, mut objects) = (vec![], Vec::<Value>::new(), vec![]);
    for (i, v) in raw.iter().take(10000).enumerate() {
        let at = format!("{path}.objects[{i}]");
        let o = r.props("object", &at, v);
        let shape = o.any("mesh").cloned().unwrap_or_default();
        // Equal meshes are built once.
        let mesh = seen.iter().position(|s| *s == shape).unwrap_or_else(|| {
            geos.push(Geo::new(&mesh::build(r, &format!("{at}.mesh"), &shape)));
            seen.push(shape);
            seen.len() - 1
        });
        let mat = if o.get("material").is_none() { grey } else {
            names.iter().position(|n| n == o.s("material")).unwrap_or_else(|| {
                r.bad(&format!("{at}.material"), format!("unknown material \"{}\"{}", o.s("material"), crate::film::nearest(o.s("material"), names.iter().map(String::as_str))));
                grey
            })
        };
        let scale = r.scale(&format!("{at}.scale"), o.any("scale").unwrap_or(&json!(1)));
        objects.push(Object { mesh, mat, p: o, scale, name: v["material"].as_str().map_or(format!("part {i}"), |m| format!("{m} {i}")) });
    }
    if geos.iter().map(|g| g.tris().len()).sum::<usize>() > mesh::MAX_TRIS { r.bad(path, "more than 5 million triangles") }
    Scene { camera, lights, mats, objects, geos, #[cfg(all(target_os = "macos", target_arch = "aarch64"))] model: Default::default() }
}

fn camera(p: &Props, t: f64) -> Camera {
    let (eye, target) = (p.v3("eye", t), p.v3("target", t));
    let ahead = unit(sub(target, eye));
    let side = unit(cross(ahead, if ahead[1].abs() > 0.9999 { [0.0, 0.0, -1.0] } else { [0.0, 1.0, 0.0] }));
    let up = cross(side, ahead);
    let (s, c) = p.f("roll", t).to_radians().sin_cos();
    let focus = p.opt("focus", t).map_or(len(sub(target, eye)).max(0.001), |v| v as f32);
    Camera { eye, ahead, right: add(mul(side, c), mul(up, -s)), up: add(mul(up, c), mul(side, s)), tan: (p.f("fov", t) / 2.0).to_radians().tan(), lens: p.f("aperture", t), focus }
}

fn light(p: &Props, t: f64) -> (Light, bool) {
    let (pos, target) = (p.v3("pos", t), p.v3("target", t));
    let e = mul(rgb(p.color("color")), p.f("power", t));
    let size = p.vec::<2>("size", t).unwrap_or([1.0; 2]).map(|v| v as f32 / 2.0);
    let n = unit(sub(target, pos));
    let l = match p.s("type") {
        "sphere" => Light::Sphere(pos, size[0] * 2.0, e),
        "sun" => {
            let half = (p.f("angle", t) / 2.0).max(0.01).to_radians();
            // Radiance that gives the asked irradiance on a surface facing the sun.
            Light::Sun(mul(n, -1.0), half.cos(), mul(e, 1.0 / (std::f32::consts::PI * half.sin().powi(2))))
        }
        _ => {
            let u = unit(cross(if n[1].abs() > 0.999 { [0.0, 0.0, 1.0] } else { [0.0, 1.0, 0.0] }, n));
            Light::Area(pos, mul(u, size[0]), mul(cross(n, u), size[1]), n, e)
        }
    };
    (l, p.b("visible"))
}

fn place(o: &Object, t: f64) -> Place {
    let r = mesh::rotation(o.p.v3("rot", t));
    let n = o.scale.0[0].v.len();
    let s: V3 = std::array::from_fn(|i| { let v = o.scale.at(t, i.min(n - 1)) as f32; if v.abs() < 1e-6 { 1e-6 } else { v } });
    let m = r.map(|row| [row[0] * s[0], row[1] * s[1], row[2] * s[2]]);
    let inv = std::array::from_fn(|i| [r[0][i] / s[i], r[1][i] / s[i], r[2][i] / s[i]]);
    Place { m, at: o.p.v3("pos", t), inv }
}

impl Scene {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn on_gpu(&self, w: &World, size: [usize; 2], spp: usize) -> Option<Vec<Dot>> {
        if CPU.load(Ordering::Relaxed) || w.objects.iter().all(|o| self.geos[o.0].tris().is_empty()) { return None }
        let gpu = crate::gpu::get()?;
        let say = |e: String| eprintln!("3D runs on the CPU: {e}");
        let model = self.model.get_or_init(|| gpu.model(&self.geos, &self.mats).map_err(say).ok()).as_ref()?;
        gpu.render(model, w, size, spp).map_err(say).ok()
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    fn on_gpu(&self, _: &World, _: [usize; 2], _: usize) -> Option<Vec<Dot>> { None }

    pub fn is_static(&self, p: &Props) -> bool {
        p.is_static() && self.camera.is_static() && self.lights.iter().all(Props::is_static) && self.objects.iter().all(|o| o.p.is_static() && o.scale.is_static())
    }
    fn moves(&self, p: &Props, a: f64, b: f64) -> bool {
        p.moves(a, b) || self.camera.moves(a, b) || self.lights.iter().any(|l| l.moves(a, b)) || self.objects.iter().any(|o| o.p.moves(a, b) || o.scale.moves(a, b))
    }

    /// Every visible part in world space, for GLB export.
    pub fn parts(&self, t: f64) -> Vec<(String, mesh::Mesh, [f32; 4], f32, f32)> {
        self.objects.iter().filter(|o| o.p.b("visible")).map(|o| {
            let p = place(o, t);
            let flip = dot(p.m[0], cross(p.m[1], p.m[2])) < 0.0;
            let m = self.geos[o.mesh].tris().iter().map(|t| {
                let mut t = *t;
                t.p = t.p.map(|q| add(rows(&p.m, q), p.at));
                t.n = t.n.map(|n| unit(add(add(mul(p.inv[0], n[0]), mul(p.inv[1], n[1])), mul(p.inv[2], n[2]))));
                if flip { t.p.swap(1, 2); t.n.swap(1, 2); t.uv.swap(1, 2) }
                t
            }).collect();
            let c = &self.mats[o.mat];
            (o.name.clone(), m, [c.color[0], c.color[1], c.color[2], 1.0], c.metal, c.rough)
        }).collect()
    }
}

/// `open` is the shutter time in source frames, around `t`.
pub fn render(s: &Scene, p: &Props, t: f64, open: f64, size: [usize; 2], threads: usize, draft: bool) -> Plane {
    let n = if open > 0.0 && s.moves(p, t - open / 2.0, t + open / 2.0) { 16 } else { 1 };
    let shown: Vec<&Object> = s.objects.iter().filter(|o| o.p.b("visible")).collect();
    let moments = (0..n).map(|i| {
        let t = t + open * ((i as f64 + 0.5) / n as f64 - 0.5);
        let gain = p.f("sky_gain", t);
        let sky = mul(rgb(p.color("sky")), gain);
        Moment { camera: camera(&s.camera, t), places: shown.iter().map(|o| place(o, t)).collect(), lights: s.lights.iter().map(|l| light(l, t)).collect(), sky, sky_top: p.color("sky_top").map_or(sky, |c| mul(rgb(Some(c)), gain)) }
    }).collect();
    let int = |f: &str| p.n(f, 0.0) as usize;
    let w = World::new(s.geos.iter().collect(), s.mats.clone(), shown.iter().map(|o| (o.mesh, o.mat)).collect(), moments, p.b("sky_visible"), int("bounces"), p.f("clamp", 0.0), int("seed") as u32);
    let (mut spp, mut denoise, mut k) = (int("spp"), int("denoise"), 1.0);
    if draft { (spp, denoise, k) = (spp.min(8), denoise.max(4), (size[0].max(size[1]) as f64 / 480.0).max(1.0)) }
    let [x, y] = size.map(|v| (v as f64 / k).round().max(1.0) as usize);
    let dots = s.on_gpu(&w, [x, y], spp);
    USED.fetch_or(if dots.is_some() { 2 } else { 1 }, Ordering::Relaxed);
    let dots = dots.unwrap_or_else(|| w.render(x, y, spp, threads));
    let mut out = w.finish(dots, x, y, spp, denoise, threads);
    let gain = p.f("exposure", t).exp2();
    let film = p.s("tonemap") == "agx";
    for c in &mut out.v {
        if c[3] <= 0.0 { *c = [0.0; 4]; continue }
        let v = [c[0], c[1], c[2]].map(|v| v * gain / c[3]);
        let v = if film { agx(v) } else { v.map(|v| v.clamp(0.0, 1.0)) };
        *c = [v[0] * c[3], v[1] * c[3], v[2] * c[3], c[3]];
    }
    out
}
