//! The `scene3d` source: reads the scene and sets up one frame for the tracer.
use crate::anim::Track;
use crate::draw::Plane;
use crate::film::{Props, Reader};
use crate::mesh::{self, V3, add, cross, dot, len, mul, sub, unit};
use crate::trace::{Camera, Dot, Fog, Geo, Light, Material, Moment, Place, World, agx, rows};
use serde_json::{Value, json};
use crate::cloth::{self, Cloth};
use crate::fluid::{Fluid, Kept};
use crate::body::{Body, Now};
use crate::nature::{self, Hair, Tree};
use crate::sim::{self, Field, Group, Keys, Piece, Pose, Run, Sim};
use std::sync::{Arc, Condvar, Mutex};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

/// Things whose mesh is made again for every frame, with the space of their object.
enum Life { Sea(Props), Tree(Tree, usize), Fur(usize, Hair), Body(Box<Body>) }

struct Object { mesh: usize, mat: usize, p: Arc<Props>, scale: Track, name: String, /** Its place in the simulation. */ piece: Option<usize> }

fn kept(run: &Run, t: f64) -> (&Vec<Kept>, &Vec<Kept>, f32) { sim::between(&run.kept, t * crate::fluid::RATE as f64 / 2.0) }

/// A simulation, the objects behind its groups, and what has been computed so far.
struct Physics { smoke: Option<Props>, sim: Sim, keys: Vec<Arc<Props>>, fps: f64, run: Mutex<Run> }

impl Physics {
    /// Hands `f` the run, ready up to source frame `t`, and `t` in seconds.
    fn with<R>(&self, p: &Props, t: f64, f: impl FnOnce(&Run, f64) -> R) -> R {
        let t = (t / self.fps).max(0.0);
        let mut run = self.run.lock().unwrap_or_else(|e| e.into_inner());
        self.sim.until(&mut run, t, &Keys { pose: &|i, t| { let p = &self.keys[i]; (p.v3("pos", t * self.fps), sim::quat(mesh::rotation(p.v3("rot", t * self.fps)))) }, wind: &|t| p.v3("wind", t * self.fps) });
        f(&run, t)
    }
    /// Poses of all pieces.
    fn at(&self, p: &Props, t: f64) -> Vec<Pose> {
        self.with(p, t, |run, t| {
            let (a, b, k) = sim::between(&run.log, t * sim::RATE as f64 / 2.0);
            a.iter().zip(b).map(|(a, b)| sim::mix(*a, *b, k)).collect()
        })
    }
    /// Meshes of everything soft, in world space.
    fn soft(&self, p: &Props, t: f64) -> Vec<mesh::Mesh> {
        self.with(p, t, |run, t| {
            let (a, b, k) = sim::between(&run.points, t * sim::RATE as f64 / 4.0);
            self.sim.cloths.iter().enumerate().map(|(i, c)| c.mesh(&a[i].iter().zip(&b[i]).map(|(a, b)| mesh::lerp(*a, *b, k)).collect::<Vec<_>>()))
                .chain(self.sim.fluids.iter().enumerate().filter(|f| f.1.liquid).map(|(i, f)| { let (a, b, k) = kept(run, t); f.skin(&a[i], &b[i], k) })).collect()
        })
    }
    fn fog(&self, p: &Props, t: f64) -> Option<Fog> {
        let q = self.smoke.as_ref()?;
        let i = self.sim.fluids.iter().position(|f| !f.liquid)?;
        let (lo, s, n, v) = self.with(p, t, |run, t| { let (a, b, k) = kept(run, t); self.sim.fluids[i].cloud(&a[i], &b[i], k) });
        (!v.is_empty()).then(|| Fog::new(lo, s, n, v, rgb(q.color("color")), q.f("density", t), q.f("fire", t)))
    }
}

pub struct Scene { camera: Props, lights: Vec<Props>, mats: Vec<Material>, objects: Vec<Object>, geos: Vec<Geo>, /** Objects whose mesh changes every frame. */ soft: Vec<Object>, life: Vec<(Object, Life)>, sun: Option<Props>, fps: f64, physics: Option<Physics>, #[cfg(all(target_os = "macos", target_arch = "aarch64"))] model: std::sync::OnceLock<Option<crate::gpu::Model>> }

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
        scale: f("pattern_scale"), image, metal: f("metallic"), rough: f("roughness"), ior: f("ior"), glass: f("transmission"), thin: f("translucency"), coat: f("clearcoat"), coat_rough: f("coat_roughness"),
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
    let sun = p.any("sun").map(|v| r.props("sun", &format!("{path}.sun"), v));
    if sun.is_some() && p.color("sky").is_some() { r.bad(&format!("{path}.sky"), "sun already brings a sky; use one of them") }
    if lights.is_empty() && sun.is_none() && p.color("sky").is_none() && mats.iter().all(|m| m.glow == [0.0; 3]) { r.bad(path, "the scene is dark; add lights, sky, sun or a material with emission") }
    let grey = mats.len();
    for m in [json!({}), json!({"color": "#120D0B", "roughness": 0.25, "clearcoat": 1}), json!({"color": "#3A0C0E", "roughness": 0.4}), json!({"color": "#4F7A2C", "roughness": 0.55, "translucency": 0.5})] { mats.push(material(r, "", &m)) }
    let pick = |r: &mut Reader, at: String, id: &str| names.iter().position(|n| n == id).unwrap_or_else(|| {
        r.bad(&at, format!("unknown material \"{id}\"{}", crate::film::nearest(id, names.iter().map(String::as_str))));
        grey
    });
    let raw = list("objects");
    if raw.is_empty() && p.any("smoke").is_none() && p.any("liquid").is_none() || raw.len() > 10000 { r.bad(&format!("{path}.objects"), "expected 1..10000 objects") }
    let (mut geos, mut seen, mut objects) = (vec![], Vec::<(Value, usize)>::new(), vec![]);
    let (mut pieces, mut groups, mut anchored, mut keys) = (vec![], vec![], vec![], vec![]);
    let windy = !p.is_still("wind");
    let (mut life, mut living) = (Vec::<(Object, Life)>::new(), 0);
    let (mut soft, mut cloths, mut points) = (Vec::<Object>::new(), vec![], 0);
    for (i, v) in raw.iter().take(10000).enumerate() {
        let at = format!("{path}.objects[{i}]");
        let o = r.props("object", &at, v);
        let shape = o.any("mesh").cloned().unwrap_or_default();
        let kind = shape["type"].as_str().unwrap_or("").to_string();
        let mat = if o.get("material").is_none() { grey } else { pick(r, format!("{at}.material"), o.s("material")) };
        let scale = r.scale(&format!("{at}.scale"), o.any("scale").unwrap_or(&json!(1)));
        let rigged = kind == "file" && o.any("motion").is_some();
        let own = matches!(kind.as_str(), "ocean" | "tree" | "figure") || rigged;
        if (own || o.any("hair").is_some()) && (o.any("physics").is_some() || o.any("cloth").is_some()) { r.bad(&at, "physics and cloth can't be combined with hair, or with an ocean, tree, figure or motion"); continue }
        if o.any("motion").is_some() && !rigged && kind != "figure" { r.bad(&format!("{at}.motion"), "only a figure or a rigged .glb can move like this"); continue }
        if own {
            let here = format!("{at}.mesh");
            if o.any("hair").is_some() { r.bad(&format!("{at}.hair"), if kind == "figure" { "a figure has its hair inside mesh" } else { "grows only on plain meshes" }); continue }
            let q = r.props(if rigged { "mesh" } else { &kind }, &here, &shape);
            let mut push = |o: &Arc<Props>, scale: &Track, name: String, l| life.push((Object { mesh: 0, mat, p: o.clone(), scale: scale.clone(), name, piece: None }, l));
            let o = Arc::new(o);
            match kind.as_str() {
                "ocean" => { living += 2 * (q.n("segments", 0.0) as usize).pow(2); push(&o, &scale, format!("ocean {i}"), Life::Sea(q)) }
                "tree" => {
                    let leaf = if q.get("leaf").is_none() { grey + 3 } else { pick(r, format!("{here}.leaf"), q.s("leaf")) };
                    if windy {
                        let t = Tree::new(&q);
                        living += t.tris();
                        push(&o, &scale, format!("tree {i}"), Life::Tree(t, leaf));
                        continue;
                    }
                    let first = seen.iter().find(|s| s.0 == shape).map(|s| s.1).unwrap_or_else(|| {
                        geos.extend(Tree::new(&q).parts([0.0; 3], 0.0, 0.0).into_iter().map(Geo::new));
                        seen.push((shape.clone(), geos.len() - 2));
                        geos.len() - 2
                    });
                    for (k, m, n) in [(0, mat, "bark"), (1, leaf, "leaves")] { objects.push(Object { mesh: first + k, mat: m, p: o.clone(), scale: scale.clone(), name: format!("{n} {i}"), piece: None }) }
                }
                _ => {
                    let body = if rigged { Body::model(r, &format!("{here}.path"), q.s("path"), mat) } else { Some(Body::figure(r, &here, &q, mat, [grey + 1, grey + 2], &pick)) };
                    let Some(mut b) = body else { continue };
                    if let Some(v) = o.any("motion") { b.set_motion(r, &format!("{at}.motion"), v) }
                    living += b.tris();
                    push(&o, &scale, format!("figure {i}"), Life::Body(Box::new(b)));
                }
            }
            continue;
        }
        // Equal meshes are built once.
        let mesh = seen.iter().find(|s| s.0 == shape).map(|s| s.1).unwrap_or_else(|| {
            geos.push(Geo::new(mesh::build(r, &format!("{at}.mesh"), &shape)));
            seen.push((shape.clone(), geos.len() - 1));
            geos.len() - 1
        });
        let name = v["material"].as_str().map_or(format!("part {i}"), |m| format!("{m} {i}"));
        let o = Arc::new(o);
        if let Some(raw) = o.any("cloth") {
            let at = format!("{at}.cloth");
            let c = r.props("cloth", &at, raw);
            let shape = r.props("mesh", "", &shape);
            let size: V3 = std::array::from_fn(|k| scale.at(0.0, k.min(scale.0[0].v.len() - 1)) as f32);
            if o.any("physics").is_some() || !scale.is_static() || size.iter().any(|s| *s <= 0.0) { r.bad(&at, "can't be combined with physics, and needs a scale above 0 without keys"); continue }
            let flat = shape.s("type") == "plane";
            let cells = c.n("cells", 0.0);
            let m = if flat { let d = shape.v3("size", 0.0); cloth::sheet(std::array::from_fn(|k| d[k] * size[k]), cells as usize) } else {
                let mut m = geos[mesh].tris().to_vec();
                for t in &mut m { t.p = t.p.map(|p| std::array::from_fn(|k| p[k] * size[k])) }
                let [lo, hi] = sim::bounds(m.iter().flat_map(|t| t.p));
                let edge = sub(hi, lo).iter().fold(0.0, |a: f32, b| a.max(*b)) / cells as f32;
                if m.len() > cloth::MAX_POINTS * 2 { r.bad(&at, "the mesh is too fine for cloth; use fewer segments"); continue }
                cloth::finer(&m, edge)
            };
            points += m.len() / 2;
            if points > cloth::MAX_POINTS { r.bad(&at, format!("more than {} cloth points in one scene; use fewer cells", cloth::MAX_POINTS)); continue }
            let [lo, hi] = sim::bounds(m.iter().flat_map(|t| t.p));
            let reach = len(sub(hi, lo)) / cells as f32 * 0.4;
            let mut pins: Vec<[Option<f32>; 3]> = vec![];
            for v in c.any("pins").and_then(Value::as_array).into_iter().flatten() {
                let point = v.as_array().filter(|a| a.len() == 3 && a.iter().all(Value::is_number)).map(|a| std::array::from_fn(|k| Some(a[k].as_f64().unwrap_or(0.0) as f32 * size[k])));
                let mut side = [None; 3];
                let text: Vec<char> = v.as_str().unwrap_or("").chars().collect();
                let fine = !text.is_empty() && text.len().is_multiple_of(2) && text.chunks(2).all(|p| {
                    let k = ['x', 'y', 'z'].iter().position(|a| *a == p[1]);
                    k.is_some_and(|k| { side[k] = Some(if p[0] == '+' { hi[k] } else { lo[k] }); p[0] == '+' || p[0] == '-' })
                });
                match point.or(fine.then_some(side)) { Some(p) => pins.push(p), None => r.bad(&format!("{at}.pins"), "expected sides like \"-z\", corners like \"-x-z\" or points [x,y,z]") }
            }
            let fabric = cloth::FABRICS.iter().find(|f| f.0 == c.s("fabric")).map_or(&cloth::FABRICS[0].1, |f| &f.1);
            let mut made = Cloth::new(&m, keys.len(), fabric, flat, |p| pins.iter().any(|q| len(std::array::from_fn(|k| q[k].map_or(0.0, |v| v - p[k]))) < reach));
            made.pressure = c.f("pressure", 0.0);
            if made.pressure > 0.0 && (flat || mesh::solid(&m).0 <= 0.0) { r.bad(&format!("{at}.pressure"), "needs a closed mesh") }
            if let Some(t) = c.opt("release", 0.0) { made.release = (t / r.fps) as f32 }
            keys.push(o.clone());
            soft.push(Object { mesh: cloths.len(), mat, p: o, scale: Track::constant(vec![1.0]), name: format!("{name} cloth"), piece: None });
            cloths.push(made);
            continue;
        }
        if let Some(raw) = o.any("hair") {
            let at = format!("{at}.hair");
            let q = r.props("hair", &at, raw);
            let mat = if q.get("material").is_none() { mat } else { pick(r, format!("{at}.material"), q.s("material")) };
            if q.n("count", 0.0) * q.n("joints", 0.0) > 6e5 { r.bad(&at, "count * joints is more than 600000") } else {
                let h = Hair::new(&q, geos[mesh].tris(), |_, _| 1.0);
                living += h.tris();
                life.push((Object { mesh: 0, mat, p: o.clone(), scale: scale.clone(), name: format!("{name} hair"), piece: None }, Life::Fur(mesh, h)));
            }
        }
        let Some(raw) = o.any("physics") else { objects.push(Object { mesh, mat, p: o, scale, name, piece: None }); continue };
        let at = format!("{at}.physics");
        let ph = r.props("physics", &at, raw);
        let size: V3 = std::array::from_fn(|k| scale.at(0.0, k.min(scale.0[0].v.len() - 1)) as f32);
        if !scale.is_static() || size.iter().any(|s| *s <= 0.0) { r.bad(&at, "needs a scale above 0 without keys"); continue }
        let mut solid: Vec<mesh::Tri> = geos[mesh].tris().to_vec();
        for t in &mut solid {
            t.p = t.p.map(|p| std::array::from_fn(|k| p[k] * size[k]));
            t.n = t.n.map(|n| unit(std::array::from_fn(|k| n[k] / size[k])));
        }
        let shape = r.props("mesh", "", &shape);
        let (dims, flat) = (shape.v3("size", 0.0), shape.s("type") == "plane");
        let field = match shape.s("type") {
            "sphere" if size[0] == size[1] && size[1] == size[2] => Some(Field::Ball([0.0; 3], shape.f("radius", 0.0) * size[0])),
            "box" => Some(Field::Block([0.0; 3], std::array::from_fn(|k| dims[k] * size[k] / 2.0), (0..3).map(|k| shape.f("bevel", 0.0).min(dims[k] / 2.0) * size[k]).fold(f32::MAX, f32::min))),
            "plane" => {
                let half = [dims[0] * size[0] / 2.0, dims[0].max(dims[2]) * size[0].max(size[2]) / 8.0, dims[2] * size[2] / 2.0];
                solid = mesh::slab(half);
                Some(Field::Block([0.0, -half[1], 0.0], half, 0.0))
            }
            _ => None,
        };
        let fixed = ph.s("type") == "fixed";
        if flat && !fixed { r.bad(&at, "a plane can only be fixed; use a thin box"); continue }
        if mesh::solid(&solid).0 <= 0.0 { r.bad(&at, "the mesh has no closed volume; use a closed shape"); continue }
        let br = ph.any("break").map(|v| r.props("break", &format!("{at}.break"), v));
        let start = if raw.get("start").is_some() { ph.n("start", 0.0) } else { 0.0 };
        let group = Group {
            object: keys.len(), fixed, start: (start / r.fps) as f32, friction: ph.f("friction", 0.0), bounce: ph.f("bounce", 0.0), drag: ph.f("drag", 0.0),
            velocity: ph.v3("velocity", 0.0), spin: ph.v3("spin", 0.0).map(f32::to_radians),
            strength: br.as_ref().map(|b| b.f("strength", 0.0)), at: br.as_ref().and_then(|b| b.opt("at", 0.0)).map(|t| (t / r.fps) as f32), burst: br.as_ref().map_or(0.0, |b| b.f("burst", 0.0)),
        };
        keys.push(o.clone());
        let (g, density) = (groups.len(), ph.f("density", 0.0));
        groups.push(group);
        let Some(br) = br.filter(|_| !flat) else {
            objects.push(Object { mesh, mat, p: o, scale, name, piece: Some(pieces.len()) });
            pieces.push(Piece::new(&solid, field, 40, 120, 1.0, density, g));
            anchored.push(true);
            continue;
        };
        let inner = if br.get("inside").is_none() { mat } else { pick(r, format!("{at}.break.inside"), br.s("inside")) };
        let whole = Piece::new(&solid, field, 32, 1, 1.0, density, g);
        let sites = sim::sites(&solid, &whole.field, br.n("pieces", 0.0) as usize, br.n("seed", 0.0) as u32, br.get("focus").map(|_| { let f = br.v3("focus", 0.0); std::array::from_fn(|k| f[k] * size[k]) }));
        let parts = mesh::shatter(&solid, &sites);
        if pieces.len() + parts.len() > sim::MAX_PIECES { r.bad(&at, format!("more than {} pieces in one scene", sim::MAX_PIECES)); continue }
        let [lo, hi] = [whole.lo, whole.hi];
        let made = sim::many(&parts, |[a, b]| Piece::new(&[&a[..], &b[..]].concat(), None, 14, 28, 0.96, density, g));
        for (p, [skin, cut]) in made.into_iter().zip(parts) {
            // Splinters without volume would only upset the solver.
            if p.mass <= 0.0 { continue }
            let slack = p.radius * 0.1;
            let near = |k: usize, top: bool| if top { p.hi[k] > hi[k] - slack } else { p.lo[k] < lo[k] + slack };
            anchored.push(match br.s("anchor") { "top" => near(1, true), "all" => true, "none" => false, "edges" => (0..3).filter(|k| hi[*k] - lo[*k] > len(sub(hi, lo)) * 0.2).any(|k| near(k, true) || near(k, false)), _ => near(1, false) });
            for (m, mat, tag) in [(skin, mat, "shard"), (cut, inner, "break")] {
                if m.is_empty() { continue }
                geos.push(Geo::new(m));
                objects.push(Object { mesh: geos.len() - 1, mat, p: o.clone(), scale: Track::constant(vec![1.0]), name: format!("{name} {tag} {}", pieces.len()), piece: Some(pieces.len()) });
            }
            pieces.push(p);
        }
    }
    if living + geos.iter().map(|g| g.tris().len()).sum::<usize>() > mesh::MAX_TRIS { r.bad(path, "more than 5 million triangles") }
    let mut fluids = vec![];
    let mut smoke = None;
    for topic in ["smoke", "liquid"] {
        let Some(v) = p.any(topic) else { continue };
        let at = format!("{path}.{topic}");
        let q = r.props(topic, &at, v);
        let mut f = Fluid::new(topic == "liquid", q.v3("pos", 0.0), q.v3("size", 0.0), q.n("cells", 0.0) as usize);
        if f.cells() > crate::fluid::MAX_CELLS { r.bad(&at, "more than 6 million cells"); continue }
        (f.fps, f.seed) = (r.fps, q.n("seed", 0.0) as u32);
        let list = q.any("sources").and_then(Value::as_array).cloned().unwrap_or_default();
        if list.len() > 100 { r.bad(&format!("{at}.sources"), "expected at most 100 sources") }
        f.sources = list.iter().take(100).enumerate().map(|(i, s)| r.props("source", &format!("{at}.sources[{i}]"), s)).collect();
        if f.liquid {
            for (i, b) in q.any("fill").and_then(Value::as_array).into_iter().flatten().take(100).enumerate() {
                let n: Vec<f32> = b.as_array().into_iter().flatten().filter_map(Value::as_f64).map(|v| v as f32).collect();
                if n.len() != 6 || n[3..].iter().any(|v| *v <= 0.0) { r.bad(&format!("{at}.fill[{i}]"), "expected [x,y,z,width,height,depth]"); continue }
                f.blocks.push([[n[0], n[1], n[2]], [n[3], n[4], n[5]]]);
            }
            if f.blocks.is_empty() && f.sources.is_empty() { r.bad(&at, "nothing to pour; add fill or sources") }
            let mat = if q.get("material").is_none() { grey } else { pick(r, format!("{at}.material"), q.s("material")) };
            soft.push(Object { mesh: cloths.len(), mat, p: Arc::new(r.props("object", "", &json!({"mesh": {"type": "box"}}))), scale: Track::constant(vec![1.0]), name: "liquid".into(), piece: None });
        } else {
            if f.sources.is_empty() { r.bad(&at, "add sources") }
            (f.rise, f.fade, f.cool, f.swirl) = (q.f("rise", 0.0), q.f("fade", 0.0), q.f("cool", 0.0), q.f("swirl", 0.0));
            smoke = Some(q);
        }
        fluids.push(f);
    }
    let physics = (!pieces.is_empty() || !cloths.is_empty() || !fluids.is_empty()).then(|| Physics { smoke, sim: Sim::new(pieces, groups, anchored, p.v3("gravity", 0.0), cloths, p.f("gust", 0.0), fluids), keys, fps: r.fps, run: Mutex::default() });
    Scene { camera, lights, mats, objects, geos, soft, life, sun, fps: r.fps, physics, #[cfg(all(target_os = "macos", target_arch = "aarch64"))] model: Default::default() }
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

fn place(o: &Object, t: f64, poses: &[Pose]) -> Place {
    let (at, r) = o.piece.map_or_else(|| (o.p.v3("pos", t), mesh::rotation(o.p.v3("rot", t))), |i| (poses[i].0, sim::matrix(poses[i].1)));
    let n = o.scale.0[0].v.len();
    let s: V3 = std::array::from_fn(|i| { let v = o.scale.at(t, i.min(n - 1)) as f32; if v.abs() < 1e-6 { 1e-6 } else { v } });
    let m = r.map(|row| [row[0] * s[0], row[1] * s[1], row[2] * s[2]]);
    let inv = std::array::from_fn(|i| [r[0][i] / s[i], r[1][i] / s[i], r[2][i] / s[i]]);
    Place { m, at, inv }
}

impl Scene {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn on_gpu(&self, w: &World, size: [usize; 2], spp: usize) -> Option<Vec<Dot>> {
        if CPU.load(Ordering::Relaxed) || w.objects.iter().all(|o| w.geos[o.0].tris().is_empty()) { return None }
        let gpu = crate::gpu::get()?;
        let say = |e: String| eprintln!("3D runs on the CPU: {e}");
        // Soft meshes change every frame, so their model can't be kept.
        let made;
        let model = if self.soft.is_empty() && self.life.is_empty() { self.model.get_or_init(|| gpu.model(&w.geos, &self.mats).map_err(say).ok()).as_ref()? } else { made = gpu.model(&w.geos, &self.mats).map_err(say).ok()?; &made };
        gpu.render(model, w, size, spp).map_err(say).ok()
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    fn on_gpu(&self, _: &World, _: [usize; 2], _: usize) -> Option<Vec<Dot>> { None }

    fn poses(&self, p: &Props, t: f64) -> Vec<Pose> { self.physics.as_ref().map_or(vec![], |f| f.at(p, t)) }

    pub fn is_static(&self, p: &Props) -> bool {
        let alive = self.life.iter().any(|(_, l)| match l { Life::Sea(_) => true, Life::Body(b) => !b.is_static(), _ => !p.is_still("wind") });
        let drifts = self.sun.as_ref().is_some_and(|s| !s.is_static() || !s.is_still("clouds"));
        !alive && !drifts && self.life.iter().all(|(o, _)| o.p.is_static() && o.scale.is_static()) && self.physics.is_none() && p.is_static() && self.camera.is_static() && self.lights.iter().all(Props::is_static) && self.objects.iter().all(|o| o.p.is_static() && o.scale.is_static())
    }
    fn moves(&self, p: &Props, a: f64, b: f64) -> bool {
        self.physics.is_some() || p.moves(a, b) || self.camera.moves(a, b) || self.lights.iter().any(|l| l.moves(a, b)) || self.objects.iter().chain(self.life.iter().map(|l| &l.0)).any(|o| o.p.moves(a, b) || o.scale.moves(a, b))
    }

    /// The meshes of everything alive with their objects and materials, in the space of the object.
    /// The last value tells that it stays put while the shutter is open: a body that walked turns where it is, not around its `pos`.
    fn alive(&self, p: &Props, t: f64) -> Vec<(&Object, usize, mesh::Mesh, bool)> {
        let (wind, gust, s) = (p.v3("wind", t), p.f("gust", t), t / self.fps);
        let mut out = vec![];
        for (o, l) in self.life.iter().filter(|l| l.0.p.b("visible")) {
            let at = place(o, t, &[]);
            let turned = |v: V3| mul(unit(rows(&at.inv, v)), len(v));
            let down = turned([0.0, -1.0, 0.0]);
            let blow = |q: V3| if wind == [0.0; 3] { wind } else {
                let q = sub(add(rows(&at.m, q), at.at), mul(wind, s as f32));
                turned(mul(wind, (1.0 + gust * 2.0 * crate::fx::fbm(mul(q, 0.8), 11, 3)).max(0.0)))
            };
            match l {
                Life::Sea(q) => out.push((o, o.mat, nature::ocean(q, s), false)),
                Life::Tree(tree, leaf) => { let [a, b] = tree.parts(turned(wind), gust, s); out.extend([(o, o.mat, a, false), (o, *leaf, b, false)]) }
                Life::Fur(m, h) => out.push((o, o.mat, h.mesh(self.geos[*m].tris(), down, &blow, None), false)),
                Life::Body(b) => out.extend(b.meshes(&Now { t, fps: self.fps, turn: &|t| mesh::rotation(o.p.v3("rot", t)), straight: o.p.track("rot").is_none_or(Track::is_static), inside: &|q| rows(&at.inv, sub(q, at.at)), down, blow: &blow }).into_iter().map(|(mat, m)| (o, mat, m, o.p.track("rot").is_some_and(|k| !k.is_static())))),
            }
        }
        out
    }

    /// Every visible part in world space, for GLB export.
    pub fn parts(&self, p: &Props, t: f64) -> Vec<(String, mesh::Mesh, [f32; 4], f32, f32)> {
        let poses = self.poses(p, t);
        let soft = self.physics.as_ref().map_or(vec![], |f| f.soft(p, t)).into_iter().zip(&self.soft).filter(|o| o.1.p.b("visible")).map(|(m, o)| {
            let c = &self.mats[o.mat];
            (o.name.clone(), m, [c.color[0], c.color[1], c.color[2], 1.0], c.metal, c.rough)
        });
        let show = |o: &Object, mat: usize, m: &[mesh::Tri]| {
            let p = place(o, t, &poses);
            let flip = dot(p.m[0], cross(p.m[1], p.m[2])) < 0.0;
            let m = m.iter().map(|t| {
                let mut t = *t;
                t.p = t.p.map(|q| add(rows(&p.m, q), p.at));
                t.n = t.n.map(|n| unit(add(add(mul(p.inv[0], n[0]), mul(p.inv[1], n[1])), mul(p.inv[2], n[2]))));
                if flip { t.p.swap(1, 2); t.n.swap(1, 2); t.uv.swap(1, 2) }
                t
            }).collect();
            let c = &self.mats[mat];
            (o.name.clone(), m, [c.color[0], c.color[1], c.color[2], 1.0], c.metal, c.rough)
        };
        self.objects.iter().filter(|o| o.p.b("visible")).map(|o| show(o, o.mat, self.geos[o.mesh].tris())).chain(soft).chain(self.alive(p, t).iter().map(|(o, mat, m, _)| show(o, *mat, m))).collect()
    }
}

/// A place among the frames that may hold large meshes.
struct Room;
static TAKEN: (Mutex<usize>, Condvar) = (Mutex::new(0), Condvar::new());
impl Room {
    fn enter() -> Room {
        let mut n = TAKEN.0.lock().unwrap_or_else(|e| e.into_inner());
        while *n >= 2 { n = TAKEN.1.wait(n).unwrap_or_else(|e| e.into_inner()) }
        *n += 1;
        Room
    }
}
impl Drop for Room {
    fn drop(&mut self) { *TAKEN.0.lock().unwrap_or_else(|e| e.into_inner()) -= 1; TAKEN.1.notify_one() }
}

/// `open` is the shutter time in source frames, around `t`.
pub fn render(s: &Scene, p: &Props, t: f64, open: f64, size: [usize; 2], threads: usize, draft: bool) -> Plane {
    let n = if open > 0.0 && s.moves(p, t - open / 2.0, t + open / 2.0) { 16 } else { 1 };
    let shown: Vec<&Object> = s.objects.iter().filter(|o| o.p.b("visible")).collect();
    // shortcut: soft things stand still while the shutter is open, one mesh for each moment when that shows.
    let made: Vec<Geo> = s.physics.as_ref().filter(|_| !s.soft.is_empty()).map_or(vec![], |f| f.soft(p, t)).into_iter().map(Geo::new).collect();
    // Hair and leaves of one frame take hundreds of megabytes, so few frames hold them at the same time.
    let _room = (!s.life.is_empty()).then(Room::enter);
    let (alive, skins): (Vec<_>, Vec<Geo>) = s.alive(p, t).into_iter().map(|(o, mat, m, stays)| ((o, mat, stays), Geo::new(m))).unzip();
    let geos: Vec<&Geo> = s.geos.iter().chain(&made).chain(&skins).collect();
    let still = Place { m: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], at: [0.0; 3], inv: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] };
    let soft: Vec<(usize, usize)> = s.soft.iter().filter(|o| o.p.b("visible")).map(|o| (s.geos.len() + o.mesh, o.mat)).collect();
    let gain = p.f("sky_gain", t);
    let outside = s.sun.as_ref().map(|q| {
        let (mut dome, beam, shade) = nature::sky(q, t, t / s.fps, p.v3("wind", t));
        for v in &mut dome.v { for c in &mut v[..3] { *c *= gain } }
        let half = (q.f("angle", 0.0) / 2.0).max(0.01).to_radians();
        (dome, (nature::sun_way(q, t), half.cos(), mul(beam, gain / (std::f32::consts::PI * half.sin().powi(2))), p.b("sky_visible") && shade < 0.4))
    });
    let now = t;
    let moments = (0..n).map(|i| {
        let t = t + open * ((i as f64 + 0.5) / n as f64 - 0.5);
        let gain = p.f("sky_gain", t);
        let poses = s.poses(p, t);
        let sky = mul(rgb(p.color("sky")), gain);
        Moment { camera: camera(&s.camera, t), places: shown.iter().map(|o| place(o, t, &poses)).chain(soft.iter().map(|_| still)).chain(alive.iter().map(|a| place(a.0, if a.2 { now } else { t }, &poses))).collect(), lights: s.lights.iter().map(|l| light(l, t)).chain(outside.iter().map(|s| (Light::Sun(s.1.0, s.1.1, s.1.2), s.1.3))).collect(), sky, sky_top: p.color("sky_top").map_or(sky, |c| mul(rgb(Some(c)), gain)) }
    }).collect();
    let int = |f: &str| p.n(f, 0.0) as usize;
    let first = s.geos.len() + made.len();
    let mut w = World::new(geos, s.mats.clone(), shown.iter().map(|o| (o.mesh, o.mat)).chain(soft.iter().copied()).chain(alive.iter().enumerate().map(|(i, a)| (first + i, a.1))).collect(), moments, p.b("sky_visible"), int("bounces"), p.f("clamp", 0.0), int("seed") as u32, s.physics.as_ref().and_then(|f| f.fog(p, t)));
    w.dome = outside.map(|s| s.0);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn scene(objects: Value) -> Scene {
        let mut r = Reader::bare();
        let p = r.props("scene3d", "s", &json!({"type": "scene3d", "camera": {"eye": [0, 1, 5]}, "sky": "#FFFFFF", "objects": objects}));
        let s = parse(&mut r, "s", &p);
        assert!(r.issues.is_empty(), "{:?}", r.issues);
        s
    }
    fn floor() -> Value { json!({"mesh": {"type": "plane", "size": [40, 1, 40]}, "physics": {"type": "fixed", "bounce": 0}}) }

    #[test]
    fn bodies_follow_the_formulas() {
        let s = scene(json!([floor(),
            {"mesh": {"type": "sphere", "radius": 0.1}, "pos": [0, 2.1, 0], "physics": {"bounce": 0.8, "drag": 0}},
            {"mesh": {"type": "box", "size": [0.4, 0.2, 0.4]}, "pos": [5, 0.1, 0], "physics": {"velocity": [0, 0, 4], "friction": 0.4, "bounce": 0, "drag": 0}},
            {"mesh": {"type": "torus", "radius": 0.3, "radius2": 0.1}, "pos": [-5, 0.8, 0], "rot": [70, 0, 0], "physics": {"bounce": 0}}]));
        let (p, none) = (s.physics.as_ref().unwrap(), Reader::bare().props("scene3d", "", &json!({"type": "scene3d"})));
        let y = |t: f64, i: usize| p.at(&none, t * 60.0)[i].0[1] as f64;
        // Falls 0.5 g t^2.
        assert!((y(0.5, 1) - (2.1 - 0.5 * 9.81 * 0.25)).abs() < 0.01, "{}", y(0.5, 1));
        // Lands after 0.639 s and rises to 0.8 * 0.8 of the height.
        let top = (40..90).map(|f| y(f as f64 / 60.0, 1)).fold(0.0, f64::max);
        assert!((top - 0.1 - 2.0 * 0.64).abs() < 0.05, "{top}");
        // Slides v^2 / (2 mu g); the friction of a pair is the root of both.
        let far = p.at(&none, 240.0)[2].0[2] as f64;
        assert!((far - 16.0 / (2.0 * 0.2f64.sqrt() * 9.81)).abs() < 0.05, "{far}");
        // A ring ends flat on the floor.
        assert!((y(5.0, 3) - 0.1).abs() < 0.005, "{}", y(5.0, 3));
    }

    #[test]
    fn stacks_stand_and_any_order_gives_the_same_poses() {
        let mut o = vec![floor()];
        for i in 0..10 { o.push(json!({"mesh": {"type": "box", "size": [0.4, 0.4, 0.4], "bevel": 0.02}, "pos": [0, 0.2 + 0.4 * i as f64, 0], "physics": {}})) }
        o.push(json!({"mesh": {"type": "box", "size": [1, 1, 0.2]}, "pos": [3, 0.5, 0], "physics": {"type": "fixed", "break": {"pieces": 60}}}));
        o.push(json!({"mesh": {"type": "sphere", "radius": 0.15}, "pos": [3, 0.6, 2], "physics": {"velocity": [0, 1, -8], "density": 7800}}));
        let o = Value::Array(o);
        let (a, b) = (scene(o.clone()), scene(o));
        let (a, b) = (a.physics.unwrap(), b.physics.unwrap());
        let none = Reader::bare().props("scene3d", "", &json!({}));
        let late = a.at(&none, 300.0);
        for f in [7.0, 31.25, 300.0, 90.0] { assert!(a.at(&none, f) == b.at(&none, f)) }
        for (i, p) in late[1..11].iter().enumerate() { assert!((p.0[1] - 0.2 - 0.4 * i as f32).abs() < 0.01 && p.0[0].abs() < 0.01, "{i} {p:?}") }
        let n = late.len();
        assert!(n > 60, "{n}");
        // The hit wall falls apart, nothing goes through the floor.
        let moved = late[11..n - 1].iter().filter(|p| len(sub(p.0, [3.0, 0.5, 0.0])) > 0.05).count();
        assert!(moved > 20, "{moved}");
        assert!(late.iter().zip(&a.sim.pieces).all(|(p, q)| (0..8).map(|k| add(p.0, rows(&sim::matrix(p.1), std::array::from_fn(|i| if k >> i & 1 == 0 { q.lo[i] } else { q.hi[i] })))[1]).fold(f32::MIN, f32::max) > -0.02));
    }
    #[test]
    fn cloth_drapes_hangs_and_holds_air() {
        let s = scene(json!([floor(),
            {"mesh": {"type": "sphere", "radius": 0.5}, "pos": [0, 0.5, 0], "physics": {"type": "fixed"}},
            {"mesh": {"type": "plane", "size": [1.2, 1, 1.2]}, "pos": [0, 1.1, 0], "cloth": {"cells": 24}},
            {"mesh": {"type": "plane", "size": [1, 1, 1]}, "pos": [5, 2, 0], "rot": [90, 0, 0], "cloth": {"cells": 16, "pins": ["-z"]}},
            {"mesh": {"type": "sphere", "radius": 0.4, "segments": 24}, "pos": [-5, 0.5, 0], "cloth": {"cells": 12, "pressure": 1000}}]));
        let (p, none) = (s.physics.as_ref().unwrap(), Reader::bare().props("scene3d", "", &json!({})));
        let m = p.soft(&none, 90.0);
        let ends = |m: &mesh::Mesh, k: usize| m.iter().flat_map(|t| t.p).map(|p| p[k]).fold([f32::MAX, f32::MIN], |a, v| [a[0].min(v), a[1].max(v)]);
        // It hangs over the ball and nowhere enters it.
        assert!(m[0].iter().flat_map(|t| t.p).all(|q| len(sub(q, [0.0, 0.5, 0.0])) > 0.5));
        assert!((ends(&m[0], 1)[1] - 1.0).abs() < 0.03 && ends(&m[0], 1)[0] < 0.75, "{:?}", ends(&m[0], 1));
        // Cotton of a meter barely stretches under its own weight, and its pins stay.
        let y = ends(&m[1], 1);
        assert!((y[1] - 2.5).abs() < 1e-3 && (y[0] - 1.5).abs() < 0.02, "{y:?}");
        // The ball of cloth keeps its air.
        let v = mesh::solid(&m[2]).0;
        assert!((v / (4.0 / 3.0 * std::f32::consts::PI * 0.064) - 1.0).abs() < 0.08, "{v}");
        assert!(p.soft(&none, 41.0).concat().iter().zip(&scene_again(&s, 41.0)).all(|(a, b)| a.p == b.p));
    }
    #[test]
    fn water_settles_and_carries() {
        let v = json!({"type": "scene3d", "camera": {"eye": [0, 1, 5]}, "sky": "#FFFFFF",
            "liquid": {"pos": [0, 0.5, 0], "size": [1, 1, 1], "cells": 24, "fill": [[-0.25, 0.4, 0, 0.5, 0.8, 1]]},
            "smoke": {"pos": [5, 1, 0], "size": [1, 2, 1], "cells": 24, "sources": [{"pos": [5, 0.3, 0], "radius": 0.15}]},
            "objects": [{"mesh": {"type": "sphere", "radius": 0.18}, "pos": [0.2, 0.7, 0], "physics": {"density": 500}}]});
        let mut r = Reader::bare();
        let p = r.props("scene3d", "s", &v);
        let s = parse(&mut r, "s", &p);
        assert!(r.issues.is_empty(), "{:?}", r.issues);
        let f = s.physics.as_ref().unwrap();
        let m = &f.soft(&p, 480.0)[0];
        // 0.4 m3 of water, and half a ball that pushes the level up.
        let top = m.iter().flat_map(|t| t.p).filter(|q| q[0].abs() < 0.3 && q[2] > 0.3).map(|q| q[1]).fold(0.0, f32::max);
        assert!((top - 0.41).abs() < 0.06, "{top}");
        assert!((mesh::solid(m).0 - 0.41).abs() < 0.05, "{}", mesh::solid(m).0);
        let ball = f.at(&p, 480.0)[0].0;
        assert!((ball[1] - top).abs() < 0.07, "{ball:?} {top}");
        // Smoke went up, and another run gives the same.
        let fog = f.fog(&p, 60.0).unwrap();
        let high = fog.v.iter().enumerate().filter(|v| v.1[0] > 0.05).map(|(i, _)| fog.lo[1] + (i / fog.n[0] % fog.n[1]) as f32 * fog.s).fold(0.0, f32::max);
        assert!(high > 0.9, "{high}");
        *f.run.lock().unwrap() = Run::default();
        assert!(f.fog(&p, 60.0).unwrap().v == fog.v);
    }
    /// The same scene asked for one frame only.
    fn scene_again(s: &Scene, t: f64) -> mesh::Mesh {
        let p = s.physics.as_ref().unwrap();
        *p.run.lock().unwrap() = Run::default();
        p.soft(&Reader::bare().props("scene3d", "", &json!({})), t).concat()
    }
}
