//! Characters: a built-in figure or a rigged .glb, moved by a walk, motion capture, keys, reaching hands and speech.
use crate::anim::Track;
use crate::film::{Props, Reader, read_limited};
use crate::mesh::{self, Glb, M4, Mesh, Tri, V3, add, cross, dot, len, lerp, local, mul, placed, sub, times, to_parent, unit};
use crate::nature::{Hair, Skull};
use crate::trace::rows;
use serde_json::Value;
use std::f32::consts::{PI, TAU};

type Turn = [V3; 3];
const NONE: Turn = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
/// A turn (and scale) and a place.
type Aff = (Turn, V3);

fn dot3(a: &Turn, b: &Turn) -> Turn { std::array::from_fn(|r| std::array::from_fn(|c| (0..3).map(|k| a[r][k] * b[k][c]).sum())) }
fn back(a: &Turn) -> Turn { std::array::from_fn(|r| std::array::from_fn(|c| a[c][r])) }
fn go(a: &Aff, p: V3) -> V3 { add(rows(&a.0, p), a.1) }
fn chain(a: &Aff, b: &Aff) -> Aff { (dot3(&a.0, &b.0), go(a, b.1)) }
fn aff(m: &M4) -> Aff { (std::array::from_fn(|r| std::array::from_fn(|c| m[c][r])), [m[3][0], m[3][1], m[3][2]]) }

fn about(axis: V3, angle: f32) -> Turn {
    let ([x, y, z], (s, c)) = (unit(axis), angle.sin_cos());
    let k = 1.0 - c;
    [[c + x * x * k, x * y * k - z * s, x * z * k + y * s], [y * x * k + z * s, c + y * y * k, y * z * k - x * s], [z * x * k - y * s, z * y * k + x * s, c + z * z * k]]
}
/// The shortest turn from one direction to another.
fn aim(from: V3, to: V3) -> Turn {
    let (a, b) = (unit(from), unit(to));
    let axis = cross(a, b);
    if len(axis) < 1e-6 { return if dot(a, b) > 0.0 { NONE } else { about(if a[0].abs() < 0.9 { cross(a, [1.0, 0.0, 0.0]) } else { cross(a, [0.0, 1.0, 0.0]) }, PI) } }
    about(axis, len(axis).atan2(dot(a, b)))
}

/// The bones that every skeleton is matched to, parents first.
pub const BONES: [&str; 21] = ["Hips", "Spine", "Chest", "Neck", "Head", "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand", "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToe",
    "RightShoulder", "RightArm", "RightForeArm", "RightHand", "RightUpLeg", "RightLeg", "RightFoot", "RightToe"];
const HIPS: usize = 0;
const HEAD: usize = 4;
/// Upper arm, forearm and hand; thigh, shin and foot; first left, then right.
const ARMS: [[usize; 3]; 2] = [[6, 7, 8], [14, 15, 16]];
const LEGS: [[usize; 3]; 2] = [[9, 10, 11], [17, 18, 19]];

/// The bone that a joint name of some program stands for.
fn bone(name: &str) -> Option<usize> {
    let n: String = name.rsplit(':').next().unwrap_or(name).chars().filter(char::is_ascii_alphanumeric).collect::<String>().to_ascii_lowercase();
    let n = n.trim_start_matches("mixamorig").trim_start_matches("bip01").trim_start_matches("jbipc").trim_start_matches("jbip").trim_start_matches("def").to_string();
    let (side, rest) = if let Some(r) = n.strip_prefix("left") { (5, r.to_string()) } else if let Some(r) = n.strip_prefix("right") { (13, r.to_string()) }
        else if let Some(r) = n.strip_suffix("left") { (5, r.to_string()) } else if let Some(r) = n.strip_suffix("right") { (13, r.to_string()) }
        else if let Some(r) = n.strip_suffix('l').filter(|r| part(r).is_some()) { (5, r.to_string()) } else if let Some(r) = n.strip_suffix('r').filter(|r| part(r).is_some()) { (13, r.to_string()) }
        else if let Some(r) = n.strip_prefix('l').filter(|r| part(r).is_some()) { (5, r.to_string()) } else if let Some(r) = n.strip_prefix('r').filter(|r| part(r).is_some()) { (13, r.to_string()) }
        else { (0, n) };
    fn part(s: &str) -> Option<usize> {
        Some(match s { "shoulder" | "collar" | "clavicle" => 0, "arm" | "upperarm" | "uparm" | "shldr" => 1, "forearm" | "lowerarm" | "elbow" | "lowarm" => 2, "hand" | "wrist" => 3,
            "upleg" | "thigh" | "upperleg" | "hip" => 4, "leg" | "shin" | "calf" | "lowerleg" | "knee" | "lowleg" => 5, "foot" | "ankle" => 6, "toe" | "toebase" | "toes" | "ball" => 7, _ => return None })
    }
    if side > 0 { return Some(side + part(&rest)?) }
    Some(match rest.as_str() { "hips" | "pelvis" | "hip" => 0, "spine" | "spine01" | "abdomen" | "torso" => 1, "chest" | "spine1" | "spine2" | "spine3" | "spine02" | "spine03" | "upperchest" => 2, "neck" | "neck1" | "neck01" => 3, "head" => 4, _ => return None })
}

/// A skeleton at rest.
pub struct Rig { names: Vec<String>, up: Vec<Option<usize>>, rest: Vec<Aff>, bones: [Option<usize>; 21], /** From +z to the way it faces at rest. */ front: Turn }

/// Where the joints are now, and how far each has turned since rest.
#[derive(Clone)]
struct Pose { at: Vec<Aff>, spin: Vec<Turn> }

impl Rig {
    /// `skip` tells which entries are no joints.
    fn new(names: Vec<String>, mut up: Vec<Option<usize>>, rest: Vec<Aff>, skip: &dyn Fn(usize) -> bool) -> Rig {
        let mut bones = [None; 21];
        // The deepest spine joint is the chest, whatever the name says first.
        for (i, n) in names.iter().enumerate().filter(|n| !skip(n.0)) { if let Some(b) = bone(n) && (bones[b].is_none() || b == 2) { bones[b] = Some(i) } }
        // Feet and hands that hung loose for the animator's tools follow their limb.
        for [a, b, c] in ARMS.into_iter().chain(LEGS) { for (b, a) in [(b, a), (c, b)] {
            let (Some(i), Some(j)) = (bones[b], bones[a]) else { continue };
            let under = |mut i: usize, j: usize| loop { if i == j { break true } match up[i] { Some(u) => i = u, None => break false } };
            if !under(i, j) && !under(j, i) { up[i] = Some(j) }
        } }
        // The left thigh is on the left of whoever looks ahead.
        let front = match (bones[LEGS[0][0]], bones[LEGS[1][0]]) {
            (Some(l), Some(r)) => { let d = sub(rest[l].1, rest[r].1); if d[0].hypot(d[2]) > 1e-6 { about([0.0, 1.0, 0.0], (-d[2]).atan2(d[0])) } else { NONE } }
            _ => NONE,
        };
        Rig { names, up, rest, bones, front }
    }
    fn still(&self) -> Pose { Pose { at: self.rest.clone(), spin: vec![NONE; self.rest.len()] } }
    fn under(&self, j: usize, mut i: usize) -> bool { loop { if i == j { return true } match self.up[i] { Some(u) => i = u, None => return false } } }
    /// Turns a joint with everything that hangs on it.
    fn turn(&self, p: &mut Pose, j: usize, by: &Turn) {
        let c = p.at[j].1;
        let x = (*by, sub(c, rows(by, c)));
        for i in 0..self.up.len() { if self.under(j, i) { p.at[i] = chain(&x, &p.at[i]); p.spin[i] = dot3(by, &p.spin[i]) } }
    }
    fn shift(p: &mut Pose, by: V3) { for a in &mut p.at { a.1 = add(a.1, by) } }
    /// Bends an arm or leg so that its end reaches `to`; `pole` is where the elbow or knee points.
    fn reach(&self, p: &mut Pose, [a, b, c]: [usize; 3], to: V3, pole: V3) {
        let (Some(a), Some(b), Some(c)) = (self.bones[a], self.bones[b], self.bones[c]) else { return };
        let (pa, pb, pc) = (p.at[a].1, p.at[b].1, p.at[c].1);
        let (l1, l2) = (len(sub(pb, pa)), len(sub(pc, pb)));
        let way = sub(to, pa);
        let d = len(way).clamp((l1 - l2).abs() + 1e-4, (l1 + l2) * 0.9995);
        let way = unit(way);
        let along = (l1 * l1 - l2 * l2 + d * d) / (2.0 * d);
        let side = unit(sub(pole, mul(way, dot(pole, way))));
        let knee = add(pa, add(mul(way, along), mul(side, (l1 * l1 - along * along).max(0.0).sqrt())));
        self.turn(p, a, &aim(sub(pb, pa), sub(knee, pa)));
        let (pb, pc) = (p.at[b].1, p.at[c].1);
        self.turn(p, b, &aim(sub(pc, pb), sub(add(pa, mul(way, d)), pb)));
    }
    fn legs(&self) -> f32 {
        let [a, b, c] = LEGS[0].map(|b| self.bones[b].map(|j| self.rest[j].1));
        match (a, b, c) { (Some(a), Some(b), Some(c)) => len(sub(b, a)) + len(sub(c, b)), _ => 0.0 }
    }
    /// Takes over the turns of another skeleton, bone by bone, whatever its size and resting pose.
    fn follow(&self, other: &Rig, theirs: &Pose) -> Pose {
        let mut p = self.still();
        let size = if other.legs() > 0.0 { self.legs() / other.legs() } else { 1.0 };
        // Both may face another way at rest.
        let yaw = dot3(&self.front, &back(&other.front));
        if let (Some(_), Some(b)) = (self.bones[HIPS], other.bones[HIPS]) {
            let (from, to) = (other.rest[b].1, theirs.at[b].1);
            // Heights count from the ground, places from where the motion began.
            let ground = |r: &Rig| LEGS.iter().filter_map(|l| r.bones[l[2]].map(|j| r.rest[j].1[1])).fold(f32::MAX, f32::min);
            let lift = if ground(self) < f32::MAX && ground(other) < f32::MAX { (to[1] - from[1]) * size } else { 0.0 };
            Rig::shift(&mut p, rows(&yaw, [(to[0] - from[0]) * size, lift, (to[2] - from[2]) * size]));
        }
        let mut lean = [NONE; 21];
        for b in 0..21 {
            let (Some(j), Some(k)) = (self.bones[b], other.bones[b]) else { continue };
            // Without a known joint at the end, the middle of whatever hangs on it will do.
            let end = |r: &Rig, i: usize| {
                let next: Vec<V3> = r.bones.get(b + 1).copied().flatten().map_or_else(|| (0..r.up.len()).filter(|c| r.up[*c] == Some(i)).map(|c| r.rest[c].1).collect(), |c| vec![r.rest[c].1]);
                let mid = mul(next.iter().fold([0.0; 3], |s, p| add(s, *p)), 1.0 / next.len().max(1) as f32);
                Some(sub(mid, r.rest[i].1)).filter(|d| !next.is_empty() && len(*d) > 1e-6)
            };
            // Limbs that rest in another direction, such as arms straight out, are lined up first.
            lean[b] = match b % 8 {
                1 | 2 | 6 | 7 if b >= 6 => match (end(self, j), end(other, k)) { (Some(a), Some(c)) => aim(a, rows(&yaw, c)), _ => NONE },
                0 if b >= 8 => lean[b - 1],
                _ => NONE,
            };
            let want = dot3(&dot3(&dot3(&yaw, &theirs.spin[k]), &back(&yaw)), &lean[b]);
            let by = dot3(&want, &back(&p.spin[j]));
            self.turn(&mut p, j, &by);
        }
        p
    }
}

/// Joints of the built-in figure for a height of 1, arms halfway down, facing +z.
fn figure() -> Rig {
    let s = std::f32::consts::FRAC_1_SQRT_2;
    let mut at: Vec<V3> = vec![[0.0, 0.53, 0.0], [0.0, 0.6, -0.004], [0.0, 0.69, -0.008], [0.0, 0.825, -0.008], [0.0, 0.875, 0.0]];
    let mut up = vec![None, Some(0), Some(1), Some(2), Some(3)];
    for x in [1.0, -1.0] {
        let a = [0.098 * x, 0.795, -0.005];
        let e = add(a, mul([s * x, -s, 0.0], 0.165));
        let w = add(e, mul([s * x, -s, 0.0], 0.145));
        let n = at.len();
        at.extend([[0.03 * x, 0.79, 0.0], a, e, w, [0.052 * x, 0.505, 0.0], [0.055 * x, 0.285, 0.004], [0.057 * x, 0.045, -0.008], [0.06 * x, 0.016, 0.065]]);
        up.extend([Some(2), Some(n), Some(n + 1), Some(n + 2), Some(0), Some(n + 4), Some(n + 5), Some(n + 6)]);
    }
    Rig::new(BONES.map(String::from).to_vec(), up, at.into_iter().map(|p| (NONE, p)).collect(), &|_| false)
}

/// Round shapes that melt together: two ends with their own sizes, the bone they follow, or a ball with three half sizes.
enum Lump { Cone(V3, V3, f32, f32, usize), Egg(V3, V3, usize) }

impl Lump {
    fn far(&self, p: V3) -> f32 {
        match self {
            Lump::Cone(a, b, r, s, _) => { let (d, q) = (sub(*b, *a), sub(p, *a)); let t = (dot(q, d) / dot(d, d).max(1e-12)).clamp(0.0, 1.0); len(sub(q, mul(d, t))) - (r + (s - r) * t) }
            Lump::Egg(c, r, _) => { let q = sub(p, *c); let a = len(std::array::from_fn(|k| q[k] / r[k])); let b = len(std::array::from_fn(|k| q[k] / (r[k] * r[k]))); if b < 1e-9 { -r[0].min(r[1]).min(r[2]) } else { a * (a - 1.0) / b } }
        }
    }
    fn bone(&self) -> usize { match self { Lump::Cone(.., b) | Lump::Egg(.., b) => *b } }
}

fn melt(l: &[Lump], k: f32, p: V3) -> f32 {
    l.iter().fold(f32::MAX, |a, l| { let b = l.far(p); if a == f32::MAX { return b } let h = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0); b + (a - b) * h - k * h * (1.0 - h) })
}

/// Points with the bones that carry them.
struct Skin { p: Vec<V3>, tris: Vec<[u32; 3]>, w: Vec<[(usize, f32); 4]> }

fn skin(l: &[Lump], k: f32, s: f32, floor: bool) -> Skin {
    let mut lo = [f32::MAX; 3];
    let mut hi = [f32::MIN; 3];
    for l in l { for (p, r) in match l { Lump::Cone(a, b, r, s, _) => [(*a, [*r; 3]), (*b, [*s; 3])], Lump::Egg(c, r, _) => [(*c, *r); 2] } { for i in 0..3 { lo[i] = lo[i].min(p[i] - r[i]); hi[i] = hi[i].max(p[i] + r[i]) } } }
    let (lo, hi) = (lo.map(|v| v - 3.0 * s), hi.map(|v| v + 3.0 * s));
    let n: [usize; 3] = std::array::from_fn(|i| ((hi[i] - lo[i]) / s) as usize + 2);
    let at = |p: V3| { let d = melt(l, k, p); if floor { d.max(0.002 - p[1]) } else { d } };
    let d: Vec<f32> = (0..n[0] * n[1] * n[2]).map(|i| at(add(lo, [(i % n[0]) as f32 * s, (i / n[0] % n[1]) as f32 * s, (i / n[0] / n[1]) as f32 * s]))).collect();
    let m = mesh::nets(&d, n, lo, s, &|home| {
        let mut p = home;
        for _ in 0..3 {
            let g: V3 = std::array::from_fn(|a| { let mut q = p; q[a] += s * 0.05; at(q) - at(p) }).map(|v: f32| v / (s * 0.05));
            p = sub(p, mul(g, at(p) / dot(g, g).max(0.25)));
        }
        if len(sub(p, home)) < s { p } else { home }
    });
    let mut out = Skin { p: vec![], tris: vec![], w: vec![] };
    let mut seen = std::collections::HashMap::new();
    for t in &m {
        out.tris.push(t.p.map(|p| *seen.entry(p.map(f32::to_bits)).or_insert_with(|| { out.p.push(p); out.p.len() as u32 - 1 })));
    }
    out.w = out.p.iter().map(|p| {
        let mut near = [f32::MAX; 21];
        for l in l { let b = l.bone(); near[b] = near[b].min(l.far(*p)) }
        let least = near.iter().copied().fold(f32::MAX, f32::min);
        let mut w: Vec<(usize, f32)> = near.iter().enumerate().filter(|n| *n.1 < f32::MAX).map(|(b, d)| (b, (-(d - least) / 0.011).exp())).collect();
        w.sort_by(|a, b| b.1.total_cmp(&a.1));
        w.resize(4, (0, 0.0));
        let sum: f32 = w.iter().map(|w| w.1).sum();
        std::array::from_fn(|i| (w[i].0, w[i].1 / sum))
    }).collect();
    out
}

impl Skin {
    /// The mesh with `size` for a height of 1, carried by the bones.
    fn mesh(&self, rig: &Rig, pose: &Pose, size: f32) -> Mesh {
        // From a resting point to where its bone takes it.
        let way: Vec<Aff> = pose.spin.iter().zip(&rig.rest).zip(&pose.at).map(|((s, r), a)| (s.map(|r| mul(r, size)), sub(a.1, rows(s, r.1)))).collect();
        let p: Vec<V3> = self.p.iter().zip(&self.w).map(|(p, w)| w.iter().fold([0.0; 3], |s, (b, w)| if *w > 0.0 { add(s, mul(go(&way[*b], *p), *w)) } else { s })).collect();
        let mut n = vec![[0.0; 3]; p.len()];
        for t in &self.tris { let q = t.map(|i| p[i as usize]); let f = cross(sub(q[1], q[0]), sub(q[2], q[0])); for i in t { n[*i as usize] = add(n[*i as usize], f) } }
        self.tris.iter().map(|t| Tri { p: t.map(|i| p[i as usize]), n: t.map(|i| unit(n[i as usize])), uv: t.map(|i| { let q = self.p[i as usize]; [q[0], q[1]] }) }).collect()
    }
}

/// A rigged .glb: its points, what carries them, its clips and its face shapes.
struct Model { p: Vec<V3>, n: Vec<V3>, uv: Vec<[f32; 2]>, w: Vec<[(usize, f32); 4]>, tris: Vec<[u32; 3]>, /** Joint and the way into it, for the numbers in `w`. */ carry: Vec<(usize, Aff)>, nodes: Vec<(V3, [f32; 4], V3)>, up: Vec<Option<usize>>, clips: Vec<Clip>, shapes: Vec<(String, Vec<(u32, V3)>)> }
struct Clip { name: String, long: f32, lines: Vec<(usize, u8, Vec<f32>, Vec<Vec<f32>>, bool)> }

impl Model {
    fn open(b: &[u8]) -> Option<(Rig, Model)> {
        let f = Glb::open(b)?;
        let none = vec![];
        let list = |v: &Value| v.as_array().cloned().unwrap_or_default();
        let raw = f.doc["nodes"].as_array().unwrap_or(&none);
        if raw.is_empty() || raw.len() > 20_000 { return None }
        // Parents before children.
        let mut order: Vec<(usize, Option<usize>)> = vec![];
        let mut child = vec![false; raw.len()];
        for n in raw { for c in list(&n["children"]) { *child.get_mut(c.as_u64()? as usize)? = true } }
        let mut todo: Vec<(usize, Option<usize>)> = (0..raw.len()).rev().filter(|i| !child[*i]).map(|i| (i, None)).collect();
        while let Some((i, up)) = todo.pop() {
            if order.len() > raw.len() { return None }
            let me = order.len();
            order.push((i, up));
            for c in list(&raw[i]["children"]).iter().rev() { todo.push((c.as_u64()? as usize, Some(me))) }
        }
        let mut new = vec![0; raw.len()];
        for (k, (i, _)) in order.iter().enumerate() { new[*i] = k }
        let mut rest: Vec<M4> = vec![];
        for (i, up) in &order { let m = to_parent(&raw[*i]); rest.push(up.map_or(m, |u| times(&rest[u], &m))) }
        let names = order.iter().map(|(i, _)| raw[*i]["name"].as_str().unwrap_or("").to_string()).collect();
        let mut m = Model { p: vec![], n: vec![], uv: vec![], w: vec![], tris: vec![], carry: vec![], nodes: order.iter().map(|(i, _)| local(&raw[*i])).collect(), up: order.iter().map(|o| o.1).collect(), clips: vec![], shapes: vec![] };
        for (k, (i, _)) in order.iter().enumerate() {
            let n = &raw[*i];
            let Some(mesh) = n["mesh"].as_u64() else { continue };
            let base = m.carry.len();
            let joints = &f.doc["skins"][n["skin"].as_u64().map_or(usize::MAX, |s| s as usize)];
            let mut plain = true;
            let bind = f.read(&joints["inverseBindMatrices"], 16);
            for (j, ix) in list(&joints["joints"]).iter().enumerate() {
                let into = bind.as_ref().and_then(|v| v.get(j)).map_or((NONE, [0.0; 3]), |v| aff(&std::array::from_fn(|c| std::array::from_fn(|r| v[c * 4 + r]))));
                m.carry.push((*new.get(ix.as_u64()? as usize)?, into));
                plain = false;
            }
            if plain { m.carry.push((k, (NONE, [0.0; 3]))) }
            let faces = list(&f.doc["meshes"][mesh as usize]["extras"]["targetNames"]);
            for prim in list(&f.doc["meshes"][mesh as usize]["primitives"]) {
                if prim["mode"].as_u64().unwrap_or(4) != 4 || !prim["extensions"].is_null() { return None }
                let a = &prim["attributes"];
                let p = f.read(&a["POSITION"], 3)?;
                let (at, count) = (m.p.len(), p.len());
                let three = |v: &Vec<f32>| [v[0], v[1], v[2]];
                m.p.extend(p.iter().map(three));
                m.n.extend(f.read(&a["NORMAL"], 3).filter(|n| n.len() == count).map_or(vec![[0.0; 3]; count], |n| n.iter().map(three).collect()));
                m.uv.extend(f.read(&a["TEXCOORD_0"], 2).filter(|n| n.len() == count).map_or(vec![[0.0; 2]; count], |n| n.iter().map(|v| [v[0], v[1]]).collect()));
                let (j, w) = (f.read(&a["JOINTS_0"], 4), f.read(&a["WEIGHTS_0"], 4));
                m.w.extend((0..count).map(|i| match (&j, &w) {
                    (Some(j), Some(w)) if !plain && i < j.len() && i < w.len() => {
                        let sum: f32 = w[i].iter().sum::<f32>().max(1e-9);
                        std::array::from_fn(|k| ((base + j[i][k] as usize).min(m.carry.len() - 1), w[i][k] / sum))
                    }
                    _ => [(base, 1.0), (base, 0.0), (base, 0.0), (base, 0.0)],
                }));
                let ix = f.corners(&prim, count)?;
                if ix.iter().any(|i| *i >= count) || m.tris.len() + ix.len() / 3 > mesh::MAX_TRIS / 5 { return None }
                m.tris.extend(ix.chunks_exact(3).map(|c| [c[0], c[1], c[2]].map(|i| (at + i) as u32)));
                for (k, t) in list(&prim["targets"]).iter().enumerate() {
                    let moves = f.read(&t["POSITION"], 3)?;
                    m.shapes.push((faces.get(k).and_then(Value::as_str).unwrap_or("").to_ascii_lowercase(), moves.iter().enumerate().filter(|(i, v)| *i < count && v.iter().any(|v| *v != 0.0)).map(|(i, v)| ((at + i) as u32, three(v))).collect()));
                }
            }
        }
        for (i, c) in list(&f.doc["animations"]).iter().enumerate() {
            let mut clip = Clip { name: c["name"].as_str().map_or_else(|| format!("clip {i}"), String::from), long: 0.0, lines: vec![] };
            for l in list(&c["channels"]) {
                let (Some(node), Some(s)) = (l["target"]["node"].as_u64().and_then(|n| new.get(n as usize)), l["sampler"].as_u64()) else { continue };
                let kind = match l["target"]["path"].as_str() { Some("translation") => 0, Some("rotation") => 1, Some("scale") => 2, _ => continue };
                let s = &c["samplers"][s as usize];
                let times: Vec<f32> = f.read(&s["input"], 1)?.iter().map(|v| v[0]).collect();
                let mut v = f.read(&s["output"], if kind == 1 { 4 } else { 3 })?;
                // Of a cubic key only the middle value is used; clips have enough keys for that.
                if s["interpolation"] == "CUBICSPLINE" { v = v.chunks_exact(3).map(|c| c[1].clone()).collect() }
                if times.is_empty() || v.len() < times.len() { return None }
                clip.long = clip.long.max(times[times.len() - 1]);
                clip.lines.push((*node, kind, times, v, s["interpolation"] == "STEP"));
            }
            m.clips.push(clip);
        }
        let finite = rest.iter().all(|m| m.as_flattened().iter().all(|v| v.is_finite())) && m.p.iter().all(|p| p.iter().all(|v| v.is_finite()));
        (finite && !m.tris.is_empty()).then(|| (Rig::new(names, m.up.clone(), rest.iter().map(aff).collect(), &|i| raw[order[i].0]["mesh"].is_u64()), m))
    }

    fn play(&self, rig: &Rig, c: &Clip, t: f32) -> Pose {
        let mut now = self.nodes.clone();
        for (node, kind, times, v, step) in &c.lines {
            let i = times.partition_point(|k| *k <= t);
            let (a, b) = (i.saturating_sub(1), i.min(times.len() - 1));
            let u = if *step || a == b { 0.0 } else { ((t - times[a]) / (times[b] - times[a]).max(1e-6)).clamp(0.0, 1.0) };
            let near = if *kind == 1 && (0..4).map(|k| v[a][k] * v[b][k]).sum::<f32>() < 0.0 { -1.0 } else { 1.0 };
            let mixed: Vec<f32> = v[a].iter().zip(&v[b]).map(|(a, b)| a + (b * near - a) * u).collect();
            match kind {
                0 => now[*node].0 = [mixed[0], mixed[1], mixed[2]],
                1 => { let l = mixed.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-9); now[*node].1 = std::array::from_fn(|k| mixed[k] / l) }
                _ => now[*node].2 = [mixed[0], mixed[1], mixed[2]],
            }
        }
        let mut at: Vec<Aff> = vec![];
        for (n, up) in now.iter().zip(&self.up) { let m = aff(&placed(n.0, n.1, n.2)); at.push(up.map_or(m, |u| chain(&at[u], &m))) }
        let spin = at.iter().zip(&rig.rest).map(|(a, r)| { let (a, r) = (even(&a.0), even(&r.0)); dot3(&a, &back(&r)) }).collect();
        Pose { at, spin }
    }

    fn mesh(&self, pose: &Pose, face: &dyn Fn(&str) -> f32) -> Mesh {
        let mut p = self.p.clone();
        for (name, moves) in &self.shapes { let k = face(name); if k != 0.0 { for (i, d) in moves { p[*i as usize] = add(p[*i as usize], mul(*d, k)) } } }
        let way: Vec<Aff> = self.carry.iter().map(|(j, into)| chain(&pose.at[*j], into)).collect();
        let carried = |i: usize, f: &dyn Fn(&Aff) -> V3| self.w[i].iter().fold([0.0; 3], |s, (b, w)| if *w > 0.0 { add(s, mul(f(&way[*b]), *w)) } else { s });
        let q: Vec<V3> = (0..p.len()).map(|i| carried(i, &|a| go(a, p[i]))).collect();
        self.tris.iter().map(|t| {
            let t = t.map(|i| i as usize);
            let c = t.map(|i| q[i]);
            let own = unit(cross(sub(c[1], c[0]), sub(c[2], c[0])));
            // shortcut: normals follow the turn and scale of the bones, exact only when a bone scales evenly.
            Tri { p: c, n: t.map(|i| if self.n[i] == [0.0; 3] { own } else { unit(carried(i, &|a| rows(&a.0, self.n[i]))) }), uv: t.map(|i| self.uv[i]) }
        }).collect()
    }
}

/// The turn of a matrix without its scale.
fn even(m: &Turn) -> Turn {
    let c = back(m);
    let x = unit(c[0]);
    let y = unit(sub(c[1], mul(x, dot(x, c[1]))));
    back(&[x, y, cross(x, y)])
}

/// Motion capture: a skeleton and its turns for every frame.
pub struct Capture { rig: Rig, order: Vec<Vec<u8>>, step: f32, frames: Vec<Vec<f32>>, /** How far the floor of the recording is from the feet at rest. */ floor: f32 }

impl Capture {
    pub fn parse(s: &str) -> Result<Capture, String> {
        let bad = |w: &str| format!("not a usable .bvh file: {w}");
        let (mut names, mut up, mut off, mut order) = (vec![], vec![], Vec::<V3>::new(), vec![]);
        let mut word = s.split_whitespace();
        let mut open: Vec<Option<usize>> = vec![];
        let mut last: Option<usize> = None;
        let num = |w: &mut std::str::SplitWhitespace| w.next().and_then(|v| v.parse::<f32>().ok()).filter(|v| v.is_finite() && v.abs() < 1e7);
        while let Some(w) = word.next() {
            match w {
                "HIERARCHY" => {}
                "ROOT" | "JOINT" => {
                    names.push(word.next().ok_or_else(|| bad("a joint has no name"))?.to_string());
                    up.push(open.iter().rev().find_map(|o| *o));
                    off.push([0.0; 3]);
                    order.push(vec![]);
                    last = Some(names.len() - 1);
                    if names.len() > 1000 { return Err(bad("more than 1000 joints")) }
                }
                "End" => { word.next(); last = None }
                "{" => open.push(last),
                "}" => { open.pop(); }
                "OFFSET" => { let v = [num(&mut word), num(&mut word), num(&mut word)]; let [Some(x), Some(y), Some(z)] = v else { return Err(bad("an offset is broken")) }; if let Some(j) = last { off[j] = [x, y, z] } }
                "CHANNELS" => {
                    let n = num(&mut word).unwrap_or(0.0) as usize;
                    let list: Option<Vec<u8>> = (0..n.min(6)).map(|_| ["Xposition", "Yposition", "Zposition", "Xrotation", "Yrotation", "Zrotation"].iter().position(|k| Some(*k) == word.clone().next()).and_then(|k| word.next().map(|_| k as u8))).collect();
                    if let (Some(j), Some(l)) = (last, list) { order[j] = l } else { return Err(bad("channels are broken")) }
                }
                "MOTION" => break,
                _ => return Err(bad(&format!("unexpected \"{}\"", w.chars().take(20).collect::<String>()))),
            }
        }
        let wide: usize = order.iter().map(Vec::len).sum();
        let (Some("Frames:"), Some(n)) = (word.next(), num(&mut word)) else { return Err(bad("the number of frames is missing")) };
        let (Some("Frame"), Some("Time:"), Some(step)) = (word.next(), word.next(), num(&mut word)) else { return Err(bad("the frame time is missing")) };
        if wide == 0 || !(1.0..=200_000.0).contains(&n) || step <= 0.0 { return Err(bad("no motion")) }
        let v: Vec<f32> = word.map_while(|w| w.parse::<f32>().ok().filter(|v| v.is_finite())).collect();
        if v.len() < wide { return Err(bad("no motion")) }
        let mut rest: Vec<Aff> = vec![];
        for (o, u) in off.iter().zip(&up) { rest.push((NONE, u.map_or(*o, |u: usize| add(rest[u].1, *o)))) }
        let rig = Rig::new(names, up, rest, &|_| false);
        if rig.bones[HIPS].is_none() || rig.legs() <= 0.0 { return Err(bad("its joints need names like Hips, LeftUpLeg, LeftLeg and LeftFoot")) }
        let mut c = Capture { rig, order, step, frames: v.chunks_exact(wide).take(n as usize).map(<[f32]>::to_vec).collect(), floor: 0.0 };
        // Where the feet are at their lowest, but for a few stray frames.
        let feet: Vec<usize> = LEGS.iter().filter_map(|l| c.rig.bones[l[2]]).collect();
        let part = c.frames.len().div_ceil(2000);
        let mut low: Vec<f32> = (0..c.frames.len()).step_by(part).map(|i| { let p = c.at(i as f32 * step, false); feet.iter().map(|j| p.at[*j].1[1]).fold(f32::MAX, f32::min) }).collect();
        low.sort_by(f32::total_cmp);
        c.floor = feet.iter().map(|j| c.rig.rest[*j].1[1]).fold(f32::MAX, f32::min) - low[low.len() / 50];
        Ok(c)
    }

    fn at(&self, t: f32, repeat: bool) -> Pose {
        let n = self.frames.len();
        let x = (t / self.step).max(0.0);
        let x = if repeat && n > 1 { x % (n as f32 - 1.0) } else { x.min(n as f32 - 1.0) };
        let (a, b, u) = (x as usize, (x as usize + 1).min(n - 1), x.fract());
        let one = |f: &[f32]| {
            let mut i = 0;
            let mut out: Vec<crate::sim::Pose> = vec![];
            for (o, r) in self.order.iter().zip(0..) {
                let (mut turn, mut at) = (NONE, match self.rig.up[r] { Some(u) => sub(self.rig.rest[r].1, self.rig.rest[u].1), None => self.rig.rest[r].1 });
                for c in o {
                    let v = f[i];
                    i += 1;
                    if *c < 3 { if self.rig.up[r].is_none() { at[*c as usize] = v } continue }
                    let mut axis = [0.0; 3];
                    axis[*c as usize - 3] = 1.0;
                    turn = dot3(&turn, &about(axis, v.to_radians()));
                }
                out.push((at, crate::sim::quat(turn)));
            }
            out
        };
        let (a, b) = (one(&self.frames[a]), one(&self.frames[b]));
        let mut at: Vec<Aff> = vec![];
        for (j, (a, b)) in a.iter().zip(&b).enumerate() {
            let (p, q) = crate::sim::mix(*a, *b, u);
            let l = (crate::sim::matrix(q), p);
            at.push(self.rig.up[j].map_or(l, |u| chain(&at[u], &l)));
        }
        // Start where the figure stands, on the floor.
        let home = self.rig.rest[self.rig.bones[HIPS].unwrap_or(0)].1;
        let first = one(&self.frames[0])[0].0;
        let mut p = Pose { spin: at.iter().map(|a| a.0).collect(), at };
        Rig::shift(&mut p, [home[0] - first[0], self.floor, home[2] - first[2]]);
        p
    }
}

enum Look { Figure { size: f32, parts: Vec<(usize, Skin)>, head: Vec<Lump>, grow: f32, eyes: usize, mouth: usize, hair: Option<(usize, Hair)> }, Model(usize, Box<Model>) }

pub struct Body { rig: Rig, puppet: Rig, look: Look, motion: Option<Props>, capture: Option<Capture>, speech: Option<Vec<[f32; 2]>>, joints: Vec<(usize, Track)>, reach: Vec<([usize; 3], Track)> }

/// What the scene knows and a body needs: seconds, the way from the world into the body, and the wind there.
pub struct Now<'a> { pub t: f64, pub fps: f64, pub inside: &'a dyn Fn(V3) -> V3, /** How the body is turned at a frame. */ pub turn: &'a dyn Fn(f64) -> [V3; 3], pub straight: bool, pub down: V3, pub blow: &'a (dyn Fn(V3) -> V3 + Sync) }

impl Body {
    /// `mat` names a material; the last two are for eyes and the inside of the mouth.
    pub fn figure(r: &mut Reader, path: &str, p: &Props, own: usize, dark: [usize; 2], pick: &dyn Fn(&mut Reader, String, &str) -> usize) -> Body {
        let rig = figure();
        let size = p.f("height", 0.0);
        let (b, grow) = (p.f("build", 0.0), p.f("head", 0.0));
        let mat = |r: &mut Reader, n: &str| if p.get(n).is_none() { own } else { pick(r, format!("{path}.{n}"), p.s(n)) };
        let (top, bottom, shoes) = (mat(r, "top"), mat(r, "bottom"), mat(r, "shoes"));
        let at = |i: usize| rig.rest[i].1;
        let base = [0.0, 0.868, 0.0];
        let g = |p: V3| add(base, mul(sub(p, base), grow));
        let e = |v: V3| mul(v, grow);
        let mut head = vec![
            Lump::Egg(g([0.0, 0.94, -0.004]), e([0.05, 0.058, 0.058]), HEAD), Lump::Egg(g([0.0, 0.905, 0.012]), e([0.037, 0.04, 0.043]), HEAD),
            Lump::Cone(g([0.0, 0.932, 0.052]), g([0.0, 0.916, 0.064]), 0.0055 * grow, 0.0085 * grow, HEAD),
        ];
        for x in [1.0, -1.0] { head.push(Lump::Egg(g([0.051 * x, 0.923, -0.004]), e([0.006, 0.016, 0.01]), HEAD)) }
        head.push(Lump::Cone([0.0, 0.8, -0.012], [0.0, 0.88, -0.006], 0.026 * b.sqrt(), 0.025 * b.sqrt(), 3));
        let mut chest = vec![
            Lump::Egg([0.0, 0.7, 0.002], [0.082 * b, 0.095, 0.054 * b], 2), Lump::Egg([0.0, 0.6, 0.0], [0.069 * b, 0.075, 0.048 * b], 1), Lump::Egg([0.0, 0.535, -0.002], [0.079 * b, 0.05, 0.055 * b], 0),
            Lump::Cone([0.0, 0.775, -0.01], [0.0, 0.815, -0.009], 0.045 * b, 0.031 * b.sqrt(), 2),
        ];
        let mut hips = vec![Lump::Egg([0.0, 0.52, -0.002], [0.077 * b, 0.045, 0.054 * b], 0)];
        let (mut hands, mut feet) = (vec![], vec![]);
        for (x, arm, leg) in [(1.0, ARMS[0], LEGS[0]), (-1.0, ARMS[1], LEGS[1])] {
            let (s, f, h) = (at(arm[0]), at(arm[1]), at(arm[2]));
            chest.extend([Lump::Cone([0.045 * x, 0.785, -0.006], s, 0.034 * b, 0.027 * b, arm[0] - 1), Lump::Cone(s, f, 0.0285 * b, 0.0235 * b, arm[0]), Lump::Cone(f, lerp(f, h, 0.93), 0.0235 * b, 0.018 * b.sqrt(), arm[1])]);
            let d = unit(sub(h, f));
            let flat = cross(d, [0.0, 0.0, 1.0]);
            // The palm faces the body, the thumb points ahead.
            let on = |along: f32, ahead: f32, in_: f32| add(h, add(mul(d, along), add([0.0, 0.0, ahead], mul(flat, in_ * x))));
            let mut hand = vec![Lump::Cone(on(-0.02, 0.0, 0.0), on(0.012, 0.0, 0.0), 0.0135, 0.0125, arm[2]), Lump::Cone(on(0.012, 0.008, 0.0), on(0.043, 0.0125, 0.0), 0.011, 0.0092, arm[2]), Lump::Cone(on(0.012, -0.007, 0.0), on(0.041, -0.011, 0.0), 0.011, 0.0088, arm[2])];
            for (k, long) in [0.046, 0.051, 0.047, 0.037].into_iter().enumerate() {
                let z = 0.0165 - 0.0108 * k as f32;
                let (a, m, t) = (on(0.044 - 0.003 * (k as f32 - 1.0).abs(), z, 0.0), on(0.044 + long * 0.52, z * 1.05, -0.003), on(0.043 + long * 0.95, z * 1.02, -0.011));
                hand.extend([Lump::Cone(a, m, 0.0062, 0.0056, arm[2]), Lump::Cone(m, t, 0.0056, 0.0046, arm[2])]);
            }
            hand.extend([Lump::Cone(on(0.008, 0.011, -0.002), on(0.03, 0.029, -0.006), 0.0085, 0.0068, arm[2]), Lump::Cone(on(0.03, 0.029, -0.006), on(0.051, 0.033, -0.01), 0.0066, 0.0052, arm[2])]);
            hands.push(hand);
            let (t, k, a, o) = (at(leg[0]), at(leg[1]), at(leg[2]), at(leg[2] + 1));
            hips.extend([Lump::Cone(add(t, [0.0, -0.005, 0.0]), k, 0.0475 * b, 0.0315 * b, leg[0]), Lump::Cone(k, [a[0], 0.075, a[2]], 0.0315 * b, 0.0235 * b, leg[1]), Lump::Egg(add(k, [0.0, -0.075, -0.012]), [0.026 * b, 0.06, 0.026 * b], leg[1])]);
            feet.push(vec![Lump::Cone(add(a, [0.0, 0.025, 0.0]), add(a, [0.0, -0.02, -0.004]), 0.0225, 0.026, leg[2]), Lump::Cone(add(a, [0.0, -0.022, 0.0]), add(o, [0.0, 0.003, -0.01]), 0.025, 0.0245, leg[2]), Lump::Cone(add(o, [0.0, 0.003, -0.01]), add(o, [0.0, -0.001, 0.028]), 0.0245, 0.0185, leg[2] + 1)]);
        }
        let mut parts = vec![(own, skin(&head, 0.014 * grow, 0.0045 * grow.max(0.6), false)), (top, skin(&chest, 0.017, 0.0075, false)), (bottom, skin(&hips, 0.02, 0.0085, false))];
        for h in &hands { parts.push((own, skin(h, 0.004, 0.0028, false))) }
        for f in &feet { parts.push((shoes, skin(f, 0.012, 0.005, true))) }
        let hair = p.any("hair").map(|v| {
            let at = format!("{path}.hair");
            let q = r.props("hair", &at, v);
            let m = if q.get("material").is_none() { own } else { pick(r, format!("{at}.material"), q.s("material")) };
            let rest = parts[0].1.mesh(&rig, &rig.still(), 1.0);
            let mut h = Hair::new(&q, &rest, |p, _| {
                let q = mul(sub(p, g([0.0, 0.935, -0.004])), 1.0 / (0.056 * grow));
                // A hairline that is high in front and low behind.
                if q[1] < if q[2] > 0.0 { 0.1 + 0.62 * q[2] } else { 0.1 + 0.95 * q[2] } || p[1] < 0.87 { return 0.0 }
                // The fringe ends above the eyes.
                if q[2] > 0.0 { 1.0 - 0.72 * (q[2] * 1.6).min(1.0) } else { 1.0 }
            });
            h.shrink(1.0 / size);
            (m, h)
        });
        Body { rig, puppet: figure(), look: Look::Figure { size, parts, head, grow, eyes: dark[0], mouth: dark[1], hair }, motion: None, capture: None, speech: None, joints: vec![], reach: vec![] }
    }

    pub fn model(r: &mut Reader, path: &str, file: &str, mat: usize) -> Option<Body> {
        let f = r.file(path, file);
        match read_limited(&f).map(|b| Model::open(&b)) {
            Ok(Some((rig, m))) => Some(Body { rig, puppet: figure(), look: Look::Model(mat, Box::new(m)), motion: None, capture: None, speech: None, joints: vec![], reach: vec![] }),
            Ok(None) => { r.bad(path, "not a usable .glb file (uncompressed, with its data inside)"); None }
            Err(e) => { r.bad(path, e); None }
        }
    }

    pub fn set_motion(&mut self, r: &mut Reader, path: &str, v: &Value) {
        let p = r.props("motion", path, v);
        let at = |n: &str| format!("{path}.{n}");
        if p.get("bvh").is_some() {
            let f = r.file(&at("bvh"), p.s("bvh"));
            match read_limited(&f).and_then(|b| Capture::parse(&String::from_utf8_lossy(&b))) { Ok(c) => self.capture = Some(c), Err(e) => r.bad(&at("bvh"), e) }
        }
        if p.get("clip").is_some() {
            let names: Vec<&str> = match &self.look { Look::Model(_, m) => m.clips.iter().map(|c| c.name.as_str()).collect(), _ => vec![] };
            if !names.contains(&p.s("clip")) { r.bad(&at("clip"), if names.is_empty() { "this mesh has no clips".to_string() } else { format!("unknown clip; this file has {}", names.join(", ")) }) }
        }
        if self.rig.legs() <= 0.0 && (v.get("type").is_some_and(|t| t != "still") || p.get("bvh").is_some() || p.get("reach").is_some()) {
            let known: Vec<&str> = self.rig.names.iter().map(String::as_str).filter(|n| !n.is_empty()).take(12).collect();
            r.bad(path, format!("the joints of this model are not recognized ({}); only its clips and joints by name can be used", known.join(", ")));
        }
        if p.get("speech").is_some() {
            let f = r.file(&at("speech"), p.s("speech"));
            if f.is_file() { match crate::audio::mouth(&f) { Ok(m) => self.speech = Some(m), Err(e) => r.bad(&at("speech"), e) } }
        }
        for (k, v) in p.any("joints").and_then(Value::as_object).into_iter().flatten() {
            let j = self.rig.names.iter().position(|n| n == k).or_else(|| BONES.iter().position(|b| b == k).and_then(|b| self.rig.bones[b]));
            let path = format!("{path}.joints.{k}");
            let t = r.triple(&path, v);
            match j { Some(j) => self.joints.push((j, t)), None => r.bad(&path, format!("unknown joint{} Use {}", crate::film::nearest(k, BONES.into_iter()), BONES.join(", "))) }
        }
        // Parents first, so children turn along.
        self.joints.sort_by_key(|j| j.0);
        for (k, v) in p.any("reach").and_then(Value::as_object).into_iter().flatten() {
            let path = format!("{path}.reach.{k}");
            let t = r.triple(&path, v);
            match ["LeftHand", "RightHand", "LeftFoot", "RightFoot"].iter().position(|n| n == k) { Some(i) => self.reach.push((if i < 2 { ARMS[i] } else { LEGS[i - 2] }, t)), None => r.bad(&path, "use LeftHand, RightHand, LeftFoot or RightFoot") }
        }
        self.motion = Some(p);
    }

    pub fn tris(&self) -> usize { match &self.look { Look::Figure { parts, hair, .. } => parts.iter().map(|p| p.1.tris.len()).sum::<usize>() + hair.as_ref().map_or(0, |h| h.1.tris()), Look::Model(_, m) => m.tris.len() } }
    pub fn is_static(&self) -> bool { self.motion.is_none() }

    /// Strides a second at a speed in heights a second. Steps get longer and faster together, as with people.
    fn stride(run: bool, speed: f32) -> f32 { (if run { 1.25 + 0.1 * speed } else { (0.66 + 0.4 * speed).min(1.5) }) * (speed / 0.3).min(1.0) }

    /// The built-in motions, on the figure's own skeleton for a height of 1, after `turns` strides and moved by `go` heights.
    fn act(&self, kind: &str, t: f32, speed: f32, turns: f32, go: V3) -> Pose {
        let r = &self.puppet;
        let mut p = r.still();
        let (x, y) = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        let side = [1.0, -1.0];
        let ankle = [0, 1].map(|i| r.rest[LEGS[i][2]].1);
        let run = kind == "run";
        let slow = |f: f32, s: f32| (t * f * TAU + s).sin();
        let mut feet = [(0.0f32, 0.0f32, 0.0f32); 2];
        let mut swing = [0.0f32; 2];
        let mut drop = 0.006;
        if kind == "walk" || run {
            let calm = (speed / 0.3).min(1.0);
            // At a stop the feet stay as far apart as in the slowest walk.
            let (duty, long) = (if run { (0.42 - 0.07 * speed).clamp(0.22, 0.36) } else { 0.62 }, speed.max(0.01) / Self::stride(run, speed.max(0.01)));
            for i in 0..2 {
                let u = (turns + 0.5 * i as f32).rem_euclid(1.0);
                let front = 0.42 * long * duty;
                feet[i] = if u < duty {
                    let s = u / duty;
                    // Heel first, then flat, then rolling off over the toes.
                    let pitch = if s < 0.15 { -(0.15 - s) / 0.15 * if run { 0.1 } else { 0.32 } } else { ((s - 0.55) / 0.45).max(0.0).powf(1.5) * 0.9 };
                    (front - long * duty * s, 0.0, pitch)
                } else {
                    let s = (u - duty) / (1.0 - duty);
                    let e = s * s * (3.0 - 2.0 * s);
                    // Leaves and lands at the speed of the ground.
                    let z = front - long * duty * (1.0 - e) - long * (1.0 - duty) * s * (1.0 - s) * (1.0 - 2.0 * s);
                    let lift = (s * PI).sin();
                    (z, lift * if run { 0.05 + 0.035 * speed.min(3.5) } else { 0.045 } * (1.0 + 0.6 * (1.0 - 2.0 * s)), 0.9 * (1.0 - s).powi(2) * if run { 1.0 + 0.5 * s } else { 1.0 } - 0.32 * s.powi(3) * if run { 0.3 } else { 1.0 })
                };
                (feet[i].1, feet[i].2) = (feet[i].1 * calm, feet[i].2 * calm);
                swing[i] = calm * ((u - duty * 0.5) * TAU).cos();
            }
            let bob = calm * (turns * 2.0 * TAU - duty * 0.92 * TAU).cos();
            // A walker is highest over the standing foot, a runner lowest. `bob` is 1 over the standing foot.
            // The hips come down as far as the landing leg needs to touch the ground.
            let (leg, land) = (r.legs() * 0.998, 0.42 * long * duty);
            let need = leg - (leg * leg - land * land).max(0.04).sqrt();
            drop = if run { (need + 0.014).max(0.04) + bob * 0.016 } else { 0.007 + need / 0.9 * (1.0 - bob) / 2.0 };
            let sway = swing[0] - swing[1];
            Rig::shift(&mut p, [sway * 0.007, 0.0, 0.0]);
            let yaw = |z: f32| about(y, z);
            let ahead = feet[0].0 - feet[1].0;
            r.turn(&mut p, 0, &yaw(-ahead * 0.28));
            r.turn(&mut p, 1, &dot3(&about(x, if run { 0.12 + 0.02 * speed } else { 0.03 }), &yaw(ahead * 0.3)));
            r.turn(&mut p, 2, &yaw(ahead * 0.35));
            r.turn(&mut p, 3, &dot3(&yaw(-ahead * 0.37), &about(x, if run { -0.09 } else { -0.02 })));
        } else if kind == "sit" {
            drop = 0.245;
            Rig::shift(&mut p, [0.0, 0.0, -0.18]);
            feet = [(0.045, 0.0, 0.0), (0.055, 0.0, 0.0)];
        }
        if kind != "walk" && !run {
            r.turn(&mut p, 1, &about(x, 0.012 * slow(0.24, 0.0)));
            r.turn(&mut p, 2, &about(x, -0.018 * slow(0.24, 0.3)));
            r.turn(&mut p, 4, &dot3(&about(y, 0.05 * slow(0.07, 1.0) + 0.03 * slow(0.19, 0.0)), &about(x, 0.025 * slow(0.11, 2.0))));
            if kind == "idle" { Rig::shift(&mut p, [0.006 * slow(0.09, 0.0), 0.0, 0.0]); drop += 0.002 * slow(0.24, 0.0) }
        }
        Rig::shift(&mut p, [0.0, -drop, 0.0]);
        for i in 0..2 {
            let (z, lift, pitch) = feet[i];
            // Rolling over the toes lifts the ankle, rolling on the heel hardly does.
            let toe = sub(r.rest[LEGS[i][2] + 1].1, ankle[i]);
            let tip = about(x, pitch.max(0.0));
            let roll = sub(toe, rows(&tip, toe));
            let to = add(ankle[i], [0.0, lift + roll[1], z + roll[2]]);
            r.reach(&mut p, LEGS[i], to, [0.06 * side[i], 0.0, 1.0]);
            let j = LEGS[i][2];
            let level = dot3(&about(x, pitch), &back(&p.spin[j]));
            r.turn(&mut p, j, &level);
            if pitch > 0.0 { r.turn(&mut p, j + 1, &about(x, -pitch * 0.85)) }
            // Arms hang from the middle of the resting pose and swing against the legs.
            let [a, f, _] = ARMS[i];
            let s = -(feet[i].0 - feet[1 - i].0) * 0.5;
            let (fore, bend) = match kind { "run" => (s * 2.4 - 0.25, 1.45 + 0.25 * s), "walk" => (s * 1.35, 0.22 + (s * 0.8).max(0.0)), "sit" => (0.42, 0.95), _ => (0.02, 0.16) };
            let body = p.spin[a];
            let hang = dot3(&about(x, -fore), &about([0.0, 0.0, 1.0], -side[i] * if kind == "sit" { 0.72 } else { 0.7 }));
            r.turn(&mut p, a, &dot3(&dot3(&body, &hang), &back(&body)));
            let across = rows(&p.spin[a], x);
            r.turn(&mut p, f, &about(across, -bend));
        }
        Rig::shift(&mut p, go);
        p
    }

    /// The meshes at a moment with their materials, in the body's own space.
    pub fn meshes(&self, now: &Now) -> Vec<(usize, Mesh)> {
        let none = Props::default();
        let q = self.motion.as_ref().unwrap_or(&none);
        let has = self.motion.is_some();
        let n = |f: &str| if has { q.n(f, now.t) } else { 0.0 };
        let kind = if has { q.s("type") } else { "still" };
        let t = ((now.t - n("start")) / now.fps * if has && !matches!(kind, "walk" | "run") { n("rate") } else { 1.0 }) as f32;
        let size = match &self.look { Look::Figure { size, .. } => *size, _ => self.rig.legs() / self.puppet.legs() };
        let mut pose = match (&self.look, &self.capture) {
            (_, Some(c)) => self.rig.follow(&c.rig, &c.at(t, q.b("loop"))),
            (Look::Model(_, m), _) if q.get("clip").is_some() => {
                let c = m.clips.iter().find(|c| c.name == q.s("clip"));
                c.map_or_else(|| self.rig.still(), |c| m.play(&self.rig, c, if q.b("loop") && c.long > 0.0 { t.max(0.0) % c.long } else { t.max(0.0) }))
            }
            (Look::Model(..), _) if kind == "still" => self.rig.still(),
            (Look::Figure { .. }, _) if kind == "still" => self.act("stand", 0.0, 0.0, 0.0, [0.0; 3]),
            _ => {
                let speed = |t: f32| q.f("speed", n("start") + f64::from(t) * now.fps) / size.max(1e-3);
                let (t, mut turns, mut way) = (t.max(0.0), 0.0, [0.0; 3]);
                // Ahead at a second, for a body that may turn while it walks.
                let facing = |t: f32| dot3(&(now.turn)(n("start") + f64::from(t) * now.fps), &self.rig.front);
                if kind == "walk" || kind == "run" {
                    let steps = if q.track("speed").is_some_and(|k| k.is_static()) && now.straight { 1 } else { (t * 30.0).ceil().clamp(1.0, 36000.0) as usize };
                    for i in 0..steps {
                        // Whole thirtieths of a second first, so every frame adds up the same parts.
                        let (a, b) = if steps == 1 { (0.0, t) } else { (i as f32 / 30.0, ((i + 1) as f32 / 30.0).min(t)) };
                        let v = speed((a + b) / 2.0);
                        turns += Self::stride(kind == "run", v) * (b - a);
                        way = add(way, rows(&facing((a + b) / 2.0), [0.0, 0.0, v * (b - a)]));
                    }
                }
                let p = self.act(kind, t, speed(t), turns, if q.b("in_place") { [0.0; 3] } else { rows(&back(&facing(t)), way) });
                if matches!(self.look, Look::Figure { .. }) { p } else { self.rig.follow(&self.puppet, &p) }
            }
        };
        // Everything below is measured in a figure of height 1.
        let unit_size = if matches!(self.look, Look::Figure { .. }) { size } else { 1.0 };
        for (j, k) in &self.joints {
            let e = mesh::rotation(std::array::from_fn(|i| k.at(now.t, i) as f32));
            let up = self.rig.up[*j].map_or(NONE, |u| pose.spin[u]);
            self.rig.turn(&mut pose, *j, &dot3(&dot3(&up, &e), &back(&up)));
        }
        for (limb, k) in &self.reach {
            let to = mul((now.inside)(std::array::from_fn(|i| k.at(now.t, i) as f32)), 1.0 / unit_size);
            let i = usize::from(limb[0] > 9);
            let body = self.rig.bones[2].map_or(NONE, |j| pose.spin[j]);
            let body = dot3(&body, &self.rig.front);
            let pole = if limb[0] % 8 == 6 { rows(&body, [if i == 0 { 0.5 } else { -0.5 }, -0.7, -0.6]) } else { rows(&body, [0.0, 0.1, 1.0]) };
            self.rig.reach(&mut pose, *limb, to, pole);
        }
        if let (Some(j), Some(l)) = (self.rig.bones[HEAD], has.then(|| q.vec::<3>("look", now.t)).flatten()) {
            let to = mul((now.inside)(l.map(|v| v as f32)), 1.0 / unit_size);
            for (b, share) in [(3, 0.35), (4, 1.0)] {
                let Some(b) = self.rig.bones[b] else { continue };
                let ahead = rows(&dot3(&pose.spin[j], &self.rig.front), [0.0, 0.0, 1.0]);
                let way = unit(sub(to, pose.at[j].1));
                // A neck turns only so far.
                let far = dot(ahead, way).clamp(-1.0, 1.0).acos();
                let axis = cross(ahead, way);
                if far > 1e-3 && len(axis) > 1e-5 { self.rig.turn(&mut pose, b, &about(axis, (far * share).min(1.1 * share))) }
            }
        }
        let spoken = self.speech.as_ref().map_or([0.0; 2], |s| {
            let x = ((now.t - n("speech_at")) / now.fps * 60.0) as f32;
            if x < 0.0 || x >= s.len() as f32 - 1.0 { return [0.0; 2] }
            let i = x as usize;
            std::array::from_fn(|k| s[i][k] + (s[i + 1][k] - s[i][k]) * x.fract())
        });
        let (open, wide, smile) = ((spoken[0] + n("mouth") as f32).min(1.0), spoken[1], n("smile") as f32);
        // A blink every few seconds, never at the same distance.
        let shut = {
            let s = (now.t / now.fps) as f32 / 3.4 + 0.35;
            let when = 0.2 + 0.6 * (crate::fx::pcg(s.floor() as i32 as u32) >> 8) as f32 / 16777216.0;
            if has && q.b("blink") { (1.0 - ((s.fract() - when) * 3.4 / 0.09).abs()).max(0.0) } else { 0.0 }
        };
        match &self.look {
            Look::Model(mat, m) => vec![(*mat, m.mesh(&pose, &|name| {
                let any = |l: &[&str]| l.iter().any(|w| name.contains(w));
                if any(&["blink", "eyesclosed", "eye_close"]) { shut } else if any(&["jawopen", "mouthopen", "mouth_open", "viseme_aa"]) || name == "a" || name == "aa" { open }
                else if any(&["mouthsmile", "smile"]) { (smile + 0.4 * wide.max(0.0) * open).clamp(0.0, 1.0) } else if any(&["mouthfunnel", "mouthpucker", "viseme_o", "viseme_u"]) { (-wide * open.sqrt()).max(0.0) * 0.7 } else { 0.0 }
            }))],
            Look::Figure { parts, head, grow, eyes, mouth, hair, .. } => {
                let mut out: Vec<(usize, Mesh)> = parts.iter().map(|(m, s)| (*m, s.mesh(&self.rig, &pose, 1.0))).collect();
                let (turn, at) = (pose.spin[HEAD], sub(pose.at[HEAD].1, rows(&pose.spin[HEAD], self.rig.rest[HEAD].1)));
                // Features are laid on the face where a ray from the front meets it.
                let front = |x: f32, y: f32| { let mut p = [x * grow, 0.868 + (y - 0.868) * grow, 0.12 * grow]; for _ in 0..40 { let d = melt(head, 0.014 * grow, p); p[2] -= d.max(0.0) * 0.8; if d < 1e-4 { break } } p };
                let place = |m: &mut Mesh| for t in m { t.p = t.p.map(|p| add(rows(&turn, p), at)); t.n = t.n.map(|n| rows(&turn, n)) };
                let mut face: Mesh = vec![];
                for x in [1.0, -1.0] {
                    let c = front(0.0195 * x, 0.933);
                    let e = [0.0068, 0.0092 * (1.0 - 0.9 * shut), 0.0048].map(|v| v * grow);
                    face.extend(egg(c, e, NONE));
                    // Brows lift a little with every loud word.
                    let b = front(0.021 * x, 0.9505 + 0.004 * open + 0.002 * smile);
                    // Bent back at the side, like the forehead.
                    face.extend(egg(add(b, [0.0, 0.0, 0.0008 * grow]), [0.0115, 0.0019, 0.0026].map(|v| v * grow), dot3(&about([0.0, 1.0, 0.0], 0.42 * x), &about([0.0, 0.0, 1.0], -0.12 * x))));
                }
                place(&mut face);
                out.push((*eyes, face));
                let half = 0.0165 * (1.0 + 0.28 * wide + 0.15 * smile - 0.12 * open);
                let lips = |i: usize, j: usize| {
                    let u = i as f32 / 16.0 * 2.0 - 1.0;
                    let round = (1.0 - u * u).max(0.0).sqrt();
                    let v = j as f32 / 4.0;
                    let curve = 0.0065 * smile * u * u + 0.0012 * (1.0 - u * u) * -smile;
                    let y = 0.8955 + curve + round * (0.0011 - v * (0.0022 + 0.0165 * open));
                    add(front(u * half, y), [0.0, 0.0, 0.0011 * grow])
                };
                let mut m = mesh::grid(16, 4, |i, j| lips(i, 4 - j));
                for t in &mut m { let n = unit(cross(sub(t.p[1], t.p[0]), sub(t.p[2], t.p[0]))); t.n = [n; 3] }
                place(&mut m);
                out.push((*mouth, m));
                if let Some((mat, h)) = hair {
                    let c = add([0.0, 0.868, 0.0], mul([0.0, 0.94 - 0.868, -0.004], *grow));
                    let skull: Skull = (c, mul([0.05, 0.058, 0.058], *grow), turn, at);
                    out.push((*mat, h.mesh(&out[0].1, now.down, now.blow, Some(&skull))));
                }
                for (_, m) in &mut out { for t in m { t.p = t.p.map(|p| mul(p, size)) } }
                out
            }
        }
    }
}

fn egg(c: V3, r: V3, turn: Turn) -> Mesh {
    let point = |x: usize, y: usize| { let (a, b) = (x as f32 / 20.0 * TAU, y as f32 / 12.0 * PI); [a.cos() * b.sin(), -b.cos(), -a.sin() * b.sin()] };
    let mut m = mesh::grid(20, 12, |x, y| add(c, rows(&turn, { let p = point(x, y); [p[0] * r[0], p[1] * r[1], p[2] * r[2]] })));
    for t in &mut m { t.n = t.uv.map(|u| { let p = point((u[0] * 20.0).round() as usize, (u[1] * 12.0).round() as usize); rows(&turn, unit([p[0] / r[0], p[1] / r[1], p[2] / r[2]])) }) }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    fn body() -> Body { Body { rig: figure(), puppet: figure(), look: Look::Figure { size: 1.0, parts: vec![], head: vec![], grow: 1.0, eyes: 0, mouth: 0, hair: None }, motion: None, capture: None, speech: None, joints: vec![], reach: vec![] } }

    #[test]
    fn planted_feet_stay_and_legs_keep_their_length() {
        let b = body();
        for (kind, speed) in [("walk", 0.4), ("walk", 0.8), ("walk", 1.1), ("run", 1.4), ("run", 2.2)] {
            let rate = Body::stride(kind == "run", speed);
            let at = |i: usize| { let t = i as f32 / 200.0; b.act(kind, t, speed, t * rate, [0.0, 0.0, t * speed]) };
            let (mut flat, mut worst) = (0, 0.0f32);
            for i in 0..400 {
                let (p, q) = (at(i), at(i + 1));
                for [hip, knee, foot] in LEGS {
                    let far = |a: usize, c: usize| (len(sub(p.at[a].1, p.at[c].1)) - len(sub(b.rig.rest[a].1, b.rig.rest[c].1))).abs();
                    assert!(far(hip, knee) < 1e-3 && far(knee, foot) < 1e-3);
                    let (x, y) = (p.at[foot + 1].1, q.at[foot + 1].1);
                    assert!(x[1] > 0.0155, "{kind} {speed}: a toe is in the ground at {x:?}");
                    // Toes on the ground stand still until the foot leaves.
                    if x[1] < 0.0165 && y[1] < 0.0165 { flat += 1; worst = worst.max(len(sub(x, y)) * 200.0) }
                }
            }
            assert!(flat > 100 && worst < 0.12 * speed, "{kind} {speed}: {flat} {worst}");
        }
    }

    #[test]
    fn hands_reach_and_names_match() {
        let rig = figure();
        let mut p = rig.still();
        let to = [0.2, 0.9, 0.25];
        rig.reach(&mut p, ARMS[0], to, [0.5, -0.7, -0.6]);
        assert!(len(sub(p.at[ARMS[0][2]].1, to)) < 1e-3);
        for (n, b) in [("mixamorig:LeftForeArm", 7), ("upper_arm.R", 14), ("calf_l", 10), ("RightToeBase", 20), ("pelvis", 0), ("lShldr", 6), ("Spine2", 2), ("J_Bip_L_Hand", 8)] { assert_eq!(bone(n), Some(b), "{n}") }
        for n in ["LeftHandThumb1", "hair", "", "l", "eye.L"] { assert_eq!(bone(n), None, "{n}") }
    }

    /// A stick of three points on two joints, with a clip that turns the upper one and a face shape.
    fn stick() -> Vec<u8> {
        let f = |v: &[f32]| v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        let one = |y: f32| [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, y, 0.0, 1.0];
        let h = std::f32::consts::FRAC_1_SQRT_2;
        let parts = [
            f(&[0.0, 0.0, 0.0, 0.1, 1.0, 0.0, 0.0, 2.0, 0.0]), vec![0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0], f(&[1.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
            f(&[one(0.0), one(-1.0)].concat()), f(&[0.0, 1.0]), f(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, h, h]), f(&[0.0; 9].map(|_: f32| 0.5)),
        ];
        let (mut bin, mut views) = (vec![], vec![]);
        for p in parts { views.push(serde_json::json!({"buffer": 0, "byteOffset": bin.len(), "byteLength": p.len()})); bin.extend(p) }
        let acc = |v: usize, t: &str, c: usize, k: usize| serde_json::json!({"bufferView": v, "type": t, "count": c, "componentType": k});
        let doc = serde_json::json!({"asset": {"version": "2.0"}, "bufferViews": views, "buffers": [{"byteLength": bin.len()}],
            "accessors": [acc(0, "VEC3", 3, 5126), acc(1, "VEC4", 3, 5121), acc(2, "VEC4", 3, 5126), acc(3, "MAT4", 2, 5126), acc(4, "SCALAR", 2, 5126), acc(5, "VEC4", 2, 5126), acc(6, "VEC3", 3, 5126)],
            "nodes": [{"name": "low", "children": [1]}, {"name": "high", "translation": [0, 1, 0]}, {"mesh": 0, "skin": 0}], "skins": [{"joints": [0, 1], "inverseBindMatrices": 3}],
            "meshes": [{"extras": {"targetNames": ["mouthOpen"]}, "primitives": [{"attributes": {"POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2}, "targets": [{"POSITION": 6}]}]}],
            "animations": [{"channels": [{"sampler": 0, "target": {"node": 1, "path": "rotation"}}], "samplers": [{"input": 4, "output": 5}]}]});
        let mut j = doc.to_string().into_bytes();
        while !j.len().is_multiple_of(4) { j.push(b' ') }
        let w = |n: usize| (n as u32).to_le_bytes();
        [&b"glTF"[..], &w(2), &w(28 + j.len() + bin.len()), &w(j.len()), b"JSON", &j, &w(bin.len()), b"BIN\0", &bin].concat()
    }

    #[test]
    fn rigged_models_play_their_clips() {
        let b = stick();
        let (rig, m) = Model::open(&b).unwrap();
        assert_eq!(m.clips[0].name, "clip 0");
        let top = |t: f32, open: f32| m.mesh(&m.play(&rig, &m.clips[0], t), &|n| if n == "mouthopen" { open } else { 0.0 })[0].p;
        let near = |a: V3, b: V3| assert!(len(sub(a, b)) < 1e-5, "{a:?} {b:?}");
        near(top(0.0, 0.0)[2], [0.0, 2.0, 0.0]);
        // A quarter turn around the joint at a height of 1; the point between both joints goes half as far.
        near(top(1.0, 0.0)[2], [-1.0, 1.0, 0.0]);
        near(top(1.0, 0.0)[1], [0.05, 1.05, 0.0]);
        near(top(5.0, 0.0)[0], [0.0; 3]);
        near(top(0.0, 1.0)[2], [0.5, 2.5, 0.5]);
        // Damaged files get refused or read, never a crash.
        let mut seed = 1;
        for _ in 0..3000 {
            let mut c = b.clone();
            for _ in 0..3 { seed = crate::fx::pcg(seed); let i = 20 + seed as usize % (c.len() - 20); seed = crate::fx::pcg(seed); c[i] = seed as u8 }
            if let Some((rig, m)) = Model::open(&c) { for k in &m.clips { m.mesh(&m.play(&rig, k, 0.5), &|_| 0.5); } }
        }
    }

    #[test]
    fn motion_capture_bends_the_right_way() {
        // Hips, one leg with a knee, and an arm that rests straight out; 10 times the size of the figure.
        let bvh = "HIERARCHY\nROOT Hips { OFFSET 0 0 0 CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n\
            JOINT LeftUpLeg { OFFSET 1 0 0 CHANNELS 3 Zrotation Xrotation Yrotation JOINT LeftLeg { OFFSET 0 -4 0 CHANNELS 3 Zrotation Xrotation Yrotation\n\
            JOINT LeftFoot { OFFSET 0 -4 0 CHANNELS 3 Zrotation Xrotation Yrotation End Site { OFFSET 0 0 1 } } } }\n\
            JOINT LeftArm { OFFSET 1 4 0 CHANNELS 3 Zrotation Xrotation Yrotation JOINT LeftForeArm { OFFSET 3 0 0 CHANNELS 3 Zrotation Xrotation Yrotation\n\
            JOINT LeftHand { OFFSET 3 0 0 CHANNELS 3 Zrotation Xrotation Yrotation End Site { OFFSET 1 0 0 } } } } }\n\
            MOTION\nFrames: 2\nFrame Time: 0.5\n";
        let zero = "0 ".repeat(18);
        let c = Capture::parse(&format!("{bvh}0 8 0 0 0 0 {zero}\n0 8 5 0 0 0 0 -90 0 {}\n", "0 ".repeat(15))).unwrap();
        let b = body();
        let first = b.rig.follow(&c.rig, &c.at(0.0, false));
        // The arm goes from halfway down to straight out, like the arm of the recording.
        let d = unit(sub(first.at[7].1, first.at[6].1));
        assert!(dot(d, [1.0, 0.0, 0.0]) > 0.999, "{d:?}");
        assert!((first.at[0].1[1] - b.rig.rest[0].1[1]).abs() < 0.01, "{:?}", first.at[0].1);
        let last = b.rig.follow(&c.rig, &c.at(0.5, false));
        let thigh = unit(sub(last.at[10].1, last.at[9].1));
        assert!(thigh[2] > 0.99, "{thigh:?}");
        assert!((last.at[0].1[2] - 5.0 * b.rig.legs() / 8.0).abs() < 1e-3);
        for bad in ["", "HIERARCHY ROOT", "HIERARCHY ROOT Hips { OFFSET 0 0 0 CHANNELS 99999999 }", "MOTION Frames: 1 Frame Time: 0"] { assert!(Capture::parse(bad).is_err()) }
    }
}
