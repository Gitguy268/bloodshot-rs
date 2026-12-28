//! Metal backend of the path tracer: direct Objective-C runtime calls, no crates.
use crate::trace::{Dot, Geo, Light, Material, World, lut};
use std::ffi::{CStr, c_char, c_void};
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

type Id = *mut c_void;
const NIL: Id = std::ptr::null_mut();

#[link(name = "objc")]
unsafe extern "C" {
    fn objc_getClass(name: *const c_char) -> Id;
    fn sel_registerName(name: *const c_char) -> Id;
    fn objc_msgSend();
    fn objc_autoreleasePoolPush() -> Id;
    fn objc_autoreleasePoolPop(pool: Id);
    fn objc_release(obj: Id);
}
#[link(name = "Foundation", kind = "framework")]
unsafe extern "C" {}
#[link(name = "Metal", kind = "framework")]
unsafe extern "C" { fn MTLCreateSystemDefaultDevice() -> Id; }

#[repr(C)]
#[derive(Clone, Copy)]
struct Size(usize, usize, usize);

/// `msg![ReturnType; object, "selector:"; argument => Type, ...]`
macro_rules! msg {
    ($r:ty; $obj:expr, $sel:literal $(; $($a:expr => $t:ty),+)?) => {{
        static SEL: AtomicPtr<c_void> = AtomicPtr::new(NIL);
        let mut sel = SEL.load(Ordering::Relaxed);
        #[allow(unused_unsafe, clippy::missing_transmute_annotations)]
        unsafe {
            if sel.is_null() {
                sel = sel_registerName(concat!($sel, "\0").as_ptr().cast());
                SEL.store(sel, Ordering::Relaxed);
            }
            let f: unsafe extern "C" fn(Id, Id $($(, $t)+)?) -> $r = std::mem::transmute(objc_msgSend as *const ());
            f($obj, sel $($(, $a)+)?)
        }
    }};
}

fn class(name: &CStr) -> Id { unsafe { objc_getClass(name.as_ptr()) } }
fn string(s: &str) -> Id {
    let raw = msg![Id; class(c"NSString"), "alloc"];
    let obj = msg![Id; raw, "initWithBytes:length:encoding:"; s.as_ptr() => *const u8, s.len() => usize, 4 => usize];
    msg![Id; obj, "autorelease"]
}
fn array(v: &[Id]) -> Id { msg![Id; class(c"NSArray"), "arrayWithObjects:count:"; v.as_ptr() => *const Id, v.len() => usize] }
fn problem(err: Id) -> String {
    if err.is_null() { return "unknown Metal error".into() }
    let p = msg![*const c_char; msg![Id; err, "localizedDescription"], "UTF8String"];
    if p.is_null() { "unknown Metal error".into() } else { unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned() }
}

struct Pool(Id);
impl Pool { fn new() -> Self { Pool(unsafe { objc_autoreleasePoolPush() }) } }
impl Drop for Pool { fn drop(&mut self) { unsafe { objc_autoreleasePoolPop(self.0) } } }

/// An object this side owns.
struct Own(Id);
impl Drop for Own { fn drop(&mut self) { if !self.0.is_null() { unsafe { objc_release(self.0) } } } }
// Metal devices, queues, pipelines and finished buffers may be used from any thread.
unsafe impl Send for Own {}
unsafe impl Sync for Own {}

pub struct Gpu { device: Own, queue: Own, pipe: Own, lut: Own }

/// The meshes and pictures of one scene, which stay on the GPU.
pub struct Model { meshes: Vec<Own>, tris: Own, first: Vec<u32>, images: Own, image: Vec<[u32; 3]> }

/// The GPU, or `None` where path tracing on it is not possible.
pub fn get() -> Option<&'static Gpu> {
    static GPU: OnceLock<Option<Gpu>> = OnceLock::new();
    GPU.get_or_init(|| Gpu::new().map_err(|e| if !e.is_empty() { eprintln!("3D runs on the CPU: {e}") }).ok()).as_ref()
}

fn f3(o: &mut Vec<u32>, v: [f32; 3]) { o.extend(v.map(f32::to_bits)) }

impl Gpu {
    fn new() -> Result<Gpu, String> {
        let _pool = Pool::new();
        let device = Own(unsafe { MTLCreateSystemDefaultDevice() });
        // Apple7 is M1; older and virtual GPUs trace on the CPU.
        if device.0.is_null() || !msg![bool; device.0, "supportsFamily:"; 1007 => isize] || !msg![bool; device.0, "supportsRaytracing"] { return Err(String::new()) }
        let mut err = NIL;
        let library = Own(msg![Id; device.0, "newLibraryWithSource:options:error:"; string(include_str!("trace.metal")) => Id, NIL => Id, &mut err => *mut Id]);
        if library.0.is_null() { return Err(problem(err)) }
        let f = Own(msg![Id; library.0, "newFunctionWithName:"; string("trace") => Id]);
        let pipe = Own(msg![Id; device.0, "newComputePipelineStateWithFunction:error:"; f.0 => Id, &mut err => *mut Id]);
        if pipe.0.is_null() { return Err(problem(err)) }
        let queue = Own(msg![Id; device.0, "newCommandQueue"]);
        let mut gpu = Gpu { device, queue, pipe, lut: Own(NIL) };
        gpu.lut = gpu.buffer(lut())?;
        Ok(gpu)
    }

    /// A buffer that the CPU and the GPU both see.
    fn buffer<T: Copy>(&self, v: &[T]) -> Result<Own, String> {
        let n = std::mem::size_of_val(v);
        let b = if n == 0 { self.empty(16)? } else { Own(msg![Id; self.device.0, "newBufferWithBytes:length:options:"; v.as_ptr().cast() => *const c_void, n => usize, 0 => usize]) };
        if b.0.is_null() { Err("out of GPU memory".into()) } else { Ok(b) }
    }
    /// Filled with zeros.
    fn empty(&self, n: usize) -> Result<Own, String> {
        let b = Own(msg![Id; self.device.0, "newBufferWithLength:options:"; n.max(16) => usize, 0 => usize]);
        if b.0.is_null() { Err("out of GPU memory".into()) } else { Ok(b) }
    }

    /// Runs one command buffer and waits for it.
    fn run(&self, work: impl FnOnce(Id)) -> Result<(), String> {
        let c = msg![Id; self.queue.0, "commandBuffer"];
        work(c);
        msg![(); c, "commit"];
        msg![(); c, "waitUntilCompleted"];
        if msg![usize; c, "status"] == 4 { Ok(()) } else { Err(problem(msg![Id; c, "error"])) }
    }

    fn tree(&self, desc: Id) -> Result<Own, String> {
        let Size(size, scratch, _) = msg![Size; self.device.0, "accelerationStructureSizesWithDescriptor:"; desc => Id];
        let t = Own(msg![Id; self.device.0, "newAccelerationStructureWithSize:"; size => usize]);
        if t.0.is_null() { return Err("out of GPU memory".into()) }
        let scratch = self.empty(scratch)?;
        self.run(|c| {
            let e = msg![Id; c, "accelerationStructureCommandEncoder"];
            msg![(); e, "buildAccelerationStructure:descriptor:scratchBuffer:scratchBufferOffset:"; t.0 => Id, desc => Id, scratch.0 => Id, 0 => usize];
            msg![(); e, "endEncoding"];
        })?;
        Ok(t)
    }

    pub fn model(&self, geos: &[&Geo], mats: &[Material]) -> Result<Model, String> {
        let _pool = Pool::new();
        let (mut meshes, mut first, mut count) = (vec![], vec![], 0);
        const ONE: usize = size_of::<crate::mesh::Tri>();
        let tris = self.empty(geos.iter().map(|g| g.tris().len()).sum::<usize>() * ONE)?;
        for g in geos {
            // What the build needs only once goes away before the next mesh.
            let _pool = Pool::new();
            first.push(count as u32);
            // SAFETY: the buffer was made for the triangles of all meshes together.
            unsafe { msg![*mut crate::mesh::Tri; tris.0, "contents"].add(count).copy_from_nonoverlapping(g.tris().as_ptr(), g.tris().len()) }
            count += g.tris().len();
            if g.tris().is_empty() { meshes.push(Own(NIL)); continue }
            let points: Vec<[[f32; 3]; 3]> = g.tris().iter().map(|t| t.p).collect();
            let points = self.buffer(&points)?;
            let geo = msg![Id; class(c"MTLAccelerationStructureTriangleGeometryDescriptor"), "descriptor"];
            msg![(); geo, "setVertexBuffer:"; points.0 => Id];
            msg![(); geo, "setVertexStride:"; 12 => usize];
            msg![(); geo, "setTriangleCount:"; g.tris().len() => usize];
            msg![(); geo, "setOpaque:"; true => bool];
            let desc = msg![Id; class(c"MTLPrimitiveAccelerationStructureDescriptor"), "descriptor"];
            msg![(); desc, "setGeometryDescriptors:"; array(&[geo]) => Id];
            meshes.push(self.tree(desc)?);
        }
        let (mut px, mut image) = (vec![], vec![]);
        for m in mats {
            image.push(m.image.as_ref().map_or([0; 3], |l| {
                let at = px.len() as u32;
                px.extend_from_slice(&l[0].v);
                [at, l[0].w as u32, l[0].h as u32]
            }));
        }
        Ok(Model { meshes, tris, first, images: self.buffer(&px)?, image })
    }

    /// Sums of `spp` paths per pixel. `objects` in the world must refer to the model's meshes.
    pub fn render(&self, model: &Model, w: &World, size: [usize; 2], spp: usize) -> Result<Vec<Dot>, String> {
        let _pool = Pool::new();
        // Instances of the first eight moments, then of the others.
        let mut inst: Vec<u32> = vec![0; 11];
        let mut trees = vec![];
        for (half, moments) in w.moments.chunks(8).enumerate() {
            let mut desc = Vec::<u32>::new();
            if half == 1 { inst[9] = (inst.len() / 11 - 1) as u32 }
            for (i, (geo, mat)) in w.objects.iter().enumerate() {
                if model.meshes[*geo].0.is_null() { continue }
                let same = moments.iter().all(|m| m.places[i] == moments[0].places[i]);
                for (k, m) in moments.iter().enumerate().take(if same { 1 } else { 8 }) {
                    let p = &m.places[i];
                    for c in 0..3 { f3(&mut desc, [p.m[0][c], p.m[1][c], p.m[2][c]]) }
                    f3(&mut desc, p.at);
                    desc.extend([4, if same { 0xff } else { 1 << k }, 0, *geo as u32]);
                    for r in p.inv { f3(&mut inst, r) }
                    inst.extend([model.first[*geo], *mat as u32]);
                }
            }
            if desc.is_empty() { return Err("nothing to draw".into()) }
            let list = self.buffer(&desc)?;
            let d = msg![Id; class(c"MTLInstanceAccelerationStructureDescriptor"), "descriptor"];
            // Empty meshes are never referred to, but the list has to keep its order.
            let any = model.meshes.iter().find(|m| !m.0.is_null()).map_or(NIL, |m| m.0);
            let all: Vec<Id> = model.meshes.iter().map(|m| if m.0.is_null() { any } else { m.0 }).collect();
            msg![(); d, "setInstancedAccelerationStructures:"; array(&all) => Id];
            msg![(); d, "setInstanceCount:"; desc.len() / 16 => usize];
            msg![(); d, "setInstanceDescriptorBuffer:"; list.0 => Id];
            trees.push(self.tree(d)?);
        }
        let (mut moments, mut lights, mut mats) = (vec![], vec![], vec![]);
        for m in &w.moments {
            let c = &m.camera;
            for v in [c.eye, c.right, c.up, c.ahead, m.sky, m.sky_top, [c.tan, c.lens, c.focus]] { f3(&mut moments, v) }
            for (l, seen) in &m.lights {
                let (v, r, kind) = match l {
                    Light::Area(at, a, b, n, e) => ([*at, *a, *b, *n, *e], 0.0, 0),
                    Light::Sphere(at, r, e) => ([*at, [0.0; 3], [0.0; 3], [0.0; 3], *e], *r, 1),
                    Light::Sun(d, cos, e) => ([*d, [0.0; 3], [0.0; 3], [0.0; 3], *e], *cos, 2),
                };
                for v in v { f3(&mut lights, v) }
                lights.extend([r.to_bits(), kind, u32::from(*seen)]);
            }
        }
        for (m, i) in w.mats.iter().zip(&model.image) {
            for v in [m.color, m.color2, m.glow] { f3(&mut mats, v) }
            mats.extend([m.scale, m.metal, m.rough, m.ior, m.glass, m.thin, m.coat, m.coat_rough, m.bump].map(f32::to_bits));
            mats.push(u32::from(m.pattern));
            mats.extend(i);
        }
        let out = self.empty(size[0] * size[1] * size_of::<Dot>())?;
        let bufs = [self.buffer(&moments)?, self.buffer(&lights)?, self.buffer(&mats)?, self.buffer(&inst)?, self.buffer(w.fog.as_ref().map_or(&[][..], |f| &f.v))?, self.buffer(w.dome.as_ref().map_or(&[][..], |d| &d.v))?];
        // Short command buffers keep the screen smooth; the sums do not depend on how they are cut.
        static TURN: Mutex<()> = Mutex::new(());
        const PATHS: usize = 4 << 20;
        let rows = (PATHS / size[0]).clamp(1, size[1]);
        let count = (PATHS / (size[0] * rows)).max(1);
        for row in (0..size[1]).step_by(rows) {
            let rows = rows.min(size[1] - row);
            for first in (0..spp).step_by(count) {
                let s = [size[0], size[1], row, first, count.min(spp - first), w.moments.len(), w.moments[0].lights.len(), w.bounces, w.seed as usize, usize::from(w.sky_visible), usize::from(w.glass)].map(|v| v as u32);
                let mut s = s.to_vec();
                s.push(w.clamp.to_bits());
                match &w.fog {
                    Some(f) => { f3(&mut s, f.lo); s.push(f.s.to_bits()); s.extend(f.n.map(|n| n as u32)); s.extend([f.most, f.thick, f.fire].map(f32::to_bits)); f3(&mut s, f.color) }
                    None => s.extend([0; 13]),
                }
                s.extend(w.dome.as_ref().map_or([0; 2], |d| [d.w as u32, d.h as u32]));
                let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
                self.run(|c| {
                    let e = msg![Id; c, "computeCommandEncoder"];
                    msg![(); e, "setComputePipelineState:"; self.pipe.0 => Id];
                    msg![(); e, "setBytes:length:atIndex:"; s.as_ptr() => *const u32, s.len() * 4 => usize, 0 => usize];
                    for (i, b) in [(1, &out), (4, &bufs[0]), (5, &bufs[1]), (6, &bufs[2]), (7, &bufs[3]), (8, &model.tris), (9, &self.lut), (10, &model.images), (11, &bufs[4]), (12, &bufs[5])] {
                        msg![(); e, "setBuffer:offset:atIndex:"; b.0 => Id, 0 => usize, i => usize];
                    }
                    for i in 0..2 { msg![(); e, "setAccelerationStructure:atBufferIndex:"; trees[i.min(trees.len() - 1)].0 => Id, 2 + i => usize] }
                    for m in model.meshes.iter().filter(|m| !m.0.is_null()) { msg![(); e, "useResource:usage:"; m.0 => Id, 1 => usize] }
                    msg![(); e, "dispatchThreads:threadsPerThreadgroup:"; Size(size[0], rows, 1) => Size, Size(8, 8, 1) => Size];
                    msg![(); e, "endEncoding"];
                })?;
            }
        }
        let p = msg![*const Dot; out.0, "contents"];
        Ok(unsafe { std::slice::from_raw_parts(p, size[0] * size[1]) }.to_vec())
    }
}
