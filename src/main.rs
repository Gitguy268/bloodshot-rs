use bloodshot_rs::{check, draw, film, footage, media, mesh, render, three};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const HELP: &str = "bloodshot-rs: films from one JSON file, made for AI agents

  schema [topic]            the film format, one topic at a time; start with: schema film
  check  film.json          errors, then problems you would see or hear
  still  film.json --at 30,1.5s,@hit   PNG pictures; --sheet [count] puts them on one page
  render film.json -o out.mp4          also .mov .gif .wav, and .png for numbered files
  model  film.json --at 0 -o out.glb   the film's scene3d objects as a 3D file

  track  shot.mp4 --at 1s --box x,y,w,h -o sign.json   follow something in a video
  remove shot.mp4 --track sign.json -o clean.mp4       take it out; see: schema footage

  --set path=value          change the film for one run: --set media.title.text=Hello
  --from t --to t           render a part
  --draft                   quick, noisy 3D and light compression
  --cpu                     trace 3D on the CPU; Apple silicon uses the GPU otherwise
  --threads n               default: all cores
  -o path                   output file; default out/<film>...

Every command prints one JSON object. Exit code 1 means the film has errors.";

fn fail(v: Value) -> ExitCode {
    println!("{v}");
    ExitCode::FAILURE
}

fn schema(topic: Option<&str>) -> Result<(), String> {
    let list = film::topics();
    match topic {
        None => println!("Topics: {}\nUse: schema <topic>. A minimal film:\n{}", list.join(" "), include_str!("../films/minimal.json").trim_end()),
        Some("all") => print!("{}", film::SCHEMA),
        Some(t) => println!("{}", film::section(t).ok_or_else(|| format!("unknown topic \"{t}\"{} Topics: {}", film::nearest(t, list.iter().copied()), list.join(" ")))?),
    }
    Ok(())
}

#[derive(Default)]
struct Args { file: Option<PathBuf>, at: Vec<String>, sheet: Option<usize>, out: Option<PathBuf>, set: Vec<String>, from: Option<String>, to: Option<String>, draft: bool, threads: Option<usize>, more: std::collections::HashMap<String, String> }

fn parse(list: &[String]) -> Result<Args, String> {
    let mut a = Args::default();
    let mut it = list.iter().peekable();
    while let Some(k) = it.next() {
        let mut next = || it.next().cloned().ok_or(format!("{k} needs a value"));
        match k.as_str() {
            "--at" => a.at.extend(next()?.split(',').map(String::from)),
            "--sheet" => a.sheet = Some(match it.peek().and_then(|v| v.parse().ok()) { Some(n) => { it.next(); n } None => 12 }),
            "-o" | "--out" => a.out = Some(next()?.into()),
            "--set" => a.set.push(next()?),
            "--from" => a.from = Some(next()?),
            "--to" => a.to = Some(next()?),
            "--box" | "--model" | "--hide" | "--track" | "--camera" | "--grow" | "--feather" | "--copy" => { let v = next()?; a.more.insert(k[2..].into(), v); }
            "--draft" => a.draft = true,
            "--cpu" => three::CPU.store(true, std::sync::atomic::Ordering::Relaxed),
            "--threads" => a.threads = Some(next()?.parse().ok().filter(|n| (1..=256).contains(n)).ok_or("--threads takes 1..256")?),
            f if a.file.is_none() && (!f.starts_with('-') || Path::new(f).is_file()) => a.file = Some(f.into()),
            _ => return Err(format!("unknown option {k}; run bloodshot-rs help")),
        }
    }
    Ok(a)
}

fn still(f: &film::Film, a: &Args, stem: &str, threads: usize) -> Result<Value, String> {
    let mut list = vec![];
    for t in &a.at {
        let n = film::Reader::film_time(f, t)?.round();
        if n < 0.0 || n >= f.frames as f64 { return Err(format!("{t} is frame {n}, but the film has frames 0..{}", f.frames - 1)) }
        list.push(n as usize);
    }
    if list.is_empty() {
        let n = a.sheet.unwrap_or(1).clamp(1, 64).min(f.frames);
        list = (0..n).map(|i| ((i as f64 + 0.5) / n as f64 * f.frames as f64) as usize).collect();
    }
    if list.len() > 64 { return Err("at most 64 pictures at a time".into()) }
    let mut shots = vec![];
    render::frames(f, &list, threads, a.draft, |p| p, |n, p| { shots.push((n, p)); Ok(()) })?;
    let alpha = render::clear(f) && a.sheet.is_none();
    let base = a.out.clone().unwrap_or_else(|| PathBuf::from("out").join(format!("{stem}.png")));
    if base.extension().is_none_or(|e| e != "png") { return Err("the output must end in .png".into()) }
    let mut files = vec![];
    if a.sheet.is_some() {
        let p = check::sheet(f.size, f.fps.0 / f.fps.1, &shots);
        let file = if a.out.is_some() { base } else { base.with_file_name(format!("{stem}-sheet.png")) };
        render::save_png(&file, p.w, p.h, &render::bytes(&p, false), false)?;
        files.push(json!({"file": file, "frames": list}));
    } else {
        let name = base.file_stem().and_then(|s| s.to_str()).unwrap_or("still").to_string();
        for (n, p) in &shots {
            let file = if a.out.is_some() && shots.len() == 1 { base.clone() } else { base.with_file_name(format!("{name}-f{n}.png")) };
            render::save_png(&file, p.w, p.h, &render::bytes(p, alpha), alpha)?;
            files.push(json!({"file": file, "frame": n}));
        }
    }
    Ok(json!({"ok": true, "pictures": files}))
}

fn model(f: &film::Film, a: &Args, stem: &str) -> Result<Value, String> {
    let t = a.at.first().map_or(Ok(0.0), |t| film::Reader::film_time(f, t))?;
    let mut parts = vec![];
    for c in f.clips.iter().filter(|c| c.live(t)) { let m = &f.media[c.src]; if let film::Body::Scene(s) = &m.body { parts.extend(s.parts(&m.p, c.source(t))) } }
    if parts.is_empty() { return Err("no scene3d clip is on screen at that time".into()) }
    let out = a.out.clone().unwrap_or_else(|| PathBuf::from("out").join(format!("{stem}.glb")));
    if out.extension().is_none_or(|e| e != "glb") { return Err("the output must end in .glb".into()) }
    if let Some(d) = out.parent() { std::fs::create_dir_all(d).map_err(|e| e.to_string())? }
    std::fs::write(&out, mesh::write_glb(&parts)).map_err(|e| format!("{}: {e}", out.display()))?;
    Ok(json!({"ok": true, "file": out, "parts": parts.len(), "triangles": parts.iter().map(|p| p.1.len()).sum::<usize>()}))
}

fn numbers(a: &Args, name: &str, few: &[usize]) -> Result<Option<Vec<f64>>, String> {
    let Some(s) = a.more.get(name) else { return Ok(None) };
    let v: Option<Vec<f64>> = s.split(',').map(|n| n.trim().parse::<f64>().ok().filter(|n| n.abs() <= 65536.0)).collect();
    v.filter(|v| few.contains(&v.len())).map(Some).ok_or(format!("--{name} takes {} numbers with commas", few.iter().map(usize::to_string).collect::<Vec<_>>().join(" or ")))
}

fn save(file: &Path, b: &[u8]) -> Result<(), String> {
    if let Some(d) = file.parent().filter(|d| !d.as_os_str().is_empty()) { std::fs::create_dir_all(d).map_err(|e| e.to_string())? }
    std::fs::write(file, b).map_err(|e| format!("{}: {e}", file.display()))
}

fn track(file: &Path, a: &Args, stem: &str) -> Result<Value, String> {
    let v = media::Video::open(file, 1.0)?;
    let time = |s: &str| -> Option<f64> {
        let n = |s: &str| s.parse::<f64>().ok().filter(|n| *n >= 0.0 && *n < 1e6);
        n(s.strip_prefix('f').unwrap_or(s)).or_else(|| Some(n(s.strip_suffix("ms")?)? * v.fps / 1000.0)).or_else(|| Some(n(s.strip_suffix('s')?)? * v.fps))
    };
    let key = a.at.first().map_or(Ok(0.0), |t| time(t).ok_or("--at takes a frame of the video such as 30, or a time such as 1.5s"))?.round() as i64;
    let region = numbers(a, "box", &[4, 8])?.map(|b| match b[..] {
        [x, y, w, h] => [[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
        _ => std::array::from_fn(|i| [b[i * 2], b[i * 2 + 1]]),
    });
    if let Some(q) = &region && (0..4).any(|i| footage::turn(q, i) < 16.0) {
        return Err("--box needs a width and height of at least 4 pixels, and corners clockwise from the top left".into());
    }
    let model = a.more.get("model").map_or(Ok(if region.is_some() { footage::Model::Similar } else { footage::Model::Plane }), |m| footage::Model::of(m).ok_or("--model takes shift, similar or plane"))?;
    let hide = a.more.get("hide").map(|f| footage::Track::load(Path::new(f))).transpose()?;
    let t = footage::track(&v, key, region, model, hide.as_ref())?;
    let out = a.out.clone().unwrap_or_else(|| PathBuf::from("out").join(format!("{stem}-track.json")));
    if out.extension().is_none_or(|e| e != "json") { return Err("the output must end in .json".into()) }
    save(&out, t.json(model).to_string().as_bytes())?;
    let last = t.way.len() - 1;
    let mut shots = vec![];
    for i in 0..9.min(t.way.len()) {
        let n = if t.way.len() < 9 { i } else { i * last / 8 };
        let b = v.frame((n as f64 + 0.25) / v.fps)?;
        let mut p = draw::Plane { w: v.w, h: v.h, v: media::pixels(&b) };
        let m = t.at(n as f64);
        // For the camera, the middle of the key frame.
        let q = t.region.map(|p| if t.camera { [v.w as f64 / 4.0 + p[0] / 2.0, v.h as f64 / 4.0 + p[1] / 2.0] } else { p }).map(|p| footage::at(&m, p));
        let color = if t.score[n] > 0.0 { [0.0, 1.0, 0.2, 1.0] } else { [1.0, 0.0, 0.0, 1.0] };
        if let Some(mask) = draw::stroke(&[vec![q[0], q[1], q[2], q[3], q[0]]], v.w as f64 / 200.0, draw::Mat::ID, [v.w, v.h]) { draw::paint(&mut p, &mask, &draw::Paint::Flat(color), 1.0, 0) }
        shots.push((n, p));
    }
    let p = check::sheet([v.w, v.h], v.fps, &shots);
    let look = out.with_extension("png");
    render::save_png(&look, p.w, p.h, &render::bytes(&p, false), false)?;
    let mean = t.score.iter().sum::<f64>() / t.score.len() as f64;
    Ok(json!({"ok": true, "file": out, "look": look, "frames": t.way.len(), "fps": t.fps, "key": t.key, "model": model.name(), "score": (mean * 100.0).round() / 100.0, "lost": t.lost()}))
}

fn remove(file: &Path, a: &Args, stem: &str) -> Result<Value, String> {
    let v = media::Video::open(file, 1.0)?;
    let read = |name: &str| a.more.get(name).map(|f| footage::Track::load(Path::new(f)).and_then(|t| if t.size == [v.w, v.h] { Ok(t) } else { Err(format!("{f} belongs to a video of another size")) })).transpose();
    let object = read("track")?.filter(|t| !t.camera).ok_or("remove needs --track with the track of an object; see: schema footage")?;
    let one = |name: &str, d: f64| Ok::<f64, String>(numbers(a, name, &[1])?.map_or(d, |v| v[0].clamp(0.0, 500.0)));
    let (grow, feather) = (one("grow", 6.0)?, one("feather", 6.0)?);
    let camera = match read("camera")? { Some(t) => t, None => footage::track(&v, object.key, None, footage::Model::Plane, Some(&object))? };
    let out = a.out.clone().unwrap_or_else(|| PathBuf::from("out").join(format!("{stem}-clean.mp4")));
    if out.canonicalize().is_ok_and(|o| file.canonicalize().is_ok_and(|f| o == f)) { return Err("the output would replace the video".into()) }
    let job = footage::Removal { object: &object, camera: &camera, grow, feather, copy: numbers(a, "copy", &[2])?.map(|c| [c[0], c[1]]) };
    let mut frames = 0;
    let guessed = render::rewrite(&v, &out, |w| footage::remove(&v, &job, |b| { frames += 1; w(b) }))?;
    Ok(json!({"ok": true, "file": out, "frames": frames, "guessed": (guessed * 100.0).round() / 100.0, "camera_lost": camera.lost()}))
}

fn run(cmd: &str, a: &Args) -> Result<Value, Value> {
    let say = |e: String| json!({"ok": false, "error": e});
    let file = a.file.as_ref().ok_or_else(|| say(format!("{cmd} needs a film file")))?;
    let stem = file.file_stem().and_then(|s| s.to_str()).unwrap_or("film");
    if cmd == "track" { return track(file, a, stem).map_err(say) }
    if cmd == "remove" { return remove(file, a, stem).map_err(say) }
    if let Some(k) = a.more.keys().next() { return Err(say(format!("--{k} belongs to track and remove"))) }
    let f = film::load(file, &a.set, &[]).map_err(|l| json!({"ok": false, "errors": l.iter().map(|i| json!({"at": i.path, "problem": i.msg})).collect::<Vec<_>>()}))?;
    let threads = a.threads.unwrap_or_else(render::cores);
    match cmd {
        "check" => check::run(&f, threads),
        "still" => still(&f, a, stem, threads),
        "model" => model(&f, a, stem),
        _ => (|| {
            let at = |t: &Option<String>, d: usize| t.as_ref().map_or(Ok(d), |t| film::Reader::film_time(&f, t).map(|n| n.round().clamp(0.0, f.frames as f64) as usize));
            let (from, to) = (at(&a.from, 0)?, at(&a.to, f.frames)?);
            if from >= to { return Err("--from must come before --to".into()) }
            let out = a.out.clone().unwrap_or_else(|| PathBuf::from("out").join(format!("{stem}.mp4")));
            render::export(&f, &out, from..to, threads, a.draft)
        })(),
    }.map_err(say)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map_or("help", String::as_str);
    match cmd {
        "help" | "-h" | "--help" => println!("{HELP}"),
        "version" | "-V" | "--version" => println!("bloodshot-rs {}", env!("CARGO_PKG_VERSION")),
        "schema" => if let Err(e) = schema(args.get(1).map(String::as_str)) { return fail(json!({"ok": false, "error": e})) },
        "check" | "still" | "render" | "model" | "track" | "remove" => match parse(&args[1..]).map_err(|e| json!({"ok": false, "error": e})).and_then(|a| run(cmd, &a)) {
            Ok(mut v) => {
                if let used @ 1.. = three::USED.load(std::sync::atomic::Ordering::Relaxed) { v["3d"] = json!(["cpu", "gpu", "gpu and cpu"][used as usize - 1]) }
                println!("{v}");
            }
            Err(v) => return fail(v),
        },
        _ => return fail(json!({"ok": false, "error": format!("unknown command \"{cmd}\"; use schema, check, still, render, model, track or remove")})),
    }
    ExitCode::SUCCESS
}
