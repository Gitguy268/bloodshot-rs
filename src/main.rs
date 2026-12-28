use bloodshot_rs::{check, film, mesh, render, three};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const HELP: &str = "bloodshot-rs: films from one JSON file, made for AI agents

  schema [topic]            the film format, one topic at a time; start with: schema film
  check  film.json          errors, then problems you would see or hear
  still  film.json --at 30,1.5s,@hit   PNG pictures; --sheet [count] puts them on one page
  render film.json -o out.mp4          also .mov .gif .wav, and .png for numbered files
  model  film.json --at 0 -o out.glb   the film's scene3d objects as a 3D file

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
struct Args { file: Option<PathBuf>, at: Vec<String>, sheet: Option<usize>, out: Option<PathBuf>, set: Vec<String>, from: Option<String>, to: Option<String>, draft: bool, threads: Option<usize> }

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
        let p = check::sheet(f, &shots);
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

fn run(cmd: &str, a: &Args) -> Result<Value, Value> {
    let say = |e: String| json!({"ok": false, "error": e});
    let file = a.file.as_ref().ok_or_else(|| say(format!("{cmd} needs a film file")))?;
    let f = film::load(file, &a.set, &[]).map_err(|l| json!({"ok": false, "errors": l.iter().map(|i| json!({"at": i.path, "problem": i.msg})).collect::<Vec<_>>()}))?;
    let threads = a.threads.unwrap_or_else(render::cores);
    let stem = file.file_stem().and_then(|s| s.to_str()).unwrap_or("film");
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
        "check" | "still" | "render" | "model" => match parse(&args[1..]).map_err(|e| json!({"ok": false, "error": e})).and_then(|a| run(cmd, &a)) {
            Ok(mut v) => {
                if let used @ 1.. = three::USED.load(std::sync::atomic::Ordering::Relaxed) { v["3d"] = json!(["cpu", "gpu", "gpu and cpu"][used as usize - 1]) }
                println!("{v}");
            }
            Err(v) => return fail(v),
        },
        _ => return fail(json!({"ok": false, "error": format!("unknown command \"{cmd}\"; use schema, check, still, render or model")})),
    }
    ExitCode::SUCCESS
}
