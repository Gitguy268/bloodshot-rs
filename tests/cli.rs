//! Runs the real program on good and bad films.
use serde_json::{Value, json};
use std::path::PathBuf;
use std::process::Command;

struct Dir(PathBuf);
impl Dir {
    fn new(name: &str) -> Dir {
        let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Dir(d)
    }
    fn put(&self, name: &str, v: impl AsRef<[u8]>) { std::fs::write(self.0.join(name), v).unwrap() }
    fn read(&self, name: &str) -> Vec<u8> { std::fs::read(self.0.join(name)).unwrap_or_else(|e| panic!("{name}: {e}")) }
    /// Exit code and the JSON answer. Anything else on the way out is a crash.
    fn run(&self, args: &[&str]) -> (bool, Value) {
        let o = Command::new(env!("CARGO_BIN_EXE_bloodshot-rs")).args(args).current_dir(&self.0).output().unwrap();
        let text = String::from_utf8_lossy(&o.stdout);
        assert!(matches!(o.status.code(), Some(0 | 1)), "{args:?} crashed: {}", String::from_utf8_lossy(&o.stderr));
        let v: Value = serde_json::from_str(&text).unwrap_or_else(|_| panic!("{args:?} printed {text}"));
        assert_eq!(v["ok"], o.status.success(), "{args:?} {v}");
        (o.status.success(), v)
    }
    fn good(&self, args: &[&str]) -> Value { let (ok, v) = self.run(args); assert!(ok, "{args:?} {v}"); v }
    fn bad(&self, args: &[&str], word: &str) { let (ok, v) = self.run(args); assert!(!ok && v.to_string().contains(word), "{args:?} should say {word:?}: {v}") }
}

fn film(media: Value, clips: Value) -> String {
    json!({"version": 1, "rate": 30, "size": [320, 180], "bpm": 120, "shutter_deg": 180, "shutter_samples": 4, "media": media, "clips": clips}).to_string()
}

fn busy() -> String {
    film(
        json!({
            "back": {"type": "gradient", "from": "#203040", "to": "#806040", "angle": 30},
            "word": {"type": "text", "text": "Hello", "size": 60, "animator": {"ty": 40, "opacity": 0, "selector": {"shape": "ramp_up", "end": 0.5, "offset": [{"at": 0, "value": -0.5}, {"at": 12, "value": 1}]}}},
            "dust": {"type": "particles", "rate": 200, "seed": 4, "speed_random": 0.5, "size": [3, 5, 0]},
            "ball": {"type": "scene3d", "spp": 4, "bounces": 3, "sky": "#FFFFFF", "camera": {"eye": [0, 1, 4]}, "lights": [{"type": "sphere", "pos": [2, 3, 2], "size": [0.4, 1], "power": 30}],
                "materials": {"gold": {"color": "#E0A030", "metallic": 1, "roughness": 0.3}, "glass": {"transmission": 1, "roughness": 0}},
                "objects": [{"material": "gold", "pos": [{"at": 0, "value": [-0.6, 0, 0]}, {"at": 20, "value": [0.2, 0, 0]}], "mesh": {"type": "sphere", "segments": 24}}, {"material": "glass", "pos": [0.8, 0, 0], "mesh": {"type": "box", "bevel": 0.1}}]},
            "all": {"type": "adjustment"},
            "note": {"type": "synth", "notes": [{"kind": "bell", "at": "b1"}, {"kind": "kick", "at": 0}]}
        }),
        json!([
            {"id": "back", "src": "back", "track": 0, "duration": 24},
            {"id": "ball", "src": "ball", "track": 1, "duration": 24},
            {"id": "dust", "src": "dust", "track": 2, "duration": 24, "blend": "add"},
            {"id": "word", "src": "word", "track": 3, "at": 4, "duration": 20, "transition": {"type": "push", "duration": 6, "direction": "up"}, "effects": [{"type": "glow", "radius": 12}]},
            {"id": "grain", "src": "all", "track": 4, "duration": 24, "effects": [{"type": "film_grain"}]},
            {"id": "note", "src": "note", "track": 5, "duration": 24}
        ]),
    )
}

#[test]
fn frames_do_not_depend_on_order_or_threads() {
    let d = Dir::new("order");
    d.put("f.json", busy());
    d.good(&["render", "f.json", "--threads", "1", "-o", "one/a.png"]);
    d.good(&["render", "f.json", "--threads", "10", "-o", "ten/a.png"]);
    d.good(&["still", "f.json", "--at", "20,13,7,2", "--threads", "3", "-o", "back/a.png"]);
    d.good(&["still", "f.json", "--at", "13", "--threads", "10", "-o", "alone.png"]);
    for n in 0..24 { assert_eq!(d.read(&format!("one/a-{n:05}.png")), d.read(&format!("ten/a-{n:05}.png")), "frame {n}") }
    for n in [2, 7, 13, 20] { assert_eq!(d.read(&format!("one/a-{n:05}.png")), d.read(&format!("back/a-f{n}.png")), "frame {n}") }
    assert_eq!(d.read("one/a-00013.png"), d.read("alone.png"));
    assert_ne!(d.read("one/a-00013.png"), d.read("one/a-00014.png"));
}

fn pixels(b: Vec<u8>) -> Vec<u8> {
    let mut r = png::Decoder::new(std::io::Cursor::new(b)).read_info().unwrap();
    let mut b = vec![0; r.output_buffer_size().unwrap()];
    r.next_frame(&mut b).unwrap();
    b
}
fn difference(a: &[u8], b: &[u8]) -> f64 { a.iter().zip(b).map(|(a, b)| a.abs_diff(*b) as f64).sum::<f64>() / a.len() as f64 }

/// Every material, light and pattern on both tracers. Without a usable GPU both runs use the CPU.
#[test]
fn the_gpu_draws_what_the_cpu_draws() {
    let d = Dir::new("gpu");
    let chart = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/pictures/chart.png");
    let turn = |a: Value, b: Value| json!([{"at": 0, "value": a}, {"at": 4, "value": b}]);
    let ball = |m: &str, x: f64, z: f64| json!({"material": m, "pos": [x, 0, z], "mesh": {"type": "sphere", "segments": 32}});
    d.put("f.json", json!({"version": 1, "rate": 30, "size": [320, 180], "shutter_deg": 360, "media": {"s": {
        "type": "scene3d", "spp": 200, "denoise": 0, "wind": [3, 0, 0],
        "smoke": {"pos": [0, 1.2, -1], "size": [4, 2, 1], "cells": 24, "density": 5, "fire": 6, "color": "#C0A0FF", "sources": [{"pos": [0, 0.6, -1], "radius": 0.4}, {"pos": [1.5, 1.2, -1], "radius": 0.3}]}, "sky": "#304060", "sky_top": "#90A0C0", "sky_gain": 0.4, "sky_visible": true,
        "camera": {"eye": [0.4, 2.2, 5], "aperture": 0.03, "roll": 3},
        "lights": [{"type": "area", "pos": [-3, 4, 2], "power": 12, "visible": true}, {"type": "sphere", "pos": [2.6, 2.2, -1], "size": [0.25, 1], "power": 40, "visible": true}, {"type": "sun", "pos": [2, 5, 4], "power": 0.8, "angle": 2}],
        "materials": {
            "checker": {"color2": "#A02010", "pattern": "checker", "pattern_scale": 0.2}, "noise": {"color2": "#2040C0", "pattern": "noise", "bump": 0.5, "clearcoat": 0.8},
            "stripes": {"color2": "#402010", "pattern": "stripes", "pattern_scale": 0.2}, "photo": {"pattern": "image", "image": chart},
            "glass": {"color": "#C0F0D0", "transmission": 1, "roughness": 0}, "frosted": {"transmission": 1, "roughness": 0.3},
            "gold": {"color": "#E0A030", "metallic": 1, "roughness": 0.2}, "lamp": {"emission": "#FF8040", "emission_gain": 3}
        },
        "objects": [
            {"pos": [0, -0.5, 0], "mesh": {"type": "plane", "size": [12, 1, 12]}},
            {"material": "checker", "pos": turn(json!([-2.5, 0, 0]), json!([-1.7, 0.4, 0])), "rot": turn(json!([0, 0, 0]), json!([90, 60, 0])), "scale": [-0.7, 0.8, 0.9], "mesh": {"type": "box"}},
            {"material": "gold", "pos": [0, 1.4, 0.4], "rot": [60, 0, 0], "mesh": {"type": "plane", "size": [1, 1, 0.6]}, "cloth": {"cells": 12, "pins": ["-z"]}},
            ball("noise", -1.0, 0.0), ball("stripes", 0.2, 0.0), ball("photo", 1.4, 0.0), ball("glass", -1.6, 1.3), ball("frosted", -0.4, 1.3), ball("gold", 0.8, 1.3), ball("lamp", 2.0, 1.3)
        ]}}, "clips": [{"id": "a", "src": "s", "duration": 5}]}).to_string());
    let one = d.good(&["still", "f.json", "--at", "2", "-o", "gpu.png"]);
    let two = d.good(&["still", "f.json", "--at", "2", "--cpu", "-o", "cpu.png"]);
    assert_eq!(two["3d"], "cpu");
    if std::env::var_os("NEED_GPU").is_some() { assert_eq!(one["3d"], "gpu") }
    let off = difference(&pixels(d.read("gpu.png")), &pixels(d.read("cpu.png")));
    println!("{} against cpu: mean difference {off:.4}", one["3d"]);
    assert!(off < 0.05, "{off}");
}

#[test]
fn bad_films_get_an_answer() {
    let d = Dir::new("bad");
    let solid = |extra: Value| { let mut c = json!({"id": "a", "src": "s", "duration": 10}); c.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone()); film(json!({"s": {"type": "solid"}}), json!([c])) };
    let media = |m: Value| film(json!({"s": m}), json!([{"id": "a", "src": "s", "duration": 10}]));
    let cases = [
        ("broken", "{\"version\": 1,".to_string(), "line"), ("empty", String::new(), "line"), ("list", "[]".into(), ""),
        ("version", json!({"version": 2, "size": [320, 180]}).to_string(), "version"),
        ("huge", json!({"version": 1, "size": [99999, 99999], "clips": []}).to_string(), "size"),
        ("odd", json!({"version": 1, "size": [321, 181], "clips": []}).to_string(), "even"),
        ("field", solid(json!({"opasity": 1})), "opacity"), ("source", solid(json!({"src": "t"})), "t"),
        ("long", solid(json!({"duration": 1e12})), "duration"), ("nan", solid(json!({"rect": [0, 0, -5, 10]})), "rect"),
        ("time", solid(json!({"at": "@nowhere"})), "nowhere"), ("group", solid(json!({"parent": "ghost"})), "ghost"),
        ("matte", solid(json!({"matte": {"clip": "a", "mode": "alpha"}})), "use itself"),
        ("effect", solid(json!({"effects": [{"type": "sparkle"}]})), "sparkle"),
        ("image", media(json!({"type": "image", "path": "missing.png"})), "missing.png"),
        ("video", media(json!({"type": "video", "path": "-i.mp4"})), "-i.mp4"),
        ("junk", media(json!({"type": "image", "path": "junk.png"})), "junk.png"),
        ("glb", media(json!({"type": "scene3d", "sky": "#FFFFFF", "camera": {"eye": [0, 0, 3]}, "objects": [{"mesh": {"type": "file", "path": "junk.glb"}}]})), ".glb"),
        ("obj", media(json!({"type": "scene3d", "sky": "#FFFFFF", "camera": {"eye": [0, 0, 3]}, "objects": [{"mesh": {"type": "file", "path": "bad.obj"}}]})), "line 2"),
        ("font", media(json!({"type": "text", "text": "x", "font": "junk.ttf"})), "cannot read font"),
        ("lut", solid(json!({"effects": [{"type": "lut", "src": "big.cube", "space": "srgb"}]})), "LUT_3D_SIZE"),
        ("dust", media(json!({"type": "particles", "rate": 100000, "life_ms": 3600000})), "particles"),
        ("dark", media(json!({"type": "scene3d", "camera": {"eye": [0, 0, 3]}, "objects": [{"mesh": {"type": "box"}}]})), "dark"),
        ("self", media(json!({"type": "comp", "path": "self.json"})), "itself"),
        ("deep", "[".repeat(100_000), ""),
    ];
    for f in ["junk.png", "junk.glb", "junk.ttf"] { d.put(f, b"glTF\x02\0\0\0\xff\xff\xff\xff\xff\xff\xff\xffJSON{}") }
    d.put("bad.obj", "v 0 0 0\nf 1 2 99999999\n");
    d.put("big.cube", "LUT_3D_SIZE 4000000000\n0 0 0\n");
    let quiet: Vec<&str> = cases.iter().filter_map(|(name, text, word)| {
        let file = format!("{name}.json");
        d.put(&file, text);
        let (ok, v) = d.run(&["check", &file]);
        println!("{name:8} {v}");
        (ok || !v.to_string().contains(word)).then_some(*name)
    }).collect();
    assert!(quiet.is_empty(), "wrong answer for {quiet:?}");
}

#[test]
fn bad_commands_get_an_answer() {
    let d = Dir::new("commands");
    d.put("f.json", busy());
    d.put("-dash.json", busy());
    d.put("keep.mp4", "mine");
    d.bad(&["check"], "file");
    d.bad(&["check", "none.json"], "none.json");
    d.bad(&["dance"], "dance");
    d.bad(&["schema", "tekst"], "text");
    d.bad(&["check", "f.json", "--loud"], "--loud");
    d.bad(&["still", "f.json", "--at", "400"], "400");
    d.bad(&["still", "f.json", "--at", "@x"], "x");
    d.bad(&["still", "f.json", "--set", "media.word.size=9999"], "size");
    d.bad(&["still", "f.json", "--set", "media.wrd.size=9"], "wrd");
    d.bad(&["render", "f.json", "-o", "x.exe"], ".mp4");
    d.bad(&["render", "f.json", "--from", "9", "--to", "3"], "--from");
    d.bad(&["render", "f.json", "--set", "size=[0,0]", "-o", "keep.mp4"], "size");
    assert_eq!(d.read("keep.mp4"), b"mine");
    d.good(&["still", "-dash.json", "--at", "3", "--set", "media.word.text=Bye", "-o", "-dash.png"]);
    d.good(&["model", "f.json", "-o", "ball.glb"]);
    d.put("again.json", film(json!({"s": {"type": "scene3d", "spp": 1, "sky": "#FFFFFF", "camera": {"eye": [0, 0, 3]}, "objects": [{"mesh": {"type": "file", "path": "ball.glb"}}]}}), json!([{"id": "a", "src": "s", "duration": 2}])));
    let v = d.good(&["model", "again.json", "-o", "again.glb"]);
    assert!(v["triangles"].as_u64().unwrap() > 1000);
}

fn probe(d: &Dir, file: &str) -> Value {
    let o = Command::new("ffprobe").args(["-v", "error", "-count_frames", "-show_streams", "-of", "json", file]).current_dir(&d.0).output().unwrap();
    serde_json::from_slice(&o.stdout).unwrap()
}

/// Loudness as ffmpeg measures it.
fn ebur128(d: &Dir, file: &str) -> f64 {
    let o = Command::new("ffmpeg").args(["-hide_banner", "-nostdin", "-i", file, "-af", "ebur128=framelog=quiet", "-f", "null", "-"]).current_dir(&d.0).output().unwrap();
    let t = String::from_utf8_lossy(&o.stderr).to_string();
    t.rsplit("I:").next().unwrap().split_whitespace().next().unwrap().parse().unwrap()
}

#[test]
fn films_go_out_and_come_back_in() {
    let d = Dir::new("video");
    d.put("f.json", busy());
    let v = d.good(&["render", "f.json", "--set", "master.lufs=-20", "--set", "background=#00000000", "-o", "a.mov"]);
    assert_eq!(v["frames"], 24);
    d.good(&["render", "f.json", "-o", "a.gif"]);
    d.good(&["render", "f.json", "--from", "6", "--to", "18", "-o", "a.wav"]);
    assert_eq!(d.read("a.wav").len(), 48000 * 12 / 30 * 8 + 44);
    // The film as a clip: half speed, backwards, cut, with its own sound ducked under a tone.
    d.put("g.json", film(
        json!({"v": "a.mov", "a": {"type": "audio", "path": "a.wav"}, "t": {"type": "synth", "notes": [{"kind": "pad", "dur": "2s"}]}, "nest": {"type": "comp", "path": "f.json"}}),
        json!([
            {"id": "v", "src": "v", "track": 0, "at": 0, "duration": 40, "speed": "1/2"},
            {"id": "back", "src": "v", "track": 1, "at": 40, "in": 23, "duration": 20, "speed": -1, "audio": false},
            {"id": "a", "src": "a", "track": 2, "at": 0, "duration": 12, "fade_in": 4, "duck": {"by": "t", "db": -9}, "reverb": 0.3},
            {"id": "t", "src": "t", "track": 3, "at": 0, "duration": 60, "pan": [{"at": 0, "value": -1}, {"at": 60, "value": 1}]},
            {"id": "nest", "src": "nest", "track": 4, "at": 10, "duration": 24, "rect": [200, 10, 100, 60], "transition": {"type": "zoom", "duration": 8}}
        ]),
    ));
    for lufs in ["-14", "-23"] {
        let v = d.good(&["render", "g.json", "--set", &format!("master.lufs={lufs}"), "-o", "b.wav"]);
        assert!((v["lufs"].as_f64().unwrap() - ebur128(&d, "b.wav")).abs() <= 0.11, "{v} {}", ebur128(&d, "b.wav"));
    }
    d.good(&["render", "g.json", "-o", "b.mp4"]);
    let p = probe(&d, "b.mp4");
    let s = &p["streams"][0];
    assert_eq!((&s["codec_name"], &s["width"], &s["nb_read_frames"], &s["color_space"]), (&json!("h264"), &json!(320), &json!("60"), &json!("bt709")), "{p}");
    assert_eq!(p["streams"][1]["codec_name"], "aac");
    // Frame 20 at half speed shows frame 10 of the source.
    d.put("cut.json", film(json!({"v": "a.mov"}), json!([{"id": "v", "src": "v", "duration": 40, "speed": "1/2"}])));
    let a = d.good(&["still", "cut.json", "--at", "20,2", "-o", "x.png"]);
    assert_eq!(a["pictures"].as_array().unwrap().len(), 2);
    let near = |a: &str, b: &str| difference(&pixels(d.read(a)), &pixels(d.read(b)));
    d.good(&["still", "f.json", "--at", "10", "-o", "y.png"]);
    assert!(near("x-f20.png", "y.png") < 1.5, "{}", near("x-f20.png", "y.png"));
    assert!(std::fs::read_dir(&d.0).unwrap().all(|f| !f.unwrap().file_name().to_string_lossy().starts_with(".bloodshot")));
}
