//! Runs frames on all cores and hands them to ffmpeg in order.
use crate::comp::Renderer;
use crate::draw::Plane;
use crate::film::Film;
use crate::media::{ffmpeg, missing};
use crate::{audio, fx};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, PoisonError};

pub fn cores() -> usize { std::thread::available_parallelism().map_or(4, |n| n.get()) }

/// Runs `work` on every frame in parallel and `done` on the results in order.
/// Threads are split between frames first, then inside 3D pictures.
pub fn frames<T: Send>(film: &Film, list: &[usize], threads: usize, draft: bool, work: impl Fn(Plane) -> T + Sync, mut done: impl FnMut(usize, T) -> Result<(), String>) -> Result<(), String> {
    // Each frame in flight takes a few float pictures, so very large films use fewer at a time.
    let room = (800_000_000 / (film.size[0] * film.size[1] * 16 * 4)).max(1);
    let n = threads.min(list.len()).min(room).max(1);
    let r = Renderer::new(film, (threads / n).max(1), draft);
    let next = AtomicUsize::new(0);
    // Finished frames, and how many the writer has taken.
    let state: Mutex<(BTreeMap<usize, Result<T, String>>, usize)> = Mutex::default();
    let wake = Condvar::new();
    let lock = || state.lock().unwrap_or_else(PoisonError::into_inner);
    std::thread::scope(|s| {
        for _ in 0..n {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= list.len() { break }
                // Stay close to the writer so finished frames do not pile up.
                drop(wake.wait_while(lock(), |b| i > b.1.saturating_add(n)).unwrap_or_else(PoisonError::into_inner));
                if lock().1 == usize::MAX { break }
                let p = r.frame(list[i] as f64).map(&work);
                lock().0.insert(i, p);
                wake.notify_all();
            });
        }
        for (i, f) in list.iter().enumerate() {
            let mut b = wake.wait_while(lock(), |b| !b.0.contains_key(&i)).unwrap_or_else(PoisonError::into_inner);
            let p = b.0.remove(&i);
            b.1 = i + 1;
            drop(b);
            wake.notify_all();
            if let Err(e) = p.unwrap_or_else(|| Err("a frame is missing".into())).and_then(|p| done(*f, p)) {
                lock().1 = usize::MAX;
                wake.notify_all();
                return Err(e);
            }
        }
        Ok(())
    })
}

pub fn clear(film: &Film) -> bool { film.background.is_some_and(|c| c[3] < 1.0) }

pub fn bytes(p: &Plane, alpha: bool) -> Vec<u8> {
    let n = if alpha { 4 } else { 3 };
    let mut b = vec![0; p.w * p.h * n];
    fx::encode(p, &mut b, n);
    b
}

pub fn save_png(file: &Path, w: usize, h: usize, b: &[u8], alpha: bool) -> Result<(), String> {
    let fail = |e: &dyn std::fmt::Display| format!("{}: {e}", file.display());
    if let Some(d) = file.parent().filter(|d| !d.as_os_str().is_empty()) { std::fs::create_dir_all(d).map_err(|e| fail(&e))? }
    let f = std::fs::File::create(file).map_err(|e| fail(&e))?;
    let mut e = png::Encoder::new(std::io::BufWriter::new(f), w as u32, h as u32);
    e.set_color(if alpha { png::ColorType::Rgba } else { png::ColorType::Rgb });
    e.set_compression(png::Compression::Fast);
    e.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    e.write_header().and_then(|mut w| w.write_image_data(b)).map_err(|e| fail(&e))
}

/// Deletes temporary files, also when a render fails.
pub struct Temp(pub PathBuf);
impl Drop for Temp { fn drop(&mut self) { let _ = std::fs::remove_file(&self.0); } }

pub fn export(film: &Film, out: &Path, range: std::ops::Range<usize>, threads: usize, draft: bool) -> Result<serde_json::Value, String> {
    let ext = out.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    if !["mp4", "mov", "gif", "png", "wav"].contains(&ext.as_str()) { return Err("the output must end in .mp4, .mov, .gif, .png (numbered files) or .wav".into()) }
    let same = |p: &Path| p.canonicalize().ok().is_some_and(|p| out.canonicalize().ok() == Some(p));
    if film.media.iter().any(|m| m.p.get("path").is_some() && same(&film.base.join(m.p.s("path")))) { return Err("the output would replace a file that the film uses".into()) }
    if let Some(d) = out.parent().filter(|d| !d.as_os_str().is_empty()) { std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))? }
    let start = std::time::Instant::now();
    let list: Vec<usize> = range.clone().collect();
    let fps = film.fps.0 / film.fps.1;
    let alpha = clear(film) && (ext == "png" || ext == "mov");
    let report = |sound: Option<f64>| serde_json::json!({
        "ok": true, "file": out, "frames": list.len(), "seconds": (list.len() as f64 / fps * 1000.0).round() / 1000.0,
        "size": film.size, "fps": fps, "lufs": sound.map(|l| (l * 10.0).round() / 10.0), "took_s": (start.elapsed().as_secs_f64() * 10.0).round() / 10.0,
    });
    if ext == "png" {
        let stem = out.file_stem().and_then(|s| s.to_str()).unwrap_or("frame").to_string();
        frames(film, &list, threads, draft, |p| bytes(&p, alpha), |n, b| save_png(&out.with_file_name(format!("{stem}-{n:05}.png")), film.size[0], film.size[1], &b, alpha))?;
        return Ok(report(None));
    }
    let mut sound = if ext == "gif" { vec![] } else { audio::master(film)? };
    let cut = |f: usize| (f as f64 / fps * audio::RATE).round() as usize;
    if !sound.is_empty() { sound = sound[cut(range.start).min(sound.len())..cut(range.end).min(sound.len())].to_vec() }
    let level = audio::loudness(&sound);
    // Written next to the target and renamed at the end, so a failed render never leaves half a film.
    let id = std::process::id();
    let part = Temp(out.with_file_name(format!(".bloodshot-{id}.{ext}")));
    let wav = Temp(out.with_file_name(format!(".bloodshot-{id}.sound")));
    let write = |p: &Path, b: &[u8]| std::fs::write(p, b).map_err(|e| format!("{}: {e}", p.display()));
    if ext == "wav" {
        if sound.is_empty() { return Err("the film has no sound".into()) }
        write(&part.0, &audio::wav(&sound))?;
    } else {
        let file = |p: &Path| { let mut s = std::ffi::OsString::from("file:"); s.push(p); s };
        let mut c = ffmpeg();
        c.args(["-y", "-f", "rawvideo", "-pix_fmt", if alpha { "rgba" } else { "rgb24" }, "-s", &format!("{}x{}", film.size[0], film.size[1])]);
        c.args(["-framerate", &format!("{}/{}", film.fps.0, film.fps.1), "-i", "pipe:0"]);
        if !sound.is_empty() {
            write(&wav.0, &audio::wav(&sound))?;
            c.args(["-f", "wav", "-i"]).arg(file(&wav.0));
        }
        let tags = ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv"];
        match ext.as_str() {
            "mp4" => { c.args(["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-crf", if draft { "26" } else { "16" }, "-preset", if draft { "veryfast" } else { "medium" }]).args(tags).args(["-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart"]); }
            "mov" => { c.args(["-vf", &format!("scale=out_color_matrix=bt709:out_range=tv,format={}", if alpha { "yuva444p10le" } else { "yuv422p10le" }), "-c:v", "prores_ks", "-profile:v", if alpha { "4" } else { "3" }]).args(tags).args(["-c:a", "pcm_s24le"]); }
            _ => { c.args(["-vf", "split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=sierra2_4a", "-loop", "0"]); }
        }
        let mut child = c.arg(file(&part.0)).stdin(Stdio::piped()).stderr(Stdio::piped()).spawn().map_err(missing)?;
        let mut pipe = child.stdin.take().ok_or("ffmpeg takes no input")?;
        // ffmpeg logs only errors, which fit in the pipe while frames are written.
        let run = frames(film, &list, threads, draft, |p| bytes(&p, alpha), |_, b| pipe.write_all(&b).map_err(|_| String::new()));
        drop(pipe);
        if run.as_ref().is_err_and(|e| !e.is_empty()) { let _ = child.kill(); }
        let end = child.wait_with_output().map_err(|e| e.to_string())?;
        run.and(if end.status.success() { Ok(()) } else { Err(String::new()) })
            .map_err(|e| if e.is_empty() { format!("ffmpeg: {}", String::from_utf8_lossy(&end.stderr).trim()) } else { e })?;
    }
    std::fs::rename(&part.0, out).map_err(|e| format!("{}: {e}", out.display()))?;
    Ok(report(level))
}

/// Writes `v` again as H.264 with its own sound; `make` hands over the frames as `rgba`.
pub fn rewrite<T>(v: &crate::media::Video, out: &Path, make: impl FnOnce(&mut dyn FnMut(&[u8]) -> Result<(), String>) -> Result<T, String>) -> Result<T, String> {
    if out.extension().is_none_or(|e| e != "mp4") { return Err("the output must end in .mp4".into()) }
    if let Some(d) = out.parent().filter(|d| !d.as_os_str().is_empty()) { std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))? }
    let part = Temp(out.with_file_name(format!(".bloodshot-{}.mp4", std::process::id())));
    let mut c = ffmpeg();
    c.args(["-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", &format!("{}x{}", v.w, v.h), "-framerate", &v.fps.to_string(), "-i", "pipe:0"]);
    crate::media::input(&mut c, &v.file);
    c.args(["-map", "0:v", "-map", "1:a?", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-crf", "12", "-preset", "fast"]);
    c.args(["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv", "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart"]);
    let mut name = std::ffi::OsString::from("file:");
    name.push(&part.0);
    let mut child = c.arg(name).stdin(Stdio::piped()).stderr(Stdio::piped()).spawn().map_err(missing)?;
    let mut pipe = child.stdin.take().ok_or("ffmpeg takes no input")?;
    let run = make(&mut |b| pipe.write_all(b).map_err(|_| String::new()));
    drop(pipe);
    if run.as_ref().is_err_and(|e| !e.is_empty()) { let _ = child.kill(); }
    let end = child.wait_with_output().map_err(|e| e.to_string())?;
    let run = run.map_err(|e| if e.is_empty() { format!("ffmpeg: {}", String::from_utf8_lossy(&end.stderr).trim()) } else { e })?;
    if !end.status.success() { return Err(format!("ffmpeg: {}", String::from_utf8_lossy(&end.stderr).trim())) }
    std::fs::rename(&part.0, out).map_err(|e| format!("{}: {e}", out.display()))?;
    Ok(run)
}
