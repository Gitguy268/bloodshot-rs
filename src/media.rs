//! Pictures and video frames. PNG is read here; everything else goes through ffmpeg.
use crate::draw::{Plane, Px, mips};
use crate::film::{read_limited, srgb_decode};
use std::collections::VecDeque;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex, PoisonError};

const MAX_PIXELS: usize = 100_000_000;

fn tool(name: &str) -> Command {
    let mut c = Command::new(name);
    c.stdin(Stdio::null()).stderr(Stdio::null());
    c
}

/// ffmpeg reads only local files, and `file:` keeps a path from being taken for an option or a URL.
pub fn input(c: &mut Command, file: &Path) {
    let mut p = std::ffi::OsString::from("file:");
    p.push(file);
    c.args(["-protocol_whitelist", "file,pipe", "-i"]).arg(p);
}

pub fn ffmpeg() -> Command {
    let mut c = tool("ffmpeg");
    c.args(["-hide_banner", "-loglevel", "error", "-nostdin"]);
    c
}

pub fn missing(e: std::io::Error) -> String {
    if e.kind() == std::io::ErrorKind::NotFound { "ffmpeg is not installed; it is needed for video, sound files and JPEG".into() } else { format!("ffmpeg: {e}") }
}

pub fn pixels(b: &[u8]) -> Vec<Px> {
    let lut: [f32; 256] = std::array::from_fn(|i| srgb_decode(i as f32 / 255.0));
    b.chunks_exact(4).map(|c| {
        let a = c[3] as f32 / 255.0;
        [lut[c[0] as usize] * a, lut[c[1] as usize] * a, lut[c[2] as usize] * a, a]
    }).collect()
}

fn png(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    let mut d = png::Decoder::new_with_limits(std::io::Cursor::new(bytes), png::Limits { bytes: MAX_PIXELS * 8 });
    d.set_transformations(png::Transformations::normalize_to_color8() | png::Transformations::ALPHA);
    let mut r = d.read_info().map_err(|e| e.to_string())?;
    let (w, h) = (r.info().width as usize, r.info().height as usize);
    if w * h > MAX_PIXELS { return Err("image has more than 100 million pixels".into()) }
    let mut buf = vec![0; r.output_buffer_size().ok_or("image is too large")?];
    let info = r.next_frame(&mut buf).map_err(|e| e.to_string())?;
    buf.truncate(info.buffer_size());
    let rgba = match info.color_type {
        png::ColorType::Rgba => buf,
        png::ColorType::GrayscaleAlpha => buf.chunks_exact(2).flat_map(|c| [c[0], c[0], c[0], c[1]]).collect(),
        c => return Err(format!("unexpected PNG colors {c:?}")),
    };
    Ok((w, h, rgba))
}

fn first_frame(file: &Path) -> Result<(usize, usize, Vec<u8>), String> {
    let mut c = ffmpeg();
    input(&mut c, file);
    let out = c.args(["-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "-pix_fmt", "rgba", "-"]).stderr(Stdio::piped()).output().map_err(missing)?;
    png(&out.stdout).map_err(|_| format!("cannot read a picture from {}: {}", file.display(), String::from_utf8_lossy(&out.stderr).lines().last().unwrap_or("no video stream")))
}

pub fn image(file: &Path) -> Result<Vec<Plane>, String> {
    let bytes = read_limited(file)?;
    let (w, h, v) = if bytes.starts_with(b"\x89PNG") { png(&bytes).map_err(|e| format!("{}: {e}", file.display()))? } else { first_frame(file)? };
    Ok(mips(Plane { w, h, v: pixels(&v) }, 12))
}

#[derive(Default)]
struct Stream {
    run: Option<(Child, ChildStdout)>,
    next: i64,
    end: Option<i64>,
    ready: VecDeque<(i64, Arc<Vec<u8>>)>,
}

impl Drop for Stream {
    fn drop(&mut self) {
        if let Some((mut c, _)) = self.run.take() { let _ = c.kill(); let _ = c.wait(); }
    }
}

pub struct Video { pub file: PathBuf, pub w: usize, pub h: usize, pub fps: f64, pub seconds: f64, film: f64, s: Mutex<Stream> }

/// Frames kept around, so threads that render neighboring frames share one decoder.
const KEEP: usize = 32;

impl Video {
    pub fn open(file: &Path, film: f64) -> Result<Video, String> {
        let mut c = tool("ffprobe");
        c.args(["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate:format=duration", "-of", "json"]);
        input(&mut c, file);
        let out = c.output().map_err(missing)?;
        let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap_or_default();
        let rate = v["streams"][0]["avg_frame_rate"].as_str().and_then(|s| s.split_once('/')).and_then(|(a, b)| Some(a.parse::<f64>().ok()? / b.parse::<f64>().ok()?));
        let fps = rate.filter(|r| r.is_finite() && *r > 0.0).unwrap_or(film).min(240.0);
        let seconds = v["format"]["duration"].as_str().and_then(|s| s.parse().ok()).unwrap_or(f64::MAX);
        let (w, h, _) = first_frame(file)?;
        Ok(Video { file: file.into(), w, h, fps, seconds, film, s: Mutex::default() })
    }

    fn start(&self, from: i64, size: [usize; 2], format: &str) -> Result<(Child, ChildStdout), String> {
        let mut c = ffmpeg();
        if from > 0 { c.args(["-ss", &format!("{:.6}", (from as f64 - 0.5) / self.fps)]); }
        input(&mut c, &self.file);
        c.args(["-map", "0:v:0", "-vf", &format!("fps={},scale={}:{}", self.fps, size[0], size[1]), "-f", "rawvideo", "-pix_fmt", format, "-"]);
        let mut child = c.stdout(Stdio::piped()).spawn().map_err(missing)?;
        let out = child.stdout.take().ok_or("ffmpeg gave no output")?;
        Ok((child, out))
    }

    /// Hands every frame from `from` up to `to` or the end to `f`, as `gray` or `rgba` bytes.
    pub fn each(&self, from: i64, to: i64, size: [usize; 2], format: &str, mut f: impl FnMut(i64, &[u8]) -> Result<(), String>) -> Result<(), String> {
        let mut s = Stream::default();
        s.run = Some(self.start(from, size, format)?);
        let mut buf = vec![0; size[0] * size[1] * if format == "gray" { 1 } else { 4 }];
        for n in from..to {
            let Some((_, out)) = &mut s.run else { break };
            if out.read_exact(&mut buf).is_err() {
                if n == 0 { return Err(format!("ffmpeg cannot decode {}", self.file.display())) }
                break;
            }
            f(n, &buf)?;
        }
        Ok(())
    }

    /// The number of the picture that is shown at a source position in film frames.
    pub fn number(&self, source: f64) -> f64 { (source / self.film * self.fps + 1e-6).floor().max(0.0) }

    /// The picture at a source position in film frames. Past either end it holds the last picture.
    pub fn frame(&self, source: f64) -> Result<Arc<Vec<u8>>, String> {
        let mut want = self.number(source) as i64;
        let mut s = self.s.lock().unwrap_or_else(PoisonError::into_inner);
        for _ in 0..4 {
            if let Some(end) = s.end { want = want.min(end - 1).max(0) }
            if let Some((_, f)) = s.ready.iter().find(|(n, _)| *n == want) { return Ok(f.clone()) }
            if s.run.is_none() || want < s.next || want > s.next + 90 {
                let end = s.end;
                *s = Stream::default();
                (s.end, s.next) = (end, (want - 12).max(0));
                s.run = Some(self.start(s.next, [self.w, self.h], "rgba")?);
            }
            while s.next <= want {
                let mut buf = vec![0; self.w * self.h * 4];
                let Some((_, out)) = &mut s.run else { break };
                if out.read_exact(&mut buf).is_err() {
                    if s.next == 0 { return Err(format!("ffmpeg cannot decode {}", self.file.display())) }
                    // A start past the end gives nothing, so step back and learn where it is.
                    s.end = Some(if s.ready.is_empty() { (s.next - 12).max(1) } else { s.next });
                    s.run = None;
                    break;
                }
                let n = s.next;
                s.ready.push_back((n, Arc::new(buf)));
                if s.ready.len() > KEEP { s.ready.pop_front(); }
                s.next += 1;
            }
        }
        Err(format!("cannot reach frame {want} of {}", self.file.display()))
    }
}
