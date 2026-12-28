//! Compares our frames with Bloodshot's own approved pictures (MIT, see NOTICE).
use bloodshot_rs::{comp::Renderer, film, fx};
use std::path::{Path, PathBuf};

fn read(p: &Path) -> (usize, usize, Vec<u8>) {
    let mut r = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(p).unwrap())).read_info().unwrap();
    let mut b = vec![0; r.output_buffer_size().unwrap()];
    let i = r.next_frame(&mut b).unwrap();
    assert_eq!(i.color_type, png::ColorType::Rgb, "{}", p.display());
    (i.width as usize, i.height as usize, b)
}

/// Mean SSIM over 8x8 windows of the brightness.
fn ssim(a: &[u8], b: &[u8], w: usize, h: usize) -> f64 {
    let y = |v: &[u8]| -> Vec<f64> { v.chunks(3).map(|c| 0.299 * c[0] as f64 + 0.587 * c[1] as f64 + 0.114 * c[2] as f64).collect() };
    let (a, b) = (y(a), y(b));
    let (mut sum, mut n) = (0.0, 0.0);
    for y in (0..h - 7).step_by(4) {
        for x in (0..w - 7).step_by(4) {
            let mut s = [0.0; 5];
            for j in y..y + 8 { for i in x..x + 8 {
                let (p, q) = (a[j * w + i], b[j * w + i]);
                for (s, v) in s.iter_mut().zip([p, q, p * p, q * q, p * q]) { *s += v / 64.0 }
            } }
            let (va, vb, co) = (s[2] - s[0] * s[0], s[3] - s[1] * s[1], s[4] - s[0] * s[1]);
            sum += (2.0 * s[0] * s[1] + 6.5025) * (2.0 * co + 58.5225) / ((s[0] * s[0] + s[1] * s[1] + 6.5025) * (va + vb + 58.5225));
            n += 1.0;
        }
    }
    sum / n
}

#[test]
fn matches_the_reference_pictures() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/pictures");
    let mut low = vec![];
    for name in ["blur", "comp-motion", "dark-gradient", "fast-motion", "glow", "grain", "groups", "images", "masks", "paths", "strokes", "text", "text-scaled"] {
        let f = film::load(&dir.join(format!("{name}.json")), &[], &[]).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        let look = f.markers.iter().find(|m| m.0 == "look").unwrap().1;
        let p = Renderer::new(&f, 1, false).frame(look).unwrap();
        let mut ours = vec![0; p.w * p.h * 3];
        fx::encode(&p, &mut ours, 3);
        let (w, h, want) = read(&dir.join(format!("{name}.png")));
        assert_eq!((w, h), (p.w, p.h));
        let s = ssim(&ours, &want, w, h);
        let off = ours.iter().zip(&want).map(|(a, b)| a.abs_diff(*b)).collect::<Vec<_>>();
        let mean = off.iter().map(|v| *v as f64).sum::<f64>() / off.len() as f64;
        println!("{name:14} SSIM {s:.4}  mean difference {mean:.3}  largest {}", off.iter().max().unwrap());
        if let Ok(out) = std::env::var("PICTURES_OUT") {
            let f = std::fs::File::create(Path::new(&out).join(format!("{name}.png"))).unwrap();
            let mut e = png::Encoder::new(f, w as u32, 2 * h as u32);
            e.set_color(png::ColorType::Rgb);
            e.write_header().unwrap().write_image_data(&[want, ours].concat()).unwrap();
        }
        // Bloodshot scales finished letters and cuts them at the frame; we draw them at their final size.
        let floor = if name == "text-scaled" { 0.93 } else { 0.97 };
        if s < floor { low.push(name) }
    }
    assert!(low.is_empty(), "too different: {low:?}");
}
