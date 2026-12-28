# Contributing

By taking part you agree to the [Code of Conduct](CODE_OF_CONDUCT.md). Report security problems privately: see [SECURITY.md](SECURITY.md).

1. Fork the repository and branch from `main`.
2. Make the change and look at the result:

   ```sh
   cargo run --release -- still films/title.json --sheet 9 -o sheet.png
   ```

3. Run the checks. The tests need `ffmpeg` and `ffprobe` on your `PATH`:

   ```sh
   cargo test
   cargo clippy --all-targets -- -D warnings
   ```

4. Open a pull request and fill in the template.

| File | What |
| --- | --- |
| `src/schema.txt` | Every field with its limits, default and help. The program reads its rules from here |
| `src/film.rs` | Reads and validates a film |
| `src/anim.rs` | Keys, easing, springs and speed ramps |
| `src/draw.rs`, `src/text.rs`, `src/fx.rs` | Shapes, letters and effects in linear light |
| `src/comp.rs` | Puts the clips of one frame together |
| `src/audio.rs` | Synth, mix, reverb, loudness and the limiter |
| `src/mesh.rs`, `src/trace.rs`, `src/three.rs` | Geometry, path tracer and the `scene3d` source |
| `src/footage.rs` | Tracking, steadying and removing things |
| `src/sim.rs`, `src/cloth.rs`, `src/fluid.rs` | Rigid bodies and breaking, cloth, smoke and water |
| `src/nature.rs`, `src/body.rs` | Sky, sea, trees and hair; characters, motion capture and lips |
| `src/trace.metal`, `src/gpu.rs` | The same path tracer for Apple GPUs, and the calls to Metal |
| `src/check.rs`, `src/render.rs`, `src/main.rs` | Checks, frame threads and ffmpeg, commands |

To add a field, add its line to `src/schema.txt` and read it where it is used. Validation and help follow by themselves.

The macOS binary must stay under 3 MB, and CI checks that. A new dependency needs a good reason and a licence that fits MIT.

Change `src/trace.rs` and `src/trace.metal` together. On a Mac with Apple silicon, `NEED_GPU=1 cargo test` fails if the GPU was not used or draws something else.

Frames may depend only on the film and the frame number. `tests/cli.rs` compares them across orders and thread counts.
