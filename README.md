<div align="center">

# bloodshot-rs

A small film studio for AI agents: one JSON file in, checked stills and a finished video out.

[Install](#install) · [Use](#use) · [The film file](#the-film-file) · [Numbers](#numbers) · [Tested](#tested) · [Licence](#licence)

[![CI](https://github.com/Gitguy268/bloodshot-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/Gitguy268/bloodshot-rs/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Gitguy268/bloodshot-rs)](https://github.com/Gitguy268/bloodshot-rs/releases)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)

<img src="docs/films.jpg" width="800" alt="Frames from the three example films: a path-traced celadon cup, a title card that says SMALL TOOLS, and a sliding pin that lights a lamp">

<img src="docs/physics.jpg" width="800" alt="Two simulated scenes: a tiled wall broken by a steel ball under a yellow flag, and water that sweeps through a tank with a floating red ball">

<img src="docs/living.jpg" width="800" alt="Two rendered scenes: a person in a yellow shirt waves on a beach, with the sea and evening clouds behind; and a smiling cartoon person with brown hair in front of grass and a tree">

</div>

bloodshot-rs is my Rust rewrite of parts of [Bloodshot](https://github.com/anomalyco/bloodshot) by Anomaly, for coding agents such as Claude Code and Codex. It does 2D motion graphics, sound, path-traced 3D, simulations, landscapes and characters in one binary of 1.8 MB. A film is data, so nothing is compiled for each film. It is not affiliated with Anomaly.

## Install

Download a build for macOS (Apple silicon), Linux or Windows from the [releases](https://github.com/Gitguy268/bloodshot-rs/releases) and put `bloodshot-rs` on your `PATH`. With Rust 1.89 or newer you can also build it:

```sh
cargo install --git https://github.com/Gitguy268/bloodshot-rs
```

Install [FFmpeg](https://ffmpeg.org/) as well for MP4, MOV, GIF, video clips, sound files and JPEG. Stills, checks and `.wav` export work without it, as long as the film uses only PNG and generated media.

To teach your agent the tool, copy `skills/bloodshot-rs` to `~/.claude/skills/` or `~/.codex/skills/`. The skill is about 700 words; the agent asks for the rest one topic at a time.

## Use

```sh
bloodshot-rs schema text                              # one topic of the film format
bloodshot-rs check film.json                          # errors, with the place and a fix
bloodshot-rs still film.json --sheet 12 -o sheet.png  # twelve frames on one page
bloodshot-rs still film.json --at 45,1.5s,@hit        # single frames
bloodshot-rs render film.json -o film.mp4             # or .mov .gif .wav, or numbered .png
bloodshot-rs model film.json -o scene.glb             # the 3D objects as a file
bloodshot-rs track shot.mp4 --at 1s --box 300,200,90,60 -o sign.json   # follow something
bloodshot-rs remove shot.mp4 --track sign.json -o clean.mp4            # take it out
```

Except for `schema`, every command prints one line of JSON. Add `--set media.title.text=Hello` to try a value without editing the file, or `--draft` for quick 3D. On Apple silicon the GPU traces the 3D; `--cpu` turns that off.

`check` renders a set of frames in memory and reports text that leaves the frame or overlaps, low contrast, missing letters, jumps, flashes, and sound that misses its loudness.

## The film file

```json
{
  "version": 1, "rate": 30, "size": [1920, 1080], "bpm": 120,
  "media": {
    "title": {"type": "text", "text": "Hello", "size": 220},
    "hit": {"type": "synth", "notes": [{"kind": "bell", "at": 0}]}
  },
  "clips": [
    {"id": "title", "src": "title", "track": 0, "at": 0, "duration": "2.5s",
     "opacity": [{"at": 0, "value": 0, "ease": "smooth"}, {"at": 8, "value": 1}]},
    {"id": "hit", "src": "hit", "track": 1, "at": 0, "duration": "2.5s"}
  ]
}
```

The format is Bloodshot's project JSON, version 1, with two source types added: `synth` and `scene3d`. A field that isn't supported is an error, so a typo never passes silently. [films](films) has the example films.

<details>
<summary>What it can do</summary>

| Part | Contents |
| --- | --- |
| Timeline | Clips, groups, nested films, keys, springs, speed ramps, markers, beats, transitions, motion blur |
| Sources | Text, shapes, gradients, particles, images, video, captions, sound, synth, 3D |
| Picture | Masks, mattes, 9 blend modes, 18 effects such as glow, grain, grading, LUTs and keying, all in linear light |
| Footage | Follow a point, object, flat surface or the camera; pin clips to it, replace a screen, blur a number plate, steady a shaky shot, remove an object, put a title behind someone |
| Sound | 14 kinds of notes, fades, pan, ducking, reverb, loudness by BS.1770-4, true-peak limit |
| 3D | Lathe, sweep, extrude, text, booleans, OBJ, GLB and STL files; metal, glass, clearcoat, translucency, area lights, depth of field, noise filter, AgX |
| Outside | A sky with sun and clouds for every hour, waves, four kinds of trees, hair, fur and grass, all in one wind; light that shines through leaves and paper |
| Characters | A simple person, or your own rigged GLB, who walks, runs, sits, reaches, looks, blinks and smiles; motion capture from BVH files, clips from the GLB, lips that follow a sound file |
| Simulation | Falling, stacking and breaking objects, cloth with five fabrics, balloons, smoke, fire, water with floating objects |

</details>

<details>
<summary>What it leaves out</summary>

Bloodshot has a preview window, a live GPU renderer, rain and snow, an MCP server and bridges to Godot and Blender. None of that is here. 3D uses the GPU on Apple silicon only. Linux and Windows trace on the CPU, so long shots are slow there. Text has kerning but no shaping, so Arabic, Hindi and similar scripts come out wrong, and `check` says so.

</details>

## Numbers

Measured on an Apple M4 with 10 cores and FFmpeg 8.0.

| What | Result |
| --- | --- |
| Program size, macOS | 1.8 MB |
| `copper-relay.json`, 2.5 s at 1080p60 with motion blur, to MP4 | 2.5 s |
| `title.json`, 5 s at 1080p30 with motion blur and grain, to MP4 | 6.3 s |
| `celadon.json`, one 720p frame with 64 samples, GPU | 1.3 s |
| The same frame with `--cpu` | 13 s |
| `celadon.json`, all 48 frames to MP4, GPU | 46 s |
| `impact.json`, 72 frames at 720p with 96 samples to MP4, GPU | 152 s, of which about 14 s for the simulation |
| `shore.json`, 144 frames at 720p with 96 samples to MP4, GPU | 297 s, on a computer that was busy with other work |
| Peak memory for the 1080p films, FFmpeg included | about 0.9 GB |
| Peak memory for the 3D films | 1.3 GB, and 2 GB for `shore.json` with its 78,000 hairs and blades of grass |

I haven't compared the speed with Bloodshot.

## Tested

| Tested | How |
| --- | --- |
| Same picture as Bloodshot | Its 13 reference films, compared by SSIM. Twelve score 0.98 or higher |
| Same frame every time | Alone, in reverse order, on 1 and on 10 threads: identical bytes on the same machine |
| Loudness | Within 0.11 LU of FFmpeg's `ebur128` |
| Light and energy | White objects vanish in white light, within 0.1% for six materials |
| GPU against CPU | The same scene with nearly every material, light and pattern: 0.0003 of 255 brightness steps apart on average, and 0.02 for a scene with sky, sea, trees, hair and a person |
| Bad files | Broken films, models, fonts, captions and pictures give an error. 36,000 random mutations of films and files caused no crash, nor did 1,400 of a film with every kind of simulation |
| Falling and sliding | Free fall, bounce height and sliding distance match the formulas; a stack of ten boxes stands still for five seconds |
| Cloth | A hanging sheet of 1 m stretches less than 2 cm, a draped one never enters the ball under it |
| Walking | At five speeds, planted toes stand still and never sink into the ground, and every leg keeps its length |
| Models and motion capture | Four rigged sample models and a dance recording, looked at by eye. 3,000 damaged copies of a small rigged file caused no crash, nor did 850 random films with every kind of tree, sea, hair and character |
| Waves and trees | Waves have the asked height within a quarter; trees reach about the asked height |
| Tracking | On rendered shots with known motion: camera and objects within 0.6 pixels, 0.1 on average, a flat board in perspective within 0.3 (median, 5 at worst), a blank board within 0.6 (median, 18 at worst) |
| Steadying | The jerk of a shaky camera drops from 11 to 0.03 pixels per frame |
| Smoke and water | Light through even smoke fades as it should, within 1%. Water keeps its volume within 5% after eight seconds, and a ball of half its density floats about half under |

The film with scaled text scores 0.94. Bloodshot enlarges finished letters and cuts them off at the frame edge; bloodshot-rs draws them sharp at their final size.

The simulations are made for pictures, not for engineering. Cloth doesn't push objects back, cloths pass through each other, and cloth and water have no motion blur. Waves, hair and moving limbs have none either, and nothing floats on the ocean.

The lips follow loudness and tone, not words. It looks right for a cartoon, not for a close-up of a real face.

`remove` can only show what other frames show. Behind something that never moves it has to guess, and it says how much it guessed. A tracker loses things that turn fast; it lists those frames instead of hiding them.

Not tested: the GPU on anything but an M4, Intel Macs, Linux on ARM, and films longer than a minute. The 3D examples were compared with Bloodshot's recipes by eye only.

## Licence

[MIT](LICENSE), with Anomaly's copyright notice kept. [NOTICE](NOTICE) says what comes from Bloodshot and which fonts are used, and [THIRD-PARTY.txt](THIRD-PARTY.txt) has the crate licences. Contributions are welcome, see [CONTRIBUTING.md](CONTRIBUTING.md).
