---
name: bloodshot-rs
description: Make short films, title cards, motion graphics, captions, titles that stick to things in existing video, product shots and simple 3D scenes as MP4, MOV, GIF or PNG by writing one JSON file and rendering it with the bloodshot-rs command. Use when the user asks for a video, animation, intro, lower third, animated chart or text, sound-synced motion, a rendered 3D object or landscape, a walking or talking character, or things that fall, break, burn, flow or blow in the wind.
---

# bloodshot-rs

One JSON file describes the film: `media` holds sources, `clips` puts them on a timeline. Every frame depends only on the file and the frame number, so a still is exactly what the render shows. Every command prints one JSON object; exit code 1 means there are errors.

Needs `ffmpeg` for MP4, MOV, GIF, video, compressed sound and JPEG. Binaries: https://github.com/Gitguy268/bloodshot-rs/releases.

## Work in this order

1. Decide the length, the beats and the one thing the viewer should see at each moment.
2. Run `bloodshot-rs schema` for the topic list and a minimal film. Read only the topics you need: `schema film`, `schema clip`, `schema keys`, `schema text`. Do not guess field names; unknown fields are errors.
3. Write `film.json`.
4. `bloodshot-rs check film.json` until it is clean. Each problem names the path or frame and a fix.
5. `bloodshot-rs still film.json --sheet 12 -o sheet.png` and look at the picture. Then look at single frames around every cut and hit: `still film.json --at 44,45,46,@hit -o look.png`.
6. `bloodshot-rs render film.json -o film.mp4`. Report the file, length and size.

Look at stills after every change. `check` cannot see whether something is ugly.

Try a value without editing: `--set media.title.size=120`, or `--set 'clips.title.rect=[0,0,960,540]'`.

## Rules that save time

- Write times as `"1.5s"`, `"@marker"` or `"b3"` (beat 3, needs `bpm`). Name important moments in `markers` and use them for picture and sound.
- Clip and effect keys count from the start of the clip. Media keys count from source frame 0.
- One clip per track at a time. A higher track covers a lower one.
- Text does not wrap or shrink. The built-in font `anton` is a tall headline face; pass a `.ttf` path for body text. Only simple left-to-right scripts are shaped correctly.
- Motion blur: `shutter_deg` 180 and `shutter_samples` 8.
- Movement: `ease` `spring` for arrivals, `bezier` [0.38,0,0.21,1] for long moves, `linear` only for constant drift. Stagger by 2 to 4 frames. Hold a title for at least one second.
- Large areas of one flat colour look cheap. Use a dark gradient, a little `film_grain` on an `adjustment` clip and one accent colour.
- Sound: a `synth` source has `tick`, `kick`, `bell`, `whoosh`, `riser`, `pad` and more. Put the note on the same marker or beat as the picture. Set `master.lufs` to -14 for the web.
- 3D: read `schema scene3d`, `camera`, `light`, `material`, `object`, `mesh`. Work with `--draft` and raise `spp` last. A 720p frame with 64 samples takes about 1 second on an M4, which uses the GPU, and about 13 seconds on its CPU. The answer says which one ran in `3d`; other computers always use the CPU. Without `sky_visible` the background is transparent, so put a clip below it.
- Existing video: read `schema footage`. `track` follows something, `remove` takes it out, clips can be pinned to it, and shaky shots can be steadied. Look at the picture that `track` writes before you use the track.
- Simulation: `schema physics` makes objects fall, collide and break, `cloth` makes them drape, blow or inflate, `smoke` and `liquid` belong to the scene. Use real sizes in meters. Find the timing with `--draft` stills; cells and pieces cost the most time.
- Outside: `sun` gives sky and light for any hour, with `sky_visible` true. Mesh types `ocean` and `tree`, and `hair` on any object for grass and fur. `wind` moves all of them. Give leaves, grass and paper some `translucency`.
- People: mesh type `figure`, or your own rigged .glb, with `motion`: walk, run, sit, `reach`, `look`, `speech` for lip sync, `bvh` for motion capture. Read `schema figure` and `schema motion`. Key `rot` to let someone walk a curve, `speed` to let them stop.
- `model film.json -o out.glb` saves the 3D objects for other programs.
