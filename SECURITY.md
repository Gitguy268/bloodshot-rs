# Security policy

Please report security problems privately, not in a public issue, with GitHub's form: <https://github.com/Gitguy268/bloodshot-rs/security/advisories/new>

A film file is treated as untrusted. It can make the program read the media files it names, anywhere your user can read, and show them in the picture. It cannot run commands or use the network: `ffmpeg` starts without a shell, gets every path with `file:` in front of it, and may open local files only. Output goes only to the path given with `-o`, or to `out/`.

Frame size, film length, particles, triangles and file sizes have limits, but a film within those limits can still take a lot of time and memory. Set your own time limit when you render films from strangers.

The places to look are the readers for JSON, PNG, GLB, OBJ, STL, SRT, CUBE and fonts, the arguments passed to `ffmpeg`, and the GitHub Actions workflows.

Only the latest release and the `main` branch are supported.
