//! A small film studio for AI agents. See `schema.txt` for the film format.
pub mod anim;
pub mod audio;
pub mod body;
pub mod check;
pub mod cloth;
pub mod comp;
pub mod draw;
pub mod film;
pub mod fluid;
pub mod footage;
pub mod fx;
pub mod media;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod gpu;
pub mod mesh;
pub mod nature;
pub mod render;
pub mod sim;
pub mod text;
pub mod three;
pub mod trace;
