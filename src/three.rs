use crate::{draw::Plane, film::{Props, Reader}};
pub struct Scene;
impl Scene { pub fn is_static(&self, _: &Props) -> bool { true } }
pub fn parse(_: &mut Reader, _: &str, _: &Props) -> Scene { Scene }
pub fn render(_: &Scene, _: &Props, _: f64, _: f64, size: [usize; 2], _: usize, _: bool) -> Plane { Plane::new(size[0], size[1], [0.0; 4]) }
