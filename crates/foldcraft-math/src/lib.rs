#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

//! Pure-Rust 2D/3D geometry, isometric triangle unfolding, dihedral angle
//! computation, and 2D Separating Axis Theorem (SAT) overlap tests.

mod bbox;
mod collision;
mod unfold;
mod vec;

pub use bbox::{BBox2, BBox3};
pub use collision::triangles_strictly_overlap;
pub use unfold::{
    dihedral_angle_signed, place_root_triangle, triangle_area_2d, triangle_area_3d,
    triangle_normal, unfold_adjacent_triangle,
};
pub use vec::{Transform2D, Vec2, Vec3};
