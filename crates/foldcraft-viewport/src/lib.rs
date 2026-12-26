#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

//! GUI-agnostic viewport cameras, 3D/2D scene builders, interactive hit-testing,
//! and desktop application controller for FoldCraft.
//!
//! Keeps all 3D projection, lighting, 2D sheet layout, picking, and application state
//! strictly decoupled from `egui`/`eframe` so it can be unit-tested headlessly.

mod assembly_anim;
mod camera2d;
mod camera3d;
mod controller;
mod persistence;
mod picking;
mod presets;
mod preview;
mod render2d;
mod render3d;
mod style;

pub use assembly_anim::{AssemblyAnimState, build_scene_3d_assembly, ease_in_out_cubic};
pub use camera2d::SheetCamera2D;
pub use camera3d::{OrbitCamera3D, ProjectedPoint};
pub use controller::{AppController, SampleModel};
pub use presets::{UnfoldPreset, builtin_unfold_presets, sanitize_preset_name};
pub use picking::{
    ROTATE_HANDLE_RADIUS_PX, ROTATE_HANDLE_STEM_PX, island_rotation_handle_screen_pos,
    pick_2d_cut_edges_in_rect, pick_2d_edge, pick_2d_face_and_island, pick_2d_flap,
    pick_2d_islands_in_rect, pick_2d_rotation_handle, pick_3d_edge, pick_3d_face,
    point_in_triangle, point_to_segment_distance,
};
pub use preview::render_split_preview_svg;
pub use render2d::{
    Scene2D, View2DOptions, build_scene_2d, build_scene_2d_full, build_scene_2d_interactive,
    sheet_pages_bbox,
};
pub use render3d::{
    Scene3D, View3DOptions, build_scene_3d, build_scene_3d_cached,
    build_scene_3d_cached_with_quads, build_scene_3d_interactive, compute_split_face_vertices,
};
pub use style::{
    Color, DrawCircle, DrawLabel, DrawLine, DrawRect, DrawTriangle, InteractionState,
    IslandAlignMode, LineStyle, PaperPreset, Rect2, ToolMode, UiTheme, palette,
};
