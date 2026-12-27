#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

//! Engine-first core crate for FoldCraft.
//!
//! Contains the 3D mesh topology model, dihedral fold classifier, overlap-free
//! spanning-tree & linear strip/ring unfolding engine, one-sided collision-checked
//! glue flap generator, multi-page 2D packer, document state, and undo/redo command engine.

mod assembly;
mod cad;
mod command;
mod document;
mod error;
mod flaps;
mod knife;
mod material;
mod mesh;
pub mod primitives;
mod unfolder;

pub use assembly::{AssemblyPlan, AssemblyStep, build_assembly_plan};
pub use cad::{
    ComponentBacking, ComponentUnfoldMode, ContactEdgeSets, FootprintGuide, PhaseMark,
    apply_cutout_clearance_offset, attach_rolled_tube_overlap_flap, compute_island_quantity_groups,
    detect_assembly_footprints, detect_cad_component_backings, detect_inner_hole_cut_edges,
    detect_inter_component_contact_edges, detect_inter_component_contact_edges_with_backing,
    detect_phase_marks, detect_thin_plate_components, unfold_cad_component_with_paper,
    unfold_thin_plate_component,
};
pub use command::{COMMAND_REGISTRY, Command, CommandEngine, CommandRecord, CommandSpec};
pub use document::{Document, ScaleAxis};
pub use error::CoreError;
pub use flaps::{
    FlapConfig, FlapPlacement, FlapSideRule, FlapStyle, GlueFlap, IslandFlapAction,
    MultiFlapAction, edge_sheet_outward_normal, find_seam_chain, generate_flaps_and_pair_ids,
    generate_flaps_and_pair_ids_with_scale,
};
pub use knife::{KnifeCutResult, apply_knife_cut_2d, auto_split_oversized_islands_for_page};
pub use material::{Material, TextureImage, generate_craft_dice_atlas};
pub use mesh::{FoldKind, Mesh, MeshEdge, MeshStats};
pub use unfolder::{
    IslandEdge, PatternEdgeKind, SavedIslandData, UnfoldConfig, UnfoldStrategy, UnfoldedFace,
    UnfoldedIsland, UnfoldedPattern, apply_local_cut_edge, apply_local_join_edge, find_edge_loop,
    pack_islands_shelf, quad_diagonal_edge_mask, rebuild_pattern_from_saved_islands, unfold_mesh,
    unfold_mesh_full, unfold_mesh_with_components, unfold_mesh_with_components_and_backing,
    unfold_mesh_with_preferences,
};
