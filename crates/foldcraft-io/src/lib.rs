#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

//! File format importers and exporters for FoldCraft:
//! - Wavefront `.obj` + `.mtl` material libraries + pure-Rust PNG/BMP/PPM textures
//! - ASCII & Binary `.stl` (with automatic vertex welding)
//! - Millimeter-accurate `.svg` & multi-page 1:1 `.pdf` vector exporters (with baked UV textures & bleed)
//! - Self-contained, ZIP-compressed `.foldcraft` project files (also reads gzip & plain text)
//! - Pure-Rust DEFLATE / zlib / gzip / ZIP compressor

pub mod deflate;
mod dxf;
mod error;
pub mod gltf;
pub mod guide_pdf;
pub mod image_codec;
pub mod mtl;
pub mod obj;
mod pdf;
pub mod project;
pub mod step;
pub mod stl;
mod svg;
pub mod texture_bake;
pub mod threemf;

use std::path::Path;

use foldcraft_core::Mesh;

pub use deflate::{
    gzip_compress, gzip_decompress, is_gzip, is_zip, unzip_all_entries, unzip_first_file,
    zip_single_file, zlib_compress,
};
pub use dxf::{DxfExportOptions, export_dxf, write_dxf_file};
pub use error::IoError;
pub use gltf::{load_gltf, parse_gltf_bytes};
pub use guide_pdf::{
    GuidePdfOptions, GuidePdfSummary, export_guide_pdf_bytes, write_guide_pdf_file,
};
pub use image_codec::{base64_decode, base64_encode, decode_image_bytes, decode_image_file, encode_png};
pub use mtl::{load_mtl, parse_mtl, write_mtl_and_textures};
pub use obj::{load_obj, mesh_to_obj, parse_obj, parse_obj_with_base_dir, write_obj_with_materials};
pub use pdf::{
    PdfExportOptions, PdfExportSummary, export_pdf_bytes, export_pdf_bytes_with_materials,
    parse_page_range, write_pdf_file, write_pdf_file_with_materials,
};
pub use project::{
    load_project_file, parse_project, save_project_file, save_project_file_uncompressed,
    serialize_project,
};
pub use step::{
    DEFAULT_STEP_ANGULAR_DEFLECTION_RAD, DEFAULT_STEP_DEFLECTION_MM, StepImportOptions,
    default_freecad_cmd_store_path, detect_freecad_cmd, freecad_step_bridge_script,
    is_step_extension, load_step, load_step_with_options, resolve_freecad_cmd_path,
    save_freecad_cmd_path,
};
pub use stl::{load_stl, mesh_to_stl_binary, parse_stl};
pub use svg::{
    SvgExportOptions, export_svg, export_svg_with_materials, write_svg_file,
    write_svg_file_with_materials,
};
pub use texture_bake::{BakedIslandImage, bake_island_texture};
pub use threemf::{load_3mf, parse_3mf_bytes};

/// Loads a 3D mesh from disk, detecting `.obj`, `.stl`, `.gltf`, `.glb`, `.3mf`, or `.step`/`.stp` by file extension.
pub fn load_mesh_file(path: &Path) -> Result<Mesh, IoError> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map_or_default(str::to_ascii_lowercase);

    match ext.as_str() {
        "obj" => load_obj(path),
        "stl" => load_stl(path),
        "glb" | "gltf" => load_gltf(path),
        "3mf" => load_3mf(path),
        "step" | "stp" => load_step(path),
        other => Err(IoError::UnsupportedFormat(other.to_string())),
    }
}
