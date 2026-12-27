//! Pure-Rust ASCII DXF R12 exporter with semantic layers for cutting plotters
//! and CAD software (Cricut, Silhouette, Laser cutters, Inkscape, AutoCAD).
//!
//! All coordinates are exported at 1:1 physical scale in millimeters (Y-up).
//! Layers:
//! - `CUT` (ACI 7, black/white): exterior cut contours and flap outlines
//! - `MOUNTAIN_FOLD` (ACI 1, red): mountain fold / score lines
//! - `VALLEY_FOLD` (ACI 5, blue): valley fold / score lines
//! - `FLAT_FOLD` (ACI 8, gray): optional coplanar interior edges

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use foldcraft_core::{PatternEdgeKind, UnfoldedPattern};

use crate::IoError;

/// Configuration options for DXF R12 export.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DxfExportOptions {
    /// Include glue flap outer cut contours and hinge fold lines.
    pub show_flaps: bool,
    /// Include coplanar `Flat` interior edges on the `FLAT_FOLD` layer.
    pub show_flat_edges: bool,
}

impl Default for DxfExportOptions {
    fn default() -> Self {
        Self {
            show_flaps: true,
            show_flat_edges: false,
        }
    }
}

/// Exports an `UnfoldedPattern` to an ASCII DXF R12 string (millimeters, Y-up).
#[must_use]
pub fn export_dxf(pattern: &UnfoldedPattern, options: &DxfExportOptions) -> String {
    let mut out = String::with_capacity(8192);
    let max_y = if pattern.sheet_bbox.is_valid() {
        pattern.sheet_bbox.max.y
    } else {
        0.0
    };

    // Header
    out.push_str("0\nSECTION\n2\nHEADER\n9\n$ACADVER\n1\nAC1009\n9\n$INSUNITS\n70\n4\n0\nENDSEC\n");

    // Tables (semantic layers with standard ACI colors)
    out.push_str("0\nSECTION\n2\nTABLES\n0\nTABLE\n2\nLAYER\n70\n6\n");
    write_layer_def(&mut out, "CUT", 7);
    write_layer_def(&mut out, "CUTOUT", 6);
    write_layer_def(&mut out, "STOP_JOINT", 30);
    write_layer_def(&mut out, "MOUNTAIN_FOLD", 1);
    write_layer_def(&mut out, "VALLEY_FOLD", 5);
    write_layer_def(&mut out, "FLAT_FOLD", 8);
    out.push_str("0\nENDTAB\n0\nENDSEC\n");

    // Entities
    out.push_str("0\nSECTION\n2\nENTITIES\n");

    for island in &pattern.islands {
        if island.is_grouped_duplicate {
            continue;
        }
        for edge in &island.edges {
            let layer = match edge.kind {
                PatternEdgeKind::Cut if edge.is_cutout => "CUTOUT",
                PatternEdgeKind::Cut if edge.is_cardboard_stop && !edge.has_flap => "STOP_JOINT",
                PatternEdgeKind::Cut if !options.show_flaps || !edge.has_flap => "CUT",
                PatternEdgeKind::Mountain => "MOUNTAIN_FOLD",
                PatternEdgeKind::Valley => "VALLEY_FOLD",
                PatternEdgeKind::Flat if options.show_flat_edges => "FLAT_FOLD",
                PatternEdgeKind::Cut | PatternEdgeKind::Flat => continue,
            };
            let p0 = island.to_sheet(edge.p0);
            let p1 = island.to_sheet(edge.p1);
            write_line(&mut out, layer, p0.x, max_y - p0.y, p1.x, max_y - p1.y);
        }

        if options.show_flaps {
            for flap in &island.flaps {
                let p0 = island.to_sheet(flap.polygon[0]);
                let q0 = island.to_sheet(flap.polygon[1]);
                let q1 = island.to_sheet(flap.polygon[2]);
                let p1 = island.to_sheet(flap.polygon[3]);

                write_line(&mut out, "CUT", p0.x, max_y - p0.y, q0.x, max_y - q0.y);
                write_line(&mut out, "CUT", q0.x, max_y - q0.y, q1.x, max_y - q1.y);
                write_line(&mut out, "CUT", q1.x, max_y - q1.y, p1.x, max_y - p1.y);

                let hinge_layer = match flap.hinge_kind {
                    PatternEdgeKind::Valley => "VALLEY_FOLD",
                    PatternEdgeKind::Flat if options.show_flat_edges => "FLAT_FOLD",
                    PatternEdgeKind::Flat => continue,
                    PatternEdgeKind::Mountain | PatternEdgeKind::Cut => "MOUNTAIN_FOLD",
                };
                write_line(&mut out, hinge_layer, p0.x, max_y - p0.y, p1.x, max_y - p1.y);
            }
        }
    }

    out.push_str("0\nENDSEC\n0\nEOF\n");
    out
}

/// Writes an `UnfoldedPattern` directly to a `.dxf` file on disk.
pub fn write_dxf_file(
    path: &Path,
    pattern: &UnfoldedPattern,
    options: &DxfExportOptions,
) -> Result<(), IoError> {
    let dxf = export_dxf(pattern, options);
    fs::write(path, dxf)?;
    Ok(())
}

fn write_layer_def(out: &mut String, name: &str, aci_color: u8) {
    let _ = write!(
        out,
        "0\nLAYER\n2\n{name}\n70\n0\n62\n{aci_color}\n6\nCONTINUOUS\n"
    );
}

fn write_line(out: &mut String, layer: &str, x0: f64, y0: f64, x1: f64, y1: f64) {
    let _ = write!(
        out,
        "0\nLINE\n8\n{layer}\n10\n{x0:.4}\n20\n{y0:.4}\n30\n0.0\n11\n{x1:.4}\n21\n{y1:.4}\n31\n0.0\n"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use foldcraft_core::{Command, CommandEngine, primitives};

    #[test]
    fn dxf_contains_semantic_layers_and_line_entities() {
        let cube = primitives::cube(20.0).expect("cube");
        let mut engine = CommandEngine::default();
        engine
            .execute(Command::LoadMesh {
                name: "Cube".to_string(),
                mesh: cube,
            })
            .expect("load");
        engine.execute(Command::UnfoldAll).expect("unfold");

        let pattern = engine.document().pattern.as_ref().expect("pattern");
        let dxf = export_dxf(pattern, &DxfExportOptions::default());

        assert!(dxf.contains("AC1009"));
        assert!(dxf.contains("CUT\n"));
        assert!(dxf.contains("MOUNTAIN_FOLD\n"));
        assert!(dxf.contains("0\nLINE\n"));
        assert!(dxf.ends_with("0\nEOF\n"));
    }
}
