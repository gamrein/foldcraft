//! Multi-page, millimeter-accurate PDF 1.4 vector exporter written in pure Rust.
//!
//! Renders unfolded papercraft sheets at exact 1:1 physical scale (`1 mm = 72 / 25.4 pt`)
//! with configurable cut/mountain/valley line styles, fold-angle threshold filtering,
//! glue flaps, matching edge pair IDs, registration corner marks, and page headers/footers.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use foldcraft_core::{Material, PatternEdgeKind, UnfoldConfig, UnfoldedIsland, UnfoldedPattern};
use foldcraft_math::Vec2;

use crate::deflate::zlib_compress;
use crate::texture_bake::{BakedIslandImage, bake_island_texture};
use crate::IoError;

/// Exact conversion factor from millimeters to PDF points (72 pt / 25.4 mm).
const PT_PER_MM: f64 = 72.0 / 25.4;

/// Configurable print and vector styling options for multi-page PDF export.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq)]
pub struct PdfExportOptions {
    /// Draw exterior cut lines on edges without glue flaps (default: `false`; flap outlines remain visible).
    pub show_cut_lines: bool,
    /// Stroke width of exterior cut lines in millimeters.
    pub cut_stroke_mm: f64,
    /// Use a subtle gray for cut lines instead of black (easier to hide under glue/paper edges).
    pub cut_color_gray: bool,
    /// Stroke width of mountain & valley fold lines in millimeters.
    pub fold_stroke_mm: f64,
    /// Draw mountain & valley fold lines (including flap hinges) on printed sheets (default: `false`).
    pub show_fold_lines: bool,
    /// Mountain fold dash/gap lengths in millimeters `(dash, gap)`.
    pub mountain_dash_mm: (f64, f64),
    /// Valley fold dash-dot pattern in millimeters `[dash, gap, dot, gap]`.
    pub valley_dash_mm: [f64; 4],
    /// Hide interior fold lines whose absolute dihedral angle is smaller than this threshold (degrees).
    pub min_fold_angle_deg: f64,
    /// Fill face and glue-flap polygons with light paper tints or material colors.
    pub fill_faces: bool,
    /// Render baked UV textures (with bleed) when the mesh has textured materials.
    pub show_textures: bool,
    /// Outward texture bleed beyond cut edges in millimeters (Beschnittzugabe).
    pub bleed_mm: f64,
    /// Raster DPI used for baked 2D UV textures in PDF XObjects.
    pub texture_dpi: f64,
    /// Render glue flaps (outer cut contour + fold hinge).
    pub show_flaps: bool,
    /// Tint glue flaps lightly with their adjacent face material/texture color.
    pub color_flaps: bool,
    /// Render matching cut-edge pair IDs (`1`, `2`, ...).
    pub show_edge_ids: bool,
    /// Render island index labels (`#1`, `#2`, ...).
    pub show_island_labels: bool,
    /// Render CAD / Blender component names on islands when available (default: `false`).
    pub show_component_names: bool,
    /// Draw dashed assembly footprint outlines and `0°` phase ticks on CAD parts (default: `true`).
    pub show_assembly_guides: bool,
    /// Draw printable-area corner registration/crop marks on every page.
    pub show_registration_marks: bool,
    /// Draw page title, scale info, page number, and fold legend in the margin.
    pub show_header_footer: bool,
    /// Skip grid pages that contain no island geometry.
    pub skip_empty_pages: bool,
    /// Optional 1-based page selection (e.g. `"1-3, 5"`). `None` or empty exports all active pages.
    pub page_range: Option<String>,
}

impl Default for PdfExportOptions {
    fn default() -> Self {
        Self {
            show_cut_lines: false,
            cut_stroke_mm: 0.35,
            cut_color_gray: false,
            fold_stroke_mm: 0.25,
            show_fold_lines: false,
            mountain_dash_mm: (4.0, 2.0),
            valley_dash_mm: [4.0, 1.4, 0.8, 1.4],
            min_fold_angle_deg: 5.0,
            fill_faces: true,
            show_textures: true,
            bleed_mm: 0.0,
            texture_dpi: 150.0,
            show_flaps: true,
            color_flaps: false,
            show_edge_ids: false,
            show_island_labels: false,
            show_component_names: false,
            show_assembly_guides: true,
            show_registration_marks: true,
            show_header_footer: true,
            skip_empty_pages: true,
            page_range: None,
        }
    }
}

/// Parses a 1-based page selection string such as `"1-3, 5"`, `"-2"`, or `"4-"` into
/// a sorted, deduplicated list of valid 1-based page numbers within `1..=total_pages`.
#[must_use]
pub fn parse_page_range(spec: &str, total_pages: usize) -> Vec<usize> {
    if total_pages == 0 {
        return Vec::new();
    }
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return (1..=total_pages).collect();
    }

    let mut pages = Vec::new();
    for part in trimmed.split([',', ';']) {
        let token = part.trim();
        if token.is_empty() {
            continue;
        }
        if let Some((start_s, end_s)) = token.split_once('-') {
            let start = if start_s.trim().is_empty() {
                1
            } else if let Ok(v) = start_s.trim().parse::<usize>() {
                v
            } else {
                continue;
            };
            let end = if end_s.trim().is_empty() {
                total_pages
            } else if let Ok(v) = end_s.trim().parse::<usize>() {
                v
            } else {
                continue;
            };
            if start == 0 && end == 0 {
                continue;
            }
            let lo = start.min(end).max(1);
            let hi = start.max(end).min(total_pages);
            if lo <= hi {
                pages.extend(lo..=hi);
            }
        } else if let Ok(page) = token.parse::<usize>()
            && page >= 1
            && page <= total_pages
        {
            pages.push(page);
        }
    }

    pages.sort_unstable();
    pages.dedup();
    pages
}

/// Summary metadata returned after exporting a multi-page PDF.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PdfExportSummary {
    pub page_count: usize,
    pub grid_cols: usize,
    pub grid_rows: usize,
    pub byte_len: usize,
}

/// Generates a multi-page, 1:1 millimeter-scale PDF 1.4 document as raw bytes (without materials).
pub fn export_pdf_bytes(
    pattern: &UnfoldedPattern,
    config: &UnfoldConfig,
    title: &str,
    options: &PdfExportOptions,
) -> (Vec<u8>, PdfExportSummary) {
    export_pdf_bytes_with_materials(pattern, &[], config, title, options)
}

/// Generates a multi-page, 1:1 millimeter-scale PDF 1.4 document including `.mtl` colors
/// and baked UV texture XObjects with alpha `/SMask` and cut-edge bleed.
pub fn export_pdf_bytes_with_materials(
    pattern: &UnfoldedPattern,
    materials: &[Material],
    config: &UnfoldConfig,
    title: &str,
    options: &PdfExportOptions,
) -> (Vec<u8>, PdfExportSummary) {
    let pw = config.page_width_mm.max(40.0);
    let ph = config.page_height_mm.max(40.0);
    let margin = config.page_margin_mm.clamp(0.0, pw.min(ph) * 0.35);

    let (grid_cols, grid_rows) = compute_page_grid(pattern, pw, ph);
    let mut active_pages: Vec<(usize, usize)> = Vec::new();

    for row in 0..grid_rows {
        for col in 0..grid_cols {
            let probe = PageGeometry {
                page_num: 1,
                total_pages: 1,
                col,
                row,
                width_mm: pw,
                height_mm: ph,
                margin_mm: margin,
            };
            if !options.skip_empty_pages
                || page_has_geometry(pattern, probe, options.show_flaps)
            {
                active_pages.push((col, row));
            }
        }
    }
    if active_pages.is_empty() {
        active_pages.push((0, 0));
    }

    let total_unfiltered = active_pages.len();
    let selected_indices: Vec<usize> = options
        .page_range
        .as_deref()
        .map(|spec| parse_page_range(spec, total_unfiltered))
        .filter(|list| !list.is_empty())
        .unwrap_or_else(|| (1..=total_unfiltered).collect());

    // Bake per-island UV textures once and share them across all PDF pages that intersect each island.
    let mut baked_images: Vec<(usize, BakedIslandImage)> = Vec::new();
    if options.fill_faces && options.show_textures && !materials.is_empty() {
        for (island_idx, island) in pattern.islands.iter().enumerate() {
            if let Some(baked) =
                bake_island_texture(island, materials, options.texture_dpi, options.bleed_mm)
            {
                baked_images.push((island_idx, baked));
            }
        }
    }

    let page_streams: Vec<String> = selected_indices
        .iter()
        .map(|&page_num| {
            let (col, row) = active_pages[page_num - 1];
            build_page_stream(
                pattern,
                materials,
                &baked_images,
                title,
                options,
                config.paper_thickness_mm,
                PageGeometry {
                    page_num,
                    total_pages: total_unfiltered,
                    col,
                    row,
                    width_mm: pw,
                    height_mm: ph,
                    margin_mm: margin,
                },
            )
        })
        .collect();

    let bytes = assemble_pdf_document(
        &page_streams,
        &baked_images,
        title,
        pw * PT_PER_MM,
        ph * PT_PER_MM,
    );
    let summary = PdfExportSummary {
        page_count: selected_indices.len(),
        grid_cols,
        grid_rows,
        byte_len: bytes.len(),
    };
    (bytes, summary)
}

/// Exports an `UnfoldedPattern` directly to a multi-page `.pdf` file on disk.
pub fn write_pdf_file(
    path: &Path,
    pattern: &UnfoldedPattern,
    config: &UnfoldConfig,
    title: &str,
    options: &PdfExportOptions,
) -> Result<PdfExportSummary, IoError> {
    write_pdf_file_with_materials(path, pattern, &[], config, title, options)
}

/// Exports an `UnfoldedPattern` together with materials/textures to a multi-page `.pdf` file on disk.
pub fn write_pdf_file_with_materials(
    path: &Path,
    pattern: &UnfoldedPattern,
    materials: &[Material],
    config: &UnfoldConfig,
    title: &str,
    options: &PdfExportOptions,
) -> Result<PdfExportSummary, IoError> {
    let (bytes, summary) =
        export_pdf_bytes_with_materials(pattern, materials, config, title, options);
    fs::write(path, bytes)?;
    Ok(summary)
}

#[derive(Debug, Clone, Copy)]
struct PageGeometry {
    page_num: usize,
    total_pages: usize,
    col: usize,
    row: usize,
    width_mm: f64,
    height_mm: f64,
    margin_mm: f64,
}

impl PageGeometry {
    fn origin_mm(self) -> Vec2 {
        Vec2::new(
            self.col as f64 * self.width_mm,
            self.row as f64 * self.height_mm,
        )
    }

    /// Printable rectangle in sheet coordinates `(min_x, min_y, max_x, max_y)` in mm.
    fn printable_rect_mm(self) -> (f64, f64, f64, f64) {
        let origin = self.origin_mm();
        (
            origin.x + self.margin_mm,
            origin.y + self.margin_mm,
            origin.x + self.width_mm - self.margin_mm,
            origin.y + self.height_mm - self.margin_mm,
        )
    }

    fn contains_sheet_point(self, pt: Vec2) -> bool {
        let (min_x, min_y, max_x, max_y) = self.printable_rect_mm();
        pt.x >= min_x && pt.x <= max_x && pt.y >= min_y && pt.y <= max_y
    }

    /// Converts a 2D sheet coordinate (mm, Y-up) into PDF page points (Y-up).
    fn to_pdf_pt(self, sheet_mm: Vec2) -> (f64, f64) {
        let local = sheet_mm - self.origin_mm();
        (local.x * PT_PER_MM, local.y * PT_PER_MM)
    }
}

fn compute_page_grid(pattern: &UnfoldedPattern, pw: f64, ph: f64) -> (usize, usize) {
    if !pattern.sheet_bbox.is_valid() {
        return (1, 1);
    }
    let max_x = pattern.sheet_bbox.max.x.max(pw * 0.5);
    let max_y = pattern.sheet_bbox.max.y.max(ph * 0.5);
    let cols = (max_x / pw).ceil().clamp(1.0, 20.0) as usize;
    let rows = (max_y / ph).ceil().clamp(1.0, 20.0) as usize;
    (cols, rows)
}

fn poly_bbox_intersects_rect(pts: &[Vec2], rect: (f64, f64, f64, f64)) -> bool {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &p in pts {
        min_x = min_x.min(p.x);
        min_y = min_y.min(p.y);
        max_x = max_x.max(p.x);
        max_y = max_y.max(p.y);
    }
    max_x >= rect.0 && min_x <= rect.2 && max_y >= rect.1 && min_y <= rect.3
}

fn page_has_geometry(pattern: &UnfoldedPattern, page: PageGeometry, show_flaps: bool) -> bool {
    let rect = page.printable_rect_mm();
    pattern.islands.iter().any(|island| {
        if !island_intersects_page(island, page) {
            return false;
        }
        let face_hit = island.faces.iter().any(|face| {
            let pts = [
                island.to_sheet(face.vertices_2d[0]),
                island.to_sheet(face.vertices_2d[1]),
                island.to_sheet(face.vertices_2d[2]),
            ];
            poly_bbox_intersects_rect(&pts, rect)
        });
        if face_hit {
            return true;
        }
        show_flaps
            && island.flaps.iter().any(|flap| {
                let pts = [
                    island.to_sheet(flap.polygon[0]),
                    island.to_sheet(flap.polygon[1]),
                    island.to_sheet(flap.polygon[2]),
                    island.to_sheet(flap.polygon[3]),
                ];
                poly_bbox_intersects_rect(&pts, rect)
            })
    })
}

fn build_page_stream(
    pattern: &UnfoldedPattern,
    materials: &[Material],
    baked_images: &[(usize, BakedIslandImage)],
    title: &str,
    options: &PdfExportOptions,
    paper_thickness_mm: f64,
    page: PageGeometry,
) -> String {
    let mut s = String::with_capacity(8192);
    let w_pt = page.width_mm * PT_PER_MM;
    let h_pt = page.height_mm * PT_PER_MM;
    let m_pt = page.margin_mm * PT_PER_MM;

    // 1. Margin guides, registration marks, and header/footer outside the clip region
    if options.show_registration_marks {
        emit_registration_marks(&mut s, w_pt, h_pt, m_pt);
    }
    if options.show_header_footer {
        emit_header_footer(&mut s, pattern, title, paper_thickness_mm, page, w_pt, h_pt, m_pt);
    }

    // 2. Clip pattern artwork cleanly to the printable area
    let _ = writeln!(s, "q");
    if m_pt > 0.5 && w_pt > 2.0 * m_pt && h_pt > 2.0 * m_pt {
        let _ = writeln!(
            s,
            "{m_pt:.3} {m_pt:.3} {:.3} {:.3} re W n",
            w_pt - 2.0 * m_pt,
            h_pt - 2.0 * m_pt
        );
    }

    let min_fold_rad = options.min_fold_angle_deg.max(0.0).to_radians();

    if options.fill_faces {
        emit_pdf_fills(&mut s, pattern, materials, baked_images, page, options);
    }
    emit_pdf_folds(&mut s, pattern, page, options, min_fold_rad);
    emit_pdf_cuts(&mut s, pattern, page, options);
    emit_pdf_labels(&mut s, pattern, page, options);

    let _ = writeln!(s, "Q");
    s
}

fn emit_pdf_fills(
    s: &mut String,
    pattern: &UnfoldedPattern,
    materials: &[Material],
    baked_images: &[(usize, BakedIslandImage)],
    page: PageGeometry,
    options: &PdfExportOptions,
) {
    if options.show_flaps {
        for island in &pattern.islands {
            if !island_intersects_page(island, page) {
                continue;
            }
            for flap in &island.flaps {
                if options.color_flaps
                    && let Some(rgb) = flap.color_hint
                {
                    let r = (f64::from(rgb[0]) * 0.6 + 255.0 * 0.4) / 255.0;
                    let g = (f64::from(rgb[1]) * 0.6 + 255.0 * 0.4) / 255.0;
                    let b = (f64::from(rgb[2]) * 0.6 + 255.0 * 0.4) / 255.0;
                    let _ = writeln!(s, "{r:.3} {g:.3} {b:.3} rg");
                } else {
                    let _ = writeln!(s, "0.925 0.922 0.894 rg");
                }
                let p0 = page.to_pdf_pt(island.to_sheet(flap.polygon[0]));
                let p1 = page.to_pdf_pt(island.to_sheet(flap.polygon[1]));
                let p2 = page.to_pdf_pt(island.to_sheet(flap.polygon[2]));
                let p3 = page.to_pdf_pt(island.to_sheet(flap.polygon[3]));
                let _ = writeln!(
                    s,
                    "{:.3} {:.3} m {:.3} {:.3} l {:.3} {:.3} l {:.3} {:.3} l h f",
                    p0.0, p0.1, p1.0, p1.1, p2.0, p2.1, p3.0, p3.1
                );
            }
        }
    }

    for island in &pattern.islands {
        if !island_intersects_page(island, page) {
            continue;
        }
        for face in &island.faces {
            if let Some([r, g, b]) = face
                .material_id
                .and_then(|mid| materials.get(mid))
                .map(|mat| mat.representative_rgb(face.uvs))
            {
                let _ = writeln!(
                    s,
                    "{:.3} {:.3} {:.3} rg",
                    f64::from(r) / 255.0,
                    f64::from(g) / 255.0,
                    f64::from(b) / 255.0
                );
            } else {
                let _ = writeln!(s, "0.968 0.968 0.961 rg");
            }
            let p0 = page.to_pdf_pt(island.to_sheet(face.vertices_2d[0]));
            let p1 = page.to_pdf_pt(island.to_sheet(face.vertices_2d[1]));
            let p2 = page.to_pdf_pt(island.to_sheet(face.vertices_2d[2]));
            let _ = writeln!(
                s,
                "{:.3} {:.3} m {:.3} {:.3} l {:.3} {:.3} l h f",
                p0.0, p0.1, p1.0, p1.1, p2.0, p2.1
            );
        }
    }

    // Draw baked UV texture patches (with cut-edge bleed and alpha SMask) cleanly above base fills.
    for (img_idx, (island_idx, baked)) in baked_images.iter().enumerate() {
        let Some(island) = pattern.islands.get(*island_idx) else {
            continue;
        };
        if !island_intersects_page(island, page) {
            continue;
        }
        let bl_mm = baked.origin_mm;
        let (x_pt, y_pt) = page.to_pdf_pt(bl_mm);
        let w_pt = baked.width_mm * PT_PER_MM;
        let h_pt = baked.height_mm * PT_PER_MM;
        let _ = writeln!(s, "q");
        if options.bleed_mm <= 0.01 && !island.faces.is_empty() {
            for face in &island.faces {
                let p0 = page.to_pdf_pt(island.to_sheet(face.vertices_2d[0]));
                let p1 = page.to_pdf_pt(island.to_sheet(face.vertices_2d[1]));
                let p2 = page.to_pdf_pt(island.to_sheet(face.vertices_2d[2]));
                let _ = writeln!(
                    s,
                    "{:.3} {:.3} m {:.3} {:.3} l {:.3} {:.3} l h",
                    p0.0, p0.1, p1.0, p1.1, p2.0, p2.1
                );
            }
            let _ = writeln!(s, "W n");
        }
        let _ = writeln!(
            s,
            "{w_pt:.3} 0 0 {h_pt:.3} {x_pt:.3} {y_pt:.3} cm /Im{img_idx} Do Q"
        );
    }
}

fn emit_pdf_folds(
    s: &mut String,
    pattern: &UnfoldedPattern,
    page: PageGeometry,
    options: &PdfExportOptions,
    min_fold_rad: f64,
) {
    if !options.show_fold_lines {
        return;
    }
    let fold_w_pt = (options.fold_stroke_mm * PT_PER_MM).max(0.2);

    // Mountain folds (dashed red)
    let _ = writeln!(
        s,
        "1 J {fold_w_pt:.3} w 0.753 0.224 0.169 RG [{:.3} {:.3}] 0 d",
        options.mountain_dash_mm.0 * PT_PER_MM,
        options.mountain_dash_mm.1 * PT_PER_MM
    );
    emit_fold_segments(
        s,
        pattern,
        page,
        PatternEdgeKind::Mountain,
        options.show_flaps,
        min_fold_rad,
    );

    // Valley folds (dash-dot blue)
    let vd = options.valley_dash_mm;
    let _ = writeln!(
        s,
        "1 J {fold_w_pt:.3} w 0.145 0.388 0.922 RG [{:.3} {:.3} {:.3} {:.3}] 0 d",
        vd[0] * PT_PER_MM,
        vd[1] * PT_PER_MM,
        vd[2] * PT_PER_MM,
        vd[3] * PT_PER_MM
    );
    emit_fold_segments(
        s,
        pattern,
        page,
        PatternEdgeKind::Valley,
        options.show_flaps,
        min_fold_rad,
    );
}

fn emit_fold_segments(
    s: &mut String,
    pattern: &UnfoldedPattern,
    page: PageGeometry,
    kind: PatternEdgeKind,
    show_flaps: bool,
    min_fold_rad: f64,
) {
    for island in &pattern.islands {
        if !island_intersects_page(island, page) {
            continue;
        }
        for edge in &island.edges {
            if edge.kind == kind && edge.dihedral_angle_rad.abs() >= min_fold_rad {
                let a = page.to_pdf_pt(island.to_sheet(edge.p0));
                let b = page.to_pdf_pt(island.to_sheet(edge.p1));
                let _ = writeln!(s, "{:.3} {:.3} m {:.3} {:.3} l S", a.0, a.1, b.0, b.1);
            }
        }
        if show_flaps {
            for flap in &island.flaps {
                if flap.hinge_kind == kind {
                    let a = page.to_pdf_pt(island.to_sheet(flap.polygon[0]));
                    let b = page.to_pdf_pt(island.to_sheet(flap.polygon[3]));
                    let _ = writeln!(s, "{:.3} {:.3} m {:.3} {:.3} l S", a.0, a.1, b.0, b.1);
                }
            }
        }
    }
}

fn emit_pdf_cuts(
    s: &mut String,
    pattern: &UnfoldedPattern,
    page: PageGeometry,
    options: &PdfExportOptions,
) {
    let cut_w_pt = (options.cut_stroke_mm * PT_PER_MM).max(0.14);
    let cut_rgb = if options.cut_color_gray {
        "0.451 0.490 0.541"
    } else {
        "0.067 0.094 0.153"
    };
    let _ = writeln!(s, "1 J 1 j {cut_w_pt:.3} w {cut_rgb} RG [] 0 d");

    for island in &pattern.islands {
        if !island_intersects_page(island, page) {
            continue;
        }
        for edge in &island.edges {
            if edge.kind == PatternEdgeKind::Cut
                && (options.show_cut_lines || edge.is_cutout)
                && (!options.show_flaps || !edge.has_flap)
            {
                let a = page.to_pdf_pt(island.to_sheet(edge.p0));
                let b = page.to_pdf_pt(island.to_sheet(edge.p1));
                let _ = writeln!(s, "{:.3} {:.3} m {:.3} {:.3} l S", a.0, a.1, b.0, b.1);
            }
        }
        if options.show_flaps {
            for flap in &island.flaps {
                let p0 = page.to_pdf_pt(island.to_sheet(flap.polygon[0]));
                let q0 = page.to_pdf_pt(island.to_sheet(flap.polygon[1]));
                let q1 = page.to_pdf_pt(island.to_sheet(flap.polygon[2]));
                let p1 = page.to_pdf_pt(island.to_sheet(flap.polygon[3]));
                let _ = writeln!(
                    s,
                    "{:.3} {:.3} m {:.3} {:.3} l {:.3} {:.3} l {:.3} {:.3} l S",
                    p0.0, p0.1, q0.0, q0.1, q1.0, q1.1, p1.0, p1.1
                );
            }
        }
    }

    let stop_w_pt = (cut_w_pt * 1.4).max(0.8);
    let mut emitted_header = false;
    for island in &pattern.islands {
        if !island_intersects_page(island, page) {
            continue;
        }
        for edge in &island.edges {
            if edge.kind == PatternEdgeKind::Cut && edge.is_cardboard_stop && !edge.has_flap {
                if !emitted_header {
                    let _ = writeln!(
                        s,
                        "1 J 1 j {stop_w_pt:.3} w 0.761 0.420 0.078 RG [6.2 4.0] 0 d"
                    );
                    emitted_header = true;
                }
                let a = page.to_pdf_pt(island.to_sheet(edge.p0));
                let b = page.to_pdf_pt(island.to_sheet(edge.p1));
                let _ = writeln!(s, "{:.3} {:.3} m {:.3} {:.3} l S", a.0, a.1, b.0, b.1);
            }
        }
    }
}

#[allow(clippy::too_many_lines)]
fn emit_pdf_labels(
    s: &mut String,
    pattern: &UnfoldedPattern,
    page: PageGeometry,
    options: &PdfExportOptions,
) {
    if options.show_edge_ids {
        let _ = writeln!(s, "0.278 0.333 0.412 rg");
        for island in &pattern.islands {
            if !island_intersects_page(island, page) {
                continue;
            }
            for edge in &island.edges {
                let Some(pair_id) = edge.pair_id else {
                    continue;
                };
                let p0 = island.to_sheet(edge.p0);
                let p1 = island.to_sheet(edge.p1);
                let delta = p1 - p0;
                let len = delta.length();
                if len < 5.0 {
                    continue;
                }
                let inward = (delta * (1.0 / len)).perp();
                let pos = (p0 + p1) * 0.5 + inward * 2.5;
                if !page.contains_sheet_point(pos) {
                    continue;
                }
                let (x_pt, y_pt) = page.to_pdf_pt(pos);
                let label = pair_id.to_string();
                let approx_w = label.len() as f64 * 3.6;
                emit_pdf_text(s, x_pt - approx_w * 0.5, y_pt - 2.3, 6.8, &label);
            }
        }
    }

    if options.show_assembly_guides {
        let mut emitted_guide_style = false;
        for island in &pattern.islands {
            if !island_intersects_page(island, page) {
                continue;
            }
            for fp in &island.footprints {
                if fp.polyline.len() < 3 {
                    continue;
                }
                if !emitted_guide_style {
                    let _ = writeln!(s, "0.6 w 0.059 0.463 0.431 RG [4.8 3.2] 0 d");
                    emitted_guide_style = true;
                }
                let p0 = page.to_pdf_pt(island.to_sheet(fp.polyline[0]));
                let _ = write!(s, "{:.3} {:.3} m", p0.0, p0.1);
                for &pt in &fp.polyline[1..] {
                    let p = page.to_pdf_pt(island.to_sheet(pt));
                    let _ = write!(s, " {:.3} {:.3} l", p.0, p.1);
                }
                let _ = writeln!(s, " h S");
            }
            for pm in &island.phase_marks {
                let p0_mm = island.to_sheet(pm.origin);
                let p1_mm = island.to_sheet(pm.origin + pm.dir * pm.length_mm);
                let a = page.to_pdf_pt(p0_mm);
                let b = page.to_pdf_pt(p1_mm);
                let _ = writeln!(
                    s,
                    "0.95 w 0.059 0.463 0.431 RG [] 0 d {:.3} {:.3} m {:.3} {:.3} l S",
                    a.0, a.1, b.0, b.1
                );
                let _ = writeln!(s, "0.059 0.463 0.431 rg");
                emit_pdf_text(s, b.0 + 1.5, b.1 - 2.0, 5.2, pm.label);
            }
        }
        let _ = writeln!(s, "0.059 0.463 0.431 rg");
        for island in &pattern.islands {
            if !island_intersects_page(island, page) {
                continue;
            }
            for fp in &island.footprints {
                if fp.polyline.is_empty() || fp.label.is_empty() {
                    continue;
                }
                let mut sum = foldcraft_math::Vec2::new(0.0, 0.0);
                for &pt in &fp.polyline {
                    sum += island.to_sheet(pt);
                }
                let c = sum * (1.0 / fp.polyline.len() as f64);
                if page.contains_sheet_point(c) {
                    let (cx, cy) = page.to_pdf_pt(c);
                    let approx_w = fp.label.chars().count() as f64 * 2.5;
                    emit_pdf_text(s, cx - approx_w * 0.5, cy - 1.8, 4.6, &fp.label);
                }
            }
        }
    }

    if options.show_island_labels || options.show_component_names {
        let _ = writeln!(s, "0.392 0.455 0.545 rg");
        for island in &pattern.islands {
            if !island_intersects_page(island, page) {
                continue;
            }
            let Some(mut label) =
                island.display_label(options.show_island_labels, options.show_component_names)
            else {
                continue;
            };
            let bb = island.faces_sheet_bbox();
            let center = bb.center();
            if !page.contains_sheet_point(center) {
                continue;
            }
            if label.chars().count() > 26 {
                label = format!("{}..", label.chars().take(24).collect::<String>());
            }
            let (x_pt, y_pt) = page.to_pdf_pt(center);
            let avail_w = (bb.width() * PT_PER_MM * 0.88).max(24.0);
            let char_count = label.chars().count().max(1) as f64;
            let font_pt = (avail_w / (char_count * 0.54)).clamp(5.2, 9.5);
            let approx_w = char_count * font_pt * 0.54;
            emit_pdf_text(s, x_pt - approx_w * 0.5, y_pt - font_pt * 0.34, font_pt, &label);
        }
    }

    let _ = writeln!(s, "0.059 0.463 0.431 rg");
    for island in &pattern.islands {
        if !island_intersects_page(island, page) {
            continue;
        }
        let Some(badge) = island.quantity_badge() else {
            continue;
        };
        let bb = island.faces_sheet_bbox();
        let pos = foldcraft_math::Vec2::new(bb.max.x - 1.5, bb.max.y - 1.5);
        if page.contains_sheet_point(pos) {
            let (bx, by) = page.to_pdf_pt(pos);
            emit_pdf_text(s, bx - 9.0, by - 7.5, 7.5, &badge);
        }
    }
}

fn emit_registration_marks(s: &mut String, w_pt: f64, h_pt: f64, m_pt: f64) {
    let mark = 4.0 * PT_PER_MM;
    let corners = [
        (m_pt, m_pt),
        (w_pt - m_pt, m_pt),
        (w_pt - m_pt, h_pt - m_pt),
        (m_pt, h_pt - m_pt),
    ];

    let _ = writeln!(s, "0.5 w 0.55 0.60 0.68 RG [] 0 d");
    for (cx, cy) in corners {
        let _ = writeln!(
            s,
            "{:.3} {:.3} m {:.3} {:.3} l S {:.3} {:.3} m {:.3} {:.3} l S",
            cx - mark,
            cy,
            cx + mark,
            cy,
            cx,
            cy - mark,
            cx,
            cy + mark
        );
    }

    // Subtle dotted printable border
    let _ = writeln!(s, "0.35 w 0.78 0.82 0.87 RG [2 3] 0 d");
    let _ = writeln!(
        s,
        "{m_pt:.3} {m_pt:.3} {:.3} {:.3} re S",
        (w_pt - 2.0 * m_pt).max(1.0),
        (h_pt - 2.0 * m_pt).max(1.0)
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_header_footer(
    s: &mut String,
    pattern: &UnfoldedPattern,
    title: &str,
    paper_thickness_mm: f64,
    page: PageGeometry,
    w_pt: f64,
    h_pt: f64,
    m_pt: f64,
) {
    let any_cardboard = pattern.islands.iter().any(|i| i.backing.is_cardboard());
    let page_backing = pattern
        .islands
        .iter()
        .filter(|isl| island_intersects_page(isl, page))
        .map(|isl| isl.backing)
        .max();

    let header_y = (h_pt - m_pt + 4.0).min(h_pt - 10.0);
    let header_left = if let Some(b) = page_backing
        && b.is_cardboard()
    {
        let _ = writeln!(s, "0.60 0.35 0.06 rg");
        format!("FoldCraft  |  {title}  |  [{}]", b.sheet_banner())
    } else if any_cardboard {
        let _ = writeln!(s, "0.28 0.33 0.41 rg");
        format!("FoldCraft  |  {title}  |  Papier ({paper_thickness_mm:.2} mm)")
    } else {
        let _ = writeln!(s, "0.28 0.33 0.41 rg");
        format!("FoldCraft  |  {title}")
    };
    emit_pdf_text(s, m_pt, header_y, 8.5, &header_left);

    let _ = writeln!(s, "0.28 0.33 0.41 rg");
    let header_right = format!(
        "Seite {}/{}  (Raster {},{})  |  {:.0}x{:.0} mm  |  100% Massstab",
        page.page_num,
        page.total_pages,
        page.col + 1,
        page.row + 1,
        page.width_mm,
        page.height_mm
    );
    let est_right_w = header_right.len() as f64 * 4.2;
    emit_pdf_text(
        s,
        (w_pt - m_pt - est_right_w).max(m_pt + 120.0),
        header_y,
        7.8,
        &header_right,
    );

    // Footer legend + 50 mm calibration bar so the user can verify 100% printer scaling!
    let footer_y = (m_pt - 12.0).max(6.0);
    emit_pdf_text(
        s,
        m_pt,
        footer_y,
        7.2,
        "Durchgezogen = Schnitt   |   Gestrichelt (rot) = Bergfalte   |   Strich-Punkt (blau) = Talfalte",
    );

    let bar_len_pt = 50.0 * PT_PER_MM;
    let bar_x1 = w_pt - m_pt;
    let bar_x0 = (bar_x1 - bar_len_pt).max(m_pt + 200.0);
    let bar_y = footer_y + 2.5;
    let _ = writeln!(s, "0.6 w 0.28 0.33 0.41 RG [] 0 d");
    let _ = writeln!(
        s,
        "{bar_x0:.3} {bar_y:.3} m {bar_x1:.3} {bar_y:.3} l S \
         {bar_x0:.3} {:.3} m {bar_x0:.3} {:.3} l S \
         {bar_x1:.3} {:.3} m {bar_x1:.3} {:.3} l S",
        bar_y - 2.5,
        bar_y + 2.5,
        bar_y - 2.5,
        bar_y + 2.5
    );
    emit_pdf_text(s, bar_x0 - 46.0, footer_y, 7.0, "50 mm Test:");
}

fn emit_pdf_text(s: &mut String, x_pt: f64, y_pt: f64, size_pt: f64, text: &str) {
    let escaped = escape_pdf_string(text);
    let _ = writeln!(
        s,
        "BT /F1 {size_pt:.2} Tf {x_pt:.3} {y_pt:.3} Td ({escaped}) Tj ET"
    );
}

pub(crate) fn escape_pdf_string(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '(' => out.push_str("\\("),
            ')' => out.push_str("\\)"),
            // Map common German umlauts and symbols to WinAnsi / ASCII safely
            'ä' => out.push_str("\\344"),
            'ö' => out.push_str("\\366"),
            'ü' => out.push_str("\\374"),
            'Ä' => out.push_str("\\304"),
            'Ö' => out.push_str("\\326"),
            'Ü' => out.push_str("\\334"),
            'ß' => out.push_str("\\337"),
            '×' => out.push('x'),
            '°' => out.push_str("\\260"),
            c if c.is_ascii() && !c.is_ascii_control() => out.push(c),
            _ => out.push(' '),
        }
    }
    out
}

fn island_intersects_page(island: &UnfoldedIsland, page: PageGeometry) -> bool {
    if island.is_grouped_duplicate {
        return false;
    }
    let b = island.sheet_bbox();
    if !b.is_valid() {
        return false;
    }
    let origin = page.origin_mm();
    b.max.x >= origin.x - 1.0
        && b.min.x <= origin.x + page.width_mm + 1.0
        && b.max.y >= origin.y - 1.0
        && b.min.y <= origin.y + page.height_mm + 1.0
}

/// Assembles a valid PDF 1.4 binary with exact byte-offset `xref` table and optional Image XObjects.
#[allow(clippy::too_many_lines)]
pub(crate) fn assemble_pdf_document(
    page_streams: &[String],
    baked_images: &[(usize, BakedIslandImage)],
    title: &str,
    page_width_pt: f64,
    page_height_pt: f64,
) -> Vec<u8> {
    let mut pdf: Vec<u8> = Vec::with_capacity(16_384);
    pdf.extend_from_slice(b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n");

    // Object numbering:
    // 1 = Catalog
    // 2 = Pages
    // 3 = Helvetica Type1 Font (WinAnsiEncoding)
    // 4 = Info dictionary
    // For each baked image k in 0..M:
    //   5 + 2*k     = Soft-mask (/DeviceGray alpha) XObject
    //   5 + 2*k + 1 = RGB Image XObject referencing /SMask (5 + 2*k)
    // For each page i in 0..N:
    //   page_base + 2*i     = Content stream
    //   page_base + 2*i + 1 = Page object
    let image_count = baked_images.len();
    let page_base = 5 + image_count * 2;
    let total_objects = 4 + image_count * 2 + page_streams.len() * 2;
    let mut offsets: Vec<usize> = vec![0; total_objects + 1];

    // Object 1: Catalog
    offsets[1] = pdf.len();
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");

    // Object 2: Pages
    offsets[2] = pdf.len();
    let mut kids = String::new();
    for i in 0..page_streams.len() {
        let page_obj = page_base + i * 2 + 1;
        let _ = write!(kids, "{page_obj} 0 R ");
    }
    let pages_dict = format!(
        "2 0 obj\n<< /Type /Pages /Kids [ {kids}] /Count {} >>\nendobj\n",
        page_streams.len()
    );
    pdf.extend_from_slice(pages_dict.as_bytes());

    // Object 3: Built-in Helvetica Type1 font
    offsets[3] = pdf.len();
    pdf.extend_from_slice(
        b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>\nendobj\n",
    );

    // Object 4: Document Info
    offsets[4] = pdf.len();
    let info_obj = format!(
        "4 0 obj\n<< /Title ({}) /Creator (FoldCraft) /Producer (FoldCraft Pure-Rust PDF Engine) >>\nendobj\n",
        escape_pdf_string(title)
    );
    pdf.extend_from_slice(info_obj.as_bytes());

    // Image XObjects (SMask + RGB Image per textured island)
    let mut xobject_entries = String::new();
    for (k, (_, baked)) in baked_images.iter().enumerate() {
        let mask_id = 5 + k * 2;
        let img_id = mask_id + 1;
        let w = baked.image.width;
        let h = baked.image.height;

        let w_us = w as usize;
        let h_us = h as usize;
        let mut alpha = Vec::with_capacity(w_us * h_us);
        let mut rgb = Vec::with_capacity(w_us * h_us * 3);
        let row_bytes = w_us * 4;
        // `texture_bake` stores row 0 at smallest Y (bottom in Y-up); PDF image row 0 is top.
        for row in (0..h_us).rev() {
            let start = row * row_bytes;
            for px in baked.image.rgba[start..start + row_bytes].as_chunks::<4>().0 {
                rgb.push(px[0]);
                rgb.push(px[1]);
                rgb.push(px[2]);
                alpha.push(px[3]);
            }
        }

        // Image data is Flate-compressed; page content streams stay plain text.
        let alpha = zlib_compress(&alpha);
        let rgb = zlib_compress(&rgb);

        offsets[mask_id] = pdf.len();
        let mask_hdr = format!(
            "{mask_id} 0 obj\n<< /Type /XObject /Subtype /Image /Width {w} /Height {h} \
             /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode /Length {} >>\nstream\n",
            alpha.len()
        );
        pdf.extend_from_slice(mask_hdr.as_bytes());
        pdf.extend_from_slice(&alpha);
        pdf.extend_from_slice(b"\nendstream\nendobj\n");

        offsets[img_id] = pdf.len();
        let img_hdr = format!(
            "{img_id} 0 obj\n<< /Type /XObject /Subtype /Image /Width {w} /Height {h} \
             /ColorSpace /DeviceRGB /BitsPerComponent 8 /SMask {mask_id} 0 R /Filter /FlateDecode /Length {} >>\nstream\n",
            rgb.len()
        );
        pdf.extend_from_slice(img_hdr.as_bytes());
        pdf.extend_from_slice(&rgb);
        pdf.extend_from_slice(b"\nendstream\nendobj\n");

        let _ = write!(xobject_entries, "/Im{k} {img_id} 0 R ");
    }

    let xobj_res = if xobject_entries.is_empty() {
        String::new()
    } else {
        format!(" /XObject << {xobject_entries}>>")
    };

    // Content streams + Page objects
    for (i, stream) in page_streams.iter().enumerate() {
        let content_id = page_base + i * 2;
        let page_id = content_id + 1;

        offsets[content_id] = pdf.len();
        let header = format!(
            "{content_id} 0 obj\n<< /Length {} >>\nstream\n",
            stream.len()
        );
        pdf.extend_from_slice(header.as_bytes());
        pdf.extend_from_slice(stream.as_bytes());
        pdf.extend_from_slice(b"\nendstream\nendobj\n");

        offsets[page_id] = pdf.len();
        let page_obj = format!(
            "{page_id} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page_width_pt:.3} {page_height_pt:.3}] \
             /Resources << /Font << /F1 3 0 R >>{xobj_res} >> /Contents {content_id} 0 R >>\nendobj\n"
        );
        pdf.extend_from_slice(page_obj.as_bytes());
    }

    // Cross-reference table
    let xref_offset = pdf.len();
    let xref_header = format!("xref\n0 {}\n0000000000 65535 f \n", total_objects + 1);
    pdf.extend_from_slice(xref_header.as_bytes());
    for offset in offsets.iter().skip(1) {
        let entry = format!("{offset:010} 00000 n \n");
        pdf.extend_from_slice(entry.as_bytes());
    }

    let trailer = format!(
        "trailer\n<< /Size {} /Root 1 0 R /Info 4 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n",
        total_objects + 1
    );
    pdf.extend_from_slice(trailer.as_bytes());
    pdf
}

#[cfg(test)]
mod tests {
    use super::*;
    use foldcraft_core::{Command, CommandEngine, FoldKind, primitives};

    #[test]
    fn generates_valid_single_page_a4_pdf_with_calibration_bar_and_xref() {
        let cube = primitives::cube(40.0).expect("cube");
        let mut engine = CommandEngine::default();
        engine
            .execute(Command::LoadMesh {
                name: "Würfel".to_string(),
                mesh: cube,
            })
            .expect("load");
        engine.execute(Command::UnfoldAll).expect("unfold");

        let doc = engine.document();
        let pat = doc.pattern.as_ref().expect("pattern");
        let (bytes, summary) =
            export_pdf_bytes(pat, &doc.config, &doc.name, &PdfExportOptions::default());

        assert_eq!(summary.page_count, 1);
        assert!(bytes.starts_with(b"%PDF-1.4\n"));
        let text = String::from_utf8_lossy(&bytes);
        assert!(text.contains("/MediaBox [0 0 595.276 841.890]"));
        assert!(text.contains("50 mm Test:"));
        assert!(text.contains("xref"));
        assert!(text.ends_with("%%EOF\n"));
    }

    #[test]
    fn generates_multipage_pdf_when_large_islands_span_multiple_pages() {
        let big_cube = primitives::cube(120.0).expect("big cube");
        let mut engine = CommandEngine::default();
        engine
            .execute(Command::LoadMesh {
                name: "BigCube".to_string(),
                mesh: big_cube,
            })
            .expect("load");
        engine.execute(Command::UnfoldAll).expect("unfold");

        let m_edges: Vec<usize> = engine
            .document()
            .mesh
            .as_ref()
            .expect("mesh")
            .edges()
            .iter()
            .filter(|e| e.fold_kind == FoldKind::Mountain)
            .map(|e| e.id)
            .collect();
        for eid in m_edges {
            if engine
                .document()
                .pattern
                .as_ref()
                .expect("pat")
                .joined_edges
                .contains(&eid)
            {
                engine.execute(Command::ToggleCutEdge(eid)).expect("cut");
            }
        }

        let doc = engine.document();
        let pat = doc.pattern.as_ref().expect("pattern");
        let (bytes, summary) =
            export_pdf_bytes(pat, &doc.config, &doc.name, &PdfExportOptions::default());

        assert!(
            summary.page_count >= 3,
            "6 x 120mm cube faces should span >= 3 A4 pages, got {}",
            summary.page_count
        );
        let text = String::from_utf8_lossy(&bytes);
        assert!(text.contains(&format!("/Count {}", summary.page_count)));

        let filtered_opts = PdfExportOptions {
            page_range: Some("1, 3".to_string()),
            ..PdfExportOptions::default()
        };
        let (filtered_bytes, filtered_summary) =
            export_pdf_bytes(pat, &doc.config, &doc.name, &filtered_opts);
        assert_eq!(filtered_summary.page_count, 2);
        let filtered_text = String::from_utf8_lossy(&filtered_bytes);
        assert!(filtered_text.contains("/Count 2"));
    }

    #[test]
    fn parses_page_range_specs() {
        assert_eq!(parse_page_range("", 5), vec![1, 2, 3, 4, 5]);
        assert_eq!(parse_page_range("1-3, 5", 5), vec![1, 2, 3, 5]);
        assert_eq!(parse_page_range("4, 2-3, 2, 99", 5), vec![2, 3, 4]);
        assert_eq!(parse_page_range("-2, 4-", 5), vec![1, 2, 4, 5]);
        assert_eq!(parse_page_range("99", 5), [] as [usize; 0]);
    }

    #[test]
    fn print_defaults_and_gray_cut_lines_work() {
        let defaults = PdfExportOptions::default();
        assert!(defaults.bleed_mm.abs() < 1e-9);
        assert!(!defaults.show_cut_lines);
        assert!(!defaults.show_fold_lines);
        assert!(!defaults.show_edge_ids);
        assert!(!defaults.show_island_labels);
        assert!(!defaults.cut_color_gray);

        let cube = primitives::textured_cube(40.0).expect("textured cube");
        let mut engine = CommandEngine::default();
        engine
            .execute(Command::LoadMesh {
                name: "PrintCube".to_string(),
                mesh: cube,
            })
            .expect("load");
        engine.execute(Command::UnfoldAll).expect("unfold");

        let doc = engine.document();
        let mesh = doc.mesh.as_ref().expect("mesh");
        let pat = doc.pattern.as_ref().expect("pattern");

        let gray_opts = PdfExportOptions {
            cut_color_gray: true,
            cut_stroke_mm: 0.70,
            show_header_footer: false,
            ..defaults
        };
        let (gray_bytes, _) =
            export_pdf_bytes_with_materials(pat, mesh.materials(), &doc.config, &doc.name, &gray_opts);
        let gray_text = String::from_utf8_lossy(&gray_bytes);
        assert!(gray_text.contains("0.451 0.490 0.541 RG"));
        assert!(gray_text.contains("1.984 w"));
        assert!(gray_text.contains("W n\n"));
        assert!(!gray_text.contains("0.753 0.224 0.169 RG"));
        assert!(!gray_text.contains("0.145 0.388 0.922 RG"));
    }
}
