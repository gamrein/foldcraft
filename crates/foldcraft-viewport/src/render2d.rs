//! Builds a painter-ready 2D pattern sheet scene including multi-page paper
//! grid, print margins, glue flaps, cut-edge pair IDs, live overlap/margin
//! warnings, bidirectional hover/selection highlights, fold/cut edges, and island labels.

use std::collections::BTreeSet;

use foldcraft_core::{Material, PatternEdgeKind, UnfoldConfig, UnfoldedPattern};
use foldcraft_math::{BBox2, Vec2};

use crate::picking::effective_transform;
use crate::{
    Color, DrawLabel, DrawLine, DrawRect, DrawTriangle, InteractionState, LineStyle, Rect2,
    SheetCamera2D, ToolMode, palette,
};

/// Display options for the 2D pattern sheet viewport.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct View2DOptions {
    pub show_page_grid: bool,
    pub show_page_margins: bool,
    pub show_flat_edges: bool,
    pub fill_islands: bool,
    pub show_textures: bool,
    pub show_flaps: bool,
    pub show_edge_ids: bool,
    pub show_island_labels: bool,
    /// Hide mountain/valley fold lines flatter than this angle (in degrees).
    pub min_fold_angle_deg: f64,
}

impl Default for View2DOptions {
    fn default() -> Self {
        Self {
            show_page_grid: true,
            show_page_margins: true,
            show_flat_edges: false,
            fill_islands: true,
            show_textures: true,
            show_flaps: true,
            show_edge_ids: true,
            show_island_labels: true,
            min_fold_angle_deg: 5.0,
        }
    }
}

/// Complete frame geometry produced for the 2D pattern viewport.
#[derive(Debug, Clone, Default)]
pub struct Scene2D {
    pub page_rects: Vec<DrawRect>,
    pub page_labels: Vec<DrawLabel>,
    pub triangles: Vec<DrawTriangle>,
    pub lines: Vec<DrawLine>,
    pub overlay_rects: Vec<DrawRect>,
    pub highlight_lines: Vec<DrawLine>,
    pub island_labels: Vec<DrawLabel>,
    pub page_cols: usize,
    pub page_rows: usize,
    pub overlapping_islands: BTreeSet<usize>,
    pub out_of_margin_islands: BTreeSet<usize>,
}

/// Computes the millimeter bounding box covering the page grid required for `pattern`.
pub fn sheet_pages_bbox(
    pattern: Option<&UnfoldedPattern>,
    config: &UnfoldConfig,
) -> (usize, usize, BBox2) {
    let pw = config.page_width_mm.max(20.0);
    let ph = config.page_height_mm.max(20.0);

    let (cols, rows) = if let Some(pat) = pattern
        && pat.sheet_bbox.is_valid()
    {
        let max_x = pat.sheet_bbox.max.x.max(pw * 0.5);
        let max_y = pat.sheet_bbox.max.y.max(ph * 0.5);
        let cols = (max_x / pw).ceil().clamp(1.0, 20.0) as usize;
        let rows = (max_y / ph).ceil().clamp(1.0, 20.0) as usize;
        (cols, rows)
    } else {
        (1, 1)
    };

    let bbox = BBox2 {
        min: Vec2::ZERO,
        max: Vec2::new(cols as f64 * pw, rows as f64 * ph),
    };
    (cols, rows, bbox)
}

/// Builds the 2D sheet scene without interactive overlays or materials.
pub fn build_scene_2d(
    pattern: Option<&UnfoldedPattern>,
    config: &UnfoldConfig,
    camera: &SheetCamera2D,
    viewport: Rect2,
    options: &View2DOptions,
) -> Scene2D {
    build_scene_2d_full(
        pattern,
        &[],
        config,
        camera,
        viewport,
        options,
        &InteractionState::default(),
    )
}

/// Builds the 2D sheet scene with live hover sync, flaps, edge IDs, selection frames,
/// drag preview, and overlap/margin warnings (without materials).
pub fn build_scene_2d_interactive(
    pattern: Option<&UnfoldedPattern>,
    config: &UnfoldConfig,
    camera: &SheetCamera2D,
    viewport: Rect2,
    options: &View2DOptions,
    interaction: &InteractionState,
) -> Scene2D {
    build_scene_2d_full(
        pattern,
        &[],
        config,
        camera,
        viewport,
        options,
        interaction,
    )
}

/// Builds the complete 2D sheet scene including `.mtl` materials, UV texture triangles,
/// tinted glue flaps, live hover/selection highlights, and warnings.
pub fn build_scene_2d_full(
    pattern: Option<&UnfoldedPattern>,
    materials: &[Material],
    config: &UnfoldConfig,
    camera: &SheetCamera2D,
    viewport: Rect2,
    options: &View2DOptions,
    interaction: &InteractionState,
) -> Scene2D {
    let mut scene = Scene2D::default();

    let preview_pattern_owned = pattern.and_then(|pat| {
        let (drag_id, drag_tr) = interaction.live_island_override?;
        let mut cloned = pat.clone();
        if let Some(island) = cloned.islands.iter_mut().find(|i| i.id == drag_id) {
            island.transform = drag_tr;
        }
        cloned.recompute_sheet_bbox();
        Some(cloned)
    });
    let active_pattern = preview_pattern_owned.as_ref().or(pattern);

    let (cols, rows, _) = sheet_pages_bbox(active_pattern, config);
    scene.page_cols = cols;
    scene.page_rows = rows;

    if options.show_page_grid {
        push_page_grid(&mut scene, cols, rows, config, camera, viewport, *options);
    }

    let Some(pat) = active_pattern else {
        return scene;
    };

    scene.overlapping_islands = pat.overlapping_islands(config.overlap_epsilon_mm);
    scene.out_of_margin_islands = pat.out_of_margin_islands(config);

    push_island_fills(
        &mut scene,
        pat,
        materials,
        config.flaps.color_flaps,
        camera,
        viewport,
        *options,
        interaction,
    );
    push_pattern_edges(&mut scene, pat, camera, viewport, *options, interaction);
    push_pattern_overlays(&mut scene, pat, camera, viewport, *options, interaction);
    scene
}

fn push_page_grid(
    scene: &mut Scene2D,
    cols: usize,
    rows: usize,
    config: &UnfoldConfig,
    camera: &SheetCamera2D,
    viewport: Rect2,
    options: View2DOptions,
) {
    let pw = config.page_width_mm.max(20.0);
    let ph = config.page_height_mm.max(20.0);
    let margin = config.page_margin_mm.clamp(0.0, pw.min(ph) * 0.4);

    let mut page_num = 1usize;
    for row in 0..rows {
        for col in 0..cols {
            let x0 = col as f64 * pw;
            let y0 = row as f64 * ph;
            let tl = camera.mm_to_screen(Vec2::new(x0, y0), viewport);
            let br = camera.mm_to_screen(Vec2::new(x0 + pw, y0 + ph), viewport);
            let page_rect = Rect2::new(tl.x, tl.y, br.x - tl.x, br.y - tl.y);

            scene.page_rects.push(DrawRect {
                rect: Rect2::new(
                    page_rect.x + 4.0,
                    page_rect.y + 4.0,
                    page_rect.width,
                    page_rect.height,
                ),
                fill: Some(palette::PAPER_SHADOW),
                stroke: None,
            });
            scene.page_rects.push(DrawRect {
                rect: page_rect,
                fill: Some(palette::PAPER_FILL),
                stroke: Some((palette::PAPER_BORDER, 1.0, LineStyle::Solid)),
            });

            if options.show_page_margins && margin > 0.0 {
                let mtl = camera.mm_to_screen(Vec2::new(x0 + margin, y0 + margin), viewport);
                let mbr =
                    camera.mm_to_screen(Vec2::new(x0 + pw - margin, y0 + ph - margin), viewport);
                scene.page_rects.push(DrawRect {
                    rect: Rect2::new(mtl.x, mtl.y, mbr.x - mtl.x, mbr.y - mtl.y),
                    fill: None,
                    stroke: Some((palette::PAPER_MARGIN, 0.85, LineStyle::Dotted)),
                });
            }

            scene.page_labels.push(DrawLabel {
                pos: Vec2::new(page_rect.x + 8.0, page_rect.y + 12.0),
                text: format!("Seite {page_num} ({pw:.0}×{ph:.0} mm)"),
                color: palette::LABEL_MUTED,
                size_px: 10.5,
                centered: false,
            });
            page_num += 1;
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn push_island_fills(
    scene: &mut Scene2D,
    pattern: &UnfoldedPattern,
    materials: &[Material],
    color_flaps: bool,
    camera: &SheetCamera2D,
    viewport: Rect2,
    options: View2DOptions,
    interaction: &InteractionState,
) {
    if !options.fill_islands {
        return;
    }

    for island in &pattern.islands {
        let transform =
            effective_transform(island.id, island.transform, interaction.live_island_override);

        // Glue flaps first (warm parchment or lightly tinted fill behind main faces)
        if options.show_flaps {
            for flap in &island.flaps {
                let mut flap_fill = if color_flaps
                    && let Some(rgb) = flap.color_hint
                {
                    Color::rgb(rgb[0], rgb[1], rgb[2]).blend(Color::rgb(255, 255, 255), 0.42)
                } else {
                    palette::FLAP_FILL
                };
                if interaction.selected_flap_edges.contains(&flap.mesh_edge_id) {
                    flap_fill = flap_fill.blend(palette::FLAP_SELECTED, 0.55);
                } else if interaction.tool == ToolMode::EditFlaps
                    && interaction.hovered_edge == Some(flap.mesh_edge_id)
                {
                    flap_fill = flap_fill.blend(palette::FLAP_ARROW_ACTIVE, 0.42);
                }
                for tri in flap.triangles() {
                    let p0 = camera.mm_to_screen(transform.apply(tri[0]), viewport);
                    let p1 = camera.mm_to_screen(transform.apply(tri[1]), viewport);
                    let p2 = camera.mm_to_screen(transform.apply(tri[2]), viewport);
                    scene.triangles.push(DrawTriangle {
                        points: [p0, p1, p2],
                        fill: flap_fill,
                        material_id: None,
                        uvs: None,
                        texture_tint: Color::rgb(255, 255, 255),
                        depth: 0.0,
                        face_id: usize::MAX,
                    });
                }
            }
        }

        let is_overlap = scene.overlapping_islands.contains(&island.id);
        let is_margin_warn = scene.out_of_margin_islands.contains(&island.id);
        let is_selected = interaction.selected_island == Some(island.id);
        let state_fill = if is_overlap {
            palette::ISLAND_OVERLAP_FILL
        } else if is_margin_warn {
            palette::ISLAND_MARGIN_FILL
        } else if is_selected {
            palette::ISLAND_SELECTED_FILL
        } else {
            palette::ISLAND_FILL
        };

        for face in &island.faces {
            let mat = face.material_id.and_then(|mid| materials.get(mid));
            let is_textured = options.show_textures
                && mat.is_some_and(|m| m.diffuse_texture.is_some())
                && face.uvs.is_some();

            let mut fill = if options.show_textures
                && let Some(m) = mat
            {
                let rgb = m.representative_rgb(face.uvs);
                let mut c = Color::rgb(rgb[0], rgb[1], rgb[2]);
                if is_overlap {
                    c = c.blend(palette::OVERLAP_WARNING, 0.30);
                } else if is_margin_warn {
                    c = c.blend(palette::MARGIN_WARNING, 0.25);
                } else if is_selected {
                    c = c.blend(palette::ISLAND_SELECT_TINT_3D, 0.38);
                }
                c
            } else if is_selected {
                state_fill.blend(palette::ISLAND_SELECT_TINT_3D, 0.25)
            } else {
                state_fill
            };

            let mut texture_tint = mat.map_or(Color::rgb(255, 255, 255), |m| {
                Color::rgb(m.diffuse_color[0], m.diffuse_color[1], m.diffuse_color[2])
            });
            if is_overlap {
                texture_tint = texture_tint.blend(palette::OVERLAP_WARNING, 0.28);
            } else if is_margin_warn {
                texture_tint = texture_tint.blend(palette::MARGIN_WARNING, 0.22);
            } else if is_selected {
                texture_tint = texture_tint.blend(palette::ISLAND_SELECT_TINT_3D, 0.38);
            }
            if interaction.hovered_face == Some(face.face_id) {
                fill = if mat.is_some() && options.show_textures {
                    fill.blend(palette::FACE_HOVER_FILL_2D, 0.45)
                } else {
                    palette::FACE_HOVER_FILL_2D
                };
                texture_tint = texture_tint.blend(palette::FACE_HOVER_FILL_2D, 0.35);
            }

            let gpu_uvs = if is_textured {
                face.uvs.map(|[u0, u1, u2]| {
                    [
                        Vec2::new(u0.x, 1.0 - u0.y),
                        Vec2::new(u1.x, 1.0 - u1.y),
                        Vec2::new(u2.x, 1.0 - u2.y),
                    ]
                })
            } else {
                None
            };

            let p0 = camera.mm_to_screen(transform.apply(face.vertices_2d[0]), viewport);
            let p1 = camera.mm_to_screen(transform.apply(face.vertices_2d[1]), viewport);
            let p2 = camera.mm_to_screen(transform.apply(face.vertices_2d[2]), viewport);
            scene.triangles.push(DrawTriangle {
                points: [p0, p1, p2],
                fill,
                material_id: is_textured.then_some(face.material_id).flatten(),
                uvs: gpu_uvs,
                texture_tint,
                depth: 0.0,
                face_id: face.face_id,
            });
        }
    }
}

fn push_pattern_edges(
    scene: &mut Scene2D,
    pattern: &UnfoldedPattern,
    camera: &SheetCamera2D,
    viewport: Rect2,
    options: View2DOptions,
    interaction: &InteractionState,
) {
    let draw_order = [
        PatternEdgeKind::Flat,
        PatternEdgeKind::Mountain,
        PatternEdgeKind::Valley,
        PatternEdgeKind::Cut,
    ];
    let min_fold_rad = options.min_fold_angle_deg.max(0.0).to_radians();
    for kind in draw_order {
        if kind == PatternEdgeKind::Flat && !options.show_flat_edges {
            continue;
        }
        let (color, width_px, style) = edge_style(kind);
        for island in &pattern.islands {
            let transform =
                effective_transform(island.id, island.transform, interaction.live_island_override);
            for edge in &island.edges {
                if edge.kind != kind {
                    continue;
                }
                if matches!(kind, PatternEdgeKind::Mountain | PatternEdgeKind::Valley)
                    && edge.dihedral_angle_rad.abs() < min_fold_rad
                {
                    continue;
                }
                if kind == PatternEdgeKind::Cut && options.show_flaps && edge.has_flap {
                    continue;
                }
                let p0 = camera.mm_to_screen(transform.apply(edge.p0), viewport);
                let p1 = camera.mm_to_screen(transform.apply(edge.p1), viewport);
                scene.lines.push(DrawLine {
                    p0,
                    p1,
                    color,
                    width_px,
                    style,
                });
            }

            if options.show_flaps {
                for flap in &island.flaps {
                    if kind == PatternEdgeKind::Cut {
                        // Draw 3 outer cut segments of the trapezoid flap
                        let pts = [
                            camera.mm_to_screen(transform.apply(flap.polygon[0]), viewport),
                            camera.mm_to_screen(transform.apply(flap.polygon[1]), viewport),
                            camera.mm_to_screen(transform.apply(flap.polygon[2]), viewport),
                            camera.mm_to_screen(transform.apply(flap.polygon[3]), viewport),
                        ];
                        for seg in 0..3 {
                            scene.lines.push(DrawLine {
                                p0: pts[seg],
                                p1: pts[seg + 1],
                                color,
                                width_px: 1.35,
                                style: LineStyle::Solid,
                            });
                        }
                    } else if flap.hinge_kind == kind {
                        let p0 = camera.mm_to_screen(transform.apply(flap.polygon[0]), viewport);
                        let p1 = camera.mm_to_screen(transform.apply(flap.polygon[3]), viewport);
                        scene.lines.push(DrawLine {
                            p0,
                            p1,
                            color,
                            width_px,
                            style,
                        });
                    }
                }
            }
        }
    }
}

fn edge_style(kind: PatternEdgeKind) -> (crate::Color, f64, LineStyle) {
    match kind {
        PatternEdgeKind::Cut => (palette::CUT_LINE_2D, 1.65, LineStyle::Solid),
        PatternEdgeKind::Mountain => (palette::MOUNTAIN_FOLD, 1.25, LineStyle::Dashed),
        PatternEdgeKind::Valley => (palette::VALLEY_FOLD, 1.25, LineStyle::DashDot),
        PatternEdgeKind::Flat => (palette::FLAT_SEAM, 0.85, LineStyle::Dotted),
    }
}

fn push_hovered_edge_highlights(
    scene: &mut Scene2D,
    pattern: &UnfoldedPattern,
    camera: &SheetCamera2D,
    viewport: Rect2,
    interaction: &InteractionState,
) {
    let Some(hovered_eid) = interaction.hovered_edge else {
        return;
    };
    for island in &pattern.islands {
        let transform =
            effective_transform(island.id, island.transform, interaction.live_island_override);
        for edge in &island.edges {
            if edge.mesh_edge_id != hovered_eid {
                continue;
            }
            let color = match interaction.tool {
                ToolMode::CutJoin => {
                    if edge.kind == PatternEdgeKind::Cut {
                        palette::ACTION_JOIN_PREVIEW
                    } else {
                        palette::ACTION_CUT_PREVIEW
                    }
                }
                ToolMode::EditFlaps => palette::ACTION_JOIN_PREVIEW,
                ToolMode::Navigate | ToolMode::MoveRotateIsland => palette::HOVER_EDGE,
            };
            let p0 = camera.mm_to_screen(transform.apply(edge.p0), viewport);
            let p1 = camera.mm_to_screen(transform.apply(edge.p1), viewport);
            scene.highlight_lines.push(DrawLine {
                p0,
                p1,
                color,
                width_px: 3.4,
                style: LineStyle::Solid,
            });
        }
    }
}

/// Draws a crisp 2D directional arrow (shaft + chevron wings) from `start` to `tip`.
fn push_arrow_2d(
    lines: &mut Vec<DrawLine>,
    start: Vec2,
    tip: Vec2,
    color: Color,
    width_px: f64,
) {
    let delta = tip - start;
    let len = delta.length();
    if len < 2.0 {
        return;
    }
    let dir = delta * (1.0 / len);
    let perp = Vec2::new(-dir.y, dir.x);
    let head_len = (len * 0.42).clamp(4.0, 9.0);
    let wing_w = head_len * 0.62;
    let base = tip - dir * head_len;

    lines.push(DrawLine {
        p0: start,
        p1: tip,
        color,
        width_px,
        style: LineStyle::Solid,
    });
    lines.push(DrawLine {
        p0: tip,
        p1: base + perp * wing_w,
        color,
        width_px,
        style: LineStyle::Solid,
    });
    lines.push(DrawLine {
        p0: tip,
        p1: base - perp * wing_w,
        color,
        width_px,
        style: LineStyle::Solid,
    });
}

fn push_cross_marker_2d(lines: &mut Vec<DrawLine>, center: Vec2, radius_px: f64, color: Color) {
    lines.push(DrawLine {
        p0: Vec2::new(center.x - radius_px, center.y - radius_px),
        p1: Vec2::new(center.x + radius_px, center.y + radius_px),
        color,
        width_px: 2.2,
        style: LineStyle::Solid,
    });
    lines.push(DrawLine {
        p0: Vec2::new(center.x - radius_px, center.y + radius_px),
        p1: Vec2::new(center.x + radius_px, center.y - radius_px),
        color,
        width_px: 2.2,
        style: LineStyle::Solid,
    });
}

/// Renders Pepakura-style directional arrows indicating which island owns each glue flap,
/// plus multi-selected flap outlines and the active 2D marquee selection box.
#[allow(clippy::too_many_lines)]
fn push_flap_arrows_and_selection(
    scene: &mut Scene2D,
    pattern: &UnfoldedPattern,
    camera: &SheetCamera2D,
    viewport: Rect2,
    options: View2DOptions,
    interaction: &InteractionState,
) {
    let in_flap_mode = interaction.tool == ToolMode::EditFlaps;
    let has_selection = !interaction.selected_flap_edges.is_empty();

    if in_flap_mode || has_selection {
        // Track which mesh edge IDs currently carry an active flap anywhere in the pattern.
        let mut edges_with_flap = std::collections::BTreeSet::new();
        for island in &pattern.islands {
            for flap in &island.flaps {
                edges_with_flap.insert(flap.mesh_edge_id);
            }
        }

        for island in &pattern.islands {
            let transform =
                effective_transform(island.id, island.transform, interaction.live_island_override);

            // Highlight both partner edges of any multi-selected flap seam in bright amber.
            if has_selection {
                for edge in &island.edges {
                    if edge.kind == PatternEdgeKind::Cut
                        && interaction.selected_flap_edges.contains(&edge.mesh_edge_id)
                    {
                        let p0 = camera.mm_to_screen(transform.apply(edge.p0), viewport);
                        let p1 = camera.mm_to_screen(transform.apply(edge.p1), viewport);
                        scene.highlight_lines.push(DrawLine {
                            p0,
                            p1,
                            color: palette::FLAP_SELECTED,
                            width_px: 3.0,
                            style: LineStyle::Solid,
                        });
                    }
                }
            }

            // Draw directional Pepakura arrows pointing outward into each owning glue flap.
            if options.show_flaps {
                for flap in &island.flaps {
                    let is_sel = interaction.selected_flap_edges.contains(&flap.mesh_edge_id);
                    let is_hov = interaction.hovered_edge == Some(flap.mesh_edge_id);
                    if !in_flap_mode && !is_sel {
                        continue;
                    }

                    let b0 = camera.mm_to_screen(transform.apply(flap.polygon[0]), viewport);
                    let q0 = camera.mm_to_screen(transform.apply(flap.polygon[1]), viewport);
                    let q1 = camera.mm_to_screen(transform.apply(flap.polygon[2]), viewport);
                    let b1 = camera.mm_to_screen(transform.apply(flap.polygon[3]), viewport);

                    if is_sel {
                        let pts = [b0, q0, q1, b1];
                        for seg in 0..3 {
                            scene.highlight_lines.push(DrawLine {
                                p0: pts[seg],
                                p1: pts[seg + 1],
                                color: palette::FLAP_SELECTED,
                                width_px: 2.2,
                                style: LineStyle::Solid,
                            });
                        }
                    }

                    let hinge_mid = (b0 + b1) * 0.5;
                    let tip_mid = (q0 + q1) * 0.5;
                    let out_vec = tip_mid - hinge_mid;
                    let flap_h_px = out_vec.length();
                    let edge_len_px = b0.distance(b1);
                    if !is_sel && !is_hov && (edge_len_px < 12.0 || flap_h_px < 3.0) {
                        continue;
                    }
                    let Some(out_dir) = out_vec.normalized() else {
                        continue;
                    };

                    let tail_len = if is_sel || is_hov {
                        (flap_h_px * 0.7).clamp(6.0, 12.0)
                    } else {
                        (flap_h_px * 0.5).clamp(4.0, 8.0)
                    };
                    let head_len = if is_sel || is_hov {
                        (flap_h_px * 1.15).clamp(9.0, 18.0)
                    } else {
                        (flap_h_px * 0.95).clamp(6.5, 13.0)
                    };
                    let arrow_start = hinge_mid - out_dir * tail_len;
                    let arrow_tip = hinge_mid + out_dir * head_len;
                    let (arrow_color, arrow_w) = if is_sel {
                        (palette::FLAP_SELECTED, 2.5)
                    } else if is_hov {
                        (palette::FLAP_ARROW_ACTIVE, 2.6)
                    } else {
                        (palette::FLAP_ARROW_SUBTLE, 1.6)
                    };
                    let target_lines = if is_sel || is_hov {
                        &mut scene.highlight_lines
                    } else {
                        &mut scene.lines
                    };
                    push_arrow_2d(target_lines, arrow_start, arrow_tip, arrow_color, arrow_w);
                }
            }

            // Show a crisp 'x' marker on hovered or selected cut seams whose flap is turned Off.
            for edge in &island.edges {
                if edge.kind != PatternEdgeKind::Cut {
                    continue;
                }
                let is_sel = interaction.selected_flap_edges.contains(&edge.mesh_edge_id);
                let is_hov = in_flap_mode && interaction.hovered_edge == Some(edge.mesh_edge_id);
                if (is_sel || is_hov) && !edges_with_flap.contains(&edge.mesh_edge_id) {
                    let p0 = camera.mm_to_screen(transform.apply(edge.p0), viewport);
                    let p1 = camera.mm_to_screen(transform.apply(edge.p1), viewport);
                    push_cross_marker_2d(
                        &mut scene.highlight_lines,
                        (p0 + p1) * 0.5,
                        4.5,
                        palette::ACTION_CUT_PREVIEW,
                    );
                }
            }
        }
    }

    if let Some(marquee) = interaction.marquee_rect_2d {
        scene.overlay_rects.push(DrawRect {
            rect: marquee,
            fill: Some(palette::MARQUEE_FILL),
            stroke: Some((palette::FLAP_SELECTED, 1.8, LineStyle::Dashed)),
        });
    }
}

fn transformed_island_bboxes(
    island: &foldcraft_core::UnfoldedIsland,
    transform: foldcraft_math::Transform2D,
) -> (BBox2, BBox2) {
    let mut bbox = BBox2::empty();
    let mut faces_bbox = BBox2::empty();
    for f in &island.faces {
        for &p in &f.vertices_2d {
            let sp = transform.apply(p);
            bbox.expand_point(sp);
            faces_bbox.expand_point(sp);
        }
    }
    for flap in &island.flaps {
        for &p in &flap.polygon {
            bbox.expand_point(transform.apply(p));
        }
    }
    (bbox, faces_bbox)
}

fn push_pattern_overlays(
    scene: &mut Scene2D,
    pattern: &UnfoldedPattern,
    camera: &SheetCamera2D,
    viewport: Rect2,
    options: View2DOptions,
    interaction: &InteractionState,
) {
    push_hovered_edge_highlights(scene, pattern, camera, viewport, interaction);
    push_flap_arrows_and_selection(scene, pattern, camera, viewport, options, interaction);

    for island in &pattern.islands {
        let transform =
            effective_transform(island.id, island.transform, interaction.live_island_override);
        let (bbox, faces_bbox) = transformed_island_bboxes(island, transform);
        if !bbox.is_valid() {
            continue;
        }
        let is_overlap = scene.overlapping_islands.contains(&island.id);
        let is_margin_warn = scene.out_of_margin_islands.contains(&island.id);
        let is_selected = interaction.selected_island == Some(island.id);

        if is_selected {
            // Crisp sky-blue contour around all exterior edges of the selected island.
            for edge in &island.edges {
                if edge.kind == PatternEdgeKind::Cut {
                    let p0 = camera.mm_to_screen(transform.apply(edge.p0), viewport);
                    let p1 = camera.mm_to_screen(transform.apply(edge.p1), viewport);
                    scene.lines.push(DrawLine {
                        p0,
                        p1,
                        color: palette::SELECTION_BORDER,
                        width_px: 2.8,
                        style: LineStyle::Solid,
                    });
                }
            }
        }

        if is_selected || is_overlap || is_margin_warn {
            let tl = camera.mm_to_screen(bbox.min, viewport);
            let br = camera.mm_to_screen(bbox.max, viewport);
            let pad = 3.0;
            let (color, width, style) = if is_selected {
                (palette::SELECTION_BORDER, 2.0, LineStyle::Dashed)
            } else if is_overlap {
                (palette::OVERLAP_WARNING, 1.8, LineStyle::Dashed)
            } else {
                (palette::MARGIN_WARNING, 1.4, LineStyle::Dotted)
            };
            scene.overlay_rects.push(DrawRect {
                rect: Rect2::new(
                    tl.x - pad,
                    tl.y - pad,
                    (br.x - tl.x) + 2.0 * pad,
                    (br.y - tl.y) + 2.0 * pad,
                ),
                fill: None,
                stroke: Some((color, width, style)),
            });
        }

        if options.show_edge_ids {
            push_edge_pair_labels(scene, island, camera, viewport, interaction);
        }

        if options.show_island_labels {
            let suffix = if is_overlap {
                " !"
            } else if is_margin_warn {
                " *"
            } else {
                ""
            };
            let label_color = if is_overlap {
                palette::OVERLAP_WARNING
            } else if is_selected {
                palette::SELECTION_BORDER
            } else {
                palette::LABEL_MUTED
            };
            scene.island_labels.push(DrawLabel {
                pos: camera.mm_to_screen(faces_bbox.center(), viewport),
                text: format!("#{}{suffix}", island.id + 1),
                color: label_color,
                size_px: 12.0,
                centered: true,
            });
        }
    }
}

fn push_edge_pair_labels(
    scene: &mut Scene2D,
    island: &foldcraft_core::UnfoldedIsland,
    camera: &SheetCamera2D,
    viewport: Rect2,
    interaction: &InteractionState,
) {
    let transform =
        effective_transform(island.id, island.transform, interaction.live_island_override);
    for edge in &island.edges {
        let Some(pair_id) = edge.pair_id else {
            continue;
        };
        let p0 = camera.mm_to_screen(transform.apply(edge.p0), viewport);
        let p1 = camera.mm_to_screen(transform.apply(edge.p1), viewport);
        let seg = p1 - p0;
        let len_px = seg.length();
        if len_px < 18.0 {
            continue;
        }
        let inward = (seg * (1.0 / len_px)).perp();
        let pos = (p0 + p1) * 0.5 + inward * 9.0;
        scene.island_labels.push(DrawLabel {
            pos,
            text: pair_id.to_string(),
            color: palette::EDGE_ID_TEXT,
            size_px: 9.5,
            centered: true,
        });
    }
}
