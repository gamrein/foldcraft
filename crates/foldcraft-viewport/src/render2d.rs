//! Builds a painter-ready 2D pattern sheet scene including multi-page paper
//! grid, print margins, glue flaps, cut-edge pair IDs, live overlap/margin
//! warnings, bidirectional hover/selection highlights, fold/cut edges, and island labels.

use std::collections::BTreeSet;

use foldcraft_core::{Material, PatternEdgeKind, UnfoldConfig, UnfoldedPattern};
use foldcraft_math::{BBox2, Vec2};

use crate::picking::{
    ROTATE_HANDLE_RADIUS_PX, island_rotation_handle_screen_pos,
};
use crate::{
    Color, DrawCircle, DrawLabel, DrawLine, DrawRect, DrawTriangle, InteractionState, LineStyle,
    Rect2, SheetCamera2D, ToolMode, palette,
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
    pub show_component_names: bool,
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
            show_island_labels: false,
            show_component_names: false,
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
    pub overlay_circles: Vec<DrawCircle>,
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

    let has_live = !interaction.live_island_overrides.is_empty()
        || interaction.live_island_override.is_some();
    let preview_pattern_owned = pattern.and_then(|pat| {
        if !has_live {
            return None;
        }
        let mut cloned = pat.clone();
        for island in &mut cloned.islands {
            island.transform = interaction.effective_island_transform(island.id, island.transform);
        }
        cloned.recompute_sheet_bbox();
        Some(cloned)
    });
    let active_pattern = preview_pattern_owned.as_ref().or(pattern);

    let (cols, rows, _) = sheet_pages_bbox(active_pattern, config);
    scene.page_cols = cols;
    scene.page_rows = rows;

    if options.show_page_grid {
        push_page_grid(
            &mut scene,
            active_pattern,
            cols,
            rows,
            config,
            camera,
            viewport,
            *options,
        );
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

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn push_page_grid(
    scene: &mut Scene2D,
    pattern: Option<&UnfoldedPattern>,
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
    let any_cardboard =
        pattern.is_some_and(|pat| pat.islands.iter().any(|i| i.backing.is_cardboard()));

    let mut page_num = 1usize;
    for row in 0..rows {
        for col in 0..cols {
            let x0 = col as f64 * pw;
            let y0 = row as f64 * ph;
            let p_a = camera.mm_to_screen(Vec2::new(x0, y0), viewport);
            let p_b = camera.mm_to_screen(Vec2::new(x0 + pw, y0 + ph), viewport);
            let page_rect = Rect2::new(
                p_a.x.min(p_b.x),
                p_a.y.min(p_b.y),
                (p_b.x - p_a.x).abs(),
                (p_b.y - p_a.y).abs(),
            );

            let page_backing = pattern.and_then(|pat| {
                let mut found: Option<foldcraft_core::ComponentBacking> = None;
                for isl in &pat.islands {
                    let bb = isl.sheet_bbox();
                    if bb.is_valid()
                        && bb.max.x >= x0
                        && bb.min.x <= x0 + pw
                        && bb.max.y >= y0
                        && bb.min.y <= y0 + ph
                    {
                        found = Some(found.map_or(isl.backing, |prev| prev.max(isl.backing)));
                    }
                }
                found
            });
            let is_cardboard_page =
                page_backing.is_some_and(foldcraft_core::ComponentBacking::is_cardboard);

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
                fill: Some(if is_cardboard_page {
                    Color::rgb(252, 248, 238)
                } else {
                    palette::PAPER_FILL
                }),
                stroke: Some((
                    if is_cardboard_page {
                        Color::rgb(196, 136, 52)
                    } else {
                        palette::PAPER_BORDER
                    },
                    if is_cardboard_page { 1.6 } else { 1.0 },
                    LineStyle::Solid,
                )),
            });

            if options.show_page_margins && margin > 0.0 {
                let mtl = camera.mm_to_screen(Vec2::new(x0 + margin, y0 + margin), viewport);
                let mbr =
                    camera.mm_to_screen(Vec2::new(x0 + pw - margin, y0 + ph - margin), viewport);
                scene.page_rects.push(DrawRect {
                    rect: Rect2::new(
                        mtl.x.min(mbr.x),
                        mtl.y.min(mbr.y),
                        (mbr.x - mtl.x).abs(),
                        (mbr.y - mtl.y).abs(),
                    ),
                    fill: None,
                    stroke: Some((palette::PAPER_MARGIN, 0.85, LineStyle::Dotted)),
                });
            }

            let label_text = if let Some(b) = page_backing
                && b.is_cardboard()
            {
                format!("Seite {page_num} ({pw:.0}×{ph:.0} mm · {})", b.sheet_banner())
            } else if any_cardboard {
                format!(
                    "Seite {page_num} ({pw:.0}×{ph:.0} mm · Papier {:.2} mm)",
                    config.paper_thickness_mm
                )
            } else {
                format!("Seite {page_num} ({pw:.0}×{ph:.0} mm)")
            };
            scene.page_labels.push(DrawLabel {
                pos: Vec2::new(page_rect.x + 8.0, page_rect.y + 12.0),
                text: label_text,
                color: if is_cardboard_page {
                    Color::rgb(154, 92, 18)
                } else {
                    palette::LABEL_MUTED
                },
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
            interaction.effective_island_transform(island.id, island.transform);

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
                    flap_fill = flap_fill.blend(palette::ACTION_CUT_PREVIEW, 0.30);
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
        let is_selected = interaction.is_island_selected(island.id);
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
                interaction.effective_island_transform(island.id, island.transform);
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
    let mut cut_endpoints: Vec<(usize, Vec2, bool)> = Vec::new();
    for island in &pattern.islands {
        let transform =
            interaction.effective_island_transform(island.id, island.transform);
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
                ToolMode::EditFlaps => palette::ACTION_CUT_PREVIEW,
                ToolMode::Navigate | ToolMode::MoveRotateIsland | ToolMode::KnifeCut => {
                    palette::HOVER_EDGE
                }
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
            if edge.kind == PatternEdgeKind::Cut {
                cut_endpoints.push((island.id, (p0 + p1) * 0.5, edge.has_flap));
            }
        }
    }

    // Pepakura-style edge-to-edge connector arrow in 2D for Join/Cut and Change Flap Position!
    if cut_endpoints.len() == 2 {
        let (isl_a, mid_a, has_flap_a) = cut_endpoints[0];
        let (_isl_b, mid_b, has_flap_b) = cut_endpoints[1];
        match interaction.tool {
            ToolMode::CutJoin => {
                // Green connector with centered arrowhead pointing from partner edge -> hovered edge
                // (analogous to Pepakura Join/Disjoin Faces).
                let (from, to) = if interaction.hovered_island == Some(isl_a) {
                    (mid_b, mid_a)
                } else {
                    (mid_a, mid_b)
                };
                push_edge_connector_arrow_2d(scene, from, to, palette::ACTION_JOIN_PREVIEW, 2.0);
            }
            ToolMode::EditFlaps => {
                // Red connector from partner edge -> flap-owning edge with centered arrowhead
                // showing which island carries the glue flap (or 'x' if turned off).
                let color = if interaction.selected_flap_edges.contains(&hovered_eid) {
                    palette::FLAP_SELECTED
                } else {
                    palette::ACTION_CUT_PREVIEW
                };
                if has_flap_a && !has_flap_b {
                    push_edge_connector_arrow_2d(scene, mid_b, mid_a, color, 2.2);
                } else if has_flap_b && !has_flap_a {
                    push_edge_connector_arrow_2d(scene, mid_a, mid_b, color, 2.2);
                } else {
                    // Flap turned off on both sides: draw dashed/solid connector + crisp 'x' in center
                    scene.highlight_lines.push(DrawLine {
                        p0: mid_a,
                        p1: mid_b,
                        color,
                        width_px: 1.8,
                        style: LineStyle::Dashed,
                    });
                    push_cross_marker_2d(
                        &mut scene.highlight_lines,
                        (mid_a + mid_b) * 0.5,
                        5.0,
                        color,
                    );
                }
            }
            ToolMode::Navigate | ToolMode::MoveRotateIsland | ToolMode::KnifeCut => {}
        }
    }
}

/// Draws a Pepakura-style edge-to-edge connector line from `from` to `to` with a solid filled
/// triangular arrowhead centered on the line pointing toward `to`.
fn push_edge_connector_arrow_2d(
    scene: &mut Scene2D,
    from: Vec2,
    to: Vec2,
    color: Color,
    width_px: f64,
) {
    let delta = to - from;
    let len = delta.length();
    if len < 3.0 {
        return;
    }
    scene.highlight_lines.push(DrawLine {
        p0: from,
        p1: to,
        color,
        width_px,
        style: LineStyle::Solid,
    });

    let dir = delta * (1.0 / len);
    let perp = Vec2::new(-dir.y, dir.x);
    let head_len = (len * 0.28).clamp(8.0, 14.0);
    let half_w = head_len * 0.48;
    let center = (from + to) * 0.5;
    let tip = center + dir * (head_len * 0.5);
    let base_l = center - dir * (head_len * 0.5) + perp * half_w;
    let base_r = center - dir * (head_len * 0.5) - perp * half_w;

    // Solid filled triangle arrowhead (drawn after all islands in `scene.triangles`) + crisp outline.
    scene.triangles.push(DrawTriangle {
        points: [tip, base_l, base_r],
        fill: color,
        material_id: None,
        uvs: None,
        texture_tint: Color::rgb(255, 255, 255),
        depth: 0.0,
        face_id: usize::MAX,
    });
    scene.highlight_lines.push(DrawLine {
        p0: tip,
        p1: base_l,
        color,
        width_px,
        style: LineStyle::Solid,
    });
    scene.highlight_lines.push(DrawLine {
        p0: tip,
        p1: base_r,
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

/// Renders multi-selected flap highlights, their edge-to-edge directional arrows, and the
/// active 2D marquee selection box.
#[allow(clippy::too_many_lines)]
fn push_flap_arrows_and_selection(
    scene: &mut Scene2D,
    pattern: &UnfoldedPattern,
    camera: &SheetCamera2D,
    viewport: Rect2,
    options: View2DOptions,
    interaction: &InteractionState,
) {
    if !interaction.selected_flap_edges.is_empty() {
        let mut selected_pairs: std::collections::BTreeMap<usize, Vec<(Vec2, bool)>> =
            std::collections::BTreeMap::new();

        for island in &pattern.islands {
            let transform =
                interaction.effective_island_transform(island.id, island.transform);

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
                    selected_pairs
                        .entry(edge.mesh_edge_id)
                        .or_default()
                        .push(((p0 + p1) * 0.5, edge.has_flap));
                }
            }

            if options.show_flaps {
                for flap in &island.flaps {
                    if !interaction.selected_flap_edges.contains(&flap.mesh_edge_id) {
                        continue;
                    }
                    let pts = [
                        camera.mm_to_screen(transform.apply(flap.polygon[0]), viewport),
                        camera.mm_to_screen(transform.apply(flap.polygon[1]), viewport),
                        camera.mm_to_screen(transform.apply(flap.polygon[2]), viewport),
                        camera.mm_to_screen(transform.apply(flap.polygon[3]), viewport),
                    ];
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
            }
        }

        // Draw edge-to-edge arrows for every multi-selected flap seam (skipping hovered edge
        // which already drew its connector in `push_hovered_edge_highlights`).
        for (eid, occs) in selected_pairs {
            if interaction.tool == ToolMode::EditFlaps && interaction.hovered_edge == Some(eid) {
                continue;
            }
            if occs.len() != 2 {
                continue;
            }
            let (mid_a, has_a) = occs[0];
            let (mid_b, has_b) = occs[1];
            if has_a && !has_b {
                push_edge_connector_arrow_2d(scene, mid_b, mid_a, palette::FLAP_SELECTED, 1.8);
            } else if has_b && !has_a {
                push_edge_connector_arrow_2d(scene, mid_a, mid_b, palette::FLAP_SELECTED, 1.8);
            } else {
                scene.highlight_lines.push(DrawLine {
                    p0: mid_a,
                    p1: mid_b,
                    color: palette::FLAP_SELECTED,
                    width_px: 1.5,
                    style: LineStyle::Dashed,
                });
                push_cross_marker_2d(
                    &mut scene.highlight_lines,
                    (mid_a + mid_b) * 0.5,
                    4.5,
                    palette::FLAP_SELECTED,
                );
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

    if let Some((start_px, end_px)) = interaction.knife_line_2d {
        scene.highlight_lines.push(DrawLine {
            p0: start_px,
            p1: end_px,
            color: palette::ACTION_CUT_PREVIEW,
            width_px: 2.5,
            style: LineStyle::Dashed,
        });
        push_cross_marker_2d(
            &mut scene.highlight_lines,
            start_px,
            5.0,
            palette::ACTION_CUT_PREVIEW,
        );
        push_cross_marker_2d(
            &mut scene.highlight_lines,
            end_px,
            5.0,
            palette::ACTION_CUT_PREVIEW,
        );
        let start_mm = camera.screen_to_mm(start_px, viewport);
        let end_mm = camera.screen_to_mm(end_px, viewport);
        let delta_mm = end_mm - start_mm;
        let len_mm = delta_mm.length();
        if len_mm >= 1.0 {
            let deg = delta_mm.y.atan2(delta_mm.x).to_degrees();
            let norm_deg = ((deg + 180.0).rem_euclid(180.0)).round();
            scene.island_labels.push(DrawLabel {
                pos: Vec2::new(end_px.x + 12.0, end_px.y - 12.0),
                text: format!("{len_mm:.0} mm · {norm_deg:.0}°"),
                color: palette::ACTION_CUT_PREVIEW,
                size_px: 11.5,
                centered: false,
            });
        }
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

#[allow(clippy::too_many_lines)]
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

    if let Some(marquee) = interaction.island_marquee_rect_2d {
        scene.overlay_rects.push(DrawRect {
            rect: marquee,
            fill: Some(palette::ISLAND_MARQUEE_FILL),
            stroke: Some((palette::SELECTION_BORDER, 1.6, LineStyle::Dashed)),
        });
    }

    for island in &pattern.islands {
        let transform =
            interaction.effective_island_transform(island.id, island.transform);
        let (bbox, faces_bbox) = transformed_island_bboxes(island, transform);
        if !bbox.is_valid() {
            continue;
        }
        let is_overlap = scene.overlapping_islands.contains(&island.id);
        let is_margin_warn = scene.out_of_margin_islands.contains(&island.id);
        let is_selected = interaction.is_island_selected(island.id);

        if is_selected {
            // Crisp sky-blue contour around all exterior edges of each selected island.
            for edge in &island.edges {
                if edge.kind == PatternEdgeKind::Cut {
                    let p0 = camera.mm_to_screen(transform.apply(edge.p0), viewport);
                    let p1 = camera.mm_to_screen(transform.apply(edge.p1), viewport);
                    scene.lines.push(DrawLine {
                        p0,
                        p1,
                        color: palette::SELECTION_BORDER,
                        width_px: 2.6,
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
                (palette::SELECTION_BORDER, 1.8, LineStyle::Solid)
            } else if is_overlap {
                (palette::OVERLAP_WARNING, 1.8, LineStyle::Dashed)
            } else {
                (palette::MARGIN_WARNING, 1.4, LineStyle::Dotted)
            };
            scene.overlay_rects.push(DrawRect {
                rect: Rect2::new(
                    tl.x.min(br.x) - pad,
                    tl.y.min(br.y) - pad,
                    (br.x - tl.x).abs() + 2.0 * pad,
                    (br.y - tl.y).abs() + 2.0 * pad,
                ),
                fill: None,
                stroke: Some((color, width, style)),
            });
        }

        // Pepakura-style green rotation handle (short vertical stem + bright green dot) on top of each selected island.
        if is_selected
            && let Some((stem_base, handle_center)) =
                island_rotation_handle_screen_pos(island, transform, camera, viewport)
        {
            let is_hovered = interaction.hovered_rotate_handle == Some(island.id);
            scene.highlight_lines.push(DrawLine {
                p0: stem_base,
                p1: handle_center,
                color: palette::ROTATE_HANDLE_STROKE,
                width_px: 1.5,
                style: LineStyle::Solid,
            });
            scene.overlay_circles.push(DrawCircle {
                center: handle_center,
                radius_px: if is_hovered {
                    ROTATE_HANDLE_RADIUS_PX + 1.4
                } else {
                    ROTATE_HANDLE_RADIUS_PX
                },
                fill: Some(if is_hovered {
                    palette::ROTATE_HANDLE_HOVER
                } else {
                    palette::ROTATE_HANDLE_FILL
                }),
                stroke: Some((palette::ROTATE_HANDLE_STROKE, 1.4)),
            });
        }

        if options.show_edge_ids {
            push_edge_pair_labels(scene, island, camera, viewport, interaction);
        }

        if (options.show_island_labels || options.show_component_names)
            && let Some(mut base_label) =
                island.display_label(options.show_island_labels, options.show_component_names)
        {
            if base_label.chars().count() > 26 {
                base_label = format!("{}..", base_label.chars().take(24).collect::<String>());
            }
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
            let size_px = if options.show_component_names && island.component_name.is_some() {
                let avail_px = (faces_bbox.width() * camera.pixels_per_mm * 0.92).max(24.0);
                let char_count = base_label.chars().count().max(1) as f64;
                (avail_px / (char_count * 0.58)).clamp(5.5, 11.0)
            } else {
                12.0
            };
            scene.island_labels.push(DrawLabel {
                pos: camera.mm_to_screen(faces_bbox.center(), viewport),
                text: format!("{base_label}{suffix}"),
                color: label_color,
                size_px,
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
        interaction.effective_island_transform(island.id, island.transform);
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
