//! Builds a depth-sorted, lit 3D draw list (triangles, cut seams, fold lines,
//! bidirectional hover/selection highlights, ground grid, and orientation triad).

use foldcraft_core::{FoldKind, Mesh, UnfoldedPattern};
use foldcraft_math::{Vec2, Vec3};

use crate::{
    Color, DrawLabel, DrawLine, DrawTriangle, InteractionState, LineStyle, OrbitCamera3D, Rect2,
    ToolMode, palette,
};

/// Display options for the 3D model viewport.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct View3DOptions {
    pub show_shaded: bool,
    pub show_textures: bool,
    pub show_wireframe: bool,
    pub highlight_cut_seams: bool,
    /// Shows visible divider / fold lines between connected (joined) tiles.
    /// When `false` (default), joined tiles have no divider line except when hovered.
    pub show_fold_colors: bool,
    pub show_ground_grid: bool,
    pub backface_culling: bool,
    /// Surface opacity of the 3D model (`1.0` = fully opaque, `0.0` = fully transparent wireframe).
    pub opacity: f32,
    /// Visual separation gap along cut seams (disconnected tiles) in `[0.0, 1.0]`.
    pub seam_gap: f32,
    /// Shows the 3D bounding-box wireframe and physical millimeter dimensions (`XXXmm`).
    pub show_dimensions: bool,
    /// Model scale factor (mm per mesh unit) used to display physical dimensions.
    pub model_scale: f64,
    /// Theme hint (`true` = dark background, `false` = light background) for dimension legibility.
    pub dark_theme: bool,
}

impl Default for View3DOptions {
    fn default() -> Self {
        Self {
            show_shaded: true,
            show_textures: true,
            show_wireframe: false,
            highlight_cut_seams: true,
            show_fold_colors: false,
            show_ground_grid: true,
            backface_culling: true,
            opacity: 1.0,
            seam_gap: 0.25,
            show_dimensions: true,
            model_scale: 1.0,
            dark_theme: true,
        }
    }
}

/// Complete frame geometry produced for the 3D viewport.
#[derive(Debug, Clone, Default)]
pub struct Scene3D {
    pub grid_lines: Vec<DrawLine>,
    pub triangles: Vec<DrawTriangle>,
    pub edge_lines: Vec<DrawLine>,
    pub highlight_lines: Vec<DrawLine>,
    pub gizmo_lines: Vec<DrawLine>,
    pub gizmo_labels: Vec<DrawLabel>,
}

/// Projects and shades a 3D mesh into a painter-ready `Scene3D` (without interactive highlights).
pub fn build_scene_3d(
    mesh: Option<&Mesh>,
    pattern: Option<&UnfoldedPattern>,
    camera: &OrbitCamera3D,
    viewport: Rect2,
    options: &View3DOptions,
) -> Scene3D {
    build_scene_3d_interactive(
        mesh,
        pattern,
        camera,
        viewport,
        options,
        &InteractionState::default(),
    )
}

/// Projects and shades a 3D mesh into a painter-ready `Scene3D` with live 3D↔2D hover & selection highlights.
pub fn build_scene_3d_interactive(
    mesh: Option<&Mesh>,
    pattern: Option<&UnfoldedPattern>,
    camera: &OrbitCamera3D,
    viewport: Rect2,
    options: &View3DOptions,
    interaction: &InteractionState,
) -> Scene3D {
    build_scene_3d_cached(mesh, pattern, None, camera, viewport, options, interaction)
}

/// High-performance `Scene3D` builder accepting optional precomputed seam-gap split vertices
/// so orbiting/hovering avoids recomputing per-vertex Union-Find topology every frame.
pub fn build_scene_3d_cached(
    mesh: Option<&Mesh>,
    pattern: Option<&UnfoldedPattern>,
    cached_split_verts: Option<&[[Vec3; 3]]>,
    camera: &OrbitCamera3D,
    viewport: Rect2,
    options: &View3DOptions,
    interaction: &InteractionState,
) -> Scene3D {
    let mut scene = Scene3D::default();

    if options.show_ground_grid {
        let floor_z = mesh.map_or(0.0, |m| m.bbox().min.z);
        let grid_extent = mesh.map_or(80.0, |m| {
            let s = m.bbox().size();
            s.x.max(s.y).max(s.z).max(20.0) * 1.4
        });
        build_ground_grid(&mut scene.grid_lines, camera, viewport, floor_z, grid_extent);
    }

    if let Some(mesh) = mesh {
        if options.show_dimensions {
            build_dimension_box_frame(&mut scene.grid_lines, mesh, camera, viewport, *options);
        }
        project_mesh(
            &mut scene,
            mesh,
            pattern,
            cached_split_verts,
            camera,
            viewport,
            *options,
            *interaction,
        );
        if options.show_dimensions {
            build_dimension_annotations(
                &mut scene.gizmo_lines,
                &mut scene.gizmo_labels,
                mesh,
                camera,
                viewport,
                *options,
            );
        }
    }

    build_axis_gizmo(
        &mut scene.gizmo_lines,
        &mut scene.gizmo_labels,
        camera,
        viewport,
    );
    scene
}

enum ProjectedMeshVerts {
    Shared(Vec<Option<crate::ProjectedPoint>>),
    Split {
        unsplit: Vec<Option<crate::ProjectedPoint>>,
        per_face: Vec<[Option<crate::ProjectedPoint>; 3]>,
    },
}

impl ProjectedMeshVerts {
    fn is_split(&self) -> bool {
        matches!(self, Self::Split { .. })
    }

    fn face_corners(&self, face_id: usize, tri: [usize; 3]) -> [Option<crate::ProjectedPoint>; 3] {
        match self {
            Self::Shared(verts) => [verts[tri[0]], verts[tri[1]], verts[tri[2]]],
            Self::Split { per_face, .. } => per_face[face_id],
        }
    }

    fn unsplit_edge(
        &self,
        v0: usize,
        v1: usize,
    ) -> Option<(crate::ProjectedPoint, crate::ProjectedPoint)> {
        let verts = match self {
            Self::Shared(v) | Self::Split { unsplit: v, .. } => v,
        };
        Some((verts[v0]?, verts[v1]?))
    }

    fn edge_on_face(
        &self,
        face_id: usize,
        tri: [usize; 3],
        v0: usize,
        v1: usize,
    ) -> Option<(crate::ProjectedPoint, crate::ProjectedPoint)> {
        match self {
            Self::Shared(verts) => Some((verts[v0]?, verts[v1]?)),
            Self::Split { per_face, .. } => {
                let c0 = tri.iter().position(|&v| v == v0)?;
                let c1 = tri.iter().position(|&v| v == v1)?;
                Some((per_face[face_id][c0]?, per_face[face_id][c1]?))
            }
        }
    }
}

fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn uf_union(parent: &mut [usize], a: usize, b: usize) {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra != rb {
        parent[rb] = ra;
    }
}

/// Computes per-face 3D corner positions that pull disconnected (cut) tiles slightly apart
/// along cut seams while keeping connected (joined) faces 100% watertight with zero cracks.
#[allow(clippy::too_many_lines)]
pub fn compute_split_face_vertices(
    mesh: &Mesh,
    pattern: &UnfoldedPattern,
    seam_gap: f32,
) -> Vec<[Vec3; 3]> {
    let verts = mesh.vertices();
    let faces = mesh.faces();
    let mut split_verts: Vec<[Vec3; 3]> = faces
        .iter()
        .map(|&[a, b, c]| [verts[a], verts[b], verts[c]])
        .collect();

    let gap = f64::from(seam_gap.clamp(0.0, 1.0));
    if gap <= 1e-4 || faces.is_empty() {
        return split_verts;
    }

    let mut edge_len_sum = 0.0;
    let mut edge_len_count = 0usize;
    for edge in mesh.edges() {
        if edge.length > 1e-9 {
            edge_len_sum += edge.length;
            edge_len_count += 1;
        }
    }
    let avg_edge_len = if edge_len_count > 0 {
        edge_len_sum / (edge_len_count as f64)
    } else {
        1.0
    };
    let target_shift = gap * avg_edge_len * 0.08;

    let mut incident: Vec<Vec<(usize, usize)>> = vec![Vec::new(); verts.len()];
    for (fid, tri) in faces.iter().enumerate() {
        for (corner, &vid) in tri.iter().enumerate() {
            incident[vid].push((fid, corner));
        }
    }

    let mut parents: Vec<Vec<usize>> = incident
        .iter()
        .map(|list| (0..list.len()).collect())
        .collect();

    let mut is_joined = vec![false; mesh.edges().len()];
    for &eid in &pattern.joined_edges {
        if eid < is_joined.len() {
            is_joined[eid] = true;
        }
    }

    for edge in mesh.edges() {
        if !is_joined[edge.id] {
            continue;
        }
        let Some(fb) = edge.face_b else {
            continue;
        };
        for vid in [edge.v0, edge.v1] {
            let inc = &incident[vid];
            if let (Some(slot_a), Some(slot_b)) = (
                inc.iter().position(|&(fid, _)| fid == edge.face_a),
                inc.iter().position(|&(fid, _)| fid == fb),
            ) {
                uf_union(&mut parents[vid], slot_a, slot_b);
            }
        }
    }

    for (vid, inc) in incident.iter().enumerate() {
        let degree = inc.len();
        if degree < 2 {
            continue;
        }
        let mut roots: Vec<usize> = Vec::with_capacity(degree);
        let mut unique_roots: Vec<usize> = Vec::new();
        for slot in 0..degree {
            let r = uf_find(&mut parents[vid], slot);
            roots.push(r);
            if !unique_roots.contains(&r) {
                unique_roots.push(r);
            }
        }
        if unique_roots.len() < 2 {
            continue;
        }

        let v_pos = verts[vid];
        for &root in &unique_roots {
            let mut inward_sum = Vec3::ZERO;
            let mut min_edge_len = f64::INFINITY;
            for (slot, &(fid, corner)) in inc.iter().enumerate() {
                if roots[slot] != root {
                    continue;
                }
                let tri = faces[fid];
                let va = verts[tri[(corner + 1) % 3]];
                let vb = verts[tri[(corner + 2) % 3]];
                min_edge_len = min_edge_len.min(v_pos.distance(va)).min(v_pos.distance(vb));
                let opp_mid = (va + vb) * 0.5;
                if let Some(dir) = (opp_mid - v_pos).normalized() {
                    inward_sum += dir;
                }
            }
            if let Some(avg_dir) = inward_sum.normalized() {
                let safe_shift = target_shift.min(min_edge_len * 0.22);
                let shifted = v_pos + avg_dir * safe_shift;
                for (slot, &(fid, corner)) in inc.iter().enumerate() {
                    if roots[slot] == root {
                        split_verts[fid][corner] = shifted;
                    }
                }
            }
        }
    }

    split_verts
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn project_mesh(
    scene: &mut Scene3D,
    mesh: &Mesh,
    pattern: Option<&UnfoldedPattern>,
    cached_split_verts: Option<&[[Vec3; 3]]>,
    camera: &OrbitCamera3D,
    viewport: Rect2,
    options: View3DOptions,
    interaction: InteractionState,
) {
    let verts = mesh.vertices();
    let unsplit: Vec<Option<crate::ProjectedPoint>> = verts
        .iter()
        .map(|&v| camera.project(v, viewport))
        .collect();

    let projected = if options.seam_gap > 1e-3
        && let Some(pat) = pattern
    {
        let owned_split;
        let split_slice: &[[Vec3; 3]] = match cached_split_verts {
            Some(s) if s.len() == mesh.faces().len() => s,
            _ => {
                owned_split = compute_split_face_vertices(mesh, pat, options.seam_gap);
                &owned_split
            }
        };
        let per_face = split_slice
            .iter()
            .map(|&[v0, v1, v2]| {
                [
                    camera.project(v0, viewport),
                    camera.project(v1, viewport),
                    camera.project(v2, viewport),
                ]
            })
            .collect();
        ProjectedMeshVerts::Split { unsplit, per_face }
    } else {
        ProjectedMeshVerts::Shared(unsplit)
    };

    // Collect 3D face IDs belonging to the currently selected island for synchronized 3D↔2D highlighting.
    let face_count = mesh.faces().len();
    let mut selected_face_mask = vec![false; face_count];
    if let (Some(pat), Some(sel)) = (pattern, interaction.selected_island)
        && let Some(island) = pat.islands.iter().find(|i| i.id == sel)
    {
        for f in &island.faces {
            if f.face_id < face_count {
                selected_face_mask[f.face_id] = true;
            }
        }
    }

    let key_light = Vec3::new(0.55, 0.45, 0.70)
        .normalized()
        .unwrap_or(Vec3::new(0.0, 0.0, 1.0));
    let fill_light = Vec3::new(-0.65, -0.35, 0.30)
        .normalized()
        .unwrap_or(Vec3::new(0.0, 0.0, 1.0));

    let opacity = options.opacity.clamp(0.0, 1.0);
    let is_transparent = opacity < 0.995;
    let front_alpha = (opacity * 255.0).round() as u8;
    let back_alpha = (opacity * 190.0).round() as u8;
    let effective_cull = options.backface_culling && !is_transparent;

    let mut face_visible = vec![false; face_count];
    let mut occluders: Vec<OccludingTri> = Vec::with_capacity(face_count);

    for (face_id, &tri) in mesh.faces().iter().enumerate() {
        let [c0, c1, c2] = projected.face_corners(face_id, tri);
        let (Some(p0), Some(p1), Some(p2)) = (c0, c1, c2) else {
            continue;
        };

        let screen_area2 = (p1.screen - p0.screen).perp_dot(p2.screen - p0.screen);
        let is_front = screen_area2 < 0.0;
        if effective_cull && !is_front {
            continue;
        }
        face_visible[face_id] = true;

        let face_alpha = if is_front { front_alpha } else { back_alpha };
        if options.show_shaded && face_alpha > 0 {
            let mut normal = mesh.face_normals()[face_id];
            if !is_front {
                normal = -normal;
            }
            let lum = compute_face_luminance(normal, key_light, fill_light);
            let mat_idx = mesh.face_material_index(face_id);
            let mat = mat_idx.and_then(|i| mesh.materials().get(i));
            let raw_uvs = mesh.face_uvs(face_id);
            let is_textured = options.show_textures
                && is_front
                && mat.is_some_and(|m| m.diffuse_texture.is_some())
                && raw_uvs.is_some();

            let base_rgb = if !is_front {
                [145u8, 160, 180]
            } else if options.show_textures
                && let Some(m) = mat
            {
                m.representative_rgb(raw_uvs)
            } else {
                [232u8, 236, 242]
            };

            let mut fill = shade_rgb(base_rgb, lum);
            let tex_mod_rgb = mat.map_or([255u8, 255, 255], |m| m.diffuse_color);
            let mut texture_tint = shade_rgb(tex_mod_rgb, lum.max(0.45));

            if selected_face_mask[face_id] {
                fill = fill.blend(palette::ISLAND_SELECT_TINT_3D, 0.46);
                texture_tint = texture_tint.blend(palette::ISLAND_SELECT_TINT_3D, 0.46);
            }
            if interaction.hovered_face == Some(face_id) {
                fill = fill.blend(palette::FACE_HOVER_TINT_3D, 0.42);
                texture_tint = texture_tint.blend(palette::FACE_HOVER_TINT_3D, 0.42);
            }
            fill.a = face_alpha;
            texture_tint.a = face_alpha;

            let gpu_uvs = if is_textured {
                raw_uvs.map(|[u0, u1, u2]| {
                    [
                        Vec2::new(u0.x, 1.0 - u0.y),
                        Vec2::new(u1.x, 1.0 - u1.y),
                        Vec2::new(u2.x, 1.0 - u2.y),
                    ]
                })
            } else {
                None
            };

            let avg_depth = (p0.depth + p1.depth + p2.depth) / 3.0;
            if screen_area2.abs() > 1e-6 {
                occluders.push(OccludingTri::new(
                    face_id,
                    p0,
                    p1,
                    p2,
                    screen_area2,
                    avg_depth,
                ));
                scene.triangles.push(DrawTriangle {
                    points: [p0.screen, p1.screen, p2.screen],
                    fill,
                    material_id: is_textured.then_some(mat_idx).flatten(),
                    uvs: gpu_uvs,
                    texture_tint,
                    depth: avg_depth,
                    face_id,
                });
            }
        }
    }

    // Build fast 32x32 screen-space depth grid for exact overlap-aware triangle sorting
    // and perspective-correct Z-occlusion clipping of 3D edges when opaque (0% transparency).
    let tri_grid = if occluders.is_empty() {
        None
    } else {
        Some(ScreenTriGrid::build(viewport, occluders))
    };

    if let Some(grid) = tri_grid.as_ref()
        && grid.tris.len() == scene.triangles.len()
        && scene.triangles.len() <= 2500
    {
        let order = refine_triangle_order(grid);
        let original = std::mem::take(&mut scene.triangles);
        scene.triangles = order.into_iter().map(|idx| original[idx]).collect();
    } else {
        scene
            .triangles
            .sort_by(|a, b| b.depth.total_cmp(&a.depth));
    }

    let enable_edge_occlusion = options.show_shaded && !is_transparent && tri_grid.is_some();
    project_mesh_edges(
        scene,
        mesh,
        pattern,
        &projected,
        &face_visible,
        &selected_face_mask,
        options,
        interaction,
        if enable_edge_occlusion {
            tri_grid.as_ref()
        } else {
            None
        },
    );
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn project_mesh_edges(
    scene: &mut Scene3D,
    mesh: &Mesh,
    pattern: Option<&UnfoldedPattern>,
    projected: &ProjectedMeshVerts,
    face_visible: &[bool],
    selected_face_mask: &[bool],
    options: View3DOptions,
    interaction: InteractionState,
    occluder_grid: Option<&ScreenTriGrid>,
) {
    let effective_cull = options.backface_culling && options.opacity >= 0.995;
    let faces = mesh.faces();
    let mut is_cut_vec = vec![false; mesh.edges().len()];
    if let Some(pat) = pattern {
        for &eid in &pat.cut_edges {
            if eid < is_cut_vec.len() {
                is_cut_vec[eid] = true;
            }
        }
    }

    for edge in mesh.edges() {
        let vis_a = face_visible[edge.face_a];
        let vis_b = edge.face_b.is_some_and(|fb| face_visible[fb]);
        let is_hovered = interaction.hovered_edge == Some(edge.id);
        if !is_hovered && effective_cull && !vis_a && !vis_b {
            continue;
        }

        let is_cut = is_cut_vec[edge.id];
        let is_open_cut = is_cut || edge.is_boundary();
        let sel_a = selected_face_mask[edge.face_a];
        let sel_b = edge.face_b.is_some_and(|fb| selected_face_mask[fb]);
        let is_selected_border = is_open_cut && (sel_a || sel_b);

        if is_hovered {
            let hover_pts = if is_open_cut {
                projected.unsplit_edge(edge.v0, edge.v1)
            } else {
                projected
                    .edge_on_face(edge.face_a, faces[edge.face_a], edge.v0, edge.v1)
                    .or_else(|| projected.unsplit_edge(edge.v0, edge.v1))
            };
            if let Some((p0, p1)) = hover_pts {
                let color = match interaction.tool {
                    ToolMode::CutJoin if !edge.is_boundary() => {
                        if is_cut {
                            palette::ACTION_JOIN_PREVIEW
                        } else {
                            palette::ACTION_CUT_PREVIEW
                        }
                    }
                    _ => palette::HOVER_EDGE,
                };
                scene.highlight_lines.push(DrawLine {
                    p0: p0.screen,
                    p1: p1.screen,
                    color,
                    width_px: 3.8,
                    style: LineStyle::Solid,
                });
            }
            continue;
        }

        let styled = if is_open_cut && options.highlight_cut_seams {
            let width = if is_cut { 2.0 } else { 1.8 };
            Some((palette::CUT_LINE_3D, LineStyle::Solid, width))
        } else if is_selected_border {
            Some((palette::ISLAND_SELECT_TINT_3D, LineStyle::Solid, 2.8))
        } else if options.show_fold_colors && edge.fold_kind != FoldKind::Flat {
            let (color, style, width) = match edge.fold_kind {
                FoldKind::Mountain => (palette::MOUNTAIN_FOLD, LineStyle::Solid, 1.35),
                FoldKind::Valley => (palette::VALLEY_FOLD, LineStyle::Solid, 1.35),
                FoldKind::Boundary => (palette::CUT_LINE_3D, LineStyle::Solid, 2.0),
                FoldKind::Flat => (palette::WIREFRAME_3D, LineStyle::Solid, 0.8),
            };
            Some((color, style, width))
        } else if options.show_wireframe {
            Some((palette::WIREFRAME_3D, LineStyle::Solid, 0.9))
        } else {
            None
        };

        let Some((color, style, width_px)) = styled else {
            continue;
        };

        if projected.is_split() && is_open_cut {
            // Outline both separated cut edges independently so the gap is crisply framed.
            // Selected island side gets a bright sky-blue highlight outline.
            if (!effective_cull || vis_a)
                && let Some((pa0, pa1)) =
                    projected.edge_on_face(edge.face_a, faces[edge.face_a], edge.v0, edge.v1)
            {
                let (c_a, w_a) = if sel_a {
                    (palette::ISLAND_SELECT_TINT_3D, 2.8)
                } else {
                    (color, width_px)
                };
                emit_occluded_edge(
                    &mut scene.edge_lines,
                    pa0,
                    pa1,
                    edge.face_a,
                    None,
                    c_a,
                    w_a,
                    style,
                    occluder_grid,
                );
            }
            if let Some(fb) = edge.face_b
                && (!effective_cull || vis_b)
                && let Some((pb0, pb1)) = projected.edge_on_face(fb, faces[fb], edge.v0, edge.v1)
            {
                let (c_b, w_b) = if sel_b {
                    (palette::ISLAND_SELECT_TINT_3D, 2.8)
                } else {
                    (color, width_px)
                };
                emit_occluded_edge(
                    &mut scene.edge_lines,
                    pb0,
                    pb1,
                    fb,
                    None,
                    c_b,
                    w_b,
                    style,
                    occluder_grid,
                );
            }
        } else if let Some((p0, p1)) = projected
            .edge_on_face(edge.face_a, faces[edge.face_a], edge.v0, edge.v1)
            .or_else(|| projected.unsplit_edge(edge.v0, edge.v1))
        {
            let (c_e, w_e) = if is_selected_border {
                (palette::ISLAND_SELECT_TINT_3D, 2.8)
            } else {
                (color, width_px)
            };
            emit_occluded_edge(
                &mut scene.edge_lines,
                p0,
                p1,
                edge.face_a,
                edge.face_b,
                c_e,
                w_e,
                style,
                occluder_grid,
            );
        }
    }
}

/// Emits visible sub-segments of a 3D edge, clipping away portions hidden behind nearer opaque faces.
#[allow(clippy::too_many_arguments)]
fn emit_occluded_edge(
    out: &mut Vec<DrawLine>,
    p0: crate::ProjectedPoint,
    p1: crate::ProjectedPoint,
    face_a: usize,
    face_b: Option<usize>,
    color: Color,
    width_px: f64,
    style: LineStyle,
    occluder_grid: Option<&ScreenTriGrid>,
) {
    let Some(grid) = occluder_grid else {
        out.push(DrawLine {
            p0: p0.screen,
            p1: p1.screen,
            color,
            width_px,
            style,
        });
        return;
    };

    let delta = p1.screen - p0.screen;
    let len_px = delta.length();
    if len_px < 0.25 {
        return;
    }

    let steps = ((len_px / 12.0).ceil() as usize).clamp(2, 12);
    let inv_d0 = 1.0 / p0.depth;
    let inv_d1 = 1.0 / p1.depth;
    let inv_steps = 1.0 / (steps as f64);

    let mut run_start: Option<usize> = None;
    for k in 0..steps {
        let t_mid = (k as f64 + 0.5) * inv_steps;
        let q = p0.screen + delta * t_mid;
        let inv_z = inv_d0 + (inv_d1 - inv_d0) * t_mid;
        let z_edge = if inv_z > 1e-12 {
            1.0 / inv_z
        } else {
            f64::midpoint(p0.depth, p1.depth)
        };
        let bias = (z_edge * 0.0025).max(1e-3);
        let occluded = grid.is_point_occluded(q, z_edge, face_a, face_b, bias);
        if occluded {
            if let Some(start_k) = run_start.take() {
                let a = p0.screen + delta * (start_k as f64 * inv_steps);
                let b = p0.screen + delta * (k as f64 * inv_steps);
                out.push(DrawLine {
                    p0: a,
                    p1: b,
                    color,
                    width_px,
                    style,
                });
            }
        } else if run_start.is_none() {
            run_start = Some(k);
        }
    }

    if let Some(start_k) = run_start {
        let a = if start_k == 0 {
            p0.screen
        } else {
            p0.screen + delta * (start_k as f64 * inv_steps)
        };
        out.push(DrawLine {
            p0: a,
            p1: p1.screen,
            color,
            width_px,
            style,
        });
    }
}

#[derive(Debug, Clone, Copy)]
struct OccludingTri {
    face_id: usize,
    s0: Vec2,
    s1: Vec2,
    s2: Vec2,
    inv_d0: f64,
    inv_d1: f64,
    inv_d2: f64,
    inv_area2: f64,
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
    min_depth: f64,
    max_depth: f64,
    avg_depth: f64,
}

impl OccludingTri {
    fn new(
        face_id: usize,
        p0: crate::ProjectedPoint,
        p1: crate::ProjectedPoint,
        p2: crate::ProjectedPoint,
        screen_area2: f64,
        avg_depth: f64,
    ) -> Self {
        Self {
            face_id,
            s0: p0.screen,
            s1: p1.screen,
            s2: p2.screen,
            inv_d0: 1.0 / p0.depth,
            inv_d1: 1.0 / p1.depth,
            inv_d2: 1.0 / p2.depth,
            inv_area2: 1.0 / screen_area2,
            min_x: p0.screen.x.min(p1.screen.x).min(p2.screen.x),
            max_x: p0.screen.x.max(p1.screen.x).max(p2.screen.x),
            min_y: p0.screen.y.min(p1.screen.y).min(p2.screen.y),
            max_y: p0.screen.y.max(p1.screen.y).max(p2.screen.y),
            min_depth: p0.depth.min(p1.depth).min(p2.depth),
            max_depth: p0.depth.max(p1.depth).max(p2.depth),
            avg_depth,
        }
    }

    fn depth_at(&self, q: Vec2) -> Option<f64> {
        if q.x < self.min_x - 1e-4
            || q.x > self.max_x + 1e-4
            || q.y < self.min_y - 1e-4
            || q.y > self.max_y + 1e-4
        {
            return None;
        }
        let w0 = (self.s1 - q).perp_dot(self.s2 - q) * self.inv_area2;
        if w0 < -1e-5 {
            return None;
        }
        let w1 = (self.s2 - q).perp_dot(self.s0 - q) * self.inv_area2;
        if w1 < -1e-5 {
            return None;
        }
        let w2 = 1.0 - w0 - w1;
        if w2 < -1e-5 {
            return None;
        }
        let inv_z = w0 * self.inv_d0 + w1 * self.inv_d1 + w2 * self.inv_d2;
        (inv_z > 1e-12).then(|| 1.0 / inv_z)
    }

    fn aabb_overlaps(&self, other: &Self) -> bool {
        self.min_x <= other.max_x + 1e-4
            && self.max_x >= other.min_x - 1e-4
            && self.min_y <= other.max_y + 1e-4
            && self.max_y >= other.min_y - 1e-4
    }
}

struct ScreenTriGrid {
    viewport: Rect2,
    tris: Vec<OccludingTri>,
    cells: Vec<Vec<usize>>,
}

impl ScreenTriGrid {
    const N: usize = 32;
    const MAX_CELL: isize = 31;

    fn build(viewport: Rect2, tris: Vec<OccludingTri>) -> Self {
        let mut cells = vec![Vec::new(); Self::N * Self::N];
        let inv_w = Self::N as f64 / viewport.width.max(1.0);
        let inv_h = Self::N as f64 / viewport.height.max(1.0);

        for (idx, t) in tris.iter().enumerate() {
            let x0 = (((t.min_x - viewport.x) * inv_w).floor() as isize)
                .clamp(0, Self::MAX_CELL) as usize;
            let x1 = (((t.max_x - viewport.x) * inv_w).floor() as isize)
                .clamp(0, Self::MAX_CELL) as usize;
            let y0 = (((t.min_y - viewport.y) * inv_h).floor() as isize)
                .clamp(0, Self::MAX_CELL) as usize;
            let y1 = (((t.max_y - viewport.y) * inv_h).floor() as isize)
                .clamp(0, Self::MAX_CELL) as usize;
            for cy in y0..=y1 {
                let row = cy * Self::N;
                for cx in x0..=x1 {
                    cells[row + cx].push(idx);
                }
            }
        }

        Self {
            viewport,
            tris,
            cells,
        }
    }

    fn cell_index(&self, q: Vec2) -> usize {
        let cx = (((q.x - self.viewport.x) / self.viewport.width.max(1.0)) * Self::N as f64)
            .floor() as isize;
        let cy = (((q.y - self.viewport.y) / self.viewport.height.max(1.0)) * Self::N as f64)
            .floor() as isize;
        let cx = cx.clamp(0, Self::MAX_CELL) as usize;
        let cy = cy.clamp(0, Self::MAX_CELL) as usize;
        cy * Self::N + cx
    }

    fn is_point_occluded(
        &self,
        q: Vec2,
        z_query: f64,
        ignore_a: usize,
        ignore_b: Option<usize>,
        depth_bias: f64,
    ) -> bool {
        let cell = &self.cells[self.cell_index(q)];
        let threshold = z_query - depth_bias;
        for &ti in cell {
            let tri = &self.tris[ti];
            if tri.face_id == ignore_a || Some(tri.face_id) == ignore_b {
                continue;
            }
            if tri.min_depth >= threshold {
                continue;
            }
            if let Some(z_tri) = tri.depth_at(q)
                && z_tri < threshold
            {
                return true;
            }
        }
        false
    }
}

/// Computes a perspective-accurate back-to-front drawing order using exact depth comparisons
/// only where 2D triangles overlap in BOTH screen-space AND Z-depth range.
#[allow(clippy::too_many_lines)]
fn refine_triangle_order(grid: &ScreenTriGrid) -> Vec<usize> {
    use std::cmp::Ordering;
    use std::collections::{BinaryHeap, HashSet};

    #[derive(Clone, Copy)]
    struct DepthNode {
        idx: usize,
        avg_depth: f64,
    }
    impl PartialEq for DepthNode {
        fn eq(&self, other: &Self) -> bool {
            self.idx == other.idx
        }
    }
    impl Eq for DepthNode {}
    impl PartialOrd for DepthNode {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }
    impl Ord for DepthNode {
        fn cmp(&self, other: &Self) -> Ordering {
            self.avg_depth
                .total_cmp(&other.avg_depth)
                .then_with(|| other.idx.cmp(&self.idx))
        }
    }

    let n = grid.tris.len();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut in_degree: Vec<usize> = vec![0; n];
    let mut seen_pairs: HashSet<(usize, usize)> = HashSet::with_capacity(n * 2);

    for cell in &grid.cells {
        if cell.len() < 2 || cell.len() > 48 {
            continue;
        }
        for a_pos in 0..cell.len() {
            let i = cell[a_pos];
            let ta = &grid.tris[i];
            for &j in &cell[(a_pos + 1)..] {
                let tb = &grid.tris[j];
                // Fast-reject: if Z-intervals are completely disjoint, `avg_depth` already orders them right!
                if ta.min_depth >= tb.max_depth + 1e-4 || tb.min_depth >= ta.max_depth + 1e-4 {
                    continue;
                }
                if !ta.aabb_overlaps(tb) {
                    continue;
                }
                let pair = if i < j { (i, j) } else { (j, i) };
                if !seen_pairs.insert(pair) {
                    continue;
                }
                if let Some((za, zb)) = compare_overlapping_tri_depths(ta, tb) {
                    if za > zb + 1e-4 {
                        adj[i].push(j);
                        in_degree[j] += 1;
                    } else if zb > za + 1e-4 {
                        adj[j].push(i);
                        in_degree[i] += 1;
                    }
                }
            }
        }
    }

    let mut heap: BinaryHeap<DepthNode> = BinaryHeap::with_capacity(n);
    for (idx, &deg) in in_degree.iter().enumerate() {
        if deg == 0 {
            heap.push(DepthNode {
                idx,
                avg_depth: grid.tris[idx].avg_depth,
            });
        }
    }

    let mut order = Vec::with_capacity(n);
    let mut emitted = vec![false; n];

    while let Some(node) = heap.pop() {
        if emitted[node.idx] {
            continue;
        }
        emitted[node.idx] = true;
        order.push(node.idx);
        for &next in &adj[node.idx] {
            in_degree[next] = in_degree[next].saturating_sub(1);
            if in_degree[next] == 0 && !emitted[next] {
                heap.push(DepthNode {
                    idx: next,
                    avg_depth: grid.tris[next].avg_depth,
                });
            }
        }
    }

    // Fallback for any rare 3-way cyclic overlap: append remaining triangles farthest-first.
    if order.len() < n {
        let mut remaining: Vec<usize> = (0..n).filter(|&i| !emitted[i]).collect();
        remaining.sort_by(|&a, &b| grid.tris[b].avg_depth.total_cmp(&grid.tris[a].avg_depth));
        order.extend(remaining);
    }

    order
}

/// Samples strictly interior overlap points between two 2D triangles and returns `(depth_a, depth_b)`.
fn compare_overlapping_tri_depths(a: &OccludingTri, b: &OccludingTri) -> Option<(f64, f64)> {
    let a_pts = [a.s0, a.s1, a.s2];
    let b_pts = [b.s0, b.s1, b.s2];
    let a_center = (a.s0 + a.s1 + a.s2) * (1.0 / 3.0);
    let b_center = (b.s0 + b.s1 + b.s2) * (1.0 / 3.0);

    let mut total_first = 0.0;
    let mut total_second = 0.0;
    let mut count = 0usize;

    let mut test_pt = |p: Vec2| {
        if let (Some(za), Some(zb)) = (a.depth_at(p), b.depth_at(p))
            && (za - zb).abs() > 1e-4
        {
            total_first += za;
            total_second += zb;
            count += 1;
        }
    };

    test_pt(a_center);
    test_pt(b_center);
    for &p in &a_pts {
        test_pt(p);
    }
    for &p in &b_pts {
        test_pt(p);
    }

    for ea in 0..3 {
        let a0 = a_pts[ea];
        let a1 = a_pts[(ea + 1) % 3];
        for eb in 0..3 {
            let b0 = b_pts[eb];
            let b1 = b_pts[(eb + 1) % 3];
            if let Some(hit) = segment_intersection_2d(a0, a1, b0, b1) {
                test_pt(hit);
            }
        }
    }

    if count > 0 {
        let inv = 1.0 / (count as f64);
        Some((total_first * inv, total_second * inv))
    } else {
        None
    }
}

fn segment_intersection_2d(a0: Vec2, a1: Vec2, b0: Vec2, b1: Vec2) -> Option<Vec2> {
    let r = a1 - a0;
    let s = b1 - b0;
    let denom = r.perp_dot(s);
    if denom.abs() <= 1e-9 {
        return None;
    }
    let qp = b0 - a0;
    let t = qp.perp_dot(s) / denom;
    let u = qp.perp_dot(r) / denom;
    if (0.02..=0.98).contains(&t) && (0.02..=0.98).contains(&u) {
        Some(a0 + r * t)
    } else {
        None
    }
}

fn compute_face_luminance(normal: Vec3, key_light: Vec3, fill_light: Vec3) -> f64 {
    let key = normal.dot(key_light).max(0.0);
    let fill = normal.dot(fill_light).max(0.0);
    let hemi = 0.5 + 0.5 * normal.z;
    (0.30 + 0.52 * key + 0.14 * fill + 0.10 * hemi).clamp(0.18, 1.0)
}

fn shade_rgb(rgb: [u8; 3], lum: f64) -> Color {
    Color::rgb(
        (f64::from(rgb[0]) * lum).round().clamp(0.0, 255.0) as u8,
        (f64::from(rgb[1]) * lum).round().clamp(0.0, 255.0) as u8,
        (f64::from(rgb[2]) * lum).round().clamp(0.0, 255.0) as u8,
    )
}

fn build_ground_grid(
    lines: &mut Vec<DrawLine>,
    camera: &OrbitCamera3D,
    viewport: Rect2,
    floor_z: f64,
    extent: f64,
) {
    let steps: i32 = 8;
    let step_size = extent / f64::from(steps);
    let center = camera.target;
    let cx = (center.x / step_size).round() * step_size;
    let cy = (center.y / step_size).round() * step_size;

    for i in -steps..=steps {
        let offset = f64::from(i) * step_size;
        let y_start = Vec3::new(cx + offset, cy - extent, floor_z);
        let y_end = Vec3::new(cx + offset, cy + extent, floor_z);
        if let (Some(pa), Some(pb)) = (
            camera.project(y_start, viewport),
            camera.project(y_end, viewport),
        ) {
            lines.push(DrawLine {
                p0: pa.screen,
                p1: pb.screen,
                color: palette::GRID_LINE,
                width_px: 1.0,
                style: LineStyle::Solid,
            });
        }
        let x_start = Vec3::new(cx - extent, cy + offset, floor_z);
        let x_end = Vec3::new(cx + extent, cy + offset, floor_z);
        if let (Some(pc), Some(pd)) = (
            camera.project(x_start, viewport),
            camera.project(x_end, viewport),
        ) {
            lines.push(DrawLine {
                p0: pc.screen,
                p1: pd.screen,
                color: palette::GRID_LINE,
                width_px: 1.0,
                style: LineStyle::Solid,
            });
        }
    }
}

fn build_dimension_box_frame(
    lines: &mut Vec<DrawLine>,
    mesh: &Mesh,
    camera: &OrbitCamera3D,
    viewport: Rect2,
    options: View3DOptions,
) {
    let bbox = mesh.bbox();
    if !bbox.is_valid() {
        return;
    }
    let min = bbox.min;
    let max = bbox.max;
    let size = bbox.size();
    if size.x.max(size.y).max(size.z) <= 1e-6 {
        return;
    }

    let eye = camera.eye();
    let center = bbox.center();
    let (bx, fx) = if eye.x >= center.x {
        (min.x, max.x)
    } else {
        (max.x, min.x)
    };
    let (by, fy) = if eye.y >= center.y {
        (min.y, max.y)
    } else {
        (max.y, min.y)
    };
    let (bz, fz) = if eye.z >= center.z {
        (min.z, max.z)
    } else {
        (max.z, min.z)
    };

    let frame_color = if options.dark_theme {
        Color::rgba(148, 163, 184, 115)
    } else {
        Color::rgba(100, 116, 139, 130)
    };

    // Draw the 3 rear faces of the bounding box (9 edges) behind the 3D model.
    let rear_edges = [
        // Rear Z plane (floor / ceiling)
        (Vec3::new(bx, by, bz), Vec3::new(fx, by, bz)),
        (Vec3::new(fx, by, bz), Vec3::new(fx, fy, bz)),
        (Vec3::new(fx, fy, bz), Vec3::new(bx, fy, bz)),
        (Vec3::new(bx, fy, bz), Vec3::new(bx, by, bz)),
        // Rear X wall
        (Vec3::new(bx, by, bz), Vec3::new(bx, by, fz)),
        (Vec3::new(bx, fy, bz), Vec3::new(bx, fy, fz)),
        (Vec3::new(bx, by, fz), Vec3::new(bx, fy, fz)),
        // Rear Y wall
        (Vec3::new(fx, by, bz), Vec3::new(fx, by, fz)),
        (Vec3::new(bx, by, fz), Vec3::new(fx, by, fz)),
    ];

    for (a, b) in rear_edges {
        if let (Some(pa), Some(pb)) = (camera.project(a, viewport), camera.project(b, viewport)) {
            lines.push(DrawLine {
                p0: pa.screen,
                p1: pb.screen,
                color: frame_color,
                width_px: 1.0,
                style: LineStyle::Solid,
            });
        }
    }
}

#[allow(clippy::too_many_lines)]
fn build_dimension_annotations(
    lines: &mut Vec<DrawLine>,
    labels: &mut Vec<DrawLabel>,
    mesh: &Mesh,
    camera: &OrbitCamera3D,
    viewport: Rect2,
    options: View3DOptions,
) {
    let bbox = mesh.bbox();
    if !bbox.is_valid() {
        return;
    }
    let min = bbox.min;
    let max = bbox.max;
    let size = bbox.size();
    let max_dim = size.x.max(size.y).max(size.z);
    if max_dim <= 1e-6 {
        return;
    }

    let scale = options.model_scale.max(1e-6);
    let eye = camera.eye();
    let center = bbox.center();
    let (_, right, _) = camera.basis();

    let (bx, fx, sx) = if eye.x >= center.x {
        (min.x, max.x, 1.0)
    } else {
        (max.x, min.x, -1.0)
    };
    let (by, fy, sy) = if eye.y >= center.y {
        (min.y, max.y, 1.0)
    } else {
        (max.y, min.y, -1.0)
    };
    let bz = if eye.z >= center.z { min.z } else { max.z };

    let offset = max_dim * 0.14;
    let (ext_color, line_color, label_color) = if options.dark_theme {
        (
            Color::rgba(148, 163, 184, 150),
            Color::rgba(203, 213, 225, 225),
            Color::rgb(241, 245, 249),
        )
    } else {
        (
            Color::rgba(100, 116, 139, 165),
            Color::rgba(51, 65, 85, 235),
            Color::rgb(15, 23, 42),
        )
    };

    // X width along front Y edge on the rear Z plane
    emit_dimension_bar(
        lines,
        labels,
        camera,
        viewport,
        Vec3::new(min.x, fy, bz),
        Vec3::new(max.x, fy, bz),
        Vec3::new(0.0, sy, 0.0),
        offset,
        &format_dim_mm(size.x * scale),
        ext_color,
        line_color,
        label_color,
    );

    // Y depth along front X edge on the rear Z plane
    emit_dimension_bar(
        lines,
        labels,
        camera,
        viewport,
        Vec3::new(fx, min.y, bz),
        Vec3::new(fx, max.y, bz),
        Vec3::new(sx, 0.0, 0.0),
        offset,
        &format_dim_mm(size.y * scale),
        ext_color,
        line_color,
        label_color,
    );

    // Z height along the outer right-hand vertical edge of the bounding box
    let score_a = (Vec3::new(fx, by, center.z) - center).dot(right);
    let score_b = (Vec3::new(bx, fy, center.z) - center).dot(right);
    let (hx, hy, out_z) = if score_a >= score_b {
        let dir_x = Vec3::new(sx, 0.0, 0.0);
        let dir_y = Vec3::new(0.0, -sy, 0.0);
        let out = if dir_x.dot(right) >= dir_y.dot(right) {
            dir_x
        } else {
            dir_y
        };
        (fx, by, out)
    } else {
        let dir_x = Vec3::new(-sx, 0.0, 0.0);
        let dir_y = Vec3::new(0.0, sy, 0.0);
        let out = if dir_x.dot(right) >= dir_y.dot(right) {
            dir_x
        } else {
            dir_y
        };
        (bx, fy, out)
    };
    emit_dimension_bar(
        lines,
        labels,
        camera,
        viewport,
        Vec3::new(hx, hy, min.z),
        Vec3::new(hx, hy, max.z),
        out_z,
        offset,
        &format_dim_mm(size.z * scale),
        ext_color,
        line_color,
        label_color,
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_dimension_bar(
    lines: &mut Vec<DrawLine>,
    labels: &mut Vec<DrawLabel>,
    camera: &OrbitCamera3D,
    viewport: Rect2,
    a0: Vec3,
    a1: Vec3,
    out_dir: Vec3,
    offset: f64,
    text: &str,
    ext_color: Color,
    line_color: Color,
    label_color: Color,
) {
    if a0.distance(a1) <= 1e-5 {
        return;
    }
    let ext_extra = offset * 0.22;
    let d0 = a0 + out_dir * offset;
    let d1 = a1 + out_dir * offset;
    let e0 = a0 + out_dir * (offset + ext_extra);
    let e1 = a1 + out_dir * (offset + ext_extra);

    let (Some(sd0), Some(sd1)) = (camera.project(d0, viewport), camera.project(d1, viewport))
    else {
        return;
    };

    if let (Some(sa0), Some(se0)) = (camera.project(a0, viewport), camera.project(e0, viewport)) {
        lines.push(DrawLine {
            p0: sa0.screen,
            p1: se0.screen,
            color: ext_color,
            width_px: 1.0,
            style: LineStyle::Solid,
        });
    }
    if let (Some(sa1), Some(se1)) = (camera.project(a1, viewport), camera.project(e1, viewport)) {
        lines.push(DrawLine {
            p0: sa1.screen,
            p1: se1.screen,
            color: ext_color,
            width_px: 1.0,
            style: LineStyle::Solid,
        });
    }

    let s0 = sd0.screen;
    let s1 = sd1.screen;
    let seg = s1 - s0;
    let seg_len = seg.length();
    let mid = (s0 + s1) * 0.5;
    let mut label_pos = mid;

    if seg_len >= 18.0 {
        let u = seg * (1.0 / seg_len);
        let perp = Vec2::new(-u.y, u.x);
        let gap_half = (text.len() as f64 * 3.8 + 8.0).min(seg_len * 0.42);
        if seg_len > gap_half * 2.0 + 12.0 {
            lines.push(DrawLine {
                p0: s0,
                p1: mid - u * gap_half,
                color: line_color,
                width_px: 1.15,
                style: LineStyle::Solid,
            });
            lines.push(DrawLine {
                p0: mid + u * gap_half,
                p1: s1,
                color: line_color,
                width_px: 1.15,
                style: LineStyle::Solid,
            });
        } else {
            lines.push(DrawLine {
                p0: s0,
                p1: s1,
                color: line_color,
                width_px: 1.15,
                style: LineStyle::Solid,
            });
            label_pos = mid + perp * 11.0;
        }

        let arrow_len = (seg_len * 0.16).clamp(5.0, 9.0);
        let arrow_w = arrow_len * 0.38;
        let tip0_a = s0 + u * arrow_len + perp * arrow_w;
        let tip0_b = s0 + u * arrow_len - perp * arrow_w;
        let tip1_a = s1 - u * arrow_len + perp * arrow_w;
        let tip1_b = s1 - u * arrow_len - perp * arrow_w;
        for (p0, p1) in [(s0, tip0_a), (s0, tip0_b), (s1, tip1_a), (s1, tip1_b)] {
            lines.push(DrawLine {
                p0,
                p1,
                color: line_color,
                width_px: 1.15,
                style: LineStyle::Solid,
            });
        }
    }

    labels.push(DrawLabel {
        pos: label_pos,
        text: text.to_string(),
        color: label_color,
        size_px: 12.0,
        centered: true,
    });
}

fn format_dim_mm(mm: f64) -> String {
    if mm >= 10.0 {
        format!("{mm:.0}mm")
    } else {
        format!("{mm:.1}mm")
    }
}

fn build_axis_gizmo(
    lines: &mut Vec<DrawLine>,
    labels: &mut Vec<DrawLabel>,
    camera: &OrbitCamera3D,
    viewport: Rect2,
) {
    if viewport.width < 90.0 || viewport.height < 90.0 {
        return;
    }
    let origin = Vec2::new(viewport.x + 42.0, viewport.max_y() - 42.0);
    let len = 24.0;
    let (_, right, up) = camera.basis();

    let axes = [
        (Vec3::new(1.0, 0.0, 0.0), "X", palette::AXIS_X),
        (Vec3::new(0.0, 1.0, 0.0), "Y", palette::AXIS_Y),
        (Vec3::new(0.0, 0.0, 1.0), "Z", palette::AXIS_Z),
    ];

    for (axis, name, color) in axes {
        let sx = axis.dot(right) * len;
        let sy = -axis.dot(up) * len;
        let tip = origin + Vec2::new(sx, sy);
        lines.push(DrawLine {
            p0: origin,
            p1: tip,
            color,
            width_px: 2.0,
            style: LineStyle::Solid,
        });
        let label_pos = origin + Vec2::new(sx * 1.35, sy * 1.35);
        labels.push(DrawLabel {
            pos: label_pos,
            text: name.to_string(),
            color,
            size_px: 11.0,
            centered: true,
        });
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use foldcraft_core::{UnfoldConfig, unfold_mesh};

    #[test]
    fn opaque_3d_renderer_clips_occluded_back_edges_while_transparent_shows_them() {
        // Two parallel front-facing quads along X: a large front wall at x=+10 completely
        // hiding a smaller rear quad at x=-10 when viewed from +X toward the origin.
        let vertices = vec![
            // Front wall (x = +10, y in [-20, 20], z in [-20, 20]), normal +X
            Vec3::new(10.0, -20.0, -20.0),
            Vec3::new(10.0, 20.0, -20.0),
            Vec3::new(10.0, 20.0, 20.0),
            Vec3::new(10.0, -20.0, 20.0),
            // Rear quad (x = -10, y in [-5, 5], z in [-5, 5]), normal +X (completely behind front wall)
            Vec3::new(-10.0, -5.0, -5.0),
            Vec3::new(-10.0, 5.0, -5.0),
            Vec3::new(-10.0, 5.0, 5.0),
            Vec3::new(-10.0, -5.0, 5.0),
        ];
        let faces = vec![[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]];
        let mesh = Mesh::from_indexed(vertices, faces).expect("valid two-quad mesh");

        let camera = OrbitCamera3D {
            target: Vec3::ZERO,
            yaw_rad: 0.0, // eye at (+distance, 0, 0) looking down -X
            pitch_rad: 0.0,
            distance: 100.0,
            fov_y_rad: 42.0_f64.to_radians(),
        };
        let vp = Rect2::new(0.0, 0.0, 600.0, 600.0);

        let opaque_opts = View3DOptions {
            show_wireframe: true,
            opacity: 1.0,
            ..View3DOptions::default()
        };
        let opaque_scene = build_scene_3d(Some(&mesh), None, &camera, vp, &opaque_opts);
        // Front quad has 4 boundary edges + 1 diagonal = 5 visible lines; rear quad's 5 edges must all be occluded!
        assert_eq!(
            opaque_scene.edge_lines.len(),
            5,
            "all 5 edges of the hidden rear quad must be clipped at 0% transparency"
        );
        // Front wall triangles (face 0, 1) must draw AFTER rear quad triangles (face 2, 3).
        let rear_max_pos = opaque_scene
            .triangles
            .iter()
            .enumerate()
            .filter(|(_, t)| t.face_id >= 2)
            .map(|(i, _)| i)
            .max()
            .expect("rear tris");
        let front_min_pos = opaque_scene
            .triangles
            .iter()
            .enumerate()
            .filter(|(_, t)| t.face_id < 2)
            .map(|(i, _)| i)
            .min()
            .expect("front tris");
        assert!(rear_max_pos < front_min_pos);

        // At 50% transparency (X-Ray mode), rear edges become visible too (all 10 edges drawn).
        let xray_opts = View3DOptions {
            show_wireframe: true,
            opacity: 0.5,
            ..View3DOptions::default()
        };
        let xray_scene = build_scene_3d(Some(&mesh), None, &camera, vp, &xray_opts);
        assert_eq!(xray_scene.edge_lines.len(), 10);
    }

    #[test]
    fn inverted_closed_cube_is_auto_oriented_outward() {
        let cube = foldcraft_core::primitives::cube(20.0).expect("cube");
        let inverted_faces: Vec<[usize; 3]> = cube
            .faces()
            .iter()
            .map(|&[a, b, c]| [a, c, b])
            .collect();
        let fixed = Mesh::from_indexed(cube.vertices().to_vec(), inverted_faces)
            .expect("auto-oriented cube");
        assert_eq!(fixed.stats().valley_edge_count, 0);
        assert_eq!(fixed.stats().mountain_edge_count, 12);
    }

    #[test]
    fn seam_gap_separates_cut_seams_while_keeping_joined_edges_watertight() {
        let cube = foldcraft_core::primitives::cube(40.0).expect("cube");
        let pat = unfold_mesh(&cube, &UnfoldConfig::default(), &BTreeSet::new());
        let split = compute_split_face_vertices(&cube, &pat, 0.5);

        let faces = cube.faces();
        let mut checked_joined = 0usize;
        let mut separated_cut = 0usize;

        for edge in cube.edges() {
            let Some(fb) = edge.face_b else { continue };
            let fa = edge.face_a;
            let ca0 = faces[fa].iter().position(|&v| v == edge.v0).expect("v0 a");
            let ca1 = faces[fa].iter().position(|&v| v == edge.v1).expect("v1 a");
            let cb0 = faces[fb].iter().position(|&v| v == edge.v0).expect("v0 b");
            let cb1 = faces[fb].iter().position(|&v| v == edge.v1).expect("v1 b");

            let d0 = split[fa][ca0].distance(split[fb][cb0]);
            let d1 = split[fa][ca1].distance(split[fb][cb1]);

            if pat.joined_edges.contains(&edge.id) {
                assert!(
                    d0 < 1e-9 && d1 < 1e-9,
                    "joined edge {} must remain watertight (d0={d0}, d1={d1})",
                    edge.id
                );
                checked_joined += 1;
            } else if pat.cut_edges.contains(&edge.id) && (d0 > 0.05 || d1 > 0.05) {
                separated_cut += 1;
            }
        }
        assert!(checked_joined > 0);
        assert!(separated_cut > 0, "cut edges must visually separate when seam_gap > 0");
    }

    #[test]
    fn joined_edges_are_hidden_by_default_and_highlighted_only_on_hover() {
        let cube = foldcraft_core::primitives::cube(40.0).expect("cube");
        let pat = unfold_mesh(&cube, &UnfoldConfig::default(), &BTreeSet::new());
        let mut cam = OrbitCamera3D::default();
        cam.fit_bbox(cube.bbox());
        let vp = Rect2::new(0.0, 0.0, 600.0, 600.0);

        // Hide cut seams too so any emitted edge_lines can ONLY come from joined edges.
        let hidden_opts = View3DOptions {
            highlight_cut_seams: false,
            show_fold_colors: false,
            show_wireframe: false,
            ..View3DOptions::default()
        };
        let scene_hidden = build_scene_3d(Some(&cube), Some(&pat), &cam, vp, &hidden_opts);
        assert!(
            scene_hidden.edge_lines.is_empty(),
            "joined edges must have no divider line when show_fold_colors is false"
        );

        // Hovering a joined edge must still emit its highlight line!
        let joined_eid = *pat.joined_edges.iter().next().expect("joined edge");
        let interaction = InteractionState {
            hovered_edge: Some(joined_eid),
            ..InteractionState::default()
        };
        let scene_hover = build_scene_3d_interactive(
            Some(&cube),
            Some(&pat),
            &cam,
            vp,
            &hidden_opts,
            &interaction,
        );
        assert_eq!(scene_hover.highlight_lines.len(), 1);

        // Enabling show_fold_colors reveals the joined fold lines again.
        let shown_opts = View3DOptions {
            show_fold_colors: true,
            ..hidden_opts
        };
        let scene_shown = build_scene_3d(Some(&cube), Some(&pat), &cam, vp, &shown_opts);
        assert!(
            !scene_shown.edge_lines.is_empty(),
            "enabling show_fold_colors should display joined fold lines"
        );
    }

    #[test]
    fn dimension_box_emits_scaled_millimeter_labels() {
        let cube = foldcraft_core::primitives::cube(40.0).expect("cube");
        let mut cam = OrbitCamera3D::default();
        cam.fit_bbox(cube.bbox());
        let vp = Rect2::new(0.0, 0.0, 600.0, 600.0);

        let opts = View3DOptions {
            show_dimensions: true,
            model_scale: 2.5, // 40 * 2.5 = 100mm on all 3 axes
            ..View3DOptions::default()
        };
        let scene = build_scene_3d(Some(&cube), None, &cam, vp, &opts);
        let mm_labels: Vec<&str> = scene
            .gizmo_labels
            .iter()
            .map(|l| l.text.as_str())
            .filter(|t| t.ends_with("mm"))
            .collect();
        assert_eq!(mm_labels, vec!["100mm", "100mm", "100mm"]);

        let off_opts = View3DOptions {
            show_dimensions: false,
            ..opts
        };
        let scene_off = build_scene_3d(Some(&cube), None, &cam, vp, &off_opts);
        assert!(
            !scene_off
                .gizmo_labels
                .iter()
                .any(|l| l.text.ends_with("mm"))
        );
    }
}
