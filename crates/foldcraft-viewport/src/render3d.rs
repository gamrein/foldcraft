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
            interaction,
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
    interaction: &InteractionState,
) {
    let Some(frame) = CamFrame::new(camera, viewport) else {
        return;
    };

    let verts = mesh.vertices();
    let cam_unsplit: Vec<Vec3> = verts.iter().map(|&v| frame.world_to_cam(v)).collect();
    let unsplit: Vec<Option<crate::ProjectedPoint>> =
        cam_unsplit.iter().map(|&c| frame.project_cam(c)).collect();

    let (projected, cam_per_face) = if options.seam_gap > 1e-3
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
        let cam_faces: Vec<[Vec3; 3]> = split_slice
            .iter()
            .map(|&[v0, v1, v2]| [frame.world_to_cam(v0), frame.world_to_cam(v1), frame.world_to_cam(v2)])
            .collect();
        let per_face = cam_faces
            .iter()
            .map(|&[c0, c1, c2]| [frame.project_cam(c0), frame.project_cam(c1), frame.project_cam(c2)])
            .collect();
        (ProjectedMeshVerts::Split { unsplit, per_face }, Some(cam_faces))
    } else {
        (ProjectedMeshVerts::Shared(unsplit), None)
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
    let mut sort_tris: Vec<SortTri> = Vec::with_capacity(face_count);

    for (face_id, &tri) in mesh.faces().iter().enumerate() {
        let raw_cam = if let Some(ref cam_faces) = cam_per_face {
            cam_faces[face_id]
        } else {
            [cam_unsplit[tri[0]], cam_unsplit[tri[1]], cam_unsplit[tri[2]]]
        };

        // Backface check in 3D camera space (exact even before near-plane clipping!):
        // Eye is at origin; front-facing CCW triangle has `(c1 - c0) x (c2 - c0)` pointing
        // toward the eye (`normal.dot(c0) < 0` in right-handed (right, up, forward) camera space).
        // Wait: right x up = -forward in a right-handed frame where +X=right, +Y=up, +Z=forward?
        // Actually right.cross(up) == -forward (since right = forward x world_up, up = right x forward
        // => right x up = right x (right x forward) = -forward!).
        // Check: for c0=(0,0,10), c1=(1,0,10), c2=(0,1,10) (CCW on screen!):
        // (c1-c0)x(c2-c0) = (1,0,0)x(0,1,0) = (0,0,+1) => dot with c0=(0,0,10) is +10 > 0!
        let cam_cross = (raw_cam[1] - raw_cam[0]).cross(raw_cam[2] - raw_cam[0]);
        let is_front = cam_cross.dot(raw_cam[0]) > 0.0;
        if effective_cull && !is_front {
            continue;
        }

        let mat_idx = mesh.face_material_index(face_id);
        let mat = mat_idx.and_then(|i| mesh.materials().get(i));
        let raw_uvs = mesh.face_uvs(face_id);
        let is_textured = options.show_textures
            && is_front
            && mat.is_some_and(|m| m.diffuse_texture.is_some())
            && raw_uvs.is_some();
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

        let clipped = clip_tri_near_plane(raw_cam, gpu_uvs);
        if clipped.is_empty() {
            continue;
        }
        face_visible[face_id] = true;

        let face_alpha = if is_front { front_alpha } else { back_alpha };
        if !options.show_shaded || face_alpha == 0 {
            continue;
        }

        let mut normal = mesh.face_normals()[face_id];
        if !is_front {
            normal = -normal;
        }
        let lum = compute_face_luminance(normal, key_light, fill_light);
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

        let template = DrawTriangle {
            points: [Vec2::ZERO; 3],
            fill,
            material_id: is_textured.then_some(mat_idx).flatten(),
            uvs: None,
            texture_tint,
            depth: 0.0,
            face_id,
        };

        for (c_tri, uv_tri) in clipped {
            if let Some(st) = SortTri::from_cam(&frame, c_tri, uv_tri, template, 0) {
                let screen_area2 = 1.0 / st.inv_area2;
                occluders.push(OccludingTri::new(
                    face_id,
                    crate::ProjectedPoint {
                        screen: st.draw.points[0],
                        depth: c_tri[0].z,
                    },
                    crate::ProjectedPoint {
                        screen: st.draw.points[1],
                        depth: c_tri[1].z,
                    },
                    crate::ProjectedPoint {
                        screen: st.draw.points[2],
                        depth: c_tri[2].z,
                    },
                    screen_area2,
                ));
                sort_tris.push(st);
            }
        }
    }

    // Build fast 32x32 screen-space depth grid for perspective-correct Z-occlusion clipping of 3D edges.
    let tri_grid = if occluders.is_empty() {
        None
    } else {
        Some(ScreenTriGrid::build(viewport, occluders))
    };

    // Exact Newell back-to-front depth sort with 3D plane splitting for intersecting & cyclic faces.
    scene.triangles = sort_triangles_newell(sort_tris, &frame);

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

    if let Some(pat) = pattern {
        push_3d_flap_arrows(scene, mesh, pat, &frame, interaction);
    }
}

/// Draws Pepakura-style 3D surface arrows from hovered/selected cut seams onto the face/island
/// that currently owns the glue flap (or a crisp 'x' if the flap is turned off).
#[allow(clippy::too_many_lines)]
fn push_3d_flap_arrows(
    scene: &mut Scene3D,
    mesh: &Mesh,
    pattern: &UnfoldedPattern,
    frame: &CamFrame,
    interaction: &InteractionState,
) {
    let in_flap_mode = interaction.tool == ToolMode::EditFlaps;
    if !in_flap_mode && interaction.selected_flap_edges.is_empty() {
        return;
    }

    let mut targets: Vec<(usize, bool)> = Vec::new();
    for &eid in &interaction.selected_flap_edges {
        targets.push((eid, true));
    }
    if in_flap_mode
        && let Some(hov_eid) = interaction.hovered_edge
        && !interaction.selected_flap_edges.contains(&hov_eid)
    {
        targets.push((hov_eid, false));
    }
    if targets.is_empty() {
        return;
    }

    let verts = mesh.vertices();
    let faces = mesh.faces();
    let edges = mesh.edges();

    for (eid, is_selected) in targets {
        let Some(edge) = edges.get(eid) else {
            continue;
        };
        if !pattern.cut_edges.contains(&eid) {
            continue;
        }
        let v0 = verts[edge.v0];
        let v1 = verts[edge.v1];
        let mid_3d = (v0 + v1) * 0.5;
        let Some(mid_proj) = frame.project_cam(frame.world_to_cam(mid_3d)) else {
            continue;
        };

        // Determine which 3D face (face_a or face_b) carries this edge's glue flap (works for both
        // inter-island seams and self-seams on a single island).
        let mut owning_face: Option<usize> = None;
        for island in &pattern.islands {
            let Some(flap) = island.flaps.iter().find(|f| f.mesh_edge_id == eid) else {
                continue;
            };
            let first_face = island.faces.iter().find(|f| f.face_id == edge.face_a);
            let second_face = edge
                .face_b
                .and_then(|fb| island.faces.iter().find(|f| f.face_id == fb));
            match (first_face, second_face) {
                (Some(_), None) => {
                    owning_face = Some(edge.face_a);
                }
                (None, Some(_)) => {
                    owning_face = edge.face_b;
                }
                (Some(_), Some(fb_u)) => {
                    let b0 = flap.polygon[0];
                    let b1 = flap.polygon[3];
                    let tol_sq = (b0.distance(b1) * 1e-3).max(1e-2).powi(2);
                    let fb_has_b0 = fb_u
                        .vertices_2d
                        .iter()
                        .any(|&v| (v - b0).length_sq() <= tol_sq);
                    let fb_has_b1 = fb_u
                        .vertices_2d
                        .iter()
                        .any(|&v| (v - b1).length_sq() <= tol_sq);
                    owning_face = if fb_has_b0 && fb_has_b1 {
                        edge.face_b
                    } else {
                        Some(edge.face_a)
                    };
                }
                (None, None) => {}
            }
            if owning_face.is_some() {
                break;
            }
        }

        let Some(owner_fid) = owning_face else {
            // Flap is turned Off on this cut seam -> draw crisp 'x' marker at the 3D seam midpoint.
            let c = mid_proj.screen;
            let r = 5.0;
            scene.highlight_lines.push(DrawLine {
                p0: Vec2::new(c.x - r, c.y - r),
                p1: Vec2::new(c.x + r, c.y + r),
                color: palette::ACTION_CUT_PREVIEW,
                width_px: 2.4,
                style: LineStyle::Solid,
            });
            scene.highlight_lines.push(DrawLine {
                p0: Vec2::new(c.x - r, c.y + r),
                p1: Vec2::new(c.x + r, c.y - r),
                color: palette::ACTION_CUT_PREVIEW,
                width_px: 2.4,
                style: LineStyle::Solid,
            });
            continue;
        };

        let tri = faces[owner_fid];
        let Some(opp_vid) = tri.into_iter().find(|&v| v != edge.v0 && v != edge.v1) else {
            continue;
        };
        let edge_vec = v1 - v0;
        let Some(e_dir) = edge_vec.normalized() else {
            continue;
        };
        let to_opp = verts[opp_vid] - mid_3d;
        let perp = to_opp - e_dir * to_opp.dot(e_dir);
        let alt = perp.length();
        let Some(inward_dir) = perp.normalized() else {
            continue;
        };
        let step_3d = (alt * 0.6).min(edge_vec.length() * 0.5).max(1e-3);
        let tip_3d = mid_3d + inward_dir * step_3d;
        let Some(tip_proj) = frame.project_cam(frame.world_to_cam(tip_3d)) else {
            continue;
        };

        let screen_delta = tip_proj.screen - mid_proj.screen;
        let Some(s_dir) = screen_delta.normalized() else {
            continue;
        };
        let arrow_len = screen_delta.length().clamp(16.0, 34.0);
        let start = mid_proj.screen;
        let tip = start + s_dir * arrow_len;
        let s_perp = Vec2::new(-s_dir.y, s_dir.x);
        let head_len = (arrow_len * 0.38).clamp(5.5, 10.0);
        let wing_w = head_len * 0.62;
        let wing_base = tip - s_dir * head_len;
        let color = if is_selected {
            palette::FLAP_SELECTED
        } else {
            palette::FLAP_ARROW_ACTIVE
        };

        scene.highlight_lines.push(DrawLine {
            p0: start,
            p1: tip,
            color,
            width_px: 2.8,
            style: LineStyle::Solid,
        });
        scene.highlight_lines.push(DrawLine {
            p0: tip,
            p1: wing_base + s_perp * wing_w,
            color,
            width_px: 2.8,
            style: LineStyle::Solid,
        });
        scene.highlight_lines.push(DrawLine {
            p0: tip,
            p1: wing_base - s_perp * wing_w,
            color,
            width_px: 2.8,
            style: LineStyle::Solid,
        });
    }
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
    interaction: &InteractionState,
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
        let is_flap_selected = interaction.selected_flap_edges.contains(&edge.id);
        if !is_hovered && !is_flap_selected && effective_cull && !vis_a && !vis_b {
            continue;
        }

        let is_cut = is_cut_vec[edge.id];
        let is_open_cut = is_cut || edge.is_boundary();
        let sel_a = selected_face_mask[edge.face_a];
        let sel_b = edge.face_b.is_some_and(|fb| selected_face_mask[fb]);
        let is_selected_border = is_open_cut && (sel_a || sel_b);

        if is_hovered || is_flap_selected {
            let hover_pts = if is_open_cut {
                projected.unsplit_edge(edge.v0, edge.v1)
            } else {
                projected
                    .edge_on_face(edge.face_a, faces[edge.face_a], edge.v0, edge.v1)
                    .or_else(|| projected.unsplit_edge(edge.v0, edge.v1))
            };
            if let Some((p0, p1)) = hover_pts {
                let color = if is_flap_selected {
                    palette::FLAP_SELECTED
                } else {
                    match interaction.tool {
                        ToolMode::CutJoin if !edge.is_boundary() => {
                            if is_cut {
                                palette::ACTION_JOIN_PREVIEW
                            } else {
                                palette::ACTION_CUT_PREVIEW
                            }
                        }
                        ToolMode::EditFlaps => palette::FLAP_ARROW_ACTIVE,
                        _ => palette::HOVER_EDGE,
                    }
                };
                scene.highlight_lines.push(DrawLine {
                    p0: p0.screen,
                    p1: p1.screen,
                    color,
                    width_px: if is_hovered { 3.8 } else { 3.2 },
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
}

impl OccludingTri {
    fn new(
        face_id: usize,
        p0: crate::ProjectedPoint,
        p1: crate::ProjectedPoint,
        p2: crate::ProjectedPoint,
        screen_area2: f64,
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

/// Precomputed camera basis & projection constants reused across all mesh vertices in a frame.
#[derive(Clone, Copy)]
struct CamFrame {
    eye: Vec3,
    forward: Vec3,
    right: Vec3,
    up: Vec3,
    focal_px: f64,
    center: Vec2,
}

impl CamFrame {
    const NEAR_Z: f64 = 1e-3;

    fn new(camera: &OrbitCamera3D, viewport: Rect2) -> Option<Self> {
        if viewport.width <= 1.0 || viewport.height <= 1.0 {
            return None;
        }
        let eye = camera.eye();
        let (forward, right, up) = camera.basis();
        let focal_px = (viewport.height * 0.5) / (camera.fov_y_rad * 0.5).tan();
        Some(Self {
            eye,
            forward,
            right,
            up,
            focal_px,
            center: viewport.center(),
        })
    }

    fn world_to_cam(&self, world: Vec3) -> Vec3 {
        let rel = world - self.eye;
        Vec3::new(
            rel.dot(self.right),
            rel.dot(self.up),
            rel.dot(self.forward),
        )
    }

    fn cam_to_screen(&self, cam: Vec3) -> Vec2 {
        Vec2::new(
            self.center.x + (cam.x / cam.z) * self.focal_px,
            self.center.y - (cam.y / cam.z) * self.focal_px,
        )
    }

    fn project_cam(&self, cam: Vec3) -> Option<crate::ProjectedPoint> {
        if cam.z <= 1e-4 {
            return None;
        }
        Some(crate::ProjectedPoint {
            screen: self.cam_to_screen(cam),
            depth: cam.z,
        })
    }
}

/// Clips a camera-space triangle (and optional UVs) against `cam.z >= CamFrame::NEAR_Z`.
/// Returns 0, 1, or 2 valid triangles strictly in front of the near plane.
fn clip_tri_near_plane(
    cam: [Vec3; 3],
    uvs: Option<[Vec2; 3]>,
) -> Vec<([Vec3; 3], Option<[Vec2; 3]>)> {
    let near = CamFrame::NEAR_Z;
    let in0 = cam[0].z >= near;
    let in1 = cam[1].z >= near;
    let in2 = cam[2].z >= near;

    if in0 && in1 && in2 {
        return vec![(cam, uvs)];
    }
    if !in0 && !in1 && !in2 {
        return Vec::new();
    }

    let mut out_cam: [Vec3; 4] = [Vec3::ZERO; 4];
    let mut out_uv: [Vec2; 4] = [Vec2::ZERO; 4];
    let mut out_len = 0usize;
    let src_uv = uvs.unwrap_or([Vec2::ZERO; 3]);

    for i in 0..3 {
        let j = (i + 1) % 3;
        let a = cam[i];
        let b = cam[j];
        let da = a.z - near;
        let db = b.z - near;
        let a_in = da >= 0.0;
        let b_in = db >= 0.0;

        if a_in && out_len < 4 {
            out_cam[out_len] = a;
            out_uv[out_len] = src_uv[i];
            out_len += 1;
        }
        if a_in != b_in && out_len < 4 {
            let t = (da / (da - db)).clamp(0.0, 1.0);
            out_cam[out_len] = a + (b - a) * t;
            out_cam[out_len].z = near;
            out_uv[out_len] = src_uv[i] + (src_uv[j] - src_uv[i]) * t;
            out_len += 1;
        }
    }

    let mut res = Vec::with_capacity(2);
    if out_len >= 3 {
        let uv0 = uvs.map(|_| [out_uv[0], out_uv[1], out_uv[2]]);
        res.push(([out_cam[0], out_cam[1], out_cam[2]], uv0));
    }
    if out_len == 4 {
        let uv1 = uvs.map(|_| [out_uv[0], out_uv[2], out_uv[3]]);
        res.push(([out_cam[0], out_cam[2], out_cam[3]], uv1));
    }
    res
}

/// Camera-space triangle augmented with plane equation and screen-space bounds for Newell's sort.
#[derive(Clone, Copy)]
struct SortTri {
    draw: DrawTriangle,
    cam: [Vec3; 3],
    /// Unit plane normal in camera space oriented toward the eye (origin), so
    /// `plane_n.dot(x) + plane_d > 0` means `x` is strictly on the near (camera) side.
    plane_n: Vec3,
    plane_d: f64,
    inv_d: [f64; 3],
    inv_area2: f64,
    min_depth: f64,
    max_depth: f64,
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
    split_depth: u8,
}

impl SortTri {
    fn from_cam(
        frame: &CamFrame,
        cam: [Vec3; 3],
        uvs: Option<[Vec2; 3]>,
        mut template: DrawTriangle,
        split_depth: u8,
    ) -> Option<Self> {
        let s0 = frame.cam_to_screen(cam[0]);
        let s1 = frame.cam_to_screen(cam[1]);
        let s2 = frame.cam_to_screen(cam[2]);
        let screen_area2 = (s1 - s0).perp_dot(s2 - s0);
        if screen_area2.abs() <= 1e-5 {
            return None;
        }
        let mut plane_n = (cam[1] - cam[0]).cross(cam[2] - cam[0]).normalized()?;
        let mut plane_d = -plane_n.dot(cam[0]);
        if plane_d < 0.0 {
            plane_n = -plane_n;
            plane_d = -plane_d;
        }

        template.points = [s0, s1, s2];
        template.uvs = uvs;
        template.depth = (cam[0].z + cam[1].z + cam[2].z) / 3.0;

        Some(Self {
            draw: template,
            cam,
            plane_n,
            plane_d,
            inv_d: [1.0 / cam[0].z, 1.0 / cam[1].z, 1.0 / cam[2].z],
            inv_area2: 1.0 / screen_area2,
            min_depth: cam[0].z.min(cam[1].z).min(cam[2].z),
            max_depth: cam[0].z.max(cam[1].z).max(cam[2].z),
            min_x: s0.x.min(s1.x).min(s2.x),
            max_x: s0.x.max(s1.x).max(s2.x),
            min_y: s0.y.min(s1.y).min(s2.y),
            max_y: s0.y.max(s1.y).max(s2.y),
            split_depth,
        })
    }

    /// Evaluates perspective-correct Z-depth at a screen point known to lie on this triangle.
    fn depth_at_screen(&self, q: Vec2) -> Option<f64> {
        let [s0, s1, s2] = self.draw.points;
        let w0 = (s1 - q).perp_dot(s2 - q) * self.inv_area2;
        let w1 = (s2 - q).perp_dot(s0 - q) * self.inv_area2;
        let w2 = 1.0 - w0 - w1;
        let inv_z = w0 * self.inv_d[0] + w1 * self.inv_d[1] + w2 * self.inv_d[2];
        (inv_z > 1e-12).then(|| 1.0 / inv_z)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PairOrder {
    /// `p` is safely behind `q`, or their 2D projections do not overlap.
    PBehindQ,
    /// `q` is strictly behind `p` across their 2D overlap (so `q` must be drawn first).
    QBehindP,
    /// `p` and `q` genuinely intersect in 3D inside their 2D screen overlap region.
    Intersecting,
}

/// Newell's overlap & depth classifier for two triangles whose Z-ranges and 2D AABBs already overlap.
fn classify_overlapping_pair(p: &SortTri, q: &SortTri) -> PairOrder {
    let z_eps = 1e-4 * p.max_depth.max(q.max_depth).max(1.0);

    // Newell Plane Test 1: all vertices of `p` lie on the far (behind) side of `q`'s plane.
    let dp = [
        q.plane_n.dot(p.cam[0]) + q.plane_d,
        q.plane_n.dot(p.cam[1]) + q.plane_d,
        q.plane_n.dot(p.cam[2]) + q.plane_d,
    ];
    if q.plane_d > z_eps && dp[0] <= z_eps && dp[1] <= z_eps && dp[2] <= z_eps {
        return PairOrder::PBehindQ;
    }

    // Newell Plane Test 2: all vertices of `q` lie on the near (in front) side of `p`'s plane.
    let dq = [
        p.plane_n.dot(q.cam[0]) + p.plane_d,
        p.plane_n.dot(q.cam[1]) + p.plane_d,
        p.plane_n.dot(q.cam[2]) + p.plane_d,
    ];
    if p.plane_d > z_eps && dq[0] >= -z_eps && dq[1] >= -z_eps && dq[2] >= -z_eps {
        return PairOrder::PBehindQ;
    }

    // Exact 2D convex polygon intersection of `p` and `q` in screen space.
    let (poly, poly_len) = clip_2d_tri_overlap(p.draw.points, q.draw.points, q.inv_area2);
    if poly_len < 3 || polygon_area_2d(&poly[..poly_len]) < 0.05 {
        return PairOrder::PBehindQ;
    }

    // Fast reverse-plane checks now that genuine 2D screen overlap is proven:
    if q.plane_d > z_eps && dp[0] >= -z_eps && dp[1] >= -z_eps && dp[2] >= -z_eps {
        return PairOrder::QBehindP;
    }
    if p.plane_d > z_eps && dq[0] <= z_eps && dq[1] <= z_eps && dq[2] <= z_eps {
        return PairOrder::QBehindP;
    }

    // Exact perspective-correct depth comparison across all vertices of the 2D overlap polygon.
    // Because `1/z` is affine in screen space, extrema of `z_p - z_q` always occur at vertices.
    let mut min_diff = f64::INFINITY;
    let mut max_diff = f64::NEG_INFINITY;
    for &v in &poly[..poly_len] {
        if let (Some(zp), Some(zq)) = (p.depth_at_screen(v), q.depth_at_screen(v)) {
            let diff = zp - zq;
            min_diff = min_diff.min(diff);
            max_diff = max_diff.max(diff);
        }
    }

    if !min_diff.is_finite() || min_diff >= -z_eps {
        PairOrder::PBehindQ
    } else if max_diff <= z_eps {
        PairOrder::QBehindP
    } else {
        PairOrder::Intersecting
    }
}

/// Clips 2D triangle `subject` against the 3 inward half-planes of `clip` using Sutherland-Hodgman.
/// Returns a stack-allocated convex polygon of up to 6 vertices.
fn clip_2d_tri_overlap(
    subject: [Vec2; 3],
    clip: [Vec2; 3],
    clip_inv_area2: f64,
) -> ([Vec2; 8], usize) {
    let sign = if clip_inv_area2 >= 0.0 { 1.0 } else { -1.0 };
    let mut buf_a = [Vec2::ZERO; 8];
    let mut buf_b = [Vec2::ZERO; 8];
    buf_a[0] = subject[0];
    buf_a[1] = subject[1];
    buf_a[2] = subject[2];
    let mut len = 3usize;

    for edge_i in 0..3 {
        if len < 3 {
            return (buf_a, 0);
        }
        let e0 = clip[edge_i];
        let e1 = clip[(edge_i + 1) % 3];
        let edge_vec = e1 - e0;
        let mut next_len = 0usize;

        for idx in 0..len {
            let a = buf_a[idx];
            let b = buf_a[(idx + 1) % len];
            let da = edge_vec.perp_dot(a - e0) * sign;
            let db = edge_vec.perp_dot(b - e0) * sign;
            let a_in = da >= 0.0;
            let b_in = db >= 0.0;

            if a_in && next_len < 8 {
                buf_b[next_len] = a;
                next_len += 1;
            }
            if a_in != b_in && next_len < 8 {
                let denom = da - db;
                if denom.abs() > 1e-12 {
                    let t = (da / denom).clamp(0.0, 1.0);
                    buf_b[next_len] = a + (b - a) * t;
                    next_len += 1;
                }
            }
        }
        buf_a = buf_b;
        len = next_len;
    }

    (buf_a, len)
}

fn polygon_area_2d(pts: &[Vec2]) -> f64 {
    if pts.len() < 3 {
        return 0.0;
    }
    let mut area2 = 0.0;
    for i in 0..pts.len() {
        let j = (i + 1) % pts.len();
        area2 += pts[i].perp_dot(pts[j]);
    }
    area2.abs() * 0.5
}

/// Splits `tri` along a 3D camera-space plane `(plane_n, plane_d)` oriented toward the eye.
///
/// Returns `Some((back_tris, front_tris))` with exact perspective-correct linear 3D UV interpolation,
/// where `back_tris` lie strictly behind (`<= 0`) and `front_tris` lie strictly in front (`>= 0`).
fn split_tri_by_plane(
    tri: &SortTri,
    plane_n: Vec3,
    plane_d: f64,
    frame: &CamFrame,
) -> Option<(Vec<SortTri>, Vec<SortTri>)> {
    if tri.split_depth >= 32 {
        return None;
    }
    let eps = 1e-5 * tri.max_depth.max(1.0);
    let dist = [
        plane_n.dot(tri.cam[0]) + plane_d,
        plane_n.dot(tri.cam[1]) + plane_d,
        plane_n.dot(tri.cam[2]) + plane_d,
    ];
    let has_front = dist.iter().any(|&d| d > eps);
    let has_back = dist.iter().any(|&d| d < -eps);
    if !has_front || !has_back {
        return None;
    }

    let next_depth = tri.split_depth + 1;
    let back = clip_tri_halfspace(tri, dist, false, frame, next_depth);
    let front = clip_tri_halfspace(tri, dist, true, frame, next_depth);
    if back.is_empty() || front.is_empty() {
        return None;
    }
    Some((back, front))
}

fn clip_tri_halfspace(
    tri: &SortTri,
    dist: [f64; 3],
    keep_front: bool,
    frame: &CamFrame,
    split_depth: u8,
) -> Vec<SortTri> {
    let mut out_cam = [Vec3::ZERO; 4];
    let mut out_uv = [Vec2::ZERO; 4];
    let mut out_len = 0usize;
    let src_uv = tri.draw.uvs.unwrap_or([Vec2::ZERO; 3]);

    for i in 0..3 {
        let j = (i + 1) % 3;
        let da = if keep_front { dist[i] } else { -dist[i] };
        let db = if keep_front { dist[j] } else { -dist[j] };
        let a_in = da >= 0.0;
        let b_in = db >= 0.0;

        if a_in && out_len < 4 {
            out_cam[out_len] = tri.cam[i];
            out_uv[out_len] = src_uv[i];
            out_len += 1;
        }
        if a_in != b_in && out_len < 4 {
            let denom = da - db;
            if denom.abs() > 1e-12 {
                let t = (da / denom).clamp(0.0, 1.0);
                out_cam[out_len] = tri.cam[i] + (tri.cam[j] - tri.cam[i]) * t;
                out_uv[out_len] = src_uv[i] + (src_uv[j] - src_uv[i]) * t;
                out_len += 1;
            }
        }
    }

    let mut result = Vec::with_capacity(2);
    if out_len >= 3 {
        let uv0 = tri.draw.uvs.map(|_| [out_uv[0], out_uv[1], out_uv[2]]);
        if let Some(st) =
            SortTri::from_cam(frame, [out_cam[0], out_cam[1], out_cam[2]], uv0, tri.draw, split_depth)
        {
            result.push(st);
        }
    }
    if out_len == 4 {
        let uv1 = tri.draw.uvs.map(|_| [out_uv[0], out_uv[2], out_uv[3]]);
        if let Some(st) =
            SortTri::from_cam(frame, [out_cam[0], out_cam[2], out_cam[3]], uv1, tri.draw, split_depth)
        {
            result.push(st);
        }
    }
    result
}

/// Inserts split front pieces after `min_after_idx`, preserving the sorted tail invariant on
/// `active[(unsorted_end + 1)..]`.
fn insert_front_pieces(
    tris: &mut Vec<SortTri>,
    active: &mut Vec<usize>,
    marked: &mut Vec<bool>,
    unsorted_end: &mut usize,
    min_after_idx: usize,
    front_pieces: Vec<SortTri>,
) {
    for piece in front_pieces {
        let new_idx = tris.len();
        let piece_max_z = piece.max_depth;
        tris.push(piece);
        marked.push(false);

        let tail_start = (*unsorted_end + 1).min(active.len());
        let rel = active[tail_start..].partition_point(|&i| tris[i].max_depth > piece_max_z);
        let natural_pos = tail_start + rel;
        if natural_pos > min_after_idx {
            active.insert(natural_pos, new_idx);
        } else {
            let pos = (min_after_idx + 1).min(active.len());
            active.insert(pos, new_idx);
            *unsorted_end = (*unsorted_end).max(pos);
        }
    }
}

/// Newell's back-to-front depth-sort algorithm with exact 2D overlap checks and 3D plane splitting.
///
/// Guarantees that foreground walls/roofs are never overwritten by background geometry (even on
/// complex multi-thousand-triangle architectural models with intersecting roofs, floors, and towers).
#[allow(clippy::too_many_lines)]
fn sort_triangles_newell(mut tris: Vec<SortTri>, frame: &CamFrame) -> Vec<DrawTriangle> {
    let orig_n = tris.len();
    if orig_n <= 1 {
        return tris.into_iter().map(|t| t.draw).collect();
    }

    let max_tris = (orig_n.saturating_mul(4)).clamp(orig_n + 64, 24_000);
    let mut active: Vec<usize> = (0..orig_n).collect();
    active.sort_by(|&a, &b| {
        tris[b]
            .max_depth
            .total_cmp(&tris[a].max_depth)
            .then_with(|| tris[b].draw.depth.total_cmp(&tris[a].draw.depth))
    });

    let mut marked: Vec<bool> = vec![false; orig_n];
    let mut marked_list: Vec<usize> = Vec::with_capacity(32);
    let mut output: Vec<DrawTriangle> = Vec::with_capacity(orig_n);
    let mut head = 0usize;
    let mut unsorted_end = 0usize;
    let mut step_guard = 0usize;

    while head < active.len() {
        if unsorted_end < head {
            unsorted_end = head;
        }
        let p_idx = active[head];
        let p = tris[p_idx];
        let z_eps = 1e-4 * p.max_depth.max(1.0);

        let mut conflict: Option<(usize, PairOrder)> = None;
        let mut k = head + 1;
        while k < active.len() {
            let q = &tris[active[k]];
            if k > unsorted_end && q.max_depth <= p.min_depth + z_eps {
                break;
            }
            if p.min_depth < q.max_depth - z_eps
                && p.max_x > q.min_x + 0.05
                && q.max_x > p.min_x + 0.05
                && p.max_y > q.min_y + 0.05
                && q.max_y > p.min_y + 0.05
            {
                let rel = classify_overlapping_pair(&p, q);
                if rel != PairOrder::PBehindQ {
                    conflict = Some((k, rel));
                    break;
                }
            }
            k += 1;
        }

        let Some((k, rel)) = conflict else {
            output.push(p.draw);
            head += 1;
            step_guard = 0;
            for &m in &marked_list {
                marked[m] = false;
            }
            marked_list.clear();
            continue;
        };

        let q_idx = active[k];
        step_guard += 1;
        let is_cycle = marked[q_idx];

        if (rel == PairOrder::Intersecting || is_cycle)
            && tris.len() + 4 <= max_tris
            && step_guard <= 128
        {
            let q = tris[q_idx];
            if let Some((back, front)) = split_tri_by_plane(&p, q.plane_n, q.plane_d, frame) {
                let mut back_ids = Vec::with_capacity(back.len());
                for piece in back {
                    back_ids.push(tris.len());
                    tris.push(piece);
                    marked.push(false);
                }
                active[head] = back_ids[0];
                for (offset, &bid) in back_ids.iter().enumerate().skip(1) {
                    active.insert(head + offset, bid);
                }
                let added = back_ids.len() - 1;
                unsorted_end += added;
                let q_pos = k + added;
                insert_front_pieces(
                    &mut tris,
                    &mut active,
                    &mut marked,
                    &mut unsorted_end,
                    q_pos,
                    front,
                );
                continue;
            }
            if let Some((q_back, q_front)) = split_tri_by_plane(&q, p.plane_n, p.plane_d, frame) {
                active.remove(k);
                if k <= unsorted_end {
                    unsorted_end = unsorted_end.saturating_sub(1);
                }
                for (offset, piece) in q_back.into_iter().enumerate() {
                    let bid = tris.len();
                    tris.push(piece);
                    marked.push(false);
                    active.insert(head + offset, bid);
                    unsorted_end += 1;
                }
                let p_pos = unsorted_end;
                insert_front_pieces(
                    &mut tris,
                    &mut active,
                    &mut marked,
                    &mut unsorted_end,
                    p_pos,
                    q_front,
                );
                continue;
            }
        }

        if !is_cycle && step_guard <= 256 {
            if !marked[p_idx] {
                marked[p_idx] = true;
                marked_list.push(p_idx);
            }
            active[head..=k].rotate_right(1);
            if k > unsorted_end {
                unsorted_end += 1;
            }
        } else {
            // Degenerate/coplanar cycle that cannot be split: emit `p` locally without disturbing
            // any other triangles in the scene.
            output.push(p.draw);
            head += 1;
            step_guard = 0;
            for &m in &marked_list {
                marked[m] = false;
            }
            marked_list.clear();
        }
    }

    output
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

    /// Z-buffer oracle: compares the LAST-drawn triangle at every sample pixel against the
    /// true minimum-Z front-facing triangle from `mesh`, returning `(mismatches, total_covered)`.
    fn count_zbuffer_mismatches(
        mesh: &Mesh,
        camera: &OrbitCamera3D,
        viewport: Rect2,
        scene: &Scene3D,
        grid_steps: usize,
    ) -> (usize, usize) {
        let frame = CamFrame::new(camera, viewport).expect("frame");
        let verts = mesh.vertices();

        // Build exact unsplit occluders for ground-truth Z-buffer comparison.
        let mut oracle_tris: Vec<OccludingTri> = Vec::new();
        for (fid, &tri) in mesh.faces().iter().enumerate() {
            let cam = [
                frame.world_to_cam(verts[tri[0]]),
                frame.world_to_cam(verts[tri[1]]),
                frame.world_to_cam(verts[tri[2]]),
            ];
            let cam_cross = (cam[1] - cam[0]).cross(cam[2] - cam[0]);
            if cam_cross.dot(cam[0]) <= 0.0 {
                continue;
            }
            if cam[0].z <= 1e-3 || cam[1].z <= 1e-3 || cam[2].z <= 1e-3 {
                continue;
            }
            let p0 = frame.project_cam(cam[0]).expect("p0");
            let p1 = frame.project_cam(cam[1]).expect("p1");
            let p2 = frame.project_cam(cam[2]).expect("p2");
            let area2 = (p1.screen - p0.screen).perp_dot(p2.screen - p0.screen);
            if area2.abs() > 1e-5 {
                oracle_tris.push(OccludingTri::new(fid, p0, p1, p2, area2));
            }
        }

        let point_in_draw_tri = |tri: &DrawTriangle, q: Vec2| -> bool {
            let [a, b, c] = tri.points;
            let area2 = (b - a).perp_dot(c - a);
            if area2.abs() <= 1e-6 {
                return false;
            }
            let inv = 1.0 / area2;
            let w0 = (b - q).perp_dot(c - q) * inv;
            let w1 = (c - q).perp_dot(a - q) * inv;
            let w2 = 1.0 - w0 - w1;
            w0 >= -1e-5 && w1 >= -1e-5 && w2 >= -1e-5
        };

        let mut mismatches = 0usize;
        let mut covered = 0usize;
        for gy in 0..grid_steps {
            let y = viewport.y + (gy as f64 + 0.5) * viewport.height / (grid_steps as f64);
            for gx in 0..grid_steps {
                let x = viewport.x + (gx as f64 + 0.5) * viewport.width / (grid_steps as f64);
                let q = Vec2::new(x, y);

                // Find true nearest face at `q`
                let mut best_z = f64::INFINITY;
                let mut best_fid = None;
                for ot in &oracle_tris {
                    if let Some(z) = ot.depth_at(q)
                        && z < best_z
                    {
                        best_z = z;
                        best_fid = Some(ot.face_id);
                    }
                }
                let Some(true_fid) = best_fid else { continue };

                // Find painted top-most triangle at `q`
                let painted = scene.triangles.iter().rev().find(|t| point_in_draw_tri(t, q));
                covered += 1;
                let Some(top_tri) = painted else {
                    mismatches += 1;
                    continue;
                };
                if top_tri.face_id != true_fid {
                    // Allow near-tie right on a shared edge or intersection line (< 0.2% depth diff).
                    let top_z = oracle_tris
                        .iter()
                        .find(|ot| ot.face_id == top_tri.face_id)
                        .and_then(|ot| ot.depth_at(q))
                        .unwrap_or(f64::INFINITY);
                    if (top_z - best_z).abs() > best_z * 2e-3 + 1e-2 {
                        mismatches += 1;
                    }
                }
            }
        }
        (mismatches, covered)
    }

    #[test]
    fn newell_splits_intersecting_floor_and_wall_with_exact_uvs_and_zero_bleed() {
        // Horizontal floor slab (z = 0, x in [-15, 15], y in [-15, 15]) piercing straight through
        // a vertical front wall (x = 0, y in [-15, 15], z in [-12, 12]).
        let vertices = vec![
            // Vertical wall at x = 0, normal +X (facing camera at +X)
            Vec3::new(0.0, -15.0, -12.0),
            Vec3::new(0.0, 15.0, -12.0),
            Vec3::new(0.0, 15.0, 12.0),
            Vec3::new(0.0, -15.0, 12.0),
            // Horizontal floor at z = 0, normal +Z (facing camera above)
            Vec3::new(-15.0, -15.0, 0.0),
            Vec3::new(15.0, -15.0, 0.0),
            Vec3::new(15.0, 15.0, 0.0),
            Vec3::new(-15.0, 15.0, 0.0),
        ];
        let faces = vec![[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]];
        let mat = foldcraft_core::Material {
            name: "test".to_string(),
            diffuse_color: [255, 255, 255],
            texture_path: None,
            diffuse_texture: Some(foldcraft_core::TextureImage {
                width: 2,
                height: 2,
                rgba: vec![255; 16],
            }),
        };
        let face_mats = vec![Some(0); 4];
        let face_uvs = vec![
            Some([Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.0), Vec2::new(1.0, 1.0)]),
            Some([Vec2::new(0.0, 0.0), Vec2::new(1.0, 1.0), Vec2::new(0.0, 1.0)]),
            Some([Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.0), Vec2::new(1.0, 1.0)]),
            Some([Vec2::new(0.0, 0.0), Vec2::new(1.0, 1.0), Vec2::new(0.0, 1.0)]),
        ];
        let mesh = Mesh::from_indexed_with_materials(vertices, faces, vec![mat], &face_mats, &face_uvs)
            .expect("intersecting mesh");

        let vp = Rect2::new(0.0, 0.0, 400.0, 400.0);
        let opts = View3DOptions::default();

        for yaw_deg in [-55.0_f64, -20.0, 0.0, 25.0, 50.0] {
            let cam = OrbitCamera3D {
                target: Vec3::ZERO,
                yaw_rad: yaw_deg.to_radians(),
                pitch_rad: 28.0_f64.to_radians(),
                distance: 55.0,
                ..OrbitCamera3D::default()
            };
            let scene = build_scene_3d(Some(&mesh), None, &cam, vp, &opts);
            assert!(
                scene.triangles.len() > 4,
                "intersecting floor and wall must be split into >4 sub-triangles (yaw={yaw_deg})"
            );
            for tri in &scene.triangles {
                let uvs = tri.uvs.expect("split triangles must preserve UVs");
                for uv in uvs {
                    assert!(
                        uv.x >= -1e-6 && uv.x <= 1.0 + 1e-6 && uv.y >= -1e-6 && uv.y <= 1.0 + 1e-6,
                        "interpolated UV out of range: {uv:?}"
                    );
                }
            }
            let (mismatches, covered) = count_zbuffer_mismatches(&mesh, &cam, vp, &scene, 40);
            assert!(covered > 100);
            assert_eq!(
                mismatches, 0,
                "intersecting floor/wall had {mismatches}/{covered} Z-buffer mismatches at yaw={yaw_deg}"
            );
        }
    }

    #[test]
    fn newell_handles_cyclic_background_overlap_without_overwriting_foreground_wall() {
        // 3 mutually overlapping tilted strips in the background forming a classic 3-way depth cycle,
        // PLUS a clean foreground wall strictly in front of the cycle at x = +20.
        let vertices = vec![
            // Foreground wall at x = +20 (faces +X)
            Vec3::new(20.0, -6.0, -6.0),
            Vec3::new(20.0, 6.0, -6.0),
            Vec3::new(20.0, 6.0, 6.0),
            Vec3::new(20.0, -6.0, 6.0),
            // Strip A (x = -5 at bottom-left, x = +5 at top-right)
            Vec3::new(-5.0, -10.0, -8.0),
            Vec3::new(5.0, 8.0, -2.0),
            Vec3::new(5.0, 6.0, 2.0),
            // Strip B (x = -5 at top, x = +5 at bottom-left)
            Vec3::new(-5.0, 4.0, 10.0),
            Vec3::new(5.0, -9.0, -6.0),
            Vec3::new(5.0, -5.0, -8.0),
            // Strip C (x = -5 at right, x = +5 at top)
            Vec3::new(-5.0, 9.0, -4.0),
            Vec3::new(5.0, -1.0, 9.0),
            Vec3::new(5.0, 3.0, 9.0),
        ];
        let faces = vec![[0, 1, 2], [0, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]];
        let mesh = Mesh::from_indexed(vertices, faces).expect("cyclic mesh");

        let cam = OrbitCamera3D {
            target: Vec3::ZERO,
            yaw_rad: 0.0,
            pitch_rad: 0.0,
            distance: 60.0,
            ..OrbitCamera3D::default()
        };
        let vp = Rect2::new(0.0, 0.0, 400.0, 400.0);
        let opts = View3DOptions {
            backface_culling: false,
            ..View3DOptions::default()
        };
        let scene = build_scene_3d(Some(&mesh), None, &cam, vp, &opts);

        let (mismatches, covered) = count_zbuffer_mismatches(&mesh, &cam, vp, &scene, 40);
        assert!(covered > 100);
        assert_eq!(
            mismatches, 0,
            "foreground wall + cyclic background must have 0 Z-buffer mismatches"
        );
    }

    #[test]
    fn newell_orders_large_multi_tower_castle_mesh_across_orbit_angles() {
        // Build an architectural castle-like stress mesh (> 2,600 triangles):
        // 3 intersecting cylindrical towers + 3 pitched-roof buildings + battlement floor slabs.
        let mut verts: Vec<Vec3> = Vec::new();
        let mut faces: Vec<[usize; 3]> = Vec::new();

        let add_box = |verts: &mut Vec<Vec3>, faces: &mut Vec<[usize; 3]>, c: Vec3, half: Vec3| {
            let b = verts.len();
            let corners = [
                Vec3::new(c.x - half.x, c.y - half.y, c.z - half.z),
                Vec3::new(c.x + half.x, c.y - half.y, c.z - half.z),
                Vec3::new(c.x + half.x, c.y + half.y, c.z - half.z),
                Vec3::new(c.x - half.x, c.y + half.y, c.z - half.z),
                Vec3::new(c.x - half.x, c.y - half.y, c.z + half.z),
                Vec3::new(c.x + half.x, c.y - half.y, c.z + half.z),
                Vec3::new(c.x + half.x, c.y + half.y, c.z + half.z),
                Vec3::new(c.x - half.x, c.y + half.y, c.z + half.z),
            ];
            verts.extend_from_slice(&corners);
            let quads = [
                [0, 3, 2, 1],
                [4, 5, 6, 7],
                [0, 1, 5, 4],
                [1, 2, 6, 5],
                [2, 3, 7, 6],
                [3, 0, 4, 7],
            ];
            for [i0, i1, i2, i3] in quads {
                faces.push([b + i0, b + i1, b + i2]);
                faces.push([b + i0, b + i2, b + i3]);
            }
        };

        let add_cylinder = |verts: &mut Vec<Vec3>,
                            faces: &mut Vec<[usize; 3]>,
                            cx: f64,
                            cy: f64,
                            z0: f64,
                            z1: f64,
                            r: f64,
                            seg_u: usize,
                            seg_v: usize| {
            let base = verts.len();
            for iv in 0..=seg_v {
                let z = z0 + (z1 - z0) * (iv as f64) / (seg_v as f64);
                for iu in 0..seg_u {
                    let a = std::f64::consts::TAU * (iu as f64) / (seg_u as f64);
                    verts.push(Vec3::new(cx + r * a.cos(), cy + r * a.sin(), z));
                }
            }
            for iv in 0..seg_v {
                for iu in 0..seg_u {
                    let next_u = (iu + 1) % seg_u;
                    let a = base + iv * seg_u + iu;
                    let b = base + iv * seg_u + next_u;
                    let c = base + (iv + 1) * seg_u + next_u;
                    let d = base + (iv + 1) * seg_u + iu;
                    faces.push([a, b, c]);
                    faces.push([a, c, d]);
                }
            }
            // Top cap (battlement floor)
            let top_center = verts.len();
            verts.push(Vec3::new(cx, cy, z1));
            let top_ring = base + seg_v * seg_u;
            for iu in 0..seg_u {
                let next_u = (iu + 1) % seg_u;
                faces.push([top_center, top_ring + iu, top_ring + next_u]);
            }
        };

        // 3 detailed round towers (3 * (32*15*2 + 32) = 2,976 tris) + intersecting houses & curtain walls
        add_cylinder(&mut verts, &mut faces, 12.0, 6.0, 0.0, 48.0, 9.5, 32, 15);
        add_cylinder(&mut verts, &mut faces, -16.0, -8.0, 0.0, 34.0, 7.0, 32, 15);
        add_cylinder(&mut verts, &mut faces, -6.0, 14.0, 0.0, 38.0, 6.5, 32, 15);
        // Intersecting houses + curtain walls + overhanging floor slabs (20 boxes = 240 tris)
        add_box(&mut verts, &mut faces, Vec3::new(0.0, 0.0, 12.0), Vec3::new(14.0, 9.0, 12.0));
        add_box(&mut verts, &mut faces, Vec3::new(4.0, -10.0, 8.0), Vec3::new(11.0, 4.0, 8.0));
        add_box(&mut verts, &mut faces, Vec3::new(-10.0, 4.0, 14.0), Vec3::new(9.0, 11.0, 14.0));
        // Interior battlement floor slab piercing tower 1
        add_box(&mut verts, &mut faces, Vec3::new(12.0, 6.0, 40.0), Vec3::new(10.5, 10.5, 0.8));

        assert!(faces.len() > 2600, "stress mesh should exceed old 2500 cap");
        let mesh = Mesh::from_indexed(verts, faces).expect("castle mesh");

        let vp = Rect2::new(0.0, 0.0, 600.0, 600.0);
        let opts = View3DOptions::default();

        for step in 0..6 {
            let mut cam = OrbitCamera3D::default();
            cam.fit_bbox(mesh.bbox());
            cam.yaw_rad = f64::from(step) * (std::f64::consts::TAU / 6.0) + 0.35;
            cam.pitch_rad = 0.42;

            let scene = build_scene_3d(Some(&mesh), None, &cam, vp, &opts);
            let (mismatches, covered) = count_zbuffer_mismatches(&mesh, &cam, vp, &scene, 36);
            assert!(covered > 150);
            assert_eq!(
                mismatches, 0,
                "castle stress mesh had {mismatches}/{covered} Z-buffer mismatches at orbit step {step}"
            );
        }
    }
}
