//! Builds a depth-sorted, lit 3D draw list (triangles, cut seams, fold lines,
//! bidirectional hover/selection highlights, ground grid, and orientation triad).

use std::collections::BTreeSet;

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
    pub show_fold_colors: bool,
    pub show_ground_grid: bool,
    pub backface_culling: bool,
    /// Surface opacity of the 3D model (`1.0` = fully opaque, `0.0` = fully transparent wireframe).
    pub opacity: f32,
}

impl Default for View3DOptions {
    fn default() -> Self {
        Self {
            show_shaded: true,
            show_textures: true,
            show_wireframe: false,
            highlight_cut_seams: true,
            show_fold_colors: true,
            show_ground_grid: true,
            backface_culling: true,
            opacity: 1.0,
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
        project_mesh(
            &mut scene,
            mesh,
            pattern,
            camera,
            viewport,
            *options,
            *interaction,
        );
    }

    build_axis_gizmo(
        &mut scene.gizmo_lines,
        &mut scene.gizmo_labels,
        camera,
        viewport,
    );
    scene
}

#[allow(clippy::too_many_lines)]
fn project_mesh(
    scene: &mut Scene3D,
    mesh: &Mesh,
    pattern: Option<&UnfoldedPattern>,
    camera: &OrbitCamera3D,
    viewport: Rect2,
    options: View3DOptions,
    interaction: InteractionState,
) {
    let verts = mesh.vertices();
    let projected: Vec<Option<crate::ProjectedPoint>> = verts
        .iter()
        .map(|&v| camera.project(v, viewport))
        .collect();

    // Collect 3D face IDs belonging to the currently selected 2D island for synchronized highlighting.
    let selected_faces: BTreeSet<usize> = pattern
        .and_then(|pat| {
            let sel = interaction.selected_island?;
            pat.islands
                .iter()
                .find(|i| i.id == sel)
                .map(|island| island.faces.iter().map(|f| f.face_id).collect())
        })
        .unwrap_or_default();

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

    let face_count = mesh.faces().len();
    let mut face_visible = vec![false; face_count];

    for (face_id, tri) in mesh.faces().iter().enumerate() {
        let (Some(p0), Some(p1), Some(p2)) =
            (projected[tri[0]], projected[tri[1]], projected[tri[2]])
        else {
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

            if selected_faces.contains(&face_id) {
                fill = fill.blend(palette::ISLAND_SELECT_TINT_3D, 0.24);
                texture_tint = texture_tint.blend(palette::ISLAND_SELECT_TINT_3D, 0.24);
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

    scene
        .triangles
        .sort_by(|a, b| b.depth.total_cmp(&a.depth));

    project_mesh_edges(
        scene,
        mesh,
        pattern,
        &projected,
        &face_visible,
        options,
        interaction,
    );
}

fn project_mesh_edges(
    scene: &mut Scene3D,
    mesh: &Mesh,
    pattern: Option<&UnfoldedPattern>,
    projected: &[Option<crate::ProjectedPoint>],
    face_visible: &[bool],
    options: View3DOptions,
    interaction: InteractionState,
) {
    let effective_cull = options.backface_culling && options.opacity >= 0.995;
    for edge in mesh.edges() {
        let vis_a = face_visible[edge.face_a];
        let vis_b = edge.face_b.is_some_and(|fb| face_visible[fb]);
        let is_hovered = interaction.hovered_edge == Some(edge.id);
        if !is_hovered && effective_cull && !vis_a && !vis_b {
            continue;
        }
        let (Some(p0), Some(p1)) = (projected[edge.v0], projected[edge.v1]) else {
            continue;
        };

        let is_cut = pattern.is_some_and(|pat| pat.cut_edges.contains(&edge.id));

        if is_hovered {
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
            continue;
        }

        if is_cut && options.highlight_cut_seams {
            scene.edge_lines.push(DrawLine {
                p0: p0.screen,
                p1: p1.screen,
                color: palette::CUT_LINE_3D,
                width_px: 2.3,
                style: LineStyle::Solid,
            });
        } else if options.show_fold_colors && edge.fold_kind != FoldKind::Flat {
            let (color, style, width) = match edge.fold_kind {
                FoldKind::Mountain => (palette::MOUNTAIN_FOLD, LineStyle::Solid, 1.35),
                FoldKind::Valley => (palette::VALLEY_FOLD, LineStyle::Solid, 1.35),
                FoldKind::Boundary => (palette::CUT_LINE_3D, LineStyle::Solid, 2.0),
                FoldKind::Flat => (palette::WIREFRAME_3D, LineStyle::Solid, 0.8),
            };
            scene.edge_lines.push(DrawLine {
                p0: p0.screen,
                p1: p1.screen,
                color,
                width_px: width,
                style,
            });
        } else if options.show_wireframe {
            scene.edge_lines.push(DrawLine {
                p0: p0.screen,
                p1: p1.screen,
                color: palette::WIREFRAME_3D,
                width_px: 0.9,
                style: LineStyle::Solid,
            });
        }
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
