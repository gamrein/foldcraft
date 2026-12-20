//! Translates GUI-agnostic `foldcraft-viewport` scenes into batched `egui::Painter`
//! GPU draw calls (via `eframe`'s `wgpu` backend), including hardware UV-textured triangles.

use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, Stroke, StrokeKind, TextureHandle,
    TextureId,
};
use foldcraft_math::Vec2;
use foldcraft_viewport::{
    Color, DrawCircle, DrawLabel, DrawLine, DrawRect, DrawTriangle, LineStyle, Rect2, Scene2D,
    Scene3D,
};

pub fn rect_to_viewport(rect: Rect) -> Rect2 {
    Rect2::new(
        f64::from(rect.min.x),
        f64::from(rect.min.y),
        f64::from(rect.width()),
        f64::from(rect.height()),
    )
}

pub fn to_color32(c: Color) -> Color32 {
    Color32::from_rgba_unmultiplied(c.r, c.g, c.b, c.a)
}

fn to_pos2(p: Vec2) -> Pos2 {
    Pos2::new(p.x as f32, p.y as f32)
}

fn to_egui_rect(r: Rect2) -> Rect {
    Rect::from_min_size(
        Pos2::new(r.x as f32, r.y as f32),
        egui::vec2(r.width as f32, r.height as f32),
    )
}

/// Paints a complete 3D viewport frame onto an `egui::Painter`.
pub fn paint_scene_3d(
    painter: &egui::Painter,
    scene: &Scene3D,
    textures: &[Option<TextureHandle>],
) {
    for line in &scene.grid_lines {
        paint_line(painter, line);
    }
    paint_triangles_batched(painter, &scene.triangles, textures);
    for line in &scene.edge_lines {
        paint_line(painter, line);
    }
    for line in &scene.highlight_lines {
        paint_line(painter, line);
    }
    for line in &scene.gizmo_lines {
        paint_line(painter, line);
    }
    for label in &scene.gizmo_labels {
        paint_label(painter, label);
    }
}

/// Paints a complete 2D pattern sheet frame onto an `egui::Painter`.
pub fn paint_scene_2d(
    painter: &egui::Painter,
    scene: &Scene2D,
    textures: &[Option<TextureHandle>],
) {
    for rect in &scene.page_rects {
        paint_rect(painter, rect);
    }
    for label in &scene.page_labels {
        paint_label(painter, label);
    }
    paint_triangles_batched(painter, &scene.triangles, textures);
    for line in &scene.lines {
        paint_line(painter, line);
    }
    for rect in &scene.overlay_rects {
        paint_rect(painter, rect);
    }
    for line in &scene.highlight_lines {
        paint_line(painter, line);
    }
    for circle in &scene.overlay_circles {
        paint_circle(painter, circle);
    }
    for label in &scene.island_labels {
        paint_label(painter, label);
    }
}

fn paint_circle(painter: &egui::Painter, circle: &DrawCircle) {
    let center = to_pos2(circle.center);
    let r = circle.radius_px as f32;
    if let Some(fill) = circle.fill {
        painter.circle_filled(center, r, to_color32(fill));
    }
    if let Some((color, width)) = circle.stroke {
        painter.circle_stroke(center, r, Stroke::new(width as f32, to_color32(color)));
    }
}

/// Batches contiguous triangles sharing the same GPU texture (or untextured) into minimal
/// `egui::Mesh` draw calls while preserving exact depth-sorted painter's order.
fn paint_triangles_batched(
    painter: &egui::Painter,
    triangles: &[DrawTriangle],
    textures: &[Option<TextureHandle>],
) {
    if triangles.is_empty() {
        return;
    }

    let mut active_tex: Option<TextureId> = None;
    let mut mesh = egui::Mesh::default();

    let flush = |mesh: &mut egui::Mesh| {
        if !mesh.is_empty() {
            let finished = std::mem::take(mesh);
            painter.add(egui::Shape::mesh(finished));
        }
    };

    for tri in triangles {
        let resolved_tex: Option<(TextureId, [Vec2; 3])> = tri
            .material_id
            .and_then(|mid| textures.get(mid))
            .and_then(Option::as_ref)
            .zip(tri.uvs)
            .map(|(handle, uvs)| (handle.id(), uvs));

        let needed_tex = resolved_tex.map(|(id, _)| id);
        if needed_tex != active_tex {
            flush(&mut mesh);
            active_tex = needed_tex;
            mesh = match needed_tex {
                Some(tex_id) => egui::Mesh::with_texture(tex_id),
                None => egui::Mesh::default(),
            };
        }

        let base = mesh.vertices.len() as u32;
        if let Some((_, uvs)) = resolved_tex {
            let tint = to_color32(tri.texture_tint);
            for i in 0..3 {
                mesh.vertices.push(egui::epaint::Vertex {
                    pos: to_pos2(tri.points[i]),
                    uv: Pos2::new(uvs[i].x as f32, uvs[i].y as f32),
                    color: tint,
                });
            }
        } else {
            let color = to_color32(tri.fill);
            mesh.colored_vertex(to_pos2(tri.points[0]), color);
            mesh.colored_vertex(to_pos2(tri.points[1]), color);
            mesh.colored_vertex(to_pos2(tri.points[2]), color);
        }
        mesh.add_triangle(base, base + 1, base + 2);
    }

    flush(&mut mesh);
}

fn paint_rect(painter: &egui::Painter, item: &DrawRect) {
    let r = to_egui_rect(item.rect);
    if let Some(fill) = item.fill {
        painter.rect_filled(r, CornerRadius::ZERO, to_color32(fill));
    }
    if let Some((color, width, style)) = item.stroke {
        if style == LineStyle::Solid {
            painter.rect_stroke(
                r,
                CornerRadius::ZERO,
                Stroke::new(width as f32, to_color32(color)),
                StrokeKind::Inside,
            );
        } else {
            let corners = [
                Vec2::new(item.rect.x, item.rect.y),
                Vec2::new(item.rect.max_x(), item.rect.y),
                Vec2::new(item.rect.max_x(), item.rect.max_y()),
                Vec2::new(item.rect.x, item.rect.max_y()),
            ];
            for i in 0..4 {
                let next = (i + 1) % 4;
                paint_line(
                    painter,
                    &DrawLine {
                        p0: corners[i],
                        p1: corners[next],
                        color,
                        width_px: width,
                        style,
                    },
                );
            }
        }
    }
}

fn paint_line(painter: &egui::Painter, line: &DrawLine) {
    let stroke = Stroke::new(line.width_px as f32, to_color32(line.color));
    match line.style {
        LineStyle::Solid => {
            painter.line_segment([to_pos2(line.p0), to_pos2(line.p1)], stroke);
        }
        LineStyle::Dashed => {
            paint_patterned_line(painter, line.p0, line.p1, stroke, &[7.0, 4.0]);
        }
        LineStyle::DashDot => {
            paint_patterned_line(painter, line.p0, line.p1, stroke, &[7.0, 3.0, 1.8, 3.0]);
        }
        LineStyle::Dotted => {
            paint_patterned_line(painter, line.p0, line.p1, stroke, &[2.0, 3.5]);
        }
    }
}

/// Draws crisp dashed / dash-dot / dotted lines across arbitrary segment lengths.
fn paint_patterned_line(
    painter: &egui::Painter,
    p0: Vec2,
    p1: Vec2,
    stroke: Stroke,
    pattern: &[f64],
) {
    let delta = p1 - p0;
    let total_len = delta.length();
    if total_len < 0.5 || pattern.is_empty() {
        return;
    }
    let dir = delta * (1.0 / total_len);
    let mut dist = 0.0;
    let mut idx = 0usize;

    while dist < total_len {
        let seg_len = pattern[idx % pattern.len()];
        let end = (dist + seg_len).min(total_len);
        if idx % 2 == 0 {
            let a = p0 + dir * dist;
            let b = p0 + dir * end;
            painter.line_segment([to_pos2(a), to_pos2(b)], stroke);
        }
        dist = end;
        idx += 1;
    }
}

fn paint_label(painter: &egui::Painter, label: &DrawLabel) {
    let align = if label.centered {
        Align2::CENTER_CENTER
    } else {
        Align2::LEFT_TOP
    };
    painter.text(
        to_pos2(label.pos),
        align,
        &label.text,
        FontId::proportional(label.size_px as f32),
        to_color32(label.color),
    );
}
