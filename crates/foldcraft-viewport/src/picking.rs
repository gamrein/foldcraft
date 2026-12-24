//! Hit-testing / picking utilities for interactive 3D and 2D edge, face, and island selection.

use foldcraft_core::{Mesh, UnfoldedPattern};
use foldcraft_math::{Transform2D, Vec2};

use crate::{OrbitCamera3D, Rect2, Scene3D, SheetCamera2D};

/// Computes the Euclidean distance from point `p` to the finite line segment `[a, b]`.
pub fn point_to_segment_distance(p: Vec2, a: Vec2, b: Vec2) -> f64 {
    let ab = b - a;
    let len_sq = ab.length_sq();
    if len_sq <= 1e-12 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    let closest = a + ab * t;
    p.distance(closest)
}

/// Tests whether 2D point `p` lies inside (or on the boundary of) triangle `tri` (either winding).
pub fn point_in_triangle(p: Vec2, tri: [Vec2; 3]) -> bool {
    let d0 = (tri[1] - tri[0]).perp_dot(p - tri[0]);
    let d1 = (tri[2] - tri[1]).perp_dot(p - tri[1]);
    let d2 = (tri[0] - tri[2]).perp_dot(p - tri[2]);

    let has_neg = d0 < -1e-9 || d1 < -1e-9 || d2 < -1e-9;
    let has_pos = d0 > 1e-9 || d1 > 1e-9 || d2 > 1e-9;
    !(has_neg && has_pos)
}

#[derive(Clone, Copy)]
struct PickOccluderTri {
    fid: usize,
    pts: [crate::ProjectedPoint; 3],
    inv_area2: f64,
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
    min_d: f64,
}

/// Picks the closest visible (and unoccluded when `backface_culling` is enabled) 3D mesh edge
/// within `max_dist_px` of `cursor_px`.
pub fn pick_3d_edge(
    mesh: &Mesh,
    camera: &OrbitCamera3D,
    viewport: Rect2,
    cursor_px: Vec2,
    backface_culling: bool,
    max_dist_px: f64,
) -> Option<usize> {
    if !viewport.contains(cursor_px) {
        return None;
    }

    let projected: Vec<Option<crate::ProjectedPoint>> = mesh
        .vertices()
        .iter()
        .map(|&v| camera.project(v, viewport))
        .collect();

    let mut face_visible = vec![false; mesh.faces().len()];
    let mut front_tris: Vec<PickOccluderTri> = Vec::new();
    for (fid, tri) in mesh.faces().iter().enumerate() {
        let (Some(p0), Some(p1), Some(p2)) =
            (projected[tri[0]], projected[tri[1]], projected[tri[2]])
        else {
            continue;
        };
        let screen_area2 = (p1.screen - p0.screen).perp_dot(p2.screen - p0.screen);
        if !backface_culling || screen_area2 < 0.0 {
            face_visible[fid] = true;
            if backface_culling && screen_area2.abs() > 1e-6 {
                front_tris.push(PickOccluderTri {
                    fid,
                    pts: [p0, p1, p2],
                    inv_area2: 1.0 / screen_area2,
                    min_x: p0.screen.x.min(p1.screen.x).min(p2.screen.x),
                    max_x: p0.screen.x.max(p1.screen.x).max(p2.screen.x),
                    min_y: p0.screen.y.min(p1.screen.y).min(p2.screen.y),
                    max_y: p0.screen.y.max(p1.screen.y).max(p2.screen.y),
                    min_d: p0.depth.min(p1.depth).min(p2.depth),
                });
            }
        }
    }

    let mut best: Option<(usize, f64, f64)> = None; // (edge_id, dist_px, depth)
    for edge in mesh.edges() {
        let vis_a = face_visible[edge.face_a];
        let vis_b = edge.face_b.is_some_and(|fb| face_visible[fb]);
        if backface_culling && !vis_a && !vis_b {
            continue;
        }
        let (Some(p0), Some(p1)) = (projected[edge.v0], projected[edge.v1]) else {
            continue;
        };
        // Fast screen-space AABB reject skips ~98% of edges with 4 float comparisons.
        if cursor_px.x < p0.screen.x.min(p1.screen.x) - max_dist_px
            || cursor_px.x > p0.screen.x.max(p1.screen.x) + max_dist_px
            || cursor_px.y < p0.screen.y.min(p1.screen.y) - max_dist_px
            || cursor_px.y > p0.screen.y.max(p1.screen.y) + max_dist_px
        {
            continue;
        }
        let dist = point_to_segment_distance(cursor_px, p0.screen, p1.screen);
        if dist > max_dist_px {
            continue;
        }

        // Compute exact closest point and perspective-correct depth along the edge.
        let ab = p1.screen - p0.screen;
        let len_sq = ab.length_sq();
        let t = if len_sq > 1e-12 {
            ((cursor_px - p0.screen).dot(ab) / len_sq).clamp(0.05, 0.95)
        } else {
            0.5
        };
        let sample_pt = p0.screen + ab * t;
        let inv_z = (1.0 / p0.depth) * (1.0 - t) + (1.0 / p1.depth) * t;
        let edge_depth = if inv_z > 1e-12 {
            1.0 / inv_z
        } else {
            f64::midpoint(p0.depth, p1.depth)
        };

        if backface_culling
            && is_edge_sample_occluded(
                sample_pt,
                edge_depth,
                edge.face_a,
                edge.face_b,
                &front_tris,
            )
        {
            continue;
        }

        let better = match best {
            None => true,
            Some((_, best_dist, best_depth)) => {
                if (dist - best_dist).abs() < 2.0 {
                    edge_depth < best_depth
                } else {
                    dist < best_dist
                }
            }
        };
        if better {
            best = Some((edge.id, dist, edge_depth));
        }
    }
    best.map(|(eid, _, _)| eid)
}

fn is_edge_sample_occluded(
    q: Vec2,
    edge_depth: f64,
    face_a: usize,
    face_b: Option<usize>,
    front_tris: &[PickOccluderTri],
) -> bool {
    let threshold = edge_depth - (edge_depth * 0.0025).max(1e-3);
    for tri in front_tris {
        if tri.fid == face_a || Some(tri.fid) == face_b {
            continue;
        }
        if tri.min_d >= threshold
            || q.x < tri.min_x - 1e-4
            || q.x > tri.max_x + 1e-4
            || q.y < tri.min_y - 1e-4
            || q.y > tri.max_y + 1e-4
        {
            continue;
        }
        let [p0, p1, p2] = tri.pts;
        let w0 = (p1.screen - q).perp_dot(p2.screen - q) * tri.inv_area2;
        if w0 < -1e-5 {
            continue;
        }
        let w1 = (p2.screen - q).perp_dot(p0.screen - q) * tri.inv_area2;
        if w1 < -1e-5 {
            continue;
        }
        let w2 = 1.0 - w0 - w1;
        if w2 < -1e-5 {
            continue;
        }
        let inv_z = w0 / p0.depth + w1 / p1.depth + w2 / p2.depth;
        if inv_z > 1e-12 && (1.0 / inv_z) < threshold {
            return true;
        }
    }
    false
}

/// Picks the front-most rendered 3D face under `cursor_px`.
pub fn pick_3d_face(scene_3d: &Scene3D, cursor_px: Vec2) -> Option<usize> {
    // `scene_3d.triangles` is sorted farthest -> nearest, so iterating in reverse hits front-most first.
    for tri in scene_3d.triangles.iter().rev() {
        let [a, b, c] = tri.points;
        if cursor_px.x < a.x.min(b.x).min(c.x)
            || cursor_px.x > a.x.max(b.x).max(c.x)
            || cursor_px.y < a.y.min(b.y).min(c.y)
            || cursor_px.y > a.y.max(b.y).max(c.y)
        {
            continue;
        }
        if point_in_triangle(cursor_px, tri.points) {
            return Some(tri.face_id);
        }
    }
    None
}

/// Picks the closest 2D pattern edge within `max_dist_px` of `cursor_px`.
///
/// Returns `(island_id, mesh_edge_id)`.
pub fn pick_2d_edge(
    pattern: &UnfoldedPattern,
    camera_2d: &SheetCamera2D,
    viewport_2d: Rect2,
    cursor_px: Vec2,
    max_dist_px: f64,
    live_override: Option<(usize, Transform2D)>,
) -> Option<(usize, usize)> {
    if !viewport_2d.contains(cursor_px) {
        return None;
    }

    let cursor_mm = camera_2d.screen_to_mm(cursor_px, viewport_2d);
    let pad_mm = max_dist_px / camera_2d.pixels_per_mm.max(1e-3) + 2.0;

    let mut best: Option<(usize, usize, f64)> = None;
    for island in &pattern.islands {
        let transform = effective_transform(island.id, island.transform, live_override);
        if live_override.is_none_or(|(id, _)| id != island.id) {
            let bb = island.sheet_bbox();
            if cursor_mm.x < bb.min.x - pad_mm
                || cursor_mm.x > bb.max.x + pad_mm
                || cursor_mm.y < bb.min.y - pad_mm
                || cursor_mm.y > bb.max.y + pad_mm
            {
                continue;
            }
        }
        for edge in &island.edges {
            let p0 = camera_2d.mm_to_screen(transform.apply(edge.p0), viewport_2d);
            let p1 = camera_2d.mm_to_screen(transform.apply(edge.p1), viewport_2d);
            if cursor_px.x < p0.x.min(p1.x) - max_dist_px
                || cursor_px.x > p0.x.max(p1.x) + max_dist_px
                || cursor_px.y < p0.y.min(p1.y) - max_dist_px
                || cursor_px.y > p0.y.max(p1.y) + max_dist_px
            {
                continue;
            }
            let dist = point_to_segment_distance(cursor_px, p0, p1);
            if dist <= max_dist_px && best.is_none_or(|(_, _, bd)| dist < bd) {
                best = Some((island.id, edge.mesh_edge_id, dist));
            }
        }
    }
    best.map(|(iid, eid, _)| (iid, eid))
}

/// Picks the 2D island and face ID under `cursor_px`.
///
/// Returns `(island_id, face_id)`.
pub fn pick_2d_face_and_island(
    pattern: &UnfoldedPattern,
    camera_2d: &SheetCamera2D,
    viewport_2d: Rect2,
    cursor_px: Vec2,
    live_override: Option<(usize, Transform2D)>,
) -> Option<(usize, usize)> {
    if !viewport_2d.contains(cursor_px) {
        return None;
    }

    let cursor_mm = camera_2d.screen_to_mm(cursor_px, viewport_2d);

    // Iterate islands in reverse so later-drawn islands win on overlap.
    for island in pattern.islands.iter().rev() {
        if live_override.is_none_or(|(id, _)| id != island.id) {
            let bb = island.sheet_bbox();
            if cursor_mm.x < bb.min.x - 1.0
                || cursor_mm.x > bb.max.x + 1.0
                || cursor_mm.y < bb.min.y - 1.0
                || cursor_mm.y > bb.max.y + 1.0
            {
                continue;
            }
        }
        let transform = effective_transform(island.id, island.transform, live_override);
        for face in &island.faces {
            let tri = [
                camera_2d.mm_to_screen(transform.apply(face.vertices_2d[0]), viewport_2d),
                camera_2d.mm_to_screen(transform.apply(face.vertices_2d[1]), viewport_2d),
                camera_2d.mm_to_screen(transform.apply(face.vertices_2d[2]), viewport_2d),
            ];
            if point_in_triangle(cursor_px, tri) {
                return Some((island.id, face.face_id));
            }
        }
    }
    None
}

/// Picks a 2D glue flap whose trapezoid polygon contains `cursor_px`.
///
/// Returns `(island_id, mesh_edge_id)` so clicking or hovering directly inside a flap works seamlessly.
pub fn pick_2d_flap(
    pattern: &UnfoldedPattern,
    camera_2d: &SheetCamera2D,
    viewport_2d: Rect2,
    cursor_px: Vec2,
    live_override: Option<(usize, Transform2D)>,
) -> Option<(usize, usize)> {
    if !viewport_2d.contains(cursor_px) {
        return None;
    }

    let cursor_mm = camera_2d.screen_to_mm(cursor_px, viewport_2d);
    for island in pattern.islands.iter().rev() {
        if live_override.is_none_or(|(id, _)| id != island.id) {
            let bb = island.sheet_bbox();
            if cursor_mm.x < bb.min.x - 1.0
                || cursor_mm.x > bb.max.x + 1.0
                || cursor_mm.y < bb.min.y - 1.0
                || cursor_mm.y > bb.max.y + 1.0
            {
                continue;
            }
        }
        let transform = effective_transform(island.id, island.transform, live_override);
        for flap in &island.flaps {
            for tri in flap.triangles() {
                let s_tri = [
                    camera_2d.mm_to_screen(transform.apply(tri[0]), viewport_2d),
                    camera_2d.mm_to_screen(transform.apply(tri[1]), viewport_2d),
                    camera_2d.mm_to_screen(transform.apply(tri[2]), viewport_2d),
                ];
                if point_in_triangle(cursor_px, s_tri) {
                    return Some((island.id, flap.mesh_edge_id));
                }
            }
        }
    }
    None
}

/// Collects all unique cut seam `mesh_edge_id`s whose 2D cut edge or glue flap touches `selection_rect_px`.
pub fn pick_2d_cut_edges_in_rect(
    pattern: &UnfoldedPattern,
    camera_2d: &SheetCamera2D,
    viewport_2d: Rect2,
    selection_rect_px: Rect2,
    live_override: Option<(usize, Transform2D)>,
) -> Vec<usize> {
    use std::collections::BTreeSet;

    let mut selected = BTreeSet::new();
    for island in &pattern.islands {
        let transform = effective_transform(island.id, island.transform, live_override);
        for edge in &island.edges {
            if edge.kind != foldcraft_core::PatternEdgeKind::Cut {
                continue;
            }
            let p0 = camera_2d.mm_to_screen(transform.apply(edge.p0), viewport_2d);
            let p1 = camera_2d.mm_to_screen(transform.apply(edge.p1), viewport_2d);
            let mid = (p0 + p1) * 0.5;
            if selection_rect_px.contains(mid)
                || selection_rect_px.contains(p0)
                || selection_rect_px.contains(p1)
                || segment_intersects_rect(p0, p1, selection_rect_px)
            {
                selected.insert(edge.mesh_edge_id);
            }
        }
        for flap in &island.flaps {
            let mut center = Vec2::ZERO;
            let mut hit = false;
            for &corner in &flap.polygon {
                let sp = camera_2d.mm_to_screen(transform.apply(corner), viewport_2d);
                center += sp;
                if selection_rect_px.contains(sp) {
                    hit = true;
                }
            }
            if hit || selection_rect_px.contains(center * 0.25) {
                selected.insert(flap.mesh_edge_id);
            }
        }
    }
    selected.into_iter().collect()
}

/// Vertical stem length (in logical screen pixels) from a selected island's top border to its green rotation dot.
pub const ROTATE_HANDLE_STEM_PX: f64 = 14.0;

/// Radius (in logical screen pixels) of the green 2D rotation handle dot.
pub const ROTATE_HANDLE_RADIUS_PX: f64 = 5.0;

/// Computes the screen-space `(stem_base_px, handle_center_px)` of the green rotation handle
/// sitting centered above `island`'s selection box.
pub fn island_rotation_handle_screen_pos(
    island: &foldcraft_core::UnfoldedIsland,
    transform: Transform2D,
    camera_2d: &SheetCamera2D,
    viewport_2d: Rect2,
) -> Option<(Vec2, Vec2)> {
    let mut bbox = foldcraft_math::BBox2::empty();
    for f in &island.faces {
        for &p in &f.vertices_2d {
            bbox.expand_point(transform.apply(p));
        }
    }
    for flap in &island.flaps {
        for &p in &flap.polygon {
            bbox.expand_point(transform.apply(p));
        }
    }
    if !bbox.is_valid() {
        return None;
    }
    let tl = camera_2d.mm_to_screen(bbox.min, viewport_2d);
    let br = camera_2d.mm_to_screen(bbox.max, viewport_2d);
    let pad = 3.0;
    let stem_base = Vec2::new(f64::midpoint(tl.x, br.x), tl.y.min(br.y) - pad);
    let handle_center = Vec2::new(stem_base.x, stem_base.y - ROTATE_HANDLE_STEM_PX);
    Some((stem_base, handle_center))
}

/// Picks the green rotation handle of any currently selected island within `max_dist_px` of `cursor_px`.
pub fn pick_2d_rotation_handle(
    pattern: &UnfoldedPattern,
    selected_islands: &[usize],
    camera_2d: &SheetCamera2D,
    viewport_2d: Rect2,
    cursor_px: Vec2,
    max_dist_px: f64,
    live_overrides: &[(usize, Transform2D)],
) -> Option<usize> {
    if !viewport_2d.contains(cursor_px) || selected_islands.is_empty() {
        return None;
    }
    let mut best: Option<(usize, f64)> = None;
    for &iid in selected_islands {
        let Some(island) = pattern.islands.iter().find(|i| i.id == iid) else {
            continue;
        };
        let tr = live_overrides
            .iter()
            .find(|&&(id, _)| id == iid)
            .map_or(island.transform, |&(_, t)| t);
        let Some((_, center)) =
            island_rotation_handle_screen_pos(island, tr, camera_2d, viewport_2d)
        else {
            continue;
        };
        let dist = cursor_px.distance(center);
        if dist <= max_dist_px && best.is_none_or(|(_, bd)| dist < bd) {
            best = Some((iid, dist));
        }
    }
    best.map(|(iid, _)| iid)
}

/// Collects all unique island IDs whose 2D face geometry intersects or falls inside `selection_rect_px`.
pub fn pick_2d_islands_in_rect(
    pattern: &UnfoldedPattern,
    camera_2d: &SheetCamera2D,
    viewport_2d: Rect2,
    selection_rect_px: Rect2,
    live_overrides: &[(usize, Transform2D)],
) -> Vec<usize> {
    let mut out = Vec::new();
    for island in &pattern.islands {
        let tr = live_overrides
            .iter()
            .find(|&&(id, _)| id == island.id)
            .map_or(island.transform, |&(_, t)| t);
        let mut hit = false;
        for face in &island.faces {
            let tri = [
                camera_2d.mm_to_screen(tr.apply(face.vertices_2d[0]), viewport_2d),
                camera_2d.mm_to_screen(tr.apply(face.vertices_2d[1]), viewport_2d),
                camera_2d.mm_to_screen(tr.apply(face.vertices_2d[2]), viewport_2d),
            ];
            let tri_min_x = tri[0].x.min(tri[1].x).min(tri[2].x);
            let tri_max_x = tri[0].x.max(tri[1].x).max(tri[2].x);
            let tri_min_y = tri[0].y.min(tri[1].y).min(tri[2].y);
            let tri_max_y = tri[0].y.max(tri[1].y).max(tri[2].y);
            if tri_max_x < selection_rect_px.x
                || tri_min_x > selection_rect_px.max_x()
                || tri_max_y < selection_rect_px.y
                || tri_min_y > selection_rect_px.max_y()
            {
                continue;
            }
            if selection_rect_px.contains(tri[0])
                || selection_rect_px.contains(tri[1])
                || selection_rect_px.contains(tri[2])
                || segment_intersects_rect(tri[0], tri[1], selection_rect_px)
                || segment_intersects_rect(tri[1], tri[2], selection_rect_px)
                || segment_intersects_rect(tri[2], tri[0], selection_rect_px)
                || point_in_triangle(selection_rect_px.center(), tri)
            {
                hit = true;
                break;
            }
        }
        if hit {
            out.push(island.id);
        }
    }
    out
}

fn segment_intersects_rect(p0: Vec2, p1: Vec2, r: Rect2) -> bool {
    let min_x = p0.x.min(p1.x);
    let max_x = p0.x.max(p1.x);
    let min_y = p0.y.min(p1.y);
    let max_y = p0.y.max(p1.y);
    if max_x < r.x || min_x > r.max_x() || max_y < r.y || min_y > r.max_y() {
        return false;
    }
    // Liang-Barsky clip test
    let dx = p1.x - p0.x;
    let dy = p1.y - p0.y;
    let mut t0 = 0.0_f64;
    let mut t1 = 1.0_f64;
    for (p, q) in [
        (-dx, p0.x - r.x),
        (dx, r.max_x() - p0.x),
        (-dy, p0.y - r.y),
        (dy, r.max_y() - p0.y),
    ] {
        if p.abs() <= 1e-12 {
            if q < 0.0 {
                return false;
            }
        } else {
            let t = q / p;
            if p < 0.0 {
                t0 = t0.max(t);
            } else {
                t1 = t1.min(t);
            }
            if t0 > t1 {
                return false;
            }
        }
    }
    true
}

pub(crate) fn effective_transform(
    island_id: usize,
    base: Transform2D,
    live_override: Option<(usize, Transform2D)>,
) -> Transform2D {
    match live_override {
        Some((id, tr)) if id == island_id => tr,
        _ => base,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AppController, SampleModel, build_scene_3d};

    #[test]
    fn picks_3d_face_and_edge_on_centered_cube() {
        let mut ctrl = AppController::default();
        ctrl.load_sample(SampleModel::Cube);
        let vp_3d = Rect2::new(0.0, 0.0, 600.0, 600.0);
        let doc = ctrl.document();
        let mesh = doc.mesh.as_ref().expect("mesh");

        let scene_3d = build_scene_3d(
            Some(mesh),
            doc.pattern.as_ref(),
            &ctrl.camera_3d,
            vp_3d,
            &ctrl.view_3d,
        );

        // Center of viewport hits a front face of the cube
        let hit_face = pick_3d_face(&scene_3d, vp_3d.center());
        assert!(hit_face.is_some(), "center of cube should hit a front face");

        // Midpoint of a visible edge should pick that edge
        let any_edge = mesh
            .edges()
            .iter()
            .find_map(|e| {
                let p0 = ctrl.camera_3d.project(mesh.vertices()[e.v0], vp_3d)?;
                let p1 = ctrl.camera_3d.project(mesh.vertices()[e.v1], vp_3d)?;
                let mid = (p0.screen + p1.screen) * 0.5;
                pick_3d_edge(mesh, &ctrl.camera_3d, vp_3d, mid, true, 8.0)
            });
        assert!(any_edge.is_some(), "should pick at least one visible 3D edge");
    }

    #[test]
    fn picks_2d_island_and_edge_on_unfolded_cube() {
        let mut ctrl = AppController::default();
        ctrl.load_sample(SampleModel::Cube);
        let vp_2d = Rect2::new(0.0, 0.0, 600.0, 600.0);
        ctrl.fit_2d_camera(vp_2d);

        let pat = ctrl.document().pattern.as_ref().expect("pattern");
        let face0 = &pat.islands[0].faces[0];
        let tri_mm = pat.islands[0].face_sheet_vertices(face0);
        let centroid_mm = (tri_mm[0] + tri_mm[1] + tri_mm[2]) * (1.0 / 3.0);
        let cursor = ctrl.camera_2d.mm_to_screen(centroid_mm, vp_2d);

        let picked = pick_2d_face_and_island(pat, &ctrl.camera_2d, vp_2d, cursor, None);
        assert_eq!(picked, Some((0, face0.face_id)));

        let edge0 = &pat.islands[0].edges[0];
        let mid_mm = (pat.islands[0].to_sheet(edge0.p0) + pat.islands[0].to_sheet(edge0.p1)) * 0.5;
        let edge_cursor = ctrl.camera_2d.mm_to_screen(mid_mm, vp_2d);
        let picked_edge = pick_2d_edge(pat, &ctrl.camera_2d, vp_2d, edge_cursor, 8.0, None);
        assert_eq!(picked_edge, Some((0, edge0.mesh_edge_id)));
    }
}
