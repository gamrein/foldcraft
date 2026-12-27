//! CAD-to-Paper mechanical unfolding helpers:
//! - Automatic thin-plate detection for solid CAD bodies (walls, levers, wings, washers)
//! - Single-layer `FlatPlate` and laminated `DoubleFoldPlate` 2D unfolding (preserving all holes/slots)
//! - Exact 2D signed-area inner cutout / hole loop detection (suppresses glue flaps inside axle bores & slots)

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use foldcraft_math::{BBox2, Transform2D, Vec2, Vec3};

use crate::{IslandEdge, Mesh, PatternEdgeKind, UnfoldedFace, UnfoldedIsland};

/// Per-component unfolding mode controlling how solid CAD bodies are converted to paper patterns.
#[must_use]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ComponentUnfoldMode {
    /// Normal 3D hollow shell unfolding with glue flaps (default).
    #[default]
    Solid3D,
    /// Collapse a thin solid CAD plate into a single 2D flat cutout (keeps all holes/slots, drops thin rim walls).
    FlatPlate,
    /// Collapse a thin solid CAD plate into two mirrored halves joined by one 180° fold hinge (stiff laminated part).
    DoubleFoldPlate,
}

impl ComponentUnfoldMode {
    pub const ALL: [Self; 3] = [Self::Solid3D, Self::FlatPlate, Self::DoubleFoldPlate];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Solid3D => "3D-Hohlkörper",
            Self::FlatPlate => "Flache Platte (1×)",
            Self::DoubleFoldPlate => "Klapp-Platte (2×)",
        }
    }

    pub const fn short_label(self) -> &'static str {
        match self {
            Self::Solid3D => "3D",
            Self::FlatPlate => "1×",
            Self::DoubleFoldPlate => "2×",
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Solid3D => "solid",
            Self::FlatPlate => "plate",
            Self::DoubleFoldPlate => "double",
        }
    }

    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "solid" | "3d" | "hollow" => Some(Self::Solid3D),
            "plate" | "flat" | "1x" => Some(Self::FlatPlate),
            "double" | "fold" | "2x" => Some(Self::DoubleFoldPlate),
            _ => None,
        }
    }

    /// Cycles through `Solid3D -> FlatPlate -> DoubleFoldPlate -> Solid3D`.
    pub const fn next(self) -> Self {
        match self {
            Self::Solid3D => Self::FlatPlate,
            Self::FlatPlate => Self::DoubleFoldPlate,
            Self::DoubleFoldPlate => Self::Solid3D,
        }
    }
}

/// Automatically inspects all named components of `mesh` and recommends `FlatPlate` (for thin
/// walls/decks/washers with cutouts) or `DoubleFoldPlate` (for thin solid levers/arms/wings)
/// whenever every connected sub-body of a component is a planar CAD plate with thickness
/// `<= max_thickness_mm`.
pub fn detect_thin_plate_components(
    mesh: &Mesh,
    scale: f64,
    max_thickness_mm: f64,
) -> BTreeMap<usize, ComponentUnfoldMode> {
    let mut modes = BTreeMap::new();
    let max_t = max_thickness_mm.max(0.0);
    if !mesh.has_components() || max_t <= 1e-6 || scale <= 1e-9 {
        return modes;
    }

    for comp_id in 0..mesh.components().len() {
        let shells = component_connected_shells(mesh, comp_id);
        if shells.is_empty() {
            continue;
        }
        let mut all_thin = true;
        let mut any_has_hole = false;
        for shell in &shells {
            let Some(analysis) = analyze_plate_shell(mesh, shell, scale) else {
                all_thin = false;
                break;
            };
            if analysis.thickness_mm > max_t
                || analysis.max_in_plane_span_mm < analysis.thickness_mm * 2.5
                || analysis.cap_area_ratio < 0.48
            {
                all_thin = false;
                break;
            }
            if analysis.has_inner_hole {
                any_has_hole = true;
            }
        }
        if all_thin {
            let recommended = if any_has_hole {
                ComponentUnfoldMode::FlatPlate
            } else {
                ComponentUnfoldMode::DoubleFoldPlate
            };
            modes.insert(comp_id, recommended);
        }
    }
    modes
}

/// Unfolds a `FlatPlate` or `DoubleFoldPlate` component into clean 2D plate island(s)
/// (one island per connected 3D sub-body), preserving exact outer contours and inner holes/slots
/// while discarding thin solid CAD rim and bore walls.
pub fn unfold_thin_plate_component(
    mesh: &Mesh,
    comp_id: usize,
    mode: ComponentUnfoldMode,
    scale: f64,
) -> Vec<UnfoldedIsland> {
    if mode == ComponentUnfoldMode::Solid3D {
        return Vec::new();
    }
    let shells = component_connected_shells(mesh, comp_id);
    let mut islands = Vec::with_capacity(shells.len());
    for shell in &shells {
        if let Some(island) = build_plate_island(mesh, shell, mode, scale) {
            islands.push(island);
        }
    }
    islands
}

/// Returns the set of edge indices inside `island.edges` that belong to closed **inner cutout /
/// hole** boundary loops (negative 2D signed area on CCW triangles).
pub fn detect_inner_hole_cut_edges(island: &UnfoldedIsland) -> BTreeSet<usize> {
    let loops = trace_cut_boundary_loops(island);
    let mut hole_edges = BTreeSet::new();
    if loops.len() <= 1 {
        return hole_edges;
    }
    // Find the loop with the largest |area| (always an outer contour, guarding against flipped winding).
    let max_abs_idx = loops
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.signed_area.abs().total_cmp(&b.signed_area.abs()))
        .map_or(0, |(idx, _)| idx);

    for (idx, lp) in loops.iter().enumerate() {
        if idx != max_abs_idx && lp.is_closed && lp.signed_area < -1e-4 {
            for &edge_idx in &lp.edge_indices {
                hole_edges.insert(edge_idx);
            }
        }
    }
    hole_edges
}

// ---------------------------------------------------------------------------
// Internal geometry helpers
// ---------------------------------------------------------------------------

struct PlateShellAnalysis {
    normal: Vec3,
    t_max: f64,
    thickness_mm: f64,
    max_in_plane_span_mm: f64,
    cap_area_ratio: f64,
    has_inner_hole: bool,
}

fn component_connected_shells(mesh: &Mesh, comp_id: usize) -> Vec<Vec<usize>> {
    let mut comp_faces: BTreeSet<usize> = BTreeSet::new();
    for fid in 0..mesh.faces().len() {
        if mesh.face_component_index(fid) == Some(comp_id) {
            comp_faces.insert(fid);
        }
    }
    let mut visited: BTreeSet<usize> = BTreeSet::new();
    let mut shells: Vec<Vec<usize>> = Vec::new();

    for &start in &comp_faces {
        if !visited.insert(start) {
            continue;
        }
        let mut queue = VecDeque::new();
        queue.push_back(start);
        let mut shell = Vec::new();
        while let Some(fid) = queue.pop_front() {
            shell.push(fid);
            if let Some(fedges) = mesh.face_edges(fid) {
                for eid in fedges {
                    if let Some(nb) = mesh.edges()[eid].other_face(fid)
                        && comp_faces.contains(&nb)
                        && visited.insert(nb)
                    {
                        queue.push_back(nb);
                    }
                }
            }
        }
        shells.push(shell);
    }
    shells
}

fn dominant_planar_normal(mesh: &Mesh, shell_faces: &[usize]) -> Option<Vec3> {
    // Cluster face normals modulo sign (±n within ~10°) weighted by triangle area.
    let mut buckets: Vec<(Vec3, f64)> = Vec::new();
    let verts = mesh.vertices();
    let faces = mesh.faces();
    let normals = mesh.face_normals();

    for &fid in shell_faces {
        let n = normals[fid];
        let [i0, i1, i2] = faces[fid];
        let area = 0.5 * (verts[i1] - verts[i0]).cross(verts[i2] - verts[i0]).length();
        if area <= 1e-12 {
            continue;
        }
        let mut matched = false;
        for (axis, weight) in &mut buckets {
            let d = axis.dot(n);
            if d.abs() >= 0.985 {
                let aligned = if d >= 0.0 { n } else { -n };
                *axis = (*axis * *weight + aligned * area)
                    .normalized()
                    .unwrap_or(*axis);
                *weight += area;
                matched = true;
                break;
            }
        }
        if !matched {
            buckets.push((n, area));
        }
    }

    buckets
        .into_iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(axis, _)| axis)
}

fn tangent_basis(n: Vec3) -> (Vec3, Vec3) {
    let ref_v = if n.z.abs() < 0.9 {
        Vec3::new(0.0, 0.0, 1.0)
    } else {
        Vec3::new(1.0, 0.0, 0.0)
    };
    let u = ref_v
        .cross(n)
        .normalized()
        .unwrap_or(Vec3::new(1.0, 0.0, 0.0));
    let v = n.cross(u).normalized().unwrap_or(Vec3::new(0.0, 1.0, 0.0));
    (u, v)
}

fn analyze_plate_shell(mesh: &Mesh, shell_faces: &[usize], scale: f64) -> Option<PlateShellAnalysis> {
    let mut n_dom = dominant_planar_normal(mesh, shell_faces)?;
    let (u, v) = tangent_basis(n_dom);
    let verts = mesh.vertices();
    let faces = mesh.faces();
    let normals = mesh.face_normals();

    let mut t_min = f64::INFINITY;
    let mut t_max = f64::NEG_INFINITY;
    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;

    for &fid in shell_faces {
        for &vi in &faces[fid] {
            let p = verts[vi];
            let t = p.dot(n_dom);
            let pu = p.dot(u);
            let pv = p.dot(v);
            t_min = t_min.min(t);
            t_max = t_max.max(t);
            u_min = u_min.min(pu);
            u_max = u_max.max(pu);
            v_min = v_min.min(pv);
            v_max = v_max.max(pv);
        }
    }

    let thickness = (t_max - t_min).max(0.0);
    let thickness_mm = thickness * scale;
    let max_in_plane_span_mm = (u_max - u_min).max(v_max - v_min) * scale;
    let tol = (thickness * 0.30).max(1e-4);

    let mut total_area = 0.0;
    let mut pos_cap_area = 0.0;
    let mut neg_cap_area = 0.0;

    for &fid in shell_faces {
        let [i0, i1, i2] = faces[fid];
        let area = 0.5 * (verts[i1] - verts[i0]).cross(verts[i2] - verts[i0]).length();
        total_area += area;
        let d = normals[fid].dot(n_dom).abs();
        let c = (verts[i0] + verts[i1] + verts[i2]) * (1.0 / 3.0);
        let ct = c.dot(n_dom);
        if d >= 0.94 && (t_max - ct).abs() <= tol {
            pos_cap_area += area;
        } else if d >= 0.94 && (ct - t_min).abs() <= tol {
            neg_cap_area += area;
        }
    }

    if total_area <= 1e-12 {
        return None;
    }

    // Orient n_dom toward the side with larger cap area (and deterministic tie-break).
    if neg_cap_area > pos_cap_area + 1e-6 {
        n_dom = -n_dom;
        let new_t_max = -t_min;
        t_max = new_t_max;
    }

    let cap_area_ratio = (pos_cap_area + neg_cap_area) / total_area;

    // Quick hole check: collect cap faces on +n_dom side and count boundary loops.
    let cap_faces = select_top_cap_faces(mesh, shell_faces, n_dom, t_max, thickness);
    let has_inner_hole = cap_has_inner_hole(mesh, &cap_faces, n_dom, scale);

    Some(PlateShellAnalysis {
        normal: n_dom,
        t_max,
        thickness_mm,
        max_in_plane_span_mm,
        cap_area_ratio,
        has_inner_hole,
    })
}

fn select_top_cap_faces(
    mesh: &Mesh,
    shell_faces: &[usize],
    n_dom: Vec3,
    t_max: f64,
    thickness: f64,
) -> Vec<usize> {
    let verts = mesh.vertices();
    let faces = mesh.faces();
    let normals = mesh.face_normals();
    let tol = (thickness * 0.35).max(1e-3);

    let mut caps: Vec<usize> = shell_faces
        .iter()
        .copied()
        .filter(|&fid| {
            let [i0, i1, i2] = faces[fid];
            let c = (verts[i0] + verts[i1] + verts[i2]) * (1.0 / 3.0);
            normals[fid].dot(n_dom).abs() >= 0.92 && (t_max - c.dot(n_dom)).abs() <= tol
        })
        .collect();

    if caps.is_empty() {
        // Fallback: take all faces whose normal aligns with ±n_dom near t_max, or +n_dom globally.
        caps = shell_faces
            .iter()
            .copied()
            .filter(|&fid| normals[fid].dot(n_dom) >= 0.5)
            .collect();
    }
    caps
}

fn cap_has_inner_hole(mesh: &Mesh, cap_faces: &[usize], n_dom: Vec3, scale: f64) -> bool {
    let Some(island) = project_cap_faces_to_island(mesh, cap_faces, n_dom, scale) else {
        return false;
    };
    !detect_inner_hole_cut_edges(&island).is_empty()
}

fn project_cap_faces_to_island(
    mesh: &Mesh,
    cap_faces: &[usize],
    n_dom: Vec3,
    scale: f64,
) -> Option<UnfoldedIsland> {
    if cap_faces.is_empty() {
        return None;
    }
    let (u, v) = tangent_basis(n_dom);
    let verts = mesh.vertices();
    let faces = mesh.faces();
    let cap_set: BTreeSet<usize> = cap_faces.iter().copied().collect();

    let project = |p: Vec3| Vec2::new(p.dot(u) * scale, p.dot(v) * scale);

    let mut unfolded_faces = Vec::with_capacity(cap_faces.len());
    let mut face_flipped = Vec::with_capacity(cap_faces.len());
    for &fid in cap_faces {
        let [i0, i1, i2] = faces[fid];
        let q0 = project(verts[i0]);
        let q1 = project(verts[i1]);
        let q2 = project(verts[i2]);
        let flipped = (q1 - q0).perp_dot(q2 - q0) < 0.0;
        face_flipped.push(flipped);
        let mut uvs = mesh.face_uvs(fid);
        let vertices_2d = if flipped {
            if let Some(ref mut uv) = uvs {
                uv.swap(1, 2);
            }
            [q0, q2, q1]
        } else {
            [q0, q1, q2]
        };
        unfolded_faces.push(UnfoldedFace {
            face_id: fid,
            vertices_2d,
            material_id: mesh.face_material_index(fid),
            uvs,
        });
    }

    // Build edges from the selected cap triangles only, preserving exact mesh edge slot correspondence.
    let mut emitted_interior: BTreeSet<usize> = BTreeSet::new();
    let mut edges: Vec<IslandEdge> = Vec::new();
    for (local_idx, &fid) in cap_faces.iter().enumerate() {
        let Some(fedges) = mesh.face_edges(fid) else {
            continue;
        };
        let face_verts = faces[fid];
        let flipped = face_flipped[local_idx];
        for (slot, eid) in fedges.into_iter().enumerate() {
            let a = project(verts[face_verts[slot]]);
            let b = project(verts[face_verts[(slot + 1) % 3]]);
            let (p0, p1) = if flipped { (b, a) } else { (a, b) };
            let other = mesh.edges()[eid].other_face(fid);
            if other.is_some_and(|nb| cap_set.contains(&nb)) {
                if emitted_interior.insert(eid) {
                    edges.push(IslandEdge {
                        mesh_edge_id: eid,
                        p0,
                        p1,
                        kind: PatternEdgeKind::Flat,
                        dihedral_angle_rad: 0.0,
                        pair_id: None,
                        has_flap: false,
                        is_cutout: false,
                    });
                }
            } else {
                edges.push(IslandEdge {
                    mesh_edge_id: eid,
                    p0,
                    p1,
                    kind: PatternEdgeKind::Cut,
                    dihedral_angle_rad: 0.0,
                    pair_id: None,
                    has_flap: false,
                    is_cutout: false,
                });
            }
        }
    }

    let mut island = UnfoldedIsland {
        id: 0,
        faces: unfolded_faces,
        edges,
        flaps: Vec::new(),
        local_bbox: BBox2::empty(),
        transform: Transform2D::IDENTITY,
    };

    // Flag all inner hole loops as `is_cutout = true`.
    let hole_edges = detect_inner_hole_cut_edges(&island);
    for idx in hole_edges {
        if let Some(e) = island.edges.get_mut(idx) {
            e.is_cutout = true;
        }
    }
    island.normalize_local_origin();
    Some(island)
}

fn build_plate_island(
    mesh: &Mesh,
    shell_faces: &[usize],
    mode: ComponentUnfoldMode,
    scale: f64,
) -> Option<UnfoldedIsland> {
    let analysis = analyze_plate_shell(mesh, shell_faces, scale)?;
    let thickness = analysis.thickness_mm / scale.max(1e-9);
    let cap_faces = select_top_cap_faces(mesh, shell_faces, analysis.normal, analysis.t_max, thickness);
    let mut island = project_cap_faces_to_island(mesh, &cap_faces, analysis.normal, scale)?;

    if mode == ComponentUnfoldMode::DoubleFoldPlate {
        apply_double_fold_mirror(&mut island);
    }
    Some(island)
}

/// Reflects a `FlatPlate` island across its longest straight outer contour edge (marking that
/// edge as a 180° Valley fold hinge) to produce a laminated double-thick paper part.
fn apply_double_fold_mirror(island: &mut UnfoldedIsland) {
    // Pick the longest non-cutout Cut edge on the outer perimeter as the mirror fold hinge.
    let Some(hinge_idx) = island
        .edges
        .iter()
        .enumerate()
        .filter(|(_, e)| e.kind == PatternEdgeKind::Cut && !e.is_cutout)
        .max_by(|(_, a), (_, b)| {
            let la = (a.p1 - a.p0).length_sq();
            let lb = (b.p1 - b.p0).length_sq();
            la.total_cmp(&lb)
        })
        .map(|(idx, _)| idx)
    else {
        return;
    };

    let h0 = island.edges[hinge_idx].p0;
    let h1 = island.edges[hinge_idx].p1;
    let h_vec = h1 - h0;
    let h_len = h_vec.length();
    if h_len <= 1e-6 {
        return;
    }
    let dir = h_vec * (1.0 / h_len);

    // Collect all outer edges collinear with the chosen hinge line so multi-segment straight
    // borders become one clean continuous fold hinge.
    let mut hinge_indices: BTreeSet<usize> = BTreeSet::new();
    for (idx, e) in island.edges.iter().enumerate() {
        if e.kind == PatternEdgeKind::Cut && !e.is_cutout {
            let d0 = (e.p0 - h0).perp_dot(dir).abs();
            let d1 = (e.p1 - h0).perp_dot(dir).abs();
            if d0 <= 0.05 && d1 <= 0.05 {
                hinge_indices.insert(idx);
            }
        }
    }
    if hinge_indices.is_empty() {
        hinge_indices.insert(hinge_idx);
    }

    let reflect = |p: Vec2| -> Vec2 {
        let rel = p - h0;
        let proj = dir * rel.dot(dir);
        let perp = rel - proj;
        h0 + proj - perp
    };

    // Convert hinge edges from Cut to 180° Valley fold crease.
    for &idx in &hinge_indices {
        island.edges[idx].kind = PatternEdgeKind::Valley;
        island.edges[idx].dihedral_angle_rad = -std::f64::consts::PI;
    }

    // Mirror all faces (swapping vertices 1 & 2 to preserve CCW winding in 2D).
    let orig_faces = island.faces.clone();
    for mut f in orig_faces {
        let r0 = reflect(f.vertices_2d[0]);
        let r1 = reflect(f.vertices_2d[1]);
        let r2 = reflect(f.vertices_2d[2]);
        f.vertices_2d = [r0, r2, r1];
        if let Some(ref mut uv) = f.uvs {
            uv.swap(1, 2);
        }
        island.faces.push(f);
    }

    // Mirror all non-hinge edges (reversing p0/p1 to keep outward normal consistent).
    let orig_edges = island.edges.clone();
    for (idx, mut e) in orig_edges.into_iter().enumerate() {
        if hinge_indices.contains(&idx) {
            continue;
        }
        let r0 = reflect(e.p0);
        let r1 = reflect(e.p1);
        e.p0 = r1;
        e.p1 = r0;
        island.edges.push(e);
    }

    island.normalize_local_origin();
}

// ---------------------------------------------------------------------------
// Exact 2D boundary loop tracer (Shoelace signed area for hole detection)
// ---------------------------------------------------------------------------

struct BoundaryLoop {
    edge_indices: Vec<usize>,
    signed_area: f64,
    is_closed: bool,
}

fn quantize_pt(p: Vec2) -> (i64, i64) {
    ((p.x * 20.0).round() as i64, (p.y * 20.0).round() as i64) // 0.05 mm grid
}

fn trace_cut_boundary_loops(island: &UnfoldedIsland) -> Vec<BoundaryLoop> {
    let mut outgoing: BTreeMap<(i64, i64), Vec<usize>> = BTreeMap::new();
    let mut cut_indices: Vec<usize> = Vec::new();
    for (idx, e) in island.edges.iter().enumerate() {
        if e.kind == PatternEdgeKind::Cut {
            cut_indices.push(idx);
            outgoing.entry(quantize_pt(e.p0)).or_default().push(idx);
        }
    }

    let mut used: BTreeSet<usize> = BTreeSet::new();
    let mut loops = Vec::new();

    for &start_idx in &cut_indices {
        if !used.insert(start_idx) {
            continue;
        }
        let mut chain = vec![start_idx];
        let start_key = quantize_pt(island.edges[start_idx].p0);
        let mut curr_end_key = quantize_pt(island.edges[start_idx].p1);
        let mut is_closed = false;

        while let Some(cands) = outgoing.get(&curr_end_key) {
            if curr_end_key == start_key {
                is_closed = true;
                break;
            }
            let Some(&next_idx) = cands.iter().find(|&&ci| !used.contains(&ci)) else {
                break;
            };
            used.insert(next_idx);
            chain.push(next_idx);
            curr_end_key = quantize_pt(island.edges[next_idx].p1);
            if curr_end_key == start_key {
                is_closed = true;
                break;
            }
        }

        let mut area2 = 0.0;
        for &ei in &chain {
            let e = island.edges[ei];
            area2 += e.p0.x * e.p1.y - e.p1.x * e.p0.y;
        }
        loops.push(BoundaryLoop {
            edge_indices: chain,
            signed_area: 0.5 * area2,
            is_closed,
        });
    }

    loops
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_thin_plate_mesh(thickness: f64, with_hole: bool) -> Mesh {
        let mut verts = Vec::new();
        let mut faces = Vec::new();
        if with_hole {
            let outer = [(0.0, 0.0), (40.0, 0.0), (40.0, 40.0), (0.0, 40.0)];
            let inner = [(15.0, 15.0), (25.0, 15.0), (25.0, 25.0), (15.0, 25.0)];
            for &(x, y) in &outer {
                verts.push(Vec3::new(x, y, 0.0));
            }
            for &(x, y) in &outer {
                verts.push(Vec3::new(x, y, thickness));
            }
            for &(x, y) in &inner {
                verts.push(Vec3::new(x, y, 0.0));
            }
            for &(x, y) in &inner {
                verts.push(Vec3::new(x, y, thickness));
            }
            for i in 0..4 {
                let j = (i + 1) % 4;
                // Outer wall
                faces.push([i, j, 4 + j]);
                faces.push([i, 4 + j, 4 + i]);
                // Inner hole wall
                faces.push([8 + i, 12 + i, 12 + j]);
                faces.push([8 + i, 12 + j, 8 + j]);
                // Top cap (+Z)
                faces.push([4 + i, 4 + j, 12 + j]);
                faces.push([4 + i, 12 + j, 12 + i]);
                // Bottom cap (-Z)
                faces.push([i, 8 + i, 8 + j]);
                faces.push([i, 8 + j, j]);
            }
        } else {
            let h = thickness;
            verts = vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(40.0, 0.0, 0.0),
                Vec3::new(40.0, 20.0, 0.0),
                Vec3::new(0.0, 20.0, 0.0),
                Vec3::new(0.0, 0.0, h),
                Vec3::new(40.0, 0.0, h),
                Vec3::new(40.0, 20.0, h),
                Vec3::new(0.0, 20.0, h),
            ];
            let quads = [
                [0, 3, 2, 1],
                [4, 5, 6, 7],
                [0, 1, 5, 4],
                [2, 3, 7, 6],
                [3, 0, 4, 7],
                [1, 2, 6, 5],
            ];
            for q in quads {
                faces.push([q[0], q[1], q[2]]);
                faces.push([q[0], q[2], q[3]]);
            }
        }
        let comps = vec!["Plate".to_string()];
        let fcomps = vec![Some(0); faces.len()];
        Mesh::from_indexed_full(verts, faces, Vec::new(), &[], &[], &[], comps, &fcomps)
            .expect("plate mesh")
    }

    #[test]
    fn detects_and_unfolds_thin_plate_with_cutout_and_double_fold() {
        let plate_hole = make_thin_plate_mesh(1.2, true);
        let detected = detect_thin_plate_components(&plate_hole, 1.0, 2.5);
        assert_eq!(detected.get(&0), Some(&ComponentUnfoldMode::FlatPlate));

        let islands = unfold_thin_plate_component(&plate_hole, 0, ComponentUnfoldMode::FlatPlate, 1.0);
        assert_eq!(islands.len(), 1);
        let cutout_count = islands[0].edges.iter().filter(|e| e.is_cutout).count();
        assert_eq!(cutout_count, 4, "inner 4-edge rectangular hole must be marked is_cutout");
        assert_eq!(islands[0].flaps.len(), 0);

        let solid_lever = make_thin_plate_mesh(1.5, false);
        let detected_lever = detect_thin_plate_components(&solid_lever, 1.0, 2.5);
        assert_eq!(
            detected_lever.get(&0),
            Some(&ComponentUnfoldMode::DoubleFoldPlate)
        );
        let double_islands = unfold_thin_plate_component(
            &solid_lever,
            0,
            ComponentUnfoldMode::DoubleFoldPlate,
            1.0,
        );
        assert_eq!(double_islands.len(), 1);
        assert_eq!(double_islands[0].faces.len(), 4);
        assert!(
            double_islands[0]
                .edges
                .iter()
                .any(|e| e.kind == PatternEdgeKind::Valley),
            "double-fold plate must have a valley mirror hinge"
        );
        // 40 x 20 mirrored across the 40mm edge => 40 x 40 mm
        let bb = double_islands[0].local_bbox;
        assert!((bb.width() - 40.0).abs() < 1e-4 && (bb.height() - 40.0).abs() < 1e-4);
    }

    #[test]
    fn detects_thin_washer_with_inverted_cap_normals_and_circular_cutout() {
        let segs = 12usize;
        let r_out = 10.0;
        let r_in = 4.5;
        let mut verts = Vec::new();
        let mut faces = Vec::new();
        for k in 0..segs {
            let ang = 2.0 * std::f64::consts::PI * (k as f64) / (segs as f64);
            let (c, s) = (ang.cos(), ang.sin());
            verts.push(Vec3::new(0.0, r_out * c, r_out * s)); // 0..segs
        }
        for k in 0..segs {
            let ang = 2.0 * std::f64::consts::PI * (k as f64) / (segs as f64);
            let (c, s) = (ang.cos(), ang.sin());
            verts.push(Vec3::new(1.5, r_out * c, r_out * s)); // segs..2*segs
        }
        for k in 0..segs {
            let ang = 2.0 * std::f64::consts::PI * (k as f64) / (segs as f64);
            let (c, s) = (ang.cos(), ang.sin());
            verts.push(Vec3::new(0.0, r_in * c, r_in * s)); // 2*segs..3*segs
        }
        for k in 0..segs {
            let ang = 2.0 * std::f64::consts::PI * (k as f64) / (segs as f64);
            let (c, s) = (ang.cos(), ang.sin());
            verts.push(Vec3::new(1.5, r_in * c, r_in * s)); // 3*segs..4*segs
        }
        for i in 0..segs {
            let j = (i + 1) % segs;
            let (o0i, o0j) = (i, j);
            let (o1i, o1j) = (segs + i, segs + j);
            let (i0i, i0j) = (2 * segs + i, 2 * segs + j);
            let (i1i, i1j) = (3 * segs + i, 3 * segs + j);
            // Outer wall
            faces.push([o0i, o1i, o1j]);
            faces.push([o0i, o1j, o0j]);
            // Inner bore wall
            faces.push([i0i, i0j, i1j]);
            faces.push([i0i, i1j, i1i]);
            // Intentionally inverted cap normals (pointing inward)
            faces.push([o0i, o0j, i0j]);
            faces.push([o0i, i0j, i0i]);
            faces.push([o1i, i1i, i1j]);
            faces.push([o1i, i1j, o1j]);
        }
        let comps = vec!["Washer".to_string()];
        let fcomps = vec![Some(0); faces.len()];
        let mesh = Mesh::from_indexed_full(verts, faces, Vec::new(), &[], &[], &[], comps, &fcomps)
            .expect("washer mesh");

        let detected = detect_thin_plate_components(&mesh, 1.0, 2.5);
        assert_eq!(detected.get(&0), Some(&ComponentUnfoldMode::FlatPlate));

        let islands = unfold_thin_plate_component(&mesh, 0, ComponentUnfoldMode::FlatPlate, 1.0);
        assert_eq!(islands.len(), 1);
        let cutout_count = islands[0].edges.iter().filter(|e| e.is_cutout).count();
        assert_eq!(
            cutout_count, segs,
            "all inner circular bore segments must be marked is_cutout even with inverted cap winding"
        );
    }
}
