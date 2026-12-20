//! Interactive 2D/3D knife-cut subdivision for oversized or uncuttable faces/islands.
//!
//! Slices any unfolded 2D island(s) along an arbitrary straight sheet-space segment `[start_mm, end_mm]`,
//! cleanly subdividing intersected triangles in BOTH the 3D `Mesh` (interpolating exact 3D coordinates
//! and per-face UV texture coordinates with zero T-junctions) and the 2D `UnfoldedPattern`, creating
//! real manifold seam edges with matching Pair-IDs and automatic glue flaps.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use foldcraft_math::{Transform2D, Vec2, Vec3};

use crate::{
    CoreError, FlapPlacement, Mesh, SavedIslandData, UnfoldConfig, UnfoldedPattern,
    rebuild_pattern_from_saved_islands,
};

/// Snap tolerance (mm) for treating a vertex as lying directly on the knife cut line
/// so near-grazing cuts never produce degenerate micro-sliver triangles.
const SNAP_EPS_MM: f64 = 0.05;

/// Half-separation nudge (mm) applied perpendicular to the cut line to each newly split piece
/// so the user immediately sees the cut and glue flaps have clean breathing room.
const SPLIT_SEPARATION_HALF_MM: f64 = 4.5;

/// Result of a successful 2D/3D knife-cut subdivision operation.
#[derive(Debug, Clone)]
pub struct KnifeCutResult {
    pub mesh: Mesh,
    pub pattern: UnfoldedPattern,
    pub forced_cuts: BTreeSet<usize>,
    pub preferred_joins: BTreeSet<usize>,
    pub flap_overrides: BTreeMap<usize, FlapPlacement>,
    /// Number of islands that actually split into 2 or more pieces.
    pub split_island_count: usize,
    /// Number of original triangles directly sliced by the knife line.
    pub cut_face_count: usize,
}

#[inline]
const fn canon_pair(a: usize, b: usize) -> (usize, usize) {
    if a < b { (a, b) } else { (b, a) }
}

/// Slices intersected unfolded 2D island(s) along the sheet-space line segment `[start_mm, end_mm]`.
///
/// If `target_island` is `Some(id)`, only faces belonging to that island are targeted for cutting
/// (adjacent islands sharing split boundary edges are still cleanly subdivided without splitting
/// so the 3D mesh remains a crack-free manifold with zero T-junctions).
///
/// Returns `Ok(None)` if the cut segment does not intersect any face/edge.
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
pub fn apply_knife_cut_2d(
    mesh: &Mesh,
    pattern: &UnfoldedPattern,
    config: &UnfoldConfig,
    forced_cuts: &BTreeSet<usize>,
    preferred_joins: &BTreeSet<usize>,
    flap_overrides: &BTreeMap<usize, FlapPlacement>,
    start_mm: Vec2,
    end_mm: Vec2,
    target_island: Option<usize>,
) -> Result<Option<KnifeCutResult>, CoreError> {
    let delta = end_mm - start_mm;
    let seg_len = delta.length();
    if !seg_len.is_finite() || seg_len < 1.0 {
        return Ok(None);
    }
    let dir = delta * (1.0 / seg_len);
    let normal = Vec2::new(-dir.y, dir.x);

    let seg_min_x = start_mm.x.min(end_mm.x) - 1.0;
    let seg_max_x = start_mm.x.max(end_mm.x) + 1.0;
    let seg_min_y = start_mm.y.min(end_mm.y) - 1.0;
    let seg_max_y = start_mm.y.max(end_mm.y) + 1.0;

    // 1. Collect all directly hit triangles, split 3D edges, and collinear existing cut edges.
    let mut new_vertices: Vec<Vec3> = mesh.vertices().to_vec();
    // Canonical (lo, hi) -> (new_vertex_id, t_from_lo)
    let mut split_edges: BTreeMap<(usize, usize), (usize, f64)> = BTreeMap::new();
    // face_id -> snapped signed distances for its 3 corners
    let mut hit_face_dists: BTreeMap<usize, [f64; 3]> = BTreeMap::new();
    let mut collinear_cut_edges: BTreeSet<(usize, usize)> = BTreeSet::new();

    for island in &pattern.islands {
        if let Some(tid) = target_island
            && island.id != tid
        {
            continue;
        }
        let bbox = island.sheet_bbox();
        if !bbox.is_valid()
            || bbox.max.x < seg_min_x
            || bbox.min.x > seg_max_x
            || bbox.max.y < seg_min_y
            || bbox.min.y > seg_max_y
        {
            continue;
        }

        for uf in &island.faces {
            let Some(&tri) = mesh.faces().get(uf.face_id) else {
                continue;
            };
            let sp = [
                island.to_sheet(uf.vertices_2d[0]),
                island.to_sheet(uf.vertices_2d[1]),
                island.to_sheet(uf.vertices_2d[2]),
            ];
            let mut d = [0.0_f64; 3];
            for k in 0..3 {
                let raw = (sp[k] - start_mm).dot(normal);
                d[k] = if raw.abs() < SNAP_EPS_MM { 0.0 } else { raw };
            }

            // Compute overlap of this triangle with the infinite cut line along `dir`.
            let mut s_min = f64::INFINITY;
            let mut s_max = f64::NEG_INFINITY;
            let mut hit_pts = 0usize;
            for k in 0..3 {
                if d[k] == 0.0 {
                    let s = (sp[k] - start_mm).dot(dir);
                    s_min = s_min.min(s);
                    s_max = s_max.max(s);
                    hit_pts += 1;
                }
            }
            for k in 0..3 {
                let next = (k + 1) % 3;
                if d[k] * d[next] < 0.0 {
                    let t = d[k] / (d[k] - d[next]);
                    let pt = sp[k].lerp(sp[next], t);
                    let s = (pt - start_mm).dot(dir);
                    s_min = s_min.min(s);
                    s_max = s_max.max(s);
                    hit_pts += 1;
                }
            }

            if hit_pts < 2 || s_max < -0.5 || s_min > seg_len + 0.5 {
                continue;
            }

            let has_pos = d.iter().any(|&v| v > 0.0);
            let has_neg = d.iter().any(|&v| v < 0.0);

            if has_pos && has_neg {
                hit_face_dists.insert(uf.face_id, d);
                for k in 0..3 {
                    let next = (k + 1) % 3;
                    if d[k] * d[next] < 0.0 {
                        let va = tri[k];
                        let vb = tri[next];
                        let t_ab = (d[k] / (d[k] - d[next])).clamp(0.01, 0.99);
                        let (lo, hi) = canon_pair(va, vb);
                        let t_canon = if va < vb { t_ab } else { 1.0 - t_ab };
                        split_edges.entry((lo, hi)).or_insert_with(|| {
                            let new_pos = new_vertices[lo].lerp(new_vertices[hi], t_canon);
                            let new_vid = new_vertices.len();
                            new_vertices.push(new_pos);
                            (new_vid, t_canon)
                        });
                    }
                }
            } else {
                // Check if an existing edge of this triangle lies directly along the cut segment.
                for k in 0..3 {
                    let next = (k + 1) % 3;
                    if d[k] == 0.0 && d[next] == 0.0 {
                        let sa = (sp[k] - start_mm).dot(dir);
                        let sb = (sp[next] - start_mm).dot(dir);
                        if sa.max(sb) >= -0.5 && sa.min(sb) <= seg_len + 0.5 {
                            collinear_cut_edges.insert(canon_pair(tri[k], tri[next]));
                        }
                    }
                }
            }
        }
    }

    if split_edges.is_empty() && collinear_cut_edges.is_empty() {
        return Ok(None);
    }

    // 2. Index every original face's island membership and local 2D coordinates.
    let old_face_count = mesh.faces().len();
    let mut face_island_idx: Vec<Option<usize>> = vec![None; old_face_count];
    let mut face_local_2d: Vec<[Vec2; 3]> = vec![[Vec2::ZERO; 3]; old_face_count];
    for (isl_idx, island) in pattern.islands.iter().enumerate() {
        for uf in &island.faces {
            if uf.face_id < old_face_count {
                face_island_idx[uf.face_id] = Some(isl_idx);
                face_local_2d[uf.face_id] = uf.vertices_2d;
            }
        }
    }

    // 3. Subdivide every triangle cleanly in 3D, UV, and local 2D simultaneously.
    let mut new_faces: Vec<[usize; 3]> = Vec::with_capacity(old_face_count + split_edges.len() * 2);
    let mut new_face_materials: Vec<Option<usize>> = Vec::with_capacity(old_face_count + 32);
    let mut new_face_uvs: Vec<Option<[Vec2; 3]>> = Vec::with_capacity(old_face_count + 32);
    let mut new_quad_pairs: Vec<[usize; 2]> = Vec::new();
    let mut new_island_faces: Vec<Vec<(usize, [Vec2; 3])>> =
        vec![Vec::new(); pattern.islands.len()];
    let mut old_to_unsplit_new: Vec<Option<usize>> = vec![None; old_face_count];

    let mut knife_cut_v_pairs: BTreeSet<(usize, usize)> = collinear_cut_edges;
    let mut internal_joined_v_pairs: BTreeSet<(usize, usize)> = BTreeSet::new();

    let lookup_split = |a: usize, b: usize| -> Option<(usize, f64)> {
        let (lo, hi) = canon_pair(a, b);
        split_edges
            .get(&(lo, hi))
            .map(|&(w, t_canon)| (w, if a < b { t_canon } else { 1.0 - t_canon }))
    };

    for (old_fid, &tri) in mesh.faces().iter().enumerate() {
        let mat_id = mesh.face_material_index(old_fid);
        let uvs = mesh.face_uvs(old_fid);
        let p2d = face_local_2d[old_fid];
        let isl_idx = face_island_idx[old_fid];
        let hit_d = hit_face_dists.get(&old_fid).copied();

        let edge_splits = [
            lookup_split(tri[0], tri[1]),
            lookup_split(tri[1], tri[2]),
            lookup_split(tri[2], tri[0]),
        ];
        let split_count = edge_splits.iter().filter(|s| s.is_some()).count();

        let mut push_tri =
            |v: [usize; 3], uv: Option<[Vec2; 3]>, q2d: [Vec2; 3]| -> usize {
                let fid = new_faces.len();
                new_faces.push(v);
                new_face_materials.push(mat_id);
                new_face_uvs.push(uv);
                if let Some(ii) = isl_idx {
                    new_island_faces[ii].push((fid, q2d));
                }
                fid
            };

        match split_count {
            0 => {
                let fid = push_tri(tri, uvs, p2d);
                old_to_unsplit_new[old_fid] = Some(fid);
            }
            1 => {
                let Some(e_idx) = edge_splits.iter().position(Option::is_some) else {
                    continue;
                };
                let Some((split_v, ratio)) = edge_splits[e_idx] else {
                    continue;
                };
                let ia = e_idx;
                let ib = (e_idx + 1) % 3;
                let ic = (e_idx + 2) % 3;

                let q_w = p2d[ia].lerp(p2d[ib], ratio);
                let uv_w = uvs.map(|u| u[ia].lerp(u[ib], ratio));

                let uv1 = uvs.zip(uv_w).map(|(u, uw)| [u[ia], uw, u[ic]]);
                let uv2 = uvs.zip(uv_w).map(|(u, uw)| [uw, u[ib], u[ic]]);

                push_tri([tri[ia], split_v, tri[ic]], uv1, [p2d[ia], q_w, p2d[ic]]);
                push_tri([split_v, tri[ib], tri[ic]], uv2, [q_w, p2d[ib], p2d[ic]]);

                let sep = canon_pair(split_v, tri[ic]);
                if hit_d.is_some_and(|d| d[ic] == 0.0) {
                    knife_cut_v_pairs.insert(sep);
                } else {
                    internal_joined_v_pairs.insert(sep);
                }
            }
            2 => {
                // Find the unsplit edge `(b, c)`; `a` is the lone vertex across the two split edges.
                let Some(unsplit_edge) = edge_splits.iter().position(Option::is_none) else {
                    continue;
                };
                let b = unsplit_edge;
                let c = (unsplit_edge + 1) % 3;
                let a = (unsplit_edge + 2) % 3;

                let Some((w_ab, t_ab)) = edge_splits[a] else {
                    continue;
                };
                let Some((w_ca, t_ca)) = edge_splits[c] else {
                    continue;
                };

                let q_ab = p2d[a].lerp(p2d[b], t_ab);
                let q_ca = p2d[c].lerp(p2d[a], t_ca);
                let uv_ab = uvs.map(|u| u[a].lerp(u[b], t_ab));
                let uv_ca = uvs.map(|u| u[c].lerp(u[a], t_ca));

                // Side 1: triangle `(a, w_ab, w_ca)`
                let uv_side1 = uvs
                    .zip(uv_ab)
                    .zip(uv_ca)
                    .map(|((u, uab), uca)| [u[a], uab, uca]);
                push_tri([tri[a], w_ab, w_ca], uv_side1, [p2d[a], q_ab, q_ca]);

                // Side 2: quad `(w_ab, b, c, w_ca)` triangulated along shorter 3D diagonal
                let diag1_len2 = (new_vertices[w_ab] - new_vertices[tri[c]]).length_sq();
                let diag2_len2 = (new_vertices[tri[b]] - new_vertices[w_ca]).length_sq();
                let (f1, f2) = if diag1_len2 <= diag2_len2 {
                    let uv_q1 = uvs.zip(uv_ab).map(|(u, uab)| [uab, u[b], u[c]]);
                    let uv_q2 = uvs
                        .zip(uv_ab)
                        .zip(uv_ca)
                        .map(|((u, uab), uca)| [uab, u[c], uca]);
                    let fa = push_tri([w_ab, tri[b], tri[c]], uv_q1, [q_ab, p2d[b], p2d[c]]);
                    let fb = push_tri([w_ab, tri[c], w_ca], uv_q2, [q_ab, p2d[c], q_ca]);
                    internal_joined_v_pairs.insert(canon_pair(w_ab, tri[c]));
                    (fa, fb)
                } else {
                    let uv_q1 = uvs
                        .zip(uv_ab)
                        .zip(uv_ca)
                        .map(|((u, uab), uca)| [uab, u[b], uca]);
                    let uv_q2 = uvs.zip(uv_ca).map(|(u, uca)| [u[b], u[c], uca]);
                    let fa = push_tri([w_ab, tri[b], w_ca], uv_q1, [q_ab, p2d[b], q_ca]);
                    let fb = push_tri([tri[b], tri[c], w_ca], uv_q2, [p2d[b], p2d[c], q_ca]);
                    internal_joined_v_pairs.insert(canon_pair(tri[b], w_ca));
                    (fa, fb)
                };
                new_quad_pairs.push([f1, f2]);

                let sep = canon_pair(w_ab, w_ca);
                if hit_d.is_some() {
                    knife_cut_v_pairs.insert(sep);
                } else {
                    internal_joined_v_pairs.insert(sep);
                }
            }
            _ => {
                // All 3 edges split: standard 4-triangle subdivision.
                let (Some((w01, t01)), Some((w12, t12)), Some((w20, t20))) =
                    (edge_splits[0], edge_splits[1], edge_splits[2])
                else {
                    continue;
                };
                let q01 = p2d[0].lerp(p2d[1], t01);
                let q12 = p2d[1].lerp(p2d[2], t12);
                let q20 = p2d[2].lerp(p2d[0], t20);
                let u01 = uvs.map(|u| u[0].lerp(u[1], t01));
                let u12 = uvs.map(|u| u[1].lerp(u[2], t12));
                let u20 = uvs.map(|u| u[2].lerp(u[0], t20));

                push_tri(
                    [tri[0], w01, w20],
                    uvs.zip(u01).zip(u20).map(|((u, a), b)| [u[0], a, b]),
                    [p2d[0], q01, q20],
                );
                push_tri(
                    [w01, tri[1], w12],
                    uvs.zip(u01).zip(u12).map(|((u, a), b)| [a, u[1], b]),
                    [q01, p2d[1], q12],
                );
                push_tri(
                    [w20, w12, tri[2]],
                    uvs.zip(u20).zip(u12).map(|((u, a), b)| [a, b, u[2]]),
                    [q20, q12, p2d[2]],
                );
                push_tri(
                    [w01, w12, w20],
                    u01.zip(u12).zip(u20).map(|((a, b), c)| [a, b, c]),
                    [q01, q12, q20],
                );

                // Mark any center edge that lies on the knife line as cut, others as joined.
                let tr = isl_idx.map_or(Transform2D::IDENTITY, |ii| pattern.islands[ii].transform);
                for (va, qa, vb, qb) in [
                    (w01, q01, w12, q12),
                    (w12, q12, w20, q20),
                    (w20, q20, w01, q01),
                ] {
                    let da = (tr.apply(qa) - start_mm).dot(normal).abs();
                    let db = (tr.apply(qb) - start_mm).dot(normal).abs();
                    let pair = canon_pair(va, vb);
                    if hit_d.is_some() && da < 0.15 && db < 0.15 {
                        knife_cut_v_pairs.insert(pair);
                    } else {
                        internal_joined_v_pairs.insert(pair);
                    }
                }
            }
        }
    }

    // Preserve unsplit quad pairs from the original mesh.
    for &[fa, fb] in mesh.quad_pairs() {
        if let (Some(na), Some(nb)) = (
            old_to_unsplit_new.get(fa).copied().flatten(),
            old_to_unsplit_new.get(fb).copied().flatten(),
        ) {
            new_quad_pairs.push([na, nb]);
        }
    }

    // 4. Construct the new watertight 3D mesh.
    let new_mesh = Mesh::from_indexed_with_materials_and_quads(
        new_vertices,
        new_faces,
        mesh.materials().to_vec(),
        &new_face_materials,
        &new_face_uvs,
        &new_quad_pairs,
    )?;

    // 5. Remap joined/cut seams and flap overrides onto the new mesh's edge IDs.
    let mut old_vpair_to_eid: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    for (eid, edge) in mesh.edges().iter().enumerate() {
        old_vpair_to_eid.insert(canon_pair(edge.v0, edge.v1), eid);
    }
    let mut sub_vpair_to_old_eid: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    for (&(lo, hi), &(w, _)) in &split_edges {
        if let Some(&old_eid) = old_vpair_to_eid.get(&(lo, hi)) {
            sub_vpair_to_old_eid.insert(canon_pair(lo, w), old_eid);
            sub_vpair_to_old_eid.insert(canon_pair(w, hi), old_eid);
        }
    }

    let mut new_joined_edges: BTreeSet<usize> = BTreeSet::new();
    let mut new_forced_cuts: BTreeSet<usize> = BTreeSet::new();
    let mut new_preferred_joins: BTreeSet<usize> = BTreeSet::new();
    let mut new_flap_overrides: BTreeMap<usize, FlapPlacement> = BTreeMap::new();

    for (new_eid, edge) in new_mesh.edges().iter().enumerate() {
        let key = canon_pair(edge.v0, edge.v1);
        if knife_cut_v_pairs.contains(&key) {
            if edge.face_b.is_some() {
                new_forced_cuts.insert(new_eid);
            }
        } else if internal_joined_v_pairs.contains(&key) {
            if edge.face_b.is_some() {
                new_joined_edges.insert(new_eid);
            }
        } else if let Some(&old_eid) = old_vpair_to_eid
            .get(&key)
            .or_else(|| sub_vpair_to_old_eid.get(&key))
        {
            if pattern.joined_edges.contains(&old_eid) && edge.face_b.is_some() {
                new_joined_edges.insert(new_eid);
            }
            if forced_cuts.contains(&old_eid) {
                new_forced_cuts.insert(new_eid);
            }
            if preferred_joins.contains(&old_eid) {
                new_preferred_joins.insert(new_eid);
            }
            if let Some(&ov) = flap_overrides.get(&old_eid) {
                new_flap_overrides.insert(new_eid, ov);
            }
        }
    }

    // 6. Split each island into connected components along `new_joined_edges` and nudge split halves apart.
    let mut saved_islands: Vec<SavedIslandData> = Vec::with_capacity(pattern.islands.len() + 2);
    let mut split_island_count = 0usize;

    for (orig_idx, orig_island) in pattern.islands.iter().enumerate() {
        let faces_list = &new_island_faces[orig_idx];
        if faces_list.is_empty() {
            continue;
        }
        let face_map: BTreeMap<usize, [Vec2; 3]> = faces_list.iter().copied().collect();
        let mut visited: BTreeSet<usize> = BTreeSet::new();
        let mut components: Vec<Vec<(usize, [Vec2; 3])>> = Vec::new();

        for &(seed_fid, _) in faces_list {
            if !visited.insert(seed_fid) {
                continue;
            }
            let mut comp = Vec::new();
            let mut queue = VecDeque::new();
            queue.push_back(seed_fid);

            while let Some(fid) = queue.pop_front() {
                if let Some(&verts_2d) = face_map.get(&fid) {
                    comp.push((fid, verts_2d));
                }
                if let Some(f_edges) = new_mesh.face_edges(fid) {
                    for eid in f_edges {
                        if !new_joined_edges.contains(&eid) {
                            continue;
                        }
                        if let Some(nb) = new_mesh.edges()[eid].other_face(fid)
                            && face_map.contains_key(&nb)
                            && visited.insert(nb)
                        {
                            queue.push_back(nb);
                        }
                    }
                }
            }
            components.push(comp);
        }

        if components.len() <= 1 {
            if let Some(comp) = components.into_iter().next() {
                let next_id = saved_islands.len();
                saved_islands.push((next_id, orig_island.transform, comp));
            }
        } else {
            split_island_count += 1;
            for comp in components {
                let mut centroid_sheet = Vec2::ZERO;
                let mut pt_count = 0.0_f64;
                for &(_, pts) in &comp {
                    for p in pts {
                        centroid_sheet += orig_island.transform.apply(p);
                        pt_count += 1.0;
                    }
                }
                let side = if pt_count > 0.0 {
                    let c = centroid_sheet * (1.0 / pt_count);
                    if (c - start_mm).dot(normal) >= 0.0 {
                        1.0
                    } else {
                        -1.0
                    }
                } else {
                    1.0
                };
                let mut tr = orig_island.transform;
                tr.translation += normal * (side * SPLIT_SEPARATION_HALF_MM);
                let next_id = saved_islands.len();
                saved_islands.push((next_id, tr, comp));
            }
        }
    }

    let new_pattern = rebuild_pattern_from_saved_islands(
        &new_mesh,
        config,
        &new_flap_overrides,
        new_joined_edges,
        saved_islands,
    );

    Ok(Some(KnifeCutResult {
        mesh: new_mesh,
        pattern: new_pattern,
        forced_cuts: new_forced_cuts,
        preferred_joins: new_preferred_joins,
        flap_overrides: new_flap_overrides,
        split_island_count,
        cut_face_count: hit_face_dists.len(),
    }))
}

/// Maximum number of automatic bisection cuts performed in one `auto_split_oversized_islands_for_page` call.
const MAX_AUTO_SPLIT_CUTS: usize = 32;

/// Automatically splits oversized islands (those that cannot fit inside the printable area of a single
/// page even when rotated 90°) by bisecting along their longest axis with [`apply_knife_cut_2d`].
///
/// If `only_island_id` is `Some(id)`, only that island (and any oversized halves produced from it) is split.
/// Returns `Ok(Some((res, total_cuts)))` if at least one cut was performed, or `Ok(None)` if everything already fits.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn auto_split_oversized_islands_for_page(
    mesh: &Mesh,
    pattern: &UnfoldedPattern,
    config: &UnfoldConfig,
    forced_cuts: &BTreeSet<usize>,
    preferred_joins: &BTreeSet<usize>,
    flap_overrides: &BTreeMap<usize, FlapPlacement>,
    only_island_id: Option<usize>,
) -> Result<Option<(KnifeCutResult, usize)>, CoreError> {
    let printable_w = (config.page_width_mm - 2.0 * config.page_margin_mm).max(10.0);
    let printable_h = (config.page_height_mm - 2.0 * config.page_margin_mm).max(10.0);

    let fits_page = |w: f64, h: f64| -> bool {
        (w <= printable_w + 0.5 && h <= printable_h + 0.5)
            || (h <= printable_w + 0.5 && w <= printable_h + 0.5)
    };

    let mut cur_mesh = mesh.clone();
    let mut cur_pat = pattern.clone();
    let mut cur_forced = forced_cuts.clone();
    let mut cur_pref = preferred_joins.clone();
    let mut cur_flaps = flap_overrides.clone();

    let mut total_cuts = 0usize;
    let mut total_splits = 0usize;
    let mut total_cut_faces = 0usize;
    // Track original face IDs when restricting to a single island so newly split halves keep being processed.
    let mut tracked_bbox_filter: Option<BBox2Filter> = only_island_id.and_then(|tid| {
        pattern
            .islands
            .iter()
            .find(|i| i.id == tid)
            .map(|i| {
                let bb = i.sheet_bbox();
                BBox2Filter {
                    min_x: bb.min.x - 40.0,
                    max_x: bb.max.x + 40.0,
                    min_y: bb.min.y - 40.0,
                    max_y: bb.max.y + 40.0,
                }
            })
    });
    let mut skip_islands: BTreeSet<usize> = BTreeSet::new();

    for _ in 0..MAX_AUTO_SPLIT_CUTS {
        let candidate = cur_pat.islands.iter().find(|island| {
            if skip_islands.contains(&island.id) {
                return false;
            }
            if let Some(filter) = tracked_bbox_filter {
                let c = island.sheet_bbox().center();
                if c.x < filter.min_x
                    || c.x > filter.max_x
                    || c.y < filter.min_y
                    || c.y > filter.max_y
                {
                    return false;
                }
            }
            let bb = island.sheet_bbox();
            bb.is_valid() && !fits_page(bb.width(), bb.height())
        });

        let Some(island) = candidate else {
            break;
        };
        let target_id = island.id;
        let bb = island.sheet_bbox();
        let center = bb.center();
        let pad = 2.0;
        let (start_mm, end_mm) = if bb.width() >= bb.height() {
            (
                Vec2::new(center.x, bb.min.y - pad),
                Vec2::new(center.x, bb.max.y + pad),
            )
        } else {
            (
                Vec2::new(bb.min.x - pad, center.y),
                Vec2::new(bb.max.x + pad, center.y),
            )
        };

        let Some(step) = apply_knife_cut_2d(
            &cur_mesh,
            &cur_pat,
            config,
            &cur_forced,
            &cur_pref,
            &cur_flaps,
            start_mm,
            end_mm,
            Some(target_id),
        )?
        else {
            skip_islands.insert(target_id);
            continue;
        };

        if step.split_island_count == 0 {
            skip_islands.insert(target_id);
            continue;
        }

        if let Some(filter) = tracked_bbox_filter.as_mut() {
            filter.min_x -= SPLIT_SEPARATION_HALF_MM * 2.0;
            filter.max_x += SPLIT_SEPARATION_HALF_MM * 2.0;
            filter.min_y -= SPLIT_SEPARATION_HALF_MM * 2.0;
            filter.max_y += SPLIT_SEPARATION_HALF_MM * 2.0;
        }

        total_cuts += 1;
        total_splits += step.split_island_count;
        total_cut_faces += step.cut_face_count;
        cur_mesh = step.mesh;
        cur_pat = step.pattern;
        cur_forced = step.forced_cuts;
        cur_pref = step.preferred_joins;
        cur_flaps = step.flap_overrides;
    }

    if total_cuts == 0 {
        return Ok(None);
    }

    Ok(Some((
        KnifeCutResult {
            mesh: cur_mesh,
            pattern: cur_pat,
            forced_cuts: cur_forced,
            preferred_joins: cur_pref,
            flap_overrides: cur_flaps,
            split_island_count: total_splits,
            cut_face_count: total_cut_faces,
        },
        total_cuts,
    )))
}

#[derive(Debug, Clone, Copy)]
struct BBox2Filter {
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
}
