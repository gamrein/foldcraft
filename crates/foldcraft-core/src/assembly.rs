//! Automatic assembly-order planner shared by the printable PDF guide
//! and future interactive 3D step-by-step animation.

use std::collections::{BTreeSet, HashMap};

use foldcraft_math::Vec3;

use crate::{Mesh, PatternEdgeKind, UnfoldConfig, UnfoldedIsland, UnfoldedPattern};

/// A single step in the generated papercraft assembly sequence.
#[derive(Debug, Clone, PartialEq)]
pub struct AssemblyStep {
    /// 1-based step number shown to the builder (`1..=steps.len()`).
    pub step_number: usize,
    /// Index into `pattern.islands`.
    pub island_idx: usize,
    /// Stable `UnfoldedIsland::id`.
    pub island_id: usize,
    /// Short part label (`T1`, `T2`, ...).
    pub part_label: String,
    /// 1-based print sheet page where this part is located.
    pub sheet_page: usize,
    /// Sorted unique `pair_id` numbers connecting this part to already-assembled parts.
    pub active_pair_ids: Vec<usize>,
    /// Total length (mm) of cut seams shared with already-assembled parts.
    pub shared_seam_length_mm: f64,
    /// Number of glue flaps on this island.
    pub flap_count: usize,
    /// Number of mountain fold lines on this island.
    pub mountain_fold_count: usize,
    /// Number of valley fold lines on this island.
    pub valley_fold_count: usize,
    /// True when this step seals the last opening of a multi-part model.
    pub is_closing_part: bool,
    /// Unit vector in 3D pointing away from the assembled model toward where the part slides in.
    pub attach_direction_3d: Vec3,
    /// 3D centroid of this island in scaled millimeters.
    pub centroid_3d: Vec3,
    /// 3D surface area of this island in scaled mm².
    pub area_3d: f64,
}

/// Complete ordered build plan for an unfolded `Document`.
#[derive(Debug, Clone, PartialEq)]
pub struct AssemblyPlan {
    pub steps: Vec<AssemblyStep>,
    pub total_faces: usize,
    pub total_flaps: usize,
    pub total_pages: usize,
    pub model_size_mm: Vec3,
    pub difficulty_label: &'static str,
    pub estimated_minutes: usize,
}

#[derive(Clone)]
struct SeamLink {
    other: usize,
    len_mm: f64,
    pair_ids: Vec<usize>,
    mid_3d: Vec3,
}

/// Computes an intuitive build sequence for `pattern` starting from a sturdy base part,
/// always favoring strongly connected neighbors and deferring small closing lids until last.
#[allow(clippy::too_many_lines)]
#[must_use]
pub fn build_assembly_plan(
    mesh: &Mesh,
    pattern: &UnfoldedPattern,
    config: &UnfoldConfig,
) -> AssemblyPlan {
    let n = pattern.islands.len();
    let scale = config.scale.max(1e-6);
    let page_w = config.page_width_mm.max(40.0);
    let verts = mesh.vertices();
    let faces = mesh.faces();
    let edges = mesh.edges();

    let mut model_min = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut model_max = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for &v in verts {
        let s = v * scale;
        model_min = model_min.min(s);
        model_max = model_max.max(s);
    }
    let model_size_mm = if verts.is_empty() {
        Vec3::ZERO
    } else {
        model_max - model_min
    };
    let model_center = if verts.is_empty() {
        Vec3::ZERO
    } else {
        (model_min + model_max) * 0.5
    };

    let mut island_centroid = vec![Vec3::ZERO; n];
    let mut island_area = vec![0.0_f64; n];
    let mut total_faces = 0usize;
    let mut total_flaps = 0usize;
    let mut max_page = 1usize;

    for (idx, island) in pattern.islands.iter().enumerate() {
        total_faces += island.faces.len();
        total_flaps += island.flaps.len();
        let mut area_sum = 0.0;
        let mut w_sum = Vec3::ZERO;
        for f in &island.faces {
            if let Some(&[i0, i1, i2]) = faces.get(f.face_id) {
                let p0 = verts[i0] * scale;
                let p1 = verts[i1] * scale;
                let p2 = verts[i2] * scale;
                let tri_area = (p1 - p0).cross(p2 - p0).length() * 0.5;
                let c = (p0 + p1 + p2) * (1.0 / 3.0);
                area_sum += tri_area;
                w_sum += c * tri_area;
            }
        }
        island_area[idx] = area_sum;
        island_centroid[idx] = if area_sum > 1e-9 {
            w_sum * (1.0 / area_sum)
        } else {
            model_center
        };
        let p = island_sheet_page(island, page_w);
        max_page = max_page.max(p);
    }

    // Build island-to-island gluing links from shared cut edges.
    let mut occs: HashMap<usize, Vec<(usize, Option<usize>, f64)>> = HashMap::new();
    for (idx, island) in pattern.islands.iter().enumerate() {
        for e in &island.edges {
            if e.kind == PatternEdgeKind::Cut {
                let len = e.p0.distance(e.p1);
                occs.entry(e.mesh_edge_id)
                    .or_default()
                    .push((idx, e.pair_id, len));
            }
        }
    }

    let mut links: Vec<Vec<SeamLink>> = vec![Vec::new(); n];
    for (&eid, pair) in &occs {
        if pair.len() != 2 || pair[0].0 == pair[1].0 {
            continue;
        }
        let (a, pid_a, len_a) = pair[0];
        let (b, pid_b, len_b) = pair[1];
        let len_mm = f64::midpoint(len_a, len_b);
        let mid_3d = edges.get(eid).map_or(model_center, |me| {
            (verts[me.v0] + verts[me.v1]) * (0.5 * scale)
        });
        let pid = pid_a.or(pid_b);
        add_or_merge_link(&mut links[a], b, len_mm, pid, mid_3d);
        add_or_merge_link(&mut links[b], a, len_mm, pid, mid_3d);
    }

    let mut placed = vec![false; n];
    let mut order: Vec<usize> = Vec::with_capacity(n);

    if n > 0 {
        let model_h = model_size_mm.y.max(1.0);
        let seed = (0..n)
            .max_by(|&a, &b| {
                let base_bonus_a = 1.0 + 0.15 * ((model_max.y - island_centroid[a].y) / model_h);
                let base_bonus_b = 1.0 + 0.15 * ((model_max.y - island_centroid[b].y) / model_h);
                let sa = island_area[a] * base_bonus_a;
                let sb = island_area[b] * base_bonus_b;
                sa.total_cmp(&sb).then_with(|| b.cmp(&a))
            })
            .unwrap_or(0);
        placed[seed] = true;
        order.push(seed);
    }

    let avg_area = if n > 0 {
        island_area.iter().sum::<f64>() / (n as f64)
    } else {
        1.0
    };

    while order.len() < n {
        let remaining = n - order.len();
        let mut best: Option<(f64, usize)> = None;

        for cand in 0..n {
            if placed[cand] {
                continue;
            }
            let mut seam_len = 0.0;
            let mut touched_count = 0usize;
            for link in &links[cand] {
                if placed[link.other] {
                    seam_len += link.len_mm;
                    touched_count += 1;
                }
            }
            if touched_count == 0 {
                continue;
            }
            // Defer small closing caps that seal 3+ already-placed parts until the final step.
            let is_early_lid =
                remaining >= 2 && touched_count >= 3 && island_area[cand] <= avg_area * 0.85;
            let lid_factor = if is_early_lid { 0.35 } else { 1.0 };
            let score = (seam_len * (1.0 + 0.25 * (touched_count.saturating_sub(1) as f64)))
                * lid_factor;
            if best.is_none_or(|(bs, bi)| {
                score > bs + 1e-6 || ((score - bs).abs() <= 1e-6 && cand < bi)
            }) {
                best = Some((score, cand));
            }
        }

        let next = best.map(|(_, idx)| idx).or_else(|| {
            (0..n)
                .filter(|&i| !placed[i])
                .max_by(|&a, &b| island_area[a].total_cmp(&island_area[b]).then_with(|| b.cmp(&a)))
        });
        let Some(chosen) = next else {
            break;
        };
        placed[chosen] = true;
        order.push(chosen);
    }

    // Build detailed step descriptors.
    let mut assembled = vec![false; n];
    let mut steps = Vec::with_capacity(order.len());
    for (pos, &island_idx) in order.iter().enumerate() {
        let island = &pattern.islands[island_idx];
        let mut active_pids = BTreeSet::new();
        let mut shared_seam_length_mm = 0.0;
        let mut seam_mid_sum = Vec3::ZERO;
        let mut seam_w_sum = 0.0;
        let mut neighbor_count = 0usize;

        for link in &links[island_idx] {
            if assembled[link.other] {
                shared_seam_length_mm += link.len_mm;
                neighbor_count += 1;
                seam_mid_sum += link.mid_3d * link.len_mm;
                seam_w_sum += link.len_mm;
                for &pid in &link.pair_ids {
                    active_pids.insert(pid);
                }
            }
        }

        let anchor_3d = if seam_w_sum > 1e-6 {
            seam_mid_sum * (1.0 / seam_w_sum)
        } else {
            model_center
        };
        let attach_direction_3d = (island_centroid[island_idx] - anchor_3d)
            .normalized()
            .or_else(|| (island_centroid[island_idx] - model_center).normalized())
            .unwrap_or(Vec3::new(0.0, 1.0, 0.0));

        let mut mountain_fold_count = 0usize;
        let mut valley_fold_count = 0usize;
        for e in &island.edges {
            match e.kind {
                PatternEdgeKind::Mountain => mountain_fold_count += 1,
                PatternEdgeKind::Valley => valley_fold_count += 1,
                PatternEdgeKind::Cut | PatternEdgeKind::Flat => {}
            }
        }

        let is_closing_part = pos > 0 && pos + 1 == order.len() && neighbor_count >= 2;
        steps.push(AssemblyStep {
            step_number: pos + 1,
            island_idx,
            island_id: island.id,
            part_label: format!("T{}", pos + 1),
            sheet_page: island_sheet_page(island, page_w),
            active_pair_ids: active_pids.into_iter().collect(),
            shared_seam_length_mm,
            flap_count: island.flaps.len(),
            mountain_fold_count,
            valley_fold_count,
            is_closing_part,
            attach_direction_3d,
            centroid_3d: island_centroid[island_idx],
            area_3d: island_area[island_idx],
        });
        assembled[island_idx] = true;
    }

    let estimated_raw = (total_flaps as f64 * 0.65 + n as f64 * 1.2).ceil() as usize;
    let estimated_minutes = estimated_raw.max(5).div_ceil(5) * 5;
    let difficulty_label = if n <= 4 && total_flaps <= 20 {
        "Einfach"
    } else if n <= 16 && total_flaps <= 90 {
        "Mittel"
    } else {
        "Anspruchsvoll"
    };

    AssemblyPlan {
        steps,
        total_faces,
        total_flaps,
        total_pages: max_page,
        model_size_mm,
        difficulty_label,
        estimated_minutes,
    }
}

fn island_sheet_page(island: &UnfoldedIsland, page_w: f64) -> usize {
    let bb = island.sheet_bbox();
    if !bb.is_valid() {
        return 1;
    }
    let cx = bb.center().x.max(0.0);
    (cx / page_w).floor() as usize + 1
}

fn add_or_merge_link(
    list: &mut Vec<SeamLink>,
    other: usize,
    len_mm: f64,
    pair_id: Option<usize>,
    mid_3d: Vec3,
) {
    if let Some(existing) = list.iter_mut().find(|l| l.other == other) {
        let total = existing.len_mm + len_mm;
        if total > 1e-9 {
            existing.mid_3d = (existing.mid_3d * existing.len_mm + mid_3d * len_mm) * (1.0 / total);
        }
        existing.len_mm = total;
        if let Some(pid) = pair_id
            && !existing.pair_ids.contains(&pid)
        {
            existing.pair_ids.push(pid);
        }
    } else {
        let pair_ids = pair_id.into_iter().collect();
        list.push(SeamLink {
            other,
            len_mm,
            pair_ids,
            mid_3d,
        });
    }
}
