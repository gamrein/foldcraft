//! Automatic and manually-overridable glue flap (Klebelaschen) generation
//! with one-sided strip rules, SAT collision checking, seam-chain helpers,
//! and sequential contour cut-edge pair numbering.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use foldcraft_math::{Vec2, triangles_strictly_overlap};

use crate::{Mesh, PatternEdgeKind, UnfoldedIsland};

/// Visual shape style for generated glue flaps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FlapStyle {
    /// Classic symmetric trapezoid (Pepakura standard).
    #[default]
    Trapezoid,
    /// Shallower bevel with wider glue area.
    Wide,
    /// Disable glue flaps globally.
    None,
}

impl FlapStyle {
    pub const ALL: [Self; 3] = [Self::Trapezoid, Self::Wide, Self::None];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Trapezoid => "Trapez (Standard)",
            Self::Wide => "Breit (steile Kanten)",
            Self::None => "Keine Laschen",
        }
    }
}

/// Strategy controlling which side of each cut seam automatically receives glue flaps.
#[must_use]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FlapSideRule {
    /// Default collision-free placement (`SideA`, falling back to `SideB`).
    #[default]
    Auto,
    /// Place flaps consistently along the TOP edge (`-Y`) of horizontal strips (+ right closing tab).
    OneSideTop,
    /// Place flaps consistently along the BOTTOM edge (`+Y`) of horizontal strips (+ right closing tab).
    OneSideBottom,
    /// Keep all flaps along any contiguous seam chain consistently on the same island (lower island ID).
    OneSidePerSeam,
}

impl FlapSideRule {
    pub const ALL: [Self; 4] = [
        Self::Auto,
        Self::OneSideTop,
        Self::OneSideBottom,
        Self::OneSidePerSeam,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Standard (Auto)",
            Self::OneSideTop => "Einseitig (Oben)",
            Self::OneSideBottom => "Einseitig (Unten)",
            Self::OneSidePerSeam => "Einseitig pro Naht",
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::OneSideTop => "top",
            Self::OneSideBottom => "bottom",
            Self::OneSidePerSeam => "per-seam",
        }
    }

    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "auto" | "default" | "standard" => Some(Self::Auto),
            "top" | "oben" | "one-side-top" => Some(Self::OneSideTop),
            "bottom" | "unten" | "one-side-bottom" => Some(Self::OneSideBottom),
            "per-seam" | "per_seam" | "seam" | "naht" => Some(Self::OneSidePerSeam),
            _ => None,
        }
    }
}

/// Batch one-click glue-flap action targeting all paired cut seams of a single island.
#[must_use]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IslandFlapAction {
    /// Put flaps on ALL paired cut edges of this island.
    AllOn,
    /// Remove flaps from ALL cut edges of this island (move them to partner islands).
    AllOff,
    /// Invert every paired cut edge on this island (on -> off, off -> on).
    FlipAll,
    /// Place flaps only on TOP-facing cut edges (`outward.y < -0.25`) of this island; partner gets the rest.
    OnlyTop,
    /// Place flaps only on BOTTOM-facing cut edges (`outward.y > 0.25`) of this island; partner gets the rest.
    OnlyBottom,
    /// Place flaps only on LEFT-facing cut edges (`outward.x < -0.25`) of this island; partner gets the rest.
    OnlyLeft,
    /// Place flaps only on RIGHT-facing cut edges (`outward.x > 0.25`) of this island; partner gets the rest.
    OnlyRight,
}

impl IslandFlapAction {
    pub const fn label(self) -> &'static str {
        match self {
            Self::AllOn => "Alle Laschen an",
            Self::AllOff => "Alle Laschen aus",
            Self::FlipAll => "Laschen umkehren",
            Self::OnlyTop => "Nur Oben",
            Self::OnlyBottom => "Nur Unten",
            Self::OnlyLeft => "Nur Links",
            Self::OnlyRight => "Nur Rechts",
        }
    }
}

/// Batch action applied atomically to a multi-selected set of cut edges (`mesh_edge_id`s).
#[must_use]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MultiFlapAction {
    /// Switch each selected seam's flap to the opposite island (Side A <-> Side B; Off -> Side A).
    SwapSide,
    /// Cycle each selected seam (`Auto -> SideB -> None -> SideA`).
    Cycle,
    /// Turn flaps off (`FlapPlacement::None`) for all selected seams.
    TurnOff,
    /// Reset selected seams back to automatic placement (`FlapPlacement::Auto`).
    ResetAuto,
}

impl MultiFlapAction {
    pub const fn label(self) -> &'static str {
        match self {
            Self::SwapSide => "Seite wechseln",
            Self::Cycle => "Zyklus (A/B/Aus)",
            Self::TurnOff => "Ausblenden",
            Self::ResetAuto => "Auto",
        }
    }
}

/// Configuration for automatic glue flap generation.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlapConfig {
    pub enabled: bool,
    pub style: FlapStyle,
    /// Desired (or maximum, when `dynamic_height` is true) flap height in millimeters.
    pub width_mm: f64,
    /// Bevel angle at the flap corners in degrees (typically 35°–60°).
    pub angle_deg: f64,
    /// Minimum edge length (mm) required to attach a glue flap.
    pub min_edge_length_mm: f64,
    /// When true, tint glue flaps using the neighboring face's material/texture color.
    pub color_flaps: bool,
    /// Rule deciding which side of each cut seam receives the glue flap.
    pub side_rule: FlapSideRule,
    /// When true, dynamically scales each flap's height to its edge length, parent face depth,
    /// and gluing partner face depth (capped by `width_mm`).
    pub dynamic_height: bool,
    /// When true, automatically adds 90° assembly glue flaps on perpendicular contact seams
    /// between separate planar CAD plate components (e.g. box side walls meeting front/back/deck).
    pub auto_contact_flaps: bool,
    /// When true, avoids folding thick cardboard glue flaps: moves flaps onto any adjacent paper
    /// partner and marks cardboard-to-cardboard joints as butt-joint stop lines.
    pub avoid_cardboard_flaps: bool,
}

impl Default for FlapConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            style: FlapStyle::Trapezoid,
            width_mm: 6.0,
            angle_deg: 45.0,
            min_edge_length_mm: 1.8,
            color_flaps: false,
            side_rule: FlapSideRule::Auto,
            dynamic_height: true,
            auto_contact_flaps: true,
            avoid_cardboard_flaps: true,
        }
    }
}

/// Per-edge user override choosing which half of a cut seam carries the glue flap.
#[must_use]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FlapPlacement {
    /// Engine automatically chooses the collision-free side (one flap per cut pair).
    #[default]
    Auto,
    /// Place flap on the first occurrence (Side A) of this cut seam.
    SideA,
    /// Place flap on the second occurrence (Side B) of this cut seam.
    SideB,
    /// Place no flap on either side of this cut seam.
    None,
}

impl FlapPlacement {
    /// Cycles placement interactively when the user clicks a cut seam in `EditFlaps` mode.
    pub const fn next_cycle(self) -> Self {
        match self {
            Self::Auto => Self::SideB,
            Self::SideB => Self::None,
            Self::None => Self::SideA,
            Self::SideA => Self::Auto,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::SideA => "Seite A",
            Self::SideB => "Seite B",
            Self::None => "Aus",
        }
    }
}

/// A generated 2D glue flap attached to an exterior cut edge of an island (island-local mm).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlueFlap {
    pub mesh_edge_id: usize,
    /// Index of the owning `IslandEdge` inside `island.edges`.
    pub edge_index: usize,
    /// Four corners in order: `[base_p0, tip_q0, tip_q1, base_p1]`.
    pub polygon: [Vec2; 4],
    /// Fold style along the hinge `[base_p0, base_p1]` (Mountain, Valley, or Flat).
    pub hinge_kind: PatternEdgeKind,
    /// Optional representative RGB color sampled from the adjacent material/texture.
    pub color_hint: Option<[u8; 3]>,
}

impl GlueFlap {
    /// Splits the convex trapezoid quad into 2 triangles for exact SAT collision & rendering.
    pub fn triangles(&self) -> [[Vec2; 3]; 2] {
        let [p0, q0, q1, p1] = self.polygon;
        [[p0, q0, q1], [p0, q1, p1]]
    }
}

/// Returns the outward unit normal of an island's cut edge in **2D sheet space** (accounting for island rotation).
pub fn edge_sheet_outward_normal(island: &UnfoldedIsland, edge_idx: usize) -> Option<Vec2> {
    let edge = island.edges.get(edge_idx)?;
    let edge_vec = edge.p1 - edge.p0;
    let len = edge_vec.length();
    if len <= 1e-9 {
        return None;
    }
    let dir = edge_vec * (1.0 / len);
    let local_outward = Vec2::new(dir.y, -dir.x);
    Some(local_outward.rotate(island.transform.rotation_rad))
}

/// Collects `(island_idx, edge_idx)` pairs for every cut edge across all islands.
pub(crate) fn collect_cut_occurrences(
    islands: &[UnfoldedIsland],
) -> BTreeMap<usize, Vec<(usize, usize)>> {
    let mut cut_occurrences: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
    for (island_idx, island) in islands.iter().enumerate() {
        if island.is_rolled_tube {
            continue;
        }
        for (edge_idx, edge) in island.edges.iter().enumerate() {
            if edge.kind == PatternEdgeKind::Cut {
                cut_occurrences
                    .entry(edge.mesh_edge_id)
                    .or_default()
                    .push((island_idx, edge_idx));
            }
        }
    }
    cut_occurrences
}

/// Finds the maximal contiguous seam chain of paired cut edges containing `start_mesh_edge_id`.
///
/// Two paired cut edges belong to the same seam chain when they connect the same pair of
/// islands and share an endpoint vertex along at least one of those islands' 2D cut boundaries.
pub fn find_seam_chain(islands: &[UnfoldedIsland], start_mesh_edge_id: usize) -> Vec<usize> {
    let cut_occurrences = collect_cut_occurrences(islands);
    let Some(start_occs) = cut_occurrences.get(&start_mesh_edge_id) else {
        return Vec::new();
    };
    if start_occs.len() != 2 {
        return vec![start_mesh_edge_id];
    }

    let target_pair = unordered_pair(start_occs[0].0, start_occs[1].0);
    let mut same_pair_edges: Vec<usize> = Vec::new();
    for (&eid, occs) in &cut_occurrences {
        if occs.len() == 2 && unordered_pair(occs[0].0, occs[1].0) == target_pair {
            same_pair_edges.push(eid);
        }
    }

    let mut visited: BTreeSet<usize> = BTreeSet::new();
    let mut queue: VecDeque<usize> = VecDeque::new();
    visited.insert(start_mesh_edge_id);
    queue.push_back(start_mesh_edge_id);

    while let Some(curr_eid) = queue.pop_front() {
        let Some(curr_occs) = cut_occurrences.get(&curr_eid) else {
            continue;
        };
        for &cand_eid in &same_pair_edges {
            if visited.contains(&cand_eid) {
                continue;
            }
            let Some(cand_occs) = cut_occurrences.get(&cand_eid) else {
                continue;
            };
            if occurrences_share_endpoint(islands, curr_occs, cand_occs) {
                visited.insert(cand_eid);
                queue.push_back(cand_eid);
            }
        }
    }

    visited.into_iter().collect()
}

fn unordered_pair(a: usize, b: usize) -> (usize, usize) {
    if a <= b { (a, b) } else { (b, a) }
}

fn occurrences_share_endpoint(
    islands: &[UnfoldedIsland],
    occs_a: &[(usize, usize)],
    occs_b: &[(usize, usize)],
) -> bool {
    const EPS_SQ: f64 = 1e-2; // 0.1 mm tolerance in local island mm
    for &(ia, ea) in occs_a {
        let edge_a = islands[ia].edges[ea];
        for &(ib, eb) in occs_b {
            if ia != ib {
                continue;
            }
            let edge_b = islands[ib].edges[eb];
            if (edge_a.p0 - edge_b.p0).length_sq() <= EPS_SQ
                || (edge_a.p0 - edge_b.p1).length_sq() <= EPS_SQ
                || (edge_a.p1 - edge_b.p0).length_sq() <= EPS_SQ
                || (edge_a.p1 - edge_b.p1).length_sq() <= EPS_SQ
            {
                return true;
            }
        }
    }
    false
}

/// Assigns compact sequential pair IDs (`1, 2, 3, ...`) walking each island's 2D cut contour
/// in physical order, then generates collision-checked glue flaps respecting `config.side_rule`
/// and manual per-edge `overrides` (assuming `scale = 1.0`).
pub fn generate_flaps_and_pair_ids(
    mesh: &Mesh,
    islands: &mut [UnfoldedIsland],
    config: &FlapConfig,
    overrides: &BTreeMap<usize, FlapPlacement>,
    flat_threshold_rad: f64,
    overlap_eps_mm: f64,
) {
    generate_flaps_and_pair_ids_with_scale(
        mesh,
        islands,
        config,
        overrides,
        flat_threshold_rad,
        overlap_eps_mm,
        1.0,
    );
}

/// Full scale-aware glue-flap generator supporting:
/// - Paired 2-sided 3D seams
/// - Automatic 90° structural contact flaps between separate touching planar CAD plates
/// - Manual 1-click free flaps (`FlapPlacement::SideA`/`SideB`) on any unpaired outer edge
/// - Full-length wide roll-overlap tabs on `RolledTube` islands
#[allow(clippy::too_many_lines)]
pub fn generate_flaps_and_pair_ids_with_scale(
    mesh: &Mesh,
    islands: &mut [UnfoldedIsland],
    config: &FlapConfig,
    overrides: &BTreeMap<usize, FlapPlacement>,
    flat_threshold_rad: f64,
    overlap_eps_mm: f64,
    scale: f64,
) {
    for island in islands.iter_mut() {
        island.flaps.clear();
        for edge in &mut island.edges {
            edge.pair_id = None;
            edge.has_flap = false;
            edge.is_cardboard_stop = false;
        }
        let hole_edges = crate::detect_inner_hole_cut_edges(island);
        for edge_idx in hole_edges {
            if let Some(edge) = island.edges.get_mut(edge_idx) {
                edge.is_cutout = true;
            }
        }
    }

    let cut_occurrences = collect_cut_occurrences(islands);
    let paired_order = assign_sequential_pair_ids(mesh, islands, &cut_occurrences);

    if !config.enabled || config.style == FlapStyle::None || config.width_mm <= 0.1 {
        return;
    }

    // Precompute consistent preferred side (true => SideA, false => SideB) per seam chain
    // when a one-sided flap rule is active so neighboring cut edges never zig-zag.
    let chain_prefer_side_a = compute_chain_side_preferences(
        islands,
        &cut_occurrences,
        &paired_order,
        config.side_rule,
    );

    // Precompute face AABBs, edge altitudes, and face-ID sets once per island so flap collision
    // checking and dynamic sizing run in O(1) amortized time even on 500+ island meshes.
    let mut caches: Vec<IslandFlapCache> = islands
        .iter()
        .map(IslandFlapCache::build)
        .collect();

    for &mesh_edge_id in &paired_order {
        let Some(occs) = cut_occurrences.get(&mesh_edge_id) else {
            continue;
        };
        if occs.len() != 2 {
            continue;
        }
        let placement = overrides
            .get(&mesh_edge_id)
            .copied()
            .unwrap_or(FlapPlacement::Auto);
        let has_cutout_side = islands[occs[0].0].edges[occs[0].1].is_cutout
            || islands[occs[1].0].edges[occs[1].1].is_cutout;
        if placement == FlapPlacement::Auto && has_cutout_side {
            continue;
        }
        let a_card = islands[occs[0].0].backing.is_cardboard();
        let b_card = islands[occs[1].0].backing.is_cardboard();
        if placement == FlapPlacement::Auto && config.avoid_cardboard_flaps && a_card && b_card {
            islands[occs[0].0].edges[occs[0].1].is_cardboard_stop = true;
            islands[occs[1].0].edges[occs[1].1].is_cardboard_stop = true;
            continue;
        }
        let mesh_edge = &mesh.edges()[mesh_edge_id];
        let hinge_kind = match crate::mesh::classify_fold(
            mesh_edge.dihedral_angle_rad,
            flat_threshold_rad,
        ) {
            crate::FoldKind::Mountain => PatternEdgeKind::Mountain,
            crate::FoldKind::Valley => PatternEdgeKind::Valley,
            crate::FoldKind::Flat => PatternEdgeKind::Flat,
            crate::FoldKind::Boundary => PatternEdgeKind::Cut,
        };
        let prefer_side_a = chain_prefer_side_a
            .get(&mesh_edge_id)
            .copied()
            .unwrap_or(true);

        if let Some((island_idx, edge_idx, flap)) = choose_flap_for_pair(
            mesh,
            islands,
            &caches,
            occs[0],
            occs[1],
            mesh_edge_id,
            hinge_kind,
            placement,
            prefer_side_a,
            config,
            overlap_eps_mm,
        ) {
            islands[island_idx].edges[edge_idx].has_flap = true;
            caches[island_idx].flap_aabbs.push(poly_aabb(&flap.polygon));
            islands[island_idx].flaps.push(flap);
        }
    }

    // Unpaired outer cut edges: automatic 90° CAD wall-to-wall contact flaps + manual 1-click free flaps.
    let paired_set: BTreeSet<usize> = paired_order.iter().copied().collect();
    let contact = if config.auto_contact_flaps {
        crate::detect_inter_component_contact_edges_with_backing(
            mesh,
            islands,
            scale,
            config.min_edge_length_mm,
            config.avoid_cardboard_flaps,
        )
    } else {
        crate::ContactEdgeSets::default()
    };
    let contact_edges = contact.flap_edges;
    let stop_edges = contact.stop_edges;

    for island_idx in 0..islands.len() {
        if islands[island_idx].is_rolled_tube {
            continue;
        }
        let mut seen_free_eids = BTreeSet::new();
        let edge_count = islands[island_idx].edges.len();
        for edge_idx in 0..edge_count {
            let edge = islands[island_idx].edges[edge_idx];
            if edge.kind != PatternEdgeKind::Cut
                || edge.is_cutout
                || edge.has_flap
                || paired_set.contains(&edge.mesh_edge_id)
            {
                continue;
            }
            // Avoid duplicating a free flap on both mirrored halves of a DoubleFoldPlate.
            if !seen_free_eids.insert(edge.mesh_edge_id) {
                continue;
            }
            let placement = overrides
                .get(&edge.mesh_edge_id)
                .copied()
                .unwrap_or(FlapPlacement::Auto);
            if placement == FlapPlacement::Auto && stop_edges.contains(&(island_idx, edge_idx)) {
                islands[island_idx].edges[edge_idx].is_cardboard_stop = true;
                continue;
            }
            let want_flap = match placement {
                FlapPlacement::SideA | FlapPlacement::SideB => true,
                FlapPlacement::None => false,
                FlapPlacement::Auto => contact_edges.contains(&(island_idx, edge_idx)),
            };
            if !want_flap {
                continue;
            }
            if let Some(flap) = try_build_flap_for_side(
                mesh,
                &islands[island_idx],
                &caches[island_idx],
                edge_idx,
                edge.mesh_edge_id,
                PatternEdgeKind::Mountain,
                config,
                overlap_eps_mm,
                true,
                None,
            ) {
                islands[island_idx].edges[edge_idx].has_flap = true;
                caches[island_idx].flap_aabbs.push(poly_aabb(&flap.polygon));
                islands[island_idx].flaps.push(flap);
            }
        }
    }

    for island in islands.iter_mut() {
        if island.is_rolled_tube {
            crate::attach_rolled_tube_overlap_flap(island, config);
        }
    }
}

/// Assigns `pair_id = 1, 2, 3, ...` by walking each island's cut boundary continuously so
/// adjacent glue seams along a strip carry sequential numbers (`1, 2, 3, 4...`).
fn assign_sequential_pair_ids(
    mesh: &Mesh,
    islands: &mut [UnfoldedIsland],
    cut_occurrences: &BTreeMap<usize, Vec<(usize, usize)>>,
) -> Vec<usize> {
    let mut paired_order: Vec<usize> = Vec::new();
    let mut assigned: BTreeSet<usize> = BTreeSet::new();
    let mut next_pair_id = 1usize;

    let present_faces: BTreeSet<usize> = islands
        .iter()
        .flat_map(|isl| isl.faces.iter().map(|f| f.face_id))
        .collect();

    let is_paired = |eid: usize| -> bool {
        let me = &mesh.edges()[eid];
        let Some(fb) = me.face_b else {
            return false;
        };
        cut_occurrences.get(&eid).is_some_and(|occs| {
            occs.len() == 2 && present_faces.contains(&me.face_a) && present_faces.contains(&fb)
        })
    };

    for island_idx in 0..islands.len() {
        let mut remaining: Vec<usize> = islands[island_idx]
            .edges
            .iter()
            .enumerate()
            .filter(|(_, e)| e.kind == PatternEdgeKind::Cut && is_paired(e.mesh_edge_id))
            .map(|(idx, _)| idx)
            .collect();

        if remaining.is_empty() {
            continue;
        }

        // Start from the top-leftmost paired cut edge on this island.
        let mut ordered_edge_indices: Vec<usize> = Vec::with_capacity(remaining.len());
        let start_pos = remaining
            .iter()
            .enumerate()
            .min_by(|&(_, &a), &(_, &b)| {
                let ea = islands[island_idx].edges[a];
                let eb = islands[island_idx].edges[b];
                let ma = Vec2::new(
                    f64::midpoint(ea.p0.x, ea.p1.x),
                    f64::midpoint(ea.p0.y, ea.p1.y),
                );
                let mb = Vec2::new(
                    f64::midpoint(eb.p0.x, eb.p1.x),
                    f64::midpoint(eb.p0.y, eb.p1.y),
                );
                ma.y.total_cmp(&mb.y).then_with(|| ma.x.total_cmp(&mb.x))
            })
            .map_or(0, |(pos, _)| pos);
        let mut curr_idx = remaining.swap_remove(start_pos);
        ordered_edge_indices.push(curr_idx);

        while !remaining.is_empty() {
            let curr_edge = islands[island_idx].edges[curr_idx];
            // Prefer the next cut edge continuing from curr_edge.p1 (or closest endpoint).
            let best_pos = remaining
                .iter()
                .enumerate()
                .min_by(|&(_, &a), &(_, &b)| {
                    let ea = islands[island_idx].edges[a];
                    let eb = islands[island_idx].edges[b];
                    let da = (ea.p0 - curr_edge.p1)
                        .length_sq()
                        .min((ea.p1 - curr_edge.p1).length_sq())
                        .min((ea.p0 - curr_edge.p0).length_sq() + 1e-1)
                        .min((ea.p1 - curr_edge.p0).length_sq() + 1e-1);
                    let db = (eb.p0 - curr_edge.p1)
                        .length_sq()
                        .min((eb.p1 - curr_edge.p1).length_sq())
                        .min((eb.p0 - curr_edge.p0).length_sq() + 1e-1)
                        .min((eb.p1 - curr_edge.p0).length_sq() + 1e-1);
                    da.total_cmp(&db)
                })
                .map_or(0, |(pos, _)| pos);
            curr_idx = remaining.swap_remove(best_pos);
            ordered_edge_indices.push(curr_idx);
        }

        for edge_idx in ordered_edge_indices {
            let eid = islands[island_idx].edges[edge_idx].mesh_edge_id;
            if assigned.insert(eid) {
                if let Some(occs) = cut_occurrences.get(&eid) {
                    for &(oi, oe) in occs {
                        islands[oi].edges[oe].pair_id = Some(next_pair_id);
                    }
                }
                paired_order.push(eid);
                next_pair_id += 1;
            }
        }
    }

    paired_order
}

/// Computes a consistent `prefer_side_a` decision per paired edge grouped by contiguous seam chains.
#[allow(clippy::too_many_lines)]
fn compute_chain_side_preferences(
    islands: &[UnfoldedIsland],
    cut_occurrences: &BTreeMap<usize, Vec<(usize, usize)>>,
    paired_order: &[usize],
    side_rule: FlapSideRule,
) -> BTreeMap<usize, bool> {
    let mut prefs: BTreeMap<usize, bool> = BTreeMap::new();
    if side_rule == FlapSideRule::Auto {
        return prefs;
    }

    // Group paired cut edges by their unordered island pair ONCE in O(E) instead of rescanning.
    let mut pair_groups: std::collections::HashMap<(usize, usize), Vec<usize>> =
        std::collections::HashMap::new();
    for &eid in paired_order {
        if let Some(occs) = cut_occurrences.get(&eid)
            && occs.len() == 2
        {
            pair_groups
                .entry(unordered_pair(occs[0].0, occs[1].0))
                .or_default()
                .push(eid);
        }
    }

    let mut processed: BTreeSet<usize> = BTreeSet::new();
    for &start_eid in paired_order {
        if processed.contains(&start_eid) {
            continue;
        }
        let Some(start_occs) = cut_occurrences.get(&start_eid) else {
            continue;
        };
        if start_occs.len() != 2 {
            continue;
        }
        let target_pair = unordered_pair(start_occs[0].0, start_occs[1].0);
        let group = pair_groups
            .get(&target_pair)
            .map_or(&[][..], Vec::as_slice);

        let mut chain: Vec<usize> = vec![start_eid];
        let mut queue: VecDeque<usize> = VecDeque::new();
        processed.insert(start_eid);
        queue.push_back(start_eid);

        while let Some(curr_eid) = queue.pop_front() {
            let Some(curr_occs) = cut_occurrences.get(&curr_eid) else {
                continue;
            };
            for &cand_eid in group {
                if processed.contains(&cand_eid) {
                    continue;
                }
                if let Some(cand_occs) = cut_occurrences.get(&cand_eid)
                    && occurrences_share_endpoint(islands, curr_occs, cand_occs)
                {
                    processed.insert(cand_eid);
                    chain.push(cand_eid);
                    queue.push_back(cand_eid);
                }
            }
        }

        // Group each edge's two occurrences into a consistent logical Side 0 vs Side 1 across the chain:
        // for inter-island seams, Side 0 is always the lower island ID; for self-seams, keep SideA/SideB.
        let mut sum_n0 = Vec2::ZERO;
        let mut sum_n1 = Vec2::ZERO;
        let mut is_inter_island = false;
        let mut lo_island = usize::MAX;

        for &eid in &chain {
            let Some(occs) = cut_occurrences.get(&eid) else {
                continue;
            };
            if occs.len() != 2 {
                continue;
            }
            let (s0, s1) = if occs[0].0 == occs[1].0 {
                (occs[0], occs[1])
            } else {
                is_inter_island = true;
                lo_island = occs[0].0.min(occs[1].0);
                if occs[0].0 < occs[1].0 {
                    (occs[0], occs[1])
                } else {
                    (occs[1], occs[0])
                }
            };
            if let Some(n0) = edge_sheet_outward_normal(&islands[s0.0], s0.1) {
                sum_n0 += n0;
            }
            if let Some(n1) = edge_sheet_outward_normal(&islands[s1.0], s1.1) {
                sum_n1 += n1;
            }
        }

        let choose_logical_0 = match side_rule {
            FlapSideRule::Auto | FlapSideRule::OneSidePerSeam => true,
            FlapSideRule::OneSideTop => {
                // Screen/sheet Y points downward -> TOP edge has negative outward Y.
                // Tie-break vertical closing seams by putting the tab on the RIGHT (+X) end.
                let score0 = -sum_n0.y + sum_n0.x * 0.12;
                let score1 = -sum_n1.y + sum_n1.x * 0.12;
                score0 >= score1
            }
            FlapSideRule::OneSideBottom => {
                let score0 = sum_n0.y + sum_n0.x * 0.12;
                let score1 = sum_n1.y + sum_n1.x * 0.12;
                score0 >= score1
            }
        };

        for &eid in &chain {
            let Some(occs) = cut_occurrences.get(&eid) else {
                continue;
            };
            if occs.len() != 2 {
                continue;
            }
            let prefer_side_a = if is_inter_island {
                let side_a_is_lo = occs[0].0 == lo_island;
                if choose_logical_0 {
                    side_a_is_lo
                } else {
                    !side_a_is_lo
                }
            } else {
                choose_logical_0
            };
            prefs.insert(eid, prefer_side_a);
        }
    }

    prefs
}

/// Per-island precomputed spatial and altitude lookup tables for fast flap generation.
struct IslandFlapCache {
    face_aabbs: Vec<(f64, f64, f64, f64)>,
    flap_aabbs: Vec<(f64, f64, f64, f64)>,
    /// Precomputed perpendicular face altitude (mm) indexed by `edge_idx` for cut edges.
    edge_altitudes: Vec<Option<f64>>,
    face_ids: BTreeSet<usize>,
}

impl IslandFlapCache {
    fn build(island: &UnfoldedIsland) -> Self {
        let face_aabbs: Vec<(f64, f64, f64, f64)> = island
            .faces
            .iter()
            .map(|f| poly_aabb(&f.vertices_2d))
            .collect();
        let face_ids: BTreeSet<usize> = island.faces.iter().map(|f| f.face_id).collect();
        let mut edge_altitudes = vec![None; island.edges.len()];

        // Compute perpendicular face altitudes for cut edges using AABB pre-filtering.
        for (edge_idx, edge) in island.edges.iter().enumerate() {
            if edge.kind != PatternEdgeKind::Cut {
                continue;
            }
            let edge_vec = edge.p1 - edge.p0;
            let edge_len = edge_vec.length();
            if edge_len <= 1e-6 {
                continue;
            }
            let dir = edge_vec * (1.0 / edge_len);
            let tol = (edge_len * 1e-3).max(1e-2);
            let tol_sq = tol * tol;
            let ex0 = edge.p0.x.min(edge.p1.x) - tol;
            let ex1 = edge.p0.x.max(edge.p1.x) + tol;
            let ey0 = edge.p0.y.min(edge.p1.y) - tol;
            let ey1 = edge.p0.y.max(edge.p1.y) + tol;

            let mut best_alt: Option<f64> = None;
            for (face, &(ax0, ax1, ay0, ay1)) in island.faces.iter().zip(face_aabbs.iter()) {
                if ex1 < ax0 || ex0 > ax1 || ey1 < ay0 || ey0 > ay1 {
                    continue;
                }
                let mut match_count = 0usize;
                let mut opp: Option<Vec2> = None;
                for &v in &face.vertices_2d {
                    if (v - edge.p0).length_sq() <= tol_sq || (v - edge.p1).length_sq() <= tol_sq {
                        match_count += 1;
                    } else {
                        opp = Some(v);
                    }
                }
                if match_count == 2
                    && let Some(p_opp) = opp
                {
                    let alt = (p_opp - edge.p0).perp_dot(dir).abs();
                    if alt > 1e-6 {
                        best_alt = Some(best_alt.map_or(alt, |prev| prev.max(alt)));
                    }
                }
            }
            edge_altitudes[edge_idx] = best_alt;
        }

        Self {
            face_aabbs,
            flap_aabbs: Vec::new(),
            edge_altitudes,
            face_ids,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn choose_flap_for_pair(
    mesh: &Mesh,
    islands: &[UnfoldedIsland],
    caches: &[IslandFlapCache],
    side_a: (usize, usize),
    side_b: (usize, usize),
    mesh_edge_id: usize,
    hinge_kind: PatternEdgeKind,
    placement: FlapPlacement,
    prefer_side_a: bool,
    config: &FlapConfig,
    overlap_eps_mm: f64,
) -> Option<(usize, usize, GlueFlap)> {
    let try_side = |side: (usize, usize), partner: (usize, usize), shrink: bool| {
        let partner_alt = caches[partner.0]
            .edge_altitudes
            .get(partner.1)
            .copied()
            .flatten();
        try_build_flap_for_side(
            mesh,
            &islands[side.0],
            &caches[side.0],
            side.1,
            mesh_edge_id,
            hinge_kind,
            config,
            overlap_eps_mm,
            shrink,
            partner_alt,
        )
        .map(|flap| (side.0, side.1, flap))
    };

    match placement {
        FlapPlacement::None => None,
        FlapPlacement::SideA => try_side(side_a, side_b, true),
        FlapPlacement::SideB => try_side(side_b, side_a, true),
        FlapPlacement::Auto => {
            let a_card = islands[side_a.0].backing.is_cardboard();
            let b_card = islands[side_b.0].backing.is_cardboard();
            if config.avoid_cardboard_flaps && a_card != b_card {
                let (paper, cardboard) = if a_card {
                    (side_b, side_a)
                } else {
                    (side_a, side_b)
                };
                return try_side(paper, cardboard, false)
                    .or_else(|| try_side(paper, cardboard, true));
            }
            let (primary, secondary) = if prefer_side_a {
                (side_a, side_b)
            } else {
                (side_b, side_a)
            };
            if config.side_rule == FlapSideRule::Auto {
                try_side(primary, secondary, false)
                    .or_else(|| try_side(secondary, primary, false))
                    .or_else(|| try_side(primary, secondary, true))
                    .or_else(|| try_side(secondary, primary, true))
            } else {
                try_side(primary, secondary, false)
                    .or_else(|| try_side(primary, secondary, true))
                    .or_else(|| try_side(secondary, primary, false))
                    .or_else(|| try_side(secondary, primary, true))
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn try_build_flap_for_side(
    mesh: &Mesh,
    island: &UnfoldedIsland,
    cache: &IslandFlapCache,
    edge_idx: usize,
    mesh_edge_id: usize,
    hinge_kind: PatternEdgeKind,
    config: &FlapConfig,
    overlap_eps_mm: f64,
    allow_shrink: bool,
    partner_altitude: Option<f64>,
) -> Option<GlueFlap> {
    let edge = island.edges.get(edge_idx)?;
    let edge_vec = edge.p1 - edge.p0;
    let edge_len = edge_vec.length();
    if edge_len < config.min_edge_length_mm || edge_len <= 1e-6 {
        return None;
    }

    let dir = edge_vec * (1.0 / edge_len);
    // For CCW island faces, the triangle interior is to the LEFT (+perp);
    // therefore the outward flap direction is to the RIGHT (-perp).
    let outward = Vec2::new(dir.y, -dir.x);

    let effective_angle_deg = match config.style {
        FlapStyle::Trapezoid => config.angle_deg.clamp(20.0, 75.0),
        FlapStyle::Wide => (config.angle_deg + 15.0).clamp(30.0, 82.0),
        FlapStyle::None => return None,
    };
    let tan_angle = effective_angle_deg.to_radians().tan().max(0.2);

    let color_hint = sample_flap_color_hint(mesh, cache, mesh_edge_id);

    // Dynamic flap height adapts smoothly to both part depth (altitude) and short segmented edges
    // without dropping flaps on 1.5–4 mm edges along wider strips (like segmented crab legs).
    let min_flap_h = 0.75_f64.min(edge_len * 0.65).max(0.45);
    let target_height = if config.dynamic_height {
        let own_alt = cache.edge_altitudes.get(edge_idx).copied().flatten();
        let edge_cap = (edge_len * 0.35).max(2.2).min(edge_len * 0.90);
        let own_cap = own_alt.map_or(f64::INFINITY, |h| h * 0.52);
        let partner_cap = partner_altitude.map_or(f64::INFINITY, |h| h * 0.62);
        config
            .width_mm
            .min(edge_cap)
            .min(own_cap)
            .min(partner_cap)
            .max(min_flap_h)
    } else {
        config.width_mm.min((edge_len * 0.90).max(1.8)).max(min_flap_h)
    };

    // `(height_factor, extra_bevel_ratio)`: when shrinking in tight concave corners, also try
    // a steeper bevel so neighboring flaps along curved seams never collide and vanish.
    let attempts: &[(f64, f64)] = if allow_shrink {
        &[
            (1.0, 0.0),
            (0.72, 0.0),
            (0.55, 0.34),
            (0.42, 0.38),
            (0.28, 0.42),
        ]
    } else {
        &[(1.0, 0.0)]
    };

    for &(factor, min_inset_ratio) in attempts {
        let height = target_height * factor;
        if height < 0.55 {
            continue;
        }
        let inset = (height / tan_angle)
            .max(edge_len * min_inset_ratio)
            .min(edge_len * 0.42);
        let q0 = edge.p0 + dir * inset + outward * height;
        let q1 = edge.p1 - dir * inset + outward * height;
        let flap = GlueFlap {
            mesh_edge_id,
            edge_index: edge_idx,
            polygon: [edge.p0, q0, q1, edge.p1],
            hinge_kind,
            color_hint,
        };

        if !flap_collides_with_island(island, cache, &flap, overlap_eps_mm) {
            return Some(flap);
        }
    }

    None
}

fn sample_flap_color_hint(
    mesh: &Mesh,
    cache: &IslandFlapCache,
    mesh_edge_id: usize,
) -> Option<[u8; 3]> {
    let me = mesh.edges().get(mesh_edge_id)?;
    // Prefer the face belonging to this island so tinted flaps match their own parent piece.
    let mut candidate_face = me.face_a;
    if let Some(fb) = me.face_b
        && !cache.face_ids.contains(&me.face_a)
        && cache.face_ids.contains(&fb)
    {
        candidate_face = fb;
    }
    mesh.face_base_color(candidate_face)
}

#[inline]
fn poly_aabb(pts: &[Vec2]) -> (f64, f64, f64, f64) {
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &p in pts {
        min_x = min_x.min(p.x);
        max_x = max_x.max(p.x);
        min_y = min_y.min(p.y);
        max_y = max_y.max(p.y);
    }
    (min_x, max_x, min_y, max_y)
}

fn flap_collides_with_island(
    island: &UnfoldedIsland,
    cache: &IslandFlapCache,
    flap: &GlueFlap,
    eps_mm: f64,
) -> bool {
    let (fx0, fx1, fy0, fy1) = poly_aabb(&flap.polygon);
    let flap_tris = flap.triangles();
    for (face, &(ax0, ax1, ay0, ay1)) in island.faces.iter().zip(cache.face_aabbs.iter()) {
        if fx1 < ax0 - eps_mm || fx0 > ax1 + eps_mm || fy1 < ay0 - eps_mm || fy0 > ay1 + eps_mm {
            continue;
        }
        for f_tri in flap_tris {
            if triangles_strictly_overlap(f_tri, face.vertices_2d, eps_mm) {
                return true;
            }
        }
    }
    for (existing, &(ex0, ex1, ey0, ey1)) in island.flaps.iter().zip(cache.flap_aabbs.iter()) {
        if fx1 < ex0 - eps_mm || fx0 > ex1 + eps_mm || fy1 < ey0 - eps_mm || fy0 > ey1 + eps_mm {
            continue;
        }
        for f_tri in flap_tris {
            for e_tri in existing.triangles() {
                if triangles_strictly_overlap(f_tri, e_tri, eps_mm) {
                    return true;
                }
            }
        }
    }
    false
}
