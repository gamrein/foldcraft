//! CAD-to-Paper mechanical unfolding helpers:
//! - Automatic thin-plate detection for solid CAD bodies (walls, levers, wings, washers)
//! - Single-layer `FlatPlate` and laminated `DoubleFoldPlate` 2D unfolding (preserving all holes/slots)
//! - Exact 2D signed-area inner cutout / hole loop detection (suppresses glue flaps inside axle bores & slots)

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use foldcraft_math::{BBox2, Transform2D, Vec2, Vec3};

use crate::{
    FlapConfig, FlapStyle, GlueFlap, IslandEdge, Mesh, PatternEdgeKind, UnfoldedFace,
    UnfoldedIsland,
};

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
    /// Unroll a cylindrical CAD shaft/handle/roller into a smooth crease-free rectangle with a wide roll-overlap glue tab.
    RolledTube,
}

impl ComponentUnfoldMode {
    pub const ALL: [Self; 4] = [
        Self::Solid3D,
        Self::FlatPlate,
        Self::DoubleFoldPlate,
        Self::RolledTube,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Solid3D => "3D-Hohlkörper",
            Self::FlatPlate => "Flache Platte (1×)",
            Self::DoubleFoldPlate => "Klapp-Platte (2×)",
            Self::RolledTube => "Wickelröhre",
        }
    }

    pub const fn short_label(self) -> &'static str {
        match self {
            Self::Solid3D => "3D",
            Self::FlatPlate => "1×",
            Self::DoubleFoldPlate => "2×",
            Self::RolledTube => "Röhre",
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Solid3D => "solid",
            Self::FlatPlate => "plate",
            Self::DoubleFoldPlate => "double",
            Self::RolledTube => "tube",
        }
    }

    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "solid" | "3d" | "hollow" => Some(Self::Solid3D),
            "plate" | "flat" | "1x" => Some(Self::FlatPlate),
            "double" | "fold" | "2x" => Some(Self::DoubleFoldPlate),
            "tube" | "roll" | "rolled" | "cylinder" | "roehre" => Some(Self::RolledTube),
            _ => None,
        }
    }

    /// Cycles through `Solid3D -> FlatPlate -> DoubleFoldPlate -> RolledTube -> Solid3D`.
    pub const fn next(self) -> Self {
        match self {
            Self::Solid3D => Self::FlatPlate,
            Self::FlatPlate => Self::DoubleFoldPlate,
            Self::DoubleFoldPlate => Self::RolledTube,
            Self::RolledTube => Self::Solid3D,
        }
    }
}

/// Optional cardboard / chipboard lamination backing for printed CAD parts.
///
/// Parts backed by greyboard/chipboard are printed on normal paper, glued flat onto the
/// specified board thickness, and cut out — and can be packed onto dedicated print sheets.
#[must_use]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum ComponentBacking {
    /// Standard printable paper/cardstock (`UnfoldConfig::paper_thickness_mm`).
    #[default]
    Paper,
    /// Print on paper and laminate onto 1.0 mm cardboard/greyboard.
    Cardboard10,
    /// Print on paper and laminate onto 1.5 mm cardboard/greyboard.
    Cardboard15,
    /// Print on paper and laminate onto 2.0 mm cardboard/greyboard.
    Cardboard20,
}

impl ComponentBacking {
    pub const ALL: [Self; 4] = [
        Self::Paper,
        Self::Cardboard10,
        Self::Cardboard15,
        Self::Cardboard20,
    ];

    pub const fn is_cardboard(self) -> bool {
        !matches!(self, Self::Paper)
    }

    pub const fn thickness_mm(self) -> Option<f64> {
        match self {
            Self::Paper => None,
            Self::Cardboard10 => Some(1.0),
            Self::Cardboard15 => Some(1.5),
            Self::Cardboard20 => Some(2.0),
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Paper => "Papier",
            Self::Cardboard10 => "Karton 1,0 mm",
            Self::Cardboard15 => "Karton 1,5 mm",
            Self::Cardboard20 => "Karton 2,0 mm",
        }
    }

    pub const fn short_label(self) -> &'static str {
        match self {
            Self::Paper => "Pap",
            Self::Cardboard10 => "K1.0",
            Self::Cardboard15 => "K1.5",
            Self::Cardboard20 => "K2.0",
        }
    }

    /// ASCII-safe sheet header banner suitable for both PDF Type 1 Helvetica and 2D UI labels.
    pub const fn sheet_banner(self) -> &'static str {
        match self {
            Self::Paper => "Papier",
            Self::Cardboard10 => "Auf Karton 1.0 mm kleben",
            Self::Cardboard15 => "Auf Karton 1.5 mm kleben",
            Self::Cardboard20 => "Auf Karton 2.0 mm kleben",
        }
    }

    /// Compact ASCII badge shown in PDF assembly guides.
    pub const fn guide_badge(self) -> Option<&'static str> {
        match self {
            Self::Paper => None,
            Self::Cardboard10 => Some("[Karton 1.0mm]"),
            Self::Cardboard15 => Some("[Karton 1.5mm]"),
            Self::Cardboard20 => Some("[Karton 2.0mm]"),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Paper => "paper",
            Self::Cardboard10 => "k10",
            Self::Cardboard15 => "k15",
            Self::Cardboard20 => "k20",
        }
    }

    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "paper" | "papier" | "pap" => Some(Self::Paper),
            "k10" | "k1.0" | "1.0" | "cardboard10" => Some(Self::Cardboard10),
            "k15" | "k1.5" | "1.5" | "cardboard15" => Some(Self::Cardboard15),
            "k20" | "k2.0" | "2.0" | "cardboard20" => Some(Self::Cardboard20),
            _ => None,
        }
    }

    /// Cycles through `Paper -> Cardboard10 -> Cardboard15 -> Cardboard20 -> Paper`.
    pub const fn next(self) -> Self {
        match self {
            Self::Paper => Self::Cardboard10,
            Self::Cardboard10 => Self::Cardboard15,
            Self::Cardboard15 => Self::Cardboard20,
            Self::Cardboard20 => Self::Paper,
        }
    }
}

/// Automatically inspects all named components of `mesh` and recommends:
/// - `FlatPlate` for thin walls/decks/washers with inner cutouts (`thickness <= max_thickness_mm`)
/// - `DoubleFoldPlate` for solid thin levers/arms/wings (`thickness <= max_thickness_mm`)
/// - `RolledTube` for circular cylindrical shafts, axles, rollers, and handles
pub fn detect_thin_plate_components(
    mesh: &Mesh,
    scale: f64,
    max_thickness_mm: f64,
) -> BTreeMap<usize, ComponentUnfoldMode> {
    let mut modes = BTreeMap::new();
    let max_t = max_thickness_mm.max(0.0);
    if !mesh.has_components() || scale <= 1e-9 {
        return modes;
    }

    for comp_id in 0..mesh.components().len() {
        let shells = component_connected_shells(mesh, comp_id);
        if shells.is_empty() {
            continue;
        }
        if max_t > 1e-6 {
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
                continue;
            }
        }

        // Check if every connected shell in the component is a circular cylindrical shaft/tube.
        if shells
            .iter()
            .all(|shell| analyze_tube_shell(mesh, shell, scale).is_some())
        {
            modes.insert(comp_id, ComponentUnfoldMode::RolledTube);
        }
    }
    modes
}

/// Recommends cardboard lamination backing (`1.0 / 1.5 / 2.0 mm`) for `FlatPlate` CAD components
/// whose modeled thickness is `>= 0.85 mm` (structural walls with bearing holes, decks, washers).
pub fn detect_cad_component_backings(
    mesh: &Mesh,
    scale: f64,
    modes: &BTreeMap<usize, ComponentUnfoldMode>,
) -> BTreeMap<usize, ComponentBacking> {
    let mut backings = BTreeMap::new();
    if !mesh.has_components() || scale <= 1e-9 {
        return backings;
    }
    for (&comp_id, &mode) in modes {
        if mode != ComponentUnfoldMode::FlatPlate {
            continue;
        }
        let shells = component_connected_shells(mesh, comp_id);
        let mut max_thick = 0.0_f64;
        for shell in &shells {
            if let Some(analysis) = analyze_plate_shell(mesh, shell, scale) {
                max_thick = max_thick.max(analysis.thickness_mm);
            }
        }
        let recommended = if max_thick >= 1.75 {
            ComponentBacking::Cardboard20
        } else if max_thick >= 1.15 {
            ComponentBacking::Cardboard15
        } else if max_thick >= 0.85 {
            ComponentBacking::Cardboard10
        } else {
            ComponentBacking::Paper
        };
        if recommended != ComponentBacking::Paper {
            backings.insert(comp_id, recommended);
        }
    }
    backings
}

/// Unfolds a specialized CAD component (`FlatPlate`, `DoubleFoldPlate`, or `RolledTube`) into
/// clean 2D paper island(s) assuming zero paper thickness (convenience wrapper).
pub fn unfold_thin_plate_component(
    mesh: &Mesh,
    comp_id: usize,
    mode: ComponentUnfoldMode,
    scale: f64,
) -> Vec<UnfoldedIsland> {
    unfold_cad_component_with_paper(mesh, comp_id, mode, scale, 0.0)
}

/// Unfolds a specialized CAD component (`FlatPlate`, `DoubleFoldPlate`, or `RolledTube`) into
/// clean 2D paper island(s), compensating rolled-tube circumference for `paper_thickness_mm`.
pub fn unfold_cad_component_with_paper(
    mesh: &Mesh,
    comp_id: usize,
    mode: ComponentUnfoldMode,
    scale: f64,
    paper_thickness_mm: f64,
) -> Vec<UnfoldedIsland> {
    if mode == ComponentUnfoldMode::Solid3D {
        return Vec::new();
    }
    let comp_name = mesh.components().get(comp_id).cloned();
    let shells = component_connected_shells(mesh, comp_id);
    let mut islands = Vec::with_capacity(shells.len());
    for shell in &shells {
        let built = match mode {
            ComponentUnfoldMode::Solid3D => None,
            ComponentUnfoldMode::FlatPlate | ComponentUnfoldMode::DoubleFoldPlate => {
                build_plate_island(mesh, shell, mode, scale)
            }
            ComponentUnfoldMode::RolledTube => {
                build_rolled_tube_island(mesh, shell, scale, paper_thickness_mm)
            }
        };
        if let Some(mut island) = built {
            island.component_name.clone_from(&comp_name);
            islands.push(island);
        }
    }
    islands
}

struct PlanarPlateInfo {
    comp_id: usize,
    normal: Vec3,
    plane_d: f64,
    min_3d: Vec3,
    max_3d: Vec3,
    is_double_fold: bool,
    is_cardboard: bool,
    outer_cut_count: usize,
}

/// Result of perpendicular CAD plate contact detection.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ContactEdgeSets {
    /// Edges selected to receive a 90° folded assembly glue flap.
    pub flap_edges: BTreeSet<(usize, usize)>,
    /// Cardboard-to-cardboard contact edges marked as butt-joint stop/glue lines.
    pub stop_edges: BTreeSet<(usize, usize)>,
}

/// Detects 3D perpendicular wall-to-wall contact edges between separate planar CAD plate
/// components (e.g. box side walls meeting front/back walls and top deck) and selects exactly
/// one side per shared corner joint to receive a 90° assembly glue flap.
pub fn detect_inter_component_contact_edges(
    mesh: &Mesh,
    islands: &[UnfoldedIsland],
    scale: f64,
    min_edge_length_mm: f64,
) -> BTreeSet<(usize, usize)> {
    detect_inter_component_contact_edges_with_backing(
        mesh,
        islands,
        scale,
        min_edge_length_mm,
        true,
    )
    .flap_edges
}

/// Cardboard-aware variant of [`detect_inter_component_contact_edges`].
///
/// - When `avoid_cardboard_flaps` is `true` and a **Paper** plate meets a **Cardboard** plate,
///   the 90° glue flap is always routed onto the Paper plate.
/// - When `avoid_cardboard_flaps` is `true` and **two Cardboard** plates meet, neither receives
///   an un-foldable cardboard flap; both contact edges are returned in `stop_edges` so
///   PDF/SVG/DXF exporters can mark them as butt-joint glue/stop lines.
#[allow(clippy::too_many_lines)]
pub fn detect_inter_component_contact_edges_with_backing(
    mesh: &Mesh,
    islands: &[UnfoldedIsland],
    scale: f64,
    min_edge_length_mm: f64,
    avoid_cardboard_flaps: bool,
) -> ContactEdgeSets {
    let mut result = BTreeSet::new();
    let mut stop_edges = BTreeSet::new();
    if !mesh.has_components() || scale <= 1e-9 || islands.len() < 2 {
        return ContactEdgeSets {
            flap_edges: result,
            stop_edges,
        };
    }

    let verts = mesh.vertices();
    let faces = mesh.faces();
    let normals = mesh.face_normals();

    // Extract 3D plane & bounding-box metadata for every planar CAD plate island.
    let mut plates: Vec<Option<PlanarPlateInfo>> = Vec::with_capacity(islands.len());
    for isl in islands {
        if isl.is_rolled_tube || isl.faces.is_empty() {
            plates.push(None);
            continue;
        }
        let Some(comp_id) = mesh.face_component_index(isl.faces[0].face_id) else {
            plates.push(None);
            continue;
        };
        let mut seen_fids = BTreeSet::new();
        let mut is_double_fold = false;
        let mut ref_n: Option<Vec3> = None;
        let mut is_planar = true;
        let mut min_3d = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
        let mut max_3d = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        let mut d_sum = 0.0;
        let mut d_cnt = 0usize;

        for f in &isl.faces {
            if !seen_fids.insert(f.face_id) {
                is_double_fold = true;
                continue;
            }
            let n = normals[f.face_id];
            let nr = *ref_n.get_or_insert(n);
            if nr.dot(n).abs() < 0.96 {
                is_planar = false;
                break;
            }
            for &vi in &faces[f.face_id] {
                let p = verts[vi];
                min_3d = Vec3::new(min_3d.x.min(p.x), min_3d.y.min(p.y), min_3d.z.min(p.z));
                max_3d = Vec3::new(max_3d.x.max(p.x), max_3d.y.max(p.y), max_3d.z.max(p.z));
                d_sum += p.dot(nr);
                d_cnt += 1;
            }
        }
        let Some(normal) = ref_n else {
            plates.push(None);
            continue;
        };
        if !is_planar || d_cnt == 0 {
            plates.push(None);
            continue;
        }
        // Only treat islands that actually belong to a reduced planar plate (i.e. all interior
        // non-hinge edges are Flat, or no non-hinge Mountain folds exist) as CAD plate walls.
        let has_3d_folds = isl.edges.iter().any(|e| {
            matches!(e.kind, PatternEdgeKind::Mountain)
                || (e.kind == PatternEdgeKind::Valley
                    && (e.dihedral_angle_rad.abs() - std::f64::consts::PI).abs() > 0.15)
        });
        if has_3d_folds {
            plates.push(None);
            continue;
        }
        let outer_cut_count = isl
            .edges
            .iter()
            .filter(|e| e.kind == PatternEdgeKind::Cut && !e.is_cutout)
            .count();

        plates.push(Some(PlanarPlateInfo {
            comp_id,
            normal,
            plane_d: d_sum / (d_cnt as f64),
            min_3d,
            max_3d,
            is_double_fold,
            is_cardboard: isl.backing.is_cardboard(),
            outer_cut_count,
        }));
    }

    // Contact tolerance in model units (~2.6 mm bridges solid CAD wall offsets of 1.0–2.5 mm).
    let tol = 2.6 / scale;
    let in_expanded_box = |p: Vec3, lo: Vec3, hi: Vec3| -> bool {
        p.x >= lo.x - tol
            && p.x <= hi.x + tol
            && p.y >= lo.y - tol
            && p.y <= hi.y + tol
            && p.z >= lo.z - tol
            && p.z <= hi.z + tol
    };

    for (ia, isl_a) in islands.iter().enumerate() {
        let Some(pa) = plates[ia].as_ref() else {
            continue;
        };
        let mut seen_eids_on_a = BTreeSet::new();
        for (edge_idx, edge) in isl_a.edges.iter().enumerate() {
            if edge.kind != PatternEdgeKind::Cut
                || edge.is_cutout
                || edge.pair_id.is_some()
                || (edge.p1 - edge.p0).length() < min_edge_length_mm
            {
                continue;
            }
            if pa.is_double_fold && !seen_eids_on_a.insert(edge.mesh_edge_id) {
                continue;
            }
            let Some(me) = mesh.edges().get(edge.mesh_edge_id) else {
                continue;
            };
            let p0 = verts[me.v0];
            let p1 = verts[me.v1];
            let mid = (p0 + p1) * 0.5;
            let q1 = p0 * 0.8 + p1 * 0.2;
            let q2 = p0 * 0.2 + p1 * 0.8;

            for (ib, pb_opt) in plates.iter().enumerate() {
                if ia == ib {
                    continue;
                }
                let Some(pb) = pb_opt.as_ref() else {
                    continue;
                };
                if pb.comp_id == pa.comp_id {
                    continue;
                }
                // Must be a ~90° perpendicular structural joint (rejects parallel washers/cranks).
                if pa.normal.dot(pb.normal).abs() > 0.25 {
                    continue;
                }
                // The 3D edge must lie within contact tolerance of plate B's plane AND extent.
                if (mid.dot(pb.normal) - pb.plane_d).abs() > tol {
                    continue;
                }
                if !in_expanded_box(q1, pb.min_3d, pb.max_3d)
                    || !in_expanded_box(mid, pb.min_3d, pb.max_3d)
                    || !in_expanded_box(q2, pb.min_3d, pb.max_3d)
                {
                    continue;
                }

                // When two cardboard plates meet and cardboard flaps are avoided, mark as a
                // butt-joint stop/glue line instead of emitting an un-foldable cardboard flap.
                if avoid_cardboard_flaps && pa.is_cardboard && pb.is_cardboard {
                    stop_edges.insert((ia, edge_idx));
                    break;
                }

                // Deterministic tie-breaker so only ONE wall per corner joint receives a flap:
                // 1) Prefer printable Paper over thick Cardboard backing (never fold greyboard if avoidable!)
                // 2) Prefer single-layer FlatPlate over DoubleFoldPlate
                // 3) Prefer fewer outer segments (continuous full-length lid flaps over segmented walls)
                // 4) Break ties by lower island index
                let a_rank = (
                    avoid_cardboard_flaps && pa.is_cardboard,
                    pa.is_double_fold,
                    pa.outer_cut_count,
                    ia,
                );
                let b_rank = (
                    avoid_cardboard_flaps && pb.is_cardboard,
                    pb.is_double_fold,
                    pb.outer_cut_count,
                    ib,
                );
                if a_rank < b_rank {
                    result.insert((ia, edge_idx));
                    break;
                }
            }
        }
    }

    ContactEdgeSets {
        flap_edges: result,
        stop_edges,
    }
}

/// Dashed assembly footprint guide projected onto a planar CAD plate showing where another
/// component rests flush on top of it (coordinates in island-local millimeters).
#[derive(Debug, Clone, PartialEq)]
pub struct FootprintGuide {
    /// Closed polygon outline in island-local millimeters.
    pub polyline: Vec<Vec2>,
    /// Short ASCII-safe component label (e.g. `07b_Traeger_L`, `08_Pinguin_Koerper`).
    pub label: String,
}

/// Rotational `0°` phase alignment tick on an eccentric cam or rolled drive shaft
/// (coordinates in island-local millimeters).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhaseMark {
    /// Reference origin (e.g. bore center on cam or seam midpoint on shaft).
    pub origin: Vec2,
    /// Unit direction pointing toward the `0°` high-point / seam reference.
    pub dir: Vec2,
    /// Length of the indicator tick/arrow in millimeters.
    pub length_mm: f64,
    /// Short ASCII-safe label (e.g. `"0 deg"`).
    pub label: &'static str,
}

struct PlateFrame {
    comp_id: usize,
    origin_3d: Vec3,
    u_3d: Vec3,
    normal: Vec3,
    plane_d: f64,
    origin_2d: Vec2,
    local_bb: BBox2,
    area_mm2: f64,
}

/// Projects closed 2D convex-hull footprints of CAD components that rest flush on top of
/// planar plate islands (e.g. shoulder carriers & penguin torso standing on the box deck).
#[allow(clippy::too_many_lines)]
pub fn detect_assembly_footprints(mesh: &Mesh, islands: &mut [UnfoldedIsland], scale: f64) {
    for isl in islands.iter_mut() {
        isl.footprints.clear();
    }
    if !mesh.has_components() || scale <= 1e-9 || islands.len() < 2 {
        return;
    }

    let verts = mesh.vertices();
    let faces = mesh.faces();
    let normals = mesh.face_normals();
    let tol = 2.0 / scale;

    // Precompute per-component vertex lists & names once.
    let comp_count = mesh.components().len();
    let mut comp_verts: Vec<Vec<Vec3>> = vec![Vec::new(); comp_count];
    let mut comp_seen: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); comp_count];
    for (fid, tri) in faces.iter().enumerate() {
        if let Some(cid) = mesh.face_component_index(fid) {
            for &vi in tri {
                if comp_seen[cid].insert(vi) {
                    comp_verts[cid].push(verts[vi]);
                }
            }
        }
    }

    let mut frames: Vec<Option<PlateFrame>> = Vec::with_capacity(islands.len());
    for isl in islands.iter() {
        if isl.is_rolled_tube || isl.faces.is_empty() {
            frames.push(None);
            continue;
        }
        let Some(comp_id) = mesh.face_component_index(isl.faces[0].face_id) else {
            frames.push(None);
            continue;
        };
        let mut seen_fids = BTreeSet::new();
        let mut ref_n: Option<Vec3> = None;
        let mut is_planar = true;
        let mut d_sum = 0.0;
        let mut d_cnt = 0usize;
        let mut bb2 = BBox2::empty();
        for f in &isl.faces {
            for &p2 in &f.vertices_2d {
                bb2.expand_point(p2);
            }
            if !seen_fids.insert(f.face_id) {
                continue;
            }
            let n = normals[f.face_id];
            let nr = *ref_n.get_or_insert(n);
            if nr.dot(n).abs() < 0.96 {
                is_planar = false;
                break;
            }
            for &vi in &faces[f.face_id] {
                d_sum += verts[vi].dot(nr);
                d_cnt += 1;
            }
        }
        let Some(nr) = ref_n else {
            frames.push(None);
            continue;
        };
        let area_mm2 = bb2.width() * bb2.height();
        if !is_planar || d_cnt == 0 || area_mm2 < 20.0 {
            frames.push(None);
            continue;
        }
        let f0 = &isl.faces[0];
        let tri = faces[f0.face_id];
        let p0_3d = verts[tri[0]];
        let e1_3d = verts[tri[1]] - p0_3d;
        let e1_len = e1_3d.length();
        if e1_len <= 1e-6 {
            frames.push(None);
            continue;
        }
        frames.push(Some(PlateFrame {
            comp_id,
            origin_3d: p0_3d,
            u_3d: e1_3d * (1.0 / e1_len),
            normal: nr,
            plane_d: d_sum / (d_cnt as f64),
            origin_2d: f0.vertices_2d[0],
            local_bb: bb2,
            area_mm2,
        }));
    }

    for (idx, isl) in islands.iter_mut().enumerate() {
        let Some(pf) = frames[idx].as_ref() else {
            continue;
        };
        let f0 = &isl.faces[0];
        let e1_2d = f0.vertices_2d[1] - f0.vertices_2d[0];
        let e1_2d_len = e1_2d.length().max(1e-9);
        let u_2d = e1_2d * (1.0 / e1_2d_len);
        let v_2d = Vec2::new(-u_2d.y, u_2d.x);
        let e2_2d = f0.vertices_2d[2] - f0.vertices_2d[0];
        let v_2d = if e2_2d.dot(v_2d) >= 0.0 {
            v_2d
        } else {
            Vec2::new(u_2d.y, -u_2d.x)
        };
        let tri = faces[f0.face_id];
        let e2_3d = verts[tri[2]] - pf.origin_3d;
        let v_raw = e2_3d - pf.u_3d * e2_3d.dot(pf.u_3d);
        let v_len = v_raw.length();
        if v_len <= 1e-6 {
            continue;
        }
        let v_3d = v_raw * (1.0 / v_len);

        for (cid, cverts) in comp_verts.iter().enumerate() {
            if cid == pf.comp_id || cverts.len() < 3 {
                continue;
            }
            let mut min_d = f64::INFINITY;
            let mut max_d = f64::NEG_INFINITY;
            for &p in cverts {
                let d = p.dot(pf.normal) - pf.plane_d;
                min_d = min_d.min(d);
                max_d = max_d.max(d);
            }
            // Component must sit flush on ONE side of the plate (resting on top, not straddling
            // deeply or floating far away), and extend perpendicular away from the plate.
            let rests_pos = min_d.abs() <= tol && max_d > 3.0 * tol;
            let rests_neg = max_d.abs() <= tol && min_d < -3.0 * tol;
            if !rests_pos && !rests_neg {
                continue;
            }
            let target_d = if rests_pos { min_d } else { max_d };
            let mut contact_2d: Vec<Vec2> = Vec::new();
            for &p in cverts {
                let d = p.dot(pf.normal) - pf.plane_d;
                if (d - target_d).abs() <= tol {
                    let rel = p - pf.origin_3d;
                    let cu = rel.dot(pf.u_3d) * scale;
                    let cv = rel.dot(v_3d) * scale;
                    let p2 = pf.origin_2d + u_2d * cu + v_2d * cv;
                    contact_2d.push(p2);
                }
            }
            if contact_2d.len() < 3 {
                continue;
            }
            let hull = convex_hull_2d(&contact_2d);
            if hull.len() < 3 {
                continue;
            }
            let mut h_bb = BBox2::empty();
            for &p in &hull {
                h_bb.expand_point(p);
            }
            // Reject footprints outside plate bounds or almost as big as the entire plate
            // (e.g. box front/back walls flush on the outer perimeter).
            let h_area = polygon_area_abs(&hull);
            if h_area < 4.0 || h_area > pf.area_mm2 * 0.85 {
                continue;
            }
            let margin = 1.5;
            if h_bb.min.x < pf.local_bb.min.x + margin
                || h_bb.max.x > pf.local_bb.max.x - margin
                || h_bb.min.y < pf.local_bb.min.y + margin
                || h_bb.max.y > pf.local_bb.max.y - margin
            {
                continue;
            }
            let raw_name = mesh.components()[cid].trim();
            let short_label = if raw_name.chars().count() > 16 {
                raw_name.chars().take(16).collect::<String>()
            } else {
                raw_name.to_string()
            };
            isl.footprints.push(FootprintGuide {
                polyline: hull,
                label: short_label,
            });
        }
    }
}

fn polygon_area_abs(poly: &[Vec2]) -> f64 {
    let n = poly.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        sum += a.x * b.y - b.x * a.y;
    }
    sum.abs() * 0.5
}

fn convex_hull_2d(pts: &[Vec2]) -> Vec<Vec2> {
    let mut sorted = pts.to_vec();
    sorted.sort_by(|a, b| a.x.total_cmp(&b.x).then_with(|| a.y.total_cmp(&b.y)));
    sorted.dedup_by(|a, b| (*a - *b).length_sq() < 1e-4);
    if sorted.len() < 3 {
        return sorted;
    }
    let cross = |o: Vec2, a: Vec2, b: Vec2| (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
    let mut lower: Vec<Vec2> = Vec::with_capacity(sorted.len());
    for &p in &sorted {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 1e-6 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<Vec2> = Vec::with_capacity(sorted.len());
    for &p in sorted.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 1e-6 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Detects rotational `0°` phase reference marks on eccentric cams (bore offset from outer
/// center by `>= 1.0 mm`) and rolled drive shafts (`RolledTube` longitudinal seam tick).
pub fn detect_phase_marks(islands: &mut [UnfoldedIsland]) {
    for isl in islands.iter_mut() {
        isl.phase_marks.clear();
        if isl.is_rolled_tube {
            let mut bb = BBox2::empty();
            for f in &isl.faces {
                for &p in &f.vertices_2d {
                    bb.expand_point(p);
                }
            }
            if bb.is_valid() && bb.width() >= 10.0 && bb.height() >= 6.0 {
                isl.phase_marks.push(PhaseMark {
                    origin: Vec2::new(bb.min.x + 2.0, bb.min.y),
                    dir: Vec2::new(0.0, 1.0),
                    length_mm: (bb.height() * 0.25).clamp(2.5, 6.0),
                    label: "0 deg",
                });
            }
            continue;
        }
        // Eccentric cam disc detection: one outer loop + closed inner cutout bore with offset >= 1.0 mm.
        let loops = trace_cut_boundary_loops(isl);
        if loops.len() < 2 {
            continue;
        }
        let max_idx = loops
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.signed_area.abs().total_cmp(&b.signed_area.abs()))
            .map_or(0, |(i, _)| i);
        let loop_center = |lp: &BoundaryLoop| -> Option<(Vec2, f64)> {
            if !lp.is_closed || lp.edge_indices.len() < 6 {
                return None;
            }
            let mut sum = Vec2::new(0.0, 0.0);
            for &ei in &lp.edge_indices {
                sum += isl.edges[ei].p0;
            }
            let c = sum * (1.0 / lp.edge_indices.len() as f64);
            let mut r_sum = 0.0;
            for &ei in &lp.edge_indices {
                r_sum += (isl.edges[ei].p0 - c).length();
            }
            Some((c, r_sum / lp.edge_indices.len() as f64))
        };
        let Some((outer_c, outer_r)) = loop_center(&loops[max_idx]) else {
            continue;
        };
        let mut r_min = f64::INFINITY;
        let mut r_max = 0.0_f64;
        for &ei in &loops[max_idx].edge_indices {
            let r = (isl.edges[ei].p0 - outer_c).length();
            r_min = r_min.min(r);
            r_max = r_max.max(r);
        }
        // Only treat nearly circular outer discs as eccentric cams (rejects wings, levers, and walls).
        if r_min <= 1e-3 || r_max > r_min * 1.25 {
            continue;
        }
        for (idx, lp) in loops.iter().enumerate() {
            if idx == max_idx {
                continue;
            }
            let Some((hole_c, hole_r)) = loop_center(lp) else {
                continue;
            };
            let off = outer_c - hole_c;
            let ecc = off.length();
            if ecc >= 1.0 && hole_r < outer_r * 0.75 {
                isl.phase_marks.push(PhaseMark {
                    origin: hole_c,
                    dir: off * (1.0 / ecc),
                    length_mm: (outer_r * 0.85).max(ecc + 3.0),
                    label: "0 deg",
                });
            }
        }
    }
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct IslandGroupKey {
    backing: ComponentBacking,
    is_rolled_tube: bool,
    face_count: usize,
    flap_count: usize,
    cutout_count: usize,
    material_id: usize,
    span_hi_q: i64,
    span_lo_q: i64,
    cut_edge_lens_q: Vec<i64>,
}

/// Groups geometrically identical islands into a single representative carrying `quantity = N`
/// and marks copies as `is_grouped_duplicate = true` so packing & export omit redundant copies
/// while keeping every face intact for `.foldcraft` persistence and 3D hover picking.
pub fn compute_island_quantity_groups(islands: &mut [UnfoldedIsland], enabled: bool) {
    for isl in islands.iter_mut() {
        isl.quantity = 1;
        isl.is_grouped_duplicate = false;
    }
    if !enabled || islands.len() < 2 {
        return;
    }

    let sig_of = |isl: &UnfoldedIsland| -> Option<IslandGroupKey> {
        if isl.faces.is_empty() || !isl.footprints.is_empty() {
            return None; // Never hide an island that carries unique assembly footprints.
        }
        let mut bb = BBox2::empty();
        for f in &isl.faces {
            for &p in &f.vertices_2d {
                bb.expand_point(p);
            }
        }
        let w = bb.width();
        let h = bb.height();
        let (hi, lo) = if w >= h { (w, h) } else { (h, w) };
        let q = |v: f64| (v * 4.0).round() as i64; // 0.25 mm bucket tolerance
        let cutout_count = isl.edges.iter().filter(|e| e.is_cutout).count();
        let mut cut_edge_lens_q: Vec<i64> = isl
            .edges
            .iter()
            .filter(|e| e.kind == PatternEdgeKind::Cut)
            .map(|e| q((e.p1 - e.p0).length()))
            .collect();
        cut_edge_lens_q.sort_unstable();
        if cut_edge_lens_q.len() > 64 {
            return None;
        }
        let material_id = isl.faces[0].material_id.unwrap_or(usize::MAX);
        Some(IslandGroupKey {
            backing: isl.backing,
            is_rolled_tube: isl.is_rolled_tube,
            face_count: isl.faces.len(),
            flap_count: isl.flaps.len(),
            cutout_count,
            material_id,
            span_hi_q: q(hi),
            span_lo_q: q(lo),
            cut_edge_lens_q,
        })
    };

    let mut rep_by_sig: BTreeMap<IslandGroupKey, usize> = BTreeMap::new();
    for idx in 0..islands.len() {
        let Some(sig) = sig_of(&islands[idx]) else {
            continue;
        };
        if let Some(&rep_idx) = rep_by_sig.get(&sig) {
            islands[rep_idx].quantity += 1;
            islands[idx].quantity = 0;
            islands[idx].is_grouped_duplicate = true;
        } else {
            rep_by_sig.insert(sig, idx);
        }
    }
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

/// Attaches a single full-length wide roll-overlap glue tab onto a `RolledTube` island's
/// closing longitudinal seam (`y = max_y`, `has_flap = true` on that seam).
pub fn attach_rolled_tube_overlap_flap(island: &mut UnfoldedIsland, config: &FlapConfig) {
    if !island.is_rolled_tube || !config.enabled || config.style == FlapStyle::None {
        return;
    }
    let mut bbox = BBox2::empty();
    for f in &island.faces {
        for &p in &f.vertices_2d {
            bbox.expand_point(p);
        }
    }
    if !bbox.is_valid() {
        return;
    }
    let tol = 0.15;
    let max_y = bbox.max.y;
    let tube_len = bbox.width();
    let circumference = bbox.height();
    if circumference <= 1.0 || tube_len <= 1.0 {
        return;
    }

    let mut seam_edge_indices = Vec::new();
    let mut seam_mesh_edge_id = 0usize;
    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    for (idx, e) in island.edges.iter().enumerate() {
        if e.kind == PatternEdgeKind::Cut
            && !e.is_cutout
            && (e.p0.y - max_y).abs() <= tol
            && (e.p1.y - max_y).abs() <= tol
        {
            seam_edge_indices.push(idx);
            seam_mesh_edge_id = e.mesh_edge_id;
            x_min = x_min.min(e.p0.x).min(e.p1.x);
            x_max = x_max.max(e.p0.x).max(e.p1.x);
        }
    }
    if seam_edge_indices.is_empty() || x_max - x_min <= 0.5 {
        return;
    }

    // Wide roll-overlap tab (1.6× normal flap width, clamped cleanly to 8..14 mm and <= 55% circumference).
    let tab_w = (config.width_mm * 1.6)
        .clamp(8.0, 14.0)
        .min((circumference * 0.55).max(5.0));
    let taper = (tab_w * 0.12).min((x_max - x_min) * 0.12).min(1.5);
    let p0 = Vec2::new(x_min, max_y);
    let p1 = Vec2::new(x_max, max_y);
    let t0 = Vec2::new(x_min + taper, max_y + tab_w);
    let t1 = Vec2::new(x_max - taper, max_y + tab_w);

    for &idx in &seam_edge_indices {
        island.edges[idx].has_flap = true;
    }

    island.flaps.push(GlueFlap {
        edge_index: seam_edge_indices[0],
        mesh_edge_id: seam_mesh_edge_id,
        hinge_kind: PatternEdgeKind::Mountain,
        polygon: [p0, t0, t1, p1],
        color_hint: None,
    });
}

/// Widens all closed interior cutout / hole loops (`is_cutout == true`) outward into the
/// surrounding paper by `clearance_mm` per side (radial clearance for circular bores, parallel
/// miter expansion for rectangular guide slots), with an automatic triangle-inversion guard.
pub fn apply_cutout_clearance_offset(island: &mut UnfoldedIsland, clearance_mm: f64) {
    if !clearance_mm.is_finite() || clearance_mm <= 1e-4 {
        return;
    }
    let loops = trace_cut_boundary_loops(island);
    if loops.len() <= 1 {
        return;
    }

    // Identify inner cutout loops (marked `is_cutout` and closed CW).
    let mut shifts: BTreeMap<(i64, i64), Vec2> = BTreeMap::new();
    for lp in &loops {
        if !lp.is_closed
            || lp.signed_area >= -1e-4
            || lp.edge_indices.len() < 3
            || !lp
                .edge_indices
                .iter()
                .all(|&ei| island.edges.get(ei).is_some_and(|e| e.is_cutout))
        {
            continue;
        }
        let n = lp.edge_indices.len();
        let mut loop_shifts: Vec<((i64, i64), Vec2)> = Vec::with_capacity(n);
        for i in 0..n {
            let prev_e = island.edges[lp.edge_indices[(i + n - 1) % n]];
            let next_e = island.edges[lp.edge_indices[i]];
            let d_prev = (prev_e.p1 - prev_e.p0).normalized();
            let d_next = (next_e.p1 - next_e.p0).normalized();
            let (Some(dp), Some(dn)) = (d_prev, d_next) else {
                continue;
            };
            // On a CW inner hole loop, left normal (-dy, dx) points outward into the paper.
            let n1 = Vec2::new(-dp.y, dp.x);
            let n2 = Vec2::new(-dn.y, dn.x);
            let bisector = n1 + n2;
            let shift = if let Some(b_unit) = bisector.normalized() {
                let denom = b_unit.dot(n1).max(0.5);
                let mag = (clearance_mm / denom).min(clearance_mm * 2.0);
                b_unit * mag
            } else {
                n2 * clearance_mm
            };
            loop_shifts.push((quantize_pt(next_e.p0), shift));
        }

        // Binary-search / scale guard: ensure no incident triangle flips orientation (stays CCW).
        let mut factor = 1.0;
        for _ in 0..6 {
            let mut candidate = BTreeMap::new();
            for &(key, sh) in &loop_shifts {
                candidate.insert(key, sh * factor);
            }
            let valid = island.faces.iter().all(|f| {
                let p0 = f.vertices_2d[0]
                    + candidate
                        .get(&quantize_pt(f.vertices_2d[0]))
                        .copied()
                        .unwrap_or(Vec2::ZERO);
                let p1 = f.vertices_2d[1]
                    + candidate
                        .get(&quantize_pt(f.vertices_2d[1]))
                        .copied()
                        .unwrap_or(Vec2::ZERO);
                let p2 = f.vertices_2d[2]
                    + candidate
                        .get(&quantize_pt(f.vertices_2d[2]))
                        .copied()
                        .unwrap_or(Vec2::ZERO);
                (p1 - p0).perp_dot(p2 - p0) > 1e-5
            });
            if valid {
                for (key, sh) in candidate {
                    shifts.insert(key, sh);
                }
                break;
            }
            factor *= 0.5;
        }
    }

    if shifts.is_empty() {
        return;
    }

    for f in &mut island.faces {
        for p in &mut f.vertices_2d {
            if let Some(&sh) = shifts.get(&quantize_pt(*p)) {
                *p += sh;
            }
        }
    }
    for e in &mut island.edges {
        if let Some(&sh) = shifts.get(&quantize_pt(e.p0)) {
            e.p0 += sh;
        }
        if let Some(&sh) = shifts.get(&quantize_pt(e.p1)) {
            e.p1 += sh;
        }
    }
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
                        is_cardboard_stop: false,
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
                        is_cardboard_stop: false,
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
        component_name: None,
        is_rolled_tube: false,
        backing: ComponentBacking::Paper,
        footprints: Vec::new(),
        phase_marks: Vec::new(),
        quantity: 1,
        is_grouped_duplicate: false,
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

struct TubeShellAnalysis {
    axis: Vec3,
    u: Vec3,
    v: Vec3,
    center_u: f64,
    center_v: f64,
    radius: f64,
    t_min: f64,
    side_faces: Vec<usize>,
    score: f64,
}

#[allow(clippy::too_many_lines)]
fn analyze_tube_shell(mesh: &Mesh, shell_faces: &[usize], scale: f64) -> Option<TubeShellAnalysis> {
    if shell_faces.len() < 16 {
        return None;
    }
    let verts = mesh.vertices();
    let faces = mesh.faces();
    let normals = mesh.face_normals();

    // Cluster face normals (modulo sign) weighted by triangle area to discover candidate cylinder axes.
    let mut clusters: Vec<(Vec3, f64)> = Vec::new();
    let mut total_area = 0.0;
    for &fid in shell_faces {
        let [i0, i1, i2] = faces[fid];
        let area = 0.5 * (verts[i1] - verts[i0]).cross(verts[i2] - verts[i0]).length();
        if area <= 1e-12 {
            continue;
        }
        total_area += area;
        let n = normals[fid];
        let mut matched = false;
        for (axis, w) in &mut clusters {
            let d = axis.dot(n);
            if d.abs() >= 0.985 {
                let aligned = if d >= 0.0 { n } else { -n };
                *axis = (*axis * *w + aligned * area).normalized().unwrap_or(*axis);
                *w += area;
                matched = true;
                break;
            }
        }
        if !matched {
            clusters.push((n, area));
        }
    }
    if total_area <= 1e-12 {
        return None;
    }
    clusters.sort_by(|a, b| b.1.total_cmp(&a.1));

    // Candidate axes: top planar clusters (end caps) + cross products of top side-wall clusters (uncapped tubes).
    let mut candidates: Vec<Vec3> = Vec::new();
    for &(n, _) in clusters.iter().take(6) {
        if !candidates.iter().any(|c| c.dot(n).abs() >= 0.985) {
            candidates.push(n);
        }
    }
    let top_n = clusters.len().min(6);
    for a in 0..top_n {
        for b in (a + 1)..top_n {
            let na = clusters[a].0;
            let nb = clusters[b].0;
            if na.dot(nb).abs() < 0.92
                && let Some(cross) = na.cross(nb).normalized()
                && !candidates.iter().any(|c| c.dot(cross).abs() >= 0.985)
            {
                candidates.push(cross);
            }
        }
    }

    let mut best: Option<TubeShellAnalysis> = None;

    for axis in candidates {
        let (u, v) = tangent_basis(axis);
        let mut side_faces = Vec::new();
        let mut side_area = 0.0;
        let mut other_area = 0.0;
        let mut angle_buckets = [false; 36];

        for &fid in shell_faces {
            let [i0, i1, i2] = faces[fid];
            let area = 0.5 * (verts[i1] - verts[i0]).cross(verts[i2] - verts[i0]).length();
            let d = normals[fid].dot(axis).abs();
            if d <= 0.12 {
                side_faces.push(fid);
                side_area += area;
                let nu = normals[fid].dot(u);
                let nv = normals[fid].dot(v);
                if nu * nu + nv * nv > 1e-8 {
                    let ang = nv.atan2(nu).rem_euclid(std::f64::consts::TAU);
                    let bucket = ((ang / std::f64::consts::TAU) * 36.0).floor() as usize % 36;
                    angle_buckets[bucket] = true;
                }
            } else if d < 0.92 {
                other_area += area;
            }
        }

        let side_ratio = side_area / total_area;
        let other_ratio = other_area / total_area;
        let distinct_dirs = angle_buckets.iter().filter(|&&b| b).count();
        if side_faces.len() < 16 || side_ratio < 0.40 || other_ratio > 0.10 || distinct_dirs < 8 {
            continue;
        }

        let mut u_min = f64::INFINITY;
        let mut u_max = f64::NEG_INFINITY;
        let mut v_min = f64::INFINITY;
        let mut v_max = f64::NEG_INFINITY;
        let mut t_min = f64::INFINITY;
        let mut t_max = f64::NEG_INFINITY;

        for &fid in &side_faces {
            for &vi in &faces[fid] {
                let p = verts[vi];
                let pu = p.dot(u);
                let pv = p.dot(v);
                let pt = p.dot(axis);
                u_min = u_min.min(pu);
                u_max = u_max.max(pu);
                v_min = v_min.min(pv);
                v_max = v_max.max(pv);
                t_min = t_min.min(pt);
                t_max = t_max.max(pt);
            }
        }

        let center_u = f64::midpoint(u_min, u_max);
        let center_v = f64::midpoint(v_min, v_max);
        let mut r_min = f64::INFINITY;
        let mut r_max = 0.0_f64;
        let mut r_sum = 0.0;
        let mut r_cnt = 0usize;
        for &fid in &side_faces {
            for &vi in &faces[fid] {
                let p = verts[vi];
                let du = p.dot(u) - center_u;
                let dv = p.dot(v) - center_v;
                let r = du.hypot(dv);
                r_min = r_min.min(r);
                r_max = r_max.max(r);
                r_sum += r;
                r_cnt += 1;
            }
        }
        if r_cnt == 0 {
            continue;
        }
        let radius = r_sum / (r_cnt as f64);
        let radius_mm = radius * scale;
        let length_mm = (t_max - t_min) * scale;
        if radius_mm < 1.5 || length_mm < radius_mm * 1.2 {
            continue;
        }
        let circularity_err = (r_max - r_min) / radius.max(1e-9);
        if circularity_err > 0.08 {
            continue;
        }

        let score = side_ratio - circularity_err * 2.0;
        if best.as_ref().is_none_or(|prev| score > prev.score) {
            best = Some(TubeShellAnalysis {
                axis,
                u,
                v,
                center_u,
                center_v,
                radius,
                t_min,
                side_faces,
                score,
            });
        }
    }

    best
}

#[allow(clippy::too_many_lines)]
fn build_rolled_tube_island(
    mesh: &Mesh,
    shell_faces: &[usize],
    scale: f64,
    paper_thickness_mm: f64,
) -> Option<UnfoldedIsland> {
    let tube = analyze_tube_shell(mesh, shell_faces, scale)?;
    let verts = mesh.vertices();
    let faces = mesh.faces();
    let side_set: BTreeSet<usize> = tube.side_faces.iter().copied().collect();
    let r_mm = tube.radius * scale;
    // Neutral bending axis radius: outer diameter D rolled from paper of thickness t has neutral
    // circumference pi * (D - t) = 2 * pi * (R - t/2).
    let r_neutral = (r_mm - 0.5 * paper_thickness_mm.max(0.0)).max(r_mm * 0.70);
    let circumference = std::f64::consts::TAU * r_neutral;

    let mut unfolded_faces = Vec::with_capacity(tube.side_faces.len());
    let mut face_raw_pts: Vec<[Vec2; 3]> = Vec::with_capacity(tube.side_faces.len());
    let mut face_flipped: Vec<bool> = Vec::with_capacity(tube.side_faces.len());

    for &fid in &tube.side_faces {
        let [i0, i1, i2] = faces[fid];
        let mut thetas = [0.0; 3];
        let mut xs = [0.0; 3];
        for (k, vi) in [i0, i1, i2].into_iter().enumerate() {
            let p = verts[vi];
            let du = p.dot(tube.u) - tube.center_u;
            let dv = p.dot(tube.v) - tube.center_v;
            thetas[k] = dv.atan2(du).rem_euclid(std::f64::consts::TAU);
            xs[k] = (p.dot(tube.axis) - tube.t_min) * scale;
        }
        let th_min = thetas[0].min(thetas[1]).min(thetas[2]);
        let th_max = thetas[0].max(thetas[1]).max(thetas[2]);
        if th_max - th_min > std::f64::consts::PI {
            for th in &mut thetas {
                if *th < std::f64::consts::PI {
                    *th += std::f64::consts::TAU;
                }
            }
        }
        let q0 = Vec2::new(xs[0], thetas[0] * r_neutral);
        let q1 = Vec2::new(xs[1], thetas[1] * r_neutral);
        let q2 = Vec2::new(xs[2], thetas[2] * r_neutral);
        face_raw_pts.push([q0, q1, q2]);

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

    let mut emitted_interior: BTreeSet<usize> = BTreeSet::new();
    let mut edges: Vec<IslandEdge> = Vec::new();
    let seam_tol = 0.05;

    for (local_idx, &fid) in tube.side_faces.iter().enumerate() {
        let Some(fedges) = mesh.face_edges(fid) else {
            continue;
        };
        let pts = face_raw_pts[local_idx];
        let flipped = face_flipped[local_idx];
        for (slot, eid) in fedges.into_iter().enumerate() {
            let a = pts[slot];
            let b = pts[(slot + 1) % 3];
            let (p0, p1) = if flipped { (b, a) } else { (a, b) };
            let on_seam = (p0.y <= seam_tol && p1.y <= seam_tol)
                || ((p0.y - circumference).abs() <= seam_tol
                    && (p1.y - circumference).abs() <= seam_tol);
            let other_in_side = mesh.edges()[eid]
                .other_face(fid)
                .is_some_and(|nb| side_set.contains(&nb));
            if other_in_side && !on_seam {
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
                        is_cardboard_stop: false,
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
                        is_cardboard_stop: false,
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
        component_name: None,
        is_rolled_tube: true,
        backing: ComponentBacking::Paper,
        footprints: Vec::new(),
        phase_marks: Vec::new(),
        quantity: 1,
        is_grouped_duplicate: false,
    };
    island.normalize_local_origin();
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

    #[test]
    fn detects_and_unrolls_cylindrical_shaft_as_crease_free_rolled_tube_with_overlap_flap() {
        let segs = 20usize;
        let r = 4.0;
        let len = 80.0;
        let mut verts = Vec::new();
        let mut faces = Vec::new();
        for k in 0..segs {
            let ang = std::f64::consts::TAU * (k as f64) / (segs as f64);
            verts.push(Vec3::new(0.0, r * ang.cos(), r * ang.sin()));
        }
        for k in 0..segs {
            let ang = std::f64::consts::TAU * (k as f64) / (segs as f64);
            verts.push(Vec3::new(len, r * ang.cos(), r * ang.sin()));
        }
        let c0 = verts.len();
        verts.push(Vec3::new(0.0, 0.0, 0.0));
        let c1 = verts.len();
        verts.push(Vec3::new(len, 0.0, 0.0));
        for i in 0..segs {
            let j = (i + 1) % segs;
            faces.push([i, segs + i, segs + j]);
            faces.push([i, segs + j, j]);
            faces.push([c0, j, i]);
            faces.push([c1, segs + i, segs + j]);
        }
        let comps = vec!["02_Kurbelwelle".to_string()];
        let fcomps = vec![Some(0); faces.len()];
        let mesh = Mesh::from_indexed_full(verts, faces, Vec::new(), &[], &[], &[], comps, &fcomps)
            .expect("shaft mesh");

        let detected = detect_thin_plate_components(&mesh, 1.0, 2.5);
        assert_eq!(detected.get(&0), Some(&ComponentUnfoldMode::RolledTube));

        let mut islands =
            unfold_thin_plate_component(&mesh, 0, ComponentUnfoldMode::RolledTube, 1.0);
        assert_eq!(islands.len(), 1);
        let tube = &mut islands[0];
        assert!(tube.is_rolled_tube);
        assert_eq!(tube.component_name.as_deref(), Some("02_Kurbelwelle"));
        // Zero longitudinal Mountain/Valley crease lines on smooth rolled barrel!
        assert!(
            tube.edges
                .iter()
                .all(|e| matches!(e.kind, PatternEdgeKind::Flat | PatternEdgeKind::Cut)),
            "rolled tube barrel must be free of internal crease folds"
        );
        let expected_circ = std::f64::consts::TAU * r;
        assert!((tube.local_bbox.width() - len).abs() < 1e-3);
        assert!((tube.local_bbox.height() - expected_circ).abs() < 1e-2);

        attach_rolled_tube_overlap_flap(tube, &FlapConfig::default());
        assert_eq!(tube.flaps.len(), 1, "rolled tube should get one wide roll-overlap flap");
        tube.recompute_local_bbox();
        assert!(
            tube.local_bbox.height() > expected_circ + 7.5,
            "roll-overlap flap should extend beyond circumference"
        );
    }

    #[test]
    fn cutout_clearance_offset_widens_inner_hole_without_inverting_triangles() {
        let plate_hole = make_thin_plate_mesh(1.2, true);
        let mut islands =
            unfold_thin_plate_component(&plate_hole, 0, ComponentUnfoldMode::FlatPlate, 1.0);
        let island = &mut islands[0];

        let hole_bbox = |isl: &UnfoldedIsland| -> BBox2 {
            let mut bb = BBox2::empty();
            for e in &isl.edges {
                if e.is_cutout {
                    bb.expand_point(e.p0);
                    bb.expand_point(e.p1);
                }
            }
            bb
        };

        let before = hole_bbox(island);
        assert!((before.width() - 10.0).abs() < 1e-4);
        assert!((before.height() - 10.0).abs() < 1e-4);

        apply_cutout_clearance_offset(island, 0.35);

        let after = hole_bbox(island);
        assert!(
            (after.width() - 10.70).abs() < 1e-3 && (after.height() - 10.70).abs() < 1e-3,
            "rectangular hole should widen by +2*0.35mm, got {}x{}",
            after.width(),
            after.height()
        );
        assert!(
            island
                .faces
                .iter()
                .all(|f| (f.vertices_2d[1] - f.vertices_2d[0]).perp_dot(f.vertices_2d[2] - f.vertices_2d[0]) > 0.0),
            "all plate triangles must stay positively oriented (CCW)"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn contact_flaps_free_toggle_and_cardboard_sheet_packing_work() {
        // Two touching 1.2 mm perpendicular CAD walls (Floor in XY + Side wall in XZ)
        // meeting along y = 0, x in [0..40].
        let mut verts = Vec::new();
        let mut faces = Vec::new();
        let mut fcomps = Vec::new();
        let push_box = |v: &mut Vec<Vec3>,
                        f: &mut Vec<[usize; 3]>,
                        fc: &mut Vec<Option<usize>>,
                        cid: usize,
                        x0: f64,
                        x1: f64,
                        y0: f64,
                        y1: f64,
                        z0: f64,
                        z1: f64| {
            let b = v.len();
            v.extend([
                Vec3::new(x0, y0, z0),
                Vec3::new(x1, y0, z0),
                Vec3::new(x1, y1, z0),
                Vec3::new(x0, y1, z0),
                Vec3::new(x0, y0, z1),
                Vec3::new(x1, y0, z1),
                Vec3::new(x1, y1, z1),
                Vec3::new(x0, y1, z1),
            ]);
            let quads = [
                [0, 3, 2, 1],
                [4, 5, 6, 7],
                [0, 1, 5, 4],
                [2, 3, 7, 6],
                [3, 0, 4, 7],
                [1, 2, 6, 5],
            ];
            for q in quads {
                f.push([b + q[0], b + q[1], b + q[2]]);
                f.push([b + q[0], b + q[2], b + q[3]]);
                fc.push(Some(cid));
                fc.push(Some(cid));
            }
        };
        push_box(&mut verts, &mut faces, &mut fcomps, 0, 0.0, 40.0, 0.0, 30.0, 0.0, 1.2);
        push_box(&mut verts, &mut faces, &mut fcomps, 1, 0.0, 40.0, 0.0, 1.2, 1.2, 30.0);

        let comps = vec!["Deck".to_string(), "Wall".to_string()];
        let mesh = Mesh::from_indexed_full(verts, faces, Vec::new(), &[], &[], &[], comps, &fcomps)
            .expect("box walls");

        let mut engine = crate::CommandEngine::default();
        engine
            .execute(crate::Command::LoadMesh {
                name: "TwoWalls".to_string(),
                mesh,
            })
            .expect("load");
        engine
            .execute(crate::Command::SetComponentMode {
                component_id: 0,
                mode: ComponentUnfoldMode::FlatPlate,
            })
            .expect("mode 0");
        engine
            .execute(crate::Command::SetComponentMode {
                component_id: 1,
                mode: ComponentUnfoldMode::FlatPlate,
            })
            .expect("mode 1");
        engine
            .execute(crate::Command::SetComponentBacking {
                component_id: 0,
                backing: ComponentBacking::Cardboard15,
            })
            .expect("backing 0");
        engine.execute(crate::Command::UnfoldAll).expect("unfold");

        let pat = engine.document().pattern.as_ref().expect("pattern");
        assert_eq!(pat.islands.len(), 2);
        // Exactly ONE contact flap on the shared 40mm corner joint!
        assert_eq!(
            pat.total_flap_count(),
            1,
            "touching perpendicular CAD walls must receive exactly one 90-deg contact flap"
        );
        // Cardboard-backed Deck (backing=Cardboard15) and Paper Wall must live on SEPARATE A4 sheets!
        let pw = engine.document().config.page_width_mm;
        let col0 = (pat.islands[0].sheet_bbox().min.x / pw).floor() as usize;
        let col1 = (pat.islands[1].sheet_bbox().min.x / pw).floor() as usize;
        assert_ne!(
            col0, col1,
            "paper and cardboard-backed islands must be packed onto separate print pages"
        );

        // 1-click free outer-edge flap toggle adds a manual flap on an unflapped outer edge!
        let free_eid = pat.islands[0]
            .edges
            .iter()
            .find(|e| e.kind == PatternEdgeKind::Cut && !e.has_flap && !e.is_cutout)
            .map(|e| e.mesh_edge_id)
            .expect("free edge");
        engine
            .execute(crate::Command::CycleEdgeFlap(free_eid))
            .expect("add free flap");
        assert_eq!(
            engine
                .document()
                .pattern
                .as_ref()
                .expect("pat")
                .total_flap_count(),
            2
        );
        // Clicking again turns it right back off!
        engine
            .execute(crate::Command::CycleEdgeFlap(free_eid))
            .expect("remove free flap");
        assert_eq!(
            engine
                .document()
                .pattern
                .as_ref()
                .expect("pat")
                .total_flap_count(),
            1
        );
    }

    #[test]
    fn paper_thickness_compensates_rolled_tube_neutral_circumference() {
        let segs = 16usize;
        let r = 4.0;
        let len = 50.0;
        let mut verts = Vec::new();
        let mut faces = Vec::new();
        for k in 0..segs {
            let ang = std::f64::consts::TAU * (k as f64) / (segs as f64);
            verts.push(Vec3::new(0.0, r * ang.cos(), r * ang.sin()));
        }
        for k in 0..segs {
            let ang = std::f64::consts::TAU * (k as f64) / (segs as f64);
            verts.push(Vec3::new(len, r * ang.cos(), r * ang.sin()));
        }
        let c0 = verts.len();
        verts.push(Vec3::new(0.0, 0.0, 0.0));
        let c1 = verts.len();
        verts.push(Vec3::new(len, 0.0, 0.0));
        for i in 0..segs {
            let j = (i + 1) % segs;
            faces.push([i, segs + i, segs + j]);
            faces.push([i, segs + j, j]);
            faces.push([c0, j, i]);
            faces.push([c1, segs + i, segs + j]);
        }
        let comps = vec!["Shaft".to_string()];
        let fcomps = vec![Some(0); faces.len()];
        let mesh = Mesh::from_indexed_full(verts, faces, Vec::new(), &[], &[], &[], comps, &fcomps)
            .expect("shaft");

        let thin = unfold_cad_component_with_paper(&mesh, 0, ComponentUnfoldMode::RolledTube, 1.0, 0.0);
        let thick = unfold_cad_component_with_paper(&mesh, 0, ComponentUnfoldMode::RolledTube, 1.0, 0.30);
        let expected_diff = std::f64::consts::PI * 0.30;
        let actual_diff = thin[0].local_bbox.height() - thick[0].local_bbox.height();
        assert!(
            (actual_diff - expected_diff).abs() < 1e-3,
            "neutral-axis circumference should shrink by pi*t ({expected_diff:.3}), got {actual_diff:.3}"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn cardboard_flap_intelligence_moves_flaps_to_paper_and_marks_stop_joints() {
        let mut verts = Vec::new();
        let mut faces = Vec::new();
        let mut fcomps = Vec::new();
        let push_box = |v: &mut Vec<Vec3>,
                        f: &mut Vec<[usize; 3]>,
                        fc: &mut Vec<Option<usize>>,
                        cid: usize,
                        x0: f64,
                        x1: f64,
                        y0: f64,
                        y1: f64,
                        z0: f64,
                        z1: f64| {
            let b = v.len();
            v.extend([
                Vec3::new(x0, y0, z0),
                Vec3::new(x1, y0, z0),
                Vec3::new(x1, y1, z0),
                Vec3::new(x0, y1, z0),
                Vec3::new(x0, y0, z1),
                Vec3::new(x1, y0, z1),
                Vec3::new(x1, y1, z1),
                Vec3::new(x0, y1, z1),
            ]);
            let quads = [
                [0, 3, 2, 1],
                [4, 5, 6, 7],
                [0, 1, 5, 4],
                [2, 3, 7, 6],
                [3, 0, 4, 7],
                [1, 2, 6, 5],
            ];
            for q in quads {
                f.push([b + q[0], b + q[1], b + q[2]]);
                f.push([b + q[0], b + q[2], b + q[3]]);
                fc.push(Some(cid));
                fc.push(Some(cid));
            }
        };
        push_box(&mut verts, &mut faces, &mut fcomps, 0, 0.0, 40.0, 0.0, 30.0, 0.0, 1.2);
        push_box(&mut verts, &mut faces, &mut fcomps, 1, 0.0, 40.0, 0.0, 1.2, 1.2, 30.0);

        let comps = vec!["Deck".to_string(), "Wall".to_string()];
        let mesh = Mesh::from_indexed_full(verts, faces, Vec::new(), &[], &[], &[], comps, &fcomps)
            .expect("two perpendicular plates");

        // Case 1: Deck = Cardboard15 (lower island id!), Wall = Paper => flap MUST move onto Wall (Paper).
        let mut engine = crate::CommandEngine::default();
        engine
            .execute(crate::Command::LoadMesh {
                name: "CardboardIntel".to_string(),
                mesh,
            })
            .expect("load");
        for cid in [0, 1] {
            engine
                .execute(crate::Command::SetComponentMode {
                    component_id: cid,
                    mode: ComponentUnfoldMode::FlatPlate,
                })
                .expect("mode");
        }
        engine
            .execute(crate::Command::SetComponentBacking {
                component_id: 0,
                backing: ComponentBacking::Cardboard15,
            })
            .expect("backing deck");
        engine.execute(crate::Command::UnfoldAll).expect("unfold");

        let pat = engine.document().pattern.as_ref().expect("pattern");
        let deck_isl = pat
            .islands
            .iter()
            .find(|i| i.component_name.as_deref() == Some("Deck"))
            .expect("deck island");
        let wall_isl = pat
            .islands
            .iter()
            .find(|i| i.component_name.as_deref() == Some("Wall"))
            .expect("wall island");
        assert_eq!(deck_isl.flaps.len(), 0, "cardboard deck must not receive folded glue flap");
        assert_eq!(wall_isl.flaps.len(), 1, "paper wall must receive the shifted glue flap");

        // Case 2: Both Deck and Wall are Cardboard15 => no folded flap, both edges marked stop_joint!
        engine
            .execute(crate::Command::SetComponentBacking {
                component_id: 1,
                backing: ComponentBacking::Cardboard15,
            })
            .expect("backing wall");
        engine.execute(crate::Command::UnfoldAll).expect("unfold both cardboard");
        let pat2 = engine.document().pattern.as_ref().expect("pattern 2");
        assert_eq!(pat2.total_flap_count(), 0, "two cardboard plates must not fold glue flaps");
        let stop_count: usize = pat2
            .islands
            .iter()
            .flat_map(|i| &i.edges)
            .filter(|e| e.is_cardboard_stop)
            .count();
        assert_eq!(stop_count, 2, "both cardboard contact edges must be marked as stop joints");

        // Case 3: Disabling avoid_cardboard_flaps restores the normal 90-deg contact flap.
        let mut cfg = engine.document().config;
        cfg.flaps.avoid_cardboard_flaps = false;
        engine.execute(crate::Command::UpdateConfig(cfg)).expect("disable avoid");
        let pat3 = engine.document().pattern.as_ref().expect("pattern 3");
        assert_eq!(pat3.total_flap_count(), 1, "allowing cardboard flaps must restore contact flap");
        assert_eq!(
            pat3.islands
                .iter()
                .flat_map(|i| &i.edges)
                .filter(|e| e.is_cardboard_stop)
                .count(),
            0
        );
    }

    #[test]
    fn assembly_footprint_projects_standing_pillar_onto_deck() {
        let mut verts = Vec::new();
        let mut faces = Vec::new();
        let mut fcomps = Vec::new();
        let push_box = |v: &mut Vec<Vec3>,
                        f: &mut Vec<[usize; 3]>,
                        fc: &mut Vec<Option<usize>>,
                        cid: usize,
                        lo: Vec3,
                        hi: Vec3| {
            let b = v.len();
            v.extend([
                Vec3::new(lo.x, lo.y, lo.z),
                Vec3::new(hi.x, lo.y, lo.z),
                Vec3::new(hi.x, hi.y, lo.z),
                Vec3::new(lo.x, hi.y, lo.z),
                Vec3::new(lo.x, lo.y, hi.z),
                Vec3::new(hi.x, lo.y, hi.z),
                Vec3::new(hi.x, hi.y, hi.z),
                Vec3::new(lo.x, hi.y, hi.z),
            ]);
            for q in [
                [0, 3, 2, 1],
                [4, 5, 6, 7],
                [0, 1, 5, 4],
                [2, 3, 7, 6],
                [3, 0, 4, 7],
                [1, 2, 6, 5],
            ] {
                f.push([b + q[0], b + q[1], b + q[2]]);
                f.push([b + q[0], b + q[2], b + q[3]]);
                fc.push(Some(cid));
                fc.push(Some(cid));
            }
        };
        push_box(
            &mut verts,
            &mut faces,
            &mut fcomps,
            0,
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(60.0, 40.0, 1.5),
        );
        push_box(
            &mut verts,
            &mut faces,
            &mut fcomps,
            1,
            Vec3::new(20.0, 15.0, 1.5),
            Vec3::new(30.0, 25.0, 30.0),
        );
        let mesh = Mesh::from_indexed_full(
            verts,
            faces,
            Vec::new(),
            &[],
            &[],
            &[],
            vec!["Deck".to_string(), "Pillar".to_string()],
            &fcomps,
        )
        .expect("deck+pillar");

        let mut engine = crate::CommandEngine::default();
        engine
            .execute(crate::Command::LoadMesh {
                name: "FootprintTest".to_string(),
                mesh,
            })
            .expect("load");
        engine
            .execute(crate::Command::SetComponentMode {
                component_id: 0,
                mode: ComponentUnfoldMode::FlatPlate,
            })
            .expect("deck plate");
        engine.execute(crate::Command::UnfoldAll).expect("unfold");

        let pat = engine.document().pattern.as_ref().expect("pattern");
        let deck = pat
            .islands
            .iter()
            .find(|i| i.component_name.as_deref() == Some("Deck"))
            .expect("deck island");
        assert_eq!(deck.footprints.len(), 1, "pillar footprint must be projected onto deck");
        assert_eq!(deck.footprints[0].label, "Pillar");
        let area = polygon_area_abs(&deck.footprints[0].polyline);
        assert!((area - 100.0).abs() < 1.0, "expected ~100 mm² footprint, got {area:.2}");
    }

    #[test]
    fn eccentric_cam_phase_mark_points_toward_high_point() {
        let segs = 20usize;
        let r_out = 14.5;
        let r_in = 4.0;
        let ecc = 4.5;
        let mut verts = Vec::new();
        let mut faces = Vec::new();
        for z in [0.0, 1.5] {
            for k in 0..segs {
                let a = std::f64::consts::TAU * (k as f64) / (segs as f64);
                verts.push(Vec3::new(ecc + r_out * a.cos(), r_out * a.sin(), z));
            }
            for k in 0..segs {
                let a = std::f64::consts::TAU * (k as f64) / (segs as f64);
                verts.push(Vec3::new(r_in * a.cos(), r_in * a.sin(), z));
            }
        }
        let ob = 0;
        let ib = segs;
        let ot = segs * 2;
        let it = segs * 3;
        for i in 0..segs {
            let j = (i + 1) % segs;
            faces.push([ob + i, ob + j, ot + j]);
            faces.push([ob + i, ot + j, ot + i]);
            faces.push([ib + i, it + i, it + j]);
            faces.push([ib + i, it + j, ib + j]);
            faces.push([ot + i, ot + j, it + j]);
            faces.push([ot + i, it + j, it + i]);
            faces.push([ob + i, ib + i, ib + j]);
            faces.push([ob + i, ib + j, ob + j]);
        }
        let fcomps = vec![Some(0); faces.len()];
        let mesh = Mesh::from_indexed_full(
            verts,
            faces,
            Vec::new(),
            &[],
            &[],
            &[],
            vec!["Cam".to_string()],
            &fcomps,
        )
        .expect("cam");
        let mut islands = unfold_thin_plate_component(&mesh, 0, ComponentUnfoldMode::FlatPlate, 1.0);
        detect_phase_marks(&mut islands);
        assert_eq!(islands[0].phase_marks.len(), 1, "eccentric cam must receive a 0 deg phase mark");
        assert_eq!(islands[0].phase_marks[0].label, "0 deg");
    }

    #[test]
    fn washer_generator_and_quantity_grouping_work_end_to_end() {
        let mut engine = crate::CommandEngine::default();
        engine
            .execute(crate::Command::AddWasher {
                outer_diam_mm: 15.0,
                inner_diam_mm: 8.4,
                thickness_mm: 1.5,
                count: 4,
                segments: 16,
            })
            .expect("add washers");

        let pat = engine.document().pattern.as_ref().expect("pattern");
        assert_eq!(pat.islands.len(), 4);
        assert!(
            pat.islands
                .iter()
                .all(|i| i.backing == ComponentBacking::Cardboard15),
            "1.5 mm washer must auto-select K1.5 backing"
        );
        assert!(
            pat.islands
                .iter()
                .all(|i| i.edges.iter().any(|e| e.is_cutout)),
            "washer inner bore must be marked is_cutout"
        );

        let mut cfg = engine.document().config;
        cfg.group_identical_islands = true;
        engine.execute(crate::Command::UpdateConfig(cfg)).expect("group");

        let pat2 = engine.document().pattern.as_ref().expect("grouped pattern");
        let visible: Vec<_> = pat2
            .islands
            .iter()
            .filter(|i| !i.is_grouped_duplicate)
            .collect();
        assert_eq!(visible.len(), 1, "4 identical washers must collapse to 1 visible island");
        assert_eq!(visible[0].quantity, 4);
        assert_eq!(visible[0].quantity_badge().as_deref(), Some("x4"));
    }
}
