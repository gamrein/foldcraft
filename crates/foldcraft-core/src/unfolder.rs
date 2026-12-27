use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet};

use foldcraft_math::{
    BBox2, Transform2D, Vec2, place_root_triangle, triangles_strictly_overlap,
    unfold_adjacent_triangle,
};

use crate::flaps::{FlapConfig, FlapPlacement, GlueFlap};
use crate::mesh::classify_fold;
use crate::{FoldKind, Mesh};

/// Line style / semantic role of an edge in a 2D unfolded pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PatternEdgeKind {
    /// Exterior cut boundary (either a mesh boundary or a cut seam between islands).
    Cut,
    /// Interior convex fold line (Bergfalte).
    Mountain,
    /// Interior concave fold line (Talfalte).
    Valley,
    /// Interior coplanar / flat seam (often hidden when printing).
    Flat,
}

/// Unfolding algorithm strategy controlling island topology (compact trees vs. linear strips/rings).
#[must_use]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UnfoldStrategy {
    /// Classic minimum-cut spanning tree producing compact, minimal-island layouts.
    #[default]
    Compact,
    /// Linear non-branching strips (ideal for straight ruler cuts and one-sided glue flaps).
    Strips,
    /// Horizontal ring strips sliced along the 3D Z axis (height bands, bottom-to-top).
    RingsZ,
    /// Ring strips sliced along the 3D Y axis (depth bands).
    RingsY,
    /// Ring strips sliced along the 3D X axis (width bands).
    RingsX,
}

impl UnfoldStrategy {
    pub const ALL: [Self; 5] = [
        Self::Compact,
        Self::Strips,
        Self::RingsZ,
        Self::RingsY,
        Self::RingsX,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Compact => "Standard (Kompakt)",
            Self::Strips => "Streifen (Linear)",
            Self::RingsZ => "Ringe Z (Horizontal)",
            Self::RingsY => "Ringe Y (Tiefe)",
            Self::RingsX => "Ringe X (Breite)",
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Compact => "compact",
            Self::Strips => "strips",
            Self::RingsZ => "rings-z",
            Self::RingsY => "rings-y",
            Self::RingsX => "rings-x",
        }
    }

    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "compact" | "standard" => Some(Self::Compact),
            "strips" | "strip" | "streifen" => Some(Self::Strips),
            "rings-z" | "rings_z" | "ringsz" | "rings" => Some(Self::RingsZ),
            "rings-y" | "rings_y" | "ringsy" => Some(Self::RingsY),
            "rings-x" | "rings_x" | "ringsx" => Some(Self::RingsX),
            _ => None,
        }
    }

    pub const fn is_strip_like(self) -> bool {
        !matches!(self, Self::Compact)
    }

    pub const fn ring_axis(self) -> Option<foldcraft_math::Vec3> {
        match self {
            Self::RingsZ => Some(foldcraft_math::Vec3::new(0.0, 0.0, 1.0)),
            Self::RingsY => Some(foldcraft_math::Vec3::new(0.0, 1.0, 0.0)),
            Self::RingsX => Some(foldcraft_math::Vec3::new(1.0, 0.0, 0.0)),
            Self::Compact | Self::Strips => None,
        }
    }
}

/// Configuration controlling unfolding scale, fold thresholds, glue flaps, and sheet layout.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UnfoldConfig {
    /// Millimeters per 3D model unit.
    pub scale: f64,
    /// Dihedral angles with `|angle| <= threshold` are classified as `Flat`.
    pub flat_angle_threshold_deg: f64,
    /// Minimum spacing between packed islands on the 2D sheet in millimeters.
    pub island_spacing_mm: f64,
    /// Target page width in millimeters (default A4: 210 mm).
    pub page_width_mm: f64,
    /// Target page height in millimeters (default A4: 297 mm).
    pub page_height_mm: f64,
    /// Printable margin on all page sides in millimeters.
    pub page_margin_mm: f64,
    /// Minimum strict overlap depth (in mm) treated as a triangle collision.
    pub overlap_epsilon_mm: f64,
    /// Outward texture bleed margin beyond cut edges (in mm) when exporting textured sheets.
    pub texture_bleed_mm: f64,
    /// Unfolding strategy (Compact spanning tree vs. linear Strips or axis Rings).
    pub strategy: UnfoldStrategy,
    /// Maximum allowed 2D bend ("Knick") angle in degrees along a strip/ring (default 25°).
    pub strip_max_bend_deg: f64,
    /// Minimum target strip ribbon width in mm: narrower adjacent parallel strips are automatically
    /// merged side-by-side (and split at strong knee bends if needed) up to this width (`0.0` = off, default `8.0`).
    pub min_strip_width_mm: f64,
    /// Maximum bounding span (mm) for automatically attaching small detail islands onto adjacent
    /// larger islands without overlap (`0.0` = off, default `25.0`).
    pub small_island_max_mm: f64,
    /// Maximum logical cell count (quads/triangles) eligible for automatic small-island attachment
    /// (`0` = off, default `12`).
    pub small_island_max_cells: usize,
    /// When true, rotate each unfolded island horizontally along its longest bounding axis before flap generation.
    pub auto_align_islands: bool,
    /// Glue flap (Klebelaschen) settings.
    pub flaps: FlapConfig,
    /// Optional radial/per-side clearance expansion (mm) applied to interior cutout/hole loops
    /// (`is_cutout`) to prevent tight paper axles/slots from binding (default `0.0`).
    pub cutout_clearance_mm: f64,
    /// Physical paper/cardstock thickness in millimeters (default `0.25` mm ≈ 200 g/m²).
    /// Used for rolled-tube neutral-axis circumference compensation and sheet headers.
    pub paper_thickness_mm: f64,
    /// When true, pack cardboard-backed components onto separate print sheets grouped by board
    /// thickness so an entire sheet can be spray-mounted onto greyboard before cutting (default `true`).
    pub separate_backing_sheets: bool,
    /// When true, group geometrically identical parts into one representative carrying a `×N`
    /// quantity badge on the print sheet (default `false`).
    pub group_identical_islands: bool,
}

impl Default for UnfoldConfig {
    fn default() -> Self {
        Self {
            scale: 1.0,
            flat_angle_threshold_deg: Mesh::DEFAULT_FLAT_THRESHOLD_DEG,
            island_spacing_mm: 8.0,
            page_width_mm: 210.0,
            page_height_mm: 297.0,
            page_margin_mm: 12.0,
            overlap_epsilon_mm: 1e-3,
            texture_bleed_mm: 0.0,
            strategy: UnfoldStrategy::Compact,
            strip_max_bend_deg: 25.0,
            min_strip_width_mm: 8.0,
            small_island_max_mm: 25.0,
            small_island_max_cells: 12,
            auto_align_islands: true,
            flaps: FlapConfig::default(),
            cutout_clearance_mm: 0.0,
            paper_thickness_mm: 0.25,
            separate_backing_sheets: true,
            group_identical_islands: false,
        }
    }
}

/// A single 3D triangle projected into an island's local 2D coordinate frame (in mm).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UnfoldedFace {
    pub face_id: usize,
    /// Local 2D coordinates in millimeters corresponding to `mesh.faces()[face_id]`.
    pub vertices_2d: [Vec2; 3],
    /// Optional material index into `mesh.materials()`.
    pub material_id: Option<usize>,
    /// Optional Wavefront OBJ UV coordinates corresponding to `vertices_2d`.
    pub uvs: Option<[Vec2; 3]>,
}

/// A 2D edge segment within an unfolded island (in island-local millimeters).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IslandEdge {
    pub mesh_edge_id: usize,
    pub p0: Vec2,
    pub p1: Vec2,
    pub kind: PatternEdgeKind,
    pub dihedral_angle_rad: f64,
    /// Sequential matching cut-pair number (`1, 2, ...`) shared by two matching cut edges.
    pub pair_id: Option<usize>,
    /// True when a glue flap is attached to this cut edge (making the base segment a fold hinge).
    pub has_flap: bool,
    /// True when this cut edge belongs to an interior hole / cutout (e.g. axle bore or guide slot).
    pub is_cutout: bool,
    /// True when this cut edge is a cardboard-to-cardboard stop/butt joint (no foldable glue flap).
    pub is_cardboard_stop: bool,
}

/// A connected, non-overlapping 2D papercraft island (part/shell) with optional glue flaps.
#[derive(Debug, Clone, PartialEq)]
pub struct UnfoldedIsland {
    pub id: usize,
    pub faces: Vec<UnfoldedFace>,
    pub edges: Vec<IslandEdge>,
    pub flaps: Vec<GlueFlap>,
    pub local_bbox: BBox2,
    pub transform: Transform2D,
    /// Optional CAD / Blender component name associated with this island's faces.
    pub component_name: Option<String>,
    /// True when this island was unrolled via `ComponentUnfoldMode::RolledTube` (uses a single wide roll-overlap tab).
    pub is_rolled_tube: bool,
    /// Optional cardboard lamination backing (`Paper`, `Cardboard10`, `Cardboard15`, `Cardboard20`).
    pub backing: crate::ComponentBacking,
    /// Dashed assembly footprint outlines of other CAD components resting flush on this plate.
    pub footprints: Vec<crate::FootprintGuide>,
    /// Rotational `0°` phase alignment marks on eccentric cams and rolled drive shafts.
    pub phase_marks: Vec<crate::PhaseMark>,
    /// Number of copies represented when identical parts are grouped (`1` normally, `0` on hidden copies).
    pub quantity: usize,
    /// True when this island is omitted from packing/export because an identical representative carries its count.
    pub is_grouped_duplicate: bool,
}

impl UnfoldedIsland {
    /// Returns an ASCII-safe quantity badge (`"x2"`, `"x4"`, ...) when grouped copies > 1.
    #[must_use]
    pub fn quantity_badge(&self) -> Option<String> {
        (self.quantity > 1 && !self.is_grouped_duplicate).then(|| format!("x{}", self.quantity))
    }

    /// Formats the optional island label from its 1-based `#id` and/or CAD `component_name`.
    #[must_use]
    pub fn display_label(&self, show_id: bool, show_component_name: bool) -> Option<String> {
        let cname = show_component_name
            .then_some(self.component_name.as_deref())
            .flatten()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        match (show_id, cname) {
            (true, Some(name)) => Some(format!("#{} {name}", self.id + 1)),
            (true, None) => Some(format!("#{}", self.id + 1)),
            (false, Some(name)) => Some(name.to_string()),
            (false, None) => None,
        }
    }
    /// Transforms an island-local 2D point into 2D sheet coordinates (mm).
    pub fn to_sheet(&self, local_pt: Vec2) -> Vec2 {
        self.transform.apply(local_pt)
    }

    /// Recomputes `local_bbox` across all face vertices and glue flap vertices.
    pub fn recompute_local_bbox(&mut self) {
        let mut bbox = BBox2::empty();
        for f in &self.faces {
            for &p in &f.vertices_2d {
                bbox.expand_point(p);
            }
        }
        for flap in &self.flaps {
            for &p in &flap.polygon {
                bbox.expand_point(p);
            }
        }
        self.local_bbox = bbox;
    }

    /// Shifts all island-local geometry so `local_bbox.min == (0, 0)`.
    pub fn normalize_local_origin(&mut self) {
        self.recompute_local_bbox();
        if !self.local_bbox.is_valid() {
            return;
        }
        let origin = self.local_bbox.min;
        if origin.length_sq() <= 1e-18 {
            return;
        }
        for f in &mut self.faces {
            for p in &mut f.vertices_2d {
                *p -= origin;
            }
        }
        for e in &mut self.edges {
            e.p0 -= origin;
            e.p1 -= origin;
        }
        for flap in &mut self.flaps {
            for p in &mut flap.polygon {
                *p -= origin;
            }
        }
        for fp in &mut self.footprints {
            for p in &mut fp.polyline {
                *p -= origin;
            }
        }
        for pm in &mut self.phase_marks {
            pm.origin -= origin;
        }
        self.recompute_local_bbox();
    }

    /// Computes the axis-aligned bounding box of this island (including glue flaps) in sheet mm.
    pub fn sheet_bbox(&self) -> BBox2 {
        let mut bbox = BBox2::empty();
        for f in &self.faces {
            for &p in &f.vertices_2d {
                bbox.expand_point(self.to_sheet(p));
            }
        }
        for flap in &self.flaps {
            for &p in &flap.polygon {
                bbox.expand_point(self.to_sheet(p));
            }
        }
        bbox
    }

    /// Computes the bounding box of face geometry only (excluding glue flaps) in sheet mm.
    pub fn faces_sheet_bbox(&self) -> BBox2 {
        let mut bbox = BBox2::empty();
        for f in &self.faces {
            for &p in &f.vertices_2d {
                bbox.expand_point(self.to_sheet(p));
            }
        }
        bbox
    }

    /// Returns a face's 3 vertices transformed into 2D sheet coordinates (mm).
    pub fn face_sheet_vertices(&self, face: &UnfoldedFace) -> [Vec2; 3] {
        [
            self.to_sheet(face.vertices_2d[0]),
            self.to_sheet(face.vertices_2d[1]),
            self.to_sheet(face.vertices_2d[2]),
        ]
    }

    /// Rotates this island around its current sheet-space center by `delta_rad`.
    pub fn rotate_around_center(&mut self, delta_rad: f64) {
        let center_before = self.sheet_bbox().center();
        self.transform.rotation_rad += delta_rad;
        let center_after = self.sheet_bbox().center();
        self.transform.translation += center_before - center_after;
    }

    /// Rotates island-local geometry to its minimum-area horizontal bounding box (`width >= height`).
    ///
    /// Aligning strips along their longest straight cut edge makes ruler cutting easier,
    /// packs tighter across pages, and allows one-sided glue flap rules (`Top` / `Bottom`)
    /// to place all flaps consistently along one long edge of each strip.
    pub fn align_to_longest_axis(&mut self) {
        if self.faces.is_empty() {
            return;
        }
        let mut seen_bucket = [false; 91];
        let mut candidate_angles: Vec<f64> = Vec::with_capacity(32);
        let mut push_angle = |raw: f64| {
            let norm = raw.rem_euclid(std::f64::consts::FRAC_PI_2);
            let bucket = ((norm / std::f64::consts::FRAC_PI_2) * 90.0).round() as usize;
            let b = bucket.min(90);
            if !seen_bucket[b] {
                seen_bucket[b] = true;
                candidate_angles.push(raw);
            }
        };
        push_angle(0.0);
        let mut added_cut = false;
        for e in &self.edges {
            if e.kind == PatternEdgeKind::Cut {
                let d = e.p1 - e.p0;
                if d.length_sq() > 1e-10 {
                    push_angle(-d.y.atan2(d.x));
                    added_cut = true;
                }
            }
        }
        if !added_cut {
            for e in &self.edges {
                let d = e.p1 - e.p0;
                if d.length_sq() > 1e-10 {
                    push_angle(-d.y.atan2(d.x));
                }
            }
        }

        let mut best_angle = 0.0_f64;
        let mut best_area = f64::INFINITY;
        let mut best_height = f64::INFINITY;

        for raw_theta in candidate_angles {
            let mut min_x = f64::INFINITY;
            let mut max_x = f64::NEG_INFINITY;
            let mut min_y = f64::INFINITY;
            let mut max_y = f64::NEG_INFINITY;
            let (sin_t, cos_t) = raw_theta.sin_cos();

            for f in &self.faces {
                for &p in &f.vertices_2d {
                    let rx = p.x * cos_t - p.y * sin_t;
                    let ry = p.x * sin_t + p.y * cos_t;
                    min_x = min_x.min(rx);
                    max_x = max_x.max(rx);
                    min_y = min_y.min(ry);
                    max_y = max_y.max(ry);
                }
            }

            let mut w = (max_x - min_x).max(0.0);
            let mut h = (max_y - min_y).max(0.0);
            let mut theta = raw_theta;
            if h > w + 1e-6 {
                std::mem::swap(&mut w, &mut h);
                theta += std::f64::consts::FRAC_PI_2;
            }
            let area = w * h;
            if area + 1e-4 < best_area || ((area - best_area).abs() <= 1e-4 && h < best_height) {
                best_area = area;
                best_height = h;
                best_angle = theta;
            }
        }

        if best_angle.abs() > 1e-9 {
            for f in &mut self.faces {
                for p in &mut f.vertices_2d {
                    *p = p.rotate(best_angle);
                }
            }
            for e in &mut self.edges {
                e.p0 = e.p0.rotate(best_angle);
                e.p1 = e.p1.rotate(best_angle);
            }
            for flap in &mut self.flaps {
                for p in &mut flap.polygon {
                    *p = p.rotate(best_angle);
                }
            }
        }
        self.normalize_local_origin();
    }

    /// Returns whether any two faces within this island strictly overlap in 2D.
    pub fn has_internal_overlap(&self, eps_mm: f64) -> bool {
        for i in 0..self.faces.len() {
            for j in (i + 1)..self.faces.len() {
                if triangles_strictly_overlap(
                    self.faces[i].vertices_2d,
                    self.faces[j].vertices_2d,
                    eps_mm,
                ) {
                    return true;
                }
            }
        }
        false
    }
}

/// Complete result of unfolding a 3D mesh into packed 2D islands with glue flaps.
#[derive(Debug, Clone, PartialEq)]
pub struct UnfoldedPattern {
    pub islands: Vec<UnfoldedIsland>,
    pub joined_edges: BTreeSet<usize>,
    pub cut_edges: BTreeSet<usize>,
    pub sheet_bbox: BBox2,
}

impl UnfoldedPattern {
    pub fn total_face_count(&self) -> usize {
        self.islands.iter().map(|i| i.faces.len()).sum()
    }

    pub fn total_flap_count(&self) -> usize {
        self.islands.iter().map(|i| i.flaps.len()).sum()
    }

    pub fn recompute_sheet_bbox(&mut self) {
        let mut bbox = BBox2::empty();
        for island in &self.islands {
            if island.is_grouped_duplicate {
                continue;
            }
            bbox.expand_box(island.sheet_bbox());
        }
        self.sheet_bbox = bbox;
    }

    /// Returns the set of island IDs that strictly overlap with at least one other island on the 2D sheet.
    pub fn overlapping_islands(&self, eps_mm: f64) -> BTreeSet<usize> {
        let mut overlapping = BTreeSet::new();
        let bboxes: Vec<BBox2> = self.islands.iter().map(UnfoldedIsland::sheet_bbox).collect();

        for i in 0..self.islands.len() {
            for j in (i + 1)..self.islands.len() {
                if !bboxes[i].intersects(bboxes[j], eps_mm) {
                    continue;
                }
                if islands_strictly_overlap(&self.islands[i], &self.islands[j], eps_mm) {
                    overlapping.insert(self.islands[i].id);
                    overlapping.insert(self.islands[j].id);
                }
            }
        }
        overlapping
    }

    /// Returns the set of island IDs that cross a page margin or lie outside valid sheet coordinates.
    pub fn out_of_margin_islands(&self, config: &UnfoldConfig) -> BTreeSet<usize> {
        let pw = config.page_width_mm.max(20.0);
        let ph = config.page_height_mm.max(20.0);
        let margin = config.page_margin_mm.clamp(0.0, pw.min(ph) * 0.4);
        let mut flagged = BTreeSet::new();

        for island in &self.islands {
            let b = island.sheet_bbox();
            if !b.is_valid() {
                continue;
            }
            if b.min.x < margin - 1e-3 || b.min.y < margin - 1e-3 {
                flagged.insert(island.id);
                continue;
            }
            let col_min = (b.min.x / pw).floor();
            let col_max = (b.max.x / pw).floor();
            let row_min = (b.min.y / ph).floor();
            let row_max = (b.max.y / ph).floor();
            if (col_min - col_max).abs() > 0.5 || (row_min - row_max).abs() > 0.5 {
                flagged.insert(island.id);
                continue;
            }
            let local_min_x = b.min.x - col_min * pw;
            let local_max_x = b.max.x - col_min * pw;
            let local_min_y = b.min.y - row_min * ph;
            let local_max_y = b.max.y - row_min * ph;
            if local_min_x < margin - 1e-3
                || local_max_x > pw - margin + 1e-3
                || local_min_y < margin - 1e-3
                || local_max_y > ph - margin + 1e-3
            {
                flagged.insert(island.id);
            }
        }
        flagged
    }
}

fn islands_strictly_overlap(a: &UnfoldedIsland, b: &UnfoldedIsland, eps_mm: f64) -> bool {
    for fa in &a.faces {
        let ta = a.face_sheet_vertices(fa);
        for fb in &b.faces {
            let tb = b.face_sheet_vertices(fb);
            if triangles_strictly_overlap(ta, tb, eps_mm) {
                return true;
            }
        }
    }
    false
}

#[derive(Debug, Clone, Copy)]
struct CandidateEdge {
    priority: f64,
    edge_id: usize,
    from_face: usize,
    to_face: usize,
}

impl PartialEq for CandidateEdge {
    fn eq(&self, other: &Self) -> bool {
        self.edge_id == other.edge_id
            && self.from_face == other.from_face
            && self.to_face == other.to_face
    }
}

impl Eq for CandidateEdge {}

impl PartialOrd for CandidateEdge {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for CandidateEdge {
    fn cmp(&self, other: &Self) -> Ordering {
        self.priority
            .total_cmp(&other.priority)
            .then_with(|| other.edge_id.cmp(&self.edge_id))
    }
}

/// A logical 4-sided quad composed of two triangles sharing an internal diagonal edge.
///
/// `outer_edges` are stored in consistent cyclic CCW order around the quad perimeter so
/// opposite edges are always `(0 <-> 2)` (axis 0) and `(1 <-> 3)` (axis 1).
#[derive(Debug, Clone)]
struct QuadCell {
    faces: [usize; 2],
    diag_edge: usize,
    outer_edges: [usize; 4],
    /// Face ID (`faces[0]` or `faces[1]`) incident to each `outer_edges[slot]`.
    outer_edge_face: [usize; 4],
}

impl QuadCell {
    fn slot_of_edge(&self, edge_id: usize) -> Option<usize> {
        self.outer_edges.iter().position(|&e| e == edge_id)
    }
}

/// Recovered quad-grid topology (from explicit OBJ quads plus geometric quad-pairing fallback)
/// together with per-face logical cell IDs (`cell_of`).
#[derive(Debug, Clone)]
struct QuadTopology {
    quads: Vec<QuadCell>,
    face_to_quad: Vec<Option<usize>>,
    cell_of: Vec<usize>,
}

fn corner_angle_3d(
    prev: foldcraft_math::Vec3,
    cur: foldcraft_math::Vec3,
    next: foldcraft_math::Vec3,
) -> Option<f64> {
    let a = (prev - cur).normalized()?;
    let b = (next - cur).normalized()?;
    Some(a.dot(b).clamp(-1.0, 1.0).acos())
}

/// Attempts to assemble two adjacent triangles `(fa, fb)` sharing `diag_eid` into an ordered
/// 4-edge CCW `QuadCell`, also returning the 4 perimeter vertex indices `[u, w_b, v, w_a]`.
fn try_build_quad_cell(
    mesh: &Mesh,
    fa: usize,
    fb: usize,
    diag_eid: usize,
) -> Option<(QuadCell, [usize; 4])> {
    let tri_a = mesh.faces()[fa];
    let edges_a = mesh.face_edges(fa)?;
    let slot_a = edges_a.iter().position(|&e| e == diag_eid)?;
    let u = tri_a[slot_a];
    let v = tri_a[(slot_a + 1) % 3];
    let w_a = tri_a[(slot_a + 2) % 3];
    let e_vw_a = edges_a[(slot_a + 1) % 3];
    let e_wa_u = edges_a[(slot_a + 2) % 3];

    let tri_b = mesh.faces()[fb];
    let edges_b = mesh.face_edges(fb)?;
    let slot_b = edges_b.iter().position(|&e| e == diag_eid)?;
    let b0 = tri_b[slot_b];
    let b1 = tri_b[(slot_b + 1) % 3];
    let w_b = tri_b[(slot_b + 2) % 3];

    if w_a == w_b || w_a == u || w_a == v || w_b == u || w_b == v {
        return None;
    }

    let eb_next = edges_b[(slot_b + 1) % 3]; // b1 -> w_b
    let eb_prev = edges_b[(slot_b + 2) % 3]; // w_b -> b0
    let (e_u_wb, e_wb_v) = if b1 == u && b0 == v {
        (eb_next, eb_prev)
    } else if b0 == u && b1 == v {
        (eb_prev, eb_next)
    } else {
        return None;
    };

    let outer_edges = [e_u_wb, e_wb_v, e_vw_a, e_wa_u];
    // All 4 outer edges must be distinct and not equal to the internal diagonal.
    for i in 0..4 {
        if outer_edges[i] == diag_eid {
            return None;
        }
        for j in (i + 1)..4 {
            if outer_edges[i] == outer_edges[j] {
                return None;
            }
        }
    }

    Some((
        QuadCell {
            faces: [fa, fb],
            diag_edge: diag_eid,
            outer_edges,
            outer_edge_face: [fb, fb, fa, fa],
        },
        [u, w_b, v, w_a],
    ))
}

/// Evaluates whether interior edge `eid` is geometrically the internal diagonal of a quad
/// (for pre-triangulated STL/OBJ meshes without explicit quad metadata), returning a pairing score.
fn score_geometric_quad_edge(mesh: &Mesh, eid: usize, flat_threshold_rad: f64) -> Option<f64> {
    let edge = &mesh.edges()[eid];
    let fa = edge.face_a;
    let fb = edge.face_b?;
    let dihedral = edge.dihedral_angle_rad.abs();
    let max_curved_quad_rad = 24.0_f64.to_radians().max(flat_threshold_rad);
    if dihedral > max_curved_quad_rad {
        return None;
    }
    let is_flat = dihedral <= flat_threshold_rad;
    if !is_flat && mesh.face_material_index(fa) != mesh.face_material_index(fb) {
        return None;
    }

    let (_, [v0, v1, v2, v3]) = try_build_quad_cell(mesh, fa, fb, eid)?;
    let na = mesh.face_normals()[fa];
    let nb = mesh.face_normals()[fb];
    let min_dot = max_curved_quad_rad.cos().min(0.90);
    if na.dot(nb) < min_dot {
        return None;
    }
    let avg_n = (na + nb).normalized()?;

    let verts = mesh.vertices();
    let p = [verts[v0], verts[v1], verts[v2], verts[v3]];
    let s = [p[1] - p[0], p[2] - p[1], p[3] - p[2], p[0] - p[3]];

    // Strictly convex quad in the mean tangent plane.
    for i in 0..4 {
        let next = (i + 1) % 4;
        if s[i].cross(s[next]).dot(avg_n) <= 1e-10 {
            return None;
        }
    }

    let ang = [
        corner_angle_3d(p[3], p[0], p[1])?, // at u (diagonal endpoint)
        corner_angle_3d(p[0], p[1], p[2])?, // at w_b (opposite diagonal)
        corner_angle_3d(p[1], p[2], p[3])?, // at v (diagonal endpoint)
        corner_angle_3d(p[2], p[3], p[0])?, // at w_a (opposite diagonal)
    ];

    let (min_corner, max_corner) = if is_flat {
        (20.0_f64.to_radians(), 160.0_f64.to_radians())
    } else {
        (35.0_f64.to_radians(), 145.0_f64.to_radians())
    };
    if ang.iter().any(|&a| a < min_corner || a > max_corner) {
        return None;
    }
    // On a curved quad, the two corners facing the diagonal should be roughly right/obtuse (>= 62°).
    if !is_flat && (ang[1] < 62.0_f64.to_radians() || ang[3] < 62.0_f64.to_radians()) {
        return None;
    }

    let lengths = [s[0].length(), s[1].length(), s[2].length(), s[3].length()];
    let avg_outer = 0.25 * (lengths[0] + lengths[1] + lengths[2] + lengths[3]);
    let max_outer = lengths[0].max(lengths[1]).max(lengths[2]).max(lengths[3]);
    if avg_outer <= 1e-9 {
        return None;
    }
    let diag_ratio = edge.length / avg_outer;
    // A true quad diagonal is strictly longer than the average perimeter edge (sqrt(2) ≈ 1.41 for squares,
    // > 1.12 for tapered quads), whereas shared edges between adjacent quads in a grid have ratio < 1.0.
    if diag_ratio < 1.08 {
        return None;
    }
    if !is_flat && edge.length < max_outer * 0.96 {
        return None;
    }

    let d0 = s[0].normalized()?;
    let d1 = s[1].normalized()?;
    let d2 = s[2].normalized()?;
    let d3 = s[3].normalized()?;
    let par02 = d0.dot(-d2);
    let par13 = d1.dot(-d3);
    if !is_flat && (par02 < 0.55 || par13 < 0.55) {
        return None;
    }

    let flatness_score = if is_flat {
        200.0
    } else {
        (1.0 - dihedral / max_curved_quad_rad) * 80.0
    };
    let right = std::f64::consts::FRAC_PI_2;
    let angle_dev = (ang[0] - right).abs()
        + (ang[1] - right).abs()
        + (ang[2] - right).abs()
        + (ang[3] - right).abs();

    Some(
        flatness_score
            + (par02 + par13) * 30.0
            + (diag_ratio - 1.0).min(1.0) * 45.0
            - angle_dev * 35.0,
    )
}

/// Returns a boolean mask over `mesh.edges()` marking internal quad diagonal edges
/// (combining explicit imported quad pairs with FoldCraft's geometric quad recovery).
pub fn quad_diagonal_edge_mask(mesh: &Mesh, flat_threshold_rad: f64) -> Vec<bool> {
    let topo = build_quad_topology(mesh, &BTreeSet::new(), flat_threshold_rad);
    let mut mask = vec![false; mesh.edges().len()];
    for quad in &topo.quads {
        if let Some(slot) = mask.get_mut(quad.diag_edge) {
            *slot = true;
        }
    }
    mask
}

/// Builds logical quad topology from explicit OBJ quad pairs first, then detects remaining quads
/// geometrically (handling warped curved quads on organic meshes and pre-triangulated STL/OBJs).
fn build_quad_topology(
    mesh: &Mesh,
    forced_cuts: &BTreeSet<usize>,
    flat_threshold_rad: f64,
) -> QuadTopology {
    let n = mesh.faces().len();
    let mut quads: Vec<QuadCell> = Vec::new();
    let mut face_to_quad: Vec<Option<usize>> = vec![None; n];

    // Phase 1: Preserve explicit quad pairs from quad-polygon import (e.g. OBJ `f v0 v1 v2 v3`).
    let max_explicit_diag_rad = 45.0_f64.to_radians().max(flat_threshold_rad);
    for &[fa, fb] in mesh.quad_pairs() {
        if fa >= n || fb >= n || face_to_quad[fa].is_some() || face_to_quad[fb].is_some() {
            continue;
        }
        let Some(edges_a) = mesh.face_edges(fa) else {
            continue;
        };
        let Some(diag_eid) = edges_a
            .into_iter()
            .find(|&eid| mesh.edges()[eid].other_face(fa) == Some(fb))
        else {
            continue;
        };
        if forced_cuts.contains(&diag_eid)
            || mesh.edges()[diag_eid].dihedral_angle_rad.abs() > max_explicit_diag_rad
        {
            continue;
        }
        if let Some((cell, _)) = try_build_quad_cell(mesh, fa, fb, diag_eid) {
            let qid = quads.len();
            face_to_quad[fa] = Some(qid);
            face_to_quad[fb] = Some(qid);
            quads.push(cell);
        }
    }

    // Phase 2: Geometric quad-pairing fallback for unpaired triangles (STL / triangulated OBJ).
    let mut candidates: Vec<(f64, usize)> = Vec::new();
    for (eid, edge) in mesh.edges().iter().enumerate() {
        if forced_cuts.contains(&eid) {
            continue;
        }
        let Some(fb) = edge.face_b else {
            continue;
        };
        if face_to_quad[edge.face_a].is_some() || face_to_quad[fb].is_some() {
            continue;
        }
        if let Some(score) = score_geometric_quad_edge(mesh, eid, flat_threshold_rad) {
            candidates.push((score, eid));
        }
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    for (_, eid) in candidates {
        let edge = &mesh.edges()[eid];
        let Some(fb) = edge.face_b else {
            continue;
        };
        let fa = edge.face_a;
        if face_to_quad[fa].is_some() || face_to_quad[fb].is_some() {
            continue;
        }
        if let Some((cell, _)) = try_build_quad_cell(mesh, fa, fb, eid) {
            let qid = quads.len();
            face_to_quad[fa] = Some(qid);
            face_to_quad[fb] = Some(qid);
            quads.push(cell);
        }
    }

    // Phase 3: Logical cell IDs — each quad is one atomic cell; non-quad coplanar n-gons
    // (such as flat polar caps) still merge across flat interior edges.
    let mut parent: Vec<usize> = (0..n).collect();
    let find = |parent: &mut [usize], mut x: usize| -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    };
    let union = |parent: &mut [usize], a: usize, b: usize| {
        let ra = find(parent, a);
        let rb = find(parent, b);
        if ra != rb {
            let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
            parent[hi] = lo;
        }
    };

    for q in &quads {
        union(&mut parent, q.faces[0], q.faces[1]);
    }
    for (eid, edge) in mesh.edges().iter().enumerate() {
        if forced_cuts.contains(&eid) {
            continue;
        }
        if let Some(fb) = edge.face_b
            && face_to_quad[edge.face_a].is_none()
            && face_to_quad[fb].is_none()
            && edge.dihedral_angle_rad.abs() <= flat_threshold_rad
        {
            union(&mut parent, edge.face_a, fb);
        }
    }

    let cell_of = (0..n).map(|i| find(&mut parent, i)).collect();
    QuadTopology {
        quads,
        face_to_quad,
        cell_of,
    }
}

fn face_centroid_3d(mesh: &Mesh, face_id: usize) -> foldcraft_math::Vec3 {
    mesh.face_positions(face_id)
        .map_or(foldcraft_math::Vec3::ZERO, |[a, b, c]| {
            (a + b + c) * (1.0 / 3.0)
        })
}

/// Assigns each face to a discrete ring band along `axis` using its flat-cell centroid so
/// vertical quads never split across band boundaries while arbitrary organic/triangulated meshes
/// slice cleanly into parallel horizontal or vertical bands.
fn build_ring_bands(
    mesh: &Mesh,
    cell_of: &[usize],
    axis: foldcraft_math::Vec3,
) -> Vec<usize> {
    let face_count = mesh.faces().len();
    if face_count == 0 {
        return Vec::new();
    }

    // Average 3D centroid along `axis` per flat logical cell.
    let mut cell_sum: HashMap<usize, (f64, usize)> = HashMap::new();
    for (fid, &cid) in cell_of.iter().enumerate() {
        let z = face_centroid_3d(mesh, fid).dot(axis);
        let entry = cell_sum.entry(cid).or_insert((0.0, 0));
        entry.0 += z;
        entry.1 += 1;
    }

    let mut cell_z: HashMap<usize, f64> = HashMap::new();
    let mut z_min = f64::INFINITY;
    let mut z_max = f64::NEG_INFINITY;
    for (cid, (sum, count)) in cell_sum {
        let avg = sum / (count as f64);
        z_min = z_min.min(avg);
        z_max = z_max.max(avg);
        cell_z.insert(cid, avg);
    }

    let extent = z_max - z_min;
    if extent <= 1e-6 {
        return vec![0; face_count];
    }

    let avg_edge = if mesh.edges().is_empty() {
        extent
    } else {
        mesh.edges().iter().map(|e| e.length).sum::<f64>() / (mesh.edges().len() as f64)
    };
    let band_count = (extent / (avg_edge.max(1e-6) * 0.95))
        .round()
        .clamp(2.0, 48.0) as usize;

    cell_of
        .iter()
        .map(|cid| {
            let z = cell_z.get(cid).copied().unwrap_or(z_min);
            let t = ((z - z_min) / extent).clamp(0.0, 0.999_999);
            (t * (band_count as f64)).floor() as usize
        })
        .collect()
}

/// Returns true when a non-flat edge separates two adjacent horizontal/vertical rings along `axis`.
fn is_ring_boundary_edge(
    mesh: &Mesh,
    edge_id: usize,
    from_face: usize,
    to_face: usize,
    axis: foldcraft_math::Vec3,
    _ring_bands: &[usize],
) -> bool {
    let edge = &mesh.edges()[edge_id];
    let verts = mesh.vertices();
    let Some(edge_dir) = (verts[edge.v1] - verts[edge.v0]).normalized() else {
        return false;
    };
    let Some(step_dir) =
        (face_centroid_3d(mesh, to_face) - face_centroid_3d(mesh, from_face)).normalized()
    else {
        return false;
    };
    let edge_perp_to_axis = edge_dir.dot(axis).abs() < 0.35;
    let step_along_axis = step_dir.dot(axis).abs() > 0.50;
    edge_perp_to_axis && step_along_axis
}

/// Checks whether `face`'s logical cell has at least one unvisited neighboring logical cell
/// beyond `exclude_cell` (used for 1-step corridor lookahead so strips avoid dead-end turns).
fn has_unvisited_continuation(
    mesh: &Mesh,
    face_id: usize,
    exclude_cell: usize,
    visited: &[bool],
    forced_cuts: &BTreeSet<usize>,
    cell_of: &[usize],
) -> bool {
    let my_cell = cell_of[face_id];
    let Some(f_edges) = mesh.face_edges(face_id) else {
        return false;
    };
    for eid in f_edges {
        if forced_cuts.contains(&eid) {
            continue;
        }
        if let Some(other) = mesh.edges()[eid].other_face(face_id)
            && !visited[other]
            && cell_of[other] != my_cell
            && cell_of[other] != exclude_cell
        {
            return true;
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn edge_join_priority(
    mesh: &Mesh,
    edge_id: usize,
    from_face: usize,
    to_face: usize,
    flat_threshold_rad: f64,
    preferred_joins: &BTreeSet<usize>,
    strategy: UnfoldStrategy,
    cell_of: &[usize],
    outward_2d_hint: Option<Vec2>,
    strip_axis: Option<Vec2>,
    preferred_3d_tangent: Option<foldcraft_math::Vec3>,
    can_continue: bool,
) -> f64 {
    let edge = &mesh.edges()[edge_id];
    let angle_abs = edge.dihedral_angle_rad.abs();
    let user_join_bonus = if preferred_joins.contains(&edge_id) {
        1_000_000.0
    } else {
        0.0
    };
    let same_flat_cell = cell_of.get(from_face) == cell_of.get(to_face);
    let flat_bonus = if same_flat_cell {
        50_000.0
    } else if angle_abs <= flat_threshold_rad {
        1_000.0
    } else {
        0.0
    };

    let mut strip_bonus = 0.0;
    if strategy.is_strip_like() && !same_flat_cell {
        let step_3d = (face_centroid_3d(mesh, to_face) - face_centroid_3d(mesh, from_face))
            .normalized();
        if let (Some(axis), Some(step_dir)) = (strategy.ring_axis(), step_3d) {
            let ring_align = 1.0 - step_dir.dot(axis).abs();
            strip_bonus += ring_align * 2_000.0;
        }
        if let (Some(pref_t), Some(step_dir)) = (preferred_3d_tangent, step_3d) {
            // Encourage adjacent strips to run parallel to the neighboring ribbon.
            strip_bonus += step_dir.dot(pref_t).abs() * 650.0;
        }
        if let (Some(out_dir), Some(axis_2d)) = (outward_2d_hint, strip_axis) {
            strip_bonus += out_dir.dot(axis_2d).abs() * 800.0;
        }
        if can_continue {
            // Prefer steps that keep the strip corridor open rather than turning into a dead end.
            strip_bonus += 700.0;
        }
    }

    user_join_bonus + flat_bonus + strip_bonus + (std::f64::consts::PI - angle_abs) * 10.0 + edge.length
}

/// Unfolds a 3D mesh into overlap-free 2D islands with default flap generation.
pub fn unfold_mesh(
    mesh: &Mesh,
    config: &UnfoldConfig,
    forced_cuts: &BTreeSet<usize>,
) -> UnfoldedPattern {
    unfold_mesh_full(
        mesh,
        config,
        forced_cuts,
        &BTreeSet::new(),
        &BTreeMap::new(),
    )
}

/// Unfolds a 3D mesh respecting both `forced_cuts` and `preferred_joins`.
pub fn unfold_mesh_with_preferences(
    mesh: &Mesh,
    config: &UnfoldConfig,
    forced_cuts: &BTreeSet<usize>,
    preferred_joins: &BTreeSet<usize>,
) -> UnfoldedPattern {
    unfold_mesh_full(
        mesh,
        config,
        forced_cuts,
        preferred_joins,
        &BTreeMap::new(),
    )
}

#[derive(Debug, Clone)]
struct RawIsland {
    faces: Vec<UnfoldedFace>,
    joined: BTreeSet<usize>,
}

/// Full unfolding pipeline: spanning-tree or parallel linear quad-strip/ring projection,
/// singleton orphan elimination, optional horizontal auto-alignment, gluing-locality ordering,
/// glue flap generation, sequential cut-pair numbering, and adjacency-clustered multi-page packing.
#[allow(clippy::too_many_lines)]
pub fn unfold_mesh_full(
    mesh: &Mesh,
    config: &UnfoldConfig,
    forced_cuts: &BTreeSet<usize>,
    preferred_joins: &BTreeSet<usize>,
    flap_overrides: &BTreeMap<usize, FlapPlacement>,
) -> UnfoldedPattern {
    unfold_mesh_with_components(
        mesh,
        config,
        forced_cuts,
        preferred_joins,
        flap_overrides,
        &BTreeMap::new(),
    )
}

/// Unfolds `mesh` into 2D islands, honoring per-component CAD plate/tube modes while unfolding
/// `Solid3D` components normally.
pub fn unfold_mesh_with_components(
    mesh: &Mesh,
    config: &UnfoldConfig,
    forced_cuts: &BTreeSet<usize>,
    preferred_joins: &BTreeSet<usize>,
    flap_overrides: &BTreeMap<usize, FlapPlacement>,
    component_modes: &BTreeMap<usize, crate::ComponentUnfoldMode>,
) -> UnfoldedPattern {
    unfold_mesh_with_components_and_backing(
        mesh,
        config,
        forced_cuts,
        preferred_joins,
        flap_overrides,
        component_modes,
        &BTreeMap::new(),
    )
}

/// Unfolds `mesh` into 2D islands, honoring per-component CAD plate/tube modes, paper-thickness
/// rolled-tube compensation, cardboard lamination backings, and optional separated backing sheets.
#[allow(clippy::too_many_lines)]
pub fn unfold_mesh_with_components_and_backing(
    mesh: &Mesh,
    config: &UnfoldConfig,
    forced_cuts: &BTreeSet<usize>,
    preferred_joins: &BTreeSet<usize>,
    flap_overrides: &BTreeMap<usize, FlapPlacement>,
    component_modes: &BTreeMap<usize, crate::ComponentUnfoldMode>,
    component_backings: &BTreeMap<usize, crate::ComponentBacking>,
) -> UnfoldedPattern {
    let face_count = mesh.faces().len();
    let flat_threshold_rad = config.flat_angle_threshold_deg.to_radians();
    let topo = build_quad_topology(mesh, forced_cuts, flat_threshold_rad);
    let cell_of = &topo.cell_of;
    let ring_bands = config
        .strategy
        .ring_axis()
        .map_or_else(Vec::new, |axis| build_ring_bands(mesh, cell_of, axis));

    let mut visited = vec![false; face_count];
    let mut cad_islands: Vec<UnfoldedIsland> = Vec::new();
    if !component_modes.is_empty() {
        let mut handled_components = BTreeSet::new();
        for (&comp_id, &mode) in component_modes {
            if mode == crate::ComponentUnfoldMode::Solid3D {
                continue;
            }
            let built = crate::unfold_cad_component_with_paper(
                mesh,
                comp_id,
                mode,
                config.scale,
                config.paper_thickness_mm,
            );
            if !built.is_empty() {
                handled_components.insert(comp_id);
                cad_islands.extend(built);
            }
        }
        if !handled_components.is_empty() {
            for (fid, v) in visited.iter_mut().enumerate() {
                if let Some(cid) = mesh.face_component_index(fid)
                    && handled_components.contains(&cid)
                {
                    *v = true;
                }
            }
        }
    }
    let mut joined_edges = BTreeSet::new();
    let mut raw_islands: Vec<RawIsland> = Vec::new();

    let mut preferred_faces = BTreeSet::new();
    for &eid in preferred_joins {
        if let Some(edge) = mesh.edges().get(eid) {
            preferred_faces.insert(edge.face_a);
            if let Some(fb) = edge.face_b {
                preferred_faces.insert(fb);
            }
        }
    }

    let mut seed_order: Vec<usize> = (0..face_count).collect();
    if let Some(ring_axis) = config.strategy.ring_axis() {
        // Order ring seeds bottom-to-top along the chosen axis for intuitive assembly numbering.
        seed_order.sort_by(|&a, &b| {
            let pref_a = preferred_faces.contains(&a);
            let pref_b = preferred_faces.contains(&b);
            let ca = face_centroid_3d(mesh, a).dot(ring_axis);
            let cb = face_centroid_3d(mesh, b).dot(ring_axis);
            pref_b
                .cmp(&pref_a)
                .then_with(|| ca.total_cmp(&cb))
                .then_with(|| face_area(mesh, b).total_cmp(&face_area(mesh, a)))
                .then_with(|| a.cmp(&b))
        });
    } else {
        seed_order.sort_by(|&a, &b| {
            let pref_a = preferred_faces.contains(&a);
            let pref_b = preferred_faces.contains(&b);
            pref_b
                .cmp(&pref_a)
                .then_with(|| face_area(mesh, b).total_cmp(&face_area(mesh, a)))
                .then_with(|| a.cmp(&b))
        });
    }

    if config.strategy.is_strip_like() {
        let mut last_island_faces: Vec<usize> = Vec::new();
        let mut last_tangent: Option<foldcraft_math::Vec3> = None;

        // 1. Honor any explicit user `preferred_joins` seeds first so manual joins are never overridden.
        if !preferred_faces.is_empty() {
            for &seed_face in &seed_order {
                if visited[seed_face] || !preferred_faces.contains(&seed_face) {
                    continue;
                }
                if let Some(raw) = grow_raw_island(
                    seed_face,
                    mesh,
                    config,
                    forced_cuts,
                    preferred_joins,
                    flat_threshold_rad,
                    cell_of,
                    &ring_bands,
                    last_tangent,
                    &mut visited,
                    &mut joined_edges,
                ) {
                    last_island_faces = raw.faces.iter().map(|f| f.face_id).collect();
                    if let Some(t) = compute_island_3d_tangent(mesh, &raw.faces) {
                        last_tangent = Some(t);
                    }
                    raw_islands.push(raw);
                }
            }
        }

        // 2. Linear Quad-Strip Wavefront Phase: trace true quad-to-quad strips crossing exact
        //    opposite quad edges bidirectionally, sweeping adjacent strips in parallel columns.
        if !topo.quads.is_empty() {
            let mut wavefront: Vec<QuadWavefrontEntry> = Vec::new();
            while let Some((seed_qid, parallel_axis_hint, ref_side_edges, tangent_hint)) =
                next_quad_strip_seed(
                    mesh,
                    &topo,
                    &visited,
                    &seed_order,
                    &ring_bands,
                    config.strategy.ring_axis(),
                    &mut wavefront,
                    last_tangent,
                    forced_cuts,
                )
            {
                if let Some(outcome) = grow_quad_strip(
                    seed_qid,
                    parallel_axis_hint,
                    ref_side_edges.as_ref(),
                    tangent_hint,
                    mesh,
                    &topo,
                    config,
                    forced_cuts,
                    preferred_joins,
                    &mut visited,
                    &mut joined_edges,
                ) {
                    last_island_faces = outcome.raw.faces.iter().map(|f| f.face_id).collect();
                    if let Some(t) = outcome.tangent_3d {
                        last_tangent = Some(t);
                    }
                    if !outcome.side_edges.is_empty() {
                        wavefront.push(QuadWavefrontEntry {
                            side_edges: outcome.side_edges,
                            tangent_3d: outcome.tangent_3d,
                        });
                    }
                    raw_islands.push(outcome.raw);
                }
            }
        }

        // 3. Triangle Strip Fallback Phase: handle any remaining non-quad triangles (poles,
        //    extraordinary vertices, or pure-triangle meshes like icosahedra).
        while let Some((seed_face, tangent_hint)) = next_strip_seed(
            mesh,
            &visited,
            &seed_order,
            &preferred_faces,
            cell_of,
            &ring_bands,
            config.strategy.ring_axis(),
            &last_island_faces,
            last_tangent,
            forced_cuts,
        ) {
            if let Some(raw) = grow_raw_island(
                seed_face,
                mesh,
                config,
                forced_cuts,
                preferred_joins,
                flat_threshold_rad,
                cell_of,
                &ring_bands,
                tangent_hint,
                &mut visited,
                &mut joined_edges,
            ) {
                last_island_faces = raw.faces.iter().map(|f| f.face_id).collect();
                if let Some(t) = compute_island_3d_tangent(mesh, &raw.faces) {
                    last_tangent = Some(t);
                }
                raw_islands.push(raw);
            }
        }

        // 4. Multi-stage orphan elimination: absorb single-cell tiles onto adjacent strips without kinks.
        eliminate_singleton_islands(
            &mut raw_islands,
            mesh,
            config,
            forced_cuts,
            preferred_joins,
            cell_of,
            &mut joined_edges,
        );

        // 5. Thin-strip side-merge (+ synchronized knee-bend split for strongly curved legs):
        //    merge parallel strips narrower than `min_strip_width_mm` into sturdy, easy-to-cut bands.
        merge_thin_parallel_strips(
            &mut raw_islands,
            mesh,
            config,
            forced_cuts,
            preferred_joins,
            cell_of,
            &mut joined_edges,
        );
    } else {
        for seed_face in seed_order {
            if visited[seed_face] {
                continue;
            }
            if let Some(raw) = grow_raw_island(
                seed_face,
                mesh,
                config,
                forced_cuts,
                preferred_joins,
                flat_threshold_rad,
                cell_of,
                &ring_bands,
                None,
                &mut visited,
                &mut joined_edges,
            ) {
                raw_islands.push(raw);
            }
        }
    }

    // 6. Small-island auto-attachment: attach remaining tiny detail scraps (configurable via
    //    `small_island_max_mm` and `small_island_max_cells`) onto adjacent larger islands
    //    whenever overlap-free and within page bounds.
    absorb_small_islands_into_neighbors(
        &mut raw_islands,
        mesh,
        config,
        forced_cuts,
        cell_of,
        &mut joined_edges,
    );

    let mut islands: Vec<UnfoldedIsland> = raw_islands
        .into_iter()
        .enumerate()
        .map(|(idx, raw)| {
            let mut island = build_island(idx, mesh, raw.faces, &raw.joined, flat_threshold_rad);
            if config.auto_align_islands {
                island.align_to_longest_axis();
            }
            island
        })
        .collect();

    // Append clean 2D plate and rolled-tube islands for specialized CAD components.
    for mut cad_isl in cad_islands {
        cad_isl.id = islands.len();
        if config.auto_align_islands && !cad_isl.is_rolled_tube {
            cad_isl.align_to_longest_axis();
        }
        islands.push(cad_isl);
    }

    // Order islands by 3D gluing adjacency so Island #1, #2, #3... and sequential pair numbers
    // naturally follow assembly order before flap generation and 2D packing.
    if islands.len() > 1 {
        let adj = build_island_adjacency(&islands);
        let order = compute_adjacency_order(&islands, &adj);
        let mut reordered: Vec<Option<UnfoldedIsland>> = islands.into_iter().map(Some).collect();
        islands = order
            .into_iter()
            .filter_map(|idx| reordered[idx].take())
            .enumerate()
            .map(|(new_id, mut isl)| {
                isl.id = new_id;
                isl
            })
            .collect();
    }

    // Assign per-component cardboard lamination backing to every island before packing.
    if !component_backings.is_empty() {
        for island in &mut islands {
            if let Some(cid) = island
                .faces
                .first()
                .and_then(|f| mesh.face_component_index(f.face_id))
                && let Some(&backing) = component_backings.get(&cid)
            {
                island.backing = backing;
            }
        }
    }

    // Generate collision-checked glue flaps (including auto 90° CAD wall contact flaps),
    // sequential contour pair numbers, optional cutout clearance expansion, then normalize bboxes.
    crate::generate_flaps_and_pair_ids_with_scale(
        mesh,
        &mut islands,
        &config.flaps,
        flap_overrides,
        flat_threshold_rad,
        config.overlap_epsilon_mm,
        config.scale,
    );
    if config.cutout_clearance_mm > 1e-4 {
        for island in &mut islands {
            crate::apply_cutout_clearance_offset(island, config.cutout_clearance_mm);
        }
    }
    crate::detect_assembly_footprints(mesh, &mut islands, config.scale);
    crate::detect_phase_marks(&mut islands);
    for island in &mut islands {
        island.normalize_local_origin();
    }
    crate::compute_island_quantity_groups(&mut islands, config.group_identical_islands);

    let cut_edges: BTreeSet<usize> = (0..mesh.edges().len())
        .filter(|eid| !joined_edges.contains(eid))
        .collect();

    pack_islands_shelf(&mut islands, config);

    let mut pattern = UnfoldedPattern {
        islands,
        joined_edges,
        cut_edges,
        sheet_bbox: BBox2::empty(),
    };
    pattern.recompute_sheet_bbox();
    pattern
}

/// Computes a strip's primary 3D tangent direction (start centroid -> end centroid).
fn compute_island_3d_tangent(
    mesh: &Mesh,
    faces: &[UnfoldedFace],
) -> Option<foldcraft_math::Vec3> {
    if faces.len() < 2 {
        return None;
    }
    let first = face_centroid_3d(mesh, faces.first()?.face_id);
    let last = face_centroid_3d(mesh, faces.last()?.face_id);
    (last - first).normalized()
}

/// Selects the next unvisited seed face in strip/ring mode using a coherent parallel wavefront
/// so consecutive strips sweep cleanly side-by-side instead of criss-crossing the mesh.
#[allow(clippy::too_many_arguments)]
fn next_strip_seed(
    mesh: &Mesh,
    visited: &[bool],
    seed_order: &[usize],
    preferred_faces: &BTreeSet<usize>,
    cell_of: &[usize],
    ring_bands: &[usize],
    ring_axis: Option<foldcraft_math::Vec3>,
    last_island_faces: &[usize],
    last_tangent: Option<foldcraft_math::Vec3>,
    forced_cuts: &BTreeSet<usize>,
) -> Option<(usize, Option<foldcraft_math::Vec3>)> {
    // 1. Always honor user preferred joins first.
    for &fid in seed_order {
        if !visited[fid] && preferred_faces.contains(&fid) {
            return Some((fid, last_tangent));
        }
    }

    // In ring mode, find the lowest remaining ring band so we finish each band before advancing.
    let min_band = ring_axis.and_then(|_| {
        (0..visited.len())
            .filter(|&fid| !visited[fid])
            .filter_map(|fid| ring_bands.get(fid).copied())
            .min()
    });

    // Helper: count distinct unvisited neighboring logical cells of `fid`.
    let unvisited_cell_deg = |fid: usize| -> usize {
        let my_cell = cell_of[fid];
        let mut nbrs: Vec<usize> = Vec::new();
        if let Some(edges) = mesh.face_edges(fid) {
            for eid in edges {
                if forced_cuts.contains(&eid) {
                    continue;
                }
                if let Some(other) = mesh.edges()[eid].other_face(fid)
                    && !visited[other]
                    && cell_of[other] != my_cell
                    && !nbrs.contains(&cell_of[other])
                {
                    nbrs.push(cell_of[other]);
                }
            }
        }
        nbrs.len()
    };

    // 2. Prefer unvisited faces directly adjacent to the most recently finished strip.
    let mut best_adjacent: Option<(usize, usize, f64)> = None; // (face_id, deg, area)
    for &prev_fid in last_island_faces {
        let Some(edges) = mesh.face_edges(prev_fid) else {
            continue;
        };
        for eid in edges {
            if forced_cuts.contains(&eid) {
                continue;
            }
            let Some(cand) = mesh.edges()[eid].other_face(prev_fid) else {
                continue;
            };
            if visited[cand] {
                continue;
            }
            if let Some(band) = min_band
                && ring_bands.get(cand).copied() != Some(band)
            {
                continue;
            }
            let deg = unvisited_cell_deg(cand);
            let area = face_area(mesh, cand);
            // Prefer constrained boundary/corner faces (low degree >= 1) so they seed clean strips
            // instead of becoming trapped 1-cell orphans later.
            let better = match best_adjacent {
                None => true,
                Some((_, b_deg, b_area)) => {
                    let rank = |d: usize| if d == 0 { 99 } else { d };
                    let r_new = rank(deg);
                    let r_old = rank(b_deg);
                    r_new < r_old || (r_new == r_old && area > b_area + 1e-6)
                }
            };
            if better {
                best_adjacent = Some((cand, deg, area));
            }
        }
    }
    if let Some((fid, _, _)) = best_adjacent {
        return Some((fid, last_tangent));
    }

    // 3. Fallback: next unvisited face in canonical seed_order (respecting current ring band).
    if let Some(band) = min_band
        && let Some(&fid) = seed_order
            .iter()
            .find(|&&f| !visited[f] && ring_bands.get(f).copied() == Some(band))
    {
        return Some((fid, last_tangent));
    }

    seed_order
        .iter()
        .copied()
        .find(|&fid| !visited[fid])
        .map(|fid| (fid, last_tangent))
}

/// Computes the printable length cap (mm) used in strip/ring modes so strips fit on one page.
fn strip_page_length_cap_mm(config: &UnfoldConfig) -> f64 {
    let usable_w = (config.page_width_mm - 2.0 * config.page_margin_mm).max(40.0);
    let usable_h = (config.page_height_mm - 2.0 * config.page_margin_mm).max(40.0);
    let flap_pad = if config.flaps.enabled {
        2.0 * config.flaps.width_mm
    } else {
        0.0
    };
    (usable_w.max(usable_h) - flap_pad).max(40.0) * 0.96
}

/// Computes the printable short-side cap (mm) so linear strips always fit across one page width.
fn strip_page_short_cap_mm(config: &UnfoldConfig) -> f64 {
    let usable_w = (config.page_width_mm - 2.0 * config.page_margin_mm).max(40.0);
    let usable_h = (config.page_height_mm - 2.0 * config.page_margin_mm).max(40.0);
    let flap_pad = if config.flaps.enabled {
        2.0 * config.flaps.width_mm
    } else {
        0.0
    };
    (usable_w.min(usable_h) - flap_pad).max(30.0) * 0.96
}

#[derive(Debug, Clone)]
struct QuadWavefrontEntry {
    side_edges: BTreeSet<usize>,
    tangent_3d: Option<foldcraft_math::Vec3>,
}

struct QuadStripOutcome {
    raw: RawIsland,
    side_edges: BTreeSet<usize>,
    tangent_3d: Option<foldcraft_math::Vec3>,
}

struct QuadStripCandidate {
    raw: RawIsland,
    quad_count: usize,
    side_edges: BTreeSet<usize>,
    avg_step_bend_rad: f64,
    max_step_bend_rad: f64,
    long_extent_mm: f64,
    short_extent_mm: f64,
    preferred_hits: usize,
    tangent_3d: Option<foldcraft_math::Vec3>,
}

fn quad_centroid_3d(mesh: &Mesh, q: &QuadCell) -> foldcraft_math::Vec3 {
    (face_centroid_3d(mesh, q.faces[0]) + face_centroid_3d(mesh, q.faces[1])) * 0.5
}

fn quad_area(mesh: &Mesh, q: &QuadCell) -> f64 {
    face_area(mesh, q.faces[0]) + face_area(mesh, q.faces[1])
}

fn is_quad_unvisited(q: &QuadCell, visited: &[bool]) -> bool {
    !visited[q.faces[0]] && !visited[q.faces[1]]
}

fn is_quad_ring_boundary_edge(
    mesh: &Mesh,
    edge_id: usize,
    from_q: &QuadCell,
    to_q: &QuadCell,
    axis: foldcraft_math::Vec3,
) -> bool {
    let edge = &mesh.edges()[edge_id];
    let verts = mesh.vertices();
    let Some(edge_dir) = (verts[edge.v1] - verts[edge.v0]).normalized() else {
        return false;
    };
    let Some(step_dir) = (quad_centroid_3d(mesh, to_q) - quad_centroid_3d(mesh, from_q)).normalized()
    else {
        return false;
    };
    edge_dir.dot(axis).abs() < 0.35 && step_dir.dot(axis).abs() > 0.50
}

fn edge_midpoint_2d(
    mesh: &Mesh,
    face_id: usize,
    tri_2d: [Vec2; 3],
    edge_id: usize,
) -> Option<Vec2> {
    let (_, _, u2, v2) =
        find_directed_edge_in_face(mesh, face_id, mesh.faces()[face_id], tri_2d, edge_id)?;
    Some(Vec2::new(f64::midpoint(u2.x, v2.x), f64::midpoint(u2.y, v2.y)))
}

fn unfold_face_across_edge(
    mesh: &Mesh,
    parent_face: usize,
    parent_2d: [Vec2; 3],
    child_face: usize,
    edge_id: usize,
    scale: f64,
) -> Option<[Vec2; 3]> {
    let (u_idx, v_idx, u2, v2) = find_directed_edge_in_face(
        mesh,
        parent_face,
        mesh.faces()[parent_face],
        parent_2d,
        edge_id,
    )?;
    let w_idx = mesh.opposite_vertex(child_face, u_idx, v_idx)?;
    let verts = mesh.vertices();
    let w2 = unfold_adjacent_triangle(
        verts[u_idx] * scale,
        verts[v_idx] * scale,
        verts[w_idx] * scale,
        u2,
        v2,
    )?;
    let child_tri = mesh.faces()[child_face];
    let mut child_2d = [Vec2::ZERO; 3];
    for (slot, &vid) in child_tri.iter().enumerate() {
        child_2d[slot] = if vid == u_idx {
            u2
        } else if vid == v_idx {
            v2
        } else {
            w2
        };
    }
    Some(child_2d)
}

/// Counts how many unvisited neighboring quads exist directly along `axis` (`0` or `1`) of `qid`.
fn quad_axis_unvisited_degree(
    mesh: &Mesh,
    topo: &QuadTopology,
    qid: usize,
    axis: usize,
    visited: &[bool],
    forced_cuts: &BTreeSet<usize>,
    ring_axis: Option<foldcraft_math::Vec3>,
) -> usize {
    let q = &topo.quads[qid];
    let mut deg = 0usize;
    for slot in [axis, axis + 2] {
        let eid = q.outer_edges[slot];
        if forced_cuts.contains(&eid) {
            continue;
        }
        let parent_f = q.outer_edge_face[slot];
        let Some(other_f) = mesh.edges()[eid].other_face(parent_f) else {
            continue;
        };
        let Some(next_qid) = topo.face_to_quad[other_f] else {
            continue;
        };
        if next_qid == qid {
            continue;
        }
        let next_q = &topo.quads[next_qid];
        if !is_quad_unvisited(next_q, visited) {
            continue;
        }
        if let Some(ra) = ring_axis
            && is_quad_ring_boundary_edge(mesh, eid, q, next_q, ra)
        {
            continue;
        }
        deg += 1;
    }
    deg
}

/// Selects the next unvisited quad seed using a stack-based parallel wavefront over previously
/// completed strips' side edges so consecutive quad-strips peel off cleanly side-by-side.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn next_quad_strip_seed(
    mesh: &Mesh,
    topo: &QuadTopology,
    visited: &[bool],
    seed_order: &[usize],
    ring_bands: &[usize],
    ring_axis: Option<foldcraft_math::Vec3>,
    wavefront: &mut Vec<QuadWavefrontEntry>,
    last_tangent: Option<foldcraft_math::Vec3>,
    forced_cuts: &BTreeSet<usize>,
) -> Option<(usize, Option<usize>, Option<BTreeSet<usize>>, Option<foldcraft_math::Vec3>)> {
    let min_band = ring_axis.and_then(|_| {
        topo.quads
            .iter()
            .filter(|q| is_quad_unvisited(q, visited))
            .filter_map(|q| ring_bands.get(q.faces[0]).copied())
            .min()
    });

    // 1. Walk wavefront from most recent strip backward so we sweep parallel columns cleanly
    //    and backtrack immediately when hitting a mesh boundary instead of jumping randomly.
    let mut idx = wavefront.len();
    while idx > 0 {
        idx -= 1;
        let mut best: Option<(usize, usize, usize, f64)> = None; // (qid, parallel_axis, deg, area)
        let mut any_unvisited_anywhere = false;

        for &side_eid in &wavefront[idx].side_edges {
            if forced_cuts.contains(&side_eid) {
                continue;
            }
            let edge = &mesh.edges()[side_eid];
            for cand_f in [Some(edge.face_a), edge.face_b].into_iter().flatten() {
                let Some(cand_qid) = topo.face_to_quad[cand_f] else {
                    continue;
                };
                let cand_q = &topo.quads[cand_qid];
                if !is_quad_unvisited(cand_q, visited) {
                    continue;
                }
                any_unvisited_anywhere = true;
                if let Some(band) = min_band
                    && ring_bands.get(cand_q.faces[0]).copied() != Some(band)
                {
                    continue;
                }
                let Some(side_slot) = cand_q.slot_of_edge(side_eid) else {
                    continue;
                };
                let parallel_axis = (side_slot + 1) % 2;
                let deg = quad_axis_unvisited_degree(
                    mesh,
                    topo,
                    cand_qid,
                    parallel_axis,
                    visited,
                    forced_cuts,
                    ring_axis,
                );
                let area = quad_area(mesh, cand_q);
                let rank = |d: usize| match d {
                    1 => 0, // Strip endpoint: cleanest full-length sweep without mid-strip splitting
                    2 => 1,
                    _ => 2,
                };
                let better = match best {
                    None => true,
                    Some((_, _, b_deg, b_area)) => {
                        let rn = rank(deg);
                        let ro = rank(b_deg);
                        rn < ro || (rn == ro && area > b_area + 1e-6)
                    }
                };
                if better {
                    best = Some((cand_qid, parallel_axis, deg, area));
                }
            }
        }

        if let Some((qid, par_axis, _, _)) = best {
            let entry = &wavefront[idx];
            return Some((
                qid,
                Some(par_axis),
                Some(entry.side_edges.clone()),
                entry.tangent_3d.or(last_tangent),
            ));
        }
        if !any_unvisited_anywhere {
            wavefront.remove(idx);
        }
    }

    // 2. Fallback: start a new region from the next unvisited quad in canonical `seed_order`.
    if let Some(band) = min_band {
        for &fid in seed_order {
            if let Some(qid) = topo.face_to_quad[fid]
                && is_quad_unvisited(&topo.quads[qid], visited)
                && ring_bands.get(fid).copied() == Some(band)
            {
                return Some((qid, None, None, last_tangent));
            }
        }
    }

    for &fid in seed_order {
        if let Some(qid) = topo.face_to_quad[fid]
            && is_quad_unvisited(&topo.quads[qid], visited)
        {
            return Some((qid, None, None, last_tangent));
        }
    }
    None
}

/// Dry-runs unfolding a linear quad-strip starting from `seed_qid` along `axis` (`0` or `1`),
/// extending bidirectionally (forward to limit/boundary first, then backward) across exact
/// opposite quad edges while enforcing bend limits, page bounds, and strict 2D non-overlap.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn simulate_quad_strip(
    seed_qid: usize,
    axis: usize,
    mesh: &Mesh,
    topo: &QuadTopology,
    config: &UnfoldConfig,
    forced_cuts: &BTreeSet<usize>,
    preferred_joins: &BTreeSet<usize>,
    visited: &[bool],
) -> Option<QuadStripCandidate> {
    let scale = config.scale;
    let eps = config.overlap_epsilon_mm;
    let ring_axis = config.strategy.ring_axis();
    let long_cap_mm = strip_page_length_cap_mm(config);
    let short_cap_mm = strip_page_short_cap_mm(config);

    let max_bend_cos = config
        .strip_max_bend_deg
        .clamp(0.0, 180.0)
        .to_radians()
        .cos()
        - 1e-4;
    let global_max_deg = if config.strip_max_bend_deg <= 20.0 {
        config.strip_max_bend_deg
    } else {
        (config.strip_max_bend_deg * 3.6).min(100.0)
    };
    let global_bend_cos = global_max_deg.clamp(0.0, 180.0).to_radians().cos() - 1e-4;

    let seed_q = &topo.quads[seed_qid];
    let f0 = seed_q.faces[0];
    let f1 = seed_q.faces[1];
    let [p0, p1, p2] = mesh.face_positions(f0)?;
    let tri0_2d = place_root_triangle(p0 * scale, p1 * scale, p2 * scale)?;
    let tri1_2d = unfold_face_across_edge(mesh, f0, tri0_2d, f1, seed_q.diag_edge, scale)?;
    if triangles_strictly_overlap(tri0_2d, tri1_2d, eps) {
        return None;
    }

    let mut island_faces: Vec<UnfoldedFace> = vec![
        UnfoldedFace {
            face_id: f0,
            vertices_2d: tri0_2d,
            material_id: mesh.face_material_index(f0),
            uvs: mesh.face_uvs(f0),
        },
        UnfoldedFace {
            face_id: f1,
            vertices_2d: tri1_2d,
            material_id: mesh.face_material_index(f1),
            uvs: mesh.face_uvs(f1),
        },
    ];
    let mut island_face_bboxes: Vec<BBox2> = vec![tri_bbox_2d(tri0_2d), tri_bbox_2d(tri1_2d)];
    let mut face_to_idx: HashMap<usize, usize> = HashMap::new();
    face_to_idx.insert(f0, 0);
    face_to_idx.insert(f1, 1);

    let mut joined: BTreeSet<usize> = BTreeSet::new();
    joined.insert(seed_q.diag_edge);

    let mut local_used_quads: BTreeSet<usize> = BTreeSet::new();
    local_used_quads.insert(seed_qid);

    let mut side_edges: BTreeSet<usize> = BTreeSet::new();
    side_edges.insert(seed_q.outer_edges[(axis + 1) % 4]);
    side_edges.insert(seed_q.outer_edges[(axis + 3) % 4]);

    let fwd_face = seed_q.outer_edge_face[axis];
    let bwd_face = seed_q.outer_edge_face[axis + 2];
    let front_mid = edge_midpoint_2d(
        mesh,
        fwd_face,
        island_faces[face_to_idx[&fwd_face]].vertices_2d,
        seed_q.outer_edges[axis],
    )?;
    let back_mid = edge_midpoint_2d(
        mesh,
        bwd_face,
        island_faces[face_to_idx[&bwd_face]].vertices_2d,
        seed_q.outer_edges[axis + 2],
    )?;
    let strip_axis_fwd = (front_mid - back_mid).normalized()?;
    let strip_perp = Vec2::new(-strip_axis_fwd.y, strip_axis_fwd.x);

    let mut min_long = f64::INFINITY;
    let mut max_long = f64::NEG_INFINITY;
    let mut min_short = f64::INFINITY;
    let mut max_short = f64::NEG_INFINITY;
    for f in &island_faces {
        for &pt in &f.vertices_2d {
            let pl = pt.dot(strip_axis_fwd);
            let ps = pt.dot(strip_perp);
            min_long = min_long.min(pl);
            max_long = max_long.max(pl);
            min_short = min_short.min(ps);
            max_short = max_short.max(ps);
        }
    }

    let mut forward_quads: Vec<usize> = Vec::new();
    let mut backward_quads: Vec<usize> = Vec::new();
    let mut sum_bend_rad = 0.0_f64;
    let mut max_bend_rad = 0.0_f64;
    let mut bend_steps = 0usize;
    let mut preferred_hits = 0usize;

    // Grow forward (dir = 0: exit through `axis`) then backward (dir = 1: exit through `axis + 2`).
    for dir_idx in 0..2 {
        let mut cur_qid = seed_qid;
        let mut exit_slot = if dir_idx == 0 { axis } else { axis + 2 };
        let expected_global_dir = if dir_idx == 0 {
            strip_axis_fwd
        } else {
            -strip_axis_fwd
        };
        let mut prev_dir = expected_global_dir;

        loop {
            let cur_q = &topo.quads[cur_qid];
            let cross_eid = cur_q.outer_edges[exit_slot];
            if forced_cuts.contains(&cross_eid) {
                break;
            }
            let parent_face = cur_q.outer_edge_face[exit_slot];
            let Some(next_entry_face) = mesh.edges()[cross_eid].other_face(parent_face) else {
                break;
            };
            let Some(next_qid) = topo.face_to_quad[next_entry_face] else {
                break;
            };
            if local_used_quads.contains(&next_qid) {
                break;
            }
            let next_q = &topo.quads[next_qid];
            if !is_quad_unvisited(next_q, visited) {
                break;
            }
            let is_user_join = preferred_joins.contains(&cross_eid);
            if !is_user_join
                && let Some(ra) = ring_axis
                && is_quad_ring_boundary_edge(mesh, cross_eid, cur_q, next_q, ra)
            {
                break;
            }

            let Some(in_slot) = next_q.slot_of_edge(cross_eid) else {
                break;
            };
            let out_slot = (in_slot + 2) % 4;
            let next_other_face = if next_entry_face == next_q.faces[0] {
                next_q.faces[1]
            } else {
                next_q.faces[0]
            };

            let Some(&parent_idx) = face_to_idx.get(&parent_face) else {
                break;
            };
            let parent_2d = island_faces[parent_idx].vertices_2d;
            let Some(entry_tri_2d) = unfold_face_across_edge(
                mesh,
                parent_face,
                parent_2d,
                next_entry_face,
                cross_eid,
                scale,
            ) else {
                break;
            };
            let Some(other_tri_2d) = unfold_face_across_edge(
                mesh,
                next_entry_face,
                entry_tri_2d,
                next_other_face,
                next_q.diag_edge,
                scale,
            ) else {
                break;
            };
            if triangles_strictly_overlap(entry_tri_2d, other_tri_2d, eps) {
                break;
            }

            // Compute exact midpoint-to-midpoint 2D spine direction across `next_q`.
            let Some(in_mid) = edge_midpoint_2d(mesh, next_entry_face, entry_tri_2d, cross_eid)
            else {
                break;
            };
            let out_face = next_q.outer_edge_face[out_slot];
            let out_tri_2d = if out_face == next_entry_face {
                entry_tri_2d
            } else {
                other_tri_2d
            };
            let Some(out_mid) =
                edge_midpoint_2d(mesh, out_face, out_tri_2d, next_q.outer_edges[out_slot])
            else {
                break;
            };
            let Some(next_dir) = (out_mid - in_mid).normalized() else {
                break;
            };

            let step_dot = next_dir.dot(prev_dir).clamp(-1.0, 1.0);
            let global_dot = next_dir.dot(expected_global_dir).clamp(-1.0, 1.0);
            if !is_user_join && (step_dot < max_bend_cos || global_dot < global_bend_cos) {
                break;
            }

            // Check oriented page bounds along the strip axis so strips fit cleanly on one sheet.
            let mut next_min_l = min_long;
            let mut next_max_l = max_long;
            let mut next_min_s = min_short;
            let mut next_max_s = max_short;
            for pt in entry_tri_2d.into_iter().chain(other_tri_2d) {
                let pl = pt.dot(strip_axis_fwd);
                let ps = pt.dot(strip_perp);
                next_min_l = next_min_l.min(pl);
                next_max_l = next_max_l.max(pl);
                next_min_s = next_min_s.min(ps);
                next_max_s = next_max_s.max(ps);
            }
            if !is_user_join
                && (next_max_l - next_min_l > long_cap_mm
                    || next_max_s - next_min_s > short_cap_mm)
            {
                break;
            }

            // Strict 2D non-overlap check for both halves of `next_q` against existing strip faces.
            let bb_entry = tri_bbox_2d(entry_tri_2d);
            let bb_other = tri_bbox_2d(other_tri_2d);
            let overlaps = island_faces
                .iter()
                .zip(island_face_bboxes.iter())
                .any(|(existing, bb)| {
                    (bb.intersects(bb_entry, eps)
                        && triangles_strictly_overlap(existing.vertices_2d, entry_tri_2d, eps))
                        || (bb.intersects(bb_other, eps)
                            && triangles_strictly_overlap(existing.vertices_2d, other_tri_2d, eps))
                });
            if overlaps {
                break;
            }

            // Commit `next_q` to this candidate strip.
            let idx_entry = island_faces.len();
            island_faces.push(UnfoldedFace {
                face_id: next_entry_face,
                vertices_2d: entry_tri_2d,
                material_id: mesh.face_material_index(next_entry_face),
                uvs: mesh.face_uvs(next_entry_face),
            });
            island_face_bboxes.push(bb_entry);
            face_to_idx.insert(next_entry_face, idx_entry);

            let idx_other = island_faces.len();
            island_faces.push(UnfoldedFace {
                face_id: next_other_face,
                vertices_2d: other_tri_2d,
                material_id: mesh.face_material_index(next_other_face),
                uvs: mesh.face_uvs(next_other_face),
            });
            island_face_bboxes.push(bb_other);
            face_to_idx.insert(next_other_face, idx_other);

            joined.insert(cross_eid);
            joined.insert(next_q.diag_edge);
            side_edges.insert(next_q.outer_edges[(in_slot + 1) % 4]);
            side_edges.insert(next_q.outer_edges[(in_slot + 3) % 4]);

            min_long = next_min_l;
            max_long = next_max_l;
            min_short = next_min_s;
            max_short = next_max_s;

            let step_bend = step_dot.acos();
            sum_bend_rad += step_bend;
            max_bend_rad = max_bend_rad.max(step_bend);
            bend_steps += 1;
            if is_user_join {
                preferred_hits += 1;
            }

            local_used_quads.insert(next_qid);
            if dir_idx == 0 {
                forward_quads.push(next_qid);
            } else {
                backward_quads.push(next_qid);
            }
            cur_qid = next_qid;
            exit_slot = out_slot;
            prev_dir = next_dir;
        }
    }

    let first_qid = backward_quads.last().copied().unwrap_or(seed_qid);
    let last_qid = forward_quads.last().copied().unwrap_or(seed_qid);
    let tangent_3d = if first_qid == last_qid {
        None
    } else {
        (quad_centroid_3d(mesh, &topo.quads[last_qid])
            - quad_centroid_3d(mesh, &topo.quads[first_qid]))
        .normalized()
    };

    let (long_extent_mm, short_extent_mm) = raw_faces_aligned_extents(&island_faces);
    let avg_step_bend_rad = if bend_steps > 0 {
        sum_bend_rad / (bend_steps as f64)
    } else {
        0.0
    };

    Some(QuadStripCandidate {
        raw: RawIsland {
            faces: island_faces,
            joined,
        },
        quad_count: local_used_quads.len(),
        side_edges,
        avg_step_bend_rad,
        max_step_bend_rad: max_bend_rad,
        long_extent_mm,
        short_extent_mm,
        preferred_hits,
        tangent_3d,
    })
}

fn score_quad_strip_candidate(
    cand: &QuadStripCandidate,
    axis: usize,
    parallel_axis_hint: Option<usize>,
    ref_side_edges: Option<&BTreeSet<usize>>,
    preferred_3d_tangent: Option<foldcraft_math::Vec3>,
) -> f64 {
    let n = cand.quad_count as f64;
    let straightness = (1.0 - cand.avg_step_bend_rad / 0.60).clamp(0.25, 1.0);
    let aspect = (cand.long_extent_mm / cand.short_extent_mm.max(1.0)).min(14.0);
    let dead_end_penalty = if cand.quad_count <= 1 { -50.0 } else { 0.0 };

    // Parallel wavefront coherence: strong bonus when this candidate genuinely hugs the previous
    // strip along >= 2 shared side edges (e.g. parallel columns on a carapace or along a leg),
    // while allowing a much longer & straighter orthogonal strip (e.g. entering a leg) to win cleanly.
    let shared_sides = ref_side_edges.map_or(0, |ref_edges| {
        cand.side_edges
            .iter()
            .filter(|eid| ref_edges.contains(eid))
            .count()
    });
    let parallel_bonus = if parallel_axis_hint == Some(axis) && cand.quad_count >= 2 {
        if shared_sides >= 2 {
            60.0 + (shared_sides.min(6) as f64) * 4.0
        } else {
            15.0
        }
    } else {
        0.0
    };

    let tangent_bonus = match (preferred_3d_tangent, cand.tangent_3d) {
        (Some(pref), Some(ct)) => ct.dot(pref).abs() * 20.0,
        _ => 0.0,
    };

    (cand.preferred_hits as f64) * 1_000.0
        + n.min(28.0) * 18.0 * straightness
        + cand.long_extent_mm * 0.15
        + aspect * 6.0
        - cand.max_step_bend_rad * 25.0
        + dead_end_penalty
        + parallel_bonus
        + tangent_bonus
}

/// Evaluates both orthogonal quad-strip axes at `seed_qid`, picks the longest/straightest
/// wavefront-coherent linear quad-strip, and commits it to `visited` and `joined_edges`.
#[allow(clippy::too_many_arguments)]
fn grow_quad_strip(
    seed_qid: usize,
    parallel_axis_hint: Option<usize>,
    ref_side_edges: Option<&BTreeSet<usize>>,
    preferred_3d_tangent: Option<foldcraft_math::Vec3>,
    mesh: &Mesh,
    topo: &QuadTopology,
    config: &UnfoldConfig,
    forced_cuts: &BTreeSet<usize>,
    preferred_joins: &BTreeSet<usize>,
    visited: &mut [bool],
    joined_edges: &mut BTreeSet<usize>,
) -> Option<QuadStripOutcome> {
    let cand0 = simulate_quad_strip(
        seed_qid,
        0,
        mesh,
        topo,
        config,
        forced_cuts,
        preferred_joins,
        visited,
    );
    let cand1 = simulate_quad_strip(
        seed_qid,
        1,
        mesh,
        topo,
        config,
        forced_cuts,
        preferred_joins,
        visited,
    );

    let winner = match (cand0, cand1) {
        (Some(c0), Some(c1)) => {
            let s0 = score_quad_strip_candidate(
                &c0,
                0,
                parallel_axis_hint,
                ref_side_edges,
                preferred_3d_tangent,
            );
            let s1 = score_quad_strip_candidate(
                &c1,
                1,
                parallel_axis_hint,
                ref_side_edges,
                preferred_3d_tangent,
            );
            if s0 >= s1 { c0 } else { c1 }
        }
        (Some(c0), None) => c0,
        (None, Some(c1)) => c1,
        (None, None) => {
            // Degenerate seed quad: mark visited so the wavefront loop always terminates.
            let q = &topo.quads[seed_qid];
            visited[q.faces[0]] = true;
            visited[q.faces[1]] = true;
            return None;
        }
    };

    for f in &winner.raw.faces {
        visited[f.face_id] = true;
    }
    for &eid in &winner.raw.joined {
        joined_edges.insert(eid);
    }

    Some(QuadStripOutcome {
        raw: winner.raw,
        side_edges: winner.side_edges,
        tangent_3d: winner.tangent_3d,
    })
}

fn tri_centroid_2d(tri: [Vec2; 3]) -> Vec2 {
    (tri[0] + tri[1] + tri[2]) * (1.0 / 3.0)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn grow_raw_island(
    seed_face: usize,
    mesh: &Mesh,
    config: &UnfoldConfig,
    forced_cuts: &BTreeSet<usize>,
    preferred_joins: &BTreeSet<usize>,
    flat_threshold_rad: f64,
    cell_of: &[usize],
    ring_bands: &[usize],
    preferred_3d_tangent: Option<foldcraft_math::Vec3>,
    visited: &mut [bool],
    joined_edges: &mut BTreeSet<usize>,
) -> Option<RawIsland> {
    let scale = config.scale;
    let eps = config.overlap_epsilon_mm;
    let strip_mode = config.strategy.is_strip_like();
    let ring_axis = config.strategy.ring_axis();
    let strip_cap_mm = strip_page_length_cap_mm(config);
    let max_bend_cos = config
        .strip_max_bend_deg
        .clamp(0.0, 180.0)
        .to_radians()
        .cos()
        - 1e-4;
    // Allow smooth gentle cumulative curvature on curved organic models (when max_bend > 20°)
    // while strictly rejecting any sharp local step-to-step kink above `strip_max_bend_deg`.
    let global_max_deg = if config.strip_max_bend_deg <= 20.0 {
        config.strip_max_bend_deg
    } else {
        (config.strip_max_bend_deg * 2.2).min(68.0)
    };
    let global_bend_cos = global_max_deg.clamp(0.0, 180.0).to_radians().cos() - 1e-4;

    let [p0, p1, p2] = mesh.face_positions(seed_face)?;
    let Some([q0, q1, q2]) = place_root_triangle(p0 * scale, p1 * scale, p2 * scale) else {
        visited[seed_face] = true;
        return None;
    };

    visited[seed_face] = true;
    let mut island_faces: Vec<UnfoldedFace> = vec![UnfoldedFace {
        face_id: seed_face,
        vertices_2d: [q0, q1, q2],
        material_id: mesh.face_material_index(seed_face),
        uvs: mesh.face_uvs(seed_face),
    }];
    let mut island_face_bboxes: Vec<BBox2> = vec![tri_bbox_2d([q0, q1, q2])];
    let mut face_to_idx: HashMap<usize, usize> = HashMap::new();
    face_to_idx.insert(seed_face, 0);
    let mut island_joined_edges: BTreeSet<usize> = BTreeSet::new();
    let mut cell_degree: HashMap<usize, usize> = HashMap::new();
    let mut cell_face_count: HashMap<usize, usize> = HashMap::new();
    cell_face_count.insert(cell_of[seed_face], 1);
    let mut cell_entry_mid: HashMap<usize, Vec2> = HashMap::new();
    let mut cell_incoming_dir: HashMap<usize, Vec2> = HashMap::new();
    let mut first_step_cells: Option<(usize, usize)> = None;
    let mut strip_axis: Option<Vec2> = None;
    let mut island_bbox = BBox2::empty();
    for pt in [q0, q1, q2] {
        island_bbox.expand_point(pt);
    }
    let mut heap: BinaryHeap<CandidateEdge> = BinaryHeap::new();

    push_neighbor_edges(
        mesh,
        seed_face,
        [q0, q1, q2],
        visited,
        forced_cuts,
        preferred_joins,
        flat_threshold_rad,
        config.strategy,
        cell_of,
        strip_axis,
        preferred_3d_tangent,
        &mut heap,
    );

    while let Some(cand) = heap.pop() {
        if visited[cand.to_face] || forced_cuts.contains(&cand.edge_id) {
            continue;
        }
        let Some(&parent_idx) = face_to_idx.get(&cand.from_face) else {
            continue;
        };

        let is_user_join = preferred_joins.contains(&cand.edge_id);
        let from_cell = cell_of[cand.from_face];
        let to_cell = cell_of[cand.to_face];
        let same_flat_cell = from_cell == to_cell;

        if strip_mode && !is_user_join && !same_flat_cell {
            // Keep strips linear (degree <= 2 in logical quad/triangle cell graph: no side branches).
            let deg_from = cell_degree.get(&from_cell).copied().unwrap_or(0);
            let deg_to = cell_degree.get(&to_cell).copied().unwrap_or(0);
            if deg_from >= 2 || deg_to >= 2 {
                continue;
            }
            if let Some(axis) = ring_axis
                && is_ring_boundary_edge(
                    mesh,
                    cand.edge_id,
                    cand.from_face,
                    cand.to_face,
                    axis,
                    ring_bands,
                )
            {
                continue;
            }
        }

        let parent_tri = mesh.faces()[cand.from_face];
        let parent_2d = island_faces[parent_idx].vertices_2d;

        let Some((u_idx, v_idx, u2, v2)) =
            find_directed_edge_in_face(mesh, cand.from_face, parent_tri, parent_2d, cand.edge_id)
        else {
            continue;
        };

        // Compute midpoint-to-midpoint spine direction across `from_cell` to reject kinks ("Knicke").
        let exit_mid = Vec2::new(f64::midpoint(u2.x, v2.x), f64::midpoint(u2.y, v2.y));
        let mut candidate_spine_dir: Option<Vec2> = None;
        if strip_mode && !is_user_join && !same_flat_cell {
            if let Some(&entry_mid) = cell_entry_mid.get(&from_cell) {
                if let Some(spine_dir) = (exit_mid - entry_mid).normalized() {
                    if let Some(&prev_dir) = cell_incoming_dir.get(&from_cell)
                        && spine_dir.dot(prev_dir) < max_bend_cos
                    {
                        continue;
                    }
                    if let Some(axis) = strip_axis
                        && spine_dir.dot(axis).abs() < global_bend_cos
                    {
                        continue;
                    }
                    candidate_spine_dir = Some(spine_dir);
                }
            } else if cell_face_count.get(&from_cell).copied().unwrap_or(1) >= 2 {
                // First step leaving a flat quad/polygon seed cell: outward edge normal sets exact 0° strip axis.
                if let Some(edge_dir) = (v2 - u2).normalized() {
                    candidate_spine_dir = Some(Vec2::new(edge_dir.y, -edge_dir.x));
                }
            }
        }

        let Some(w_idx) = mesh.opposite_vertex(cand.to_face, u_idx, v_idx) else {
            continue;
        };

        let verts = mesh.vertices();
        let Some(w2) = unfold_adjacent_triangle(
            verts[u_idx] * scale,
            verts[v_idx] * scale,
            verts[w_idx] * scale,
            u2,
            v2,
        ) else {
            continue;
        };

        let child_tri = mesh.faces()[cand.to_face];
        let mut child_2d = [Vec2::ZERO; 3];
        for (slot, &vid) in child_tri.iter().enumerate() {
            child_2d[slot] = if vid == u_idx {
                u2
            } else if vid == v_idx {
                v2
            } else {
                w2
            };
        }

        if strip_mode && !is_user_join && !same_flat_cell && island_faces.len() >= 2 {
            let mut next_bbox = island_bbox;
            for &pt in &child_2d {
                next_bbox.expand_point(pt);
            }
            let span = if let Some(axis) = strip_axis {
                let mut min_p = f64::INFINITY;
                let mut max_p = f64::NEG_INFINITY;
                for f in &island_faces {
                    for &pt in &f.vertices_2d {
                        let proj = pt.dot(axis);
                        min_p = min_p.min(proj);
                        max_p = max_p.max(proj);
                    }
                }
                for &pt in &child_2d {
                    let proj = pt.dot(axis);
                    min_p = min_p.min(proj);
                    max_p = max_p.max(proj);
                }
                (max_p - min_p)
                    .max(next_bbox.width())
                    .max(next_bbox.height())
            } else {
                next_bbox.min.distance(next_bbox.max)
            };
            if span > strip_cap_mm {
                continue;
            }
        }

        let child_bb = tri_bbox_2d(child_2d);
        let overlaps = island_faces
            .iter()
            .zip(island_face_bboxes.iter())
            .any(|(existing, bb)| {
                bb.intersects(child_bb, eps)
                    && triangles_strictly_overlap(existing.vertices_2d, child_2d, eps)
            });
        if overlaps {
            continue;
        }

        visited[cand.to_face] = true;
        let new_idx = island_faces.len();
        island_faces.push(UnfoldedFace {
            face_id: cand.to_face,
            vertices_2d: child_2d,
            material_id: mesh.face_material_index(cand.to_face),
            uvs: mesh.face_uvs(cand.to_face),
        });
        island_face_bboxes.push(child_bb);
        face_to_idx.insert(cand.to_face, new_idx);
        joined_edges.insert(cand.edge_id);
        island_joined_edges.insert(cand.edge_id);
        *cell_face_count.entry(to_cell).or_insert(0) += 1;
        for &pt in &child_2d {
            island_bbox.expand_point(pt);
        }

        if !same_flat_cell {
            *cell_degree.entry(from_cell).or_insert(0) += 1;
            *cell_degree.entry(to_cell).or_insert(0) += 1;
            cell_entry_mid.entry(from_cell).or_insert(exit_mid);
            cell_entry_mid.insert(to_cell, exit_mid);

            if first_step_cells.is_none() {
                first_step_cells = Some((from_cell, to_cell));
            }

            if let Some(spine_dir) = candidate_spine_dir {
                cell_incoming_dir.insert(to_cell, spine_dir);
                if strip_axis.is_none() {
                    strip_axis = Some(spine_dir);
                    if let Some((ca, cb)) = first_step_cells {
                        if from_cell == ca {
                            cell_incoming_dir.entry(cb).or_insert(-spine_dir);
                        } else if from_cell == cb {
                            cell_incoming_dir.entry(ca).or_insert(-spine_dir);
                        }
                    }
                    cell_incoming_dir.entry(from_cell).or_insert(-spine_dir);
                }
            }
        }

        push_neighbor_edges(
            mesh,
            cand.to_face,
            child_2d,
            visited,
            forced_cuts,
            preferred_joins,
            flat_threshold_rad,
            config.strategy,
            cell_of,
            strip_axis,
            preferred_3d_tangent,
            &mut heap,
        );
    }

    Some(RawIsland {
        faces: island_faces,
        joined: island_joined_edges,
    })
}

/// Counts distinct logical flat cells (triangles or coplanar quads) in `island`.
fn logical_cell_count(island: &RawIsland, cell_of: &[usize]) -> usize {
    let mut cells: Vec<usize> = Vec::new();
    for f in &island.faces {
        let c = cell_of[f.face_id];
        if !cells.contains(&c) {
            cells.push(c);
        }
    }
    cells.len()
}

/// Computes `(long_side, short_side)` of the minimum-area oriented bounding box of `faces`.
fn raw_faces_aligned_extents(faces: &[UnfoldedFace]) -> (f64, f64) {
    if faces.is_empty() {
        return (0.0, 0.0);
    }
    // Deduplicate candidate angles into 5-degree buckets in [0, PI/2) for fast O(F) checks.
    let mut seen_bucket = [false; 19];
    let mut angles: Vec<f64> = Vec::with_capacity(19);
    let mut push_angle = |raw: f64| {
        let norm = raw.rem_euclid(std::f64::consts::FRAC_PI_2);
        let b = (((norm / std::f64::consts::FRAC_PI_2) * 18.0).round() as usize).min(18);
        if !seen_bucket[b] {
            seen_bucket[b] = true;
            angles.push(raw);
        }
    };
    push_angle(0.0);
    for f in faces {
        for slot in 0..3 {
            let d = f.vertices_2d[(slot + 1) % 3] - f.vertices_2d[slot];
            if d.length_sq() > 1e-10 {
                push_angle(-d.y.atan2(d.x));
            }
        }
    }
    let mut best_area = f64::INFINITY;
    let mut best_dims = (0.0_f64, 0.0_f64);
    for theta in angles {
        let (sin_t, cos_t) = theta.sin_cos();
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for f in faces {
            for &p in &f.vertices_2d {
                let rx = p.x * cos_t - p.y * sin_t;
                let ry = p.x * sin_t + p.y * cos_t;
                min_x = min_x.min(rx);
                max_x = max_x.max(rx);
                min_y = min_y.min(ry);
                max_y = max_y.max(ry);
            }
        }
        let w = (max_x - min_x).max(0.0);
        let h = (max_y - min_y).max(0.0);
        let area = w * h;
        let (long_s, short_s) = if w >= h { (w, h) } else { (h, w) };
        if area + 1e-4 < best_area
            || ((area - best_area).abs() <= 1e-4 && short_s < best_dims.1)
        {
            best_area = area;
            best_dims = (long_s, short_s);
        }
    }
    best_dims
}

/// Computes the degree of each logical cell inside `island`'s inter-cell join tree.
fn island_cell_degrees(
    island: &RawIsland,
    mesh: &Mesh,
    cell_of: &[usize],
) -> HashMap<usize, usize> {
    let mut deg: HashMap<usize, usize> = HashMap::new();
    for f in &island.faces {
        deg.entry(cell_of[f.face_id]).or_insert(0);
    }
    for &eid in &island.joined {
        let edge = &mesh.edges()[eid];
        if let Some(fb) = edge.face_b {
            let ca = cell_of[edge.face_a];
            let cb = cell_of[fb];
            if ca != cb {
                *deg.entry(ca).or_insert(0) += 1;
                *deg.entry(cb).or_insert(0) += 1;
            }
        }
    }
    deg
}

/// Attempts to unfold all `donor_faces` onto `host`'s 2D coordinate frame across `attach_edge_id`.
/// Returns `(combined_faces, newly_joined_edges)` when strictly overlap-free.
fn try_graft_faces(
    host: &RawIsland,
    donor_faces: &BTreeSet<usize>,
    attach_edge_id: usize,
    mesh: &Mesh,
    config: &UnfoldConfig,
    forced_cuts: &BTreeSet<usize>,
) -> Option<(Vec<UnfoldedFace>, BTreeSet<usize>)> {
    let edge = mesh.edges().get(attach_edge_id)?;
    let fb = edge.face_b?;
    let host_has_a = host.faces.iter().any(|f| f.face_id == edge.face_a);
    let (host_face_id, first_donor) = if host_has_a && donor_faces.contains(&fb) {
        (edge.face_a, fb)
    } else if donor_faces.contains(&edge.face_a) && host.faces.iter().any(|f| f.face_id == fb) {
        (fb, edge.face_a)
    } else {
        return None;
    };

    let scale = config.scale;
    let eps = config.overlap_epsilon_mm;
    let verts = mesh.vertices();
    let mut combined = host.faces.clone();
    let mut combined_bboxes: Vec<BBox2> = combined
        .iter()
        .map(|f| tri_bbox_2d(f.vertices_2d))
        .collect();
    let mut newly_joined = BTreeSet::new();
    let mut placed_donors: HashMap<usize, usize> = HashMap::new();

    // Queue entries: (parent_idx_in_combined, donor_face_id, edge_id)
    let parent_idx = combined.iter().position(|f| f.face_id == host_face_id)?;
    let mut queue: Vec<(usize, usize, usize)> = vec![(parent_idx, first_donor, attach_edge_id)];

    while let Some((p_idx, d_fid, eid)) = queue.pop() {
        if placed_donors.contains_key(&d_fid) {
            continue;
        }
        let parent_fid = combined[p_idx].face_id;
        let parent_tri = mesh.faces()[parent_fid];
        let parent_2d = combined[p_idx].vertices_2d;
        let (u_idx, v_idx, u2, v2) =
            find_directed_edge_in_face(mesh, parent_fid, parent_tri, parent_2d, eid)?;
        let w_idx = mesh.opposite_vertex(d_fid, u_idx, v_idx)?;
        let w2 = unfold_adjacent_triangle(
            verts[u_idx] * scale,
            verts[v_idx] * scale,
            verts[w_idx] * scale,
            u2,
            v2,
        )?;
        let child_tri = mesh.faces()[d_fid];
        let mut child_2d = [Vec2::ZERO; 3];
        for (slot, &vid) in child_tri.iter().enumerate() {
            child_2d[slot] = if vid == u_idx {
                u2
            } else if vid == v_idx {
                v2
            } else {
                w2
            };
        }
        let child_bb = tri_bbox_2d(child_2d);
        if combined.iter().zip(combined_bboxes.iter()).any(|(ex, bb)| {
            bb.intersects(child_bb, eps)
                && triangles_strictly_overlap(ex.vertices_2d, child_2d, eps)
        }) {
            return None;
        }

        let new_idx = combined.len();
        combined.push(UnfoldedFace {
            face_id: d_fid,
            vertices_2d: child_2d,
            material_id: mesh.face_material_index(d_fid),
            uvs: mesh.face_uvs(d_fid),
        });
        combined_bboxes.push(child_bb);
        placed_donors.insert(d_fid, new_idx);
        newly_joined.insert(eid);

        if let Some(d_edges) = mesh.face_edges(d_fid) {
            for next_eid in d_edges {
                if forced_cuts.contains(&next_eid) {
                    continue;
                }
                if let Some(other) = mesh.edges()[next_eid].other_face(d_fid)
                    && donor_faces.contains(&other)
                    && !placed_donors.contains_key(&other)
                {
                    queue.push((new_idx, other, next_eid));
                }
            }
        }
    }

    if placed_donors.len() == donor_faces.len() {
        Some((combined, newly_joined))
    } else {
        None
    }
}

/// Multi-stage orphan elimination pass for strip/ring strategies:
/// 1. Straight tip-extension or singleton-pair merging (preserves strip straightness).
/// 2. Zero-kink tip-steal from `>= 3`-cell neighbors (eliminates stranded cube/polar caps cleanly).
/// 3. Safe small-tooth rescue for trapped organic singletons when `strip_max_bend_deg >= 20°`.
#[allow(clippy::too_many_lines)]
fn eliminate_singleton_islands(
    raw_islands: &mut Vec<RawIsland>,
    mesh: &Mesh,
    config: &UnfoldConfig,
    forced_cuts: &BTreeSet<usize>,
    preferred_joins: &BTreeSet<usize>,
    cell_of: &[usize],
    joined_edges: &mut BTreeSet<usize>,
) {
    if raw_islands.len() <= 1 {
        return;
    }
    let strip_cap_mm = strip_page_length_cap_mm(config);
    let max_iters = raw_islands.len().saturating_mul(2).max(4);

    for _ in 0..max_iters {
        // Map every face_id -> current island index
        let mut face_owner: Vec<usize> = vec![usize::MAX; mesh.faces().len()];
        for (idx, isl) in raw_islands.iter().enumerate() {
            for f in &isl.faces {
                face_owner[f.face_id] = idx;
            }
        }

        // Collect all 1-cell singleton islands (smallest area first)
        let mut singletons: Vec<(usize, f64)> = raw_islands
            .iter()
            .enumerate()
            .filter(|(_, isl)| logical_cell_count(isl, cell_of) == 1)
            .map(|(idx, isl)| {
                let area: f64 = isl.faces.iter().map(|f| face_area(mesh, f.face_id)).sum();
                (idx, area)
            })
            .collect();
        if singletons.is_empty() {
            break;
        }
        singletons.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

        let mut made_progress = false;

        // Stage 1: Straight tip-extension or singleton-pair merge (no kinks).
        for &(s_idx, _) in &singletons {
            let donor_faces: BTreeSet<usize> =
                raw_islands[s_idx].faces.iter().map(|f| f.face_id).collect();
            let (_, s_short) = raw_faces_aligned_extents(&raw_islands[s_idx].faces);

            let mut best_attach: Option<(f64, usize, Vec<UnfoldedFace>, BTreeSet<usize>)> = None;

            for &sf in &donor_faces {
                let Some(f_edges) = mesh.face_edges(sf) else {
                    continue;
                };
                for eid in f_edges {
                    if forced_cuts.contains(&eid) {
                        continue;
                    }
                    let edge = &mesh.edges()[eid];
                    let Some(other_f) = edge.other_face(sf) else {
                        continue;
                    };
                    let n_idx = face_owner[other_f];
                    if n_idx == usize::MAX || n_idx == s_idx {
                        continue;
                    }
                    let Some((combined, new_joins)) = try_graft_faces(
                        &raw_islands[n_idx],
                        &donor_faces,
                        eid,
                        mesh,
                        config,
                        forced_cuts,
                    ) else {
                        continue;
                    };

                    let n_cells = logical_cell_count(&raw_islands[n_idx], cell_of);
                    let (_, old_short) = raw_faces_aligned_extents(&raw_islands[n_idx].faces);
                    let (new_long, new_short) = raw_faces_aligned_extents(&combined);
                    if new_long > strip_cap_mm {
                        continue;
                    }

                    let base_short = old_short.max(s_short).max(1e-3);
                    let is_straight = n_cells == 1 || new_short <= base_short * 1.12 + 0.35;
                    if !is_straight {
                        continue;
                    }

                    let deg_map = island_cell_degrees(&raw_islands[n_idx], mesh, cell_of);
                    let nbr_deg = deg_map.get(&cell_of[other_f]).copied().unwrap_or(0);
                    let tip_bonus = if nbr_deg <= 1 { 500.0 } else { 0.0 };
                    let multi_bonus = if n_cells >= 2 { 150.0 } else { 0.0 };
                    let width_penalty = ((new_short - base_short).max(0.0) / base_short) * 400.0;
                    let score = tip_bonus + multi_bonus + edge.length * 2.0 - width_penalty;

                    if best_attach.as_ref().is_none_or(|b| score > b.0) {
                        best_attach = Some((score, n_idx, combined, new_joins));
                    }
                }
            }

            if let Some((_, n_idx, combined, new_joins)) = best_attach {
                raw_islands[n_idx].faces = combined;
                for eid in new_joins {
                    raw_islands[n_idx].joined.insert(eid);
                    joined_edges.insert(eid);
                }
                raw_islands.remove(s_idx);
                made_progress = true;
                break;
            }
        }
        if made_progress {
            continue;
        }

        // Stage 2: Zero-kink tip-steal from a >= 3-cell neighbor strip so both resulting strips
        // have >= 2 cells and strictly fewer singletons remain.
        for &(s_idx, _) in &singletons {
            let s_faces: BTreeSet<usize> =
                raw_islands[s_idx].faces.iter().map(|f| f.face_id).collect();
            let mut stolen: Option<(usize, usize, usize, usize, RawIsland, BTreeSet<usize>)> = None;

            for &sf in &s_faces {
                let Some(f_edges) = mesh.face_edges(sf) else {
                    continue;
                };
                for eid in f_edges {
                    if forced_cuts.contains(&eid) {
                        continue;
                    }
                    let Some(other_f) = mesh.edges()[eid].other_face(sf) else {
                        continue;
                    };
                    let n_idx = face_owner[other_f];
                    if n_idx == usize::MAX || n_idx == s_idx {
                        continue;
                    }
                    if logical_cell_count(&raw_islands[n_idx], cell_of) < 3 {
                        continue;
                    }
                    let tip_cell = cell_of[other_f];
                    let deg_map = island_cell_degrees(&raw_islands[n_idx], mesh, cell_of);
                    if deg_map.get(&tip_cell).copied().unwrap_or(0) != 1 {
                        continue;
                    }

                    // Find the single inter-cell join edge connecting `tip_cell` to the rest of N.
                    let mut cut_edge_opt: Option<usize> = None;
                    let mut valid_leaf = true;
                    for &je in &raw_islands[n_idx].joined {
                        let e = &mesh.edges()[je];
                        if let Some(fb) = e.face_b {
                            let ca = cell_of[e.face_a];
                            let cb = cell_of[fb];
                            if ca != cb && (ca == tip_cell || cb == tip_cell) {
                                if preferred_joins.contains(&je) || cut_edge_opt.is_some() {
                                    valid_leaf = false;
                                    break;
                                }
                                cut_edge_opt = Some(je);
                            }
                        }
                    }
                    let (Some(cut_eid), true) = (cut_edge_opt, valid_leaf) else {
                        continue;
                    };

                    // Extract `tip_cell`'s faces from N and graft S onto them to form a clean 2-cell strip.
                    let tip_faces: Vec<UnfoldedFace> = raw_islands[n_idx]
                        .faces
                        .iter()
                        .copied()
                        .filter(|f| cell_of[f.face_id] == tip_cell)
                        .collect();
                    let tip_joined: BTreeSet<usize> = raw_islands[n_idx]
                        .joined
                        .iter()
                        .copied()
                        .filter(|&je| {
                            let e = &mesh.edges()[je];
                            cell_of[e.face_a] == tip_cell
                                && e.face_b.is_some_and(|fb| cell_of[fb] == tip_cell)
                        })
                        .collect();
                    let tip_raw = RawIsland {
                        faces: tip_faces,
                        joined: tip_joined.clone(),
                    };
                    if let Some((merged_faces, new_joins)) =
                        try_graft_faces(&tip_raw, &s_faces, eid, mesh, config, forced_cuts)
                    {
                        let mut merged_joined = tip_joined;
                        merged_joined.extend(&new_joins);
                        stolen = Some((
                            n_idx,
                            tip_cell,
                            cut_eid,
                            s_idx,
                            RawIsland {
                                faces: merged_faces,
                                joined: merged_joined,
                            },
                            new_joins,
                        ));
                        break;
                    }
                }
                if stolen.is_some() {
                    break;
                }
            }

            if let Some((n_idx, tip_cell, cut_eid, target_s_idx, new_strip, new_joins)) = stolen {
                // Remove `tip_cell` and `cut_eid` from N.
                raw_islands[n_idx]
                    .faces
                    .retain(|f| cell_of[f.face_id] != tip_cell);
                raw_islands[n_idx].joined.remove(&cut_eid);
                raw_islands[n_idx].joined.retain(|&je| {
                    let e = &mesh.edges()[je];
                    cell_of[e.face_a] != tip_cell
                        && e.face_b.is_none_or(|fb| cell_of[fb] != tip_cell)
                });
                joined_edges.remove(&cut_eid);
                for je in new_joins {
                    joined_edges.insert(je);
                }
                raw_islands[target_s_idx] = new_strip;
                made_progress = true;
                break;
            }
        }
        if made_progress {
            continue;
        }

        // Stage 3: Safe small-tooth rescue for any remaining trapped singletons on organic meshes
        // (only active when strip_max_bend_deg >= 20° so strict straight-strip modes stay exact).
        if config.strip_max_bend_deg >= 20.0 {
            for &(s_idx, _) in &singletons {
                let donor_faces: BTreeSet<usize> =
                    raw_islands[s_idx].faces.iter().map(|f| f.face_id).collect();
                let (_, s_short) = raw_faces_aligned_extents(&raw_islands[s_idx].faces);
                let mut best_rescue: Option<(f64, usize, Vec<UnfoldedFace>, BTreeSet<usize>)> =
                    None;

                for &sf in &donor_faces {
                    let Some(f_edges) = mesh.face_edges(sf) else {
                        continue;
                    };
                    for eid in f_edges {
                        if forced_cuts.contains(&eid) {
                            continue;
                        }
                        let edge = &mesh.edges()[eid];
                        let Some(other_f) = edge.other_face(sf) else {
                            continue;
                        };
                        let n_idx = face_owner[other_f];
                        if n_idx == usize::MAX || n_idx == s_idx {
                            continue;
                        }
                        let Some((combined, new_joins)) = try_graft_faces(
                            &raw_islands[n_idx],
                            &donor_faces,
                            eid,
                            mesh,
                            config,
                            forced_cuts,
                        ) else {
                            continue;
                        };
                        let (_, old_short) = raw_faces_aligned_extents(&raw_islands[n_idx].faces);
                        let (new_long, new_short) = raw_faces_aligned_extents(&combined);
                        let base_short = old_short.max(s_short).max(1e-3);
                        if new_long > strip_cap_mm || new_short > base_short * 1.48 {
                            continue;
                        }
                        let score = edge.length * 3.0
                            - ((new_short - base_short).max(0.0) / base_short) * 150.0;
                        if best_rescue.as_ref().is_none_or(|b| score > b.0) {
                            best_rescue = Some((score, n_idx, combined, new_joins));
                        }
                    }
                }

                if let Some((_, n_idx, combined, new_joins)) = best_rescue {
                    raw_islands[n_idx].faces = combined;
                    for eid in new_joins {
                        raw_islands[n_idx].joined.insert(eid);
                        joined_edges.insert(eid);
                    }
                    raw_islands.remove(s_idx);
                    made_progress = true;
                    break;
                }
            }
        }

        if !made_progress {
            break;
        }
    }
}

/// Computes the physical `(effective_width_mm, arc_length_mm)` of an unfolded strip island
/// directly from its 2D area and exterior perimeter via `W * (P/2 - W) = A`, remaining exact even
/// on strongly curved or S-shaped leg strips and tight multi-strip bands with tiny dart slits.
fn raw_island_ribbon_metrics(island: &RawIsland, mesh: &Mesh) -> (f64, f64) {
    let mut area_mm2 = 0.0_f64;
    let mut perimeter_mm = 0.0_f64;
    let island_faces: BTreeSet<usize> = island.faces.iter().map(|f| f.face_id).collect();

    for face in &island.faces {
        let [p0, p1, p2] = face.vertices_2d;
        area_mm2 += 0.5 * (p1 - p0).perp_dot(p2 - p0).abs();

        if let Some(f_edges) = mesh.face_edges(face.face_id) {
            for (slot, eid) in f_edges.into_iter().enumerate() {
                let internal_to_island = island.joined.contains(&eid)
                    || mesh.edges()[eid]
                        .other_face(face.face_id)
                        .is_some_and(|other| island_faces.contains(&other));
                if !internal_to_island {
                    let a = face.vertices_2d[slot];
                    let b = face.vertices_2d[(slot + 1) % 3];
                    perimeter_mm += a.distance(b);
                }
            }
        }
    }

    if area_mm2 <= 1e-9 || perimeter_mm <= 1e-9 {
        return (0.0, 0.0);
    }
    let half_p = perimeter_mm * 0.5;
    let disc = (half_p * half_p - 4.0 * area_mm2).max(0.0);
    let width_mm = ((half_p - disc.sqrt()) * 0.5).max(0.0);
    let length_mm = (half_p - width_mm).max(width_mm);
    (width_mm, length_mm)
}

fn find_vertex_2d_in_face(tri_v: [usize; 3], tri_2d: [Vec2; 3], vid: usize) -> Option<Vec2> {
    tri_v
        .iter()
        .position(|&v| v == vid)
        .map(|slot| tri_2d[slot])
}

/// Attempts to rigidly align and merge island `donor` onto island `host` across shared `hinge_eid`,
/// checking strict 2D non-overlap, printable page bounds, optional seam tightness (for parallel
/// thin-strip merging), and promoting flush-coincident shared edges (`<= 0.02 mm`) to fold lines.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn try_rigid_merge_raw_islands(
    host: &RawIsland,
    donor: &RawIsland,
    hinge_eid: usize,
    shared_edges: &[usize],
    mesh: &Mesh,
    config: &UnfoldConfig,
    forced_cuts: &BTreeSet<usize>,
    strict_seam_tightness: bool,
) -> Option<(RawIsland, Vec<usize>, f64)> {
    let edge = &mesh.edges()[hinge_eid];
    let fb = edge.face_b?;

    let host_idx: HashMap<usize, usize> = host
        .faces
        .iter()
        .enumerate()
        .map(|(i, f)| (f.face_id, i))
        .collect();
    let donor_idx: HashMap<usize, usize> = donor
        .faces
        .iter()
        .enumerate()
        .map(|(i, f)| (f.face_id, i))
        .collect();

    let (host_face_id, donor_face_id) =
        if host_idx.contains_key(&edge.face_a) && donor_idx.contains_key(&fb) {
            (edge.face_a, fb)
        } else if host_idx.contains_key(&fb) && donor_idx.contains_key(&edge.face_a) {
            (fb, edge.face_a)
        } else {
            return None;
        };

    let host_f = host.faces[*host_idx.get(&host_face_id)?];
    let donor_f = donor.faces[*donor_idx.get(&donor_face_id)?];
    let u_host = find_vertex_2d_in_face(mesh.faces()[host_face_id], host_f.vertices_2d, edge.v0)?;
    let v_host = find_vertex_2d_in_face(mesh.faces()[host_face_id], host_f.vertices_2d, edge.v1)?;
    let u_donor =
        find_vertex_2d_in_face(mesh.faces()[donor_face_id], donor_f.vertices_2d, edge.v0)?;
    let v_donor =
        find_vertex_2d_in_face(mesh.faces()[donor_face_id], donor_f.vertices_2d, edge.v1)?;

    let dir_host = (v_host - u_host).normalized()?;
    let dir_donor = (v_donor - u_donor).normalized()?;
    let cos_r = dir_donor.dot(dir_host);
    let sin_r = dir_donor.perp_dot(dir_host);

    let transform_pt = |pt: Vec2| -> Vec2 {
        let d = pt - u_donor;
        Vec2::new(
            u_host.x + d.x * cos_r - d.y * sin_r,
            u_host.y + d.x * sin_r + d.y * cos_r,
        )
    };

    let mut donor_transformed: Vec<UnfoldedFace> = Vec::with_capacity(donor.faces.len());
    let mut donor_bboxes: Vec<BBox2> = Vec::with_capacity(donor.faces.len());
    let mut donor_overall = BBox2::empty();
    for f in &donor.faces {
        let verts_2d = [
            transform_pt(f.vertices_2d[0]),
            transform_pt(f.vertices_2d[1]),
            transform_pt(f.vertices_2d[2]),
        ];
        let bb = tri_bbox_2d(verts_2d);
        donor_overall.expand_point(bb.min);
        donor_overall.expand_point(bb.max);
        donor_bboxes.push(bb);
        donor_transformed.push(UnfoldedFace {
            face_id: f.face_id,
            vertices_2d: verts_2d,
            material_id: f.material_id,
            uvs: f.uvs,
        });
    }

    let eps = config.overlap_epsilon_mm;
    let mut host_overall = BBox2::empty();
    let host_bboxes: Vec<BBox2> = host
        .faces
        .iter()
        .map(|f| {
            let bb = tri_bbox_2d(f.vertices_2d);
            host_overall.expand_point(bb.min);
            host_overall.expand_point(bb.max);
            bb
        })
        .collect();

    if host_overall.intersects(donor_overall, eps) {
        for (hf, hbb) in host.faces.iter().zip(host_bboxes.iter()) {
            if !hbb.intersects(donor_overall, eps) {
                continue;
            }
            for (df, dbb) in donor_transformed.iter().zip(donor_bboxes.iter()) {
                if hbb.intersects(*dbb, eps)
                    && triangles_strictly_overlap(hf.vertices_2d, df.vertices_2d, eps)
                {
                    return None;
                }
            }
        }
    }

    let mut combined_faces = Vec::with_capacity(host.faces.len() + donor_transformed.len());
    combined_faces.extend_from_slice(&host.faces);
    combined_faces.extend_from_slice(&donor_transformed);

    let mut combined_bb = host_overall;
    combined_bb.expand_point(donor_overall.min);
    combined_bb.expand_point(donor_overall.max);
    let long_cap = strip_page_length_cap_mm(config);
    let short_cap = strip_page_short_cap_mm(config);
    let aabb_long = combined_bb.width().max(combined_bb.height());
    let aabb_short = combined_bb.width().min(combined_bb.height());
    let short_ext = if aabb_long <= long_cap && aabb_short <= short_cap && !strict_seam_tightness {
        aabb_short
    } else {
        let (long_ext, aligned_short) = raw_faces_aligned_extents(&combined_faces);
        if long_ext > long_cap || aligned_short > short_cap {
            return None;
        }
        aligned_short
    };

    // Measure 2D seam tightness across all shared edges between `host` and `donor`:
    // when `strict_seam_tightness` is true, reject merges that splay open into wide X-shapes so
    // Phase 2 splits at the knee bend instead; always promote flush-coincident edges (<= 0.02 mm).
    let mut newly_joined = vec![hinge_eid];
    let mut total_seam_len = 0.0_f64;
    let mut gap_sum = 0.0_f64;
    let mut gap_count = 0usize;
    let mut max_gap = 0.0_f64;

    for &eid in shared_edges {
        if forced_cuts.contains(&eid) {
            continue;
        }
        let se = &mesh.edges()[eid];
        total_seam_len += se.length * config.scale;
        if eid == hinge_eid {
            gap_count += 1;
            continue;
        }
        let Some(sfb) = se.face_b else {
            continue;
        };
        let (h_fid, d_fid) = if host_idx.contains_key(&se.face_a) && donor_idx.contains_key(&sfb) {
            (se.face_a, sfb)
        } else if host_idx.contains_key(&sfb) && donor_idx.contains_key(&se.face_a) {
            (sfb, se.face_a)
        } else {
            continue;
        };
        let hf = host.faces[*host_idx.get(&h_fid)?];
        let df = donor_transformed[*donor_idx.get(&d_fid)?];
        if let (Some(hp0), Some(hp1), Some(dp0), Some(dp1)) = (
            find_vertex_2d_in_face(mesh.faces()[h_fid], hf.vertices_2d, se.v0),
            find_vertex_2d_in_face(mesh.faces()[h_fid], hf.vertices_2d, se.v1),
            find_vertex_2d_in_face(mesh.faces()[d_fid], df.vertices_2d, se.v0),
            find_vertex_2d_in_face(mesh.faces()[d_fid], df.vertices_2d, se.v1),
        ) {
            let d0 = hp0.distance(dp0);
            let d1 = hp1.distance(dp1);
            let edge_max = d0.max(d1);
            let edge_avg = f64::midpoint(d0, d1);
            gap_sum += edge_avg;
            gap_count += 1;
            max_gap = max_gap.max(edge_max);
            if d0 <= 0.02 && d1 <= 0.02 {
                newly_joined.push(eid);
            }
        }
    }

    if strict_seam_tightness && gap_count >= 2 {
        let avg_gap = gap_sum / (gap_count as f64);
        let max_allowed_gap = (total_seam_len * 0.10).clamp(1.4, 3.6);
        let max_allowed_avg = (total_seam_len * 0.04).clamp(0.6, 1.4);
        if max_gap > max_allowed_gap || avg_gap > max_allowed_avg {
            return None;
        }
    }

    let mut combined_joined = host.joined.clone();
    combined_joined.extend(&donor.joined);
    for &eid in &newly_joined {
        combined_joined.insert(eid);
    }

    Some((
        RawIsland {
            faces: combined_faces,
            joined: combined_joined,
        },
        newly_joined,
        short_ext + max_gap * 2.0,
    ))
}

/// Collects non-`forced_cuts` shared mesh edges between `host` and `donor`.
fn collect_shared_edges_between(
    host: &RawIsland,
    donor: &RawIsland,
    mesh: &Mesh,
    forced_cuts: &BTreeSet<usize>,
) -> Vec<usize> {
    let donor_faces: BTreeSet<usize> = donor.faces.iter().map(|f| f.face_id).collect();
    let mut shared = BTreeSet::new();
    for f in &host.faces {
        if let Some(f_edges) = mesh.face_edges(f.face_id) {
            for eid in f_edges {
                if forced_cuts.contains(&eid) {
                    continue;
                }
                if let Some(other) = mesh.edges()[eid].other_face(f.face_id)
                    && donor_faces.contains(&other)
                {
                    shared.insert(eid);
                }
            }
        }
    }
    shared.into_iter().collect()
}

/// Picks candidate hinge edges along a shared seam — including BOTH endpoints (essential on
/// concave inner curves where middle hinges collide) as well as middle, quartiles, and flattest.
fn select_hinge_candidates(shared_edges: &[usize], mesh: &Mesh) -> Vec<usize> {
    if shared_edges.len() <= 8 {
        return shared_edges.to_vec();
    }
    let len = shared_edges.len();
    let mut picks = vec![
        shared_edges[len / 2],
        shared_edges[0],
        shared_edges[len - 1],
        shared_edges[len / 4],
        shared_edges[(len * 3) / 4],
    ];
    if let Some(&flattest) = shared_edges.iter().min_by(|&&a, &&b| {
        mesh.edges()[a]
            .dihedral_angle_rad
            .abs()
            .total_cmp(&mesh.edges()[b].dihedral_angle_rad.abs())
    }) && !picks.contains(&flattest)
    {
        picks.push(flattest);
    }
    picks
}

/// Tests merging `host` and `donor` across the best candidate hinge edge along `shared_edges`.
fn best_rigid_merge_between(
    host: &RawIsland,
    donor: &RawIsland,
    shared_edges: &[usize],
    mesh: &Mesh,
    config: &UnfoldConfig,
    forced_cuts: &BTreeSet<usize>,
) -> Option<(RawIsland, Vec<usize>, f64)> {
    let candidates = select_hinge_candidates(shared_edges, mesh);
    let mut best: Option<(f64, RawIsland, Vec<usize>, f64)> = None;
    for hinge_eid in candidates {
        if let Some((merged, newly_joined, short_ext)) = try_rigid_merge_raw_islands(
            host,
            donor,
            hinge_eid,
            shared_edges,
            mesh,
            config,
            forced_cuts,
            true,
        ) {
            let flush_bonus = (newly_joined.len() as f64) * 35.0;
            let dihedral_pen = mesh.edges()[hinge_eid].dihedral_angle_rad.abs() * 12.0;
            let score = flush_bonus - short_ext * 0.8 - dihedral_pen;
            if best.as_ref().is_none_or(|b| score > b.0) {
                best = Some((score, merged, newly_joined, short_ext));
            }
        }
    }
    best.map(|(_, merged, newly_joined, short_ext)| (merged, newly_joined, short_ext))
}

#[inline]
fn ordered_ver_pair(a: u64, b: u64) -> (u64, u64) {
    if a <= b { (a, b) } else { (b, a) }
}

/// Phase 1: Greedily merges parallel thin strips (`effective_width < min_strip_width_mm`)
/// side-by-side with adjacent parallel neighbors until `min_strip_width_mm` is reached or
/// no overlap-free side merge remains. Uses versioned failed-pair memoization for O(I) speed.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn merge_thin_strips_direct(
    raw_islands: &mut Vec<RawIsland>,
    versions: &mut Vec<u64>,
    next_ver: &mut u64,
    failed_pairs: &mut HashSet<(u64, u64)>,
    mesh: &Mesh,
    config: &UnfoldConfig,
    forced_cuts: &BTreeSet<usize>,
    joined_edges: &mut BTreeSet<usize>,
) -> bool {
    let min_width = config.min_strip_width_mm;
    let scale = config.scale;
    let mut any_merged = false;
    let max_iters = raw_islands.len().saturating_mul(2).max(2);

    // Precompute metrics & face ownership once, then update incrementally after each merge.
    let mut metrics: Vec<(f64, f64)> = raw_islands
        .iter()
        .map(|isl| raw_island_ribbon_metrics(isl, mesh))
        .collect();
    let mut face_owner = vec![usize::MAX; mesh.faces().len()];
    for (idx, isl) in raw_islands.iter().enumerate() {
        for f in &isl.faces {
            face_owner[f.face_id] = idx;
        }
    }

    for _ in 0..max_iters {
        let count = raw_islands.len();
        if count <= 1 {
            break;
        }

        let mut thin_indices: Vec<usize> = (0..count)
            .filter(|&i| metrics[i].0 > 1e-3 && metrics[i].0 < min_width)
            .collect();
        if thin_indices.is_empty() {
            break;
        }
        // Merge the skinniest strips together first so narrow leg needles bundle with each other.
        thin_indices.sort_by(|&a, &b| metrics[a].0.total_cmp(&metrics[b].0).then_with(|| a.cmp(&b)));

        let mut best_global: Option<(f64, usize, usize, RawIsland, Vec<usize>)> = None;

        for a_idx in thin_indices {
            let (w_a, len_a) = metrics[a_idx];
            let ver_a = versions[a_idx];
            let mut shared_by_nbr: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
            for f in &raw_islands[a_idx].faces {
                if let Some(f_edges) = mesh.face_edges(f.face_id) {
                    for eid in f_edges {
                        if forced_cuts.contains(&eid) {
                            continue;
                        }
                        if let Some(other_f) = mesh.edges()[eid].other_face(f.face_id) {
                            let b_idx = face_owner[other_f];
                            if b_idx != usize::MAX && b_idx != a_idx {
                                shared_by_nbr.entry(b_idx).or_default().insert(eid);
                            }
                        }
                    }
                }
            }

            for (b_idx, shared_set) in shared_by_nbr {
                let pair_key = ordered_ver_pair(ver_a, versions[b_idx]);
                if failed_pairs.contains(&pair_key) {
                    continue;
                }
                let (w_b, len_b) = metrics[b_idx];
                // Never glue a thin leg strip onto an already-wide shell panel (>= 1.8x target width).
                if w_b >= min_width * 1.8 {
                    failed_pairs.insert(pair_key);
                    continue;
                }
                let shared_eids: Vec<usize> = shared_set.into_iter().collect();
                let shared_len_mm: f64 = shared_eids
                    .iter()
                    .map(|&eid| mesh.edges()[eid].length * scale)
                    .sum();
                // Require genuine parallel side-by-side contact of comparable-length strips
                // (prevents sticking a short stub onto a long strip as a lollipop ear).
                let min_len = len_a.min(len_b).max(1e-3);
                let max_len = len_a.max(len_b);
                if (shared_eids.len() < 2 && shared_len_mm < min_len * 0.45)
                    || (max_len > min_len * 1.65 && shared_len_mm < max_len * 0.55)
                {
                    failed_pairs.insert(pair_key);
                    continue;
                }

                let Some((merged, newly_joined, new_short)) = best_rigid_merge_between(
                    &raw_islands[a_idx],
                    &raw_islands[b_idx],
                    &shared_eids,
                    mesh,
                    config,
                    forced_cuts,
                ) else {
                    failed_pairs.insert(pair_key);
                    continue;
                };

                let both_thin_bonus = if w_b < min_width {
                    500.0
                } else if w_b < min_width * 1.35 {
                    250.0
                } else {
                    0.0
                };
                let target_sum = (w_a + w_b).max(1.0);
                let splay_penalty = ((new_short / target_sum) - 1.0).max(0.0) * 35.0;
                let score = both_thin_bonus
                    + shared_len_mm * 3.0
                    + (newly_joined.len() as f64) * 35.0
                    - splay_penalty;

                if best_global.as_ref().is_none_or(|g| score > g.0) {
                    best_global = Some((score, a_idx, b_idx, merged, newly_joined));
                }
            }
            // Commit greedily for the thinnest strip as soon as it finds a clean parallel partner.
            if best_global.is_some() {
                break;
            }
        }

        if let Some((_, a_idx, b_idx, merged, newly_joined)) = best_global {
            let (keep, drop) = if a_idx < b_idx {
                (a_idx, b_idx)
            } else {
                (b_idx, a_idx)
            };
            metrics[keep] = raw_island_ribbon_metrics(&merged, mesh);
            raw_islands[keep] = merged;
            *next_ver += 1;
            versions[keep] = *next_ver;
            for f in &raw_islands[keep].faces {
                face_owner[f.face_id] = keep;
            }
            raw_islands.swap_remove(drop);
            versions.swap_remove(drop);
            metrics.swap_remove(drop);
            if drop < raw_islands.len() {
                for f in &raw_islands[drop].faces {
                    face_owner[f.face_id] = drop;
                }
            }
            for eid in newly_joined {
                joined_edges.insert(eid);
            }
            any_merged = true;
        } else {
            break;
        }
    }

    any_merged
}

/// Extracts an ordered linear cell chain `(cells, inter_cell_join_edges)` from a strip island
/// if it forms a non-branching chain of at least 4 logical cells.
fn extract_linear_cell_chain(
    island: &RawIsland,
    mesh: &Mesh,
    cell_of: &[usize],
) -> Option<(Vec<usize>, Vec<usize>)> {
    let mut cells_set: BTreeSet<usize> = BTreeSet::new();
    for f in &island.faces {
        cells_set.insert(cell_of[f.face_id]);
    }
    if cells_set.len() < 4 {
        return None;
    }

    let mut adj: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
    for &c in &cells_set {
        adj.insert(c, Vec::new());
    }
    for &eid in &island.joined {
        let e = &mesh.edges()[eid];
        let Some(fb) = e.face_b else {
            continue;
        };
        let ca = cell_of[e.face_a];
        let cb = cell_of[fb];
        if ca != cb && cells_set.contains(&ca) && cells_set.contains(&cb) {
            if let Some(v) = adj.get_mut(&ca)
                && !v.iter().any(|&(nbr, _)| nbr == cb)
            {
                v.push((cb, eid));
            }
            if let Some(v) = adj.get_mut(&cb)
                && !v.iter().any(|&(nbr, _)| nbr == ca)
            {
                v.push((ca, eid));
            }
        }
    }

    let mut endpoints = Vec::new();
    for (&c, nbrs) in &adj {
        if nbrs.len() > 2 {
            return None;
        }
        if nbrs.len() == 1 {
            endpoints.push(c);
        }
    }
    if endpoints.len() != 2 {
        return None;
    }
    endpoints.sort_unstable();

    let mut ordered_cells = Vec::with_capacity(cells_set.len());
    let mut join_edges = Vec::with_capacity(cells_set.len() - 1);
    let mut prev = usize::MAX;
    let mut cur = endpoints[0];
    ordered_cells.push(cur);

    while ordered_cells.len() < cells_set.len() {
        let next_step = adj
            .get(&cur)?
            .iter()
            .copied()
            .find(|&(nbr, _)| nbr != prev)?;
        join_edges.push(next_step.1);
        prev = cur;
        cur = next_step.0;
        ordered_cells.push(cur);
    }

    Some((ordered_cells, join_edges))
}

/// Splits a `RawIsland` into two disconnected `RawIsland`s by cutting a single interior edge.
fn split_raw_island_at_edge(
    island: &RawIsland,
    cut_eid: usize,
    mesh: &Mesh,
) -> Option<(RawIsland, RawIsland)> {
    if !island.joined.contains(&cut_eid) {
        return None;
    }
    let mut remaining_joined = island.joined.clone();
    remaining_joined.remove(&cut_eid);

    let face_map: HashMap<usize, UnfoldedFace> =
        island.faces.iter().map(|f| (f.face_id, *f)).collect();
    let mut adj: HashMap<usize, Vec<usize>> = HashMap::new();
    for &eid in &remaining_joined {
        let e = &mesh.edges()[eid];
        if let Some(fb) = e.face_b
            && face_map.contains_key(&e.face_a)
            && face_map.contains_key(&fb)
        {
            adj.entry(e.face_a).or_default().push(fb);
            adj.entry(fb).or_default().push(e.face_a);
        }
    }

    let start_face = island.faces.first()?.face_id;
    let mut comp_a: BTreeSet<usize> = BTreeSet::new();
    let mut stack = vec![start_face];
    comp_a.insert(start_face);
    while let Some(cur) = stack.pop() {
        if let Some(nbrs) = adj.get(&cur) {
            for &nxt in nbrs {
                if comp_a.insert(nxt) {
                    stack.push(nxt);
                }
            }
        }
    }

    if comp_a.is_empty() || comp_a.len() == island.faces.len() {
        return None;
    }

    let mut faces_a = Vec::new();
    let mut faces_b = Vec::new();
    for f in &island.faces {
        if comp_a.contains(&f.face_id) {
            faces_a.push(*f);
        } else {
            faces_b.push(*f);
        }
    }

    let mut joined_a = BTreeSet::new();
    let mut joined_b = BTreeSet::new();
    for &eid in &remaining_joined {
        let e = &mesh.edges()[eid];
        let in_a = comp_a.contains(&e.face_a) && e.face_b.is_some_and(|fb| comp_a.contains(&fb));
        if in_a {
            joined_a.insert(eid);
        } else if !comp_a.contains(&e.face_a) && e.face_b.is_some_and(|fb| !comp_a.contains(&fb)) {
            joined_b.insert(eid);
        }
    }

    Some((
        RawIsland {
            faces: faces_a,
            joined: joined_a,
        },
        RawIsland {
            faces: faces_b,
            joined: joined_b,
        },
    ))
}

/// Picks the strongest interior knee-bend cut edge in a linear strip (`>= 4` cells), leaving
/// at least 2 cells on each side so splitting never creates 1-cell orphans.
fn best_knee_split_edge(
    island: &RawIsland,
    cells: &[usize],
    join_edges: &[usize],
    mesh: &Mesh,
    cell_of: &[usize],
    preferred_joins: &BTreeSet<usize>,
) -> Option<usize> {
    let k = cells.len();
    if k < 4 {
        return None;
    }

    // Compute 2D centroid for each logical cell in this strip.
    let mut cell_sum: HashMap<usize, (Vec2, usize)> = HashMap::new();
    for f in &island.faces {
        let cid = cell_of[f.face_id];
        let c = tri_centroid_2d(f.vertices_2d);
        let entry = cell_sum.entry(cid).or_insert((Vec2::ZERO, 0));
        entry.0 += c;
        entry.1 += 1;
    }
    let centroid = |cid: usize| -> Vec2 {
        cell_sum
            .get(&cid)
            .map_or(Vec2::ZERO, |(sum, cnt)| *sum * (1.0 / (*cnt as f64)))
    };

    let mut best: Option<(f64, usize)> = None;
    for split_idx in 2..=(k - 2) {
        let cut_eid = join_edges[split_idx - 1];
        if preferred_joins.contains(&cut_eid) {
            continue;
        }
        let p_prev = centroid(cells[split_idx - 2]);
        let p_mid = centroid(cells[split_idx - 1]);
        let p_next = centroid(cells[split_idx]);
        let bend_2d = match (
            (p_mid - p_prev).normalized(),
            (p_next - p_mid).normalized(),
        ) {
            (Some(d0), Some(d1)) => d0.dot(d1).clamp(-1.0, 1.0).acos(),
            _ => 0.0,
        };
        let fold_3d = mesh.edges()[cut_eid].dihedral_angle_rad.abs();
        let ratio = (split_idx as f64) / (k as f64);
        let balance = (1.0 - (ratio - 0.5).abs() * 1.4).clamp(0.2, 1.0);
        let score = (bend_2d * 2.5 + fold_3d * 0.8 + 0.15) * balance;
        if best.as_ref().is_none_or(|b| score > b.0) {
            best = Some((score, cut_eid));
        }
    }
    best.map(|(_, eid)| eid)
}

/// Phase 2: For strongly curved thin strips where full-length side-merging collided in 2D,
/// performs a synchronized cut at the strongest knee bend and immediately merges the resulting
/// straighter halves side-by-side (strictly monotonic: only commits if a merge succeeds).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn split_curved_thin_strips_for_merge(
    raw_islands: &mut Vec<RawIsland>,
    versions: &mut Vec<u64>,
    next_ver: &mut u64,
    failed_split_pairs: &mut HashSet<(u64, u64)>,
    mesh: &Mesh,
    config: &UnfoldConfig,
    forced_cuts: &BTreeSet<usize>,
    preferred_joins: &BTreeSet<usize>,
    cell_of: &[usize],
    joined_edges: &mut BTreeSet<usize>,
) -> bool {
    let min_width = config.min_strip_width_mm;
    let count = raw_islands.len();
    if count <= 1 {
        return false;
    }

    let mut face_owner = vec![usize::MAX; mesh.faces().len()];
    let mut widths = Vec::with_capacity(count);
    for (idx, isl) in raw_islands.iter().enumerate() {
        for f in &isl.faces {
            face_owner[f.face_id] = idx;
        }
        widths.push(raw_island_ribbon_metrics(isl, mesh).0);
    }

    let mut thin_indices: Vec<usize> = (0..count)
        .filter(|&i| widths[i] > 1e-3 && widths[i] < min_width)
        .collect();
    thin_indices.sort_by(|&a, &b| widths[a].total_cmp(&widths[b]).then_with(|| a.cmp(&b)));

    for a_idx in thin_indices {
        let ver_a = versions[a_idx];
        let Some((cells_a, edges_a)) =
            extract_linear_cell_chain(&raw_islands[a_idx], mesh, cell_of)
        else {
            continue;
        };
        let Some(cut_eid_a) = best_knee_split_edge(
            &raw_islands[a_idx],
            &cells_a,
            &edges_a,
            mesh,
            cell_of,
            preferred_joins,
        ) else {
            continue;
        };

        // Find parallel thin neighbors sharing >= 3 edges with `a_idx`.
        let mut shared_by_nbr: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
        for f in &raw_islands[a_idx].faces {
            if let Some(f_edges) = mesh.face_edges(f.face_id) {
                for eid in f_edges {
                    if forced_cuts.contains(&eid) {
                        continue;
                    }
                    if let Some(other_f) = mesh.edges()[eid].other_face(f.face_id) {
                        let b_idx = face_owner[other_f];
                        if b_idx != usize::MAX
                            && b_idx != a_idx
                            && widths[b_idx] < min_width * 1.35
                        {
                            shared_by_nbr.entry(b_idx).or_default().insert(eid);
                        }
                    }
                }
            }
        }

        let Some((a_part1, a_part2)) =
            split_raw_island_at_edge(&raw_islands[a_idx], cut_eid_a, mesh)
        else {
            continue;
        };
        let cut_a_verts = (mesh.edges()[cut_eid_a].v0, mesh.edges()[cut_eid_a].v1);

        for (b_idx, shared_set) in shared_by_nbr {
            if shared_set.len() < 3 {
                continue;
            }
            let pair_key = ordered_ver_pair(ver_a, versions[b_idx]);
            if failed_split_pairs.contains(&pair_key) {
                continue;
            }

            // Try synchronized knee split on `b_idx` across an inter-cell edge sharing a vertex with `cut_eid_a`.
            if let Some((cells_b, edges_b)) =
                extract_linear_cell_chain(&raw_islands[b_idx], mesh, cell_of)
            {
                let matching_cut_b = (2..=(cells_b.len() - 2))
                    .map(|s| edges_b[s - 1])
                    .find(|&beid| {
                        if preferred_joins.contains(&beid) {
                            return false;
                        }
                        let be = &mesh.edges()[beid];
                        be.v0 == cut_a_verts.0
                            || be.v0 == cut_a_verts.1
                            || be.v1 == cut_a_verts.0
                            || be.v1 == cut_a_verts.1
                    });

                if let Some(cut_eid_b) = matching_cut_b
                    && let Some((b_part1, b_part2)) =
                        split_raw_island_at_edge(&raw_islands[b_idx], cut_eid_b, mesh)
                {
                    // Pair halves that share the longer seam (a1 with b1/b2, a2 with the other).
                    let s11 = collect_shared_edges_between(&a_part1, &b_part1, mesh, forced_cuts);
                    let s12 = collect_shared_edges_between(&a_part1, &b_part2, mesh, forced_cuts);
                    let (b_for_1, b_for_2) = if s11.len() >= s12.len() {
                        (b_part1, b_part2)
                    } else {
                        (b_part2, b_part1)
                    };

                    let shared1 =
                        collect_shared_edges_between(&a_part1, &b_for_1, mesh, forced_cuts);
                    let shared2 =
                        collect_shared_edges_between(&a_part2, &b_for_2, mesh, forced_cuts);
                    let m1 = if shared1.is_empty() {
                        None
                    } else {
                        best_rigid_merge_between(
                            &a_part1,
                            &b_for_1,
                            &shared1,
                            mesh,
                            config,
                            forced_cuts,
                        )
                    };
                    let m2 = if shared2.is_empty() {
                        None
                    } else {
                        best_rigid_merge_between(
                            &a_part2,
                            &b_for_2,
                            &shared2,
                            mesh,
                            config,
                            forced_cuts,
                        )
                    };

                    if m1.is_some() || m2.is_some() {
                        joined_edges.remove(&cut_eid_a);
                        joined_edges.remove(&cut_eid_b);
                        let (hi, lo) = if a_idx > b_idx {
                            (a_idx, b_idx)
                        } else {
                            (b_idx, a_idx)
                        };
                        raw_islands.remove(hi);
                        versions.remove(hi);
                        raw_islands.remove(lo);
                        versions.remove(lo);

                        let mut push_isl = |isl: RawIsland| {
                            raw_islands.push(isl);
                            *next_ver += 1;
                            versions.push(*next_ver);
                        };
                        if let Some((merged1, new_j1, _)) = m1 {
                            for eid in new_j1 {
                                joined_edges.insert(eid);
                            }
                            push_isl(merged1);
                        } else {
                            push_isl(a_part1);
                            push_isl(b_for_1);
                        }
                        if let Some((merged2, new_j2, _)) = m2 {
                            for eid in new_j2 {
                                joined_edges.insert(eid);
                            }
                            push_isl(merged2);
                        } else {
                            push_isl(a_part2);
                            push_isl(b_for_2);
                        }
                        return true;
                    }
                }
            }
            failed_split_pairs.insert(pair_key);
        }

        // Case 2B: `a_idx` is an unsplit thin strip running alongside TWO already-split neighbor
        // cuffs (`b1` and `b2`): split `a_idx` at the exact cross-section separating `b1` and `b2`
        // so each half aligns cleanly with its matching-length neighbor cuff (no lollipop ears!).
        let mut cell_neighbors: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); cells_a.len()];
        let cell_pos: HashMap<usize, usize> = cells_a
            .iter()
            .enumerate()
            .map(|(pos, &cid)| (cid, pos))
            .collect();
        for f in &raw_islands[a_idx].faces {
            let Some(&pos) = cell_pos.get(&cell_of[f.face_id]) else {
                continue;
            };
            if let Some(f_edges) = mesh.face_edges(f.face_id) {
                for eid in f_edges {
                    if forced_cuts.contains(&eid) {
                        continue;
                    }
                    if let Some(other_f) = mesh.edges()[eid].other_face(f.face_id) {
                        let nbr = face_owner[other_f];
                        if nbr != usize::MAX && nbr != a_idx && widths[nbr] < min_width * 1.5 {
                            cell_neighbors[pos].insert(nbr);
                        }
                    }
                }
            }
        }

        for split_idx in 2..=(cells_a.len() - 2) {
            let cut_eid = edges_a[split_idx - 1];
            if preferred_joins.contains(&cut_eid) {
                continue;
            }
            let left_nbr = cell_neighbors[split_idx - 1]
                .iter()
                .copied()
                .find(|&n| !cell_neighbors[split_idx].contains(&n));
            let right_nbr = cell_neighbors[split_idx]
                .iter()
                .copied()
                .find(|&n| !cell_neighbors[split_idx - 1].contains(&n));
            let (Some(b1_idx), Some(b2_idx)) = (left_nbr, right_nbr) else {
                continue;
            };
            if b1_idx == b2_idx {
                continue;
            }
            let Some((part1, part2)) =
                split_raw_island_at_edge(&raw_islands[a_idx], cut_eid, mesh)
            else {
                continue;
            };
            let s1_b1 = collect_shared_edges_between(&part1, &raw_islands[b1_idx], mesh, forced_cuts);
            let s1_b2 = collect_shared_edges_between(&part1, &raw_islands[b2_idx], mesh, forced_cuts);
            let (target1, target2) = if s1_b1.len() >= s1_b2.len() {
                (b1_idx, b2_idx)
            } else {
                (b2_idx, b1_idx)
            };
            let shared1 =
                collect_shared_edges_between(&part1, &raw_islands[target1], mesh, forced_cuts);
            let shared2 =
                collect_shared_edges_between(&part2, &raw_islands[target2], mesh, forced_cuts);
            if shared1.len() < 2 || shared2.len() < 2 {
                continue;
            }
            let (_, part1_len) = raw_island_ribbon_metrics(&part1, mesh);
            let (_, part2_len) = raw_island_ribbon_metrics(&part2, mesh);
            let (_, cuff1_len) = raw_island_ribbon_metrics(&raw_islands[target1], mesh);
            let (_, cuff2_len) = raw_island_ribbon_metrics(&raw_islands[target2], mesh);
            let balanced1 = part1_len.max(cuff1_len) <= part1_len.min(cuff1_len).max(1e-3) * 1.65;
            let balanced2 = part2_len.max(cuff2_len) <= part2_len.min(cuff2_len).max(1e-3) * 1.65;

            let m1 = if balanced1 {
                best_rigid_merge_between(
                    &raw_islands[target1],
                    &part1,
                    &shared1,
                    mesh,
                    config,
                    forced_cuts,
                )
            } else {
                None
            };
            let m2 = if balanced2 {
                best_rigid_merge_between(
                    &raw_islands[target2],
                    &part2,
                    &shared2,
                    mesh,
                    config,
                    forced_cuts,
                )
            } else {
                None
            };

            if m1.is_some() && m2.is_some() {
                joined_edges.remove(&cut_eid);
                if let Some((merged1, new_j1, _)) = m1 {
                    for eid in new_j1 {
                        joined_edges.insert(eid);
                    }
                    raw_islands[target1] = merged1;
                    *next_ver += 1;
                    versions[target1] = *next_ver;
                }
                if let Some((merged2, new_j2, _)) = m2 {
                    for eid in new_j2 {
                        joined_edges.insert(eid);
                    }
                    raw_islands[target2] = merged2;
                    *next_ver += 1;
                    versions[target2] = *next_ver;
                }
                raw_islands.remove(a_idx);
                versions.remove(a_idx);
                return true;
            }
        }
    }

    false
}

/// Automatically merges thin parallel strips (`effective_width < min_strip_width_mm`) side-by-side
/// into sturdy multi-quad ribbons, performing synchronized knee-bend splits when strongly curved
/// limbs would otherwise self-overlap over their full length.
#[allow(clippy::too_many_arguments)]
fn merge_thin_parallel_strips(
    raw_islands: &mut Vec<RawIsland>,
    mesh: &Mesh,
    config: &UnfoldConfig,
    forced_cuts: &BTreeSet<usize>,
    preferred_joins: &BTreeSet<usize>,
    cell_of: &[usize],
    joined_edges: &mut BTreeSet<usize>,
) {
    if config.min_strip_width_mm <= 0.1 || raw_islands.len() <= 1 {
        return;
    }
    let mut versions: Vec<u64> = (1..=(raw_islands.len() as u64)).collect();
    let mut next_ver = raw_islands.len() as u64;
    let mut failed_direct: HashSet<(u64, u64)> = HashSet::new();
    let mut failed_split: HashSet<(u64, u64)> = HashSet::new();

    let max_rounds = raw_islands.len().clamp(4, 48);
    for _ in 0..max_rounds {
        let merged = merge_thin_strips_direct(
            raw_islands,
            &mut versions,
            &mut next_ver,
            &mut failed_direct,
            mesh,
            config,
            forced_cuts,
            joined_edges,
        );
        let split_merged = split_curved_thin_strips_for_merge(
            raw_islands,
            &mut versions,
            &mut next_ver,
            &mut failed_split,
            mesh,
            config,
            forced_cuts,
            preferred_joins,
            cell_of,
            joined_edges,
        );
        if !merged && !split_merged {
            break;
        }
    }
}

/// Computes `(area_mm2, max_bbox_span_mm, cell_count)` for a `RawIsland` in O(|faces|).
fn raw_island_size_stats(island: &RawIsland, cell_of: &[usize]) -> (f64, f64, usize) {
    let mut area = 0.0_f64;
    let mut bb = BBox2::empty();
    let mut cells: Vec<usize> = Vec::new();
    for f in &island.faces {
        let [p0, p1, p2] = f.vertices_2d;
        area += 0.5 * (p1 - p0).perp_dot(p2 - p0).abs();
        for pt in [p0, p1, p2] {
            bb.expand_point(pt);
        }
        let cid = cell_of[f.face_id];
        if !cells.contains(&cid) {
            cells.push(cid);
        }
    }
    let span = if bb.is_valid() {
        bb.width().max(bb.height())
    } else {
        0.0
    };
    (area, span, cells.len())
}

/// Auto-attaches small multi-cell detail scraps (e.g. 1–4 tiny quads from eyes, claw tips,
/// or joint corners) onto adjacent larger islands whenever strictly 2D overlap-free and within
/// printable page bounds. Uses versioned failed-pair memoization for O(I) speed.
#[allow(clippy::too_many_lines)]
fn absorb_small_islands_into_neighbors(
    raw_islands: &mut Vec<RawIsland>,
    mesh: &Mesh,
    config: &UnfoldConfig,
    forced_cuts: &BTreeSet<usize>,
    cell_of: &[usize],
    joined_edges: &mut BTreeSet<usize>,
) {
    if raw_islands.len() <= 1
        || config.small_island_max_mm <= 0.1
        || config.small_island_max_cells == 0
    {
        return;
    }
    // Preserve strict razor-straight strip modes when user explicitly requests <= 19° bend limit.
    if config.strategy.is_strip_like() && config.strip_max_bend_deg < 20.0 {
        return;
    }

    let small_span_cap = config.small_island_max_mm.clamp(0.1, 200.0);
    let small_area_cap = (small_span_cap * 0.72).powi(2);
    let max_cells = config.small_island_max_cells;
    let scale = config.scale;

    let mut stats: Vec<(f64, f64, usize)> = raw_islands
        .iter()
        .map(|isl| raw_island_size_stats(isl, cell_of))
        .collect();
    let mut versions: Vec<u64> = (1..=(raw_islands.len() as u64)).collect();
    let mut next_ver = raw_islands.len() as u64;
    let mut failed_pairs: HashSet<(u64, u64)> = HashSet::new();

    let mut face_owner = vec![usize::MAX; mesh.faces().len()];
    for (idx, isl) in raw_islands.iter().enumerate() {
        for f in &isl.faces {
            face_owner[f.face_id] = idx;
        }
    }

    let max_iters = raw_islands.len().saturating_mul(2).max(4);
    for _ in 0..max_iters {
        let count = raw_islands.len();
        if count <= 1 {
            break;
        }

        let mut small_indices: Vec<usize> = (0..count)
            .filter(|&i| {
                let (area, span, cells) = stats[i];
                cells <= max_cells && area <= small_area_cap && span <= small_span_cap
            })
            .collect();
        if small_indices.is_empty() {
            break;
        }
        // Smallest scraps attach first so tiny tips fold onto their neighboring larger piece cleanly.
        small_indices.sort_by(|&a, &b| stats[a].0.total_cmp(&stats[b].0).then_with(|| a.cmp(&b)));

        let mut attached_any = false;

        for s_idx in small_indices {
            let (s_area, _, _) = stats[s_idx];
            let s_ver = versions[s_idx];

            let mut shared_by_nbr: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
            for f in &raw_islands[s_idx].faces {
                if let Some(f_edges) = mesh.face_edges(f.face_id) {
                    for eid in f_edges {
                        if forced_cuts.contains(&eid) {
                            continue;
                        }
                        if let Some(other_f) = mesh.edges()[eid].other_face(f.face_id) {
                            let n_idx = face_owner[other_f];
                            if n_idx != usize::MAX && n_idx != s_idx {
                                shared_by_nbr.entry(n_idx).or_default().insert(eid);
                            }
                        }
                    }
                }
            }

            let mut best: Option<(f64, usize, RawIsland, Vec<usize>)> = None;

            for (n_idx, shared_set) in shared_by_nbr {
                let pair_key = ordered_ver_pair(s_ver, versions[n_idx]);
                if failed_pairs.contains(&pair_key) {
                    continue;
                }
                let shared_eids: Vec<usize> = shared_set.into_iter().collect();
                // Try the longest and flattest shared edges first (up to 4 candidates).
                let mut cand_edges = shared_eids.clone();
                cand_edges.sort_by(|&a, &b| {
                    mesh.edges()[b]
                        .length
                        .total_cmp(&mesh.edges()[a].length)
                        .then_with(|| {
                            mesh.edges()[a]
                                .dihedral_angle_rad
                                .abs()
                                .total_cmp(&mesh.edges()[b].dihedral_angle_rad.abs())
                        })
                });
                cand_edges.truncate(4);

                let (n_area, n_span, _) = stats[n_idx];
                let mut nbr_best: Option<(f64, RawIsland, Vec<usize>)> = None;
                for hinge_eid in cand_edges {
                    if let Some((merged, newly_joined, _)) = try_rigid_merge_raw_islands(
                        &raw_islands[n_idx],
                        &raw_islands[s_idx],
                        hinge_eid,
                        &shared_eids,
                        mesh,
                        config,
                        forced_cuts,
                        false,
                    ) {
                        let (_, merged_span, _) = raw_island_size_stats(&merged, cell_of);
                        let span_growth = (merged_span - n_span).max(0.0);
                        let larger_bonus = if n_area > s_area * 2.0 {
                            300.0 + n_area.min(2000.0) * 0.15
                        } else {
                            n_area * 0.15
                        };
                        let edge = &mesh.edges()[hinge_eid];
                        let score = larger_bonus
                            + edge.length * scale * 25.0
                            + (newly_joined.len() as f64) * 40.0
                            - edge.dihedral_angle_rad.abs() * 15.0
                            - span_growth * 3.0;
                        if nbr_best.as_ref().is_none_or(|b| score > b.0) {
                            nbr_best = Some((score, merged, newly_joined));
                        }
                    }
                }

                if let Some((score, merged, newly_joined)) = nbr_best {
                    if best.as_ref().is_none_or(|b| score > b.0) {
                        best = Some((score, n_idx, merged, newly_joined));
                    }
                } else {
                    failed_pairs.insert(pair_key);
                }
            }

            if let Some((_, n_idx, merged, newly_joined)) = best {
                stats[n_idx] = raw_island_size_stats(&merged, cell_of);
                raw_islands[n_idx] = merged;
                next_ver += 1;
                versions[n_idx] = next_ver;
                for f in &raw_islands[n_idx].faces {
                    face_owner[f.face_id] = n_idx;
                }
                raw_islands.swap_remove(s_idx);
                versions.swap_remove(s_idx);
                stats.swap_remove(s_idx);
                if s_idx < raw_islands.len() {
                    for f in &raw_islands[s_idx].faces {
                        face_owner[f.face_id] = s_idx;
                    }
                }
                for eid in newly_joined {
                    joined_edges.insert(eid);
                }
                attached_any = true;
                break;
            }
        }

        if !attached_any {
            break;
        }
    }
}

fn face_area(mesh: &Mesh, face_id: usize) -> f64 {
    mesh.face_positions(face_id)
        .map_or(0.0, |[a, b, c]| foldcraft_math::triangle_area_3d(a, b, c))
}

#[allow(clippy::too_many_arguments)]
fn push_neighbor_edges(
    mesh: &Mesh,
    face_id: usize,
    tri_2d: [Vec2; 3],
    visited: &[bool],
    forced_cuts: &BTreeSet<usize>,
    preferred_joins: &BTreeSet<usize>,
    flat_threshold_rad: f64,
    strategy: UnfoldStrategy,
    cell_of: &[usize],
    strip_axis: Option<Vec2>,
    preferred_3d_tangent: Option<foldcraft_math::Vec3>,
    heap: &mut BinaryHeap<CandidateEdge>,
) {
    let Some(edge_ids) = mesh.face_edges(face_id) else {
        return;
    };
    let center = tri_centroid_2d(tri_2d);
    let from_cell = cell_of[face_id];
    for (slot, edge_id) in edge_ids.into_iter().enumerate() {
        if forced_cuts.contains(&edge_id) {
            continue;
        }
        let edge = &mesh.edges()[edge_id];
        if let Some(other_face) = edge.other_face(face_id)
            && !visited[other_face]
        {
            let p0 = tri_2d[slot];
            let p1 = tri_2d[(slot + 1) % 3];
            let mid = Vec2::new(f64::midpoint(p0.x, p1.x), f64::midpoint(p0.y, p1.y));
            let hint_opt = (mid - center).normalized();
            let can_continue = strategy.is_strip_like()
                && has_unvisited_continuation(
                    mesh,
                    other_face,
                    from_cell,
                    visited,
                    forced_cuts,
                    cell_of,
                );
            heap.push(CandidateEdge {
                priority: edge_join_priority(
                    mesh,
                    edge_id,
                    face_id,
                    other_face,
                    flat_threshold_rad,
                    preferred_joins,
                    strategy,
                    cell_of,
                    hint_opt,
                    strip_axis,
                    preferred_3d_tangent,
                    can_continue,
                ),
                edge_id,
                from_face: face_id,
                to_face: other_face,
            });
        }
    }
}

/// Traces a smooth 3D edge loop in both directions from `start_edge_id`.
///
/// Used by `Shift+Click` in Cut/Join mode to cut or join an entire strip/ring seam
/// in a single click. Prefers structural (non-flat) edges continuing straightest at each vertex.
pub fn find_edge_loop(mesh: &Mesh, start_edge_id: usize, flat_threshold_rad: f64) -> Vec<usize> {
    const MAX_LOOP_EDGES: usize = 256;
    const MIN_CONTINUE_COS: f64 = 0.45; // <= ~63° deflection between consecutive loop edges

    let edges = mesh.edges();
    let Some(start) = edges.get(start_edge_id) else {
        return Vec::new();
    };
    if start.is_boundary() {
        return vec![start_edge_id];
    }

    let mut vertex_edges: HashMap<usize, Vec<usize>> = HashMap::new();
    for (eid, e) in edges.iter().enumerate() {
        if !e.is_boundary() {
            vertex_edges.entry(e.v0).or_default().push(eid);
            vertex_edges.entry(e.v1).or_default().push(eid);
        }
    }

    let verts = mesh.vertices();
    let start_is_flat = start.dihedral_angle_rad.abs() <= flat_threshold_rad;

    let mut result = vec![start_edge_id];
    let mut seen: BTreeSet<usize> = BTreeSet::new();
    seen.insert(start_edge_id);

    for &(initial_prev, initial_curr) in &[(start.v0, start.v1), (start.v1, start.v0)] {
        let mut prev_v = initial_prev;
        let mut curr_v = initial_curr;
        let mut curr_edge = start_edge_id;

        while result.len() < MAX_LOOP_EDGES {
            let Some(dir_in) = (verts[curr_v] - verts[prev_v]).normalized() else {
                break;
            };
            let Some(inc) = vertex_edges.get(&curr_v) else {
                break;
            };

            let mut best: Option<(f64, usize, usize)> = None;
            for &cand_eid in inc {
                if cand_eid == curr_edge {
                    continue;
                }
                let ce = &edges[cand_eid];
                let next_v = if ce.v0 == curr_v { ce.v1 } else { ce.v0 };
                let Some(dir_out) = (verts[next_v] - verts[curr_v]).normalized() else {
                    continue;
                };
                let dot = dir_in.dot(dir_out);
                if dot < MIN_CONTINUE_COS {
                    continue;
                }
                let cand_is_flat = ce.dihedral_angle_rad.abs() <= flat_threshold_rad;
                // Avoid hopping onto flat quad diagonals when tracing a structural (non-flat) loop.
                if !start_is_flat && cand_is_flat {
                    continue;
                }
                let score = dot + if cand_is_flat == start_is_flat { 0.1 } else { 0.0 };
                if best.is_none_or(|(b_score, _, _)| score > b_score) {
                    best = Some((score, cand_eid, next_v));
                }
            }

            let Some((_, next_eid, next_v)) = best else {
                break;
            };
            if !seen.insert(next_eid) {
                break;
            }
            result.push(next_eid);
            prev_v = curr_v;
            curr_v = next_v;
            curr_edge = next_eid;
        }
    }

    result
}

fn find_directed_edge_in_face(
    mesh: &Mesh,
    face_id: usize,
    tri: [usize; 3],
    tri_2d: [Vec2; 3],
    target_edge_id: usize,
) -> Option<(usize, usize, Vec2, Vec2)> {
    let f_edges = mesh.face_edges(face_id)?;
    for (slot, &eid) in f_edges.iter().enumerate() {
        if eid == target_edge_id {
            let next = (slot + 1) % 3;
            return Some((tri[slot], tri[next], tri_2d[slot], tri_2d[next]));
        }
    }
    None
}

fn build_island(
    island_id: usize,
    mesh: &Mesh,
    mut faces: Vec<UnfoldedFace>,
    island_joined_edges: &BTreeSet<usize>,
    flat_threshold_rad: f64,
) -> UnfoldedIsland {
    let mut raw_bbox = BBox2::empty();
    for f in &faces {
        for &p in &f.vertices_2d {
            raw_bbox.expand_point(p);
        }
    }
    let origin = if raw_bbox.is_valid() {
        raw_bbox.min
    } else {
        Vec2::ZERO
    };

    let mut local_bbox = BBox2::empty();
    for f in &mut faces {
        for p in &mut f.vertices_2d {
            *p -= origin;
            local_bbox.expand_point(*p);
        }
    }

    let mut edges = Vec::new();
    let mut emitted_joined = BTreeSet::new();

    for f in &faces {
        let Some(f_edge_ids) = mesh.face_edges(f.face_id) else {
            continue;
        };
        for (slot, &edge_id) in f_edge_ids.iter().enumerate() {
            let next = (slot + 1) % 3;
            let p0 = f.vertices_2d[slot];
            let p1 = f.vertices_2d[next];
            let mesh_edge = &mesh.edges()[edge_id];

            if island_joined_edges.contains(&edge_id) {
                if emitted_joined.insert(edge_id) {
                    let kind = match classify_fold(mesh_edge.dihedral_angle_rad, flat_threshold_rad)
                    {
                        FoldKind::Mountain => PatternEdgeKind::Mountain,
                        FoldKind::Valley => PatternEdgeKind::Valley,
                        FoldKind::Flat => PatternEdgeKind::Flat,
                        FoldKind::Boundary => PatternEdgeKind::Cut,
                    };
                    edges.push(IslandEdge {
                        mesh_edge_id: edge_id,
                        p0,
                        p1,
                        kind,
                        dihedral_angle_rad: mesh_edge.dihedral_angle_rad,
                        pair_id: None,
                        has_flap: false,
                        is_cutout: false,
                        is_cardboard_stop: false,
                    });
                }
            } else {
                edges.push(IslandEdge {
                    mesh_edge_id: edge_id,
                    p0,
                    p1,
                    kind: PatternEdgeKind::Cut,
                    dihedral_angle_rad: mesh_edge.dihedral_angle_rad,
                    pair_id: None,
                    has_flap: false,
                    is_cutout: false,
                    is_cardboard_stop: false,
                });
            }
        }
    }

    let component_name = faces
        .first()
        .and_then(|f| mesh.face_component_name(f.face_id))
        .map(str::to_string);

    UnfoldedIsland {
        id: island_id,
        faces,
        edges,
        flaps: Vec::new(),
        local_bbox,
        transform: Transform2D::IDENTITY,
        component_name,
        is_rolled_tube: false,
        backing: crate::ComponentBacking::Paper,
            footprints: Vec::new(),
            phase_marks: Vec::new(),
            quantity: 1,
            is_grouped_duplicate: false,
    }
}

/// Saved island payload `(island_id, transform, faces[(face_id, local_2d_verts)])`
/// for lossless `.foldcraft` project restoration.
pub type SavedIslandData = (usize, Transform2D, Vec<(usize, [Vec2; 3])>);

/// Reconstructs an exact `UnfoldedPattern` from saved per-island local 2D face geometry,
/// transforms, and `joined_edges` (used when loading `.foldcraft` project files so every
/// manual Cut/Join, island drag/rotation, and flap override restores bit-for-bit without re-unfolding).
#[allow(clippy::too_many_lines)]
pub fn rebuild_pattern_from_saved_islands(
    mesh: &Mesh,
    config: &UnfoldConfig,
    flap_overrides: &BTreeMap<usize, FlapPlacement>,
    joined_edges: BTreeSet<usize>,
    saved_islands: Vec<SavedIslandData>,
) -> UnfoldedPattern {
    let flat_threshold_rad = config.flat_angle_threshold_deg.to_radians();
    let edge_count = mesh.edges().len();
    let valid_joined: BTreeSet<usize> = joined_edges
        .into_iter()
        .filter(|&eid| eid < edge_count)
        .collect();

    let mut islands: Vec<UnfoldedIsland> = Vec::with_capacity(saved_islands.len());

    for (island_id, transform, raw_faces) in saved_islands {
        let mut faces: Vec<UnfoldedFace> = Vec::with_capacity(raw_faces.len());
        let mut face_set: BTreeSet<usize> = BTreeSet::new();
        for (face_id, vertices_2d) in raw_faces {
            if face_id < mesh.faces().len() && face_set.insert(face_id) {
                faces.push(UnfoldedFace {
                    face_id,
                    vertices_2d,
                    material_id: mesh.face_material_index(face_id),
                    uvs: mesh.face_uvs(face_id),
                });
            }
        }
        if faces.is_empty() {
            continue;
        }

        let mut edges = Vec::new();
        let mut emitted_joined = BTreeSet::new();
        for f in &faces {
            let Some(f_edge_ids) = mesh.face_edges(f.face_id) else {
                continue;
            };
            for (slot, &edge_id) in f_edge_ids.iter().enumerate() {
                let next = (slot + 1) % 3;
                let p0 = f.vertices_2d[slot];
                let p1 = f.vertices_2d[next];
                let mesh_edge = &mesh.edges()[edge_id];
                let is_internal_join = valid_joined.contains(&edge_id)
                    && mesh_edge
                        .other_face(f.face_id)
                        .is_some_and(|other| face_set.contains(&other));

                if is_internal_join {
                    if emitted_joined.insert(edge_id) {
                        let kind =
                            match classify_fold(mesh_edge.dihedral_angle_rad, flat_threshold_rad) {
                                FoldKind::Mountain => PatternEdgeKind::Mountain,
                                FoldKind::Valley => PatternEdgeKind::Valley,
                                FoldKind::Flat => PatternEdgeKind::Flat,
                                FoldKind::Boundary => PatternEdgeKind::Cut,
                            };
                        edges.push(IslandEdge {
                            mesh_edge_id: edge_id,
                            p0,
                            p1,
                            kind,
                            dihedral_angle_rad: mesh_edge.dihedral_angle_rad,
                            pair_id: None,
                            has_flap: false,
                            is_cutout: false,
                        is_cardboard_stop: false,
                        });
                    }
                } else {
                    edges.push(IslandEdge {
                        mesh_edge_id: edge_id,
                        p0,
                        p1,
                        kind: PatternEdgeKind::Cut,
                        dihedral_angle_rad: mesh_edge.dihedral_angle_rad,
                        pair_id: None,
                        has_flap: false,
                        is_cutout: false,
                        is_cardboard_stop: false,
                    });
                }
            }
        }

        let component_name = faces
            .first()
            .and_then(|f| mesh.face_component_name(f.face_id))
            .map(str::to_string);

        let mut island = UnfoldedIsland {
            id: island_id,
            faces,
            edges,
            flaps: Vec::new(),
            local_bbox: BBox2::empty(),
            transform,
            component_name,
            is_rolled_tube: false,
            backing: crate::ComponentBacking::Paper,
            footprints: Vec::new(),
            phase_marks: Vec::new(),
            quantity: 1,
            is_grouped_duplicate: false,
        };
        island.recompute_local_bbox();
        islands.push(island);
    }

    crate::generate_flaps_and_pair_ids_with_scale(
        mesh,
        &mut islands,
        &config.flaps,
        flap_overrides,
        flat_threshold_rad,
        config.overlap_epsilon_mm,
        config.scale,
    );
    for island in &mut islands {
        island.recompute_local_bbox();
    }

    let cut_edges: BTreeSet<usize> = (0..edge_count)
        .filter(|eid| !valid_joined.contains(eid))
        .collect();

    let mut pattern = UnfoldedPattern {
        islands,
        joined_edges: valid_joined,
        cut_edges,
        sheet_bbox: BBox2::empty(),
    };
    pattern.recompute_sheet_bbox();
    pattern
}

/// Builds a symmetric gluing-adjacency graph across islands from shared cut edges (`mesh_edge_id`),
/// weighted by total shared cut-seam length in millimeters.
fn build_island_adjacency(islands: &[UnfoldedIsland]) -> Vec<BTreeMap<usize, f64>> {
    let n = islands.len();
    let mut adj: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); n];
    let mut cut_occs: HashMap<usize, Vec<(usize, f64)>> = HashMap::new();

    for (idx, island) in islands.iter().enumerate() {
        for edge in &island.edges {
            if edge.kind == PatternEdgeKind::Cut {
                let len = edge.p0.distance(edge.p1);
                cut_occs.entry(edge.mesh_edge_id).or_default().push((idx, len));
            }
        }
    }

    for occs in cut_occs.values() {
        if occs.len() == 2 {
            let (a, len_a) = occs[0];
            let (b, len_b) = occs[1];
            if a != b {
                let w = f64::midpoint(len_a, len_b).max(1e-3);
                *adj[a].entry(b).or_insert(0.0) += w;
                *adj[b].entry(a).or_insert(0.0) += w;
            }
        }
    }
    adj
}

/// Orders islands into a gluing-locality sequence so strips that glue together are visited
/// consecutively (monotonically sweeping ribbon chains from one end to the other).
#[allow(clippy::too_many_lines)]
fn compute_adjacency_order(
    islands: &[UnfoldedIsland],
    adj: &[BTreeMap<usize, f64>],
) -> Vec<usize> {
    let n = islands.len();
    if n <= 1 {
        return (0..n).collect();
    }

    let areas: Vec<f64> = islands
        .iter()
        .map(|isl| isl.local_bbox.width().max(1.0) * isl.local_bbox.height().max(1.0))
        .collect();
    let spans: Vec<f64> = islands
        .iter()
        .map(|isl| isl.local_bbox.width().max(isl.local_bbox.height()))
        .collect();

    // Find connected components in the gluing graph, ordered by total area descending.
    let mut comp_seen = vec![false; n];
    let mut components: Vec<(f64, Vec<usize>)> = Vec::new();
    for start in 0..n {
        if comp_seen[start] {
            continue;
        }
        let mut stack = vec![start];
        let mut nodes = Vec::new();
        let mut total_area = 0.0;
        comp_seen[start] = true;
        while let Some(u) = stack.pop() {
            nodes.push(u);
            total_area += areas[u];
            for &v in adj[u].keys() {
                if !comp_seen[v] {
                    comp_seen[v] = true;
                    stack.push(v);
                }
            }
        }
        components.push((total_area, nodes));
    }
    components.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut placed = vec![false; n];
    let mut order = Vec::with_capacity(n);

    for (_, comp) in components {
        if comp.len() == 1 {
            placed[comp[0]] = true;
            order.push(comp[0]);
            continue;
        }

        // Start from an extremal boundary strip (minimum adjacency degree, tie-break by longest span)
        // so parallel ribbon groups sweep monotonically 1 -> 2 -> 3 -> 4 rather than jumping out from the middle.
        let mut seed = comp[0];
        for &u in &comp[1..] {
            let deg_u = adj[u].len();
            let deg_s = adj[seed].len();
            if deg_u < deg_s
                || (deg_u == deg_s && spans[u] > spans[seed] + 1e-3)
                || (deg_u == deg_s && (spans[u] - spans[seed]).abs() <= 1e-3 && u < seed)
            {
                seed = u;
            }
        }

        placed[seed] = true;
        order.push(seed);
        let mut recent: Vec<usize> = vec![seed];
        let mut frontier: BTreeSet<usize> = adj[seed]
            .keys()
            .copied()
            .filter(|&nbr| !placed[nbr])
            .collect();
        let mut remaining = comp.len() - 1;

        while remaining > 0 {
            let last = *recent.last().unwrap_or(&seed);
            let mut best: Option<(f64, usize)> = None;

            for &cand in &frontier {
                if placed[cand] {
                    continue;
                }
                let direct_last = adj[last].get(&cand).copied().unwrap_or(0.0);
                let recent_sum: f64 = recent
                    .iter()
                    .rev()
                    .take(5)
                    .enumerate()
                    .map(|(k, &prev)| adj[prev].get(&cand).copied().unwrap_or(0.0) / (k as f64 + 1.0))
                    .sum();
                let placed_sum: f64 = adj[cand]
                    .iter()
                    .filter(|&(&nbr, _)| placed[nbr])
                    .map(|(_, &w)| w)
                    .sum();
                if placed_sum <= 0.0 {
                    continue;
                }
                let leaf_bonus = if adj[cand].len() <= 2 { 1.12 } else { 1.0 };
                let score = (direct_last * 4.0 + recent_sum * 2.0 + placed_sum) * leaf_bonus;
                if best.is_none_or(|(bs, bi)| {
                    score > bs + 1e-6 || ((score - bs).abs() <= 1e-6 && spans[cand] > spans[bi])
                }) {
                    best = Some((score, cand));
                }
            }

            let next = best
                .map(|(_, idx)| idx)
                .or_else(|| comp.iter().copied().find(|&u| !placed[u]));
            let Some(chosen) = next else {
                break;
            };
            placed[chosen] = true;
            frontier.remove(&chosen);
            for &nbr in adj[chosen].keys() {
                if !placed[nbr] {
                    frontier.insert(nbr);
                }
            }
            order.push(chosen);
            recent.push(chosen);
            remaining -= 1;
        }
    }

    order
}

#[derive(Clone, Copy)]
struct CutEdgeLocal {
    island_idx: usize,
    /// Midpoint relative to the island's `local_bbox.min`.
    mid: Vec2,
    /// Unit outward normal pointing away from the island interior (toward the gluing partner).
    outward: Vec2,
    len: f64,
    has_flap: bool,
}

#[derive(Clone, Copy)]
struct SeamAnchor {
    nbr_mid: Vec2,
    nbr_out: Vec2,
    my_mid_raw: Vec2,
    my_out_raw: Vec2,
    weight: f64,
}

struct RotatedAnchor {
    my_mid_rot: Vec2,
    nbr_mid: Vec2,
    nbr_out: Vec2,
    facing_cost: f64,
    weight: f64,
}

fn rotate_cardinal_vec(v: Vec2, rot_k: u8) -> Vec2 {
    match rot_k & 3 {
        0 => v,
        1 => Vec2::new(-v.y, v.x),
        2 => Vec2::new(-v.x, -v.y),
        _ => Vec2::new(v.y, -v.x),
    }
}

fn rotate_cardinal_point(p: Vec2, raw_w: f64, raw_h: f64, rot_k: u8) -> Vec2 {
    match rot_k & 3 {
        0 => p,
        1 => Vec2::new(raw_h - p.y, p.x),
        2 => Vec2::new(raw_w - p.x, raw_h - p.y),
        _ => Vec2::new(p.y, raw_w - p.x),
    }
}

fn rotated_size(raw_w: f64, raw_h: f64, rot_k: u8) -> (f64, f64) {
    if rot_k & 1 == 0 {
        (raw_w, raw_h)
    } else {
        (raw_h, raw_w)
    }
}

/// Computes a unit outward normal for a cut edge in island-local 2D coordinates.
fn cut_edge_outward_normal(island: &UnfoldedIsland, edge: &IslandEdge) -> Vec2 {
    let mid = (edge.p0 + edge.p1) * 0.5;
    let Some(dir) = (edge.p1 - edge.p0).normalized() else {
        return Vec2::new(0.0, 1.0);
    };
    let perp = Vec2::new(-dir.y, dir.x);

    // If a glue flap is attached to this edge, the flap centroid directly gives the outward side.
    if let Some(flap) = island
        .flaps
        .iter()
        .find(|f| f.mesh_edge_id == edge.mesh_edge_id)
    {
        let mut fc = Vec2::ZERO;
        for &p in &flap.polygon {
            fc += p;
        }
        if !flap.polygon.is_empty() {
            fc = fc * (1.0 / (flap.polygon.len() as f64));
            let to_flap = fc - mid;
            if to_flap.length_sq() > 1e-9 {
                return if to_flap.dot(perp) >= 0.0 { perp } else { -perp };
            }
        }
    }

    // Otherwise orient away from the owning triangle's centroid (exact even for concave islands).
    let mut best_face: Option<(f64, Vec2)> = None;
    for f in &island.faces {
        let mut d0 = f64::INFINITY;
        let mut d1 = f64::INFINITY;
        for &v in &f.vertices_2d {
            d0 = d0.min((v - edge.p0).length_sq());
            d1 = d1.min((v - edge.p1).length_sq());
        }
        let err = d0 + d1;
        if best_face.is_none_or(|(be, _)| err < be) {
            best_face = Some((err, tri_centroid_2d(f.vertices_2d)));
        }
    }
    if let Some((_, face_c)) = best_face {
        let to_face = face_c - mid;
        if to_face.length_sq() > 1e-12 {
            return if to_face.dot(perp) < 0.0 { perp } else { -perp };
        }
    }
    perp
}

/// Maps each `mesh_edge_id` to its cut-edge occurrences (midpoint relative to `local_bbox.min`).
fn build_cut_edge_map(islands: &[UnfoldedIsland]) -> HashMap<usize, Vec<CutEdgeLocal>> {
    let mut map: HashMap<usize, Vec<CutEdgeLocal>> = HashMap::new();
    for (idx, island) in islands.iter().enumerate() {
        let origin = if island.local_bbox.is_valid() {
            island.local_bbox.min
        } else {
            Vec2::ZERO
        };
        for edge in &island.edges {
            if edge.kind == PatternEdgeKind::Cut {
                let len = edge.p0.distance(edge.p1);
                if len <= 1e-6 {
                    continue;
                }
                let mid = (edge.p0 + edge.p1) * 0.5 - origin;
                let outward = cut_edge_outward_normal(island, edge);
                map.entry(edge.mesh_edge_id).or_default().push(CutEdgeLocal {
                    island_idx: idx,
                    mid,
                    outward,
                    len,
                    has_flap: edge.has_flap,
                });
            }
        }
    }
    map
}

struct MaxRectsPage {
    free_rects: Vec<BBox2>,
    used_bbox: BBox2,
    /// Placed items on this page: `(island_idx, page_local_bbox, rot_k)`.
    placed: Vec<(usize, BBox2, u8)>,
}

impl MaxRectsPage {
    fn new(margin: f64, usable_w: f64, usable_h: f64) -> Self {
        Self {
            free_rects: vec![BBox2 {
                min: Vec2::new(margin, margin),
                max: Vec2::new(margin + usable_w, margin + usable_h),
            }],
            used_bbox: BBox2::empty(),
            placed: Vec::new(),
        }
    }

    fn used_area(&self) -> f64 {
        if self.used_bbox.is_valid() {
            self.used_bbox.width() * self.used_bbox.height()
        } else {
            0.0
        }
    }

    /// Finds the best placement `(min_pt, w, h, rot_k, score)` inside this page's free rects,
    /// testing all 4 cardinal rotations (`0°/90°/180°/270°`) so glued edges and flaps face
    /// each other closely while keeping the used paper area compact.
    #[allow(clippy::too_many_lines)]
    fn find_best_slot(
        &self,
        raw_w: f64,
        raw_h: f64,
        anchors: &[SeamAnchor],
        spacing: f64,
    ) -> Option<(Vec2, f64, f64, u8, f64)> {
        let mut best: Option<(Vec2, f64, f64, u8, f64)> = None;
        let old_area = self.used_area();
        let total_w: f64 = anchors.iter().map(|a| a.weight).sum();

        for rot_k in 0..4u8 {
            let (w, h) = rotated_size(raw_w, raw_h, rot_k);
            let rot_anchors: Vec<RotatedAnchor> = anchors
                .iter()
                .map(|a| {
                    let my_mid_rot = rotate_cardinal_point(a.my_mid_raw, raw_w, raw_h, rot_k);
                    let my_out_rot = rotate_cardinal_vec(a.my_out_raw, rot_k);
                    RotatedAnchor {
                        my_mid_rot,
                        nbr_mid: a.nbr_mid,
                        nbr_out: a.nbr_out,
                        // 0.0 when outward normals are anti-parallel (edges/flaps face each other).
                        facing_cost: f64::midpoint(1.0, my_out_rot.dot(a.nbr_out)),
                        weight: a.weight,
                    }
                })
                .collect();

            let weighted_ideal = if total_w > 0.0 {
                let mut sum = Vec2::ZERO;
                for a in &rot_anchors {
                    sum += (a.nbr_mid + a.nbr_out * spacing - a.my_mid_rot) * a.weight;
                }
                Some(sum * (1.0 / total_w))
            } else {
                None
            };
            let strongest_ideal = rot_anchors
                .iter()
                .max_by(|a, b| a.weight.total_cmp(&b.weight))
                .map(|a| a.nbr_mid + a.nbr_out * spacing - a.my_mid_rot);

            let rot_tie_break = match rot_k {
                0 => 0.0,
                2 => 2.0,
                _ => 6.0,
            };

            for &fr in &self.free_rects {
                let fw = fr.width();
                let fh = fr.height();
                if w > fw + 1e-3 || h > fh + 1e-3 {
                    continue;
                }
                let max_x = (fr.max.x - w).max(fr.min.x);
                let max_y = (fr.max.y - h).max(fr.min.y);
                let short_side_fit = (fw - w).min(fh - h).max(0.0);

                let mut candidates = [Vec2::ZERO; 10];
                candidates[0] = fr.min;
                let mut cand_count = 1usize;
                if let Some(ideal) = weighted_ideal {
                    let ix = ideal.x.clamp(fr.min.x, max_x);
                    let iy = ideal.y.clamp(fr.min.y, max_y);
                    candidates[1] = Vec2::new(max_x, fr.min.y);
                    candidates[2] = Vec2::new(fr.min.x, max_y);
                    candidates[3] = Vec2::new(max_x, max_y);
                    candidates[4] = Vec2::new(ix, iy);
                    candidates[5] = Vec2::new(ix, fr.min.y);
                    candidates[6] = Vec2::new(fr.min.x, iy);
                    candidates[7] = Vec2::new(ix, max_y);
                    candidates[8] = Vec2::new(max_x, iy);
                    cand_count = 9;
                    if let Some(strong) = strongest_ideal {
                        candidates[9] = Vec2::new(
                            strong.x.clamp(fr.min.x, max_x),
                            strong.y.clamp(fr.min.y, max_y),
                        );
                        cand_count = 10;
                    }
                }

                for &pos in &candidates[..cand_count] {
                    let placed_box = BBox2 {
                        min: pos,
                        max: Vec2::new(pos.x + w, pos.y + h),
                    };
                    let mut new_used = self.used_bbox;
                    new_used.expand_point(placed_box.min);
                    new_used.expand_point(placed_box.max);
                    let area_growth = (new_used.width() * new_used.height() - old_area).max(0.0);

                    let score = if total_w > 0.0 {
                        let mut dist_sum = 0.0;
                        let mut facing_sum = 0.0;
                        let mut side_sum = 0.0;
                        for a in &rot_anchors {
                            let my_mid = pos + a.my_mid_rot;
                            let delta = my_mid - a.nbr_mid;
                            let d = delta.length();
                            dist_sum += d * a.weight;
                            facing_sum += a.facing_cost * a.weight;
                            let side_cost = if d > 1e-6 {
                                (1.0 - (delta * (1.0 / d)).dot(a.nbr_out)) * 0.5
                            } else {
                                0.0
                            };
                            side_sum += side_cost * a.weight;
                        }
                        let inv_w = 1.0 / total_w;
                        let seam_score = (dist_sum * inv_w) * 3.0
                            + (facing_sum * inv_w) * 42.0
                            + (side_sum * inv_w) * 46.0;
                        let compact_score =
                            area_growth * 0.004 + short_side_fit * 0.30 + pos.y * 0.12 + pos.x * 0.04;
                        seam_score + compact_score + rot_tie_break
                    } else {
                        area_growth * 0.015
                            + short_side_fit * 0.50
                            + pos.y * 0.16
                            + pos.x * 0.06
                            + rot_tie_break
                    };

                    if best.is_none_or(|b| score < b.4 - 1e-6) {
                        best = Some((pos, w, h, rot_k, score));
                    }
                }
            }
        }
        best
    }

    /// Commits a placed rectangle and updates the MaxRects free-space list with `spacing` clearance.
    fn commit_placement(&mut self, island_idx: usize, placed_box: BBox2, rot_k: u8, spacing: f64) {
        self.placed.push((island_idx, placed_box, rot_k));
        self.used_bbox.expand_point(placed_box.min);
        self.used_bbox.expand_point(placed_box.max);
        let excl = BBox2 {
            min: Vec2::new(placed_box.min.x - spacing, placed_box.min.y - spacing),
            max: Vec2::new(placed_box.max.x + spacing, placed_box.max.y + spacing),
        };

        let mut next_free: Vec<BBox2> = Vec::with_capacity(self.free_rects.len() + 4);
        for fr in &self.free_rects {
            if fr.max.x <= excl.min.x + 1e-6
                || fr.min.x >= excl.max.x - 1e-6
                || fr.max.y <= excl.min.y + 1e-6
                || fr.min.y >= excl.max.y - 1e-6
            {
                next_free.push(*fr);
                continue;
            }
            if excl.min.x > fr.min.x + 1e-2 {
                next_free.push(BBox2 {
                    min: fr.min,
                    max: Vec2::new(excl.min.x, fr.max.y),
                });
            }
            if excl.max.x < fr.max.x - 1e-2 {
                next_free.push(BBox2 {
                    min: Vec2::new(excl.max.x, fr.min.y),
                    max: fr.max,
                });
            }
            if excl.min.y > fr.min.y + 1e-2 {
                next_free.push(BBox2 {
                    min: fr.min,
                    max: Vec2::new(fr.max.x, excl.min.y),
                });
            }
            if excl.max.y < fr.max.y - 1e-2 {
                next_free.push(BBox2 {
                    min: Vec2::new(fr.min.x, excl.max.y),
                    max: fr.max,
                });
            }
        }

        // Prune free rectangles strictly contained inside another free rectangle.
        let mut pruned: Vec<BBox2> = Vec::with_capacity(next_free.len());
        for (i, a) in next_free.iter().enumerate() {
            let contained = next_free.iter().enumerate().any(|(j, b)| {
                i != j
                    && a.min.x >= b.min.x - 1e-4
                    && a.min.y >= b.min.y - 1e-4
                    && a.max.x <= b.max.x + 1e-4
                    && a.max.y <= b.max.y + 1e-4
            });
            if !contained {
                pruned.push(*a);
            }
        }
        if pruned.len() > 128 {
            pruned.sort_by(|a, b| {
                (b.width() * b.height()).total_cmp(&(a.width() * a.height()))
            });
            pruned.truncate(128);
        }
        self.free_rects = pruned;
    }
}

/// Adjacency-clustered, multi-page, seam-aligned 2D MaxRects packer.
///
/// Groups islands that glue together onto the same page and rotates them among
/// `0°/90°/180°/270°` so matching gluing edges and flaps face each other closely,
/// fills leftover pockets on earlier pages before opening new sheets, and strictly
/// guarantees `island_spacing_mm` clearance and printable page margins.
///
/// When `config.separate_backing_sheets` is enabled and multiple `ComponentBacking` materials
/// are present (e.g. normal paper + 1.5 mm cardboard-mounted parts), each material group starts
/// cleanly on its own print sheet so a full sheet can be spray-mounted onto cardboard at once.
pub fn pack_islands_shelf(islands: &mut [UnfoldedIsland], config: &UnfoldConfig) {
    for island in islands.iter_mut() {
        island.recompute_local_bbox();
    }
    if islands.is_empty() {
        return;
    }

    let mut groups: BTreeSet<crate::ComponentBacking> = BTreeSet::new();
    for island in islands.iter() {
        if !island.is_grouped_duplicate {
            groups.insert(island.backing);
        }
    }

    if !config.separate_backing_sheets || groups.len() <= 1 {
        let mask: Vec<bool> = islands.iter().map(|isl| !isl.is_grouped_duplicate).collect();
        if mask.iter().any(|&v| v) {
            pack_island_subset_into_pages(islands, &mask, config, 0);
        }
        return;
    }

    let mut page_col_offset = 0usize;
    for backing in groups {
        let mask: Vec<bool> = islands
            .iter()
            .map(|isl| !isl.is_grouped_duplicate && isl.backing == backing)
            .collect();
        if mask.iter().any(|&v| v) {
            page_col_offset += pack_island_subset_into_pages(islands, &mask, config, page_col_offset);
        }
    }
}

#[allow(clippy::too_many_lines)]
fn pack_island_subset_into_pages(
    islands: &mut [UnfoldedIsland],
    in_subset: &[bool],
    config: &UnfoldConfig,
    page_col_offset: usize,
) -> usize {
    let pw = config.page_width_mm.max(40.0);
    let ph = config.page_height_mm.max(40.0);
    let margin = config.page_margin_mm.clamp(0.0, pw.min(ph) * 0.35);
    let usable_w = (pw - 2.0 * margin).max(20.0);
    let usable_h = (ph - 2.0 * margin).max(20.0);
    let spacing = config.island_spacing_mm.max(0.0);

    let adj = build_island_adjacency(islands);
    let cut_edge_map = build_cut_edge_map(islands);
    let mut island_shared_edges: Vec<Vec<usize>> = vec![Vec::new(); islands.len()];
    for (&eid, occs) in &cut_edge_map {
        if occs.len() == 2
            && occs[0].island_idx != occs[1].island_idx
            && in_subset[occs[0].island_idx]
            && in_subset[occs[1].island_idx]
        {
            island_shared_edges[occs[0].island_idx].push(eid);
            island_shared_edges[occs[1].island_idx].push(eid);
        }
    }

    let has_any_seam = island_shared_edges.iter().any(|m| !m.is_empty());
    let order: Vec<usize> = if has_any_seam {
        compute_adjacency_order(islands, &adj)
            .into_iter()
            .filter(|&idx| in_subset[idx])
            .collect()
    } else {
        let mut fallback: Vec<usize> = (0..islands.len()).filter(|&idx| in_subset[idx]).collect();
        fallback.sort_by(|&a, &b| {
            islands[b]
                .local_bbox
                .height()
                .total_cmp(&islands[a].local_bbox.height())
                .then_with(|| {
                    islands[b]
                        .local_bbox
                        .width()
                        .total_cmp(&islands[a].local_bbox.width())
                })
        });
        fallback
    };

    let mut pages: Vec<MaxRectsPage> = vec![MaxRectsPage::new(margin, usable_w, usable_h)];
    let mut island_page: Vec<Option<(usize, BBox2, u8)>> = vec![None; islands.len()];

    for idx in order {
        let raw_w = islands[idx].local_bbox.width();
        let raw_h = islands[idx].local_bbox.height();

        // Group seam anchors by the page of the already-placed gluing partner.
        let mut page_anchors: BTreeMap<usize, (f64, Vec<SeamAnchor>)> = BTreeMap::new();
        for &eid in &island_shared_edges[idx] {
            let Some(occs) = cut_edge_map.get(&eid) else {
                continue;
            };
            let (me, nbr) = if occs[0].island_idx == idx {
                (occs[0], occs[1])
            } else {
                (occs[1], occs[0])
            };
            let Some((p_idx, nbr_box, nbr_rot)) = island_page[nbr.island_idx] else {
                continue;
            };
            let nbr_raw_w = islands[nbr.island_idx].local_bbox.width();
            let nbr_raw_h = islands[nbr.island_idx].local_bbox.height();
            let nbr_mid =
                nbr_box.min + rotate_cardinal_point(nbr.mid, nbr_raw_w, nbr_raw_h, nbr_rot);
            let nbr_out = rotate_cardinal_vec(nbr.outward, nbr_rot);
            let flap_bonus = if me.has_flap || nbr.has_flap {
                1.25
            } else {
                1.0
            };
            let w = f64::midpoint(me.len, nbr.len).max(1e-3) * flap_bonus;
            let entry = page_anchors.entry(p_idx).or_insert((0.0, Vec::new()));
            entry.0 += w;
            entry.1.push(SeamAnchor {
                nbr_mid,
                nbr_out,
                my_mid_raw: me.mid,
                my_out_raw: me.outward,
                weight: w,
            });
        }

        // Check affinity pages first (strongest shared seam first), then all remaining pages
        // in ascending order so leftover gaps on earlier sheets are filled before adding a page.
        let mut candidate_pages: Vec<usize> = page_anchors.keys().copied().collect();
        candidate_pages.sort_by(|&a, &b| {
            let wa = page_anchors.get(&a).map_or(0.0, |v| v.0);
            let wb = page_anchors.get(&b).map_or(0.0, |v| v.0);
            wb.total_cmp(&wa).then_with(|| a.cmp(&b))
        });
        for p_idx in 0..pages.len() {
            if !candidate_pages.contains(&p_idx) {
                candidate_pages.push(p_idx);
            }
        }

        let mut chosen: Option<(usize, Vec2, f64, f64, u8)> = None;
        for &p_idx in &candidate_pages {
            let anchors = page_anchors
                .get(&p_idx)
                .map_or(&[][..], |v| v.1.as_slice());
            if let Some((pos, w, h, rot_k, _)) =
                pages[p_idx].find_best_slot(raw_w, raw_h, anchors, spacing)
            {
                chosen = Some((p_idx, pos, w, h, rot_k));
                break;
            }
        }

        let last_page = pages.len() - 1;
        let (page_col, local_min, w, h, rot_k) = if let Some(hit) = chosen {
            hit
        } else {
            // Open a new page if no existing page has room.
            let new_page_idx = if pages[last_page].placed.is_empty() {
                last_page
            } else {
                pages.push(MaxRectsPage::new(margin, usable_w, usable_h));
                pages.len() - 1
            };
            let fits_upright = raw_w <= usable_w + 1e-3 && raw_h <= usable_h + 1e-3;
            let fits_rotated = raw_h <= usable_w + 1e-3 && raw_w <= usable_h + 1e-3;
            let rot_k = if fits_upright {
                0
            } else {
                u8::from(fits_rotated || ((raw_w > raw_h) == (usable_h > usable_w)))
            };
            let (box_w, box_h) = rotated_size(raw_w, raw_h, rot_k);
            (new_page_idx, Vec2::new(margin, margin), box_w, box_h, rot_k)
        };

        let placed_box = BBox2 {
            min: local_min,
            max: Vec2::new(local_min.x + w, local_min.y + h),
        };
        pages[page_col].commit_placement(idx, placed_box, rot_k, spacing);
        island_page[idx] = Some((page_col, placed_box, rot_k));

        let global_col = page_col_offset + page_col;
        let target_min = Vec2::new(global_col as f64 * pw + local_min.x, local_min.y);
        let rot = f64::from(rot_k) * std::f64::consts::FRAC_PI_2;
        islands[idx].transform = Transform2D::new(Vec2::ZERO, rot);
        let current_min = islands[idx].sheet_bbox().min;
        islands[idx].transform.translation = target_min - current_min;
    }

    pages.len()
}

/// Converts all faces of `island` into 2D sheet coordinates (mm).
fn island_faces_in_sheet(island: &UnfoldedIsland) -> Vec<UnfoldedFace> {
    island
        .faces
        .iter()
        .map(|f| UnfoldedFace {
            face_id: f.face_id,
            vertices_2d: island.face_sheet_vertices(f),
            material_id: f.material_id,
            uvs: f.uvs,
        })
        .collect()
}

/// Computes the mean centroid of a slice of unfolded faces.
fn faces_mean_centroid(faces: &[UnfoldedFace]) -> Vec2 {
    if faces.is_empty() {
        return Vec2::ZERO;
    }
    let mut sum = Vec2::ZERO;
    for f in faces {
        sum += tri_centroid_2d(f.vertices_2d);
    }
    sum * (1.0 / (faces.len() as f64))
}

/// Rebuilds an `UnfoldedIsland` from faces already positioned in sheet coordinates (mm),
/// keeping every vertex at its exact sheet position (with `transform.rotation_rad == 0.0`).
fn rebuild_island_from_sheet_faces(
    island_id: usize,
    mesh: &Mesh,
    sheet_faces: Vec<UnfoldedFace>,
    global_joined_edges: &BTreeSet<usize>,
    flat_threshold_rad: f64,
) -> UnfoldedIsland {
    let mut raw_bbox = BBox2::empty();
    for f in &sheet_faces {
        for &p in &f.vertices_2d {
            raw_bbox.expand_point(p);
        }
    }
    let sheet_min = if raw_bbox.is_valid() {
        raw_bbox.min
    } else {
        Vec2::ZERO
    };
    let face_set: BTreeSet<usize> = sheet_faces.iter().map(|f| f.face_id).collect();
    let mut local_joined = BTreeSet::new();
    for f in &sheet_faces {
        if let Some(f_edges) = mesh.face_edges(f.face_id) {
            for eid in f_edges {
                if global_joined_edges.contains(&eid)
                    && mesh.edges()[eid]
                        .other_face(f.face_id)
                        .is_some_and(|other| face_set.contains(&other))
                {
                    local_joined.insert(eid);
                }
            }
        }
    }
    let mut island = build_island(
        island_id,
        mesh,
        sheet_faces,
        &local_joined,
        flat_threshold_rad,
    );
    island.transform = Transform2D::new(sheet_min, 0.0);
    island
}

/// Splits a single island locally along a currently-joined `edge_id` without touching any other
/// island on the 2D sheet. Returns `true` if the pattern was modified.
#[allow(clippy::too_many_lines)]
pub fn apply_local_cut_edge(
    pattern: &mut UnfoldedPattern,
    mesh: &Mesh,
    edge_id: usize,
    flat_threshold_rad: f64,
) -> bool {
    let Some(edge) = mesh.edges().get(edge_id) else {
        return false;
    };
    if edge.is_boundary() || !pattern.joined_edges.contains(&edge_id) {
        return false;
    }
    let Some(isl_idx) = pattern
        .islands
        .iter()
        .position(|isl| isl.faces.iter().any(|f| f.face_id == edge.face_a))
    else {
        return false;
    };

    pattern.joined_edges.remove(&edge_id);
    pattern.cut_edges.insert(edge_id);

    let sheet_faces = island_faces_in_sheet(&pattern.islands[isl_idx]);
    let face_to_slot: HashMap<usize, usize> = sheet_faces
        .iter()
        .enumerate()
        .map(|(slot, f)| (f.face_id, slot))
        .collect();

    // Partition this island's faces into connected components over remaining `joined_edges`.
    let mut visited = vec![false; sheet_faces.len()];
    let mut components: Vec<Vec<UnfoldedFace>> = Vec::new();
    for start in 0..sheet_faces.len() {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        let mut stack = vec![start];
        let mut comp = Vec::new();
        while let Some(slot) = stack.pop() {
            let f = sheet_faces[slot];
            comp.push(f);
            if let Some(f_edges) = mesh.face_edges(f.face_id) {
                for eid in f_edges {
                    if !pattern.joined_edges.contains(&eid) {
                        continue;
                    }
                    if let Some(other_fid) = mesh.edges()[eid].other_face(f.face_id)
                        && let Some(&other_slot) = face_to_slot.get(&other_fid)
                        && !visited[other_slot]
                    {
                        visited[other_slot] = true;
                        stack.push(other_slot);
                    }
                }
            }
        }
        components.push(comp);
    }

    if components.is_empty() {
        return false;
    }

    // Keep the largest component pinned in place; nudge any split-off part slightly outward (~6 mm).
    components.sort_by_key(|a| std::cmp::Reverse(a.len()));
    let mut comp_iter = components.into_iter();
    let Some(main_comp) = comp_iter.next() else {
        return false;
    };
    let main_center = faces_mean_centroid(&main_comp);
    pattern.islands[isl_idx] = rebuild_island_from_sheet_faces(
        isl_idx,
        mesh,
        main_comp,
        &pattern.joined_edges,
        flat_threshold_rad,
    );

    for split_comp in comp_iter {
        let split_center = faces_mean_centroid(&split_comp);
        let nudge_dir = (split_center - main_center)
            .normalized()
            .unwrap_or(Vec2::new(1.0, 0.0));

        // Pick the largest small visual separation (up to 6 mm) that does not collide with any
        // existing island on the 2D sheet; falls back cleanly to 0 mm (guaranteed overlap-free).
        let mut chosen_faces = split_comp.clone();
        for dist in [6.0_f64, 3.0, 1.5, 0.0] {
            let nudge = nudge_dir * dist;
            let mut candidate = split_comp.clone();
            if dist > 0.0 {
                for f in &mut candidate {
                    for pt in &mut f.vertices_2d {
                        *pt += nudge;
                    }
                }
            }
            let cand_isl = rebuild_island_from_sheet_faces(
                pattern.islands.len(),
                mesh,
                candidate.clone(),
                &pattern.joined_edges,
                flat_threshold_rad,
            );
            let cand_bb = cand_isl.faces_sheet_bbox();
            let collides = dist > 0.0
                && pattern.islands.iter().any(|other| {
                    other.faces_sheet_bbox().intersects(cand_bb, 1e-3)
                        && islands_strictly_overlap(&cand_isl, other, 1e-3)
                });
            if !collides {
                chosen_faces = candidate;
                break;
            }
        }

        let new_id = pattern.islands.len();
        pattern.islands.push(rebuild_island_from_sheet_faces(
            new_id,
            mesh,
            chosen_faces,
            &pattern.joined_edges,
            flat_threshold_rad,
        ));
    }

    for (idx, isl) in pattern.islands.iter_mut().enumerate() {
        isl.id = idx;
    }
    true
}

/// Grafts `guest_faces` onto `host_sheet_faces` across `attach_edge_id`, preserving `guest`'s
/// existing internal `joined_edges` topology. Returns `Some(combined_sheet_faces)` when overlap-free.
fn try_graft_preserving_tree(
    host_sheet_faces: &[UnfoldedFace],
    guest_faces: &BTreeSet<usize>,
    existing_joined: &BTreeSet<usize>,
    attach_edge_id: usize,
    mesh: &Mesh,
    config: &UnfoldConfig,
) -> Option<Vec<UnfoldedFace>> {
    let edge = mesh.edges().get(attach_edge_id)?;
    let fb = edge.face_b?;
    let host_has_a = host_sheet_faces.iter().any(|f| f.face_id == edge.face_a);
    let (host_fid, first_guest) = if host_has_a && guest_faces.contains(&fb) {
        (edge.face_a, fb)
    } else if guest_faces.contains(&edge.face_a)
        && host_sheet_faces.iter().any(|f| f.face_id == fb)
    {
        (fb, edge.face_a)
    } else {
        return None;
    };

    let scale = config.scale;
    let eps = config.overlap_epsilon_mm;
    let verts = mesh.vertices();
    let mut combined: Vec<UnfoldedFace> = host_sheet_faces.to_vec();
    let mut combined_bboxes: Vec<BBox2> = combined
        .iter()
        .map(|f| tri_bbox_2d(f.vertices_2d))
        .collect();
    let mut placed_guests: HashMap<usize, usize> = HashMap::new();

    let parent_idx = combined.iter().position(|f| f.face_id == host_fid)?;
    let mut queue: Vec<(usize, usize, usize)> = vec![(parent_idx, first_guest, attach_edge_id)];

    while let Some((p_idx, g_fid, eid)) = queue.pop() {
        if placed_guests.contains_key(&g_fid) {
            continue;
        }
        let parent_fid = combined[p_idx].face_id;
        let parent_tri = mesh.faces()[parent_fid];
        let parent_2d = combined[p_idx].vertices_2d;
        let (u_idx, v_idx, u2, v2) =
            find_directed_edge_in_face(mesh, parent_fid, parent_tri, parent_2d, eid)?;
        let w_idx = mesh.opposite_vertex(g_fid, u_idx, v_idx)?;
        let w2 = unfold_adjacent_triangle(
            verts[u_idx] * scale,
            verts[v_idx] * scale,
            verts[w_idx] * scale,
            u2,
            v2,
        )?;
        let child_tri = mesh.faces()[g_fid];
        let mut child_2d = [Vec2::ZERO; 3];
        for (slot, &vid) in child_tri.iter().enumerate() {
            child_2d[slot] = if vid == u_idx {
                u2
            } else if vid == v_idx {
                v2
            } else {
                w2
            };
        }
        let child_bb = tri_bbox_2d(child_2d);
        let overlaps = combined.iter().zip(combined_bboxes.iter()).any(|(ex, bb)| {
            bb.intersects(child_bb, eps)
                && triangles_strictly_overlap(ex.vertices_2d, child_2d, eps)
        });
        if overlaps {
            return None;
        }

        let new_idx = combined.len();
        combined.push(UnfoldedFace {
            face_id: g_fid,
            vertices_2d: child_2d,
            material_id: mesh.face_material_index(g_fid),
            uvs: mesh.face_uvs(g_fid),
        });
        combined_bboxes.push(child_bb);
        placed_guests.insert(g_fid, new_idx);

        if let Some(g_edges) = mesh.face_edges(g_fid) {
            for next_eid in g_edges {
                if !existing_joined.contains(&next_eid) {
                    continue;
                }
                if let Some(other) = mesh.edges()[next_eid].other_face(g_fid)
                    && guest_faces.contains(&other)
                    && !placed_guests.contains_key(&other)
                {
                    queue.push((new_idx, other, next_eid));
                }
            }
        }
    }

    if placed_guests.len() == guest_faces.len() {
        Some(combined)
    } else {
        None
    }
}

fn tri_bbox_2d(tri: [Vec2; 3]) -> BBox2 {
    BBox2 {
        min: Vec2::new(
            tri[0].x.min(tri[1].x).min(tri[2].x),
            tri[0].y.min(tri[1].y).min(tri[2].y),
        ),
        max: Vec2::new(
            tri[0].x.max(tri[1].x).max(tri[2].x),
            tri[0].y.max(tri[1].y).max(tri[2].y),
        ),
    }
}

/// Locally re-unfolds ONLY `face_subset` (anchored at `anchor_face` / `anchor_2d`), giving
/// `priority_edge_id` top priority so it joins cleanly without touching any other island.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn unfold_face_subset_local(
    mesh: &Mesh,
    face_subset: &BTreeSet<usize>,
    anchor_face: usize,
    anchor_2d: [Vec2; 3],
    priority_edge_id: usize,
    forced_cuts: &BTreeSet<usize>,
    preferred_joins: &BTreeSet<usize>,
    config: &UnfoldConfig,
) -> (Vec<Vec<UnfoldedFace>>, BTreeSet<usize>) {
    let scale = config.scale;
    let eps = config.overlap_epsilon_mm;
    let flat_rad = config.flat_angle_threshold_deg.to_radians();
    let verts = mesh.vertices();

    let mut visited: BTreeSet<usize> = BTreeSet::new();
    let mut new_joins: BTreeSet<usize> = BTreeSet::new();
    let mut result_components: Vec<Vec<UnfoldedFace>> = Vec::new();

    // Grow primary component first starting from `anchor_face`, then any remaining unvisited faces.
    let mut seeds: Vec<usize> = vec![anchor_face];
    for &fid in face_subset {
        if fid != anchor_face {
            seeds.push(fid);
        }
    }

    for seed in seeds {
        if visited.contains(&seed) {
            continue;
        }
        let seed_2d = if seed == anchor_face {
            anchor_2d
        } else if let Some([p0, p1, p2]) = mesh.face_positions(seed)
            && let Some(q) = place_root_triangle(p0 * scale, p1 * scale, p2 * scale)
        {
            q
        } else {
            visited.insert(seed);
            continue;
        };

        visited.insert(seed);
        let mut comp_faces = vec![UnfoldedFace {
            face_id: seed,
            vertices_2d: seed_2d,
            material_id: mesh.face_material_index(seed),
            uvs: mesh.face_uvs(seed),
        }];
        let mut comp_bboxes = vec![tri_bbox_2d(seed_2d)];
        let mut face_to_idx: HashMap<usize, usize> = HashMap::new();
        face_to_idx.insert(seed, 0);
        let mut heap: BinaryHeap<CandidateEdge> = BinaryHeap::new();

        let push_local = |fid: usize, visited_set: &BTreeSet<usize>, h: &mut BinaryHeap<CandidateEdge>| {
            if let Some(edges) = mesh.face_edges(fid) {
                for eid in edges {
                    if forced_cuts.contains(&eid) {
                        continue;
                    }
                    let e = &mesh.edges()[eid];
                    if let Some(other) = e.other_face(fid)
                        && face_subset.contains(&other)
                        && !visited_set.contains(&other)
                    {
                        let p = if eid == priority_edge_id {
                            10_000_000.0
                        } else if preferred_joins.contains(&eid) {
                            1_000_000.0
                        } else if e.dihedral_angle_rad.abs() <= flat_rad {
                            50_000.0
                        } else {
                            (std::f64::consts::PI - e.dihedral_angle_rad.abs()) * 10.0 + e.length
                        };
                        h.push(CandidateEdge {
                            priority: p,
                            edge_id: eid,
                            from_face: fid,
                            to_face: other,
                        });
                    }
                }
            }
        };

        push_local(seed, &visited, &mut heap);

        while let Some(cand) = heap.pop() {
            if visited.contains(&cand.to_face) || forced_cuts.contains(&cand.edge_id) {
                continue;
            }
            let Some(&p_idx) = face_to_idx.get(&cand.from_face) else {
                continue;
            };
            let parent_tri = mesh.faces()[cand.from_face];
            let parent_2d = comp_faces[p_idx].vertices_2d;
            let Some((u_idx, v_idx, u2, v2)) =
                find_directed_edge_in_face(mesh, cand.from_face, parent_tri, parent_2d, cand.edge_id)
            else {
                continue;
            };
            let Some(w_idx) = mesh.opposite_vertex(cand.to_face, u_idx, v_idx) else {
                continue;
            };
            let Some(w2) = unfold_adjacent_triangle(
                verts[u_idx] * scale,
                verts[v_idx] * scale,
                verts[w_idx] * scale,
                u2,
                v2,
            ) else {
                continue;
            };
            let child_tri = mesh.faces()[cand.to_face];
            let mut child_2d = [Vec2::ZERO; 3];
            for (slot, &vid) in child_tri.iter().enumerate() {
                child_2d[slot] = if vid == u_idx {
                    u2
                } else if vid == v_idx {
                    v2
                } else {
                    w2
                };
            }
            let child_bb = tri_bbox_2d(child_2d);
            let overlaps = comp_faces.iter().zip(comp_bboxes.iter()).any(|(ex, bb)| {
                bb.intersects(child_bb, eps)
                    && triangles_strictly_overlap(ex.vertices_2d, child_2d, eps)
            });
            if overlaps {
                continue;
            }

            visited.insert(cand.to_face);
            let new_idx = comp_faces.len();
            comp_faces.push(UnfoldedFace {
                face_id: cand.to_face,
                vertices_2d: child_2d,
                material_id: mesh.face_material_index(cand.to_face),
                uvs: mesh.face_uvs(cand.to_face),
            });
            comp_bboxes.push(child_bb);
            face_to_idx.insert(cand.to_face, new_idx);
            new_joins.insert(cand.edge_id);
            push_local(cand.to_face, &visited, &mut heap);
        }

        result_components.push(comp_faces);
    }

    (result_components, new_joins)
}

/// Joins a currently-cut `edge_id` locally, snapping the smaller island onto the larger host
/// island in place (or locally re-unfolding only the touched island(s) on a cycle/overlap)
/// without re-unfolding or moving any other island on the 2D sheet.
#[allow(clippy::too_many_lines)]
pub fn apply_local_join_edge(
    pattern: &mut UnfoldedPattern,
    mesh: &Mesh,
    edge_id: usize,
    config: &UnfoldConfig,
    forced_cuts: &BTreeSet<usize>,
    preferred_joins: &BTreeSet<usize>,
) -> bool {
    let Some(edge) = mesh.edges().get(edge_id) else {
        return false;
    };
    let Some(fb) = edge.face_b else {
        return false;
    };
    if pattern.joined_edges.contains(&edge_id) {
        return false;
    }

    let Some(idx_a) = pattern
        .islands
        .iter()
        .position(|isl| isl.faces.iter().any(|f| f.face_id == edge.face_a))
    else {
        return false;
    };
    let Some(idx_b) = pattern
        .islands
        .iter()
        .position(|isl| isl.faces.iter().any(|f| f.face_id == fb))
    else {
        return false;
    };

    let flat_rad = config.flat_angle_threshold_deg.to_radians();

    if idx_a != idx_b {
        // Joining two distinct islands: keep the larger host pinned, snap the smaller guest onto it.
        let (host_idx, guest_idx, anchor_fid) =
            if pattern.islands[idx_a].faces.len() >= pattern.islands[idx_b].faces.len() {
                (idx_a, idx_b, edge.face_a)
            } else {
                (idx_b, idx_a, fb)
            };

        let host_sheet_faces = island_faces_in_sheet(&pattern.islands[host_idx]);
        let guest_face_set: BTreeSet<usize> = pattern.islands[guest_idx]
            .faces
            .iter()
            .map(|f| f.face_id)
            .collect();

        if let Some(combined_sheet) = try_graft_preserving_tree(
            &host_sheet_faces,
            &guest_face_set,
            &pattern.joined_edges,
            edge_id,
            mesh,
            config,
        ) {
            pattern.joined_edges.insert(edge_id);
            pattern.cut_edges.remove(&edge_id);
            pattern.islands[host_idx] = rebuild_island_from_sheet_faces(
                host_idx,
                mesh,
                combined_sheet,
                &pattern.joined_edges,
                flat_rad,
            );
            pattern.islands.remove(guest_idx);
            for (i, isl) in pattern.islands.iter_mut().enumerate() {
                isl.id = i;
            }
            return true;
        }

        // Overlap fallback: locally re-unfold ONLY `host ∪ guest` anchored at `anchor_fid`.
        let mut subset: BTreeSet<usize> = host_sheet_faces.iter().map(|f| f.face_id).collect();
        subset.extend(&guest_face_set);
        let anchor_2d = host_sheet_faces
            .iter()
            .find(|f| f.face_id == anchor_fid)
            .map_or([Vec2::ZERO; 3], |f| f.vertices_2d);
        let host_center = faces_mean_centroid(&host_sheet_faces);

        // Clear old internal joins inside `subset`.
        for e in mesh.edges() {
            if subset.contains(&e.face_a)
                && e.face_b.is_some_and(|other| subset.contains(&other))
            {
                pattern.joined_edges.remove(&e.id);
                pattern.cut_edges.insert(e.id);
            }
        }

        let (comps, new_joins) = unfold_face_subset_local(
            mesh,
            &subset,
            anchor_fid,
            anchor_2d,
            edge_id,
            forced_cuts,
            preferred_joins,
            config,
        );
        for eid in new_joins {
            pattern.joined_edges.insert(eid);
            pattern.cut_edges.remove(&eid);
        }

        let mut comp_iter = comps.into_iter();
        if let Some(main_comp) = comp_iter.next() {
            pattern.islands[host_idx] = rebuild_island_from_sheet_faces(
                host_idx,
                mesh,
                main_comp,
                &pattern.joined_edges,
                flat_rad,
            );
            pattern.islands.remove(guest_idx);
            let mut offset_step = 1.0_f64;
            for mut extra in comp_iter {
                let extra_center = faces_mean_centroid(&extra);
                let shift = (host_center + Vec2::new(offset_step * 25.0, 12.0)) - extra_center;
                for f in &mut extra {
                    for pt in &mut f.vertices_2d {
                        *pt += shift;
                    }
                }
                let nid = pattern.islands.len();
                pattern.islands.push(rebuild_island_from_sheet_faces(
                    nid,
                    mesh,
                    extra,
                    &pattern.joined_edges,
                    flat_rad,
                ));
                offset_step += 1.0;
            }
            for (i, isl) in pattern.islands.iter_mut().enumerate() {
                isl.id = i;
            }
            return true;
        }
        return false;
    }

    // Same-island cycle join: locally re-unfold ONLY `pattern.islands[idx_a]` anchored at `face_a`.
    let sheet_faces = island_faces_in_sheet(&pattern.islands[idx_a]);
    let subset: BTreeSet<usize> = sheet_faces.iter().map(|f| f.face_id).collect();
    let anchor_2d = sheet_faces
        .iter()
        .find(|f| f.face_id == edge.face_a)
        .map_or([Vec2::ZERO; 3], |f| f.vertices_2d);
    let old_center = faces_mean_centroid(&sheet_faces);

    for e in mesh.edges() {
        if subset.contains(&e.face_a) && e.face_b.is_some_and(|other| subset.contains(&other)) {
            pattern.joined_edges.remove(&e.id);
            pattern.cut_edges.insert(e.id);
        }
    }

    let (comps, new_joins) = unfold_face_subset_local(
        mesh,
        &subset,
        edge.face_a,
        anchor_2d,
        edge_id,
        forced_cuts,
        preferred_joins,
        config,
    );
    for eid in new_joins {
        pattern.joined_edges.insert(eid);
        pattern.cut_edges.remove(&eid);
    }

    let mut comp_iter = comps.into_iter();
    if let Some(main_comp) = comp_iter.next() {
        pattern.islands[idx_a] = rebuild_island_from_sheet_faces(
            idx_a,
            mesh,
            main_comp,
            &pattern.joined_edges,
            flat_rad,
        );
        let mut offset_step = 1.0_f64;
        for mut extra in comp_iter {
            let extra_center = faces_mean_centroid(&extra);
            let shift = (old_center + Vec2::new(offset_step * 25.0, 12.0)) - extra_center;
            for f in &mut extra {
                for pt in &mut f.vertices_2d {
                    *pt += shift;
                }
            }
            let nid = pattern.islands.len();
            pattern.islands.push(rebuild_island_from_sheet_faces(
                nid,
                mesh,
                extra,
                &pattern.joined_edges,
                flat_rad,
            ));
            offset_step += 1.0;
        }
        for (i, isl) in pattern.islands.iter_mut().enumerate() {
            isl.id = i;
        }
        return true;
    }
    false
}
