use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap};

use foldcraft_math::{
    BBox2, Transform2D, Vec2, place_root_triangle, triangles_strictly_overlap,
    unfold_adjacent_triangle,
};

use crate::flaps::{FlapConfig, FlapPlacement, GlueFlap, generate_flaps_and_pair_ids};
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
    /// When true, rotate each unfolded island horizontally along its longest bounding axis before flap generation.
    pub auto_align_islands: bool,
    /// Glue flap (Klebelaschen) settings.
    pub flaps: FlapConfig,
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
            texture_bleed_mm: 1.5,
            strategy: UnfoldStrategy::Compact,
            strip_max_bend_deg: 25.0,
            auto_align_islands: true,
            flaps: FlapConfig::default(),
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
}

impl UnfoldedIsland {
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

/// Computes flat coplanar cell IDs via union-find so pairs of triangles forming a flat quad
/// are treated as a single logical cell when measuring strip branching degree.
fn build_flat_cells(
    mesh: &Mesh,
    forced_cuts: &BTreeSet<usize>,
    flat_threshold_rad: f64,
) -> Vec<usize> {
    let n = mesh.faces().len();
    let mut parent: Vec<usize> = (0..n).collect();

    let find = |parent: &mut [usize], mut x: usize| -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    };

    for (eid, edge) in mesh.edges().iter().enumerate() {
        if forced_cuts.contains(&eid) {
            continue;
        }
        if let Some(fb) = edge.face_b
            && edge.dihedral_angle_rad.abs() <= flat_threshold_rad
        {
            let ra = find(&mut parent, edge.face_a);
            let rb = find(&mut parent, fb);
            if ra != rb {
                let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
                parent[hi] = lo;
            }
        }
    }

    (0..n).map(|i| find(&mut parent, i)).collect()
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

/// Full unfolding pipeline: spanning-tree or parallel strip/ring projection, singleton orphan
/// elimination, optional horizontal auto-alignment, gluing-locality ordering, glue flap
/// generation, sequential cut-pair numbering, and adjacency-clustered multi-page packing.
#[allow(clippy::too_many_lines)]
pub fn unfold_mesh_full(
    mesh: &Mesh,
    config: &UnfoldConfig,
    forced_cuts: &BTreeSet<usize>,
    preferred_joins: &BTreeSet<usize>,
    flap_overrides: &BTreeMap<usize, FlapPlacement>,
) -> UnfoldedPattern {
    let face_count = mesh.faces().len();
    let flat_threshold_rad = config.flat_angle_threshold_deg.to_radians();
    let cell_of = build_flat_cells(mesh, forced_cuts, flat_threshold_rad);
    let ring_bands = config
        .strategy
        .ring_axis()
        .map_or_else(Vec::new, |axis| build_ring_bands(mesh, &cell_of, axis));

    let mut visited = vec![false; face_count];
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
        // Coherent parallel wavefront seeding: seed each new strip right beside the previous strip
        // so ribbons peel off the 3D surface side-by-side without criss-crossing or stranding tiles.
        let mut last_island_faces: Vec<usize> = Vec::new();
        let mut last_tangent: Option<foldcraft_math::Vec3> = None;

        while let Some((seed_face, tangent_hint)) = next_strip_seed(
            mesh,
            &visited,
            &seed_order,
            &preferred_faces,
            &cell_of,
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
                &cell_of,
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

        // Multi-stage orphan elimination: absorb single-cell tiles onto adjacent strips without kinks.
        eliminate_singleton_islands(
            &mut raw_islands,
            mesh,
            config,
            forced_cuts,
            preferred_joins,
            &cell_of,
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
                &cell_of,
                &ring_bands,
                None,
                &mut visited,
                &mut joined_edges,
            ) {
                raw_islands.push(raw);
            }
        }
    }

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

    // Generate collision-checked glue flaps and sequential contour pair numbers, then normalize bboxes.
    generate_flaps_and_pair_ids(
        mesh,
        &mut islands,
        &config.flaps,
        flap_overrides,
        flat_threshold_rad,
        config.overlap_epsilon_mm,
    );
    for island in &mut islands {
        island.normalize_local_origin();
    }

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
    // Deduplicate candidate angles into 2-degree buckets in [0, PI/2) for O(F) performance.
    let mut seen_bucket = [false; 46];
    let mut angles: Vec<f64> = Vec::with_capacity(24);
    let mut push_angle = |raw: f64| {
        let norm = raw.rem_euclid(std::f64::consts::FRAC_PI_2);
        let b = (((norm / std::f64::consts::FRAC_PI_2) * 45.0).round() as usize).min(45);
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
                });
            }
        }
    }

    UnfoldedIsland {
        id: island_id,
        faces,
        edges,
        flaps: Vec::new(),
        local_bbox,
        transform: Transform2D::IDENTITY,
    }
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
        let mut remaining = comp.len() - 1;

        while remaining > 0 {
            let last = *recent.last().unwrap_or(&seed);
            let mut best: Option<(f64, usize)> = None;

            for &cand in &comp {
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
            order.push(chosen);
            recent.push(chosen);
            remaining -= 1;
        }
    }

    order
}

struct MaxRectsPage {
    free_rects: Vec<BBox2>,
    /// Placed items on this page: `(island_idx, page_local_bbox, rotated_90)`.
    placed: Vec<(usize, BBox2, bool)>,
}

impl MaxRectsPage {
    fn new(margin: f64, usable_w: f64, usable_h: f64) -> Self {
        Self {
            free_rects: vec![BBox2 {
                min: Vec2::new(margin, margin),
                max: Vec2::new(margin + usable_w, margin + usable_h),
            }],
            placed: Vec::new(),
        }
    }

    /// Finds the best placement `(min_pt, w, h, rot_90, score)` inside this page's free rects,
    /// pulling gluing partners close together and aligning parallel strip orientations.
    #[allow(clippy::too_many_arguments)]
    fn find_best_slot(
        &self,
        raw_w: f64,
        raw_h: f64,
        neighbor_target: Option<Vec2>,
        preferred_rot_90: Option<bool>,
    ) -> Option<(Vec2, f64, f64, bool, f64)> {
        let mut best: Option<(Vec2, f64, f64, bool, f64)> = None;
        let orientations = [(false, raw_w, raw_h), (true, raw_h, raw_w)];

        for &fr in &self.free_rects {
            let fw = fr.width();
            let fh = fr.height();
            for (rot_90, w, h) in orientations {
                if w > fw + 1e-3 || h > fh + 1e-3 {
                    continue;
                }
                let max_x = (fr.max.x - w).max(fr.min.x);
                let max_y = (fr.max.y - h).max(fr.min.y);

                let mut candidates: Vec<Vec2> = vec![Vec2::new(fr.min.x, fr.min.y)];
                if let Some(target) = neighbor_target {
                    let cx = (target.x - w * 0.5).clamp(fr.min.x, max_x);
                    let cy = (target.y - h * 0.5).clamp(fr.min.y, max_y);
                    candidates.push(Vec2::new(max_x, fr.min.y));
                    candidates.push(Vec2::new(fr.min.x, max_y));
                    candidates.push(Vec2::new(max_x, max_y));
                    candidates.push(Vec2::new(cx, fr.min.y));
                    candidates.push(Vec2::new(fr.min.x, cy));
                }

                let rot_penalty = match preferred_rot_90 {
                    Some(pref) if pref != rot_90 => 28.0,
                    None if rot_90 => 10.0, // default upright (0°) when no vertical neighbor dictates 90°
                    _ => 0.0,
                };
                let short_side_fit = (fw - w).min(fh - h).max(0.0);

                for pos in candidates {
                    let center = Vec2::new(pos.x + w * 0.5, pos.y + h * 0.5);
                    let dist_cost = neighbor_target.map_or(0.0, |t| center.distance(t) * 3.0);
                    let score =
                        dist_cost + rot_penalty + short_side_fit * 0.35 + pos.y * 0.12 + pos.x * 0.04;
                    if best.is_none_or(|b| score < b.4 - 1e-6) {
                        best = Some((pos, w, h, rot_90, score));
                    }
                }
            }
        }
        best
    }

    /// Commits a placed rectangle and updates the MaxRects free-space list with `spacing` clearance.
    fn commit_placement(&mut self, island_idx: usize, placed_box: BBox2, rot_90: bool, spacing: f64) {
        self.placed.push((island_idx, placed_box, rot_90));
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

#[derive(Clone, Copy, Default)]
struct PageAffinity {
    total_w: f64,
    weighted_center: Vec2,
    strongest_seam: f64,
    strongest_rot: Option<bool>,
}

/// Adjacency-clustered, multi-page, flap-aware 2D MaxRects packer.
///
/// Groups islands that glue together onto the same page and places them physically adjacent
/// with consistent parallel orientation (rotating 90° when beneficial or needed to fit a page),
/// while strictly guaranteeing `island_spacing_mm` clearance and printable page margins.
#[allow(clippy::too_many_lines)]
pub fn pack_islands_shelf(islands: &mut [UnfoldedIsland], config: &UnfoldConfig) {
    let pw = config.page_width_mm.max(40.0);
    let ph = config.page_height_mm.max(40.0);
    let margin = config.page_margin_mm.clamp(0.0, pw.min(ph) * 0.35);
    let usable_w = (pw - 2.0 * margin).max(20.0);
    let usable_h = (ph - 2.0 * margin).max(20.0);
    let spacing = config.island_spacing_mm.max(0.0);

    for island in islands.iter_mut() {
        island.recompute_local_bbox();
    }
    if islands.is_empty() {
        return;
    }

    let adj = build_island_adjacency(islands);
    let has_any_seam = adj.iter().any(|m| !m.is_empty());
    let order = if has_any_seam {
        compute_adjacency_order(islands, &adj)
    } else {
        let mut fallback: Vec<usize> = (0..islands.len()).collect();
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
    let mut island_page: Vec<Option<(usize, BBox2, bool)>> = vec![None; islands.len()];

    for idx in order {
        let raw_w = islands[idx].local_bbox.width();
        let raw_h = islands[idx].local_bbox.height();

        // Rank existing pages by shared gluing-seam length with `idx` so partners stay on the same sheet.
        let mut page_affinity: BTreeMap<usize, PageAffinity> = BTreeMap::new();
        for (&nbr, &seam_w) in &adj[idx] {
            if let Some((p_idx, nbr_box, nbr_rot)) = island_page[nbr] {
                let entry = page_affinity.entry(p_idx).or_default();
                entry.total_w += seam_w;
                entry.weighted_center += nbr_box.center() * seam_w;
                if seam_w > entry.strongest_seam {
                    entry.strongest_seam = seam_w;
                    entry.strongest_rot = Some(nbr_rot);
                }
            }
        }

        let mut candidate_pages: Vec<usize> = page_affinity.keys().copied().collect();
        candidate_pages.sort_by(|&a, &b| {
            let wa = page_affinity.get(&a).map_or(0.0, |v| v.total_w);
            let wb = page_affinity.get(&b).map_or(0.0, |v| v.total_w);
            wb.total_cmp(&wa).then_with(|| b.cmp(&a))
        });
        let last_page = pages.len() - 1;
        if !candidate_pages.contains(&last_page) {
            candidate_pages.push(last_page);
        }

        let mut chosen: Option<(usize, Vec2, f64, f64, bool)> = None;
        for &p_idx in &candidate_pages {
            let (target, pref_rot) = match page_affinity.get(&p_idx) {
                Some(aff) if aff.total_w > 0.0 => (
                    Some(aff.weighted_center * (1.0 / aff.total_w)),
                    aff.strongest_rot,
                ),
                _ => (None, None),
            };
            if let Some((pos, w, h, rot_90, _)) =
                pages[p_idx].find_best_slot(raw_w, raw_h, target, pref_rot)
            {
                chosen = Some((p_idx, pos, w, h, rot_90));
                break;
            }
        }

        let (page_col, local_min, w, h, rot_90) = if let Some(hit) = chosen {
            hit
        } else {
            // Open a new page if no existing candidate page has room.
            let new_page_idx = if pages[last_page].placed.is_empty() {
                last_page
            } else {
                pages.push(MaxRectsPage::new(margin, usable_w, usable_h));
                pages.len() - 1
            };
            let fits_upright = raw_w <= usable_w + 1e-3 && raw_h <= usable_h + 1e-3;
            let fits_rotated = raw_h <= usable_w + 1e-3 && raw_w <= usable_h + 1e-3;
            let rotate = if fits_upright {
                false
            } else if fits_rotated {
                true
            } else {
                (raw_w > raw_h) == (usable_h > usable_w)
            };
            let (box_w, box_h) = if rotate {
                (raw_h, raw_w)
            } else {
                (raw_w, raw_h)
            };
            (new_page_idx, Vec2::new(margin, margin), box_w, box_h, rotate)
        };

        let placed_box = BBox2 {
            min: local_min,
            max: Vec2::new(local_min.x + w, local_min.y + h),
        };
        pages[page_col].commit_placement(idx, placed_box, rot_90, spacing);
        island_page[idx] = Some((page_col, placed_box, rot_90));

        let target_min = Vec2::new(page_col as f64 * pw + local_min.x, local_min.y);
        let rot = if rot_90 {
            std::f64::consts::FRAC_PI_2
        } else {
            0.0
        };
        islands[idx].transform = Transform2D::new(Vec2::ZERO, rot);
        let current_min = islands[idx].sheet_bbox().min;
        islands[idx].transform.translation = target_min - current_min;
    }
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
