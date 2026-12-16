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
        let mut candidate_angles: Vec<f64> = vec![0.0];
        for e in &self.edges {
            if e.kind == PatternEdgeKind::Cut {
                let d = e.p1 - e.p0;
                if d.length_sq() > 1e-10 {
                    candidate_angles.push(-d.y.atan2(d.x));
                }
            }
        }
        if candidate_angles.len() == 1 {
            for e in &self.edges {
                let d = e.p1 - e.p0;
                if d.length_sq() > 1e-10 {
                    candidate_angles.push(-d.y.atan2(d.x));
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
        .clamp(2.0, 12.0) as usize;

    cell_of
        .iter()
        .map(|cid| {
            let z = cell_z.get(cid).copied().unwrap_or(z_min);
            let t = ((z - z_min) / extent).clamp(0.0, 0.999_999);
            (t * (band_count as f64)).floor() as usize
        })
        .collect()
}

/// Returns true when a non-flat edge separates two distinct horizontal/vertical ring bands along `axis`.
fn is_ring_boundary_edge(
    mesh: &Mesh,
    edge_id: usize,
    from_face: usize,
    to_face: usize,
    axis: foldcraft_math::Vec3,
    ring_bands: &[usize],
) -> bool {
    if ring_bands.get(from_face) != ring_bands.get(to_face) {
        return true;
    }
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
    let step_along_axis = step_dir.dot(axis).abs() > 0.55;
    edge_perp_to_axis && step_along_axis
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
        if let Some(axis) = strategy.ring_axis()
            && let Some(step_dir) =
                (face_centroid_3d(mesh, to_face) - face_centroid_3d(mesh, from_face)).normalized()
        {
            let ring_align = 1.0 - step_dir.dot(axis).abs();
            strip_bonus += ring_align * 2_000.0;
        }
        if let (Some(out_dir), Some(axis_2d)) = (outward_2d_hint, strip_axis) {
            strip_bonus += out_dir.dot(axis_2d).abs() * 800.0;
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

/// Full unfolding pipeline: spanning-tree or strip/ring projection, optional horizontal
/// auto-alignment, glue flap generation, sequential cut-pair numbering, and multi-page packing.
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
    let mut islands: Vec<UnfoldedIsland> = Vec::new();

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

    for seed_face in seed_order {
        if visited[seed_face] {
            continue;
        }
        if let Some(mut island) = grow_island(
            islands.len(),
            seed_face,
            mesh,
            config,
            forced_cuts,
            preferred_joins,
            flat_threshold_rad,
            &cell_of,
            &ring_bands,
            &mut visited,
            &mut joined_edges,
        ) {
            if config.auto_align_islands {
                island.align_to_longest_axis();
            }
            islands.push(island);
        }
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
fn grow_island(
    island_id: usize,
    seed_face: usize,
    mesh: &Mesh,
    config: &UnfoldConfig,
    forced_cuts: &BTreeSet<usize>,
    preferred_joins: &BTreeSet<usize>,
    flat_threshold_rad: f64,
    cell_of: &[usize],
    ring_bands: &[usize],
    visited: &mut [bool],
    joined_edges: &mut BTreeSet<usize>,
) -> Option<UnfoldedIsland> {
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
                        && spine_dir.dot(axis).abs() < max_bend_cos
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
            let span = next_bbox.width().max(next_bbox.height());
            if span > strip_cap_mm {
                continue;
            }
        }

        let overlaps = island_faces
            .iter()
            .any(|existing| triangles_strictly_overlap(existing.vertices_2d, child_2d, eps));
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
            &mut heap,
        );
    }

    Some(build_island(
        island_id,
        mesh,
        island_faces,
        &island_joined_edges,
        flat_threshold_rad,
    ))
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
    heap: &mut BinaryHeap<CandidateEdge>,
) {
    let Some(edge_ids) = mesh.face_edges(face_id) else {
        return;
    };
    let center = tri_centroid_2d(tri_2d);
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

/// Multi-page, flap-aware shelf packer.
///
/// Places islands cleanly inside printable page areas (`page_margin_mm` inset) and
/// automatically advances to the next page column when the vertical page space fills up,
/// optionally rotating an island by 90° if that makes it fit inside a single page.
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

    // Sort indices by descending bounding-box height (then width) for compact shelves.
    let mut order: Vec<usize> = (0..islands.len()).collect();
    order.sort_by(|&a, &b| {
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

    let mut page_col: usize = 0;
    let mut cursor_x = margin;
    let mut cursor_y = margin;
    let mut row_height = 0.0_f64;

    for idx in order {
        let raw_w = islands[idx].local_bbox.width();
        let raw_h = islands[idx].local_bbox.height();

        // Try 90° rotation if upright overflows the page but rotated fits cleanly!
        let fits_upright = raw_w <= usable_w + 1e-3 && raw_h <= usable_h + 1e-3;
        let fits_rotated = raw_h <= usable_w + 1e-3 && raw_w <= usable_h + 1e-3;
        let rotate_90 = !fits_upright && fits_rotated;

        let (w, h) = if rotate_90 {
            (raw_h, raw_w)
        } else {
            (raw_w, raw_h)
        };

        // Wrap to next row within current page if needed
        if cursor_x > margin + 1e-3 && cursor_x + w > margin + usable_w + 1e-3 {
            cursor_x = margin;
            cursor_y += row_height + spacing;
            row_height = 0.0;
        }

        // Advance to next page column if current page runs out of vertical room
        if cursor_y > margin + 1e-3 && cursor_y + h > margin + usable_h + 1e-3 {
            page_col += 1;
            cursor_x = margin;
            cursor_y = margin;
            row_height = 0.0;
        }

        let target_min = Vec2::new(page_col as f64 * pw + cursor_x, cursor_y);
        let rot = if rotate_90 {
            std::f64::consts::FRAC_PI_2
        } else {
            0.0
        };
        // Set rotation first, then align sheet_bbox.min exactly to target_min.
        islands[idx].transform = Transform2D::new(Vec2::ZERO, rot);
        let current_min = islands[idx].sheet_bbox().min;
        islands[idx].transform.translation = target_min - current_min;

        cursor_x += w + spacing;
        row_height = row_height.max(h);
    }
}
