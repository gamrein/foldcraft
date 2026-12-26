use std::collections::HashMap;

use foldcraft_math::{BBox3, Vec2, Vec3, dihedral_angle_signed, triangle_area_3d, triangle_normal};

use crate::{CoreError, Material};

/// Geometric classification of a 3D mesh edge before unfolding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FoldKind {
    /// Open boundary edge belonging to only one face.
    Boundary,
    /// Convex fold (`dihedral_angle_rad > threshold`).
    Mountain,
    /// Concave fold (`dihedral_angle_rad < -threshold`).
    Valley,
    /// Coplanar / nearly flat edge (`|dihedral_angle_rad| <= threshold`).
    Flat,
}

/// An undirected edge in a 3D triangle mesh with incident face references.
///
/// Vertices `(v0, v1)` are stored in `face_a`'s counter-clockwise traversal order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshEdge {
    pub id: usize,
    pub v0: usize,
    pub v1: usize,
    pub face_a: usize,
    pub face_b: Option<usize>,
    pub length: f64,
    /// Signed dihedral angle in radians (`> 0` mountain, `< 0` valley).
    pub dihedral_angle_rad: f64,
    pub fold_kind: FoldKind,
}

impl MeshEdge {
    /// Returns the other face adjacent to this edge, if manifold.
    pub fn other_face(&self, face_id: usize) -> Option<usize> {
        if self.face_a == face_id {
            self.face_b
        } else if self.face_b == Some(face_id) {
            Some(self.face_a)
        } else {
            None
        }
    }

    pub fn is_boundary(&self) -> bool {
        self.face_b.is_none()
    }
}

/// Summary statistics of a 3D mesh.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshStats {
    pub vertex_count: usize,
    pub face_count: usize,
    pub edge_count: usize,
    pub boundary_edge_count: usize,
    pub mountain_edge_count: usize,
    pub valley_edge_count: usize,
    pub flat_edge_count: usize,
    pub surface_area: f64,
    pub bbox: BBox3,
}

/// Pure-data 3D triangle mesh with precomputed face normals, edge adjacency,
/// and optional Wavefront `.mtl` materials and per-face UV coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct Mesh {
    vertices: Vec<Vec3>,
    faces: Vec<[usize; 3]>,
    face_normals: Vec<Vec3>,
    edges: Vec<MeshEdge>,
    /// For each face, the 3 edge IDs corresponding to `(v0,v1)`, `(v1,v2)`, `(v2,v0)`.
    face_edges: Vec<[usize; 3]>,
    materials: Vec<Material>,
    face_materials: Vec<Option<usize>>,
    face_uvs: Vec<Option<[Vec2; 3]>>,
    /// Named sub-objects / components preserved from Blender/glTF/OBJ imports.
    components: Vec<String>,
    /// Optional component index into `components` for each face.
    face_components: Vec<Option<usize>>,
    /// Explicit quad face-pairs `[face_a, face_b]` preserved from quad faces during import (e.g. OBJ).
    quad_pairs: Vec<[usize; 2]>,
    bbox: BBox3,
    surface_area: f64,
}

impl Mesh {
    /// Default threshold (in degrees) below which an interior edge is considered flat.
    pub const DEFAULT_FLAT_THRESHOLD_DEG: f64 = 1.0;

    /// Constructs a validated `Mesh` from raw vertices and triangle indices.
    ///
    /// Degenerate zero-area triangles are automatically filtered out.
    pub fn from_indexed(
        vertices: Vec<Vec3>,
        raw_faces: Vec<[usize; 3]>,
    ) -> Result<Self, CoreError> {
        Self::from_indexed_full(vertices, raw_faces, Vec::new(), &[], &[], &[], Vec::new(), &[])
    }

    /// Constructs a validated `Mesh` together with materials, per-face material indices,
    /// and per-face UV coordinates (filtered in lockstep with degenerate triangles).
    pub fn from_indexed_with_materials(
        vertices: Vec<Vec3>,
        raw_faces: Vec<[usize; 3]>,
        materials: Vec<Material>,
        raw_face_materials: &[Option<usize>],
        raw_face_uvs: &[Option<[Vec2; 3]>],
    ) -> Result<Self, CoreError> {
        Self::from_indexed_full(
            vertices,
            raw_faces,
            materials,
            raw_face_materials,
            raw_face_uvs,
            &[],
            Vec::new(),
            &[],
        )
    }

    /// Constructs a validated `Mesh` together with materials, UVs, and explicit quad face-pairs
    /// (raw face-index pairs before degenerate filtering, e.g. from Wavefront OBJ 4-vertex faces).
    pub fn from_indexed_with_materials_and_quads(
        vertices: Vec<Vec3>,
        raw_faces: Vec<[usize; 3]>,
        materials: Vec<Material>,
        raw_face_materials: &[Option<usize>],
        raw_face_uvs: &[Option<[Vec2; 3]>],
        raw_quad_pairs: &[[usize; 2]],
    ) -> Result<Self, CoreError> {
        Self::from_indexed_full(
            vertices,
            raw_faces,
            materials,
            raw_face_materials,
            raw_face_uvs,
            raw_quad_pairs,
            Vec::new(),
            &[],
        )
    }

    /// Constructs a validated `Mesh` with materials, UVs, explicit quad pairs, and named
    /// components (e.g. Blender objects/nodes). Vertices from different components are never
    /// welded together so separate objects remain distinct topological shells.
    #[allow(clippy::too_many_lines, clippy::too_many_arguments, clippy::needless_pass_by_value)]
    pub fn from_indexed_full(
        vertices: Vec<Vec3>,
        mut raw_faces: Vec<[usize; 3]>,
        materials: Vec<Material>,
        raw_face_materials: &[Option<usize>],
        raw_face_uvs: &[Option<[Vec2; 3]>],
        raw_quad_pairs: &[[usize; 2]],
        components: Vec<String>,
        raw_face_components: &[Option<usize>],
    ) -> Result<Self, CoreError> {
        if vertices.is_empty() || raw_faces.is_empty() {
            return Err(CoreError::EmptyMesh);
        }

        for (i, v) in vertices.iter().enumerate() {
            if !v.is_finite() {
                return Err(CoreError::NonFiniteCoordinate { vertex_index: i });
            }
        }

        let bbox = BBox3::from_points(vertices.iter().copied()).ok_or(CoreError::EmptyMesh)?;
        let (vertices, vert_remap) = if components.is_empty() {
            weld_coincident_vertices(&vertices, bbox.size().length(), None)
        } else {
            // Split raw vertices that are referenced by multiple distinct components, then weld
            // coincident vertices strictly within each component.
            let mut split_verts = vertices;
            let mut split_owner: Vec<Option<Option<usize>>> = vec![None; split_verts.len()];
            let mut dup_map: HashMap<(usize, Option<usize>), usize> = HashMap::new();
            for (fi, tri) in raw_faces.iter_mut().enumerate() {
                let comp = raw_face_components
                    .get(fi)
                    .copied()
                    .flatten()
                    .filter(|&cid| cid < components.len());
                for vi in tri.iter_mut() {
                    if *vi >= split_owner.len() {
                        continue;
                    }
                    match split_owner[*vi] {
                        None => split_owner[*vi] = Some(comp),
                        Some(existing) if existing == comp => {}
                        Some(_) => {
                            let new_vi = *dup_map.entry((*vi, comp)).or_insert_with(|| {
                                let idx = split_verts.len();
                                split_verts.push(split_verts[*vi]);
                                split_owner.push(Some(comp));
                                idx
                            });
                            *vi = new_vi;
                        }
                    }
                }
            }
            let raw_owners: Vec<Option<usize>> =
                split_owner.into_iter().map(Option::flatten).collect();
            let (w, r) =
                weld_coincident_vertices(&split_verts, bbox.size().length(), Some(&raw_owners));
            (w, r)
        };

        let mut faces = Vec::with_capacity(raw_faces.len());
        let mut face_normals = Vec::with_capacity(raw_faces.len());
        let mut face_materials = Vec::with_capacity(raw_faces.len());
        let mut face_uvs = Vec::with_capacity(raw_faces.len());
        let mut face_components = Vec::with_capacity(raw_faces.len());
        let mut raw_to_kept: Vec<Option<usize>> = vec![None; raw_faces.len()];
        let mut surface_area = 0.0;

        for (face_index, raw_tri) in raw_faces.into_iter().enumerate() {
            for &vertex_index in &raw_tri {
                if vertex_index >= vert_remap.len() {
                    return Err(CoreError::InvalidVertexIndex {
                        face_index,
                        vertex_index,
                        vertex_count: vert_remap.len(),
                    });
                }
            }
            let tri = [
                vert_remap[raw_tri[0]],
                vert_remap[raw_tri[1]],
                vert_remap[raw_tri[2]],
            ];
            let a = vertices[tri[0]];
            let b = vertices[tri[1]];
            let c = vertices[tri[2]];
            if let Some(normal) = triangle_normal(a, b, c) {
                let area = triangle_area_3d(a, b, c);
                if area > 1e-12 {
                    let kept_idx = faces.len();
                    raw_to_kept[face_index] = Some(kept_idx);
                    faces.push(tri);
                    face_normals.push(normal);
                    let mat_id = raw_face_materials
                        .get(face_index)
                        .copied()
                        .flatten()
                        .filter(|&id| id < materials.len());
                    face_materials.push(mat_id);
                    let uvs = raw_face_uvs
                        .get(face_index)
                        .copied()
                        .flatten()
                        .filter(|coords| coords.iter().all(|p| p.is_finite()));
                    face_uvs.push(uvs);
                    let comp_id = raw_face_components
                        .get(face_index)
                        .copied()
                        .flatten()
                        .filter(|&cid| cid < components.len());
                    face_components.push(comp_id);
                    surface_area += area;
                }
            }
        }

        if faces.is_empty() {
            return Err(CoreError::DegenerateMesh);
        }

        let mut quad_pairs = Vec::with_capacity(raw_quad_pairs.len());
        for &[ra, rb] in raw_quad_pairs {
            if let (Some(Some(fa)), Some(Some(fb))) = (raw_to_kept.get(ra), raw_to_kept.get(rb))
                && fa != fb
            {
                quad_pairs.push([*fa, *fb]);
            }
        }

        let (mut edges, mut face_edges) = build_edge_adjacency(
            &vertices,
            &faces,
            &face_normals,
            Self::DEFAULT_FLAT_THRESHOLD_DEG.to_radians(),
        );

        // If the mesh is a closed watertight shell with negative signed volume (inward-pointing
        // normals, common in some exported STL/OBJ files), flip triangle winding so outward
        // faces render properly under backface culling and mountain/valley folds have the right sign.
        if edges.iter().all(|e| !e.is_boundary()) {
            let signed_vol6: f64 = faces
                .iter()
                .map(|&[i0, i1, i2]| vertices[i0].dot(vertices[i1].cross(vertices[i2])))
                .sum();
            if signed_vol6 < -1e-9 {
                for tri in &mut faces {
                    tri.swap(1, 2);
                }
                for normal in &mut face_normals {
                    *normal = -*normal;
                }
                for uv in face_uvs.iter_mut().flatten() {
                    uv.swap(1, 2);
                }
                let rebuilt = build_edge_adjacency(
                    &vertices,
                    &faces,
                    &face_normals,
                    Self::DEFAULT_FLAT_THRESHOLD_DEG.to_radians(),
                );
                edges = rebuilt.0;
                face_edges = rebuilt.1;
            }
        }

        Ok(Self {
            vertices,
            faces,
            face_normals,
            edges,
            face_edges,
            materials,
            face_materials,
            face_uvs,
            components,
            face_components,
            quad_pairs,
            bbox,
            surface_area,
        })
    }

    pub fn vertices(&self) -> &[Vec3] {
        &self.vertices
    }

    pub fn faces(&self) -> &[[usize; 3]] {
        &self.faces
    }

    pub fn face_normals(&self) -> &[Vec3] {
        &self.face_normals
    }

    pub fn edges(&self) -> &[MeshEdge] {
        &self.edges
    }

    pub fn face_edges(&self, face_id: usize) -> Option<[usize; 3]> {
        self.face_edges.get(face_id).copied()
    }

    /// Returns explicit quad face-pairs `[face_a, face_b]` preserved from quad-polygon import.
    pub fn quad_pairs(&self) -> &[[usize; 2]] {
        &self.quad_pairs
    }

    /// Returns a boolean mask over `self.edges()` marking internal diagonal edges
    /// created by fan-triangulating explicit quad faces (e.g. from OBJ import).
    pub fn explicit_quad_diagonal_mask(&self) -> Vec<bool> {
        let mut mask = vec![false; self.edges.len()];
        for &[fa, fb] in &self.quad_pairs {
            if let Some(fedges) = self.face_edges.get(fa)
                && let Some(&eid) = fedges
                    .iter()
                    .find(|&&eid| self.edges[eid].other_face(fa) == Some(fb))
            {
                mask[eid] = true;
            }
        }
        mask
    }

    pub fn bbox(&self) -> BBox3 {
        self.bbox
    }

    pub fn surface_area(&self) -> f64 {
        self.surface_area
    }

    pub fn materials(&self) -> &[Material] {
        &self.materials
    }

    pub fn face_material_index(&self, face_id: usize) -> Option<usize> {
        self.face_materials.get(face_id).copied().flatten()
    }

    pub fn face_material(&self, face_id: usize) -> Option<&Material> {
        self.face_material_index(face_id)
            .and_then(|idx| self.materials.get(idx))
    }

    pub fn face_uvs(&self, face_id: usize) -> Option<[Vec2; 3]> {
        self.face_uvs.get(face_id).copied().flatten()
    }

    pub fn has_materials(&self) -> bool {
        !self.materials.is_empty()
    }

    pub fn has_textures(&self) -> bool {
        self.materials
            .iter()
            .any(|mat| mat.diffuse_texture.is_some())
    }

    /// Returns the list of named sub-objects / components (e.g. from Blender glTF/OBJ imports).
    pub fn components(&self) -> &[String] {
        &self.components
    }

    /// Returns `true` if this mesh carries named components.
    pub fn has_components(&self) -> bool {
        !self.components.is_empty()
    }

    /// Returns the component index assigned to `face_id`, if any.
    pub fn face_component_index(&self, face_id: usize) -> Option<usize> {
        self.face_components.get(face_id).copied().flatten()
    }

    /// Returns the component name assigned to `face_id`, if any.
    pub fn face_component_name(&self, face_id: usize) -> Option<&str> {
        self.face_component_index(face_id)
            .and_then(|cid| self.components.get(cid))
            .map(String::as_str)
    }

    /// Returns a representative flat RGB color for `face_id` if it has a material.
    pub fn face_base_color(&self, face_id: usize) -> Option<[u8; 3]> {
        let mat = self.face_material(face_id)?;
        Some(mat.representative_rgb(self.face_uvs(face_id)))
    }

    /// Returns the 3D vertex positions of a face in CCW order.
    pub fn face_positions(&self, face_id: usize) -> Option<[Vec3; 3]> {
        let tri = self.faces.get(face_id)?;
        Some([
            self.vertices[tri[0]],
            self.vertices[tri[1]],
            self.vertices[tri[2]],
        ])
    }

    /// Finds the third vertex index of `face_id` that is neither `u` nor `v`.
    pub fn opposite_vertex(&self, face_id: usize, u: usize, v: usize) -> Option<usize> {
        let tri = self.faces.get(face_id)?;
        tri.iter().copied().find(|&idx| idx != u && idx != v)
    }

    pub fn stats(&self) -> MeshStats {
        let mut boundary_edge_count = 0;
        let mut mountain_edge_count = 0;
        let mut valley_edge_count = 0;
        let mut flat_edge_count = 0;
        for edge in &self.edges {
            match edge.fold_kind {
                FoldKind::Boundary => boundary_edge_count += 1,
                FoldKind::Mountain => mountain_edge_count += 1,
                FoldKind::Valley => valley_edge_count += 1,
                FoldKind::Flat => flat_edge_count += 1,
            }
        }
        MeshStats {
            vertex_count: self.vertices.len(),
            face_count: self.faces.len(),
            edge_count: self.edges.len(),
            boundary_edge_count,
            mountain_edge_count,
            valley_edge_count,
            flat_edge_count,
            surface_area: self.surface_area,
            bbox: self.bbox,
        }
    }
}

fn build_edge_adjacency(
    vertices: &[Vec3],
    faces: &[[usize; 3]],
    face_normals: &[Vec3],
    flat_threshold_rad: f64,
) -> (Vec<MeshEdge>, Vec<[usize; 3]>) {
    let mut edges: Vec<MeshEdge> = Vec::new();
    let mut face_edges = vec![[0usize; 3]; faces.len()];
    let mut open_edge_map: HashMap<(usize, usize), usize> = HashMap::new();

    for (face_id, tri) in faces.iter().enumerate() {
        let tri_edges = [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])];
        for (slot, (u, v)) in tri_edges.into_iter().enumerate() {
            let key = if u < v { (u, v) } else { (v, u) };
            let existing_id = open_edge_map.get(&key).copied();
            let mut paired = false;

            if let Some(edge_id) = existing_id
                && let Some(edge) = edges.get_mut(edge_id)
                && edge.face_b.is_none()
                && edge.face_a != face_id
            {
                edge.face_b = Some(face_id);
                let n_a = face_normals[edge.face_a];
                let n_b = face_normals[face_id];
                let edge_vec = vertices[edge.v1] - vertices[edge.v0];
                let angle = dihedral_angle_signed(n_a, n_b, edge_vec);
                edge.dihedral_angle_rad = angle;
                edge.fold_kind = classify_fold(angle, flat_threshold_rad);
                face_edges[face_id][slot] = edge_id;
                open_edge_map.remove(&key);
                paired = true;
            }

            if !paired {
                let edge_id = edges.len();
                let length = vertices[u].distance(vertices[v]);
                edges.push(MeshEdge {
                    id: edge_id,
                    v0: u,
                    v1: v,
                    face_a: face_id,
                    face_b: None,
                    length,
                    dihedral_angle_rad: 0.0,
                    fold_kind: FoldKind::Boundary,
                });
                face_edges[face_id][slot] = edge_id;
                open_edge_map.insert(key, edge_id);
            }
        }
    }

    (edges, face_edges)
}

/// Welds duplicate 3D vertices that coincide within a scale-relative tolerance
/// (common along UV seams and hard-normal splits in glTF/GLB and OBJ exports).
/// Preserves first-appearance order so already-welded meshes keep identical indices.
fn weld_coincident_vertices(
    raw_vertices: &[Vec3],
    bbox_diag: f64,
    owners: Option<&[Option<usize>]>,
) -> (Vec<Vec3>, Vec<usize>) {
    let eps = (bbox_diag * 1e-5).clamp(1e-7, 1e-3);
    let eps_sq = eps * eps;
    let inv_cell = 1.0 / eps;

    let mut welded: Vec<Vec3> = Vec::with_capacity(raw_vertices.len());
    let mut remap: Vec<usize> = Vec::with_capacity(raw_vertices.len());
    let mut grid: HashMap<(i64, i64, i64, Option<usize>), Vec<usize>> =
        HashMap::with_capacity(raw_vertices.len());

    for (vi, &v) in raw_vertices.iter().enumerate() {
        let owner = owners.and_then(|o| o.get(vi).copied().flatten());
        let cx = (v.x * inv_cell).floor() as i64;
        let cy = (v.y * inv_cell).floor() as i64;
        let cz = (v.z * inv_cell).floor() as i64;

        let mut found = None;
        'search: for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz, owner)) {
                        for &cand_idx in bucket {
                            if (welded[cand_idx] - v).length_sq() <= eps_sq {
                                found = Some(cand_idx);
                                break 'search;
                            }
                        }
                    }
                }
            }
        }

        if let Some(existing_idx) = found {
            remap.push(existing_idx);
        } else {
            let new_idx = welded.len();
            welded.push(v);
            grid.entry((cx, cy, cz, owner)).or_default().push(new_idx);
            remap.push(new_idx);
        }
    }

    (welded, remap)
}

pub(crate) fn classify_fold(angle_rad: f64, flat_threshold_rad: f64) -> FoldKind {
    if angle_rad.abs() <= flat_threshold_rad {
        FoldKind::Flat
    } else if angle_rad > 0.0 {
        FoldKind::Mountain
    } else {
        FoldKind::Valley
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn welds_uv_seam_duplicate_vertices_into_manifold_edge_preserving_uvs() {
        // Two triangles meeting along edge (0,0,0)-(10,0,0) with DUPLICATE vertex indices
        // (simulating a glTF/GLB or OBJ UV seam) and different UVs on each side.
        let vertices = vec![
            Vec3::new(0.0, 0.0, 0.0),  // 0
            Vec3::new(10.0, 0.0, 0.0), // 1
            Vec3::new(5.0, 10.0, 0.0), // 2
            Vec3::new(10.0, 0.0, 0.0), // 3 (duplicate of 1)
            Vec3::new(0.0, 0.0, 0.0),  // 4 (duplicate of 0)
            Vec3::new(5.0, 0.0, 10.0), // 5
        ];
        let faces = vec![[0, 1, 2], [3, 4, 5]];
        let uvs = vec![
            Some([Vec2::new(0.0, 0.0), Vec2::new(0.5, 0.0), Vec2::new(0.25, 0.5)]),
            Some([Vec2::new(1.0, 1.0), Vec2::new(0.5, 1.0), Vec2::new(0.75, 0.5)]),
        ];

        let mesh = Mesh::from_indexed_with_materials(vertices, faces, Vec::new(), &[None, None], &uvs)
            .expect("welded mesh");

        assert_eq!(mesh.vertices().len(), 4);
        assert_eq!(mesh.edges().len(), 5);
        let shared = mesh
            .edges()
            .iter()
            .filter(|e| !e.is_boundary())
            .count();
        assert_eq!(shared, 1, "UV-seam edge must be welded into a manifold shared edge");
        assert_eq!(mesh.face_uvs(0), uvs[0]);
        assert_eq!(mesh.face_uvs(1), uvs[1]);
    }
}
