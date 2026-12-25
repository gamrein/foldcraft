//! Wavefront `.obj` importer and writer with `.mtl` material and UV texture coordinate support.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use foldcraft_core::{Material, Mesh};
use foldcraft_math::{Vec2, Vec3};

use crate::mtl::{load_mtl, write_mtl_and_textures};
use crate::IoError;

/// Loads and parses a Wavefront `.obj` file from disk, automatically resolving referenced `.mtl`
/// libraries and `map_Kd` textures relative to the `.obj` directory.
pub fn load_obj(path: &Path) -> Result<Mesh, IoError> {
    let content = fs::read_to_string(path)?;
    parse_obj_with_base_dir(&content, path.parent())
}

/// Parses Wavefront `.obj` text into a triangulated `Mesh` without external `.mtl` file lookup.
pub fn parse_obj(content: &str) -> Result<Mesh, IoError> {
    parse_obj_with_base_dir(content, None)
}

/// Parses Wavefront `.obj` text into a triangulated `Mesh`, resolving `mtllib` references in `base_dir`.
///
/// Supports arbitrary convex polygon faces (fan-triangulated), positive 1-based indices,
/// negative relative indices, `vt` texture coordinates, `mtllib`/`usemtl`, and `v`, `v/vt`, `v//vn`, `v/vt/vn`.
#[allow(clippy::too_many_lines)]
pub fn parse_obj_with_base_dir(content: &str, base_dir: Option<&Path>) -> Result<Mesh, IoError> {
    let mut vertices: Vec<Vec3> = Vec::new();
    let mut texcoords: Vec<Vec2> = Vec::new();
    let mut faces: Vec<[usize; 3]> = Vec::new();
    let mut face_materials: Vec<Option<usize>> = Vec::new();
    let mut face_uvs: Vec<Option<[Vec2; 3]>> = Vec::new();
    let mut face_components: Vec<Option<usize>> = Vec::new();
    let mut quad_pairs: Vec<[usize; 2]> = Vec::new();

    let mut components: Vec<String> = Vec::new();
    let mut component_lookup: HashMap<String, usize> = HashMap::new();
    let mut active_component: Option<usize> = None;

    let mut materials: Vec<Material> = Vec::new();
    let mut material_lookup: HashMap<String, usize> = HashMap::new();
    let mut active_material: Option<usize> = None;

    for (idx, raw_line) in content.lines().enumerate() {
        let line_num = idx + 1;
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }

        let mut parts = line.split_whitespace();
        let Some(keyword) = parts.next() else {
            continue;
        };

        match keyword {
            "o" | "g" => {
                let comp_name = line
                    .strip_prefix(keyword)
                    .unwrap_or("")
                    .trim();
                if !comp_name.is_empty() {
                    let cid = *component_lookup
                        .entry(comp_name.to_string())
                        .or_insert_with(|| {
                            let id = components.len();
                            components.push(comp_name.to_string());
                            id
                        });
                    active_component = Some(cid);
                }
            }
            "v" => {
                let x = parse_f64(parts.next(), line_num, "missing vertex X")?;
                let y = parse_f64(parts.next(), line_num, "missing vertex Y")?;
                let z = parse_f64(parts.next(), line_num, "missing vertex Z")?;
                vertices.push(Vec3::new(x, y, z));
            }
            "vt" => {
                let u = parse_f64(parts.next(), line_num, "missing UV coordinate U")?;
                let v = parts
                    .next()
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(0.0);
                texcoords.push(Vec2::new(u, v));
            }
            "mtllib" => {
                if let Some(dir) = base_dir {
                    let rel = line
                        .strip_prefix("mtllib")
                        .unwrap_or("")
                        .trim()
                        .replace('\\', "/");
                    if !rel.is_empty()
                        && let Ok(loaded) = load_mtl(&dir.join(&rel))
                    {
                        for mat in loaded {
                            let id = materials.len();
                            material_lookup.insert(mat.name.clone(), id);
                            materials.push(mat);
                        }
                    }
                }
            }
            "usemtl" => {
                let name = line.strip_prefix("usemtl").unwrap_or("").trim();
                active_material = material_lookup.get(name).copied();
            }
            "f" => {
                let mut poly_v: Vec<usize> = Vec::new();
                let mut poly_vt: Vec<Option<Vec2>> = Vec::new();
                for token in parts {
                    let mut segs = token.split('/');
                    let v_str = segs.next().unwrap_or("");
                    let raw_v: isize = v_str.parse().map_err(|_| IoError::Parse {
                        format: "OBJ",
                        line: Some(line_num),
                        message: format!("invalid face vertex index '{token}'"),
                    })?;
                    let v_resolved = resolve_obj_index(raw_v, vertices.len(), line_num)?;
                    poly_v.push(v_resolved);

                    let uv = segs
                        .next()
                        .filter(|s| !s.is_empty())
                        .and_then(|vt_str| vt_str.parse::<isize>().ok())
                        .and_then(|raw_vt| resolve_obj_index_opt(raw_vt, texcoords.len()))
                        .map(|vt_idx| texcoords[vt_idx]);
                    poly_vt.push(uv);
                }
                if poly_v.len() < 3 {
                    return Err(IoError::Parse {
                        format: "OBJ",
                        line: Some(line_num),
                        message: "face must have at least 3 vertices".to_string(),
                    });
                }
                // Fan triangulation for quads and n-gons, preserving UVs, material ID, component, and quad topology.
                let first_face = faces.len();
                for i in 1..(poly_v.len() - 1) {
                    faces.push([poly_v[0], poly_v[i], poly_v[i + 1]]);
                    face_materials.push(active_material);
                    let tri_uv = match (poly_vt[0], poly_vt[i], poly_vt[i + 1]) {
                        (Some(a), Some(b), Some(c)) => Some([a, b, c]),
                        _ => None,
                    };
                    face_uvs.push(tri_uv);
                    face_components.push(active_component);
                }
                if poly_v.len() == 4 {
                    quad_pairs.push([first_face, first_face + 1]);
                }
            }
            _ => {}
        }
    }

    Ok(Mesh::from_indexed_full(
        vertices,
        faces,
        materials,
        &face_materials,
        &face_uvs,
        &quad_pairs,
        components,
        &face_components,
    )?)
}

/// Serializes a `Mesh` to Wavefront `.obj` text (including `vt` UVs and `usemtl` if present).
#[must_use]
pub fn mesh_to_obj(mesh: &Mesh, name: &str) -> String {
    mesh_to_obj_with_mtllib(mesh, name, None)
}

fn mesh_to_obj_with_mtllib(mesh: &Mesh, name: &str, mtllib: Option<&str>) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "# Exported by FoldCraft");
    if let Some(mtl) = mtllib {
        let _ = writeln!(out, "mtllib {mtl}");
    }
    let _ = writeln!(out, "o {name}");
    for v in mesh.vertices() {
        let _ = writeln!(out, "v {:.6} {:.6} {:.6}", v.x, v.y, v.z);
    }

    let mut vt_list: Vec<Vec2> = Vec::new();
    let mut face_vt_indices: Vec<Option<[usize; 3]>> = Vec::with_capacity(mesh.faces().len());
    for face_id in 0..mesh.faces().len() {
        if let Some(uvs) = mesh.face_uvs(face_id) {
            let base = vt_list.len() + 1;
            vt_list.extend_from_slice(&uvs);
            face_vt_indices.push(Some([base, base + 1, base + 2]));
        } else {
            face_vt_indices.push(None);
        }
    }
    for uv in &vt_list {
        let _ = writeln!(out, "vt {:.6} {:.6}", uv.x, uv.y);
    }

    let mut last_mat: Option<usize> = None;
    for (face_id, f) in mesh.faces().iter().enumerate() {
        let mat_idx = mesh.face_material_index(face_id);
        if mat_idx != last_mat {
            if let Some(mi) = mat_idx
                && let Some(mat) = mesh.materials().get(mi)
            {
                let _ = writeln!(out, "usemtl {}", mat.name);
            }
            last_mat = mat_idx;
        }
        if let Some([vt0, vt1, vt2]) = face_vt_indices[face_id] {
            let _ = writeln!(
                out,
                "f {}/{} {}/{} {}/{}",
                f[0] + 1,
                vt0,
                f[1] + 1,
                vt1,
                f[2] + 1,
                vt2
            );
        } else {
            let _ = writeln!(out, "f {} {} {}", f[0] + 1, f[1] + 1, f[2] + 1);
        }
    }
    out
}

/// Writes an `.obj` file to disk, and when the mesh has materials/textures, also writes a sibling `.mtl`
/// library and `.png` texture files.
pub fn write_obj_with_materials(path: &Path, mesh: &Mesh, name: &str) -> Result<(), IoError> {
    let mtllib_name = if mesh.has_materials() {
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("model");
        let mtl_filename = format!("{stem}.mtl");
        let mtl_path = path.with_file_name(&mtl_filename);
        write_mtl_and_textures(&mtl_path, mesh.materials())?;
        Some(mtl_filename)
    } else {
        None
    };

    let obj_text = mesh_to_obj_with_mtllib(mesh, name, mtllib_name.as_deref());
    fs::write(path, obj_text)?;
    Ok(())
}

fn parse_f64(token: Option<&str>, line: usize, missing_msg: &str) -> Result<f64, IoError> {
    let s = token.ok_or_else(|| IoError::Parse {
        format: "OBJ",
        line: Some(line),
        message: missing_msg.to_string(),
    })?;
    s.parse::<f64>().map_err(|_| IoError::Parse {
        format: "OBJ",
        line: Some(line),
        message: format!("invalid floating-point coordinate '{s}'"),
    })
}

fn resolve_obj_index(raw: isize, count: usize, line: usize) -> Result<usize, IoError> {
    resolve_obj_index_opt(raw, count).ok_or_else(|| IoError::Parse {
        format: "OBJ",
        line: Some(line),
        message: format!("vertex index {raw} out of range (currently {count} vertices)"),
    })
}

fn resolve_obj_index_opt(raw: isize, count: usize) -> Option<usize> {
    match raw.cmp(&0) {
        std::cmp::Ordering::Greater => {
            let idx = (raw - 1) as usize;
            (idx < count).then_some(idx)
        }
        std::cmp::Ordering::Less => {
            let offset = raw.unsigned_abs();
            (offset <= count).then(|| count - offset)
        }
        std::cmp::Ordering::Equal => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foldcraft_core::primitives;

    #[test]
    fn parses_quad_faces_and_negative_indices() {
        let obj = "\
# Simple quad pyramid base + apex
v 0 0 0
v 10 0 0
v 10 10 0
v 0 10 0
v 5 5 12
f 1/1/1 4/2/1 3/3/1 2/4/1
f -5 -4 -1
f -4 -3 -1
f -3 -2 -1
f -2 -5 -1
";
        let mesh = parse_obj(obj).expect("valid OBJ");
        assert_eq!(mesh.vertices().len(), 5);
        assert_eq!(mesh.faces().len(), 6);
        assert_eq!(mesh.quad_pairs(), &[[0, 1]]);
    }

    #[test]
    fn obj_round_trip_preserves_cube_topology() {
        let cube = primitives::cube(20.0).expect("cube");
        let text = mesh_to_obj(&cube, "TestCube");
        let parsed = parse_obj(&text).expect("round-trip parse");
        assert_eq!(parsed.stats().vertex_count, 8);
        assert_eq!(parsed.stats().face_count, 12);
        assert_eq!(parsed.stats().mountain_edge_count, 12);
        assert_eq!(parsed.stats().flat_edge_count, 6);
    }

    #[test]
    fn obj_mtl_png_round_trip_preserves_uvs_and_textures() {
        let dir = std::env::temp_dir().join(format!("foldcraft_mtl_test_{}", std::process::id()));
        fs::create_dir_all(&dir).expect("mkdir");
        let obj_path = dir.join("textured_cube.obj");

        let original = primitives::textured_cube(40.0).expect("textured cube");
        write_obj_with_materials(&obj_path, &original, "TexturedCube").expect("write obj+mtl+png");

        let reloaded = load_obj(&obj_path).expect("reload obj+mtl+png");
        assert!(reloaded.has_materials());
        assert!(reloaded.has_textures());
        assert_eq!(reloaded.materials().len(), 1);
        assert_eq!(
            reloaded.materials()[0].diffuse_texture.as_ref().map(|t| (t.width, t.height)),
            Some((384, 256))
        );
        assert!(reloaded.face_uvs(0).is_some());
        let _ = fs::remove_dir_all(&dir);
    }
}
