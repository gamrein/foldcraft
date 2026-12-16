//! ASCII and Binary `.stl` importer (with automatic vertex welding) and binary writer.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use foldcraft_core::Mesh;
use foldcraft_math::Vec3;

use crate::IoError;

/// Default welding quantization scale (`1e5` -> 0.00001 unit snap tolerance).
const WELD_SCALE: f64 = 1e5;

/// Loads and parses an ASCII or Binary `.stl` file from disk.
pub fn load_stl(path: &Path) -> Result<Mesh, IoError> {
    let bytes = fs::read(path)?;
    parse_stl(&bytes)
}

/// Parses raw `.stl` bytes, automatically detecting Binary vs. ASCII format
/// and welding coincident vertices to reconstruct manifold edge adjacency.
pub fn parse_stl(bytes: &[u8]) -> Result<Mesh, IoError> {
    if is_binary_stl(bytes) {
        parse_stl_binary(bytes)
    } else {
        let text = std::str::from_utf8(bytes).map_err(|_| IoError::Parse {
            format: "STL",
            line: None,
            message: "file is neither valid binary STL nor valid UTF-8 ASCII STL".to_string(),
        })?;
        parse_stl_ascii(text)
    }
}

/// Detects binary STL strictly by checking the exact 84 + 50 * tri_count byte length.
fn is_binary_stl(bytes: &[u8]) -> bool {
    if bytes.len() < 84 {
        return false;
    }
    let count_bytes: [u8; 4] = [bytes[80], bytes[81], bytes[82], bytes[83]];
    let tri_count = u32::from_le_bytes(count_bytes) as usize;
    let Some(expected_len) = tri_count.checked_mul(50).and_then(|n| n.checked_add(84)) else {
        return false;
    };
    expected_len == bytes.len() && tri_count > 0
}

fn parse_stl_binary(bytes: &[u8]) -> Result<Mesh, IoError> {
    let count_bytes: [u8; 4] = [bytes[80], bytes[81], bytes[82], bytes[83]];
    let tri_count = u32::from_le_bytes(count_bytes) as usize;

    let mut welder = VertexWelder::default();
    let mut faces = Vec::with_capacity(tri_count);

    for i in 0..tri_count {
        let offset = 84 + i * 50;
        // Skip 12-byte facet normal (we compute exact normals from vertices).
        let v0 = read_vec3_le(bytes, offset + 12)?;
        let v1 = read_vec3_le(bytes, offset + 24)?;
        let v2 = read_vec3_le(bytes, offset + 36)?;

        let i0 = welder.insert(v0);
        let i1 = welder.insert(v1);
        let i2 = welder.insert(v2);
        faces.push([i0, i1, i2]);
    }

    Ok(Mesh::from_indexed(welder.vertices, faces)?)
}

fn parse_stl_ascii(text: &str) -> Result<Mesh, IoError> {
    let mut welder = VertexWelder::default();
    let mut faces = Vec::new();
    let mut current_tri: Vec<usize> = Vec::with_capacity(3);

    for (idx, raw_line) in text.lines().enumerate() {
        let line_num = idx + 1;
        let line = raw_line.trim();
        let mut parts = line.split_whitespace();
        let Some(kw) = parts.next() else {
            continue;
        };

        if kw.eq_ignore_ascii_case("vertex") {
            let x = parse_ascii_f64(parts.next(), line_num)?;
            let y = parse_ascii_f64(parts.next(), line_num)?;
            let z = parse_ascii_f64(parts.next(), line_num)?;
            current_tri.push(welder.insert(Vec3::new(x, y, z)));
            if current_tri.len() == 3 {
                faces.push([current_tri[0], current_tri[1], current_tri[2]]);
                current_tri.clear();
            }
        } else if kw.eq_ignore_ascii_case("endloop") && !current_tri.is_empty() {
            return Err(IoError::Parse {
                format: "STL",
                line: Some(line_num),
                message: format!(
                    "expected 3 vertices inside facet loop, found {}",
                    current_tri.len()
                ),
            });
        }
    }

    Ok(Mesh::from_indexed(welder.vertices, faces)?)
}

/// Serializes a `Mesh` into standard Binary STL bytes.
pub fn mesh_to_stl_binary(mesh: &Mesh) -> Vec<u8> {
    let tri_count = mesh.faces().len();
    let mut out = Vec::with_capacity(84 + tri_count * 50);

    let mut header = [0u8; 80];
    let banner = b"FoldCraft Binary STL";
    header[..banner.len()].copy_from_slice(banner);
    out.extend_from_slice(&header);
    out.extend_from_slice(&(tri_count as u32).to_le_bytes());

    let verts = mesh.vertices();
    let normals = mesh.face_normals();
    for (idx, tri) in mesh.faces().iter().enumerate() {
        write_vec3_le(&mut out, normals[idx]);
        write_vec3_le(&mut out, verts[tri[0]]);
        write_vec3_le(&mut out, verts[tri[1]]);
        write_vec3_le(&mut out, verts[tri[2]]);
        out.extend_from_slice(&0u16.to_le_bytes());
    }
    out
}

fn read_vec3_le(bytes: &[u8], offset: usize) -> Result<Vec3, IoError> {
    let x = read_f32_le(bytes, offset)?;
    let y = read_f32_le(bytes, offset + 4)?;
    let z = read_f32_le(bytes, offset + 8)?;
    Ok(Vec3::new(f64::from(x), f64::from(y), f64::from(z)))
}

fn read_f32_le(bytes: &[u8], offset: usize) -> Result<f32, IoError> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| IoError::Parse {
            format: "STL",
            line: None,
            message: "unexpected end of binary STL data".to_string(),
        })?;
    let arr: [u8; 4] = [slice[0], slice[1], slice[2], slice[3]];
    Ok(f32::from_le_bytes(arr))
}

fn write_vec3_le(out: &mut Vec<u8>, v: Vec3) {
    out.extend_from_slice(&(v.x as f32).to_le_bytes());
    out.extend_from_slice(&(v.y as f32).to_le_bytes());
    out.extend_from_slice(&(v.z as f32).to_le_bytes());
}

fn parse_ascii_f64(tok: Option<&str>, line: usize) -> Result<f64, IoError> {
    let s = tok.ok_or_else(|| IoError::Parse {
        format: "STL",
        line: Some(line),
        message: "missing vertex coordinate".to_string(),
    })?;
    s.parse::<f64>().map_err(|_| IoError::Parse {
        format: "STL",
        line: Some(line),
        message: format!("invalid coordinate '{s}'"),
    })
}

#[derive(Default)]
struct VertexWelder {
    vertices: Vec<Vec3>,
    map: HashMap<(i64, i64, i64), usize>,
}

impl VertexWelder {
    fn insert(&mut self, v: Vec3) -> usize {
        let key = (
            (v.x * WELD_SCALE).round() as i64,
            (v.y * WELD_SCALE).round() as i64,
            (v.z * WELD_SCALE).round() as i64,
        );
        if let Some(&idx) = self.map.get(&key) {
            return idx;
        }
        let idx = self.vertices.len();
        self.vertices.push(v);
        self.map.insert(key, idx);
        idx
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foldcraft_core::primitives;

    #[test]
    fn binary_stl_round_trip_welds_vertices_into_closed_manifold() {
        let cube = primitives::cube(30.0).expect("cube");
        let bytes = mesh_to_stl_binary(&cube);
        let parsed = parse_stl(&bytes).expect("parse binary stl");
        let stats = parsed.stats();
        assert_eq!(stats.vertex_count, 8);
        assert_eq!(stats.face_count, 12);
        assert_eq!(stats.boundary_edge_count, 0);
        assert_eq!(stats.mountain_edge_count, 12);
    }

    #[test]
    fn ascii_stl_parses_and_welds_tetrahedron() {
        let ascii = "\
solid tet
  facet normal 0 0 1
    outer loop
      vertex 0 0 0
      vertex 10 0 0
      vertex 5 10 0
    endloop
  endfacet
  facet normal 0 0 1
    outer loop
      vertex 10 0 0
      vertex 0 0 0
      vertex 5 5 10
    endloop
  endfacet
endsolid tet
";
        let mesh = parse_stl(ascii.as_bytes()).expect("parse ascii stl");
        assert_eq!(mesh.vertices().len(), 4);
        assert_eq!(mesh.faces().len(), 2);
        assert_eq!(mesh.edges().len(), 5); // 1 shared edge + 4 boundary edges
    }
}
