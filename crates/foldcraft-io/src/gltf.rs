//! Pure-Rust glTF 2.0 (`.gltf` and binary `.glb`) mesh importer.
//!
//! Supports zero-dependency JSON parsing, embedded `data:` base64 URIs, relative external
//! `.bin`/image files, node TRS/matrix transforms, `POSITION`, `TEXCOORD_0`, triangle indices
//! (`u8`/`u16`/`u32`), `baseColorFactor`, and embedded PNG/BMP/PPM `baseColorTexture` decoding.
//! Unsupported texture formats (e.g. JPEG) gracefully fall back to `baseColorFactor`.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use foldcraft_core::{Material, Mesh, TextureImage};
use foldcraft_math::{Vec2, Vec3};

use crate::image_codec::{base64_decode, decode_image_bytes};
use crate::IoError;

const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
const GLB_CHUNK_JSON: u32 = 0x4E4F_534A; // "JSON"
const GLB_CHUNK_BIN: u32 = 0x004E_4942; // "BIN\0"

/// Loads a `.gltf` or `.glb` file from disk into a FoldCraft `Mesh`.
pub fn load_gltf(path: &Path) -> Result<Mesh, IoError> {
    let bytes = fs::read(path)?;
    let base_dir = path.parent();
    parse_gltf_bytes(&bytes, base_dir)
}

/// Parses `.glb` binary or `.gltf` JSON bytes into a FoldCraft `Mesh`.
pub fn parse_gltf_bytes(bytes: &[u8], base_dir: Option<&Path>) -> Result<Mesh, IoError> {
    let (json_bytes, bin_chunk) = if bytes.len() >= 12
        && u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) == GLB_MAGIC
    {
        split_glb_chunks(bytes)?
    } else {
        (bytes, None)
    };

    let json_str = std::str::from_utf8(json_bytes).map_err(|e| parse_err(format!("invalid UTF-8 JSON: {e}")))?;
    let root = parse_json(json_str)?;

    let buffers = load_buffers(&root, bin_chunk, base_dir)?;
    let materials = load_materials(&root, &buffers, base_dir);

    let mut all_verts: Vec<Vec3> = Vec::new();
    let mut all_faces: Vec<[usize; 3]> = Vec::new();
    let mut all_face_mats: Vec<Option<usize>> = Vec::new();
    let mut all_face_uvs: Vec<Option<[Vec2; 3]>> = Vec::new();
    let mut all_face_comps: Vec<Option<usize>> = Vec::new();
    let mut components: Vec<String> = Vec::new();
    let mut comp_lookup: BTreeMap<String, usize> = BTreeMap::new();

    let meshes = root.get("meshes").and_then(JsonValue::as_array).unwrap_or(&[]);
    let nodes = root.get("nodes").and_then(JsonValue::as_array).unwrap_or(&[]);

    let mut visited_any_node = false;
    if let Some(scenes) = root.get("scenes").and_then(JsonValue::as_array)
        && !scenes.is_empty()
    {
        let scene_idx = root
            .get("scene")
            .and_then(JsonValue::as_usize)
            .unwrap_or(0)
            .min(scenes.len() - 1);
        if let Some(scene_nodes) = scenes[scene_idx].get("nodes").and_then(JsonValue::as_array) {
            for node_val in scene_nodes {
                if let Some(node_idx) = node_val.as_usize() {
                    visited_any_node = true;
                    visit_node(
                        node_idx,
                        nodes,
                        meshes,
                        &root,
                        &buffers,
                        Mat4::IDENTITY,
                        &mut all_verts,
                        &mut all_faces,
                        &mut all_face_mats,
                        &mut all_face_uvs,
                        &mut all_face_comps,
                        &mut components,
                        &mut comp_lookup,
                    );
                }
            }
        }
    }

    if !visited_any_node {
        for mesh_val in meshes {
            let comp_id = mesh_val
                .get("name")
                .and_then(JsonValue::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|name| register_component(name, &mut components, &mut comp_lookup));
            append_mesh_primitives(
                mesh_val,
                &root,
                &buffers,
                Mat4::IDENTITY,
                comp_id,
                &mut all_verts,
                &mut all_faces,
                &mut all_face_mats,
                &mut all_face_uvs,
                &mut all_face_comps,
            );
        }
    }

    if all_faces.is_empty() {
        return Err(parse_err("glTF file contains no valid triangle geometry"));
    }

    Mesh::from_indexed_full(
        all_verts,
        all_faces,
        materials,
        &all_face_mats,
        &all_face_uvs,
        &[],
        components,
        &all_face_comps,
    )
    .map_err(|e| parse_err(e.to_string()))
}

fn parse_err(message: impl Into<String>) -> IoError {
    IoError::Parse {
        format: "glTF",
        line: None,
        message: message.into(),
    }
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let slice = bytes.get(offset..offset + 4)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u16_le(bytes: &[u8], offset: usize) -> Option<u16> {
    let slice = bytes.get(offset..offset + 2)?;
    Some(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_f32_le(bytes: &[u8], offset: usize) -> Option<f32> {
    let slice = bytes.get(offset..offset + 4)?;
    Some(f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn split_glb_chunks(bytes: &[u8]) -> Result<(&[u8], Option<&[u8]>), IoError> {
    let version = read_u32_le(bytes, 4).ok_or_else(|| parse_err("truncated GLB header"))?;
    if version != 2 {
        return Err(parse_err(format!("unsupported GLB version {version} (expected 2)")));
    }
    let total_len = read_u32_le(bytes, 8)
        .ok_or_else(|| parse_err("truncated GLB length"))? as usize;
    let end = total_len.min(bytes.len());

    let mut offset = 12usize;
    let mut json_chunk: Option<&[u8]> = None;
    let mut bin_chunk: Option<&[u8]> = None;

    while offset + 8 <= end {
        let chunk_len = read_u32_le(bytes, offset).unwrap_or(0) as usize;
        let chunk_type = read_u32_le(bytes, offset + 4).unwrap_or(0);
        offset += 8;
        let chunk_end = offset.saturating_add(chunk_len);
        if chunk_end > end {
            return Err(parse_err("GLB chunk exceeds file length"));
        }
        let data = &bytes[offset..chunk_end];
        match chunk_type {
            GLB_CHUNK_JSON if json_chunk.is_none() => json_chunk = Some(data),
            GLB_CHUNK_BIN if bin_chunk.is_none() => bin_chunk = Some(data),
            _ => {}
        }
        offset = chunk_end;
    }

    let json = json_chunk.ok_or_else(|| parse_err("GLB file missing JSON chunk"))?;
    Ok((json, bin_chunk))
}

fn load_buffers(
    root: &JsonValue,
    bin_chunk: Option<&[u8]>,
    base_dir: Option<&Path>,
) -> Result<Vec<Vec<u8>>, IoError> {
    let Some(arr) = root.get("buffers").and_then(JsonValue::as_array) else {
        return Ok(bin_chunk.map_or_else(Vec::new, |b| vec![b.to_vec()]));
    };

    let mut out = Vec::with_capacity(arr.len());
    for (idx, buf_val) in arr.iter().enumerate() {
        if let Some(uri) = buf_val.get("uri").and_then(JsonValue::as_str) {
            out.push(resolve_uri_bytes(uri, base_dir)?);
        } else if idx == 0
            && let Some(bin) = bin_chunk
        {
            out.push(bin.to_vec());
        } else {
            out.push(Vec::new());
        }
    }
    Ok(out)
}

fn resolve_uri_bytes(uri: &str, base_dir: Option<&Path>) -> Result<Vec<u8>, IoError> {
    if let Some(rest) = uri.strip_prefix("data:") {
        let Some((_, payload)) = rest.split_once(";base64,") else {
            return Err(parse_err("unsupported data URI encoding (expected base64)"));
        };
        return base64_decode(payload).map_err(|_| parse_err("invalid base64 in data URI"));
    }
    let Some(dir) = base_dir else {
        return Err(parse_err(format!("cannot resolve external URI '{uri}' without base directory")));
    };
    let path = dir.join(uri);
    Ok(fs::read(path)?)
}

fn load_materials(
    root: &JsonValue,
    buffers: &[Vec<u8>],
    base_dir: Option<&Path>,
) -> Vec<Material> {
    let Some(mats) = root.get("materials").and_then(JsonValue::as_array) else {
        return Vec::new();
    };
    let textures = root.get("textures").and_then(JsonValue::as_array).unwrap_or(&[]);
    let images = root.get("images").and_then(JsonValue::as_array).unwrap_or(&[]);
    let buffer_views = root.get("bufferViews").and_then(JsonValue::as_array).unwrap_or(&[]);

    mats.iter()
        .enumerate()
        .map(|(idx, mat_val)| {
            let name = mat_val
                .get("name")
                .and_then(JsonValue::as_str)
                .map_or_else(|| format!("gltf_mat_{idx}"), str::to_string);
            let pbr = mat_val.get("pbrMetallicRoughness");
            let diffuse_color = pbr
                .and_then(|p| p.get("baseColorFactor"))
                .and_then(JsonValue::as_array)
                .and_then(|arr| {
                    let r = arr.first()?.as_f64()?;
                    let g = arr.get(1)?.as_f64()?;
                    let b = arr.get(2)?.as_f64()?;
                    Some([to_u8_color(r), to_u8_color(g), to_u8_color(b)])
                })
                .unwrap_or([230, 228, 222]);

            let diffuse_texture = pbr
                .and_then(|p| p.get("baseColorTexture"))
                .and_then(|t| t.get("index"))
                .and_then(JsonValue::as_usize)
                .and_then(|tex_idx| textures.get(tex_idx))
                .and_then(|tex_val| tex_val.get("source"))
                .and_then(JsonValue::as_usize)
                .and_then(|img_idx| images.get(img_idx))
                .and_then(|img_val| decode_gltf_image(img_val, buffer_views, buffers, base_dir));

            Material {
                name,
                diffuse_color,
                diffuse_texture,
                texture_path: None,
            }
        })
        .collect()
}

fn to_u8_color(v: f64) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn decode_gltf_image(
    img_val: &JsonValue,
    buffer_views: &[JsonValue],
    buffers: &[Vec<u8>],
    base_dir: Option<&Path>,
) -> Option<TextureImage> {
    if let Some(bv_idx) = img_val.get("bufferView").and_then(JsonValue::as_usize) {
        let slice = buffer_view_slice(buffer_views, buffers, bv_idx)?;
        // Gracefully skip unsupported formats (e.g., JPEG) and fall back to baseColorFactor.
        return decode_image_bytes(slice).ok();
    }
    if let Some(uri) = img_val.get("uri").and_then(JsonValue::as_str) {
        let bytes = resolve_uri_bytes(uri, base_dir).ok()?;
        return decode_image_bytes(&bytes).ok();
    }
    None
}

fn buffer_view_slice<'a>(
    buffer_views: &[JsonValue],
    buffers: &'a [Vec<u8>],
    bv_idx: usize,
) -> Option<&'a [u8]> {
    let bv = buffer_views.get(bv_idx)?;
    let buf_idx = bv.get("buffer")?.as_usize()?;
    let offset = bv.get("byteOffset").and_then(JsonValue::as_usize).unwrap_or(0);
    let len = bv.get("byteLength")?.as_usize()?;
    let buf = buffers.get(buf_idx)?;
    buf.get(offset..offset.checked_add(len)?)
}

fn register_component(
    name: &str,
    components: &mut Vec<String>,
    comp_lookup: &mut BTreeMap<String, usize>,
) -> usize {
    if let Some(&id) = comp_lookup.get(name) {
        return id;
    }
    let id = components.len();
    components.push(name.to_string());
    comp_lookup.insert(name.to_string(), id);
    id
}

#[allow(clippy::too_many_arguments)]
fn visit_node(
    node_idx: usize,
    nodes: &[JsonValue],
    meshes: &[JsonValue],
    root: &JsonValue,
    buffers: &[Vec<u8>],
    parent_xform: Mat4,
    all_verts: &mut Vec<Vec3>,
    all_faces: &mut Vec<[usize; 3]>,
    all_face_mats: &mut Vec<Option<usize>>,
    all_face_uvs: &mut Vec<Option<[Vec2; 3]>>,
    all_face_comps: &mut Vec<Option<usize>>,
    components: &mut Vec<String>,
    comp_lookup: &mut BTreeMap<String, usize>,
) {
    let Some(node) = nodes.get(node_idx) else {
        return;
    };
    let local = node_transform(node);
    let world = parent_xform.mul(local);

    if let Some(mesh_idx) = node.get("mesh").and_then(JsonValue::as_usize)
        && let Some(mesh_val) = meshes.get(mesh_idx)
    {
        let comp_name = node
            .get("name")
            .and_then(JsonValue::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                mesh_val
                    .get("name")
                    .and_then(JsonValue::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            });
        let comp_id = comp_name.map(|n| register_component(n, components, comp_lookup));
        append_mesh_primitives(
            mesh_val,
            root,
            buffers,
            world,
            comp_id,
            all_verts,
            all_faces,
            all_face_mats,
            all_face_uvs,
            all_face_comps,
        );
    }

    if let Some(children) = node.get("children").and_then(JsonValue::as_array) {
        for child_val in children {
            if let Some(child_idx) = child_val.as_usize() {
                visit_node(
                    child_idx,
                    nodes,
                    meshes,
                    root,
                    buffers,
                    world,
                    all_verts,
                    all_faces,
                    all_face_mats,
                    all_face_uvs,
                    all_face_comps,
                    components,
                    comp_lookup,
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn append_mesh_primitives(
    mesh_val: &JsonValue,
    root: &JsonValue,
    buffers: &[Vec<u8>],
    transform: Mat4,
    component_id: Option<usize>,
    all_verts: &mut Vec<Vec3>,
    all_faces: &mut Vec<[usize; 3]>,
    all_face_mats: &mut Vec<Option<usize>>,
    all_face_uvs: &mut Vec<Option<[Vec2; 3]>>,
    all_face_comps: &mut Vec<Option<usize>>,
) {
    let Some(primitives) = mesh_val.get("primitives").and_then(JsonValue::as_array) else {
        return;
    };
    let accessors = root.get("accessors").and_then(JsonValue::as_array).unwrap_or(&[]);
    let buffer_views = root.get("bufferViews").and_then(JsonValue::as_array).unwrap_or(&[]);

    for prim in primitives {
        let mode = prim.get("mode").and_then(JsonValue::as_usize).unwrap_or(4);
        if mode != 4 {
            continue; // Only TRIANGLES
        }
        let Some(pos_idx) = prim
            .get("attributes")
            .and_then(|a| a.get("POSITION"))
            .and_then(JsonValue::as_usize)
        else {
            continue;
        };
        let Some(positions) = read_vec3_accessor(accessors, buffer_views, buffers, pos_idx) else {
            continue;
        };
        let uvs = prim
            .get("attributes")
            .and_then(|a| a.get("TEXCOORD_0"))
            .and_then(JsonValue::as_usize)
            .and_then(|uv_idx| read_vec2_accessor(accessors, buffer_views, buffers, uv_idx));
        let mat_id = prim.get("material").and_then(JsonValue::as_usize);

        let base_vert = all_verts.len();
        for p in positions {
            all_verts.push(transform.transform_point(p));
        }
        let vert_count = all_verts.len() - base_vert;

        let indices: Vec<usize> = prim
            .get("indices")
            .and_then(JsonValue::as_usize)
            .and_then(|idx_acc| read_indices_accessor(accessors, buffer_views, buffers, idx_acc))
            .unwrap_or_else(|| (0..vert_count).collect());

        for &[i0, i1, i2] in indices.as_chunks::<3>().0 {
            if i0 >= vert_count || i1 >= vert_count || i2 >= vert_count {
                continue;
            }
            all_faces.push([base_vert + i0, base_vert + i1, base_vert + i2]);
            all_face_mats.push(mat_id);
            all_face_comps.push(component_id);
            let tri_uvs = uvs.as_ref().and_then(|u| {
                Some([
                    Vec2::new(u.get(i0)?.x, 1.0 - u.get(i0)?.y),
                    Vec2::new(u.get(i1)?.x, 1.0 - u.get(i1)?.y),
                    Vec2::new(u.get(i2)?.x, 1.0 - u.get(i2)?.y),
                ])
            });
            all_face_uvs.push(tri_uvs);
        }
    }
}

fn accessor_layout<'a>(
    accessors: &[JsonValue],
    buffer_views: &[JsonValue],
    buffers: &'a [Vec<u8>],
    acc_idx: usize,
) -> Option<(&'a [u8], usize, usize, usize, usize)> {
    let acc = accessors.get(acc_idx)?;
    let bv_idx = acc.get("bufferView")?.as_usize()?;
    let bv = buffer_views.get(bv_idx)?;
    let bv_data = buffer_view_slice(buffer_views, buffers, bv_idx)?;
    let acc_offset = acc.get("byteOffset").and_then(JsonValue::as_usize).unwrap_or(0);
    let count = acc.get("count")?.as_usize()?;
    let comp_type = acc.get("componentType")?.as_usize()?;
    let stride = bv.get("byteStride").and_then(JsonValue::as_usize).unwrap_or(0);
    Some((bv_data, acc_offset, count, comp_type, stride))
}

fn read_vec3_accessor(
    accessors: &[JsonValue],
    buffer_views: &[JsonValue],
    buffers: &[Vec<u8>],
    acc_idx: usize,
) -> Option<Vec<Vec3>> {
    let (data, base, count, comp_type, stride) =
        accessor_layout(accessors, buffer_views, buffers, acc_idx)?;
    if comp_type != 5126 {
        return None; // FLOAT
    }
    let step = if stride == 0 { 12 } else { stride };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let off = base.checked_add(i.checked_mul(step)?)?;
        let x = f64::from(read_f32_le(data, off)?);
        let y = f64::from(read_f32_le(data, off + 4)?);
        let z = f64::from(read_f32_le(data, off + 8)?);
        out.push(Vec3::new(x, y, z));
    }
    Some(out)
}

fn read_vec2_accessor(
    accessors: &[JsonValue],
    buffer_views: &[JsonValue],
    buffers: &[Vec<u8>],
    acc_idx: usize,
) -> Option<Vec<Vec2>> {
    let (data, base, count, comp_type, stride) =
        accessor_layout(accessors, buffer_views, buffers, acc_idx)?;
    if comp_type != 5126 {
        return None; // FLOAT
    }
    let step = if stride == 0 { 8 } else { stride };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let off = base.checked_add(i.checked_mul(step)?)?;
        let x = f64::from(read_f32_le(data, off)?);
        let y = f64::from(read_f32_le(data, off + 4)?);
        out.push(Vec2::new(x, y));
    }
    Some(out)
}

fn read_indices_accessor(
    accessors: &[JsonValue],
    buffer_views: &[JsonValue],
    buffers: &[Vec<u8>],
    acc_idx: usize,
) -> Option<Vec<usize>> {
    let (data, base, count, comp_type, stride) =
        accessor_layout(accessors, buffer_views, buffers, acc_idx)?;
    let (default_step, kind) = match comp_type {
        5121 => (1usize, 0u8), // UNSIGNED_BYTE
        5123 => (2usize, 1u8), // UNSIGNED_SHORT
        5125 => (4usize, 2u8), // UNSIGNED_INT
        _ => return None,
    };
    let step = if stride == 0 { default_step } else { stride };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let off = base.checked_add(i.checked_mul(step)?)?;
        let val = match kind {
            0 => usize::from(*data.get(off)?),
            1 => usize::from(read_u16_le(data, off)?),
            _ => read_u32_le(data, off)? as usize,
        };
        out.push(val);
    }
    Some(out)
}

/// Column-major 4x4 affine matrix matching glTF's matrix specification.
#[derive(Debug, Clone, Copy)]
struct Mat4([f64; 16]);

impl Mat4 {
    const IDENTITY: Self = Self([
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, //
        0.0, 0.0, 0.0, 1.0, //
    ]);

    fn mul(self, rhs: Self) -> Self {
        let mut out = [0.0; 16];
        for col in 0..4 {
            for row in 0..4 {
                let mut sum = 0.0;
                for k in 0..4 {
                    sum += self.0[k * 4 + row] * rhs.0[col * 4 + k];
                }
                out[col * 4 + row] = sum;
            }
        }
        Self(out)
    }

    fn transform_point(self, p: Vec3) -> Vec3 {
        let m = self.0;
        Vec3::new(
            m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12],
            m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
            m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14],
        )
    }
}

fn node_transform(node: &JsonValue) -> Mat4 {
    if let Some(arr) = node.get("matrix").and_then(JsonValue::as_array)
        && arr.len() == 16
    {
        let mut m = [0.0; 16];
        for (slot, val) in m.iter_mut().zip(arr.iter()) {
            *slot = val.as_f64().unwrap_or(0.0);
        }
        return Mat4(m);
    }

    let t = node
        .get("translation")
        .and_then(JsonValue::as_array)
        .filter(|a| a.len() == 3)
        .map_or([0.0, 0.0, 0.0], |a| {
            [
                a[0].as_f64().unwrap_or(0.0),
                a[1].as_f64().unwrap_or(0.0),
                a[2].as_f64().unwrap_or(0.0),
            ]
        });
    let s = node
        .get("scale")
        .and_then(JsonValue::as_array)
        .filter(|a| a.len() == 3)
        .map_or([1.0, 1.0, 1.0], |a| {
            [
                a[0].as_f64().unwrap_or(1.0),
                a[1].as_f64().unwrap_or(1.0),
                a[2].as_f64().unwrap_or(1.0),
            ]
        });
    let q = node
        .get("rotation")
        .and_then(JsonValue::as_array)
        .filter(|a| a.len() == 4)
        .map_or([0.0, 0.0, 0.0, 1.0], |a| {
            [
                a[0].as_f64().unwrap_or(0.0),
                a[1].as_f64().unwrap_or(0.0),
                a[2].as_f64().unwrap_or(0.0),
                a[3].as_f64().unwrap_or(1.0),
            ]
        });

    let (qx, qy, qz, qw) = (q[0], q[1], q[2], q[3]);
    let (xx, yy, zz) = (qx * qx, qy * qy, qz * qz);
    let (xy, xz, yz) = (qx * qy, qx * qz, qy * qz);
    let (wx, wy, wz) = (qw * qx, qw * qy, qw * qz);

    Mat4([
        (1.0 - 2.0 * (yy + zz)) * s[0],
        (2.0 * (xy + wz)) * s[0],
        (2.0 * (xz - wy)) * s[0],
        0.0,
        (2.0 * (xy - wz)) * s[1],
        (1.0 - 2.0 * (xx + zz)) * s[1],
        (2.0 * (yz + wx)) * s[1],
        0.0,
        (2.0 * (xz + wy)) * s[2],
        (2.0 * (yz - wx)) * s[2],
        (1.0 - 2.0 * (xx + yy)) * s[2],
        0.0,
        t[0],
        t[1],
        t[2],
        1.0,
    ])
}

// ---------------------------------------------------------------------------
// Minimal pure-Rust JSON parser
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum JsonValue {
    Null,
    Bool,
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            Self::Object(map) => map.get(key),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(arr) => Some(arr),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(n) => Some(*n),
            _ => None,
        }
    }

    fn as_usize(&self) -> Option<usize> {
        let n = self.as_f64()?;
        if n.is_finite() && n >= 0.0 {
            Some(n.round() as usize)
        } else {
            None
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

fn parse_json(input: &str) -> Result<JsonValue, IoError> {
    let mut parser = JsonParser {
        bytes: input.as_bytes(),
        pos: 0,
    };
    let val = parser.parse_value()?;
    parser.skip_ws();
    Ok(val)
}

impl JsonParser<'_> {
    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_value(&mut self) -> Result<JsonValue, IoError> {
        self.skip_ws();
        let Some(&b) = self.bytes.get(self.pos) else {
            return Err(parse_err("unexpected end of JSON"));
        };
        match b {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => self.parse_string().map(JsonValue::String),
            b't' => self.expect_lit(b"true", JsonValue::Bool),
            b'f' => self.expect_lit(b"false", JsonValue::Bool),
            b'n' => self.expect_lit(b"null", JsonValue::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            other => Err(parse_err(format!("unexpected JSON byte: {}", char::from(other)))),
        }
    }

    fn expect_lit(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, IoError> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(parse_err("invalid JSON literal"))
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, IoError> {
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b':') {
                return Err(parse_err("expected ':' in JSON object"));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(&b',') => self.pos += 1,
                Some(&b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => return Err(parse_err("expected ',' or '}' in JSON object")),
            }
        }
    }

    fn parse_array(&mut self) -> Result<JsonValue, IoError> {
        self.pos += 1; // '['
        let mut arr = Vec::new();
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(arr));
        }
        loop {
            arr.push(self.parse_value()?);
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(&b',') => self.pos += 1,
                Some(&b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(arr));
                }
                _ => return Err(parse_err("expected ',' or ']' in JSON array")),
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, IoError> {
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err(parse_err("expected '\"' in JSON string"));
        }
        self.pos += 1;
        let mut out = String::new();
        while let Some(&b) = self.bytes.get(self.pos) {
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let Some(&esc) = self.bytes.get(self.pos) else {
                        return Err(parse_err("unterminated escape in JSON string"));
                    };
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\x08'),
                        b'f' => out.push('\x0c'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hex = self
                                .bytes
                                .get(self.pos..self.pos + 4)
                                .ok_or_else(|| parse_err("short \\u escape"))?;
                            self.pos += 4;
                            let hex_str = std::str::from_utf8(hex)
                                .map_err(|_| parse_err("invalid \\u escape"))?;
                            let code = u32::from_str_radix(hex_str, 16)
                                .map_err(|_| parse_err("invalid hex in \\u escape"))?;
                            out.push(char::from_u32(code).unwrap_or('\u{FFFD}'));
                        }
                        _ => return Err(parse_err("invalid escape sequence in JSON string")),
                    }
                }
                _ if b < 0x80 => out.push(char::from(b)),
                _ => {
                    let start = self.pos - 1;
                    while let Some(&cont) = self.bytes.get(self.pos) {
                        if cont & 0xC0 == 0x80 {
                            self.pos += 1;
                        } else {
                            break;
                        }
                    }
                    let s = std::str::from_utf8(&self.bytes[start..self.pos])
                        .map_err(|_| parse_err("invalid UTF-8 in JSON string"))?;
                    out.push_str(s);
                }
            }
        }
        Err(parse_err("unterminated JSON string"))
    }

    fn parse_number(&mut self) -> Result<JsonValue, IoError> {
        let start = self.pos;
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b'-' | b'+' | b'0'..=b'9' | b'.' | b'e' | b'E') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| parse_err("invalid JSON number"))?;
        let n = s
            .parse::<f64>()
            .map_err(|_| parse_err(format!("invalid JSON number '{s}'")))?;
        Ok(JsonValue::Number(n))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image_codec::encode_png;

    #[test]
    fn parses_synthetic_glb_with_uvs_and_embedded_png() {
        let mut bin = Vec::new();
        // 3 triangle vertices (Vec3 f32)
        let pos: [f32; 9] = [0.0, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 20.0, 0.0];
        let pos_offset = bin.len();
        for f in pos {
            bin.extend_from_slice(&f.to_le_bytes());
        }
        let pos_len = bin.len() - pos_offset;

        // 3 UVs (Vec2 f32)
        let uvs: [f32; 6] = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        let uv_offset = bin.len();
        for f in uvs {
            bin.extend_from_slice(&f.to_le_bytes());
        }
        let uv_len = bin.len() - uv_offset;

        // 3 indices (u16)
        let idx_offset = bin.len();
        for i in [0u16, 1, 2] {
            bin.extend_from_slice(&i.to_le_bytes());
        }
        let idx_len = bin.len() - idx_offset;
        while bin.len() % 4 != 0 {
            bin.push(0);
        }

        // Embedded 2x2 PNG texture
        let tex = TextureImage::new(
            2,
            2,
            vec![
                255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
            ],
        )
        .expect("tex");
        let png = encode_png(&tex);
        let img_offset = bin.len();
        bin.extend_from_slice(&png);
        let img_len = bin.len() - img_offset;
        while bin.len() % 4 != 0 {
            bin.push(0);
        }

        let mut json = format!(
            r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":{}}}],"bufferViews":[{{"buffer":0,"byteOffset":{pos_offset},"byteLength":{pos_len}}},{{"buffer":0,"byteOffset":{uv_offset},"byteLength":{uv_len}}},{{"buffer":0,"byteOffset":{idx_offset},"byteLength":{idx_len}}},{{"buffer":0,"byteOffset":{img_offset},"byteLength":{img_len}}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}},{{"bufferView":1,"componentType":5126,"count":3,"type":"VEC2"}},{{"bufferView":2,"componentType":5123,"count":3,"type":"SCALAR"}}],"images":[{{"bufferView":3,"mimeType":"image/png"}}],"textures":[{{"source":0}}],"materials":[{{"name":"CraftMat","pbrMetallicRoughness":{{"baseColorFactor":[1.0,0.5,0.25,1.0],"baseColorTexture":{{"index":0}}}}}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"TEXCOORD_0":1}},"indices":2,"material":0}}]}}],"nodes":[{{"mesh":0}}],"scenes":[{{"nodes":[0]}}],"scene":0}}"#,
            bin.len()
        );
        while json.len() % 4 != 0 {
            json.push(' ');
        }

        let mut glb = Vec::new();
        let total = 12 + 8 + json.len() + 8 + bin.len();
        glb.extend_from_slice(&GLB_MAGIC.to_le_bytes());
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total as u32).to_le_bytes());
        glb.extend_from_slice(&(json.len() as u32).to_le_bytes());
        glb.extend_from_slice(&GLB_CHUNK_JSON.to_le_bytes());
        glb.extend_from_slice(json.as_bytes());
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&GLB_CHUNK_BIN.to_le_bytes());
        glb.extend_from_slice(&bin);

        let mesh = parse_gltf_bytes(&glb, None).expect("parse glb");
        assert_eq!(mesh.stats().face_count, 1);
        assert_eq!(mesh.materials().len(), 1);
        assert!(mesh.materials()[0].diffuse_texture.is_some());
        assert_eq!(mesh.materials()[0].name, "CraftMat");
    }
}
