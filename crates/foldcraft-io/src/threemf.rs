//! Pure-Rust 3MF (`.3mf`, 3D Manufacturing Format) CAD assembly importer.
//!
//! Supports zero-dependency ZIP extraction (via [`crate::deflate::unzip_all_entries`]),
//! explicit unit conversion to 1:1 millimeters (`millimeter`, `micron`, `centimeter`,
//! `meter`, `inch`, `foot`), `<basematerials>` and `<colorgroup>` colors, multi-object
//! `<components>` assemblies with 3MF 4x3 affine transforms, production-extension sub-model
//! `path` references, and named component preservation in [`foldcraft_core::Mesh`].

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use foldcraft_core::{Material, Mesh};
use foldcraft_math::Vec3;

use crate::IoError;
use crate::deflate::unzip_all_entries;

/// Loads a `.3mf` CAD file from disk into a millimeter-accurate FoldCraft `Mesh`.
pub fn load_3mf(path: &Path) -> Result<Mesh, IoError> {
    let bytes = fs::read(path)?;
    parse_3mf_bytes(&bytes)
}

/// Parses `.3mf` archive bytes into a millimeter-accurate FoldCraft `Mesh`.
pub fn parse_3mf_bytes(bytes: &[u8]) -> Result<Mesh, IoError> {
    let entries = unzip_all_entries(bytes)?;
    let mut entry_map: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    for (name, data) in entries {
        entry_map.insert(normalize_zip_path(&name), data);
    }

    let root_model_path = find_root_model_path(&entry_map)
        .ok_or_else(|| threemf_err("3MF archive contains no .model entry"))?;

    let mut parsed_models: BTreeMap<String, ParsedModel> = BTreeMap::new();
    let mut materials: Vec<Material> = Vec::new();
    let mut mat_lookup: BTreeMap<(String, usize, usize), usize> = BTreeMap::new();

    for (path, data) in &entry_map {
        if Path::new(path)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("model"))
        {
            let xml = std::str::from_utf8(data)
                .map_err(|e| threemf_err(format!("invalid UTF-8 in '{path}': {e}")))?;
            let model = parse_model_xml(xml, path, &mut materials, &mut mat_lookup)?;
            parsed_models.insert(path.clone(), model);
        }
    }

    let root_model = parsed_models
        .get(&root_model_path)
        .ok_or_else(|| threemf_err("root .model failed to parse"))?;
    let unit_scale = root_model.unit_scale_mm;

    let mut all_verts: Vec<Vec3> = Vec::new();
    let mut all_faces: Vec<[usize; 3]> = Vec::new();
    let mut all_face_mats: Vec<Option<usize>> = Vec::new();
    let mut all_face_comps: Vec<Option<usize>> = Vec::new();
    let mut components: Vec<String> = Vec::new();
    let mut comp_counts: BTreeMap<String, usize> = BTreeMap::new();

    let mut ctx = EmitCtx {
        models: &parsed_models,
        mat_lookup: &mat_lookup,
        unit_scale,
        all_verts: &mut all_verts,
        all_faces: &mut all_faces,
        all_face_mats: &mut all_face_mats,
        all_face_comps: &mut all_face_comps,
        components: &mut components,
        comp_counts: &mut comp_counts,
    };

    if root_model.build_items.is_empty() {
        for (&obj_id, obj) in &root_model.objects {
            if !obj.triangles.is_empty() {
                emit_object(
                    &mut ctx,
                    &root_model_path,
                    obj_id,
                    Affine3::IDENTITY,
                    None,
                    0,
                );
            }
        }
    } else {
        for item in &root_model.build_items {
            let target_model = item
                .path
                .as_deref()
                .map_or_else(|| root_model_path.clone(), normalize_zip_path);
            emit_object(
                &mut ctx,
                &target_model,
                item.object_id,
                item.transform,
                None,
                0,
            );
        }
    }

    if all_faces.is_empty() {
        return Err(threemf_err("3MF file contains no valid triangle geometry"));
    }

    Mesh::from_indexed_full(
        all_verts,
        all_faces,
        materials,
        &all_face_mats,
        &[],
        &[],
        components,
        &all_face_comps,
    )
    .map_err(|e| threemf_err(e.to_string()))
}

fn threemf_err(message: impl Into<String>) -> IoError {
    IoError::Parse {
        format: "3MF",
        line: None,
        message: message.into(),
    }
}

fn normalize_zip_path(raw: &str) -> String {
    raw.replace('\\', "/")
        .trim_start_matches('/')
        .to_ascii_lowercase()
}

fn find_root_model_path(entries: &BTreeMap<String, Vec<u8>>) -> Option<String> {
    if let Some(rels_bytes) = entries.get("_rels/.rels")
        && let Ok(rels_xml) = std::str::from_utf8(rels_bytes)
    {
        for tag in scan_xml_tags(rels_xml) {
            if local_name(&tag.name).eq_ignore_ascii_case("Relationship") {
                let rel_type = tag.attr("Type").unwrap_or_default();
                if rel_type.to_ascii_lowercase().contains("3dmodel")
                    && let Some(target) = tag.attr("Target")
                {
                    let norm = normalize_zip_path(&target);
                    if entries.contains_key(&norm) {
                        return Some(norm);
                    }
                }
            }
        }
    }
    if entries.contains_key("3d/3dmodel.model") {
        return Some("3d/3dmodel.model".to_string());
    }
    entries
        .keys()
        .find(|k| {
            Path::new(k)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("model"))
        })
        .cloned()
}

/// 3MF 4x3 row-vector affine matrix:
/// `[x' y' z'] = [x y z 1] * [[m00 m01 m02], [m10 m11 m12], [m20 m21 m22], [m30 m31 m32]]`
#[derive(Debug, Clone, Copy)]
struct Affine3 {
    m: [f64; 12],
}

impl Affine3 {
    const IDENTITY: Self = Self {
        m: [
            1.0, 0.0, 0.0, // row 0
            0.0, 1.0, 0.0, // row 1
            0.0, 0.0, 1.0, // row 2
            0.0, 0.0, 0.0, // translation row 3
        ],
    };

    fn parse(s: &str) -> Option<Self> {
        let vals: Vec<f64> = s
            .split_whitespace()
            .filter_map(|t| t.parse::<f64>().ok())
            .collect();
        if vals.len() != 12 || !vals.iter().all(|v| v.is_finite()) {
            return None;
        }
        let mut m = [0.0; 12];
        m.copy_from_slice(&vals);
        Some(Self { m })
    }

    fn transform_point(self, p: Vec3) -> Vec3 {
        let m = self.m;
        Vec3::new(
            p.x * m[0] + p.y * m[3] + p.z * m[6] + m[9],
            p.x * m[1] + p.y * m[4] + p.z * m[7] + m[10],
            p.x * m[2] + p.y * m[5] + p.z * m[8] + m[11],
        )
    }

    /// Composes `child` followed by `parent` (applies `child` first, then `parent`).
    fn mul_parent_after_child(parent: Self, child: Self) -> Self {
        let a = child.m;
        let b = parent.m;
        let mut out = [0.0; 12];
        for row in 0..3 {
            let r = row * 3;
            for col in 0..3 {
                out[r + col] =
                    a[r] * b[col] + a[r + 1] * b[3 + col] + a[r + 2] * b[6 + col];
            }
        }
        for col in 0..3 {
            out[9 + col] =
                a[9] * b[col] + a[10] * b[3 + col] + a[11] * b[6 + col] + b[9 + col];
        }
        Self { m: out }
    }

    fn determinant(self) -> f64 {
        let m = self.m;
        m[0] * (m[4] * m[8] - m[5] * m[7])
            - m[1] * (m[3] * m[8] - m[5] * m[6])
            + m[2] * (m[3] * m[7] - m[4] * m[6])
    }
}

#[derive(Debug)]
struct ThreeMfTri {
    v: [usize; 3],
    pid: Option<usize>,
    p1: Option<usize>,
}

#[derive(Debug)]
struct ThreeMfComponentRef {
    object_id: usize,
    path: Option<String>,
    transform: Affine3,
}

#[derive(Debug, Default)]
struct ThreeMfObject {
    name: Option<String>,
    default_pid: Option<usize>,
    default_pindex: Option<usize>,
    vertices: Vec<Vec3>,
    triangles: Vec<ThreeMfTri>,
    components: Vec<ThreeMfComponentRef>,
}

#[derive(Debug)]
struct BuildItem {
    object_id: usize,
    path: Option<String>,
    transform: Affine3,
}

#[derive(Debug)]
struct ParsedModel {
    unit_scale_mm: f64,
    objects: BTreeMap<usize, ThreeMfObject>,
    build_items: Vec<BuildItem>,
}

struct EmitCtx<'a> {
    models: &'a BTreeMap<String, ParsedModel>,
    mat_lookup: &'a BTreeMap<(String, usize, usize), usize>,
    unit_scale: f64,
    all_verts: &'a mut Vec<Vec3>,
    all_faces: &'a mut Vec<[usize; 3]>,
    all_face_mats: &'a mut Vec<Option<usize>>,
    all_face_comps: &'a mut Vec<Option<usize>>,
    components: &'a mut Vec<String>,
    comp_counts: &'a mut BTreeMap<String, usize>,
}

fn alloc_component_id(ctx: &mut EmitCtx<'_>, base_name: &str) -> usize {
    let trimmed = base_name.trim();
    let label = if trimmed.is_empty() {
        "Komponente"
    } else {
        trimmed
    };
    let count = ctx.comp_counts.entry(label.to_string()).or_insert(0);
    *count += 1;
    let unique = if *count == 1 {
        label.to_string()
    } else {
        format!("{label} #{count}")
    };
    let id = ctx.components.len();
    ctx.components.push(unique);
    id
}

fn emit_object(
    ctx: &mut EmitCtx<'_>,
    model_path: &str,
    obj_id: usize,
    world: Affine3,
    inherited_name: Option<&str>,
    depth: usize,
) {
    if depth > 32 {
        return;
    }
    let Some(model) = ctx.models.get(model_path) else {
        return;
    };
    let Some(obj) = model.objects.get(&obj_id) else {
        return;
    };
    let own_name = obj
        .name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let eff_name = own_name.or(inherited_name);

    if !obj.triangles.is_empty() {
        let comp_name = eff_name.map_or_else(|| format!("Object_{obj_id}"), str::to_string);
        let comp_id = alloc_component_id(ctx, &comp_name);
        let scale = ctx.unit_scale;
        let flip_winding = world.determinant() < 0.0;

        let base_v = ctx.all_verts.len();
        for &v in &obj.vertices {
            let p = world.transform_point(v) * scale;
            ctx.all_verts.push(p);
        }
        let v_count = obj.vertices.len();

        for tri in &obj.triangles {
            if tri.v[0] >= v_count || tri.v[1] >= v_count || tri.v[2] >= v_count {
                continue;
            }
            let face = if flip_winding {
                [base_v + tri.v[0], base_v + tri.v[2], base_v + tri.v[1]]
            } else {
                [base_v + tri.v[0], base_v + tri.v[1], base_v + tri.v[2]]
            };
            let pid = tri.pid.or(obj.default_pid);
            let pindex = tri.p1.or(obj.default_pindex).unwrap_or(0);
            let mat_id = pid.and_then(|p| {
                ctx.mat_lookup
                    .get(&(model_path.to_string(), p, pindex))
                    .copied()
            });
            ctx.all_faces.push(face);
            ctx.all_face_mats.push(mat_id);
            ctx.all_face_comps.push(Some(comp_id));
        }
    }

    for comp_ref in &obj.components {
        let child_world = Affine3::mul_parent_after_child(world, comp_ref.transform);
        let child_model = comp_ref
            .path
            .as_deref()
            .map_or_else(|| model_path.to_string(), normalize_zip_path);
        emit_object(
            ctx,
            &child_model,
            comp_ref.object_id,
            child_world,
            eff_name,
            depth + 1,
        );
    }
}

#[allow(clippy::too_many_lines)]
fn parse_model_xml(
    xml: &str,
    model_path: &str,
    materials: &mut Vec<Material>,
    mat_lookup: &mut BTreeMap<(String, usize, usize), usize>,
) -> Result<ParsedModel, IoError> {
    let mut unit_scale_mm = 1.0_f64;
    let mut objects: BTreeMap<usize, ThreeMfObject> = BTreeMap::new();
    let mut build_items: Vec<BuildItem> = Vec::new();

    let mut active_basemat_id: Option<(usize, usize)> = None;
    let mut active_colorgroup_id: Option<(usize, usize)> = None;
    let mut active_object_id: Option<usize> = None;

    for tag in scan_xml_tags(xml) {
        let lname = local_name(&tag.name).to_ascii_lowercase();
        if tag.is_closing {
            match lname.as_str() {
                "basematerials" => active_basemat_id = None,
                "colorgroup" => active_colorgroup_id = None,
                "object" => active_object_id = None,
                _ => {}
            }
            continue;
        }

        match lname.as_str() {
            "model" => {
                if let Some(unit) = tag.attr("unit") {
                    unit_scale_mm = unit_to_mm_scale(&unit);
                }
            }
            "basematerials" => {
                if let Some(id) = tag.attr_usize("id") {
                    active_basemat_id = Some((id, 0));
                }
            }
            "base" => {
                if let Some((gid, next_idx)) = active_basemat_id.as_mut() {
                    let name = tag
                        .attr("name")
                        .unwrap_or_else(|| format!("Mat_{gid}_{next_idx}"));
                    let rgb = tag
                        .attr("displaycolor")
                        .and_then(|c| parse_hex_rgb(&c))
                        .unwrap_or([210, 215, 220]);
                    let mid = materials.len();
                    materials.push(Material {
                        name,
                        diffuse_color: rgb,
                        texture_path: None,
                        diffuse_texture: None,
                    });
                    mat_lookup.insert((model_path.to_string(), *gid, *next_idx), mid);
                    *next_idx += 1;
                }
            }
            "colorgroup" => {
                if let Some(id) = tag.attr_usize("id") {
                    active_colorgroup_id = Some((id, 0));
                }
            }
            "color" => {
                if let Some((gid, next_idx)) = active_colorgroup_id.as_mut() {
                    let rgb = tag
                        .attr("color")
                        .and_then(|c| parse_hex_rgb(&c))
                        .unwrap_or([210, 215, 220]);
                    let mid = materials.len();
                    materials.push(Material {
                        name: format!("Color_{gid}_{next_idx}"),
                        diffuse_color: rgb,
                        texture_path: None,
                        diffuse_texture: None,
                    });
                    mat_lookup.insert((model_path.to_string(), *gid, *next_idx), mid);
                    *next_idx += 1;
                }
            }
            "object" => {
                if let Some(id) = tag.attr_usize("id") {
                    let obj = ThreeMfObject {
                        name: tag.attr("name"),
                        default_pid: tag.attr_usize("pid"),
                        default_pindex: tag.attr_usize("pindex"),
                        ..ThreeMfObject::default()
                    };
                    objects.insert(id, obj);
                    if !tag.is_self_closing {
                        active_object_id = Some(id);
                    }
                }
            }
            "vertex" => {
                if let Some(oid) = active_object_id
                    && let (Some(x), Some(y), Some(z)) =
                        (tag.attr_f64("x"), tag.attr_f64("y"), tag.attr_f64("z"))
                    && let Some(obj) = objects.get_mut(&oid)
                {
                    obj.vertices.push(Vec3::new(x, y, z));
                }
            }
            "triangle" => {
                if let Some(oid) = active_object_id
                    && let (Some(v1), Some(v2), Some(v3)) = (
                        tag.attr_usize("v1"),
                        tag.attr_usize("v2"),
                        tag.attr_usize("v3"),
                    )
                    && let Some(obj) = objects.get_mut(&oid)
                {
                    obj.triangles.push(ThreeMfTri {
                        v: [v1, v2, v3],
                        pid: tag.attr_usize("pid"),
                        p1: tag.attr_usize("p1"),
                    });
                }
            }
            "component" => {
                if let Some(oid) = active_object_id
                    && let Some(target_id) = tag.attr_usize("objectid")
                    && let Some(obj) = objects.get_mut(&oid)
                {
                    let transform = tag
                        .attr("transform")
                        .and_then(|s| Affine3::parse(&s))
                        .unwrap_or(Affine3::IDENTITY);
                    obj.components.push(ThreeMfComponentRef {
                        object_id: target_id,
                        path: tag.attr("path"),
                        transform,
                    });
                }
            }
            "item" => {
                if let Some(oid) = tag.attr_usize("objectid") {
                    let transform = tag
                        .attr("transform")
                        .and_then(|s| Affine3::parse(&s))
                        .unwrap_or(Affine3::IDENTITY);
                    build_items.push(BuildItem {
                        object_id: oid,
                        path: tag.attr("path"),
                        transform,
                    });
                }
            }
            _ => {}
        }
    }

    if objects.is_empty() && build_items.is_empty() {
        return Err(threemf_err(format!("no objects found in '{model_path}'")));
    }

    Ok(ParsedModel {
        unit_scale_mm,
        objects,
        build_items,
    })
}

fn unit_to_mm_scale(unit: &str) -> f64 {
    match unit.trim().to_ascii_lowercase().as_str() {
        "micron" => 0.001,
        "centimeter" => 10.0,
        "meter" => 1000.0,
        "inch" => 25.4,
        "foot" => 304.8,
        _ => 1.0, // millimeter (3MF Core Spec default)
    }
}

fn parse_hex_rgb(raw: &str) -> Option<[u8; 3]> {
    let hex = raw.trim().trim_start_matches('#');
    if hex.len() < 6 {
        return None;
    }
    let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
    let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
    let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
    Some([r, g, b])
}

fn local_name(name: &str) -> &str {
    name.rsplit(':').next().unwrap_or(name)
}

// ---------------------------------------------------------------------------
// Minimal zero-dependency XML tag scanner for 3MF documents
// ---------------------------------------------------------------------------

struct XmlTag {
    name: String,
    attrs: Vec<(String, String)>,
    is_closing: bool,
    is_self_closing: bool,
}

impl XmlTag {
    fn attr(&self, key: &str) -> Option<String> {
        self.attrs
            .iter()
            .find(|(k, _)| local_name(k).eq_ignore_ascii_case(key))
            .map(|(_, v)| v.clone())
    }

    fn attr_usize(&self, key: &str) -> Option<usize> {
        self.attr(key)?.trim().parse::<usize>().ok()
    }

    fn attr_f64(&self, key: &str) -> Option<f64> {
        let v = self.attr(key)?.trim().parse::<f64>().ok()?;
        v.is_finite().then_some(v)
    }
}

#[allow(clippy::too_many_lines)]
fn scan_xml_tags(xml: &str) -> Vec<XmlTag> {
    let bytes = xml.as_bytes();
    let len = bytes.len();
    let mut pos = 0usize;
    let mut tags = Vec::new();

    while pos < len {
        let Some(lt_rel) = xml[pos..].find('<') else {
            break;
        };
        pos += lt_rel + 1;
        if pos >= len {
            break;
        }
        // Skip XML comments <!-- ... --> and processing instructions <? ... ?> / <! ... >
        if xml[pos..].starts_with("!--") {
            if let Some(end) = xml[pos + 3..].find("-->") {
                pos += 3 + end + 3;
                continue;
            }
            break;
        }
        if bytes[pos] == b'?' || bytes[pos] == b'!' {
            if let Some(gt) = xml[pos..].find('>') {
                pos += gt + 1;
                continue;
            }
            break;
        }

        let is_closing = bytes[pos] == b'/';
        if is_closing {
            pos += 1;
        }

        // Parse tag name
        while pos < len && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        let name_start = pos;
        while pos < len
            && !bytes[pos].is_ascii_whitespace()
            && bytes[pos] != b'>'
            && bytes[pos] != b'/'
        {
            pos += 1;
        }
        let name = xml[name_start..pos].to_string();
        let mut attrs = Vec::new();
        let mut is_self_closing = false;

        while pos < len {
            while pos < len && bytes[pos].is_ascii_whitespace() {
                pos += 1;
            }
            if pos >= len {
                break;
            }
            if bytes[pos] == b'>' {
                pos += 1;
                break;
            }
            if bytes[pos] == b'/' {
                is_self_closing = true;
                pos += 1;
                if pos < len && bytes[pos] == b'>' {
                    pos += 1;
                }
                break;
            }

            let k_start = pos;
            while pos < len
                && bytes[pos] != b'='
                && !bytes[pos].is_ascii_whitespace()
                && bytes[pos] != b'>'
                && bytes[pos] != b'/'
            {
                pos += 1;
            }
            let key = xml[k_start..pos].to_string();
            while pos < len && bytes[pos].is_ascii_whitespace() {
                pos += 1;
            }
            if pos < len && bytes[pos] == b'=' {
                pos += 1;
                while pos < len && bytes[pos].is_ascii_whitespace() {
                    pos += 1;
                }
                if pos < len && (bytes[pos] == b'"' || bytes[pos] == b'\'') {
                    let quote = bytes[pos];
                    pos += 1;
                    let v_start = pos;
                    while pos < len && bytes[pos] != quote {
                        pos += 1;
                    }
                    let raw_val = &xml[v_start..pos];
                    if pos < len {
                        pos += 1;
                    }
                    attrs.push((key, decode_xml_entities(raw_val)));
                }
            }
        }

        if !name.is_empty() {
            tags.push(XmlTag {
                name,
                attrs,
                is_closing,
                is_self_closing,
            });
        }
    }

    tags
}

fn decode_xml_entities(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    s.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deflate::zip_single_file;

    #[test]
    fn parses_3mf_units_components_transforms_and_materials() {
        let model_xml = r##"<?xml version="1.0" encoding="UTF-8"?>
<model unit="inch" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <resources>
    <basematerials id="1">
      <base name="Steel" displaycolor="#3366CC" />
    </basematerials>
    <object id="2" name="CamDisc" type="model">
      <mesh>
        <vertices>
          <vertex x="0" y="0" z="0" />
          <vertex x="1" y="0" z="0" />
          <vertex x="0" y="1" z="0" />
          <vertex x="0" y="0" z="1" />
        </vertices>
        <triangles>
          <triangle v1="0" v2="2" v3="1" pid="1" p1="0" />
          <triangle v1="0" v2="1" v3="3" pid="1" p1="0" />
          <triangle v1="1" v2="2" v3="3" pid="1" p1="0" />
          <triangle v1="2" v2="0" v3="3" pid="1" p1="0" />
        </triangles>
      </mesh>
    </object>
    <object id="3" name="Assembly" type="model">
      <components>
        <component objectid="2" transform="1 0 0 0 1 0 0 0 1 0 0 0" />
        <component objectid="2" transform="1 0 0 0 1 0 0 0 1 2 0 0" />
      </components>
    </object>
  </resources>
  <build>
    <item objectid="3" />
  </build>
</model>"##;

        let zip_bytes = zip_single_file("3D/3dmodel.model", model_xml.as_bytes());
        let mesh = parse_3mf_bytes(&zip_bytes).expect("parse 3mf");

        assert_eq!(mesh.faces().len(), 8);
        assert_eq!(mesh.components(), &["CamDisc", "CamDisc #2"]);
        assert_eq!(mesh.materials().len(), 1);
        assert_eq!(mesh.materials()[0].name, "Steel");
        assert_eq!(mesh.materials()[0].diffuse_color, [0x33, 0x66, 0xCC]);

        // 1 inch = 25.4 mm; second instance translated by +2 inches => total X span = 3 * 25.4 = 76.2 mm.
        let size = mesh.bbox().size();
        assert!((size.x - 76.2).abs() < 1e-4, "size.x={}", size.x);
        assert!((size.y - 25.4).abs() < 1e-4, "size.y={}", size.y);
        assert!((size.z - 25.4).abs() < 1e-4, "size.z={}", size.z);
    }
}
