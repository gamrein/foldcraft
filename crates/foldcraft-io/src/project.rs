//! Self-contained `.foldcraft` project file serializer & loader (pure Rust, zero external deps).
//!
//! Persists the complete `Document` state: 3D mesh, materials + embedded PNG textures, UVs,
//! unfolding & glue-flap configuration, manual Cut/Join seams, flap overrides, and 2D island transforms.
//!
//! Files are written as standard ZIP archives (DEFLATE, readable with Explorer/Finder/7-Zip/`unzip`);
//! legacy gzip-compressed and plain-text project files are still loaded transparently.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use foldcraft_core::{
    Document, FlapConfig, FlapPlacement, FlapSideRule, FlapStyle, Material, Mesh, SavedIslandData,
    UnfoldConfig, UnfoldStrategy, rebuild_pattern_from_saved_islands,
};
use foldcraft_math::{Transform2D, Vec2, Vec3};

use crate::deflate::{gzip_decompress, is_gzip, is_zip, unzip_first_file, zip_single_file};
use crate::image_codec::{base64_decode, base64_encode, decode_image_bytes, encode_png};
use crate::IoError;

const PROJECT_MAGIC: &str = "FOLDCRAFT_PROJECT 1";

/// Serializes a `Document` into a self-contained `.foldcraft` project text representation.
#[allow(clippy::too_many_lines)]
pub fn serialize_project(doc: &Document) -> String {
    let mut out = String::with_capacity(8192);
    let _ = writeln!(out, "{PROJECT_MAGIC}");
    let _ = writeln!(out, "NAME {}", doc.name.replace(['\r', '\n'], " "));

    let c = doc.config;
    let _ = writeln!(
        out,
        "CONFIG {:.9} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {} {} {:.3} {:.3} {:.3} {}",
        c.scale,
        c.flat_angle_threshold_deg,
        c.island_spacing_mm,
        c.page_width_mm,
        c.page_height_mm,
        c.page_margin_mm,
        c.texture_bleed_mm,
        c.strategy.as_str(),
        u8::from(c.auto_align_islands),
        c.strip_max_bend_deg,
        c.min_strip_width_mm,
        c.small_island_max_mm,
        c.small_island_max_cells
    );

    let f = c.flaps;
    let style_str = match f.style {
        FlapStyle::Trapezoid => "trapezoid",
        FlapStyle::Wide => "wide",
        FlapStyle::None => "none",
    };
    let _ = writeln!(
        out,
        "FLAPS {} {} {:.6} {:.6} {:.6} {} {} {}",
        u8::from(f.enabled),
        style_str,
        f.width_mm,
        f.angle_deg,
        f.min_edge_length_mm,
        u8::from(f.color_flaps),
        f.side_rule.as_str(),
        u8::from(f.dynamic_height)
    );

    for &eid in &doc.forced_cuts {
        let _ = writeln!(out, "FORCED_CUT {eid}");
    }
    for &eid in &doc.preferred_joins {
        let _ = writeln!(out, "PREFERRED_JOIN {eid}");
    }
    for (&eid, &placement) in &doc.flap_overrides {
        let p_str = match placement {
            FlapPlacement::Auto => "auto",
            FlapPlacement::SideA => "side_a",
            FlapPlacement::SideB => "side_b",
            FlapPlacement::None => "none",
        };
        let _ = writeln!(out, "FLAP_OVERRIDE {eid} {p_str}");
    }
    for (&cid, &mode) in &doc.component_modes {
        if mode != foldcraft_core::ComponentUnfoldMode::Solid3D {
            let _ = writeln!(out, "COMP_MODE {cid} {}", mode.as_str());
        }
    }
    for (&cid, &backing) in &doc.component_backings {
        if backing != foldcraft_core::ComponentBacking::Paper {
            let _ = writeln!(out, "COMP_BACKING {cid} {}", backing.as_str());
        }
    }
    if doc.config.cutout_clearance_mm > 1e-6 {
        let _ = writeln!(out, "CAD_CLEARANCE {:.6}", doc.config.cutout_clearance_mm);
    }
    let _ = writeln!(
        out,
        "CAD_PAPER {:.6} {} {} {} {}",
        doc.config.paper_thickness_mm,
        u8::from(doc.config.flaps.auto_contact_flaps),
        u8::from(doc.config.separate_backing_sheets),
        u8::from(doc.config.flaps.avoid_cardboard_flaps),
        u8::from(doc.config.group_identical_islands),
    );

    if let Some(pat) = doc.pattern.as_ref() {
        for &eid in &pat.joined_edges {
            let _ = writeln!(out, "JOINED_EDGE {eid}");
        }
        for island in &pat.islands {
            let t = island.transform;
            let _ = writeln!(
                out,
                "ISLAND {} {:.9} {:.9} {:.9}",
                island.id, t.translation.x, t.translation.y, t.rotation_rad
            );
            for face in &island.faces {
                let [p0, p1, p2] = face.vertices_2d;
                let _ = writeln!(
                    out,
                    "IFACE {} {:.9} {:.9} {:.9} {:.9} {:.9} {:.9}",
                    face.face_id, p0.x, p0.y, p1.x, p1.y, p2.x, p2.y
                );
            }
        }
    }

    if let Some(mesh) = doc.mesh.as_ref() {
        for mat in mesh.materials() {
            let safe_name = mat.name.replace(['\r', '\n', ' '], "_");
            let has_tex = u8::from(mat.diffuse_texture.is_some());
            let _ = writeln!(
                out,
                "MATERIAL {} {} {} {} {}",
                safe_name,
                mat.diffuse_color[0],
                mat.diffuse_color[1],
                mat.diffuse_color[2],
                has_tex
            );
            if let Some(tex) = mat.diffuse_texture.as_ref() {
                let png = encode_png(tex);
                let b64 = base64_encode(&png);
                let _ = writeln!(out, "TEXTURE_PNG {b64}");
            }
        }

        for v in mesh.vertices() {
            let _ = writeln!(out, "V {:.9} {:.9} {:.9}", v.x, v.y, v.z);
        }

        for (face_id, tri) in mesh.faces().iter().enumerate() {
            let mat_i: i64 = mesh
                .face_material_index(face_id)
                .and_then(|idx| i64::try_from(idx).ok())
                .unwrap_or(-1);
            if let Some(uvs) = mesh.face_uvs(face_id) {
                let _ = writeln!(
                    out,
                    "F {} {} {} {} 1 {:.7} {:.7} {:.7} {:.7} {:.7} {:.7}",
                    tri[0],
                    tri[1],
                    tri[2],
                    mat_i,
                    uvs[0].x,
                    uvs[0].y,
                    uvs[1].x,
                    uvs[1].y,
                    uvs[2].x,
                    uvs[2].y
                );
            } else {
                let _ = writeln!(out, "F {} {} {} {} 0", tri[0], tri[1], tri[2], mat_i);
            }
        }
        for &[fa, fb] in mesh.quad_pairs() {
            let _ = writeln!(out, "Q {fa} {fb}");
        }
        for comp in mesh.components() {
            let safe = comp.replace(['\r', '\n'], " ");
            let _ = writeln!(out, "COMPONENT {safe}");
        }
        for face_id in 0..mesh.faces().len() {
            if let Some(cid) = mesh.face_component_index(face_id) {
                let _ = writeln!(out, "FCOMP {face_id} {cid}");
            }
        }
    }

    out
}

/// Entry name used inside ZIP-compressed `.foldcraft` archives.
const PROJECT_ZIP_ENTRY: &str = "project.foldcraft";

/// Saves a `Document` directly to a ZIP-compressed `.foldcraft` file on disk.
pub fn save_project_file(path: &Path, doc: &Document) -> Result<(), IoError> {
    let text = serialize_project(doc);
    fs::write(path, zip_single_file(PROJECT_ZIP_ENTRY, text.as_bytes()))?;
    Ok(())
}

/// Saves a `Document` as an uncompressed plain-text `.foldcraft` file (for diffing/debugging).
pub fn save_project_file_uncompressed(path: &Path, doc: &Document) -> Result<(), IoError> {
    fs::write(path, serialize_project(doc))?;
    Ok(())
}

/// Loads a `.foldcraft` file (ZIP, gzip, or legacy plain text) into a fully unfolded `Document`.
pub fn load_project_file(path: &Path) -> Result<Document, IoError> {
    let bytes = fs::read(path)?;
    let bytes = if is_zip(&bytes) {
        unzip_first_file(&bytes)?
    } else if is_gzip(&bytes) {
        gzip_decompress(&bytes)?
    } else {
        bytes
    };
    let content = String::from_utf8(bytes)
        .map_err(|e| proj_err(1, format!("project file is not valid UTF-8: {e}")))?;
    parse_project(&content)
}

/// Parses `.foldcraft` project text into a fully reconstructed & unfolded `Document`.
#[allow(clippy::too_many_lines)]
pub fn parse_project(content: &str) -> Result<Document, IoError> {
    let mut lines = content.lines().enumerate();
    let Some((_, first)) = lines.next() else {
        return Err(proj_err(1, "empty project file"));
    };
    if first.trim() != PROJECT_MAGIC {
        return Err(proj_err(
            1,
            format!("unexpected header '{}' (expected '{PROJECT_MAGIC}')", first.trim()),
        ));
    }

    let mut name = "Project".to_string();
    let mut config = UnfoldConfig::default();
    let mut forced_cuts = BTreeSet::new();
    let mut preferred_joins = BTreeSet::new();
    let mut flap_overrides = BTreeMap::new();
    let mut component_modes = BTreeMap::new();
    let mut component_backings = BTreeMap::new();
    let mut island_transforms: BTreeMap<usize, Transform2D> = BTreeMap::new();
    let mut saved_joined_edges: BTreeSet<usize> = BTreeSet::new();
    let mut saved_islands: Vec<SavedIslandData> = Vec::new();

    let mut materials: Vec<Material> = Vec::new();
    let mut vertices: Vec<Vec3> = Vec::new();
    let mut faces: Vec<[usize; 3]> = Vec::new();
    let mut face_materials: Vec<Option<usize>> = Vec::new();
    let mut face_uvs: Vec<Option<[Vec2; 3]>> = Vec::new();
    let mut quad_pairs: Vec<[usize; 2]> = Vec::new();
    let mut components: Vec<String> = Vec::new();
    let mut face_components: Vec<Option<usize>> = Vec::new();

    for (idx, raw) in lines {
        let line_num = idx + 1;
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(tag) = parts.next() else {
            continue;
        };

        match tag {
            "NAME" => {
                name = line.strip_prefix("NAME").unwrap_or("").trim().to_string();
            }
            "CONFIG" => {
                config.scale = next_f64(&mut parts, line_num)?;
                config.flat_angle_threshold_deg = next_f64(&mut parts, line_num)?;
                config.island_spacing_mm = next_f64(&mut parts, line_num)?;
                config.page_width_mm = next_f64(&mut parts, line_num)?;
                config.page_height_mm = next_f64(&mut parts, line_num)?;
                config.page_margin_mm = next_f64(&mut parts, line_num)?;
                if let Some(bleed_tok) = parts.next() {
                    config.texture_bleed_mm = bleed_tok
                        .parse::<f64>()
                        .map_err(|_| proj_err(line_num, "invalid bleed_mm"))?;
                }
                if let Some(strat_tok) = parts.next()
                    && let Some(strategy) = UnfoldStrategy::from_str_opt(strat_tok)
                {
                    config.strategy = strategy;
                }
                if let Some(align_tok) = parts.next() {
                    config.auto_align_islands = align_tok != "0";
                }
                if let Some(bend_tok) = parts.next()
                    && let Ok(bend_deg) = bend_tok.parse::<f64>()
                {
                    config.strip_max_bend_deg = bend_deg.clamp(0.0, 180.0);
                }
                if let Some(min_w_tok) = parts.next()
                    && let Ok(min_w) = min_w_tok.parse::<f64>()
                {
                    config.min_strip_width_mm = min_w.clamp(0.0, 100.0);
                }
                if let Some(small_mm_tok) = parts.next()
                    && let Ok(small_mm) = small_mm_tok.parse::<f64>()
                {
                    config.small_island_max_mm = small_mm.clamp(0.0, 200.0);
                }
                if let Some(small_cells_tok) = parts.next()
                    && let Ok(small_cells) = small_cells_tok.parse::<usize>()
                {
                    config.small_island_max_cells = small_cells.min(128);
                }
            }
            "FLAPS" => {
                let enabled = next_usize(&mut parts, line_num)? != 0;
                let style = match parts.next() {
                    Some("trapezoid") => FlapStyle::Trapezoid,
                    Some("wide") => FlapStyle::Wide,
                    Some("none") => FlapStyle::None,
                    _ => return Err(proj_err(line_num, "invalid flap style")),
                };
                let width_mm = next_f64(&mut parts, line_num)?;
                let angle_deg = next_f64(&mut parts, line_num)?;
                let min_edge_length_mm = next_f64(&mut parts, line_num)?;
                let color_flaps = parts.next().is_some_and(|s| s == "1");
                let side_rule = parts
                    .next()
                    .and_then(FlapSideRule::from_str_opt)
                    .unwrap_or(FlapSideRule::Auto);
                let dynamic_height = parts.next() != Some("0");
                config.flaps = FlapConfig {
                    enabled,
                    style,
                    width_mm,
                    angle_deg,
                    min_edge_length_mm,
                    color_flaps,
                    side_rule,
                    dynamic_height,
                    auto_contact_flaps: config.flaps.auto_contact_flaps,
                    avoid_cardboard_flaps: config.flaps.avoid_cardboard_flaps,
                };
            }
            "FORCED_CUT" => {
                forced_cuts.insert(next_usize(&mut parts, line_num)?);
            }
            "PREFERRED_JOIN" => {
                preferred_joins.insert(next_usize(&mut parts, line_num)?);
            }
            "FLAP_OVERRIDE" => {
                let eid = next_usize(&mut parts, line_num)?;
                let placement = match parts.next() {
                    Some("auto") => FlapPlacement::Auto,
                    Some("side_a") => FlapPlacement::SideA,
                    Some("side_b") => FlapPlacement::SideB,
                    Some("none") => FlapPlacement::None,
                    _ => return Err(proj_err(line_num, "invalid flap override")),
                };
                flap_overrides.insert(eid, placement);
            }
            "ISLAND_TRANSFORM" => {
                let id = next_usize(&mut parts, line_num)?;
                let tx = next_f64(&mut parts, line_num)?;
                let ty = next_f64(&mut parts, line_num)?;
                let rot = next_f64(&mut parts, line_num)?;
                island_transforms.insert(
                    id,
                    Transform2D {
                        translation: Vec2::new(tx, ty),
                        rotation_rad: rot,
                    },
                );
            }
            "JOINED_EDGE" => {
                saved_joined_edges.insert(next_usize(&mut parts, line_num)?);
            }
            "ISLAND" => {
                let id = next_usize(&mut parts, line_num)?;
                let tx = next_f64(&mut parts, line_num)?;
                let ty = next_f64(&mut parts, line_num)?;
                let rot = next_f64(&mut parts, line_num)?;
                saved_islands.push((
                    id,
                    Transform2D {
                        translation: Vec2::new(tx, ty),
                        rotation_rad: rot,
                    },
                    Vec::new(),
                ));
            }
            "IFACE" => {
                let face_id = next_usize(&mut parts, line_num)?;
                let x0 = next_f64(&mut parts, line_num)?;
                let y0 = next_f64(&mut parts, line_num)?;
                let x1 = next_f64(&mut parts, line_num)?;
                let y1 = next_f64(&mut parts, line_num)?;
                let x2 = next_f64(&mut parts, line_num)?;
                let y2 = next_f64(&mut parts, line_num)?;
                if let Some((_, _, island_faces)) = saved_islands.last_mut() {
                    island_faces.push((
                        face_id,
                        [Vec2::new(x0, y0), Vec2::new(x1, y1), Vec2::new(x2, y2)],
                    ));
                }
            }
            "MATERIAL" => {
                let mat_name = parts
                    .next()
                    .ok_or_else(|| proj_err(line_num, "missing material name"))?;
                let r = next_usize(&mut parts, line_num)?.min(255) as u8;
                let g = next_usize(&mut parts, line_num)?.min(255) as u8;
                let b = next_usize(&mut parts, line_num)?.min(255) as u8;
                let _has_tex = next_usize(&mut parts, line_num)?;
                materials.push(Material::solid(mat_name, [r, g, b]));
            }
            "TEXTURE_PNG" => {
                let b64 = line.strip_prefix("TEXTURE_PNG").unwrap_or("").trim();
                let png_bytes = base64_decode(b64)?;
                let img = decode_image_bytes(&png_bytes)?;
                if let Some(last_mat) = materials.last_mut() {
                    last_mat.diffuse_texture = Some(img);
                }
            }
            "V" => {
                let x = next_f64(&mut parts, line_num)?;
                let y = next_f64(&mut parts, line_num)?;
                let z = next_f64(&mut parts, line_num)?;
                vertices.push(Vec3::new(x, y, z));
            }
            "F" => {
                let v0 = next_usize(&mut parts, line_num)?;
                let v1 = next_usize(&mut parts, line_num)?;
                let v2 = next_usize(&mut parts, line_num)?;
                let mat_raw: i64 = parts
                    .next()
                    .ok_or_else(|| proj_err(line_num, "missing face material"))?
                    .parse()
                    .map_err(|_| proj_err(line_num, "invalid face material"))?;
                let mat_id = (mat_raw >= 0).then_some(mat_raw as usize);
                let has_uv = next_usize(&mut parts, line_num)? != 0;
                let uvs = if has_uv {
                    let u0 = next_f64(&mut parts, line_num)?;
                    let v0_uv = next_f64(&mut parts, line_num)?;
                    let u1 = next_f64(&mut parts, line_num)?;
                    let v1_uv = next_f64(&mut parts, line_num)?;
                    let u2 = next_f64(&mut parts, line_num)?;
                    let v2_uv = next_f64(&mut parts, line_num)?;
                    Some([
                        Vec2::new(u0, v0_uv),
                        Vec2::new(u1, v1_uv),
                        Vec2::new(u2, v2_uv),
                    ])
                } else {
                    None
                };
                faces.push([v0, v1, v2]);
                face_materials.push(mat_id);
                face_uvs.push(uvs);
            }
            "Q" => {
                let fa = next_usize(&mut parts, line_num)?;
                let fb = next_usize(&mut parts, line_num)?;
                quad_pairs.push([fa, fb]);
            }
            "COMPONENT" => {
                let comp_name = line.strip_prefix("COMPONENT").unwrap_or("").trim();
                components.push(comp_name.to_string());
            }
            "FCOMP" => {
                let fid = next_usize(&mut parts, line_num)?;
                let cid = next_usize(&mut parts, line_num)?;
                if face_components.len() <= fid {
                    face_components.resize(fid + 1, None);
                }
                face_components[fid] = Some(cid);
            }
            "COMP_MODE" => {
                let cid = next_usize(&mut parts, line_num)?;
                if let Some(tok) = parts.next()
                    && let Some(mode) = foldcraft_core::ComponentUnfoldMode::from_str_opt(tok)
                    && mode != foldcraft_core::ComponentUnfoldMode::Solid3D
                {
                    component_modes.insert(cid, mode);
                }
            }
            "COMP_BACKING" => {
                let cid = next_usize(&mut parts, line_num)?;
                if let Some(tok) = parts.next()
                    && let Some(backing) = foldcraft_core::ComponentBacking::from_str_opt(tok)
                    && backing != foldcraft_core::ComponentBacking::Paper
                {
                    component_backings.insert(cid, backing);
                }
            }
            "CAD_CLEARANCE" => {
                let c = next_f64(&mut parts, line_num)?;
                config.cutout_clearance_mm = c.clamp(0.0, 5.0);
            }
            "CAD_PAPER" => {
                let t = next_f64(&mut parts, line_num)?;
                config.paper_thickness_mm = t.clamp(0.05, 2.0);
                if let Some(tok) = parts.next() {
                    config.flaps.auto_contact_flaps = tok != "0";
                }
                if let Some(tok) = parts.next() {
                    config.separate_backing_sheets = tok != "0";
                }
                if let Some(tok) = parts.next() {
                    config.flaps.avoid_cardboard_flaps = tok != "0";
                }
                if let Some(tok) = parts.next() {
                    config.group_identical_islands = tok != "0";
                }
            }
            _ => {}
        }
    }

    let mut doc = Document::new(name);
    doc.config = config;
    doc.forced_cuts = forced_cuts;
    doc.preferred_joins = preferred_joins;
    doc.flap_overrides = flap_overrides;
    doc.component_modes = component_modes;
    doc.component_backings = component_backings;

    if !vertices.is_empty() && !faces.is_empty() {
        let raw_vertex_count = vertices.len();
        let mesh = Mesh::from_indexed_full(
            vertices,
            faces,
            materials,
            &face_materials,
            &face_uvs,
            &quad_pairs,
            components,
            &face_components,
        )?;
        let expected_faces = mesh.faces().len();
        let saved_face_total: usize = saved_islands.iter().map(|(_, _, fs)| fs.len()).sum();

        if !saved_islands.is_empty() && saved_face_total == expected_faces {
            let effective_joined = if mesh.vertices().len() < raw_vertex_count {
                // Legacy project contained unwelded duplicate vertices (e.g., UV seams);
                // vertex welding changed edge IDs, so reconstruct joined edges from the
                // saved 2D island geometry while newly pairing all welded seam edges.
                doc.forced_cuts.clear();
                doc.preferred_joins.clear();
                doc.flap_overrides.clear();
                infer_joined_edges_from_saved_islands(&mesh, &saved_islands)
            } else {
                saved_joined_edges
            };
            let mut pattern = rebuild_pattern_from_saved_islands(
                &mesh,
                &doc.config,
                &doc.flap_overrides,
                effective_joined,
                saved_islands,
            );
            if !doc.component_backings.is_empty() {
                for isl in &mut pattern.islands {
                    if let Some(cid) = isl
                        .faces
                        .first()
                        .and_then(|f| mesh.face_component_index(f.face_id))
                        && let Some(&b) = doc.component_backings.get(&cid)
                    {
                        isl.backing = b;
                    }
                }
            }
            doc.mesh = Some(std::sync::Arc::new(mesh));
            doc.pattern = Some(pattern);
        } else {
            doc.mesh = Some(std::sync::Arc::new(mesh));
            doc.recompute_unfold()?;

            if let Some(pat) = doc.pattern.as_mut() {
                let mut restored = false;
                if !island_transforms.is_empty() {
                    for island in &mut pat.islands {
                        if let Some(&tr) = island_transforms.get(&island.id) {
                            island.transform = tr;
                            restored = true;
                        }
                    }
                } else if saved_islands.len() == pat.islands.len() {
                    let saved_tr: BTreeMap<usize, Transform2D> = saved_islands
                        .iter()
                        .map(|(id, tr, _)| (*id, *tr))
                        .collect();
                    for island in &mut pat.islands {
                        if let Some(&tr) = saved_tr.get(&island.id) {
                            island.transform = tr;
                            restored = true;
                        }
                    }
                }
                if restored {
                    pat.recompute_sheet_bbox();
                }
            }
        }
    }

    Ok(doc)
}

fn infer_joined_edges_from_saved_islands(
    mesh: &Mesh,
    saved_islands: &[foldcraft_core::SavedIslandData],
) -> BTreeSet<usize> {
    let mut joined = BTreeSet::new();
    for (_, _, raw_faces) in saved_islands {
        let mut face_2d: BTreeMap<usize, [Vec2; 3]> = BTreeMap::new();
        for &(face_id, verts) in raw_faces {
            face_2d.insert(face_id, verts);
        }
        for &(face_id, verts_a) in raw_faces {
            let Some(f_edges) = mesh.face_edges(face_id) else {
                continue;
            };
            for (slot, &edge_id) in f_edges.iter().enumerate() {
                if joined.contains(&edge_id) {
                    continue;
                }
                let mesh_edge = &mesh.edges()[edge_id];
                let Some(other_face) = mesh_edge.other_face(face_id) else {
                    continue;
                };
                let Some(&verts_b) = face_2d.get(&other_face) else {
                    continue;
                };
                let Some(other_edges) = mesh.face_edges(other_face) else {
                    continue;
                };
                let Some(other_slot) = other_edges.iter().position(|&eid| eid == edge_id) else {
                    continue;
                };
                let a0 = verts_a[slot];
                let a1 = verts_a[(slot + 1) % 3];
                let b0 = verts_b[other_slot];
                let b1 = verts_b[(other_slot + 1) % 3];
                let matches_rev =
                    (a0 - b1).length_sq() < 1e-4 && (a1 - b0).length_sq() < 1e-4;
                let matches_fwd =
                    (a0 - b0).length_sq() < 1e-4 && (a1 - b1).length_sq() < 1e-4;
                if matches_rev || matches_fwd {
                    joined.insert(edge_id);
                }
            }
        }
    }
    joined
}

fn proj_err(line: usize, msg: impl Into<String>) -> IoError {
    IoError::Parse {
        format: "FOLDCRAFT",
        line: Some(line),
        message: msg.into(),
    }
}

fn next_f64<'a>(parts: &mut impl Iterator<Item = &'a str>, line: usize) -> Result<f64, IoError> {
    parts
        .next()
        .ok_or_else(|| proj_err(line, "unexpected end of line"))?
        .parse::<f64>()
        .map_err(|_| proj_err(line, "invalid float"))
}

fn next_usize<'a>(parts: &mut impl Iterator<Item = &'a str>, line: usize) -> Result<usize, IoError> {
    parts
        .next()
        .ok_or_else(|| proj_err(line, "unexpected end of line"))?
        .parse::<usize>()
        .map_err(|_| proj_err(line, "invalid integer"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use foldcraft_core::{Command, CommandEngine, primitives};

    #[test]
    fn project_save_and_load_round_trips_textures_seams_and_transforms() {
        let mesh = primitives::textured_cube(45.0).expect("textured cube");
        let mut engine = CommandEngine::default();
        engine
            .execute(Command::LoadMesh {
                name: "Mein Würfel".to_string(),
                mesh,
            })
            .expect("load");
        engine.execute(Command::UnfoldAll).expect("unfold");

        let joined_edge = *engine
            .document()
            .pattern
            .as_ref()
            .expect("pat")
            .joined_edges
            .iter()
            .next()
            .expect("joined edge");
        engine
            .execute(Command::ToggleCutEdge(joined_edge))
            .expect("cut");
        engine
            .execute(Command::SetIslandTransform {
                island_id: 0,
                transform: Transform2D {
                    translation: Vec2::new(42.5, 55.25),
                    rotation_rad: 0.5,
                },
            })
            .expect("move island");

        let serialized = serialize_project(engine.document());
        let loaded = parse_project(&serialized).expect("parse project");

        assert_eq!(loaded.name, "Mein Würfel");
        assert!(loaded.forced_cuts.contains(&joined_edge));
        let loaded_mesh = loaded.mesh.as_ref().expect("mesh");
        assert!(loaded_mesh.has_textures());
        assert_eq!(
            loaded_mesh.materials()[0]
                .diffuse_texture
                .as_ref()
                .map(|t| (t.width, t.height)),
            Some((384, 256))
        );
        let tr = loaded.pattern.as_ref().expect("pat").islands[0].transform;
        assert!((tr.translation.x - 42.5).abs() < 1e-6);
        assert!((tr.rotation_rad - 0.5).abs() < 1e-6);
    }

    #[test]
    fn project_round_trip_preserves_exact_local_edits_and_flaps() {
        let mesh = primitives::icosahedron(35.0).expect("icosahedron");
        let mut engine = CommandEngine::default();
        engine
            .execute(Command::LoadMesh {
                name: "IcoEdit".to_string(),
                mesh,
            })
            .expect("load");
        let mut cfg = engine.document().config;
        cfg.strategy = UnfoldStrategy::Strips;
        cfg.strip_max_bend_deg = 22.0;
        cfg.min_strip_width_mm = 11.5;
        cfg.small_island_max_mm = 32.5;
        cfg.small_island_max_cells = 18;
        engine.execute(Command::UpdateConfig(cfg)).expect("config");

        // Perform multiple local Cut/Join edits + move/rotate islands + cycle a flap
        let first_joined = *engine
            .document()
            .pattern
            .as_ref()
            .expect("pat")
            .joined_edges
            .iter()
            .next()
            .expect("joined");
        engine
            .execute(Command::ToggleCutEdge(first_joined))
            .expect("local cut");

        let last_island_id = engine
            .document()
            .pattern
            .as_ref()
            .expect("pat")
            .islands
            .len()
            - 1;
        engine
            .execute(Command::SetIslandTransform {
                island_id: last_island_id,
                transform: Transform2D {
                    translation: Vec2::new(123.45, 67.89),
                    rotation_rad: 0.75,
                },
            })
            .expect("move last island");

        engine
            .execute(Command::CycleEdgeFlap(first_joined))
            .expect("cycle flap");

        let orig_pat = engine.document().pattern.as_ref().expect("orig pat").clone();
        let serialized = serialize_project(engine.document());
        let loaded = parse_project(&serialized).expect("parse");

        assert_eq!(loaded.config.strategy, UnfoldStrategy::Strips);
        assert!((loaded.config.strip_max_bend_deg - 22.0).abs() < 1e-3);
        assert!((loaded.config.min_strip_width_mm - 11.5).abs() < 1e-3);
        assert!((loaded.config.small_island_max_mm - 32.5).abs() < 1e-3);
        assert_eq!(loaded.config.small_island_max_cells, 18);

        let loaded_pat = loaded.pattern.as_ref().expect("loaded pat");
        assert_eq!(loaded_pat.islands.len(), orig_pat.islands.len());
        assert_eq!(loaded_pat.joined_edges, orig_pat.joined_edges);
        assert_eq!(loaded_pat.cut_edges, orig_pat.cut_edges);

        // Verify every single face lands at the exact same 2D sheet coordinates
        for (orig_i, load_i) in orig_pat.islands.iter().zip(&loaded_pat.islands) {
            assert_eq!(orig_i.id, load_i.id);
            assert_eq!(orig_i.faces.len(), load_i.faces.len());
            assert_eq!(orig_i.flaps.len(), load_i.flaps.len());
            for (of, lf) in orig_i.faces.iter().zip(&load_i.faces) {
                assert_eq!(of.face_id, lf.face_id);
                for k in 0..3 {
                    let op = orig_i.to_sheet(of.vertices_2d[k]);
                    let lp = load_i.to_sheet(lf.vertices_2d[k]);
                    assert!(
                        (op - lp).length() < 1e-5,
                        "face {} vertex {k} shifted: orig={op:?}, loaded={lp:?}",
                        of.face_id
                    );
                }
            }
        }
    }

    #[test]
    fn project_files_are_zip_compressed_and_legacy_formats_still_load() {
        let mesh = primitives::textured_cube(45.0).expect("textured cube");
        let mut engine = CommandEngine::default();
        engine
            .execute(Command::LoadMesh {
                name: "Komprimiert".to_string(),
                mesh,
            })
            .expect("load");
        engine.execute(Command::UnfoldAll).expect("unfold");
        let doc = engine.document();

        let dir = std::env::temp_dir().join(format!("foldcraft_zip_{}", std::process::id()));
        fs::create_dir_all(&dir).expect("tmp dir");
        let zip_path = dir.join("cube.foldcraft");
        let gz_path = dir.join("cube_legacy_gz.foldcraft");
        let txt_path = dir.join("cube_legacy.foldcraft");
        save_project_file(&zip_path, doc).expect("save zip");
        save_project_file_uncompressed(&txt_path, doc).expect("save txt");
        fs::write(&gz_path, crate::deflate::gzip_compress(serialize_project(doc).as_bytes()))
            .expect("save gz");

        let zip_bytes = fs::read(&zip_path).expect("read zip");
        let txt_bytes = fs::read(&txt_path).expect("read txt");
        assert_eq!(&zip_bytes[..4], b"PK\x03\x04");
        assert!(txt_bytes.starts_with(PROJECT_MAGIC.as_bytes()));
        // The embedded PNG texture is already DEFLATE-compressed inside the Base64 payload,
        // so ZIP mainly removes the Base64 expansion and compresses the mesh/pattern text.
        assert!(
            zip_bytes.len() < txt_bytes.len(),
            "{} vs {}",
            zip_bytes.len(),
            txt_bytes.len()
        );

        for path in [&zip_path, &gz_path, &txt_path] {
            let loaded = load_project_file(path).expect("load project");
            assert_eq!(loaded.name, "Komprimiert");
            assert_eq!(serialize_project(&loaded), serialize_project(doc));
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
