//! Wavefront `.mtl` material library parser and writer.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use foldcraft_core::Material;

use crate::image_codec::{decode_image_file, encode_png};
use crate::IoError;

/// Loads and parses a Wavefront `.mtl` file from disk, resolving `map_Kd` textures relative to its directory.
pub fn load_mtl(path: &Path) -> Result<Vec<Material>, IoError> {
    let content = fs::read_to_string(path)?;
    Ok(parse_mtl(&content, path.parent()))
}

/// Parses Wavefront `.mtl` material text.
///
/// Supports `newmtl`, `Kd r g b`, and `map_Kd <path>`. If a referenced texture file cannot
/// be found or decoded, the material gracefully keeps its `Kd` diffuse color.
#[must_use]
pub fn parse_mtl(content: &str, base_dir: Option<&Path>) -> Vec<Material> {
    let mut materials: Vec<Material> = Vec::new();
    let mut current: Option<Material> = None;

    for raw_line in content.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(keyword) = parts.next() else {
            continue;
        };

        match keyword {
            "newmtl" => {
                if let Some(mat) = current.take() {
                    materials.push(mat);
                }
                let name = line
                    .strip_prefix("newmtl")
                    .unwrap_or("")
                    .trim()
                    .to_string();
                let name = if name.is_empty() {
                    format!("material_{}", materials.len())
                } else {
                    name
                };
                current = Some(Material::solid(name, [235, 232, 224]));
            }
            "Kd" => {
                if let Some(mat) = current.as_mut()
                    && let (Some(r), Some(g), Some(b)) = (
                        parts.next().and_then(|s| s.parse::<f64>().ok()),
                        parts.next().and_then(|s| s.parse::<f64>().ok()),
                        parts.next().and_then(|s| s.parse::<f64>().ok()),
                    )
                {
                    mat.diffuse_color = [
                        (r.clamp(0.0, 1.0) * 255.0).round() as u8,
                        (g.clamp(0.0, 1.0) * 255.0).round() as u8,
                        (b.clamp(0.0, 1.0) * 255.0).round() as u8,
                    ];
                }
            }
            "map_Kd" => {
                if let Some(mat) = current.as_mut()
                    && let Some(tex_rel) = extract_mtl_texture_path(line)
                {
                    mat.texture_path = Some(tex_rel.clone());
                    if let Some(dir) = base_dir {
                        let resolved = dir.join(&tex_rel);
                        if let Ok(img) = decode_image_file(&resolved) {
                            mat.diffuse_texture = Some(img);
                            // Standard OBJ convention: if Kd wasn't tinted, ensure textured white multiplier
                            if mat.diffuse_color == [235, 232, 224] {
                                mat.diffuse_color = [255, 255, 255];
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    if let Some(mat) = current {
        materials.push(mat);
    }

    materials
}

/// Extracts the texture filename from a `map_Kd` line, skipping optional Wavefront flags (`-s`, `-o`, etc.).
fn extract_mtl_texture_path(line: &str) -> Option<String> {
    let rest = line.strip_prefix("map_Kd")?.trim();
    if rest.is_empty() {
        return None;
    }
    let tokens: Vec<&str> = rest.split_whitespace().collect();
    let mut i = 0usize;
    while i < tokens.len() {
        match tokens[i] {
            "-o" | "-s" | "-t" => i += 4,
            "-mm" => i += 3,
            "-bm" | "-boost" | "-clamp" | "-blendu" | "-blendv" | "-texres" => i += 2,
            _ => {
                let joined = tokens[i..].join(" ").replace('\\', "/");
                return (!joined.is_empty()).then_some(joined);
            }
        }
    }
    None
}

/// Writes a Wavefront `.mtl` library and any embedded material textures (as `.png`) into `dir`.
pub fn write_mtl_and_textures(
    mtl_path: &Path,
    materials: &[Material],
) -> Result<(), IoError> {
    let dir = mtl_path.parent().unwrap_or_else(|| Path::new("."));
    let mut out = String::from("# FoldCraft Material Library\n");

    for (idx, mat) in materials.iter().enumerate() {
        let _ = writeln!(out, "newmtl {}", mat.name);
        let _ = writeln!(
            out,
            "Kd {:.4} {:.4} {:.4}",
            f64::from(mat.diffuse_color[0]) / 255.0,
            f64::from(mat.diffuse_color[1]) / 255.0,
            f64::from(mat.diffuse_color[2]) / 255.0
        );
        if let Some(tex) = mat.diffuse_texture.as_ref() {
            let safe_name: String = mat
                .name
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
                .collect();
            let tex_filename = format!("{safe_name}_{idx}.png");
            let png_bytes = encode_png(tex);
            fs::write(dir.join(&tex_filename), png_bytes)?;
            let _ = writeln!(out, "map_Kd {tex_filename}");
        }
        out.push('\n');
    }

    fs::write(mtl_path, out)?;
    Ok(())
}
