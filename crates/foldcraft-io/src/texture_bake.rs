//! Barycentric 2D triangle texture baker with outward cut-edge bleed (Beschnittzugabe)
//! for crisp textured SVG and multi-page PDF exports.

use foldcraft_core::{Material, TextureImage, UnfoldedIsland};
use foldcraft_math::Vec2;

/// Rasterized 2D texture patch for a single unfolded island in sheet millimeter space.
#[derive(Debug, Clone)]
pub struct BakedIslandImage {
    /// Top-left corner of the image in 2D sheet coordinates (mm, Y-down).
    pub origin_mm: Vec2,
    pub width_mm: f64,
    pub height_mm: f64,
    pub image: TextureImage,
}

impl BakedIslandImage {
    /// Flattens the RGBA image onto a solid RGB paper color (e.g. white `[255, 255, 255]`)
    /// for embedding as a PDF `/DeviceRGB` Image XObject.
    #[must_use]
    pub fn to_rgb_over(&self, bg: [u8; 3]) -> Vec<u8> {
        let mut rgb = Vec::with_capacity((self.image.width as usize) * (self.image.height as usize) * 3);
        for px in self.image.rgba.as_chunks::<4>().0 {
            let a = u16::from(px[3]);
            let inv = 255 - a;
            rgb.push(((u16::from(px[0]) * a + u16::from(bg[0]) * inv) / 255) as u8);
            rgb.push(((u16::from(px[1]) * a + u16::from(bg[1]) * inv) / 255) as u8);
            rgb.push(((u16::from(px[2]) * a + u16::from(bg[2]) * inv) / 255) as u8);
        }
        rgb
    }
}

/// Bakes all textured triangles of `island` into a millimeter-aligned RGBA image with optional
/// outward bleed (`bleed_mm`) beyond cut edges. Returns `None` if the island has no textures.
#[must_use]
pub fn bake_island_texture(
    island: &UnfoldedIsland,
    materials: &[Material],
    dpi: f64,
    bleed_mm: f64,
) -> Option<BakedIslandImage> {
    let has_any_texture = island.faces.iter().any(|face| {
        face.material_id
            .and_then(|mid| materials.get(mid))
            .is_some_and(|m| m.diffuse_texture.is_some())
            && face.uvs.is_some()
    });
    if !has_any_texture {
        return None;
    }

    let bbox = island.faces_sheet_bbox();
    if !bbox.is_valid() {
        return None;
    }

    let bleed = bleed_mm.clamp(0.0, 10.0);
    let pad = if bleed > 0.01 { bleed + 0.5 } else { 0.15 };
    let origin_mm = Vec2::new(bbox.min.x - pad, bbox.min.y - pad);
    let width_mm = (bbox.width() + 2.0 * pad).max(1.0);
    let height_mm = (bbox.height() + 2.0 * pad).max(1.0);

    let desired_px_per_mm = (dpi.clamp(36.0, 300.0)) / 25.4;
    let max_dim = 1600.0;
    let scale_cap = (max_dim / width_mm.max(height_mm)).min(desired_px_per_mm);
    let px_per_mm = scale_cap.max(0.5);

    let px_w = (width_mm * px_per_mm).ceil().clamp(4.0, max_dim) as u32;
    let px_h = (height_mm * px_per_mm).ceil().clamp(4.0, max_dim) as u32;
    let mm_per_px_x = width_mm / f64::from(px_w);
    let mm_per_px_y = height_mm / f64::from(px_h);

    let mut rgba = vec![0u8; (px_w as usize) * (px_h as usize) * 4];

    for face in &island.faces {
        let Some(mat) = face.material_id.and_then(|mid| materials.get(mid)) else {
            continue;
        };
        let p0 = island.to_sheet(face.vertices_2d[0]);
        let p1 = island.to_sheet(face.vertices_2d[1]);
        let p2 = island.to_sheet(face.vertices_2d[2]);

        rasterize_face(
            &mut rgba,
            px_w,
            px_h,
            origin_mm,
            mm_per_px_x,
            mm_per_px_y,
            [p0, p1, p2],
            face.uvs,
            mat,
        );
    }

    let bleed_iters = if bleed > 0.05 {
        (bleed * px_per_mm).ceil().clamp(1.0, 24.0) as usize
    } else {
        0
    };
    if bleed_iters > 0 {
        dilate_bleed(&mut rgba, px_w as usize, px_h as usize, bleed_iters);
    }

    let image = TextureImage::new(px_w, px_h, rgba)?;
    Some(BakedIslandImage {
        origin_mm,
        width_mm,
        height_mm,
        image,
    })
}

#[allow(clippy::too_many_arguments)]
fn rasterize_face(
    rgba: &mut [u8],
    px_w: u32,
    px_h: u32,
    origin_mm: Vec2,
    mm_per_px_x: f64,
    mm_per_px_y: f64,
    tri: [Vec2; 3],
    uvs: Option<[Vec2; 3]>,
    mat: &Material,
) {
    let [a, b, c] = tri;
    let denom = (b - a).perp_dot(c - a);
    if denom.abs() < 1e-12 {
        return;
    }
    let inv_denom = 1.0 / denom;

    let left_mm = a.x.min(b.x).min(c.x);
    let right_mm = a.x.max(b.x).max(c.x);
    let top_mm = a.y.min(b.y).min(c.y);
    let bottom_mm = a.y.max(b.y).max(c.y);

    let x0 = ((left_mm - origin_mm.x) / mm_per_px_x)
        .floor()
        .clamp(0.0, f64::from(px_w - 1)) as u32;
    let x1 = ((right_mm - origin_mm.x) / mm_per_px_x)
        .ceil()
        .clamp(0.0, f64::from(px_w - 1)) as u32;
    let y0 = ((top_mm - origin_mm.y) / mm_per_px_y)
        .floor()
        .clamp(0.0, f64::from(px_h - 1)) as u32;
    let y1 = ((bottom_mm - origin_mm.y) / mm_per_px_y)
        .ceil()
        .clamp(0.0, f64::from(px_h - 1)) as u32;

    // Tiny barycentric tolerance prevents seam cracks between adjacent triangles
    let eps = -1e-4;

    for py in y0..=y1 {
        let sy = origin_mm.y + (f64::from(py) + 0.5) * mm_per_px_y;
        for px in x0..=x1 {
            let sx = origin_mm.x + (f64::from(px) + 0.5) * mm_per_px_x;
            let p = Vec2::new(sx, sy);

            let w0 = (b - p).perp_dot(c - p) * inv_denom;
            let w1 = (c - p).perp_dot(a - p) * inv_denom;
            let w2 = 1.0 - w0 - w1;
            if w0 < eps || w1 < eps || w2 < eps {
                continue;
            }

            let uv = uvs.map(|[u0, u1, u2]| u0 * w0 + u1 * w1 + u2 * w2);
            let rgb = mat.sample_rgb(uv);
            let idx = ((py as usize) * (px_w as usize) + (px as usize)) * 4;
            rgba[idx] = rgb[0];
            rgba[idx + 1] = rgb[1];
            rgba[idx + 2] = rgb[2];
            rgba[idx + 3] = 255;
        }
    }
}

/// Expands opaque pixel colors outward into neighboring transparent pixels for `iterations` steps,
/// creating a smooth, artifact-free cut-edge bleed border.
fn dilate_bleed(rgba: &mut [u8], width: usize, height: usize, iterations: usize) {
    let mut next = rgba.to_vec();
    for _ in 0..iterations {
        next.copy_from_slice(rgba);
        let mut changed = false;
        for y in 0..height {
            let y_min = y.saturating_sub(1);
            let y_max = (y + 1).min(height - 1);
            for x in 0..width {
                let idx = (y * width + x) * 4;
                if rgba[idx + 3] == 255 {
                    continue;
                }
                let x_min = x.saturating_sub(1);
                let x_max = (x + 1).min(width - 1);
                let mut sum_r = 0u32;
                let mut sum_g = 0u32;
                let mut sum_b = 0u32;
                let mut count = 0u32;
                for ny in y_min..=y_max {
                    for nx in x_min..=x_max {
                        let n_idx = (ny * width + nx) * 4;
                        if rgba[n_idx + 3] == 255 {
                            sum_r += u32::from(rgba[n_idx]);
                            sum_g += u32::from(rgba[n_idx + 1]);
                            sum_b += u32::from(rgba[n_idx + 2]);
                            count += 1;
                        }
                    }
                }
                if let Some(avg_r) = sum_r.checked_div(count) {
                    next[idx] = avg_r as u8;
                    next[idx + 1] = sum_g.checked_div(count).unwrap_or(0) as u8;
                    next[idx + 2] = sum_b.checked_div(count).unwrap_or(0) as u8;
                    next[idx + 3] = 255;
                    changed = true;
                }
            }
        }
        rgba.copy_from_slice(&next);
        if !changed {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foldcraft_core::{UnfoldConfig, primitives, unfold_mesh};
    use std::collections::BTreeSet;

    #[test]
    fn bakes_textured_cube_island_with_non_empty_bleed() {
        let mesh = primitives::textured_cube(40.0).expect("textured cube");
        let pat = unfold_mesh(&mesh, &UnfoldConfig::default(), &BTreeSet::new());
        let baked = bake_island_texture(&pat.islands[0], mesh.materials(), 96.0, 1.5)
            .expect("should bake textured cube island");
        assert!(baked.image.width > 50 && baked.image.height > 50);
        let opaque_count = baked
            .image
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[3] == 255)
            .count();
        assert!(opaque_count > 1000);
    }
}
