//! Pure-data material and RGBA8 texture image model for 3D models and 2D pattern rendering.

use foldcraft_math::Vec2;

/// Uncompressed 8-bit RGBA image stored top-to-bottom, row-major (`4 * width * height` bytes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextureImage {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl TextureImage {
    /// Creates a validated `TextureImage`, returning `None` if dimensions are zero or byte length mismatches.
    #[must_use]
    pub fn new(width: u32, height: u32, rgba: Vec<u8>) -> Option<Self> {
        let expected = (width as usize).checked_mul(height as usize)?.checked_mul(4)?;
        if width == 0 || height == 0 || rgba.len() != expected {
            return None;
        }
        Some(Self {
            width,
            height,
            rgba,
        })
    }

    /// Reads the pixel at integer `(x, y)` clamped to image bounds.
    #[must_use]
    pub fn get_pixel(&self, x: u32, y: u32) -> [u8; 4] {
        let cx = x.min(self.width.saturating_sub(1)) as usize;
        let cy = y.min(self.height.saturating_sub(1)) as usize;
        let idx = (cy * self.width as usize + cx) * 4;
        [
            self.rgba[idx],
            self.rgba[idx + 1],
            self.rgba[idx + 2],
            self.rgba[idx + 3],
        ]
    }

    /// Bilinearly samples the texture at Wavefront OBJ UV coordinates (`u` right, `v` up, repeating).
    #[must_use]
    pub fn sample_uv(&self, uv: Vec2) -> [u8; 4] {
        let u = uv.x.rem_euclid(1.0);
        // Wavefront OBJ has V=0 at bottom, whereas image rows start at top (y=0).
        let v = 1.0 - uv.y.rem_euclid(1.0);

        let fx = (u * f64::from(self.width) - 0.5).clamp(0.0, f64::from(self.width - 1));
        let fy = (v * f64::from(self.height) - 0.5).clamp(0.0, f64::from(self.height - 1));

        let x0 = fx.floor() as u32;
        let y0 = fy.floor() as u32;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);

        let tx = fx - f64::from(x0);
        let ty = fy - f64::from(y0);

        let p00 = self.get_pixel(x0, y0);
        let p10 = self.get_pixel(x1, y0);
        let p01 = self.get_pixel(x0, y1);
        let p11 = self.get_pixel(x1, y1);

        let mut out = [0u8; 4];
        for c in 0..4 {
            let top = f64::from(p00[c]) * (1.0 - tx) + f64::from(p10[c]) * tx;
            let bot = f64::from(p01[c]) * (1.0 - tx) + f64::from(p11[c]) * tx;
            out[c] = (top * (1.0 - ty) + bot * ty).round().clamp(0.0, 255.0) as u8;
        }
        out
    }

    /// Computes the average RGB color across the entire image.
    #[must_use]
    pub fn average_rgb(&self) -> [u8; 3] {
        let count = u64::from(self.width) * u64::from(self.height);
        if count == 0 {
            return [240, 238, 232];
        }
        let mut r = 0u64;
        let mut g = 0u64;
        let mut b = 0u64;
        for px in self.rgba.as_chunks::<4>().0 {
            r += u64::from(px[0]);
            g += u64::from(px[1]);
            b += u64::from(px[2]);
        }
        [(r / count) as u8, (g / count) as u8, (b / count) as u8]
    }

    /// Estimates a representative RGB color inside a UV triangle (for solid fallback & tinted flaps).
    #[must_use]
    pub fn sample_triangle_average(&self, uvs: [Vec2; 3]) -> [u8; 3] {
        let centroid = (uvs[0] + uvs[1] + uvs[2]) * (1.0 / 3.0);
        let samples = [
            centroid,
            (uvs[0] + centroid) * 0.5,
            (uvs[1] + centroid) * 0.5,
            (uvs[2] + centroid) * 0.5,
        ];
        let mut sum = [0u32; 3];
        for uv in samples {
            let px = self.sample_uv(uv);
            sum[0] += u32::from(px[0]);
            sum[1] += u32::from(px[1]);
            sum[2] += u32::from(px[2]);
        }
        [(sum[0] / 4) as u8, (sum[1] / 4) as u8, (sum[2] / 4) as u8]
    }
}

/// Surface material imported from Wavefront `.mtl` or built procedurally.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Material {
    pub name: String,
    /// Diffuse tint RGB (`Kd` in `.mtl`, default white `[255, 255, 255]` when textured).
    pub diffuse_color: [u8; 3],
    /// Optional decoded RGBA8 diffuse texture (`map_Kd`).
    pub diffuse_texture: Option<TextureImage>,
    /// Optional original texture file path referenced in `.mtl`.
    pub texture_path: Option<String>,
}

impl Material {
    /// Creates a solid-color material with no texture map.
    #[must_use]
    pub fn solid(name: impl Into<String>, rgb: [u8; 3]) -> Self {
        Self {
            name: name.into(),
            diffuse_color: rgb,
            diffuse_texture: None,
            texture_path: None,
        }
    }

    /// Creates a textured material with neutral white diffuse multiplier.
    #[must_use]
    pub fn textured(name: impl Into<String>, texture: TextureImage) -> Self {
        Self {
            name: name.into(),
            diffuse_color: [255, 255, 255],
            diffuse_texture: Some(texture),
            texture_path: None,
        }
    }

    /// Evaluates the modulated RGB color at `uv`, falling back to `diffuse_color` if untextured.
    #[must_use]
    pub fn sample_rgb(&self, uv: Option<Vec2>) -> [u8; 3] {
        if let (Some(tex), Some(coords)) = (self.diffuse_texture.as_ref(), uv) {
            let px = tex.sample_uv(coords);
            [
                ((u16::from(px[0]) * u16::from(self.diffuse_color[0])) / 255) as u8,
                ((u16::from(px[1]) * u16::from(self.diffuse_color[1])) / 255) as u8,
                ((u16::from(px[2]) * u16::from(self.diffuse_color[2])) / 255) as u8,
            ]
        } else {
            self.diffuse_color
        }
    }

    /// Returns a representative flat RGB color for a triangle (or whole material if no UVs).
    #[must_use]
    pub fn representative_rgb(&self, uvs: Option<[Vec2; 3]>) -> [u8; 3] {
        if let Some(tex) = self.diffuse_texture.as_ref() {
            let base = uvs.map_or_else(|| tex.average_rgb(), |u| tex.sample_triangle_average(u));
            [
                ((u16::from(base[0]) * u16::from(self.diffuse_color[0])) / 255) as u8,
                ((u16::from(base[1]) * u16::from(self.diffuse_color[1])) / 255) as u8,
                ((u16::from(base[2]) * u16::from(self.diffuse_color[2])) / 255) as u8,
            ]
        } else {
            self.diffuse_color
        }
    }
}

/// Generates a crisp 384x256 (3x2 tile) papercraft dice texture atlas for the built-in
/// textured cube sample model.
#[must_use]
pub fn generate_craft_dice_atlas() -> TextureImage {
    let tile = 128u32;
    let width = tile * 3;
    let height = tile * 2;
    let mut rgba = vec![255u8; (width * height * 4) as usize];

    // 6 bright papercraft tile palettes (fill, border, pip)
    let palettes: [([u8; 3], [u8; 3], [u8; 3]); 6] = [
        ([232, 93, 74], [166, 46, 36], [255, 248, 240]),   // 1: Coral
        ([56, 152, 212], [29, 98, 150], [248, 252, 255]),  // 2: Sky Blue
        ([68, 176, 124], [35, 118, 79], [245, 255, 248]),  // 3: Emerald
        ([242, 184, 64], [180, 122, 24], [62, 42, 16]),    // 4: Amber
        ([146, 108, 214], [92, 58, 156], [252, 248, 255]), // 5: Lavender
        ([228, 112, 156], [162, 56, 98], [255, 248, 252]), // 6: Rose
    ];

    let pip_layouts: [&[(f64, f64)]; 6] = [
        &[(0.5, 0.5)],
        &[(0.3, 0.3), (0.7, 0.7)],
        &[(0.28, 0.28), (0.5, 0.5), (0.72, 0.72)],
        &[(0.3, 0.3), (0.7, 0.3), (0.3, 0.7), (0.7, 0.7)],
        &[(0.28, 0.28), (0.72, 0.28), (0.5, 0.5), (0.28, 0.72), (0.72, 0.72)],
        &[
            (0.3, 0.25),
            (0.7, 0.25),
            (0.3, 0.5),
            (0.7, 0.5),
            (0.3, 0.75),
            (0.7, 0.75),
        ],
    ];

    for face_idx in 0..6usize {
        let col = (face_idx % 3) as u32;
        let row = (face_idx / 3) as u32;
        let (fill, border, pip_col) = palettes[face_idx];
        let pips = pip_layouts[face_idx];

        for ly in 0..tile {
            for lx in 0..tile {
                let u = (f64::from(lx) + 0.5) / f64::from(tile);
                let v = (f64::from(ly) + 0.5) / f64::from(tile);

                // Subtle craft paper gradient & decorative double border
                let edge_dist = u.min(1.0 - u).min(v).min(1.0 - v);
                let mut rgb = if edge_dist < 0.055 {
                    border
                } else if edge_dist < 0.085 {
                    [
                        ((u16::from(fill[0]) * 3 + 255) / 4) as u8,
                        ((u16::from(fill[1]) * 3 + 255) / 4) as u8,
                        ((u16::from(fill[2]) * 3 + 255) / 4) as u8,
                    ]
                } else {
                    // Subtle radial highlight in tile center
                    let d = ((u - 0.5).hypot(v - 0.5)).min(0.7);
                    let lift = (1.0 - d * 0.25).clamp(0.82, 1.05);
                    [
                        (f64::from(fill[0]) * lift).round().clamp(0.0, 255.0) as u8,
                        (f64::from(fill[1]) * lift).round().clamp(0.0, 255.0) as u8,
                        (f64::from(fill[2]) * lift).round().clamp(0.0, 255.0) as u8,
                    ]
                };

                // Draw anti-aliased circular pips
                for &(px, py) in pips {
                    let dist = (u - px).hypot(v - py);
                    if dist < 0.088 {
                        rgb = pip_col;
                    } else if dist < 0.104 {
                        rgb = border;
                    }
                }

                let gx = col * tile + lx;
                let gy = row * tile + ly;
                let idx = ((gy * width + gx) * 4) as usize;
                rgba[idx] = rgb[0];
                rgba[idx + 1] = rgb[1];
                rgba[idx + 2] = rgb[2];
                rgba[idx + 3] = 255;
            }
        }
    }

    TextureImage {
        width,
        height,
        rgba,
    }
}
