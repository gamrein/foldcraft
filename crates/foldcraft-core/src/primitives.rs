//! Built-in procedural 3D test meshes for development, CLI demos, and regression tests.

use foldcraft_math::Vec3;

use crate::{CoreError, Mesh};

/// Axis-aligned cube centered at the origin with edge length `size`.
///
/// Contains 8 vertices, 12 triangles, 6 flat quad diagonals, and 12 90° mountain folds.
pub fn cube(size: f64) -> Result<Mesh, CoreError> {
    let h = size * 0.5;
    let vertices = vec![
        Vec3::new(-h, -h, -h), // 0
        Vec3::new(h, -h, -h),  // 1
        Vec3::new(h, h, -h),   // 2
        Vec3::new(-h, h, -h),  // 3
        Vec3::new(-h, -h, h),  // 4
        Vec3::new(h, -h, h),   // 5
        Vec3::new(h, h, h),    // 6
        Vec3::new(-h, h, h),   // 7
    ];
    let faces = vec![
        // Bottom (-Z)
        [0, 3, 2],
        [0, 2, 1],
        // Top (+Z)
        [4, 5, 6],
        [4, 6, 7],
        // Front (-Y)
        [0, 1, 5],
        [0, 5, 4],
        // Back (+Y)
        [2, 3, 7],
        [2, 7, 6],
        // Left (-X)
        [3, 0, 4],
        [3, 4, 7],
        // Right (+X)
        [1, 2, 6],
        [1, 6, 5],
    ];
    Mesh::from_indexed(vertices, faces)
}

/// Regular tetrahedron with edge length `edge_len`.
pub fn tetrahedron(edge_len: f64) -> Result<Mesh, CoreError> {
    let s = edge_len / (2.0_f64.sqrt() * 2.0);
    let vertices = vec![
        Vec3::new(s, s, s),
        Vec3::new(s, -s, -s),
        Vec3::new(-s, s, -s),
        Vec3::new(-s, -s, s),
    ];
    let faces = vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
    Mesh::from_indexed(vertices, faces)
}

/// Square-base pyramid centered horizontally with base width `base` and vertical `height`.
pub fn pyramid(base: f64, height: f64) -> Result<Mesh, CoreError> {
    let h = base * 0.5;
    let vertices = vec![
        Vec3::new(-h, -h, 0.0),   // 0
        Vec3::new(h, -h, 0.0),    // 1
        Vec3::new(h, h, 0.0),     // 2
        Vec3::new(-h, h, 0.0),    // 3
        Vec3::new(0.0, 0.0, height), // 4 apex
    ];
    let faces = vec![
        // Base (-Z)
        [0, 3, 2],
        [0, 2, 1],
        // 4 side faces
        [0, 1, 4],
        [1, 2, 4],
        [2, 3, 4],
        [3, 0, 4],
    ];
    Mesh::from_indexed(vertices, faces)
}

/// Regular icosahedron circumscribed in a sphere of given `radius` (20 equilateral triangles).
pub fn icosahedron(radius: f64) -> Result<Mesh, CoreError> {
    let phi = f64::midpoint(1.0, 5.0_f64.sqrt());
    let norm = (1.0 + phi * phi).sqrt();
    let a = radius / norm;
    let b = radius * phi / norm;

    let vertices = vec![
        Vec3::new(-a, b, 0.0),
        Vec3::new(a, b, 0.0),
        Vec3::new(-a, -b, 0.0),
        Vec3::new(a, -b, 0.0),
        Vec3::new(0.0, -a, b),
        Vec3::new(0.0, a, b),
        Vec3::new(0.0, -a, -b),
        Vec3::new(0.0, a, -b),
        Vec3::new(b, 0.0, -a),
        Vec3::new(b, 0.0, a),
        Vec3::new(-b, 0.0, -a),
        Vec3::new(-b, 0.0, a),
    ];

    let faces = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];

    Mesh::from_indexed(vertices, faces)
}

/// Non-convex L-shaped prism with both 90° mountain folds and a 90° concave valley fold.
pub fn l_prism(unit: f64) -> Result<Mesh, CoreError> {
    // 2D L-profile in XY (CCW):
    // 0:(0,0), 1:(2,0), 2:(2,1), 3:(1,1), 4:(1,2), 5:(0,2)
    // Extruded along Z from 0 to `unit`.
    let u = unit;
    let vertices = vec![
        // Bottom (z = 0): 0..6
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(2.0 * u, 0.0, 0.0),
        Vec3::new(2.0 * u, u, 0.0),
        Vec3::new(u, u, 0.0),
        Vec3::new(u, 2.0 * u, 0.0),
        Vec3::new(0.0, 2.0 * u, 0.0),
        // Top (z = u): 6..12
        Vec3::new(0.0, 0.0, u),
        Vec3::new(2.0 * u, 0.0, u),
        Vec3::new(2.0 * u, u, u),
        Vec3::new(u, u, u),
        Vec3::new(u, 2.0 * u, u),
        Vec3::new(0.0, 2.0 * u, u),
    ];

    let mut faces = vec![
        // Bottom (-Z)
        [0, 3, 1],
        [1, 3, 2],
        [0, 5, 3],
        [5, 4, 3],
        // Top (+Z)
        [6, 7, 9],
        [7, 8, 9],
        [6, 9, 11],
        [11, 9, 10],
    ];

    // 6 side walls around the L perimeter (edge 3->9 is the interior concave valley edge!)
    for i in 0..6 {
        let next = (i + 1) % 6;
        let b0 = i;
        let b1 = next;
        let t0 = i + 6;
        let t1 = next + 6;
        faces.push([b0, b1, t1]);
        faces.push([b0, t1, t0]);
    }

    Mesh::from_indexed(vertices, faces)
}

/// UV-mapped papercraft dice cube with an embedded 3x2 colorful texture atlas (faces 1..=6).
pub fn textured_cube(size: f64) -> Result<Mesh, CoreError> {
    let h = size * 0.5;
    let vertices = vec![
        Vec3::new(-h, -h, -h), // 0
        Vec3::new(h, -h, -h),  // 1
        Vec3::new(h, h, -h),   // 2
        Vec3::new(-h, h, -h),  // 3
        Vec3::new(-h, -h, h),  // 4
        Vec3::new(h, -h, h),   // 5
        Vec3::new(h, h, h),    // 6
        Vec3::new(-h, h, h),   // 7
    ];
    let quads: [[usize; 4]; 6] = [
        [0, 3, 2, 1], // Bottom (-Z) -> Tile 0 (1 pip)
        [4, 5, 6, 7], // Top (+Z)    -> Tile 5 (6 pips)
        [0, 1, 5, 4], // Front (-Y)  -> Tile 1 (2 pips)
        [2, 3, 7, 6], // Back (+Y)   -> Tile 4 (5 pips)
        [3, 0, 4, 7], // Left (-X)   -> Tile 2 (3 pips)
        [1, 2, 6, 5], // Right (+X)  -> Tile 3 (4 pips)
    ];
    let tile_order: [usize; 6] = [0, 5, 1, 4, 2, 3];

    let mut faces = Vec::with_capacity(12);
    let mut face_materials = Vec::with_capacity(12);
    let mut face_uvs = Vec::with_capacity(12);

    for (q_idx, q) in quads.iter().enumerate() {
        let tile = tile_order[q_idx];
        let col = (tile % 3) as f64;
        let row = (tile / 3) as f64;
        let u0 = col / 3.0;
        let u1 = (col + 1.0) / 3.0;
        // Wavefront OBJ V=0 is bottom, V=1 is top; row 0 is top row in image -> V in [0.5, 1.0]
        let v_top = 1.0 - row * 0.5;
        let v_bot = 1.0 - f64::midpoint(row, 1.0);

        let uv0 = foldcraft_math::Vec2::new(u0, v_bot);
        let uv1 = foldcraft_math::Vec2::new(u1, v_bot);
        let uv2 = foldcraft_math::Vec2::new(u1, v_top);
        let uv3 = foldcraft_math::Vec2::new(u0, v_top);

        faces.push([q[0], q[1], q[2]]);
        face_materials.push(Some(0));
        face_uvs.push(Some([uv0, uv1, uv2]));

        faces.push([q[0], q[2], q[3]]);
        face_materials.push(Some(0));
        face_uvs.push(Some([uv0, uv2, uv3]));
    }

    let atlas = crate::generate_craft_dice_atlas();
    let mat = crate::Material::textured("craft_dice_atlas", atlas);
    Mesh::from_indexed_with_materials(vertices, faces, vec![mat], &face_materials, &face_uvs)
}

/// Parametric hollow annular washer / spacer ring centered at the origin along Z.
///
/// Generates a clean watertight single-component mesh ready for `FlatPlate` unfolding
/// with an automatic `is_cutout` inner bore.
pub fn washer_ring(
    outer_diam_mm: f64,
    inner_diam_mm: f64,
    thickness_mm: f64,
    segments: usize,
) -> Result<Mesh, CoreError> {
    let segs = segments.clamp(8, 64);
    let r_out = (outer_diam_mm * 0.5).max(1.5);
    let r_in = (inner_diam_mm * 0.5).clamp(0.4, r_out - 0.6);
    let h = thickness_mm.clamp(0.2, 10.0);

    let mut vertices = Vec::with_capacity(segs * 4);
    for z in [0.0, h] {
        for r in [r_out, r_in] {
            for k in 0..segs {
                let ang = std::f64::consts::TAU * (k as f64) / (segs as f64);
                vertices.push(Vec3::new(r * ang.cos(), r * ang.sin(), z));
            }
        }
    }

    let mut faces = Vec::with_capacity(segs * 8);
    let ob = 0;
    let ib = segs;
    let ot = segs * 2;
    let it = segs * 3;
    for i in 0..segs {
        let j = (i + 1) % segs;
        faces.push([ob + i, ob + j, ot + j]);
        faces.push([ob + i, ot + j, ot + i]);
        faces.push([ib + i, it + i, it + j]);
        faces.push([ib + i, it + j, ib + j]);
        faces.push([ot + i, ot + j, it + j]);
        faces.push([ot + i, it + j, it + i]);
        faces.push([ob + i, ib + i, ib + j]);
        faces.push([ob + i, ib + j, ob + j]);
    }

    let comp_name = format!(
        "Distanzscheibe_{:.0}x{:.1}x{:.1}",
        r_out * 2.0,
        r_in * 2.0,
        h
    );
    let fcomps = vec![Some(0); faces.len()];
    Mesh::from_indexed_full(
        vertices,
        faces,
        Vec::new(),
        &[],
        &[],
        &[],
        vec![comp_name],
        &fcomps,
    )
}

