use crate::{Vec2, Vec3};

/// Computes the unit outward normal of a 3D triangle `(a, b, c)` using right-hand CCW winding.
pub fn triangle_normal(a: Vec3, b: Vec3, c: Vec3) -> Option<Vec3> {
    (b - a).cross(c - a).normalized()
}

/// Computes the area of a 3D triangle.
pub fn triangle_area_3d(a: Vec3, b: Vec3, c: Vec3) -> f64 {
    0.5 * (b - a).cross(c - a).length()
}

/// Computes the signed area of a 2D triangle (positive if counter-clockwise).
pub fn triangle_area_2d(a: Vec2, b: Vec2, c: Vec2) -> f64 {
    0.5 * (b - a).perp_dot(c - a)
}

/// Computes the signed dihedral fold angle in radians between two adjacent faces.
///
/// Face A traverses the shared edge in direction `u -> v` (CCW), and Face B
/// traverses it in reverse (`v -> u`, CCW). `edge_dir_u_to_v` must be `(v - u)`
/// (normalized internally).
///
/// Sign convention (viewed from the printed outside of the paper):
/// - Positive (`> 0`): **Mountain fold** (convex edge, e.g. `+PI/2` on a cube)
/// - Negative (`< 0`): **Valley fold** (concave edge)
/// - Near `0`: **Flat** (coplanar faces)
pub fn dihedral_angle_signed(n_a: Vec3, n_b: Vec3, edge_u_to_v: Vec3) -> f64 {
    let Some(edge_dir) = edge_u_to_v.normalized() else {
        return 0.0;
    };
    let sin_term = n_a.cross(n_b).dot(edge_dir);
    let cos_term = n_a.dot(n_b).clamp(-1.0, 1.0);
    sin_term.atan2(cos_term)
}

/// Isometrically places a 3D root triangle `(p0, p1, p2)` into the 2D plane with CCW winding.
///
/// `p0` maps to `(0, 0)`, `p1` to `(|p1 - p0|, 0)`, and `p2` into the upper half-plane (`y > 0`).
pub fn place_root_triangle(p0: Vec3, p1: Vec3, p2: Vec3) -> Option<[Vec2; 3]> {
    let e0 = p1 - p0;
    let len0 = e0.length();
    if len0 <= 1e-12 || !len0.is_finite() {
        return None;
    }
    let u_axis = e0 * (1.0 / len0);
    let e1 = p2 - p0;
    let x = e1.dot(u_axis);
    let perp = e1 - u_axis * x;
    let y = perp.length();
    if y <= 1e-12 || !y.is_finite() {
        return None;
    }
    Some([Vec2::ZERO, Vec2::new(len0, 0.0), Vec2::new(x, y)])
}

/// Isometrically unfolds an adjacent 3D triangle across an already-placed 2D shared edge.
///
/// Face A contains the directed edge `u3 -> v3`, which is already placed in 2D as `u2 -> v2`.
/// The adjacent Face B has CCW vertices `(v3, u3, w3)`.
/// Returns the 2D position `w2` such that `(v2, u2, w2)` is CCW and preserves all 3D edge lengths.
pub fn unfold_adjacent_triangle(
    u3: Vec3,
    v3: Vec3,
    w3: Vec3,
    u2: Vec2,
    v2: Vec2,
) -> Option<Vec2> {
    let edge3 = u3 - v3;
    let len3 = edge3.length();
    let edge2 = u2 - v2;
    let len2 = edge2.length();
    if len3 <= 1e-12 || len2 <= 1e-12 || !len3.is_finite() || !len2.is_finite() {
        return None;
    }

    let x_axis3 = edge3 * (1.0 / len3);
    let rel3 = w3 - v3;
    let local_x = rel3.dot(x_axis3);
    let local_y = (rel3 - x_axis3 * local_x).length();
    if local_y <= 1e-12 || !local_y.is_finite() {
        return None;
    }

    let x_axis2 = edge2 * (1.0 / len2);
    let y_axis2 = x_axis2.perp();
    let w2 = v2 + x_axis2 * local_x + y_axis2 * local_y;
    w2.is_finite().then_some(w2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::FRAC_PI_2;

    #[test]
    fn cube_edge_is_positive_90_degree_mountain_fold() {
        // Top face: z = 1, u=(0,0,1), v=(1,0,1), w_a=(0,1,1) -> normal (0,0,1)
        let u = Vec3::new(0.0, 0.0, 1.0);
        let v = Vec3::new(1.0, 0.0, 1.0);
        let w_a = Vec3::new(0.0, 1.0, 1.0);
        // Front face: y = 0, (v, u, w_b) with w_b=(0,0,0) -> normal (0,-1,0)
        let w_b = Vec3::new(0.0, 0.0, 0.0);

        let n_a = triangle_normal(u, v, w_a).expect("valid top normal");
        let n_b = triangle_normal(v, u, w_b).expect("valid front normal");
        let angle = dihedral_angle_signed(n_a, n_b, v - u);
        assert!((angle - FRAC_PI_2).abs() < 1e-10, "got {angle}");
    }

    #[test]
    fn concave_edge_is_negative_90_degree_valley_fold() {
        let u = Vec3::new(0.0, 0.0, 1.0);
        let v = Vec3::new(1.0, 0.0, 1.0);
        let w_a = Vec3::new(0.0, 1.0, 1.0);
        let w_b = Vec3::new(0.0, 0.0, 2.0); // folds upward -> concave valley

        let n_a = triangle_normal(u, v, w_a).expect("valid normal");
        let n_b = triangle_normal(v, u, w_b).expect("valid normal");
        let angle = dihedral_angle_signed(n_a, n_b, v - u);
        assert!((angle + FRAC_PI_2).abs() < 1e-10, "got {angle}");
    }

    #[test]
    fn unfolding_preserves_all_edge_lengths_and_ccw_winding() {
        let p0 = Vec3::new(0.0, 0.0, 1.0);
        let p1 = Vec3::new(2.0, 0.0, 1.0);
        let p2 = Vec3::new(0.5, 1.5, 1.0);
        let p3 = Vec3::new(0.3, -0.2, -1.2);

        let [q0, q1, q2] = place_root_triangle(p0, p1, p2).expect("root unfolds");
        assert!((q0.distance(q1) - p0.distance(p1)).abs() < 1e-10);
        assert!((q1.distance(q2) - p1.distance(p2)).abs() < 1e-10);
        assert!((q2.distance(q0) - p2.distance(p0)).abs() < 1e-10);
        assert!(triangle_area_2d(q0, q1, q2) > 0.0);

        let q3 = unfold_adjacent_triangle(p0, p1, p3, q0, q1).expect("adjacent unfolds");
        assert!((q1.distance(q3) - p1.distance(p3)).abs() < 1e-10);
        assert!((q0.distance(q3) - p0.distance(p3)).abs() < 1e-10);
        assert!(triangle_area_2d(q1, q0, q3) > 0.0);
    }
}
