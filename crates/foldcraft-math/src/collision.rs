use crate::{BBox2, Vec2};

/// Checks whether two 2D triangles strictly overlap in their interiors using the
/// Separating Axis Theorem (SAT).
///
/// Triangles that merely touch at a shared vertex or along a shared edge return `false`
/// (within `eps` distance tolerance).
pub fn triangles_strictly_overlap(a: [Vec2; 3], b: [Vec2; 3], eps: f64) -> bool {
    let box_a = BBox2::from_points(a);
    let box_b = BBox2::from_points(b);
    if let (Some(ba), Some(bb)) = (box_a, box_b)
        && !ba.intersects(bb, eps)
    {
        return false;
    }

    let edges = [
        a[1] - a[0],
        a[2] - a[1],
        a[0] - a[2],
        b[1] - b[0],
        b[2] - b[1],
        b[0] - b[2],
    ];

    for edge in edges {
        let Some(axis) = edge.perp().normalized() else {
            continue;
        };
        let (min_a, max_a) = project_triangle(a, axis);
        let (min_b, max_b) = project_triangle(b, axis);
        if max_a <= min_b + eps || max_b <= min_a + eps {
            return false;
        }
    }
    true
}

fn project_triangle(tri: [Vec2; 3], axis: Vec2) -> (f64, f64) {
    let p0 = tri[0].dot(axis);
    let p1 = tri[1].dot(axis);
    let p2 = tri[2].dot(axis);
    (p0.min(p1).min(p2), p0.max(p1).max(p2))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_edge_triangles_do_not_overlap() {
        let a = [Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.0), Vec2::new(0.5, 1.0)];
        let b = [Vec2::new(1.0, 0.0), Vec2::new(0.0, 0.0), Vec2::new(0.5, -1.0)];
        assert!(!triangles_strictly_overlap(a, b, 1e-6));
    }

    #[test]
    fn shared_vertex_triangles_do_not_overlap() {
        let a = [Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.0), Vec2::new(0.0, 1.0)];
        let b = [Vec2::new(0.0, 0.0), Vec2::new(-1.0, 0.0), Vec2::new(0.0, -1.0)];
        assert!(!triangles_strictly_overlap(a, b, 1e-6));
    }

    #[test]
    fn penetrating_triangles_are_detected() {
        let a = [Vec2::new(0.0, 0.0), Vec2::new(2.0, 0.0), Vec2::new(1.0, 2.0)];
        let b = [Vec2::new(0.5, 0.2), Vec2::new(2.5, 0.2), Vec2::new(1.5, 2.2)];
        assert!(triangles_strictly_overlap(a, b, 1e-6));
    }

    #[test]
    fn identical_triangles_are_detected_as_overlapping() {
        let a = [Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.0), Vec2::new(0.0, 1.0)];
        assert!(triangles_strictly_overlap(a, a, 1e-6));
    }
}
