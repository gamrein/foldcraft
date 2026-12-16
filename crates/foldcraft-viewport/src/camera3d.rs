//! Right-handed Z-up 3D orbit/pan/zoom camera with perspective projection.

use foldcraft_math::{BBox3, Vec2, Vec3};

use crate::Rect2;

/// Projected 3D vertex in screen space with positive camera-forward depth.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProjectedPoint {
    pub screen: Vec2,
    pub depth: f64,
}

/// Interactive 3D orbit camera centered around `target`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbitCamera3D {
    pub target: Vec3,
    /// Azimuth angle around +Z in radians.
    pub yaw_rad: f64,
    /// Elevation angle above the XY plane in radians (`[-1.54, +1.54]`).
    pub pitch_rad: f64,
    /// Distance from `target` to camera eye in model units.
    pub distance: f64,
    /// Vertical field of view in radians.
    pub fov_y_rad: f64,
}

impl Default for OrbitCamera3D {
    fn default() -> Self {
        Self {
            target: Vec3::ZERO,
            yaw_rad: 0.72,   // ~41° isometric-style three-quarter view
            pitch_rad: 0.48, // ~27.5° elevation
            distance: 150.0,
            fov_y_rad: 42.0_f64.to_radians(),
        }
    }
}

impl OrbitCamera3D {
    const MAX_PITCH: f64 = 1.54;
    const MIN_DISTANCE: f64 = 1e-2;
    const MAX_DISTANCE: f64 = 1e6;

    /// Returns the world-space eye position of the camera.
    pub fn eye(&self) -> Vec3 {
        let cos_p = self.pitch_rad.cos();
        let sin_p = self.pitch_rad.sin();
        let cos_y = self.yaw_rad.cos();
        let sin_y = self.yaw_rad.sin();
        let offset = Vec3::new(
            self.distance * cos_p * cos_y,
            self.distance * cos_p * sin_y,
            self.distance * sin_p,
        );
        self.target + offset
    }

    /// Computes the orthonormal camera basis `(forward, right, up)` in world coordinates.
    pub fn basis(&self) -> (Vec3, Vec3, Vec3) {
        let eye = self.eye();
        let forward = (self.target - eye)
            .normalized()
            .unwrap_or(Vec3::new(-1.0, 0.0, 0.0));
        let world_up = Vec3::new(0.0, 0.0, 1.0);
        let right = forward
            .cross(world_up)
            .normalized()
            .unwrap_or(Vec3::new(0.0, 1.0, 0.0));
        let up = right.cross(forward).normalized().unwrap_or(world_up);
        (forward, right, up)
    }

    /// Rotates the camera around `target` from pointer drag deltas in logical pixels.
    pub fn orbit(&mut self, dx: f64, dy: f64) {
        const SENSITIVITY: f64 = 0.008;
        self.yaw_rad -= dx * SENSITIVITY;
        self.pitch_rad = (self.pitch_rad + dy * SENSITIVITY)
            .clamp(-Self::MAX_PITCH, Self::MAX_PITCH);
    }

    /// Pans `target` parallel to the view plane based on screen-space drag deltas.
    pub fn pan(&mut self, dx: f64, dy: f64, viewport_height_px: f64) {
        let h = viewport_height_px.max(1.0);
        let units_per_px = (2.0 * self.distance * (self.fov_y_rad * 0.5).tan()) / h;
        let (_, right, up) = self.basis();
        self.target -= right * (dx * units_per_px);
        self.target += up * (dy * units_per_px);
    }

    /// Zooms the camera exponentially (positive `scroll_delta` zooms in).
    pub fn zoom(&mut self, scroll_delta: f64) {
        let factor = (-scroll_delta * 0.0018).exp();
        self.distance = (self.distance * factor).clamp(Self::MIN_DISTANCE, Self::MAX_DISTANCE);
    }

    /// Frames a 3D bounding box comfortably in the center of the viewport.
    pub fn fit_bbox(&mut self, bbox: BBox3) {
        if !bbox.is_valid() {
            return;
        }
        self.target = bbox.center();
        let size = bbox.size();
        let radius = (size.length() * 0.5).max(1.0);
        let half_fov = (self.fov_y_rad * 0.5).max(0.1);
        self.distance = ((radius / half_fov.sin()) * 1.35)
            .clamp(Self::MIN_DISTANCE, Self::MAX_DISTANCE);
    }

    /// Resets orbit angles to the default isometric three-quarter view.
    pub fn reset_angles(&mut self) {
        let defaults = Self::default();
        self.yaw_rad = defaults.yaw_rad;
        self.pitch_rad = defaults.pitch_rad;
    }

    /// Projects a world-space 3D point onto the given screen-space viewport rectangle.
    ///
    /// Returns `None` if the point lies behind the near clipping plane.
    pub fn project(&self, world: Vec3, viewport: Rect2) -> Option<ProjectedPoint> {
        if viewport.width <= 1.0 || viewport.height <= 1.0 {
            return None;
        }
        let eye = self.eye();
        let (forward, right, up) = self.basis();
        let rel = world - eye;
        let depth = rel.dot(forward);
        if depth <= 1e-4 {
            return None;
        }

        let x_cam = rel.dot(right);
        let y_cam = rel.dot(up);
        let focal_px = (viewport.height * 0.5) / (self.fov_y_rad * 0.5).tan();
        let center = viewport.center();

        let screen_x = center.x + (x_cam / depth) * focal_px;
        let screen_y = center.y - (y_cam / depth) * focal_px;
        Some(ProjectedPoint {
            screen: Vec2::new(screen_x, screen_y),
            depth,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_target_projects_to_viewport_center() {
        let cam = OrbitCamera3D::default();
        let vp = Rect2::new(10.0, 20.0, 800.0, 600.0);
        let projected = cam.project(cam.target, vp).expect("target in front of eye");
        let center = vp.center();
        assert!((projected.screen.x - center.x).abs() < 1e-6);
        assert!((projected.screen.y - center.y).abs() < 1e-6);
        assert!((projected.depth - cam.distance).abs() < 1e-6);
    }

    #[test]
    fn fit_bbox_keeps_all_corners_inside_viewport() {
        let bbox = BBox3 {
            min: Vec3::new(-20.0, -20.0, -20.0),
            max: Vec3::new(20.0, 20.0, 20.0),
        };
        let mut cam = OrbitCamera3D::default();
        cam.fit_bbox(bbox);
        let vp = Rect2::new(0.0, 0.0, 600.0, 600.0);

        for &x in &[bbox.min.x, bbox.max.x] {
            for &y in &[bbox.min.y, bbox.max.y] {
                for &z in &[bbox.min.z, bbox.max.z] {
                    let p = cam.project(Vec3::new(x, y, z), vp).expect("corner visible");
                    assert!(vp.contains(p.screen), "corner {p:?} fell outside viewport");
                }
            }
        }
    }
}
