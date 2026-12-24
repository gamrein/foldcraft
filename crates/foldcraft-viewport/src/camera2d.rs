//! 2D drafting-board camera mapping millimeter pattern coordinates to screen pixels.

use foldcraft_math::{BBox2, Vec2};

use crate::Rect2;

/// Pan/zoom camera for the 2D unfolded pattern sheet viewport.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SheetCamera2D {
    /// Sheet coordinate (in mm) currently centered in the viewport.
    pub center_mm: Vec2,
    /// Current zoom factor in logical screen pixels per millimeter.
    pub pixels_per_mm: f64,
}

impl Default for SheetCamera2D {
    fn default() -> Self {
        Self {
            center_mm: Vec2::new(105.0, 148.5), // Center of A4 portrait page
            pixels_per_mm: 2.2,
        }
    }
}

impl SheetCamera2D {
    const MIN_PPM: f64 = 0.15;
    const MAX_PPM: f64 = 60.0;

    /// Converts a 2D sheet point (mm, Y-up) into logical screen pixel coordinates (Y-down).
    pub fn mm_to_screen(&self, mm: Vec2, viewport: Rect2) -> Vec2 {
        let vp_center = viewport.center();
        let rel = (mm - self.center_mm) * self.pixels_per_mm;
        vp_center + Vec2::new(rel.x, -rel.y)
    }

    /// Converts a screen pixel position (Y-down) into 2D sheet coordinates (mm, Y-up).
    pub fn screen_to_mm(&self, screen: Vec2, viewport: Rect2) -> Vec2 {
        let vp_center = viewport.center();
        let rel = (screen - vp_center) * (1.0 / self.pixels_per_mm.max(Self::MIN_PPM));
        self.center_mm + Vec2::new(rel.x, -rel.y)
    }

    /// Pans the sheet by a pointer drag delta in logical pixels (Y-down).
    pub fn pan(&mut self, delta_px: Vec2) {
        let inv = 1.0 / self.pixels_per_mm.max(Self::MIN_PPM);
        self.center_mm -= Vec2::new(delta_px.x * inv, -delta_px.y * inv);
    }

    /// Zooms smoothly around the cursor position so the mm coordinate under the
    /// pointer stays anchored.
    pub fn zoom_at(&mut self, scroll_delta: f64, cursor_screen: Vec2, viewport: Rect2) {
        let before_mm = self.screen_to_mm(cursor_screen, viewport);
        let factor = (scroll_delta * 0.0018).exp();
        self.pixels_per_mm = (self.pixels_per_mm * factor).clamp(Self::MIN_PPM, Self::MAX_PPM);
        let after_mm = self.screen_to_mm(cursor_screen, viewport);
        self.center_mm += before_mm - after_mm;
    }

    /// Fits a millimeter bounding box comfortably inside `viewport` with margin.
    pub fn fit_bounds(&mut self, bounds_mm: BBox2, viewport: Rect2) {
        if !bounds_mm.is_valid() || viewport.width <= 10.0 || viewport.height <= 10.0 {
            return;
        }
        self.center_mm = bounds_mm.center();
        let w = bounds_mm.width().max(10.0);
        let h = bounds_mm.height().max(10.0);
        let scale_x = (viewport.width * 0.88) / w;
        let scale_y = (viewport.height * 0.88) / h;
        self.pixels_per_mm = scale_x.min(scale_y).clamp(Self::MIN_PPM, Self::MAX_PPM);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mm_screen_round_trip_is_exact() {
        let cam = SheetCamera2D {
            center_mm: Vec2::new(100.0, 150.0),
            pixels_per_mm: 3.5,
        };
        let vp = Rect2::new(400.0, 40.0, 600.0, 500.0);
        let pt = Vec2::new(42.5, 198.25);
        let screen = cam.mm_to_screen(pt, vp);
        let back = cam.screen_to_mm(screen, vp);
        assert!(pt.distance(back) < 1e-9);
    }

    #[test]
    fn zoom_at_keeps_cursor_millimeter_anchor_fixed() {
        let mut cam = SheetCamera2D::default();
        let vp = Rect2::new(0.0, 0.0, 800.0, 600.0);
        let cursor = Vec2::new(260.0, 190.0);
        let anchor_before = cam.screen_to_mm(cursor, vp);
        cam.zoom_at(240.0, cursor, vp);
        let anchor_after = cam.screen_to_mm(cursor, vp);
        assert!(anchor_before.distance(anchor_after) < 1e-6);
    }

    #[test]
    fn y_up_sheet_maps_visually_upright_without_mirroring() {
        let mut cam = SheetCamera2D {
            center_mm: Vec2::new(0.0, 0.0),
            pixels_per_mm: 2.0,
        };
        let vp = Rect2::new(0.0, 0.0, 400.0, 400.0);
        // A point with +Y in sheet space must appear ABOVE center (smaller screen Y).
        let top_mm = Vec2::new(0.0, 10.0);
        let right_mm = Vec2::new(10.0, 0.0);
        let top_px = cam.mm_to_screen(top_mm, vp);
        let right_px = cam.mm_to_screen(right_mm, vp);
        assert!(top_px.y < vp.center().y);
        assert!(right_px.x > vp.center().x);

        // Dragging the sheet right & down keeps the anchored world point under the cursor.
        let before = cam.screen_to_mm(Vec2::new(100.0, 120.0), vp);
        let delta = Vec2::new(30.0, 20.0);
        cam.pan(delta);
        let after = cam.screen_to_mm(Vec2::new(130.0, 140.0), vp);
        assert!(before.distance(after) < 1e-9);
    }
}
