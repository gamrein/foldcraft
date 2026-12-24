//! Interactive 3D assembly step mode and fly-in animation (`Schritt-Modus + Einflug-Animation`).
//!
//! Reuses [`foldcraft_core::build_assembly_plan`] so the interactive 3D guide follows the exact
//! same build order, part numbers (`T1..TN`), active `pair_id` seams, and `attach_direction_3d`
//! vectors as the printable PDF assembly guide.

use std::collections::BTreeSet;

use foldcraft_core::{
    AssemblyPlan, AssemblyStep, Mesh, PatternEdgeKind, UnfoldConfig, UnfoldedPattern,
    build_assembly_plan,
};
use foldcraft_math::{Vec2, Vec3};

use crate::render3d::{build_axis_gizmo, build_ground_grid, shade_rgb};
use crate::{Color, DrawLine, DrawTriangle, LineStyle, OrbitCamera3D, Rect2, Scene3D, View3DOptions};

/// Duration (in seconds at `1.0x` speed) of one part's fly-in animation.
const FLY_DURATION_SECS: f32 = 1.35;
/// Brief hold (in seconds at `1.0x` speed) after snapping into place before auto-advancing.
const SNAP_HOLD_SECS: f32 = 0.45;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PlanCacheKey {
    mesh_generation: u64,
    island_count: usize,
    face_count: usize,
    joined_hash: u64,
    scale_bits: u64,
}

/// Interactive playback state for the 3D assembly step guide.
#[derive(Debug, Clone)]
pub struct AssemblyAnimState {
    /// Whether the 3D viewport is currently showing the step-by-step assembly guide.
    pub active: bool,
    /// 0-based index into `cached_plan.steps`.
    pub current_step: usize,
    /// Auto-advance through steps with fly-in animations.
    pub playing: bool,
    /// Continuously replay the current step's fly-in animation while gluing.
    pub loop_step: bool,
    /// Playback speed multiplier (`0.5`, `1.0`, `2.0`).
    pub speed: f32,
    /// Normalized fly-in progress for the active step (`0.0` = hovering outside, `1.0` = snapped in).
    pub progress: f32,
    /// Exploded-view offset (`0.0` = assembled, `1.0` = pulled apart outward).
    pub explode: f32,
    /// Opacity of already-assembled ghost parts (`0.12..=1.0`).
    pub ghost_opacity: f32,
    /// Remaining dwell time after a part snaps in before advancing during auto-play.
    hold_remaining: f32,
    cache_key: Option<PlanCacheKey>,
    cached_plan: Option<AssemblyPlan>,
}

impl Default for AssemblyAnimState {
    fn default() -> Self {
        Self {
            active: false,
            current_step: 0,
            playing: false,
            loop_step: false,
            speed: 1.0,
            progress: 1.0,
            explode: 0.0,
            ghost_opacity: 0.34,
            hold_remaining: 0.0,
            cache_key: None,
            cached_plan: None,
        }
    }
}

impl AssemblyAnimState {
    /// Smooth cubic ease-in-out curve for the fly-in trajectory.
    #[must_use]
    pub fn eased_progress(&self) -> f32 {
        ease_in_out_cubic(self.progress)
    }

    /// Returns the cached `AssemblyPlan`, rebuilding it only if the mesh/pattern changed.
    pub fn ensure_plan<'a>(
        &'a mut self,
        mesh: &Mesh,
        pattern: &UnfoldedPattern,
        config: &UnfoldConfig,
        mesh_generation: u64,
    ) -> &'a AssemblyPlan {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        for &eid in &pattern.joined_edges {
            h ^= eid as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        let key = PlanCacheKey {
            mesh_generation,
            island_count: pattern.islands.len(),
            face_count: mesh.faces().len(),
            joined_hash: h,
            scale_bits: config.scale.to_bits(),
        };
        if self.cache_key != Some(key) || self.cached_plan.is_none() {
            let plan = build_assembly_plan(mesh, pattern, config);
            let max_step = plan.steps.len().saturating_sub(1);
            self.current_step = self.current_step.min(max_step);
            self.cached_plan = Some(plan);
            self.cache_key = Some(key);
        }
        self.cached_plan
            .get_or_insert_with(|| build_assembly_plan(mesh, pattern, config))
    }

    /// Returns the cached plan without rebuilding (used by lightweight UI readouts).
    #[must_use]
    pub fn plan(&self) -> Option<&AssemblyPlan> {
        self.cached_plan.as_ref()
    }

    /// Returns the active step descriptor, if a plan is loaded.
    #[must_use]
    pub fn current_step_info(&self) -> Option<&AssemblyStep> {
        self.cached_plan
            .as_ref()
            .and_then(|p| p.steps.get(self.current_step))
    }

    /// Advances playback by `dt_secs`. Returns `true` when the viewport should repaint.
    pub fn advance(&mut self, dt_secs: f32) -> bool {
        if !self.active {
            return false;
        }
        let total = self.cached_plan.as_ref().map_or(0, |p| p.steps.len());
        if total == 0 {
            self.playing = false;
            return false;
        }

        let dt = dt_secs.clamp(0.0, 0.1) * self.speed.clamp(0.25, 4.0);
        if self.progress < 1.0 {
            self.progress = (self.progress + dt / FLY_DURATION_SECS).min(1.0);
            if self.progress >= 1.0 {
                self.hold_remaining = SNAP_HOLD_SECS;
            }
            return true;
        }

        if self.loop_step {
            self.hold_remaining -= dt;
            if self.hold_remaining <= 0.0 {
                self.progress = 0.0;
                self.hold_remaining = SNAP_HOLD_SECS;
            }
            return true;
        }

        if self.playing {
            self.hold_remaining -= dt;
            if self.hold_remaining <= 0.0 {
                if self.current_step + 1 < total {
                    self.current_step += 1;
                    self.progress = 0.0;
                    self.hold_remaining = SNAP_HOLD_SECS;
                } else {
                    self.playing = false;
                    self.progress = 1.0;
                }
            }
            return true;
        }

        false
    }

    /// Jumps to a 0-based step and starts its fly-in animation from `progress = 0.0`.
    pub fn set_step(&mut self, step_idx: usize, animate: bool) {
        let max_step = self
            .cached_plan
            .as_ref()
            .map_or(0, |p| p.steps.len().saturating_sub(1));
        self.current_step = step_idx.min(max_step);
        self.progress = if animate { 0.0 } else { 1.0 };
        self.hold_remaining = SNAP_HOLD_SECS;
    }

    /// Replays the current step's fly-in animation from the start.
    pub fn replay_current_step(&mut self) {
        self.progress = 0.0;
        self.hold_remaining = SNAP_HOLD_SECS;
    }

    /// Invalidates the cached plan (e.g. after loading a new mesh or changing seams).
    pub fn invalidate(&mut self) {
        self.cache_key = None;
    }
}

/// Smooth cubic ease-in-out in `[0.0, 1.0]`.
#[must_use]
pub fn ease_in_out_cubic(t: f32) -> f32 {
    let x = t.clamp(0.0, 1.0);
    if x < 0.5 {
        4.0 * x * x * x
    } else {
        1.0 - (-2.0 * x + 2.0).powi(3) * 0.5
    }
}

/// Renders the 3D scene for interactive assembly step mode:
/// - Future parts are hidden
/// - Previously assembled parts appear softly translucent (ghost)
/// - The active part flies in along its `attach_direction_3d` with optional UV textures
/// - Matching gluing seams (`active_pair_ids`) glow green on both parts, with a dashed arrow
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
#[must_use]
pub fn build_scene_3d_assembly(
    mesh: &Mesh,
    pattern: &UnfoldedPattern,
    config: &UnfoldConfig,
    plan: &AssemblyPlan,
    state: &AssemblyAnimState,
    camera: &OrbitCamera3D,
    viewport: Rect2,
    options: &View3DOptions,
) -> Scene3D {
    let mut scene = Scene3D::default();
    let bbox = mesh.bbox();
    let model_center = bbox.center();
    let model_diag = bbox.size().length().max(1.0);

    if options.show_ground_grid {
        let s = bbox.size();
        let grid_extent = s.x.max(s.y).max(s.z).max(20.0) * 1.4;
        build_ground_grid(&mut scene.grid_lines, camera, viewport, bbox.min.z, grid_extent);
    }

    if plan.steps.is_empty() {
        build_axis_gizmo(&mut scene.gizmo_lines, &mut scene.gizmo_labels, camera, viewport);
        return scene;
    }

    let cur_idx = state.current_step.min(plan.steps.len() - 1);
    let active_step = &plan.steps[cur_idx];
    let scale_inv = 1.0 / config.scale.max(1e-6);
    let fly_factor = f64::from(1.0 - state.eased_progress());
    let fly_dist = model_diag * 0.62 * fly_factor;
    let explode_dist = model_diag * 0.45 * f64::from(state.explode.clamp(0.0, 1.0));
    let ghost_alpha = (state.ghost_opacity.clamp(0.12, 1.0) * 255.0).round() as u8;

    let active_pairs: BTreeSet<usize> = active_step.active_pair_ids.iter().copied().collect();
    let light_dir = Vec3::new(0.45, 0.72, 0.53)
        .normalized()
        .unwrap_or(Vec3::new(0.0, 1.0, 0.0));
    let verts = mesh.vertices();
    let faces = mesh.faces();
    let mesh_edges = mesh.edges();
    let materials = mesh.materials();
    let eye = camera.eye();

    for (pos, step) in plan.steps.iter().enumerate() {
        if pos > cur_idx {
            continue;
        }
        let is_active = pos == cur_idx;
        let island = &pattern.islands[step.island_idx];

        // Compute world-space displacement (in unscaled mesh units, matching `OrbitCamera3D`).
        let base_dir = (step.centroid_3d * scale_inv - model_center)
            .normalized()
            .unwrap_or(step.attach_direction_3d);
        let offset = if is_active {
            step.attach_direction_3d * fly_dist + base_dir * explode_dist
        } else {
            base_dir * explode_dist
        };

        for f in &island.faces {
            let Some(&[i0, i1, i2]) = faces.get(f.face_id) else {
                continue;
            };
            let w0 = verts[i0] + offset;
            let w1 = verts[i1] + offset;
            let w2 = verts[i2] + offset;
            let (Some(p0), Some(p1), Some(p2)) = (
                camera.project(w0, viewport),
                camera.project(w1, viewport),
                camera.project(w2, viewport),
            ) else {
                continue;
            };

            let normal = (w1 - w0)
                .cross(w2 - w0)
                .normalized()
                .unwrap_or(Vec3::new(0.0, 1.0, 0.0));
            let face_center = (w0 + w1 + w2) * (1.0 / 3.0);
            let is_front = normal.dot(eye - face_center) > 0.0;
            let lum = 0.42 + 0.58 * normal.dot(light_dir).abs();
            let depth = (p0.depth + p1.depth + p2.depth) / 3.0;

            let (fill, mat_id, uvs, tint) = if is_active {
                if is_front {
                    let mat = f.material_id.and_then(|mid| materials.get(mid));
                    let raw_uvs = mesh.face_uvs(f.face_id).or(f.uvs);
                    let has_tex = options.show_textures
                        && raw_uvs.is_some()
                        && mat.is_some_and(|m| m.diffuse_texture.is_some());
                    let gpu_uvs = if has_tex {
                        raw_uvs.map(|[u0, u1, u2]| {
                            [
                                Vec2::new(u0.x, 1.0 - u0.y),
                                Vec2::new(u1.x, 1.0 - u1.y),
                                Vec2::new(u2.x, 1.0 - u2.y),
                            ]
                        })
                    } else {
                        None
                    };
                    let base_rgb = if let Some(m) = mat {
                        m.representative_rgb(raw_uvs)
                    } else {
                        [44, 168, 192]
                    };
                    let mut col = shade_rgb(base_rgb, lum);
                    col = col.blend(Color::rgb(28, 170, 200), if has_tex { 0.0 } else { 0.25 });
                    let tex_tint = shade_rgb(
                        mat.map_or([255, 255, 255], |m| m.diffuse_color),
                        lum.max(0.45),
                    );
                    (col, has_tex.then_some(f.material_id).flatten(), gpu_uvs, tex_tint)
                } else {
                    // Unprinted paper underside (white, matching the physical printout).
                    let back_col = shade_rgb([246, 246, 244], 0.78 + 0.22 * lum);
                    (back_col, None, None, back_col)
                }
            } else {
                let mut col = shade_rgb([204, 212, 224], 0.72 + 0.28 * lum);
                col.a = ghost_alpha;
                (col, None, None, col)
            };

            scene.triangles.push(DrawTriangle {
                points: [p0.screen, p1.screen, p2.screen],
                fill,
                material_id: mat_id,
                uvs,
                texture_tint: tint,
                depth,
                face_id: f.face_id,
            });
        }

        // Draw crisp island contour and green active-seam edges.
        let outline_col = if is_active {
            Color::rgb(232, 118, 32)
        } else {
            Color::rgba(130, 145, 162, 150)
        };
        let outline_w = if is_active { 1.6 } else { 0.85 };

        for e in &island.edges {
            if e.kind != PatternEdgeKind::Cut {
                continue;
            }
            let Some(me) = mesh_edges.get(e.mesh_edge_id) else {
                continue;
            };
            let (Some(a), Some(b)) = (
                camera.project(verts[me.v0] + offset, viewport),
                camera.project(verts[me.v1] + offset, viewport),
            ) else {
                continue;
            };
            let is_active_seam = e.pair_id.is_some_and(|pid| active_pairs.contains(&pid));
            if is_active_seam {
                scene.highlight_lines.push(DrawLine {
                    p0: a.screen,
                    p1: b.screen,
                    color: Color::rgb(34, 197, 94),
                    width_px: 2.6,
                    style: LineStyle::Solid,
                });
            } else {
                scene.edge_lines.push(DrawLine {
                    p0: a.screen,
                    p1: b.screen,
                    color: outline_col,
                    width_px: outline_w,
                    style: LineStyle::Solid,
                });
            }
        }
    }

    // Back-to-front painter sort for crisp translucent ghost rendering.
    scene.triangles.sort_by(|a, b| b.depth.total_cmp(&a.depth));

    // Dashed green assembly arrow while the active part is flying into place.
    if cur_idx > 0 && fly_factor > 0.02 {
        let base_dir = (active_step.centroid_3d * scale_inv - model_center)
            .normalized()
            .unwrap_or(active_step.attach_direction_3d);
        let seat = active_step.centroid_3d * scale_inv + base_dir * explode_dist;
        let flying = seat + active_step.attach_direction_3d * fly_dist;
        if let (Some(tail), Some(head)) = (
            camera.project(flying, viewport),
            camera.project(seat, viewport),
        ) {
            let delta = head.screen - tail.screen;
            let len = delta.length();
            if len > 10.0 {
                let arrow_col = Color::rgb(34, 197, 94);
                scene.highlight_lines.push(DrawLine {
                    p0: tail.screen,
                    p1: head.screen,
                    color: arrow_col,
                    width_px: 2.2,
                    style: LineStyle::Dashed,
                });
                let dir = delta * (1.0 / len);
                let perp = dir.perp();
                let head_len = 11.0_f64.min(len * 0.4);
                let wing = head_len * 0.48;
                scene.highlight_lines.push(DrawLine {
                    p0: head.screen,
                    p1: head.screen - dir * head_len + perp * wing,
                    color: arrow_col,
                    width_px: 2.2,
                    style: LineStyle::Solid,
                });
                scene.highlight_lines.push(DrawLine {
                    p0: head.screen,
                    p1: head.screen - dir * head_len - perp * wing,
                    color: arrow_col,
                    width_px: 2.2,
                    style: LineStyle::Solid,
                });
            }
        }
    }

    build_axis_gizmo(&mut scene.gizmo_lines, &mut scene.gizmo_labels, camera, viewport);
    scene
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AppController;
    use foldcraft_core::{Command, UnfoldStrategy};

    #[test]
    fn ease_in_out_cubic_is_monotonic_and_clamped() {
        assert!((ease_in_out_cubic(-1.0) - 0.0).abs() < 1e-6);
        assert!((ease_in_out_cubic(0.0) - 0.0).abs() < 1e-6);
        assert!((ease_in_out_cubic(0.5) - 0.5).abs() < 1e-6);
        assert!((ease_in_out_cubic(1.0) - 1.0).abs() < 1e-6);
        assert!((ease_in_out_cubic(2.0) - 1.0).abs() < 1e-6);
        assert!(ease_in_out_cubic(0.25) < ease_in_out_cubic(0.75));
    }

    #[test]
    fn step_mode_fly_in_animation_and_playback_work_on_multi_island_model() {
        let mut ctrl = AppController::default();
        let mut cfg = ctrl.document().config;
        cfg.strategy = UnfoldStrategy::Strips;
        ctrl.engine.execute(Command::UpdateConfig(cfg)).expect("strips");
        ctrl.mesh_generation = ctrl.mesh_generation.wrapping_add(1);

        let total_islands = ctrl
            .document()
            .pattern
            .as_ref()
            .expect("pattern")
            .islands
            .len();
        assert!(total_islands >= 2);

        ctrl.toggle_assembly_mode();
        assert!(ctrl.assembly_anim.active);
        assert_eq!(ctrl.assembly_anim.current_step, 0);
        assert!((ctrl.assembly_anim.progress - 0.0).abs() < 1e-6);
        let first_step_island = ctrl.assembly_anim.current_step_info().expect("step 0").island_id;
        assert_eq!(ctrl.interaction.selected_island, Some(first_step_island));

        let vp = Rect2::new(0.0, 0.0, 800.0, 600.0);
        let scene_start = ctrl.build_scene_3d_for_viewport(vp);
        assert_ne!(scene_start.triangles.len(), 0);

        // Advance past fly-in + hold to verify auto-play moves to step 1.
        ctrl.assembly_toggle_play();
        assert!(ctrl.assembly_anim.playing);
        for _ in 0..40 {
            ctrl.assembly_tick(0.05);
        }
        assert!(
            ctrl.assembly_anim.current_step >= 1,
            "auto-play should advance to step 1"
        );

        // On step >= 1 while flying in, a dashed green assembly arrow should appear.
        ctrl.assembly_set_step(1);
        let scene_fly = ctrl.build_scene_3d_for_viewport(vp);
        assert!(
            scene_fly
                .highlight_lines
                .iter()
                .any(|l| l.style == LineStyle::Dashed),
            "expected dashed green fly-in arrow on step 1"
        );

        // Loop mode resets progress back to 0.0 after dwelling.
        ctrl.assembly_anim.playing = false;
        ctrl.assembly_anim.loop_step = true;
        ctrl.assembly_anim.progress = 1.0;
        ctrl.assembly_anim.hold_remaining = 0.01;
        assert!(ctrl.assembly_tick(0.05));
        assert!((ctrl.assembly_anim.progress - 0.0).abs() < 1e-6);
    }

    #[test]
    fn assembly_scene_flips_texture_uv_v_coordinate() {
        let cube = foldcraft_core::primitives::textured_cube(40.0).expect("textured cube");
        let mut ctrl = AppController::default();
        ctrl.engine
            .execute(Command::LoadMesh {
                name: "TexCube".to_string(),
                mesh: cube,
            })
            .expect("load");
        ctrl.engine.execute(Command::UnfoldAll).expect("unfold");
        ctrl.mesh_generation = ctrl.mesh_generation.wrapping_add(1);
        ctrl.fit_3d_camera();
        ctrl.toggle_assembly_mode();
        ctrl.assembly_anim.progress = 1.0;
        assert!(
            ctrl.assembly_anim
                .cached_plan
                .as_ref()
                .is_some_and(|p| !p.steps.is_empty()),
            "expected non-empty assembly plan for unfolded cube"
        );

        let vp = Rect2::new(0.0, 0.0, 800.0, 600.0);
        let scene = ctrl.build_scene_3d_for_viewport(vp);
        let mesh = ctrl.document().mesh.as_ref().expect("mesh");
        let mut front_textured = 0usize;
        let mut back_untextured = 0usize;
        let eye = ctrl.camera_3d.eye();
        let verts = mesh.vertices();
        let faces = mesh.faces();
        for tri in &scene.triangles {
            let [i0, i1, i2] = faces[tri.face_id];
            let normal = (verts[i1] - verts[i0]).cross(verts[i2] - verts[i0]);
            let center = (verts[i0] + verts[i1] + verts[i2]) * (1.0 / 3.0);
            let is_front = normal.dot(eye - center) > 0.0;
            if is_front {
                if let Some(gpu_uvs) = tri.uvs {
                    let raw_uvs = mesh.face_uvs(tri.face_id).expect("face uvs");
                    for i in 0..3 {
                        assert!((gpu_uvs[i].x - raw_uvs[i].x).abs() < 1e-9);
                        assert!((gpu_uvs[i].y - (1.0 - raw_uvs[i].y)).abs() < 1e-9);
                    }
                    front_textured += 1;
                }
            } else {
                assert!(tri.uvs.is_none(), "backface must not have texture UVs");
                assert!(
                    tri.material_id.is_none(),
                    "backface must not bind a texture material"
                );
                back_untextured += 1;
            }
        }
        assert_ne!(front_textured, 0, "expected textured front faces in assembly scene");
        assert_ne!(back_untextured, 0, "expected untextured white backfaces in assembly scene");
    }
}
