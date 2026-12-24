//! Interactive 3D assembly step mode and fly-in animation (`Schritt-Modus + Einflug-Animation`).
//!
//! Reuses [`foldcraft_core::build_assembly_plan`] so the interactive 3D guide follows the exact
//! same build order, part numbers (`T1..TN`), active `pair_id` seams, and `attach_direction_3d`
//! vectors as the printable PDF assembly guide.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use foldcraft_core::{
    AssemblyPlan, AssemblyStep, Mesh, PatternEdgeKind, UnfoldConfig, UnfoldedIsland,
    UnfoldedPattern, build_assembly_plan,
};
use foldcraft_math::{Vec2, Vec3};

use crate::render3d::{build_axis_gizmo, build_ground_grid, shade_rgb};
use crate::{Color, DrawLine, DrawTriangle, LineStyle, OrbitCamera3D, Rect2, Scene3D, View3DOptions};

/// Duration (in seconds at `1.0x` speed) of one part's hinge-fold + fly-in animation.
const FLY_DURATION_SECS: f32 = 1.85;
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
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone)]
pub struct AssemblyAnimState {
    /// Whether the 3D viewport is currently showing the step-by-step assembly guide.
    pub active: bool,
    /// 0-based index into `cached_plan.steps`.
    pub current_step: usize,
    /// Auto-advance through steps with fly-in animations.
    pub playing: bool,
    /// Freeze the current hinge-fold / fly-in animation at its exact progress.
    pub paused: bool,
    /// Continuously replay the current step's fly-in animation while gluing.
    pub loop_step: bool,
    /// Smoothly orbit and focus the 3D camera on each step's active part and green gluing seam.
    pub auto_camera: bool,
    /// Playback speed multiplier (`0.5`, `1.0`, `2.0`).
    pub speed: f32,
    /// Normalized fly-in progress for the active step (`0.0` = hovering outside, `1.0` = snapped in).
    pub progress: f32,
    /// Exploded-view offset (`0.0` = assembled, `1.0` = pulled apart outward).
    pub explode: f32,
    /// Opacity of already-assembled ghost parts (`0.0..=1.0`, `1.0` = 0% transparency).
    pub ghost_opacity: f32,
    /// Remaining dwell time after a part snaps in before advancing during auto-play.
    hold_remaining: f32,
    cam_target_goal: Option<Vec3>,
    cam_yaw_goal: Option<f64>,
    cam_pitch_goal: Option<f64>,
    cam_distance_goal: Option<f64>,
    cache_key: Option<PlanCacheKey>,
    cached_plan: Option<AssemblyPlan>,
}

impl Default for AssemblyAnimState {
    fn default() -> Self {
        Self {
            active: false,
            current_step: 0,
            playing: false,
            paused: false,
            loop_step: false,
            auto_camera: false,
            speed: 1.0,
            progress: 1.0,
            explode: 0.0,
            ghost_opacity: 1.0,
            hold_remaining: 0.0,
            cam_target_goal: None,
            cam_yaw_goal: None,
            cam_pitch_goal: None,
            cam_distance_goal: None,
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
        if !self.active || self.paused {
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
        self.paused = false;
        self.hold_remaining = SNAP_HOLD_SECS;
    }

    /// Replays the current step's fly-in animation from the start.
    pub fn replay_current_step(&mut self) {
        self.progress = 0.0;
        self.paused = false;
        self.hold_remaining = SNAP_HOLD_SECS;
    }

    /// Invalidates the cached plan (e.g. after loading a new mesh or changing seams).
    pub fn invalidate(&mut self) {
        self.cache_key = None;
    }

    /// Schedules a smooth camera transition to focus on a step's active part and gluing seam.
    pub fn set_camera_goal(&mut self, target: Vec3, yaw_rad: f64, pitch_rad: f64, distance: f64) {
        self.cam_target_goal = Some(target);
        self.cam_yaw_goal = Some(yaw_rad);
        self.cam_pitch_goal = Some(pitch_rad.clamp(-1.35, 1.35));
        self.cam_distance_goal = Some(distance.max(1e-2));
    }

    /// Cancels any active auto-camera transition (e.g. when the user drags or zooms manually).
    pub fn clear_camera_goal(&mut self) {
        self.cam_target_goal = None;
        self.cam_yaw_goal = None;
        self.cam_pitch_goal = None;
        self.cam_distance_goal = None;
    }

    /// Returns `true` if a smooth auto-camera transition is currently in flight.
    #[must_use]
    pub fn has_camera_goal(&self) -> bool {
        self.cam_target_goal.is_some()
            || self.cam_yaw_goal.is_some()
            || self.cam_pitch_goal.is_some()
            || self.cam_distance_goal.is_some()
    }

    /// Smoothly eases `camera` toward the pending goal. Returns `true` if the viewport should repaint.
    pub fn advance_camera(&mut self, camera: &mut OrbitCamera3D, dt_secs: f32) -> bool {
        let (Some(t_goal), Some(y_goal), Some(p_goal), Some(d_goal)) = (
            self.cam_target_goal,
            self.cam_yaw_goal,
            self.cam_pitch_goal,
            self.cam_distance_goal,
        ) else {
            return false;
        };

        let dt = f64::from(dt_secs.clamp(0.0, 0.1));
        let k = (1.0 - (-dt * 6.5).exp()).clamp(0.0, 1.0);

        camera.target = camera.target + (t_goal - camera.target) * k;
        let dy = shortest_angle_delta(camera.yaw_rad, y_goal);
        camera.yaw_rad += dy * k;
        camera.pitch_rad += (p_goal - camera.pitch_rad) * k;
        camera.distance += (d_goal - camera.distance) * k;

        let settled = (t_goal - camera.target).length() < 0.05
            && shortest_angle_delta(camera.yaw_rad, y_goal).abs() < 1e-3
            && (p_goal - camera.pitch_rad).abs() < 1e-3
            && (d_goal - camera.distance).abs() < 0.05;
        if settled {
            camera.target = t_goal;
            camera.yaw_rad = y_goal;
            camera.pitch_rad = p_goal;
            camera.distance = d_goal;
            self.clear_camera_goal();
        }
        true
    }
}

fn shortest_angle_delta(from: f64, to: f64) -> f64 {
    let tau = std::f64::consts::TAU;
    (to - from + std::f64::consts::PI).rem_euclid(tau) - std::f64::consts::PI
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

/// Rigid 3D transform (`p' = r * p + t`) with column-major orthonormal rotation matrix.
#[derive(Debug, Clone, Copy)]
struct Rigid3 {
    r: [Vec3; 3],
    t: Vec3,
}

impl Rigid3 {
    const IDENTITY: Self = Self {
        r: [
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ],
        t: Vec3::ZERO,
    };

    fn apply_vec(self, v: Vec3) -> Vec3 {
        self.r[0] * v.x + self.r[1] * v.y + self.r[2] * v.z
    }

    fn apply_point(self, p: Vec3) -> Vec3 {
        self.apply_vec(p) + self.t
    }

    /// Composes `self ∘ other` (applies `other` first, then `self`).
    fn compose(self, other: Self) -> Self {
        Self {
            r: [
                self.apply_vec(other.r[0]),
                self.apply_vec(other.r[1]),
                self.apply_vec(other.r[2]),
            ],
            t: self.apply_point(other.t),
        }
    }

    /// Builds a Rodrigues rotation by `angle` radians around the line `(pivot, axis)`.
    fn rotation_around_axis(pivot: Vec3, axis: Vec3, angle: f64) -> Self {
        let (s, c) = angle.sin_cos();
        let omc = 1.0 - c;
        let rot = |e: Vec3| e * c + axis.cross(e) * s + axis * (axis.dot(e) * omc);
        let r0 = rot(Vec3::new(1.0, 0.0, 0.0));
        let r1 = rot(Vec3::new(0.0, 1.0, 0.0));
        let r2 = rot(Vec3::new(0.0, 0.0, 1.0));
        let r_pivot = r0 * pivot.x + r1 * pivot.y + r2 * pivot.z;
        Self {
            r: [r0, r1, r2],
            t: pivot - r_pivot,
        }
    }
}

/// Maps normalized animation `progress` in `[0, 1]` to `(fold_t, fly_t)`.
/// - Step 0 folds flat-to-3D right in place across the full timeline.
/// - Steps ≥ 1 unfold flat while hovering, fold into 3D first (`0..68%`), then glide in (`32..100%`).
#[must_use]
fn fold_and_fly_factors(progress: f32, is_first_step: bool) -> (f64, f64) {
    let p = progress.clamp(0.0, 1.0);
    if is_first_step {
        (f64::from(ease_in_out_cubic(p)), 1.0)
    } else {
        let fold_t = ease_in_out_cubic((p / 0.68).clamp(0.0, 1.0));
        let fly_t = ease_in_out_cubic(((p - 0.32) / 0.68).clamp(0.0, 1.0));
        (f64::from(fold_t), f64::from(fly_t))
    }
}

fn face_unit_normal(verts: &[Vec3], tri: [usize; 3]) -> Vec3 {
    (verts[tri[1]] - verts[tri[0]])
        .cross(verts[tri[2]] - verts[tri[0]])
        .normalized()
        .unwrap_or(Vec3::new(0.0, 0.0, 1.0))
}

/// Picks the anchor face for hinge folding: prefers a face touching an active gluing seam so the
/// part stays seated at the joint; otherwise chooses the face closest to the island centroid.
fn choose_fold_root_face(
    mesh: &Mesh,
    island: &UnfoldedIsland,
    island_faces: &BTreeSet<usize>,
    active_pairs: &BTreeSet<usize>,
    island_centroid_unscaled: Vec3,
) -> usize {
    let verts = mesh.vertices();
    let faces = mesh.faces();
    let mesh_edges = mesh.edges();
    if !active_pairs.is_empty() {
        for e in &island.edges {
            if e.pair_id.is_some_and(|pid| active_pairs.contains(&pid))
                && let Some(me) = mesh_edges.get(e.mesh_edge_id)
            {
                if island_faces.contains(&me.face_a) {
                    return me.face_a;
                }
                if let Some(fb) = me.face_b
                    && island_faces.contains(&fb)
                {
                    return fb;
                }
            }
        }
    }
    island
        .faces
        .iter()
        .filter_map(|f| {
            let &[i0, i1, i2] = faces.get(f.face_id)?;
            let c = (verts[i0] + verts[i1] + verts[i2]) * (1.0 / 3.0);
            Some((f.face_id, (c - island_centroid_unscaled).length_sq()))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map_or(island.faces[0].face_id, |(fid, _)| fid)
}

/// Computes exact watertight per-face 3D rigid transforms that unfold an island from its
/// flat pattern (`fold_t = 0.0`) into its exact assembled 3D shape (`fold_t = 1.0`) along
/// its actual internal fold hinges.
fn compute_island_fold_transforms(
    mesh: &Mesh,
    island: &UnfoldedIsland,
    active_pairs: &BTreeSet<usize>,
    island_centroid_unscaled: Vec3,
    fold_t: f64,
) -> BTreeMap<usize, Rigid3> {
    let mut transforms = BTreeMap::new();
    if island.faces.is_empty() {
        return transforms;
    }
    if fold_t >= 1.0 - 1e-6 {
        for f in &island.faces {
            transforms.insert(f.face_id, Rigid3::IDENTITY);
        }
        return transforms;
    }

    let verts = mesh.vertices();
    let faces = mesh.faces();
    let mesh_edges = mesh.edges();
    let island_faces: BTreeSet<usize> = island.faces.iter().map(|f| f.face_id).collect();

    // Build adjacency list over internal fold edges (non-Cut edges inside this island).
    let mut adj: BTreeMap<usize, Vec<(usize, usize, usize)>> = BTreeMap::new();
    for e in &island.edges {
        if e.kind == PatternEdgeKind::Cut {
            continue;
        }
        let Some(me) = mesh_edges.get(e.mesh_edge_id) else {
            continue;
        };
        let Some(fb) = me.face_b else {
            continue;
        };
        let fa = me.face_a;
        if fa == fb || !island_faces.contains(&fa) || !island_faces.contains(&fb) {
            continue;
        }
        adj.entry(fa).or_default().push((fb, me.v0, me.v1));
        adj.entry(fb).or_default().push((fa, me.v0, me.v1));
    }

    let root_face = choose_fold_root_face(
        mesh,
        island,
        &island_faces,
        active_pairs,
        island_centroid_unscaled,
    );

    let unfold_factor = 1.0 - fold_t.clamp(0.0, 1.0);
    let mut queue = VecDeque::new();
    transforms.insert(root_face, Rigid3::IDENTITY);
    queue.push_back(root_face);

    while let Some(parent_id) = queue.pop_front() {
        let parent_xf = transforms.get(&parent_id).copied().unwrap_or(Rigid3::IDENTITY);
        let Some(&parent_tri) = faces.get(parent_id) else {
            continue;
        };
        let n_p = face_unit_normal(verts, parent_tri);

        if let Some(neighbors) = adj.get(&parent_id) {
            for &(child_id, v0, v1) in neighbors {
                if transforms.contains_key(&child_id) {
                    continue;
                }
                let Some(&child_tri) = faces.get(child_id) else {
                    continue;
                };
                let edge_vec = verts[v1] - verts[v0];
                let child_xf = if let Some(axis) = edge_vec.normalized() {
                    let n_c = face_unit_normal(verts, child_tri);
                    let sin_a = n_p.cross(n_c).dot(axis);
                    let cos_a = n_p.dot(n_c).clamp(-1.0, 1.0);
                    let signed_angle = sin_a.atan2(cos_a);
                    let local_unfold = Rigid3::rotation_around_axis(
                        verts[v0],
                        axis,
                        -unfold_factor * signed_angle,
                    );
                    parent_xf.compose(local_unfold)
                } else {
                    parent_xf
                };
                transforms.insert(child_id, child_xf);
                queue.push_back(child_id);
            }
        }
    }

    // Fallback for any disconnected face inside an island.
    for f in &island.faces {
        transforms.entry(f.face_id).or_insert(Rigid3::IDENTITY);
    }

    transforms
}

/// Renders the 3D scene for interactive assembly step mode:
/// - Future parts are hidden
/// - Previously assembled parts appear softly translucent (ghost)
/// - The active part unfolds live along its internal hinges from flat to 3D and flies in along
///   its `attach_direction_3d` with optional UV textures on the front side (white paper underside)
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
    let (fold_t, fly_t) = fold_and_fly_factors(state.progress, cur_idx == 0);
    let fly_factor = 1.0 - fly_t;
    let fly_dist = model_diag * 0.62 * fly_factor;
    let explode_dist = model_diag * 0.45 * f64::from(state.explode.clamp(0.0, 1.0));
    let ghost_alpha = (options.opacity.clamp(0.0, 1.0) * 255.0).round() as u8;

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
        let active_xforms = if is_active {
            Some(compute_island_fold_transforms(
                mesh,
                island,
                &active_pairs,
                step.centroid_3d * scale_inv,
                fold_t,
            ))
        } else {
            None
        };

        for f in &island.faces {
            let Some(&[i0, i1, i2]) = faces.get(f.face_id) else {
                continue;
            };
            let xf = active_xforms
                .as_ref()
                .and_then(|m| m.get(&f.face_id).copied())
                .unwrap_or(Rigid3::IDENTITY);
            let w0 = xf.apply_point(verts[i0]) + offset;
            let w1 = xf.apply_point(verts[i1]) + offset;
            let w2 = xf.apply_point(verts[i2]) + offset;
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
                if ghost_alpha == 0 {
                    continue;
                }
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
                        [204, 212, 224]
                    };
                    let mut col = shade_rgb(base_rgb, 0.70 + 0.30 * lum)
                        .blend(Color::rgb(214, 220, 228), if has_tex { 0.35 } else { 0.55 });
                    col.a = ghost_alpha;
                    let mut tex_tint = shade_rgb(
                        mat.map_or([255, 255, 255], |m| m.diffuse_color),
                        0.72 + 0.28 * lum,
                    )
                    .blend(Color::rgb(210, 216, 224), 0.42);
                    tex_tint.a = ghost_alpha;
                    (col, has_tex.then_some(f.material_id).flatten(), gpu_uvs, tex_tint)
                } else {
                    let mut back_col = shade_rgb([246, 246, 244], 0.78 + 0.22 * lum);
                    back_col.a = ghost_alpha;
                    (back_col, None, None, back_col)
                }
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
            let Some(me) = mesh_edges.get(e.mesh_edge_id) else {
                continue;
            };
            let xf = active_xforms
                .as_ref()
                .and_then(|m| {
                    m.get(&me.face_a)
                        .or_else(|| me.face_b.and_then(|fb| m.get(&fb)))
                        .copied()
                })
                .unwrap_or(Rigid3::IDENTITY);
            let (Some(a), Some(b)) = (
                camera.project(xf.apply_point(verts[me.v0]) + offset, viewport),
                camera.project(xf.apply_point(verts[me.v1]) + offset, viewport),
            ) else {
                continue;
            };
            if e.kind != PatternEdgeKind::Cut {
                if is_active && fold_t < 0.999 {
                    let crease_col = match e.kind {
                        PatternEdgeKind::Mountain => Some(Color::rgba(220, 72, 60, 190)),
                        PatternEdgeKind::Valley => Some(Color::rgba(52, 128, 224, 190)),
                        PatternEdgeKind::Flat | PatternEdgeKind::Cut => None,
                    };
                    if let Some(color) = crease_col {
                        scene.edge_lines.push(DrawLine {
                            p0: a.screen,
                            p1: b.screen,
                            color,
                            width_px: 1.15,
                            style: LineStyle::Dashed,
                        });
                    }
                }
                continue;
            }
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
        for _ in 0..60 {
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

    #[test]
    fn hinge_fold_flattens_cube_coplanar_and_keeps_hinges_watertight() {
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

        let doc = ctrl.document();
        let mesh = doc.mesh.as_ref().expect("mesh");
        let pattern = doc.pattern.as_ref().expect("pattern");
        let step = ctrl.assembly_anim.current_step_info().expect("step 0");
        let island = &pattern.islands[step.island_idx];
        let active_pairs: BTreeSet<usize> = step.active_pair_ids.iter().copied().collect();
        let scale_inv = 1.0 / doc.config.scale.max(1e-6);

        let xforms_flat = compute_island_fold_transforms(
            mesh,
            island,
            &active_pairs,
            step.centroid_3d * scale_inv,
            0.0,
        );
        let verts = mesh.vertices();
        let faces = mesh.faces();

        // All unfolded faces must be coplanar (same unit normal) when fold_t == 0.0.
        let mut ref_normal: Option<Vec3> = None;
        for f in &island.faces {
            let xf = xforms_flat.get(&f.face_id).copied().expect("face xform");
            let n = xf.apply_vec(face_unit_normal(verts, faces[f.face_id]));
            if let Some(rn) = ref_normal {
                assert!(
                    (n.dot(rn) - 1.0).abs() < 1e-6,
                    "expected coplanar normal at fold_t=0.0, got dot={}",
                    n.dot(rn)
                );
            } else {
                ref_normal = Some(n);
            }
        }

        // Internal hinges must remain watertight during unfolding.
        let xforms_mid = compute_island_fold_transforms(
            mesh,
            island,
            &active_pairs,
            step.centroid_3d * scale_inv,
            0.5,
        );
        for e in &island.edges {
            if e.kind == PatternEdgeKind::Cut {
                continue;
            }
            let me = &mesh.edges()[e.mesh_edge_id];
            if let Some(fb) = me.face_b
                && let (Some(&xa), Some(&xb)) = (xforms_mid.get(&me.face_a), xforms_mid.get(&fb))
            {
                let d0 = (xa.apply_point(verts[me.v0]) - xb.apply_point(verts[me.v0])).length();
                let d1 = (xa.apply_point(verts[me.v1]) - xb.apply_point(verts[me.v1])).length();
                assert!(d0 < 1e-6 && d1 < 1e-6, "hinge gap detected: d0={d0}, d1={d1}");
            }
        }

        // Dashed crease lines should be emitted while the active part is still folding.
        ctrl.assembly_anim.progress = 0.0;
        let scene = ctrl.build_scene_3d_for_viewport(Rect2::new(0.0, 0.0, 800.0, 600.0));
        assert!(
            scene.edge_lines.iter().any(|l| l.style == LineStyle::Dashed),
            "expected dashed crease lines while folding"
        );
    }

    #[test]
    fn speed_pause_and_ghost_transparency_follow_controls() {
        let mut ctrl = AppController::default();
        let mut cfg = ctrl.document().config;
        cfg.strategy = UnfoldStrategy::Strips;
        ctrl.engine.execute(Command::UpdateConfig(cfg)).expect("strips");
        ctrl.mesh_generation = ctrl.mesh_generation.wrapping_add(1);
        ctrl.toggle_assembly_mode();
        ctrl.assembly_set_step(1);

        // 0.5x advances at exactly half the rate of 1.0x.
        ctrl.assembly_anim.speed = 0.5;
        ctrl.assembly_anim.progress = 0.0;
        assert!(ctrl.assembly_tick(0.05));
        let p_half = ctrl.assembly_anim.progress;

        ctrl.assembly_anim.speed = 1.0;
        ctrl.assembly_anim.progress = 0.0;
        assert!(ctrl.assembly_tick(0.05));
        let p_one = ctrl.assembly_anim.progress;
        assert!(
            ((p_half * 2.0) - p_one).abs() < 1e-6,
            "expected 0.5x progress ({p_half}) to be half of 1x ({p_one})"
        );

        // Pause freezes progress strictly.
        let frozen = ctrl.assembly_anim.progress;
        ctrl.assembly_toggle_pause();
        assert!(ctrl.assembly_anim.paused);
        assert!(!ctrl.assembly_tick(0.05));
        assert!((ctrl.assembly_anim.progress - frozen).abs() < 1e-6);

        // assembly_play() always resumes and never pauses even when called repeatedly.
        ctrl.assembly_play();
        assert!(!ctrl.assembly_anim.paused && ctrl.assembly_anim.playing);
        ctrl.assembly_play();
        assert!(!ctrl.assembly_anim.paused && ctrl.assembly_anim.playing);
        assert!(ctrl.assembly_tick(0.05));

        // Default view_3d.opacity is 1.0 (0% transparency -> opaque gray ghost faces).
        let vp = Rect2::new(0.0, 0.0, 800.0, 600.0);
        let step0_island = ctrl.assembly_anim.plan().expect("plan").steps[0].island_idx;
        let step0_faces: BTreeSet<usize> = ctrl.document().pattern.as_ref().expect("pat").islands
            [step0_island]
            .faces
            .iter()
            .map(|f| f.face_id)
            .collect();

        let scene_opaque = ctrl.build_scene_3d_for_viewport(vp);
        let ghost_opaque: Vec<_> = scene_opaque
            .triangles
            .iter()
            .filter(|t| step0_faces.contains(&t.face_id))
            .collect();
        assert_ne!(ghost_opaque.len(), 0);
        assert!(ghost_opaque.iter().all(|t| t.fill.a == 255));

        // At 50% transparency (opacity = 0.5), ghost alpha is ~128.
        ctrl.view_3d.opacity = 0.5;
        let scene_mid = ctrl.build_scene_3d_for_viewport(vp);
        let ghost_mid: Vec<_> = scene_mid
            .triangles
            .iter()
            .filter(|t| step0_faces.contains(&t.face_id))
            .collect();
        assert_ne!(ghost_mid.len(), 0);
        assert!(ghost_mid.iter().all(|t| t.fill.a == 128));

        // At 100% transparency (opacity = 0.0), ghost triangles are skipped.
        ctrl.view_3d.opacity = 0.0;
        let scene_hidden = ctrl.build_scene_3d_for_viewport(vp);
        assert!(
            scene_hidden
                .triangles
                .iter()
                .all(|t| !step0_faces.contains(&t.face_id))
        );
    }

    #[test]
    fn assembled_parts_keep_subtle_texture_on_front_and_white_underside() {
        let cube = foldcraft_core::primitives::textured_cube(40.0).expect("textured cube");
        let mut ctrl = AppController::default();
        ctrl.engine
            .execute(Command::LoadMesh {
                name: "TexCube".to_string(),
                mesh: cube,
            })
            .expect("load");
        let mut cfg = ctrl.document().config;
        cfg.strategy = UnfoldStrategy::Strips;
        ctrl.engine.execute(Command::UpdateConfig(cfg)).expect("strips");
        ctrl.engine.execute(Command::UnfoldAll).expect("unfold");
        ctrl.mesh_generation = ctrl.mesh_generation.wrapping_add(1);
        ctrl.fit_3d_camera();
        ctrl.toggle_assembly_mode();

        let step_count = ctrl.assembly_anim.plan().expect("plan").steps.len();
        if step_count < 2 {
            return;
        }
        ctrl.assembly_set_step(1);
        ctrl.assembly_anim.progress = 1.0;

        let step0_island = ctrl.assembly_anim.plan().expect("plan").steps[0].island_idx;
        let step0_faces: BTreeSet<usize> = ctrl.document().pattern.as_ref().expect("pat").islands
            [step0_island]
            .faces
            .iter()
            .map(|f| f.face_id)
            .collect();

        let vp = Rect2::new(0.0, 0.0, 800.0, 600.0);
        let scene = ctrl.build_scene_3d_for_viewport(vp);
        let mesh = ctrl.document().mesh.as_ref().expect("mesh");
        let verts = mesh.vertices();
        let faces = mesh.faces();
        let eye = ctrl.camera_3d.eye();

        let mut ghost_front_tex = 0usize;
        for tri in &scene.triangles {
            if !step0_faces.contains(&tri.face_id) {
                continue;
            }
            let [i0, i1, i2] = faces[tri.face_id];
            let normal = (verts[i1] - verts[i0]).cross(verts[i2] - verts[i0]);
            let center = (verts[i0] + verts[i1] + verts[i2]) * (1.0 / 3.0);
            if normal.dot(eye - center) > 0.0 {
                if tri.uvs.is_some() && tri.material_id.is_some() {
                    ghost_front_tex += 1;
                }
            } else {
                assert!(tri.uvs.is_none());
                assert!(tri.material_id.is_none());
            }
        }
        assert_ne!(ghost_front_tex, 0, "expected subtle textures on assembled front faces");
    }

    #[test]
    fn auto_camera_smoothly_focuses_step_and_yields_to_manual_override() {
        // Shortest-arc wrap across +-PI.
        let d = shortest_angle_delta(3.0, -3.0);
        assert!(d > 0.0 && d < 0.5, "expected short positive wrap, got {d}");

        let mut ctrl = AppController::default();
        assert!(!ctrl.assembly_anim.auto_camera);
        let mut cfg = ctrl.document().config;
        cfg.strategy = UnfoldStrategy::Strips;
        ctrl.engine.execute(Command::UpdateConfig(cfg)).expect("strips");
        ctrl.mesh_generation = ctrl.mesh_generation.wrapping_add(1);
        ctrl.toggle_assembly_mode();

        // When disabled, changing step does not queue a camera transition.
        ctrl.assembly_set_step(1);
        assert!(!ctrl.assembly_anim.has_camera_goal());

        // When enabled, focusing queues a goal and eases smoothly until settled.
        ctrl.assembly_anim.auto_camera = true;
        ctrl.assembly_set_step(1);
        assert!(ctrl.assembly_anim.has_camera_goal());
        let start_eye = ctrl.camera_3d.eye();
        assert!(ctrl.assembly_tick(0.05));
        let mid_eye = ctrl.camera_3d.eye();
        assert!((mid_eye - start_eye).length() > 1e-4, "camera should ease toward goal");
        for _ in 0..80 {
            ctrl.assembly_tick(0.05);
        }
        assert!(!ctrl.assembly_anim.has_camera_goal(), "camera should settle and clear goal");

        // Manual clear immediately cancels an in-flight transition.
        ctrl.assembly_set_step(0);
        assert!(ctrl.assembly_anim.has_camera_goal());
        ctrl.assembly_anim.clear_camera_goal();
        assert!(!ctrl.assembly_anim.has_camera_goal());
    }
}
