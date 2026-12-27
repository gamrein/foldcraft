use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::{
    ComponentBacking, ComponentUnfoldMode, CoreError, FlapPlacement, Mesh, UnfoldConfig,
    UnfoldedPattern, generate_flaps_and_pair_ids_with_scale,
    unfold_mesh_with_components_and_backing,
};

/// Principal 3D bounding-box axis used for physical millimeter sizing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScaleAxis {
    /// Model Z height (falls back to Y/X if flat).
    #[default]
    Height,
    /// Model X width.
    Width,
    /// Model Y depth.
    Depth,
}

impl ScaleAxis {
    pub const ALL: [Self; 3] = [Self::Height, Self::Width, Self::Depth];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Height => "Höhe (Z)",
            Self::Width => "Breite (X)",
            Self::Depth => "Tiefe (Y)",
        }
    }
}

/// Pure-data FoldCraft document holding the 3D source mesh (shared via `Arc` for O(1) Undo/Redo snapshots),
/// unfolding parameters, manual seam cuts & preferred joins, glue-flap overrides, CAD component modes & backings, and the 2D pattern.
#[derive(Debug, Clone, PartialEq)]
pub struct Document {
    pub name: String,
    pub mesh: Option<Arc<Mesh>>,
    pub config: UnfoldConfig,
    /// Mesh edges explicitly forced to remain cut.
    pub forced_cuts: BTreeSet<usize>,
    /// Mesh edges explicitly requested to remain joined (highest spanning-tree priority).
    pub preferred_joins: BTreeSet<usize>,
    /// Manual per-edge glue flap placement overrides.
    pub flap_overrides: BTreeMap<usize, FlapPlacement>,
    /// Optional per-component CAD unfolding mode (`Solid3D`, `FlatPlate`, `DoubleFoldPlate`, `RolledTube`).
    pub component_modes: BTreeMap<usize, ComponentUnfoldMode>,
    /// Optional per-component cardboard lamination backing (`Paper`, `Cardboard10`, `Cardboard15`, `Cardboard20`).
    pub component_backings: BTreeMap<usize, ComponentBacking>,
    pub pattern: Option<UnfoldedPattern>,
}

impl Default for Document {
    fn default() -> Self {
        Self::new("Untitled")
    }
}

impl Document {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            mesh: None,
            config: UnfoldConfig::default(),
            forced_cuts: BTreeSet::new(),
            preferred_joins: BTreeSet::new(),
            flap_overrides: BTreeMap::new(),
            component_modes: BTreeMap::new(),
            component_backings: BTreeMap::new(),
            pattern: None,
        }
    }

    /// Returns the active CAD unfolding mode for `component_id` (defaults to `Solid3D`).
    pub fn component_mode(&self, component_id: usize) -> ComponentUnfoldMode {
        self.component_modes
            .get(&component_id)
            .copied()
            .unwrap_or(ComponentUnfoldMode::Solid3D)
    }

    /// Returns the active cardboard lamination backing for `component_id` (defaults to `Paper`).
    pub fn component_backing(&self, component_id: usize) -> ComponentBacking {
        self.component_backings
            .get(&component_id)
            .copied()
            .unwrap_or(ComponentBacking::Paper)
    }

    /// Recomputes the full 2D pattern (unfold + glue flaps + multi-page packing).
    pub fn recompute_unfold(&mut self) -> Result<&UnfoldedPattern, CoreError> {
        let mesh = self.mesh.as_ref().ok_or(CoreError::NoMeshLoaded)?;
        let pattern = unfold_mesh_with_components_and_backing(
            mesh,
            &self.config,
            &self.forced_cuts,
            &self.preferred_joins,
            &self.flap_overrides,
            &self.component_modes,
            &self.component_backings,
        );
        self.pattern = Some(pattern);
        self.pattern.as_ref().ok_or(CoreError::NoMeshLoaded)
    }

    /// Regenerates glue flaps and pair IDs in place while preserving manual 2D island transforms.
    pub fn regenerate_flaps_in_place(&mut self) -> Result<(), CoreError> {
        let mesh = self.mesh.as_ref().ok_or(CoreError::NoMeshLoaded)?;
        let Some(pattern) = self.pattern.as_mut() else {
            self.recompute_unfold()?;
            return Ok(());
        };
        let flat_rad = self.config.flat_angle_threshold_deg.to_radians();
        generate_flaps_and_pair_ids_with_scale(
            mesh,
            &mut pattern.islands,
            &self.config.flaps,
            &self.flap_overrides,
            flat_rad,
            self.config.overlap_epsilon_mm,
            self.config.scale,
        );
        for island in &mut pattern.islands {
            island.recompute_local_bbox();
        }
        pattern.recompute_sheet_bbox();
        Ok(())
    }

    /// Computes a uniform scale factor so the chosen 3D dimension matches `target_mm`.
    pub fn scale_for_target_dimension(
        &self,
        axis: ScaleAxis,
        target_mm: f64,
    ) -> Result<f64, CoreError> {
        if !target_mm.is_finite() || target_mm <= 0.0 {
            return Err(CoreError::InvalidScale(target_mm));
        }
        let mesh = self.mesh.as_ref().ok_or(CoreError::NoMeshLoaded)?;
        let size = mesh.bbox().size();
        let primary = match axis {
            ScaleAxis::Height => size.z,
            ScaleAxis::Width => size.x,
            ScaleAxis::Depth => size.y,
        };
        let extent = if primary > 1e-9 {
            primary
        } else {
            size.z.max(size.y).max(size.x).max(1e-9)
        };
        Ok(target_mm / extent)
    }

    /// Convenience wrapper for `ScaleAxis::Height`.
    pub fn scale_for_target_height(&self, target_height_mm: f64) -> Result<f64, CoreError> {
        self.scale_for_target_dimension(ScaleAxis::Height, target_height_mm)
    }
}
