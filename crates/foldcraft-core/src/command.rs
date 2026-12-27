use foldcraft_math::{Transform2D, Vec2};

use crate::flaps::collect_cut_occurrences;
use crate::{
    CoreError, Document, FlapConfig, FlapPlacement, IslandFlapAction, Mesh, MultiFlapAction,
    ScaleAxis, UnfoldConfig, edge_sheet_outward_normal, find_edge_loop, find_seam_chain,
    pack_islands_shelf,
};

/// Metadata describing an engine command in the ArtCraft-style command registry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommandSpec {
    pub id: &'static str,
    pub label: &'static str,
    pub shortcut: Option<&'static str>,
    pub description: &'static str,
}

/// Static registry of all core engine commands (shared by GUI, CLI, and automation).
pub const COMMAND_REGISTRY: &[CommandSpec] = &[
    CommandSpec {
        id: "mesh.load",
        label: "Modell laden",
        shortcut: Some("Ctrl+O"),
        description: "Lädt ein 3D-Mesh in das Dokument",
    },
    CommandSpec {
        id: "unfold.all",
        label: "Neu abwickeln",
        shortcut: Some("Ctrl+U"),
        description: "Berechnet das 2D-Schnittmuster aus dem 3D-Modell neu",
    },
    CommandSpec {
        id: "unfold.config",
        label: "Einstellungen ändern",
        shortcut: None,
        description: "Ändert Abwicklungs-Strategie, Papierformat, Abstände oder Faltwinkel",
    },
    CommandSpec {
        id: "unfold.scale",
        label: "Maßstab setzen",
        shortcut: None,
        description: "Setzt den einheitlichen Maßstab (mm pro Modelleinheit)",
    },
    CommandSpec {
        id: "unfold.target_dimension",
        label: "Zielgröße setzen",
        shortcut: None,
        description: "Skaliert das Modell auf eine exakte Ziel-Höhe, -Breite oder -Tiefe in mm",
    },
    CommandSpec {
        id: "seam.toggle",
        label: "Schnitt / Verbindung umschalten",
        shortcut: None,
        description: "Trennt eine Faltkante (Cut) oder verbindet eine Schnittkante (Join)",
    },
    CommandSpec {
        id: "seam.toggle_loop",
        label: "Kanten-Schleife Cut/Join",
        shortcut: Some("Shift+Klick"),
        description: "Trennt oder verbindet eine komplette Kanten-Schleife (Ring/Streifen) in einem Schritt",
    },
    CommandSpec {
        id: "seam.reset",
        label: "Schnittnähte zurücksetzen",
        shortcut: None,
        description: "Entfernt alle manuellen Schnitte/Verbindungen und stellt Auto-Unfold wieder her",
    },
    CommandSpec {
        id: "flap.cycle",
        label: "Klebelasche umschalten",
        shortcut: None,
        description: "Schaltet die Klebelasche einer Schnittkante zwischen Seite A, Seite B und Aus um",
    },
    CommandSpec {
        id: "flap.cycle_chain",
        label: "Naht-Kette Laschen umschalten",
        shortcut: Some("Shift+Klick"),
        description: "Schaltet alle zusammenhängenden Klebelaschen entlang einer Naht gemeinsam um",
    },
    CommandSpec {
        id: "flap.multi_action",
        label: "Ausgewählte Laschen wechseln",
        shortcut: Some("Space"),
        description: "Wechselt, schaltet oder deaktiviert alle mehrfach ausgewählten Klebelaschen gemeinsam",
    },
    CommandSpec {
        id: "flap.island_action",
        label: "Insel-Laschen anpassen",
        shortcut: None,
        description: "Setzt alle Klebelaschen einer Insel (alle an/aus/umkehren/eine Seite)",
    },
    CommandSpec {
        id: "flap.config",
        label: "Klebelaschen-Stil ändern",
        shortcut: None,
        description: "Ändert Breite, Winkel, Stil oder Einseiten-Regel aller Klebelaschen",
    },
    CommandSpec {
        id: "flap.reset",
        label: "Klebelaschen zurücksetzen",
        shortcut: None,
        description: "Setzt alle manuellen Klebelaschen-Überschreibungen auf Automatik zurück",
    },
    CommandSpec {
        id: "island.move",
        label: "Insel verschieben",
        shortcut: None,
        description: "Verschiebt ein 2D-Bauteil auf dem Schnittbogen",
    },
    CommandSpec {
        id: "island.rotate",
        label: "Insel drehen",
        shortcut: None,
        description: "Dreht ein 2D-Bauteil um seinen Mittelpunkt",
    },
    CommandSpec {
        id: "island.set_transform",
        label: "Insel transformieren",
        shortcut: None,
        description: "Setzt Position und Drehung eines 2D-Bauteils",
    },
    CommandSpec {
        id: "island.align",
        label: "Streifen ausrichten",
        shortcut: None,
        description: "Richtet alle Inseln waagerecht an ihrer Längsachse aus und ordnet sie neu an",
    },
    CommandSpec {
        id: "island.auto_pack",
        label: "Inseln anordnen (Auto-Pack)",
        shortcut: None,
        description: "Ordnet alle 2D-Inseln inkl. Klebelaschen überlappungsfrei über Seiten an",
    },
    CommandSpec {
        id: "island.knife_cut",
        label: "Fläche manuell schneiden (Messer)",
        shortcut: Some("5"),
        description: "Schneidet zu große 2D-Flächen entlang einer freien Schnittlinie (inkl. 3D-Mesh, UVs & Klebelaschen)",
    },
    CommandSpec {
        id: "island.auto_split",
        label: "Auto-Split für Druckseite",
        shortcut: None,
        description: "Teilt übergroße Inseln automatisch so auf, dass jede Hälfte inkl. Klebelaschen auf eine Druckseite passt",
    },
];

/// Every state-mutating user or CLI action is represented as a typed `Command`.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum Command {
    /// Load a 3D mesh into the document and clear previous cuts/flaps/pattern.
    LoadMesh { name: String, mesh: Mesh },
    /// Run automatic unfolding with the current configuration, seams, and flaps.
    UnfoldAll,
    /// Update the unfolding configuration and re-unfold if a mesh is loaded.
    UpdateConfig(UnfoldConfig),
    /// Set uniform scale (mm per model unit) and re-unfold if a mesh is loaded.
    SetScale(f64),
    /// Set scale so the model's height matches `target_height_mm`, then re-unfold.
    SetTargetHeightMm(f64),
    /// Set scale so the model's chosen axis (`Height`/`Width`/`Depth`) matches `target_mm`.
    SetTargetDimension { axis: ScaleAxis, target_mm: f64 },
    /// Toggle a seam on a 3D mesh edge: joined edge -> Cut, cut interior edge -> Join.
    ToggleCutEdge(usize),
    /// Trace a 3D edge loop from `edge_id` and cut or join the entire loop atomically.
    ToggleEdgeLoop(usize),
    /// Clear all manual `forced_cuts` and `preferred_joins` and re-unfold.
    ResetSeams,
    /// Cycle glue flap placement (`Auto -> SideB -> None -> SideA`) for a cut edge in place.
    CycleEdgeFlap(usize),
    /// Cycle glue flap placement for the entire contiguous seam chain containing `edge_id`.
    CycleSeamChainFlaps(usize),
    /// Batch-update glue flaps for a multi-selected set of cut edge IDs in one atomic Undo step.
    ApplyMultiFlapAction {
        edge_ids: Vec<usize>,
        action: MultiFlapAction,
    },
    /// Batch-update all paired cut flaps belonging to `island_id` (all on/off/flip/one side).
    SetIslandFlaps {
        island_id: usize,
        action: IslandFlapAction,
    },
    /// Update global glue flap settings and regenerate flaps in place.
    UpdateFlapConfig(FlapConfig),
    /// Clear all per-edge manual flap overrides and regenerate flaps in place.
    ResetFlaps,
    /// Translate an unfolded 2D island by `delta_mm` on the sheet.
    MoveIsland { island_id: usize, delta_mm: Vec2 },
    /// Rotate an unfolded 2D island around its sheet-space center by `delta_rad` radians.
    RotateIsland { island_id: usize, delta_rad: f64 },
    /// Set an island's full 2D transform atomically (used when finishing a live drag).
    SetIslandTransform {
        island_id: usize,
        transform: Transform2D,
    },
    /// Set transforms for multiple selected islands in one atomic Undo/Redo step.
    SetIslandTransforms(Vec<(usize, Transform2D)>),
    /// Align every unfolded island horizontally along its longest axis, regenerate flaps, and re-pack.
    AlignIslands,
    /// Re-pack all unfolded islands (including glue flaps) across pages cleanly.
    AutoPackIslands,
    /// Set the minimum clearance between packed islands in millimeters and re-pack in place.
    SetIslandSpacing(f64),
    /// Manually slice 2D island face(s) along a sheet-space line segment, subdividing 3D/2D triangles & UVs cleanly.
    KnifeCut2D {
        start_mm: Vec2,
        end_mm: Vec2,
        island_id: Option<usize>,
    },
    /// Automatically bisect oversized island(s) until each piece fits on one printable page.
    AutoSplitForPage(Option<usize>),
    /// Set the CAD unfolding mode (`Solid3D`, `FlatPlate`, `DoubleFoldPlate`, `RolledTube`) for one named component.
    SetComponentMode {
        component_id: usize,
        mode: crate::ComponentUnfoldMode,
    },
    /// Set the cardboard lamination backing (`Paper`, `Cardboard10/15/20`) for one named component.
    SetComponentBacking {
        component_id: usize,
        backing: crate::ComponentBacking,
    },
    /// Automatically classify thin planar CAD components (`thickness <= max_thickness_mm`), rolled tubes, and cardboard backings.
    AutoDetectCadComponents { max_thickness_mm: f64 },
    /// Append `count` parametric hollow washer / spacer rings as FlatPlate components (auto-matched to cardboard backing).
    AddWasher {
        outer_diam_mm: f64,
        inner_diam_mm: f64,
        thickness_mm: f64,
        count: usize,
        segments: usize,
    },
}

impl Command {
    /// Stable command identifier matching `COMMAND_REGISTRY`.
    pub fn id(&self) -> &'static str {
        match self {
            Self::LoadMesh { .. } => "mesh.load",
            Self::UnfoldAll => "unfold.all",
            Self::UpdateConfig(_) => "unfold.config",
            Self::SetScale(_) => "unfold.scale",
            Self::SetTargetHeightMm(_) | Self::SetTargetDimension { .. } => {
                "unfold.target_dimension"
            }
            Self::ToggleCutEdge(_) => "seam.toggle",
            Self::ToggleEdgeLoop(_) => "seam.toggle_loop",
            Self::ResetSeams => "seam.reset",
            Self::CycleEdgeFlap(_) => "flap.cycle",
            Self::CycleSeamChainFlaps(_) => "flap.cycle_chain",
            Self::ApplyMultiFlapAction { .. } => "flap.multi_action",
            Self::SetIslandFlaps { .. } => "flap.island_action",
            Self::UpdateFlapConfig(_) => "flap.config",
            Self::ResetFlaps => "flap.reset",
            Self::MoveIsland { .. } => "island.move",
            Self::RotateIsland { .. } => "island.rotate",
            Self::SetIslandTransform { .. } | Self::SetIslandTransforms(_) => {
                "island.set_transform"
            }
            Self::AlignIslands => "island.align",
            Self::AutoPackIslands => "island.auto_pack",
            Self::SetIslandSpacing(_) => "island.spacing",
            Self::KnifeCut2D { .. } => "island.knife_cut",
            Self::AutoSplitForPage(_) => "island.auto_split",
            Self::SetComponentMode { .. } => "cad.component_mode",
            Self::SetComponentBacking { .. } => "cad.component_backing",
            Self::AutoDetectCadComponents { .. } => "cad.auto_detect_plates",
            Self::AddWasher { .. } => "cad.add_washer",
        }
    }

    /// Human-readable label shown in undo/redo history and CLI logs.
    pub fn label(&self) -> &'static str {
        match self {
            Self::LoadMesh { .. } => "Modell laden",
            Self::UnfoldAll => "Neu abwickeln",
            Self::UpdateConfig(_) => "Einstellungen ändern",
            Self::SetScale(_) => "Maßstab setzen",
            Self::SetTargetHeightMm(_) | Self::SetTargetDimension { .. } => "Zielgröße setzen",
            Self::ToggleCutEdge(_) => "Cut / Join Naht",
            Self::ToggleEdgeLoop(_) => "Kanten-Schleife Cut/Join",
            Self::ResetSeams => "Nähte zurücksetzen",
            Self::CycleEdgeFlap(_) => "Klebelasche umschalten",
            Self::CycleSeamChainFlaps(_) => "Naht-Kette Laschen",
            Self::ApplyMultiFlapAction { .. } => "Ausgewählte Laschen",
            Self::SetIslandFlaps { .. } => "Insel-Laschen anpassen",
            Self::UpdateFlapConfig(_) => "Klebelaschen-Stil",
            Self::ResetFlaps => "Laschen zurücksetzen",
            Self::MoveIsland { .. } => "Insel verschieben",
            Self::RotateIsland { .. } => "Insel drehen",
            Self::SetIslandTransform { .. } => "Insel platzieren",
            Self::SetIslandTransforms(_) => "Inseln platzieren",
            Self::AlignIslands => "Streifen ausrichten",
            Self::AutoPackIslands => "Inseln anordnen",
            Self::SetIslandSpacing(_) => "Insel-Abstand",
            Self::KnifeCut2D { .. } => "Fläche schneiden",
            Self::AutoSplitForPage(_) => "Auto-Split für Seite",
            Self::SetComponentMode { .. } => "Komponenten-Modus",
            Self::SetComponentBacking { .. } => "Karton-Träger",
            Self::AutoDetectCadComponents { .. } => "CAD-Teile erkennen",
            Self::AddWasher { .. } => "Unterlegscheibe hinzufügen",
        }
    }
}

/// Maximum number of Undo snapshots retained in memory (older entries are dropped automatically).
const MAX_UNDO_STEPS: usize = 80;

/// Entry stored in the command engine's undo/redo history.
#[derive(Debug, Clone)]
pub struct CommandRecord {
    pub id: &'static str,
    pub label: &'static str,
    previous_state: Document,
    previous_revision: u64,
}

/// Engine-first state controller providing deterministic execution, dirty tracking, and bounded Undo/Redo.
#[derive(Debug, Clone, Default)]
pub struct CommandEngine {
    document: Document,
    undo_stack: Vec<CommandRecord>,
    redo_stack: Vec<CommandRecord>,
    revision: u64,
    saved_revision: u64,
}

impl CommandEngine {
    pub fn new(document: Document) -> Self {
        Self {
            document,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            revision: 0,
            saved_revision: 0,
        }
    }

    pub fn document(&self) -> &Document {
        &self.document
    }

    /// Sets `config.scale` directly without triggering an automatic unfold (used on 1:1 mm CAD import).
    pub fn set_scale_without_unfold(&mut self, scale: f64) {
        if scale.is_finite() && scale > 0.0 {
            self.document.config.scale = scale;
        }
    }

    /// Current monotonically incremented document revision counter.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Returns `true` if the document has unsaved modifications since the last `mark_saved()`.
    pub fn is_dirty(&self) -> bool {
        self.revision != self.saved_revision
    }

    /// Marks the current document revision as cleanly saved (clears the dirty indicator).
    pub fn mark_saved(&mut self) {
        self.saved_revision = self.revision;
    }

    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    pub fn undo_labels(&self) -> Vec<&'static str> {
        self.undo_stack.iter().map(|r| r.label).collect()
    }

    pub fn redo_labels(&self) -> Vec<&'static str> {
        self.redo_stack.iter().rev().map(|r| r.label).collect()
    }

    /// Executes a command atomically; if it fails, the document remains untouched.
    pub fn execute(&mut self, cmd: Command) -> Result<(), CoreError> {
        let id = cmd.id();
        let label = cmd.label();
        let mut next = self.document.clone();
        apply_command(&mut next, cmd)?;

        let prev_rev = self.revision;
        self.revision = self.revision.wrapping_add(1);
        let previous = std::mem::replace(&mut self.document, next);
        self.undo_stack.push(CommandRecord {
            id,
            label,
            previous_state: previous,
            previous_revision: prev_rev,
        });
        if self.undo_stack.len() > MAX_UNDO_STEPS {
            let drop_count = self.undo_stack.len() - MAX_UNDO_STEPS;
            self.undo_stack.drain(0..drop_count);
        }
        self.redo_stack.clear();
        Ok(())
    }

    pub fn undo(&mut self) -> Result<&'static str, CoreError> {
        let record = self.undo_stack.pop().ok_or(CoreError::NothingToUndo)?;
        let cur_rev = self.revision;
        self.revision = record.previous_revision;
        let current = std::mem::replace(&mut self.document, record.previous_state);
        self.redo_stack.push(CommandRecord {
            id: record.id,
            label: record.label,
            previous_state: current,
            previous_revision: cur_rev,
        });
        Ok(record.label)
    }

    pub fn redo(&mut self) -> Result<&'static str, CoreError> {
        let record = self.redo_stack.pop().ok_or(CoreError::NothingToRedo)?;
        let cur_rev = self.revision;
        self.revision = record.previous_revision;
        let current = std::mem::replace(&mut self.document, record.previous_state);
        self.undo_stack.push(CommandRecord {
            id: record.id,
            label: record.label,
            previous_state: current,
            previous_revision: cur_rev,
        });
        Ok(record.label)
    }

    pub fn undo_to(&mut self, target_undo_len: usize) {
        while self.undo_stack.len() > target_undo_len {
            if self.undo().is_err() {
                break;
            }
        }
    }

    pub fn redo_steps(&mut self, steps: usize) {
        for _ in 0..steps {
            if self.redo().is_err() {
                break;
            }
        }
    }
}

#[allow(clippy::too_many_lines)]
fn apply_command(doc: &mut Document, cmd: Command) -> Result<(), CoreError> {
    match cmd {
        Command::LoadMesh { name, mesh } => {
            doc.name = name;
            doc.mesh = Some(std::sync::Arc::new(mesh));
            doc.forced_cuts.clear();
            doc.preferred_joins.clear();
            doc.flap_overrides.clear();
            doc.component_modes.clear();
            doc.pattern = None;
            Ok(())
        }
        Command::UnfoldAll => {
            doc.recompute_unfold()?;
            Ok(())
        }
        Command::UpdateConfig(cfg) => {
            if !cfg.scale.is_finite() || cfg.scale <= 0.0 {
                return Err(CoreError::InvalidScale(cfg.scale));
            }
            doc.config = cfg;
            if doc.mesh.is_some() {
                doc.recompute_unfold()?;
            }
            Ok(())
        }
        Command::SetScale(scale) => {
            if !scale.is_finite() || scale <= 0.0 {
                return Err(CoreError::InvalidScale(scale));
            }
            doc.config.scale = scale;
            if doc.mesh.is_some() {
                doc.recompute_unfold()?;
            }
            Ok(())
        }
        Command::SetTargetHeightMm(target_height_mm) => {
            let scale = doc.scale_for_target_height(target_height_mm)?;
            doc.config.scale = scale;
            doc.recompute_unfold()?;
            Ok(())
        }
        Command::SetTargetDimension { axis, target_mm } => {
            let scale = doc.scale_for_target_dimension(axis, target_mm)?;
            doc.config.scale = scale;
            doc.recompute_unfold()?;
            Ok(())
        }
        Command::ToggleCutEdge(edge_id) => apply_toggle_cut_edge(doc, edge_id),
        Command::ToggleEdgeLoop(edge_id) => apply_toggle_edge_loop(doc, edge_id),
        Command::ResetSeams => {
            doc.forced_cuts.clear();
            doc.preferred_joins.clear();
            if doc.mesh.is_some() {
                doc.recompute_unfold()?;
            }
            Ok(())
        }
        Command::CycleEdgeFlap(edge_id) => apply_cycle_edge_flap(doc, edge_id),
        Command::CycleSeamChainFlaps(edge_id) => apply_cycle_seam_chain_flaps(doc, edge_id),
        Command::ApplyMultiFlapAction { edge_ids, action } => {
            apply_multi_flap_action(doc, &edge_ids, action)
        }
        Command::SetIslandFlaps { island_id, action } => {
            apply_island_flap_action(doc, island_id, action)
        }
        Command::UpdateFlapConfig(flap_cfg) => {
            doc.config.flaps = flap_cfg;
            if doc.mesh.is_some() {
                doc.regenerate_flaps_in_place()?;
            }
            Ok(())
        }
        Command::ResetFlaps => {
            doc.flap_overrides.clear();
            if doc.mesh.is_some() {
                doc.regenerate_flaps_in_place()?;
            }
            Ok(())
        }
        Command::MoveIsland {
            island_id,
            delta_mm,
        } => mutate_island(doc, island_id, |island| {
            island.transform.translation += delta_mm;
        }),
        Command::RotateIsland {
            island_id,
            delta_rad,
        } => mutate_island(doc, island_id, |island| {
            island.rotate_around_center(delta_rad);
        }),
        Command::SetIslandTransform {
            island_id,
            transform,
        } => mutate_island(doc, island_id, |island| {
            island.transform = transform;
        }),
        Command::SetIslandTransforms(transforms) => {
            let pattern = doc.pattern.as_mut().ok_or(CoreError::NoMeshLoaded)?;
            let count = pattern.islands.len();
            for (island_id, transform) in transforms {
                let island = pattern
                    .islands
                    .iter_mut()
                    .find(|i| i.id == island_id)
                    .ok_or(CoreError::InvalidIslandIndex {
                        island_id,
                        island_count: count,
                    })?;
                island.transform = transform;
            }
            pattern.recompute_sheet_bbox();
            Ok(())
        }
        Command::AlignIslands => {
            let cfg = doc.config;
            let pattern = doc.pattern.as_mut().ok_or(CoreError::NoMeshLoaded)?;
            for island in &mut pattern.islands {
                island.align_to_longest_axis();
                island.transform = Transform2D::IDENTITY;
            }
            doc.regenerate_flaps_in_place()?;
            if let Some(pat) = doc.pattern.as_mut() {
                for island in &mut pat.islands {
                    island.normalize_local_origin();
                }
                pack_islands_shelf(&mut pat.islands, &cfg);
                pat.recompute_sheet_bbox();
            }
            Ok(())
        }
        Command::AutoPackIslands => {
            let cfg = doc.config;
            let pattern = doc.pattern.as_mut().ok_or(CoreError::NoMeshLoaded)?;
            pack_islands_shelf(&mut pattern.islands, &cfg);
            pattern.recompute_sheet_bbox();
            Ok(())
        }
        Command::SetIslandSpacing(spacing_mm) => {
            if !spacing_mm.is_finite() {
                return Err(CoreError::InvalidScale(spacing_mm));
            }
            doc.config.island_spacing_mm = spacing_mm.clamp(0.0, 50.0);
            let cfg = doc.config;
            if let Some(pattern) = doc.pattern.as_mut() {
                pack_islands_shelf(&mut pattern.islands, &cfg);
                pattern.recompute_sheet_bbox();
            }
            Ok(())
        }
        Command::KnifeCut2D {
            start_mm,
            end_mm,
            island_id,
        } => {
            let mesh = doc.mesh.as_ref().ok_or(CoreError::NoMeshLoaded)?;
            let pattern = doc.pattern.as_ref().ok_or(CoreError::NoMeshLoaded)?;
            let Some(res) = crate::apply_knife_cut_2d(
                mesh,
                pattern,
                &doc.config,
                &doc.forced_cuts,
                &doc.preferred_joins,
                &doc.flap_overrides,
                start_mm,
                end_mm,
                island_id,
            )?
            else {
                return Err(CoreError::NoCutIntersection);
            };
            doc.mesh = Some(std::sync::Arc::new(res.mesh));
            doc.pattern = Some(res.pattern);
            doc.forced_cuts = res.forced_cuts;
            doc.preferred_joins = res.preferred_joins;
            doc.flap_overrides = res.flap_overrides;
            Ok(())
        }
        Command::AutoSplitForPage(only_island_id) => {
            let mesh = doc.mesh.as_ref().ok_or(CoreError::NoMeshLoaded)?;
            let pattern = doc.pattern.as_ref().ok_or(CoreError::NoMeshLoaded)?;
            let Some((res, _cuts)) = crate::auto_split_oversized_islands_for_page(
                mesh,
                pattern,
                &doc.config,
                &doc.forced_cuts,
                &doc.preferred_joins,
                &doc.flap_overrides,
                only_island_id,
            )?
            else {
                return Err(CoreError::NoCutIntersection);
            };
            doc.mesh = Some(std::sync::Arc::new(res.mesh));
            doc.pattern = Some(res.pattern);
            doc.forced_cuts = res.forced_cuts;
            doc.preferred_joins = res.preferred_joins;
            doc.flap_overrides = res.flap_overrides;
            Ok(())
        }
        Command::SetComponentMode { component_id, mode } => {
            if mode == crate::ComponentUnfoldMode::Solid3D {
                doc.component_modes.remove(&component_id);
            } else {
                doc.component_modes.insert(component_id, mode);
            }
            if doc.pattern.is_some() {
                doc.recompute_unfold()?;
            }
            Ok(())
        }
        Command::SetComponentBacking {
            component_id,
            backing,
        } => {
            if backing == crate::ComponentBacking::Paper {
                doc.component_backings.remove(&component_id);
            } else {
                doc.component_backings.insert(component_id, backing);
            }
            if doc.pattern.is_some() {
                doc.recompute_unfold()?;
            }
            Ok(())
        }
        Command::AutoDetectCadComponents { max_thickness_mm } => {
            let mesh = doc.mesh.as_ref().ok_or(CoreError::NoMeshLoaded)?;
            doc.component_modes =
                crate::detect_thin_plate_components(mesh, doc.config.scale, max_thickness_mm);
            doc.component_backings =
                crate::detect_cad_component_backings(mesh, doc.config.scale, &doc.component_modes);
            if doc.pattern.is_some() {
                doc.recompute_unfold()?;
            }
            Ok(())
        }
        Command::AddWasher {
            outer_diam_mm,
            inner_diam_mm,
            thickness_mm,
            count,
            segments,
        } => {
            let count = count.clamp(1, 24);
            let scale = doc.config.scale.max(1e-6);
            let r_out_mm = (outer_diam_mm * 0.5).max(1.5);
            let thick_mm = thickness_mm.clamp(0.2, 10.0);
            let backing = if thick_mm >= 1.8 {
                crate::ComponentBacking::Cardboard20
            } else if thick_mm >= 1.3 {
                crate::ComponentBacking::Cardboard15
            } else if thick_mm >= 0.8 {
                crate::ComponentBacking::Cardboard10
            } else {
                crate::ComponentBacking::Paper
            };
            let proto = crate::primitives::washer_ring(
                outer_diam_mm / scale,
                inner_diam_mm / scale,
                thick_mm / scale,
                segments,
            )?;

            let (mut verts, mut faces, mut mats, mut fmats, mut fuvs, mut comps, mut fcomps, base_x) =
                if let Some(existing) = doc.mesh.as_ref() {
                    let bb = existing.bbox();
                    let bx = bb.max.x + (r_out_mm + 4.0) / scale;
                    let f_len = existing.faces().len();
                    (
                        existing.vertices().to_vec(),
                        existing.faces().to_vec(),
                        existing.materials().to_vec(),
                        (0..f_len).map(|i| existing.face_material_index(i)).collect(),
                        (0..f_len).map(|i| existing.face_uvs(i)).collect(),
                        existing.components().to_vec(),
                        (0..f_len).map(|i| existing.face_component_index(i)).collect(),
                        bx,
                    )
                } else {
                    (
                        Vec::new(),
                        Vec::new(),
                        Vec::new(),
                        Vec::new(),
                        Vec::new(),
                        Vec::new(),
                        Vec::new(),
                        0.0,
                    )
                };

            let step_x = (r_out_mm * 2.0 + 4.0) / scale;
            let base_name = proto
                .components()
                .first()
                .cloned()
                .unwrap_or_else(|| "Distanzscheibe".to_string());
            let mut new_cids = Vec::with_capacity(count);
            for k in 0..count {
                let offset = foldcraft_math::Vec3::new(base_x + (k as f64) * step_x, 0.0, 0.0);
                let cid = comps.len();
                let label = if count == 1 {
                    format!("{base_name}_{}", cid + 1)
                } else {
                    format!("{base_name}_{}", k + 1)
                };
                comps.push(label);
                new_cids.push(cid);

                let v_base = verts.len();
                for &v in proto.vertices() {
                    verts.push(v + offset);
                }
                for &tri in proto.faces() {
                    faces.push([v_base + tri[0], v_base + tri[1], v_base + tri[2]]);
                    fmats.push(None);
                    fuvs.push(None);
                    fcomps.push(Some(cid));
                }
            }

            if mats.is_empty() && !fmats.is_empty() {
                mats.shrink_to_fit();
            }
            let combined = crate::Mesh::from_indexed_full(
                verts, faces, mats, &fmats, &fuvs, &[], comps, &fcomps,
            )?;
            doc.mesh = Some(std::sync::Arc::new(combined));
            for cid in new_cids {
                doc.component_modes
                    .insert(cid, crate::ComponentUnfoldMode::FlatPlate);
                if backing != crate::ComponentBacking::Paper {
                    doc.component_backings.insert(cid, backing);
                }
            }
            doc.recompute_unfold()?;
            Ok(())
        }
    }
}

fn apply_toggle_cut_edge(doc: &mut Document, edge_id: usize) -> Result<(), CoreError> {
    let mesh = doc.mesh.as_ref().ok_or(CoreError::NoMeshLoaded)?;
    let edge_count = mesh.edges().len();
    let edge = mesh
        .edges()
        .get(edge_id)
        .ok_or(CoreError::InvalidEdgeIndex {
            edge_id,
            edge_count,
        })?;

    if edge.is_boundary() {
        return Ok(());
    }

    let currently_joined = doc
        .pattern
        .as_ref()
        .is_some_and(|pat| pat.joined_edges.contains(&edge_id));

    if currently_joined {
        doc.preferred_joins.remove(&edge_id);
        doc.forced_cuts.insert(edge_id);
    } else {
        doc.forced_cuts.remove(&edge_id);
        doc.preferred_joins.insert(edge_id);
    }

    if doc.pattern.is_none() {
        doc.recompute_unfold()?;
        return Ok(());
    }

    let flat_rad = doc.config.flat_angle_threshold_deg.to_radians();
    let config = doc.config;
    if let (Some(mesh), Some(pattern)) = (doc.mesh.as_ref(), doc.pattern.as_mut()) {
        if currently_joined {
            crate::apply_local_cut_edge(pattern, mesh, edge_id, flat_rad);
        } else {
            crate::apply_local_join_edge(
                pattern,
                mesh,
                edge_id,
                &config,
                &doc.forced_cuts,
                &doc.preferred_joins,
            );
        }
    }
    doc.regenerate_flaps_in_place()?;
    Ok(())
}

fn apply_toggle_edge_loop(doc: &mut Document, edge_id: usize) -> Result<(), CoreError> {
    let mesh = doc.mesh.as_ref().ok_or(CoreError::NoMeshLoaded)?;
    let edge_count = mesh.edges().len();
    let edge = mesh
        .edges()
        .get(edge_id)
        .ok_or(CoreError::InvalidEdgeIndex {
            edge_id,
            edge_count,
        })?;
    if edge.is_boundary() {
        return Ok(());
    }

    let flat_rad = doc.config.flat_angle_threshold_deg.to_radians();
    let loop_edges = find_edge_loop(mesh, edge_id, flat_rad);
    let currently_joined = doc
        .pattern
        .as_ref()
        .is_some_and(|pat| pat.joined_edges.contains(&edge_id));

    for &eid in &loop_edges {
        if currently_joined {
            doc.preferred_joins.remove(&eid);
            doc.forced_cuts.insert(eid);
        } else {
            doc.forced_cuts.remove(&eid);
            doc.preferred_joins.insert(eid);
        }
    }

    if doc.pattern.is_none() {
        doc.recompute_unfold()?;
        return Ok(());
    }

    let config = doc.config;
    if let (Some(mesh), Some(pattern)) = (doc.mesh.as_ref(), doc.pattern.as_mut()) {
        for eid in loop_edges {
            if currently_joined {
                crate::apply_local_cut_edge(pattern, mesh, eid, flat_rad);
            } else {
                crate::apply_local_join_edge(
                    pattern,
                    mesh,
                    eid,
                    &config,
                    &doc.forced_cuts,
                    &doc.preferred_joins,
                );
            }
        }
    }
    doc.regenerate_flaps_in_place()?;
    Ok(())
}

fn apply_cycle_edge_flap(doc: &mut Document, edge_id: usize) -> Result<(), CoreError> {
    let mesh = doc.mesh.as_ref().ok_or(CoreError::NoMeshLoaded)?;
    let edge_count = mesh.edges().len();
    if edge_id >= edge_count {
        return Err(CoreError::InvalidEdgeIndex {
            edge_id,
            edge_count,
        });
    }
    let (is_paired, has_flap_now) = doc.pattern.as_ref().map_or((true, false), |pat| {
        let mut paired = false;
        let mut flapped = false;
        for isl in &pat.islands {
            for e in &isl.edges {
                if e.mesh_edge_id == edge_id && e.kind == crate::PatternEdgeKind::Cut {
                    if e.pair_id.is_some() {
                        paired = true;
                    }
                    if e.has_flap {
                        flapped = true;
                    }
                }
            }
        }
        (paired, flapped)
    });

    if !is_paired {
        let next = if has_flap_now {
            FlapPlacement::None
        } else {
            FlapPlacement::SideA
        };
        doc.flap_overrides.insert(edge_id, next);
        doc.regenerate_flaps_in_place()?;
        return Ok(());
    }

    let current = doc
        .flap_overrides
        .get(&edge_id)
        .copied()
        .unwrap_or(FlapPlacement::Auto);
    let next = current.next_cycle();
    if next == FlapPlacement::Auto {
        doc.flap_overrides.remove(&edge_id);
    } else {
        doc.flap_overrides.insert(edge_id, next);
    }
    doc.regenerate_flaps_in_place()?;
    Ok(())
}

fn apply_cycle_seam_chain_flaps(doc: &mut Document, edge_id: usize) -> Result<(), CoreError> {
    let mesh = doc.mesh.as_ref().ok_or(CoreError::NoMeshLoaded)?;
    let edge_count = mesh.edges().len();
    if edge_id >= edge_count {
        return Err(CoreError::InvalidEdgeIndex {
            edge_id,
            edge_count,
        });
    }
    let Some(pattern) = doc.pattern.as_ref() else {
        return Err(CoreError::NoMeshLoaded);
    };
    let chain = find_seam_chain(&pattern.islands, edge_id);
    let current = doc
        .flap_overrides
        .get(&edge_id)
        .copied()
        .unwrap_or(FlapPlacement::Auto);
    let next = current.next_cycle();

    for eid in chain {
        if next == FlapPlacement::Auto {
            doc.flap_overrides.remove(&eid);
        } else {
            doc.flap_overrides.insert(eid, next);
        }
    }
    doc.regenerate_flaps_in_place()?;
    Ok(())
}

fn apply_multi_flap_action(
    doc: &mut Document,
    edge_ids: &[usize],
    action: MultiFlapAction,
) -> Result<(), CoreError> {
    let mesh = doc.mesh.as_ref().ok_or(CoreError::NoMeshLoaded)?;
    let edge_count = mesh.edges().len();
    let Some(pattern) = doc.pattern.as_ref() else {
        return Err(CoreError::NoMeshLoaded);
    };
    let cut_occurrences = collect_cut_occurrences(&pattern.islands);

    let mut updates: Vec<(usize, FlapPlacement)> = Vec::with_capacity(edge_ids.len());
    for &eid in edge_ids {
        if eid >= edge_count {
            continue;
        }
        let Some(occs) = cut_occurrences.get(&eid) else {
            continue;
        };
        if occs.len() != 2 {
            continue;
        }
        let has_a = pattern.islands[occs[0].0].edges[occs[0].1].has_flap;

        let desired = match action {
            MultiFlapAction::SwapSide => {
                if has_a {
                    FlapPlacement::SideB
                } else {
                    FlapPlacement::SideA
                }
            }
            MultiFlapAction::Cycle => {
                let current = doc
                    .flap_overrides
                    .get(&eid)
                    .copied()
                    .unwrap_or(FlapPlacement::Auto);
                current.next_cycle()
            }
            MultiFlapAction::TurnOff => FlapPlacement::None,
            MultiFlapAction::ResetAuto => FlapPlacement::Auto,
        };
        updates.push((eid, desired));
    }

    for (eid, placement) in updates {
        if placement == FlapPlacement::Auto {
            doc.flap_overrides.remove(&eid);
        } else {
            doc.flap_overrides.insert(eid, placement);
        }
    }
    doc.regenerate_flaps_in_place()?;
    Ok(())
}

fn apply_island_flap_action(
    doc: &mut Document,
    island_id: usize,
    action: IslandFlapAction,
) -> Result<(), CoreError> {
    let Some(pattern) = doc.pattern.as_ref() else {
        return Err(CoreError::NoMeshLoaded);
    };
    let island_count = pattern.islands.len();
    if island_id >= island_count {
        return Err(CoreError::InvalidIslandIndex {
            island_id,
            island_count,
        });
    }

    let cut_occurrences = collect_cut_occurrences(&pattern.islands);
    let island = &pattern.islands[island_id];

    // Collect desired overrides for every paired cut edge touching `island_id`.
    let mut updates: Vec<(usize, FlapPlacement)> = Vec::new();
    for (edge_idx, edge) in island.edges.iter().enumerate() {
        if edge.kind != crate::PatternEdgeKind::Cut {
            continue;
        }
        let Some(occs) = cut_occurrences.get(&edge.mesh_edge_id) else {
            continue;
        };
        if occs.len() != 2 {
            continue;
        }
        // Determine which placement (`SideA` or `SideB`) corresponds to THIS island edge.
        let this_is_side_a = occs[0] == (island_id, edge_idx);
        let this_side = if this_is_side_a {
            FlapPlacement::SideA
        } else {
            FlapPlacement::SideB
        };
        let other_side = if this_is_side_a {
            FlapPlacement::SideB
        } else {
            FlapPlacement::SideA
        };

        let is_self_seam = occs[0].0 == occs[1].0;
        let normal = edge_sheet_outward_normal(island, edge_idx).unwrap_or(Vec2::ZERO);

        let desired = match action {
            IslandFlapAction::AllOn => {
                if is_self_seam && !this_is_side_a {
                    continue;
                }
                this_side
            }
            IslandFlapAction::AllOff => {
                if is_self_seam {
                    FlapPlacement::None
                } else {
                    other_side
                }
            }
            IslandFlapAction::FlipAll => {
                if is_self_seam && !this_is_side_a {
                    continue;
                }
                if edge.has_flap { other_side } else { this_side }
            }
            IslandFlapAction::OnlyTop => {
                if normal.y < -0.25 {
                    this_side
                } else if is_self_seam {
                    continue;
                } else {
                    other_side
                }
            }
            IslandFlapAction::OnlyBottom => {
                if normal.y > 0.25 {
                    this_side
                } else if is_self_seam {
                    continue;
                } else {
                    other_side
                }
            }
            IslandFlapAction::OnlyLeft => {
                if normal.x < -0.25 {
                    this_side
                } else if is_self_seam {
                    continue;
                } else {
                    other_side
                }
            }
            IslandFlapAction::OnlyRight => {
                if normal.x > 0.25 {
                    this_side
                } else if is_self_seam {
                    continue;
                } else {
                    other_side
                }
            }
        };
        updates.push((edge.mesh_edge_id, desired));
    }

    for (eid, placement) in updates {
        doc.flap_overrides.insert(eid, placement);
    }
    doc.regenerate_flaps_in_place()?;
    Ok(())
}

fn mutate_island(
    doc: &mut Document,
    island_id: usize,
    edit: impl FnOnce(&mut crate::UnfoldedIsland),
) -> Result<(), CoreError> {
    let pattern = doc.pattern.as_mut().ok_or(CoreError::NoMeshLoaded)?;
    let island_count = pattern.islands.len();
    let island = pattern
        .islands
        .get_mut(island_id)
        .ok_or(CoreError::InvalidIslandIndex {
            island_id,
            island_count,
        })?;
    edit(island);
    pattern.recompute_sheet_bbox();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives;
    use foldcraft_math::triangle_area_2d;

    fn assert_isometric_and_overlap_free(mesh: &Mesh, doc: &Document) {
        let pattern = doc.pattern.as_ref().expect("pattern must exist");
        assert_eq!(
            pattern.total_face_count(),
            mesh.faces().len(),
            "every 3D face must appear exactly once in 2D"
        );
        let scale = doc.config.scale;
        for island in &pattern.islands {
            assert!(
                !island.has_internal_overlap(doc.config.overlap_epsilon_mm),
                "island {} has internal overlapping triangles",
                island.id
            );
            for uf in &island.faces {
                let [p0, p1, p2] = mesh.face_positions(uf.face_id).expect("valid face");
                let [q0, q1, q2] = uf.vertices_2d;
                assert!((q0.distance(q1) - p0.distance(p1) * scale).abs() < 1e-6);
                assert!((q1.distance(q2) - p1.distance(p2) * scale).abs() < 1e-6);
                assert!((q2.distance(q0) - p2.distance(p0) * scale).abs() < 1e-6);
                assert!(triangle_area_2d(q0, q1, q2) > 0.0);
            }
        }
    }

    #[test]
    fn cube_generates_exactly_one_flap_per_cut_pair_and_matching_pair_ids() {
        let cube = primitives::cube(40.0).expect("cube builds");
        let mut engine = CommandEngine::default();
        engine
            .execute(Command::LoadMesh {
                name: "Cube".to_string(),
                mesh: cube.clone(),
            })
            .expect("load cube");
        engine.execute(Command::UnfoldAll).expect("unfold cube");

        let pattern = engine.document().pattern.as_ref().expect("pattern");
        assert_eq!(pattern.islands.len(), 1);
        assert_isometric_and_overlap_free(&cube, engine.document());

        // A cube has 18 edges (12 mountain + 6 flat), spanning tree joins 11 -> 7 cut pairs!
        assert_eq!(pattern.cut_edges.len(), 7);
        assert_eq!(
            pattern.total_flap_count(),
            7,
            "every cut seam pair on a 40mm cube should receive exactly 1 collision-free flap"
        );

        // Verify every cut edge pair_id appears on exactly 2 edges
        let mut pair_counts = std::collections::BTreeMap::<usize, usize>::new();
        for edge in &pattern.islands[0].edges {
            if let Some(pid) = edge.pair_id {
                *pair_counts.entry(pid).or_default() += 1;
            }
        }
        assert_eq!(pair_counts.len(), 7);
        assert!(pair_counts.values().all(|&c| c == 2));
    }

    #[test]
    fn cycling_edge_flap_toggles_side_and_off_with_undo() {
        let cube = primitives::cube(40.0).expect("cube");
        let mut engine = CommandEngine::default();
        engine
            .execute(Command::LoadMesh {
                name: "Cube".to_string(),
                mesh: cube,
            })
            .expect("load");
        engine.execute(Command::UnfoldAll).expect("unfold");

        let cut_eid = *engine
            .document()
            .pattern
            .as_ref()
            .expect("pat")
            .cut_edges
            .iter()
            .next()
            .expect("cut edge");

        // Auto -> SideB -> None (flap removed!)
        engine
            .execute(Command::CycleEdgeFlap(cut_eid))
            .expect("SideB");
        assert_eq!(
            engine.document().flap_overrides.get(&cut_eid),
            Some(&FlapPlacement::SideB)
        );
        engine
            .execute(Command::CycleEdgeFlap(cut_eid))
            .expect("None");
        assert_eq!(
            engine.document().flap_overrides.get(&cut_eid),
            Some(&FlapPlacement::None)
        );
        assert_eq!(
            engine
                .document()
                .pattern
                .as_ref()
                .expect("pat")
                .total_flap_count(),
            6
        );

        // Undo restores the 7th flap
        engine.undo().expect("undo");
        assert_eq!(
            engine
                .document()
                .pattern
                .as_ref()
                .expect("pat")
                .total_flap_count(),
            7
        );
    }

    #[test]
    fn multipage_packer_splits_large_islands_across_multiple_pages() {
        let cube = primitives::cube(120.0).expect("big cube");
        let mut engine = CommandEngine::default();
        engine
            .execute(Command::LoadMesh {
                name: "BigCube".to_string(),
                mesh: cube,
            })
            .expect("load");
        engine.execute(Command::UnfoldAll).expect("unfold");

        // Cut several mountain edges so we have multiple 120x120mm squares -> must spill across pages!
        let m_edges: Vec<usize> = engine
            .document()
            .mesh
            .as_ref()
            .expect("mesh")
            .edges()
            .iter()
            .filter(|e| e.fold_kind == crate::FoldKind::Mountain)
            .map(|e| e.id)
            .collect();
        for eid in m_edges {
            if engine
                .document()
                .pattern
                .as_ref()
                .expect("pat")
                .joined_edges
                .contains(&eid)
            {
                engine.execute(Command::ToggleCutEdge(eid)).expect("cut");
            }
        }
        engine
            .execute(Command::AutoPackIslands)
            .expect("pack 6 large faces across multiple pages");

        let pat = engine.document().pattern.as_ref().expect("pat");
        assert_eq!(pat.islands.len(), 6, "6 separate 120mm cube faces");
        assert!(
            pat.overlapping_islands(1e-3).is_empty(),
            "multi-page packed islands must not overlap"
        );
        assert!(
            pat.sheet_bbox.max.x > engine.document().config.page_width_mm,
            "6 x 120mm faces must advance across multiple A4 page columns"
        );
        assert!(
            pat.out_of_margin_islands(&engine.document().config)
                .is_empty(),
            "every single 120mm face (+flaps) must sit cleanly inside its A4 page margins"
        );
    }

    #[test]
    fn icosahedron_and_l_prism_unfold_cleanly_with_valley_folds() {
        let ico = primitives::icosahedron(30.0).expect("ico builds");
        let mut engine = CommandEngine::default();
        engine
            .execute(Command::LoadMesh {
                name: "Icosahedron".to_string(),
                mesh: ico.clone(),
            })
            .expect("load ico");
        engine.execute(Command::UnfoldAll).expect("unfold ico");
        assert_isometric_and_overlap_free(&ico, engine.document());

        let l = primitives::l_prism(25.0).expect("l_prism builds");
        let l_stats = l.stats();
        assert!(l_stats.valley_edge_count >= 1);
        assert!(l_stats.mountain_edge_count >= 1);

        let mut l_engine = CommandEngine::default();
        l_engine
            .execute(Command::LoadMesh {
                name: "L-Prism".to_string(),
                mesh: l.clone(),
            })
            .expect("load l_prism");
        l_engine.execute(Command::UnfoldAll).expect("unfold l_prism");
        assert_isometric_and_overlap_free(&l, l_engine.document());
    }

    #[test]
    fn toggle_cut_and_join_works_in_both_directions_with_undo_redo() {
        let cube = primitives::cube(30.0).expect("cube");
        let mut engine = CommandEngine::default();
        engine
            .execute(Command::LoadMesh {
                name: "Cube".to_string(),
                mesh: cube.clone(),
            })
            .expect("load");
        engine.execute(Command::UnfoldAll).expect("unfold");

        let cut_edge = *engine
            .document()
            .pattern
            .as_ref()
            .expect("pattern")
            .cut_edges
            .iter()
            .next()
            .expect("cube has cut edges");
        engine
            .execute(Command::ToggleCutEdge(cut_edge))
            .expect("join cut edge");
        assert!(
            engine
                .document()
                .pattern
                .as_ref()
                .expect("pattern")
                .joined_edges
                .contains(&cut_edge)
        );
        assert_isometric_and_overlap_free(&cube, engine.document());

        engine
            .execute(Command::ToggleCutEdge(cut_edge))
            .expect("cut edge again");
        assert!(engine.document().forced_cuts.contains(&cut_edge));

        engine.undo().expect("undo");
        assert!(
            engine
                .document()
                .pattern
                .as_ref()
                .expect("pattern")
                .joined_edges
                .contains(&cut_edge)
        );
        engine.redo().expect("redo");
        assert!(engine.document().forced_cuts.contains(&cut_edge));
    }

    #[test]
    fn moving_island_onto_another_triggers_overlap_warning() {
        let cube = primitives::cube(30.0).expect("cube");
        let mut engine = CommandEngine::default();
        engine
            .execute(Command::LoadMesh {
                name: "Cube".to_string(),
                mesh: cube,
            })
            .expect("load");
        engine.execute(Command::UnfoldAll).expect("unfold");

        let mountain_edges: Vec<usize> = engine
            .document()
            .mesh
            .as_ref()
            .expect("mesh")
            .edges()
            .iter()
            .filter(|e| e.fold_kind == crate::FoldKind::Mountain)
            .map(|e| e.id)
            .collect();
        for eid in mountain_edges.into_iter().take(4) {
            if engine
                .document()
                .pattern
                .as_ref()
                .expect("pat")
                .joined_edges
                .contains(&eid)
            {
                engine.execute(Command::ToggleCutEdge(eid)).expect("cut");
            }
        }

        let pat = engine.document().pattern.as_ref().expect("pat");
        assert!(pat.islands.len() >= 2);
        assert!(pat.overlapping_islands(1e-3).is_empty());

        let c0 = pat.islands[0].sheet_bbox().center();
        let c1 = pat.islands[1].sheet_bbox().center();
        engine
            .execute(Command::MoveIsland {
                island_id: 1,
                delta_mm: c0 - c1,
            })
            .expect("move island 1 onto island 0");

        let overlaps = engine
            .document()
            .pattern
            .as_ref()
            .expect("pat")
            .overlapping_islands(1e-3);
        assert!(overlaps.contains(&0) && overlaps.contains(&1));

        engine.execute(Command::AutoPackIslands).expect("auto pack");
        assert!(
            engine
                .document()
                .pattern
                .as_ref()
                .expect("pat")
                .overlapping_islands(1e-3)
                .is_empty()
        );
    }

    #[test]
    fn strip_and_ring_unfolding_produces_aligned_strips_with_one_sided_flaps() {
        let ico = primitives::icosahedron(30.0).expect("icosahedron");
        let mut engine = CommandEngine::default();
        engine
            .execute(Command::LoadMesh {
                name: "Ico".to_string(),
                mesh: ico.clone(),
            })
            .expect("load");

        for strategy in [crate::UnfoldStrategy::Strips, crate::UnfoldStrategy::RingsZ] {
            let mut cfg = engine.document().config;
            cfg.strategy = strategy;
            cfg.auto_align_islands = true;
            cfg.flaps.side_rule = crate::FlapSideRule::OneSideTop;
            engine
                .execute(Command::UpdateConfig(cfg))
                .expect("unfold strip/ring");
            assert_isometric_and_overlap_free(&ico, engine.document());

            let pat = engine.document().pattern.as_ref().expect("pattern");
            assert_ne!(pat.islands.len(), 0);
            // Every auto-aligned island should be oriented horizontally (width >= height) in local space.
            for island in &pat.islands {
                let b = island.faces_sheet_bbox();
                assert!(
                    b.width() + 1e-3 >= b.height() || island.transform.rotation_rad.abs() > 0.1,
                    "island {} should be horizontally aligned ({:?})",
                    island.id,
                    strategy
                );
            }
            // Sequential pair IDs must cover 1..=N without gaps.
            let pair_ids: std::collections::BTreeSet<usize> = pat
                .islands
                .iter()
                .flat_map(|i| i.edges.iter().filter_map(|e| e.pair_id))
                .collect();
            assert_ne!(pair_ids.len(), 0);
            assert_eq!(*pair_ids.iter().next().expect("min"), 1);
            assert_eq!(*pair_ids.iter().next_back().expect("max"), pair_ids.len());
        }
    }

    #[test]
    fn edge_loop_cut_and_island_flap_actions_support_undo_redo() {
        let ico = primitives::icosahedron(30.0).expect("icosahedron");
        let mut engine = CommandEngine::default();
        engine
            .execute(Command::LoadMesh {
                name: "Ico".to_string(),
                mesh: ico.clone(),
            })
            .expect("load");
        let mut cfg = engine.document().config;
        cfg.strategy = crate::UnfoldStrategy::RingsZ;
        cfg.flaps.side_rule = crate::FlapSideRule::OneSideTop;
        engine.execute(Command::UpdateConfig(cfg)).expect("unfold");

        // Edge-loop cut on a joined edge cuts multiple edges atomically and undoes cleanly.
        let joined_edge = *engine
            .document()
            .pattern
            .as_ref()
            .expect("pat")
            .joined_edges
            .iter()
            .next()
            .expect("joined edge");
        let cuts_before = engine.document().forced_cuts.len();
        engine
            .execute(Command::ToggleEdgeLoop(joined_edge))
            .expect("toggle edge loop");
        assert!(engine.document().forced_cuts.len() > cuts_before);
        assert_isometric_and_overlap_free(&ico, engine.document());
        engine.undo().expect("undo edge loop");
        assert_eq!(engine.document().forced_cuts.len(), cuts_before);

        // Island batch flap action AllOff removes all flaps from island 0; AllOn puts them back.
        engine
            .execute(Command::SetIslandFlaps {
                island_id: 0,
                action: IslandFlapAction::AllOff,
            })
            .expect("island flaps all off");
        assert_eq!(
            engine
                .document()
                .pattern
                .as_ref()
                .expect("pat")
                .islands[0]
                .flaps
                .len(),
            0
        );

        engine
            .execute(Command::SetIslandFlaps {
                island_id: 0,
                action: IslandFlapAction::AllOn,
            })
            .expect("island flaps all on");
        assert_ne!(
            engine
                .document()
                .pattern
                .as_ref()
                .expect("pat")
                .islands[0]
                .flaps
                .len(),
            0
        );

        // Seam-chain cycle updates a full contiguous seam between two islands atomically.
        let cut_edge = *engine
            .document()
            .pattern
            .as_ref()
            .expect("pat")
            .cut_edges
            .iter()
            .next()
            .expect("cut edge");
        engine
            .execute(Command::CycleSeamChainFlaps(cut_edge))
            .expect("cycle seam chain");
        engine.undo().expect("undo seam chain");
    }

    #[test]
    fn straight_strips_respect_max_bend_angle_without_kinks() {
        // 1. Cube (quad strip): at max_bend = 15°, no 90° L-kinks are allowed -> every strip is 1 face tall!
        let cube = primitives::cube(40.0).expect("cube");
        let mut engine = CommandEngine::default();
        engine
            .execute(Command::LoadMesh {
                name: "Cube".to_string(),
                mesh: cube.clone(),
            })
            .expect("load");
        let mut cfg = engine.document().config;
        cfg.strategy = crate::UnfoldStrategy::Strips;
        cfg.strip_max_bend_deg = 15.0;
        cfg.auto_align_islands = true;
        cfg.flaps.side_rule = crate::FlapSideRule::OneSideTop;
        engine.execute(Command::UpdateConfig(cfg)).expect("unfold");
        assert_isometric_and_overlap_free(&cube, engine.document());

        let pat = engine.document().pattern.as_ref().expect("pat");
        for island in &pat.islands {
            let b = island.faces_sheet_bbox();
            let short_side = b.width().min(b.height());
            assert!(
                short_side <= 40.0 + 1e-2,
                "cube strip {} has a kink (short side {:.2} > 40 mm)",
                island.id,
                short_side
            );
        }

        // 2. Icosahedron (triangle strip): at max_bend = 20°, 60° boomerang fans are rejected ->
        // every strip is a single straight triangle ribbon (height <= 1 equilateral triangle altitude)!
        let ico = primitives::icosahedron(30.0).expect("icosahedron");
        let edge_len = ico.edges()[0].length;
        let tri_altitude = edge_len * (3.0_f64.sqrt() * 0.5);
        engine
            .execute(Command::LoadMesh {
                name: "Ico".to_string(),
                mesh: ico.clone(),
            })
            .expect("load ico");
        engine
            .execute(Command::UpdateConfig(cfg))
            .expect("unfold ico strips");
        assert_isometric_and_overlap_free(&ico, engine.document());

        let ico_pat = engine.document().pattern.as_ref().expect("ico pat");
        for island in &ico_pat.islands {
            let b = island.faces_sheet_bbox();
            let short_side = b.width().min(b.height());
            assert!(
                short_side <= tri_altitude + 0.5,
                "icosahedron strip {} has a kink (short side {:.2} > tri altitude {:.2})",
                island.id,
                short_side,
                tri_altitude
            );
        }
    }

    fn build_sculpted_vase_mesh(rings: usize, segs: usize, radius: f64, height: f64) -> crate::Mesh {
        use foldcraft_math::Vec3;
        let mut verts: Vec<Vec3> = Vec::new();
        for r in 0..=rings {
            let t = r as f64 / rings as f64;
            let z = t * height;
            let profile = radius * (0.72 + 0.28 * (t * std::f64::consts::PI * 2.0).sin());
            for s in 0..segs {
                let a = (s as f64 / segs as f64) * std::f64::consts::TAU;
                // Mild organic asymmetry like a sculpted bust
                let wobble = 1.0 + 0.08 * (2.0 * a + t * 3.0).cos();
                verts.push(Vec3::new(
                    profile * wobble * a.cos(),
                    profile * wobble * a.sin(),
                    z,
                ));
            }
        }
        let bottom_center = verts.len();
        verts.push(Vec3::new(0.0, 0.0, 0.0));
        let top_center = verts.len();
        verts.push(Vec3::new(0.0, 0.0, height));

        let mut faces: Vec<[usize; 3]> = Vec::new();
        for r in 0..rings {
            for s in 0..segs {
                let s_next = (s + 1) % segs;
                let a = r * segs + s;
                let b = r * segs + s_next;
                let c = (r + 1) * segs + s_next;
                let d = (r + 1) * segs + s;
                faces.push([a, b, c]);
                faces.push([a, c, d]);
            }
        }
        for s in 0..segs {
            let s_next = (s + 1) % segs;
            faces.push([bottom_center, s_next, s]);
            let top_ring = rings * segs;
            faces.push([top_center, top_ring + s, top_ring + s_next]);
        }
        crate::Mesh::from_indexed(verts, faces).expect("valid sculpted vase mesh")
    }

    #[test]
    fn strip_algorithm_eliminates_single_tile_orphans_on_cube_icosahedron_and_sculpted_mesh() {
        let cube = primitives::cube(40.0).expect("cube");
        let ico = primitives::icosahedron(30.0).expect("ico");
        let vase = build_sculpted_vase_mesh(8, 10, 28.0, 140.0);

        for (name, mesh) in [("Cube", &cube), ("Ico", &ico), ("Vase", &vase)] {
            for strategy in [crate::UnfoldStrategy::Strips, crate::UnfoldStrategy::RingsZ] {
                let mut engine = CommandEngine::default();
                engine
                    .execute(Command::LoadMesh {
                        name: name.to_string(),
                        mesh: mesh.clone(),
                    })
                    .expect("load");
                let mut cfg = engine.document().config;
                cfg.strategy = strategy;
                cfg.strip_max_bend_deg = 25.0;
                cfg.auto_align_islands = true;
                cfg.flaps.side_rule = crate::FlapSideRule::OneSideTop;
                engine.execute(Command::UpdateConfig(cfg)).expect("unfold");
                assert_isometric_and_overlap_free(mesh, engine.document());

                let pat = engine.document().pattern.as_ref().expect("pattern");
                let single_face_count = pat.islands.iter().filter(|i| i.faces.len() == 1).count();
                assert_eq!(
                    single_face_count, 0,
                    "{name} ({strategy:?}) should produce zero 1-triangle orphan islands (got {single_face_count} out of {})",
                    pat.islands.len()
                );
                // On Cube, every strip should have >= 2 quads (>= 4 triangles), i.e. 0 single-quad caps!
                if name == "Cube" && strategy == crate::UnfoldStrategy::Strips {
                    assert!(
                        pat.islands.iter().all(|i| i.faces.len() >= 4),
                        "Cube strips should eliminate single-quad cap orphans (counts: {:?})",
                        pat.islands.iter().map(|i| i.faces.len()).collect::<Vec<_>>()
                    );
                }
            }
        }
    }

    #[test]
    fn adjacency_packer_places_gluing_partner_strips_near_each_other_in_2d() {
        let vase = build_sculpted_vase_mesh(10, 12, 42.0, 260.0);
        let mut engine = CommandEngine::default();
        engine
            .execute(Command::LoadMesh {
                name: "TallVase".to_string(),
                mesh: vase.clone(),
            })
            .expect("load");
        let mut cfg = engine.document().config;
        cfg.strategy = crate::UnfoldStrategy::RingsZ;
        cfg.strip_max_bend_deg = 25.0;
        cfg.auto_align_islands = true;
        cfg.flaps.side_rule = crate::FlapSideRule::OneSideTop;
        engine.execute(Command::UpdateConfig(cfg)).expect("unfold");
        assert_isometric_and_overlap_free(&vase, engine.document());

        let pat = engine.document().pattern.as_ref().expect("pattern");
        assert!(pat.islands.len() >= 6, "expected multiple strips");
        assert!(
            pat.overlapping_islands(1e-3).is_empty(),
            "packed strips must never overlap"
        );

        // Compute average 2D center distance between gluing partners vs non-partners.
        let mut cut_owners: std::collections::HashMap<usize, Vec<usize>> =
            std::collections::HashMap::new();
        for (idx, isl) in pat.islands.iter().enumerate() {
            for e in &isl.edges {
                if e.kind == crate::PatternEdgeKind::Cut {
                    cut_owners.entry(e.mesh_edge_id).or_default().push(idx);
                }
            }
        }
        let mut partner_pairs: std::collections::BTreeSet<(usize, usize)> =
            std::collections::BTreeSet::new();
        for owners in cut_owners.values() {
            if owners.len() == 2 && owners[0] != owners[1] {
                let pair = if owners[0] < owners[1] {
                    (owners[0], owners[1])
                } else {
                    (owners[1], owners[0])
                };
                partner_pairs.insert(pair);
            }
        }

        let centers: Vec<foldcraft_math::Vec2> = pat
            .islands
            .iter()
            .map(|i| i.sheet_bbox().center())
            .collect();
        let mut adj_dist_sum = 0.0;
        let mut adj_count = 0usize;
        let mut non_adj_dist_sum = 0.0;
        let mut non_adj_count = 0usize;
        for i in 0..pat.islands.len() {
            for j in (i + 1)..pat.islands.len() {
                let d = centers[i].distance(centers[j]);
                if partner_pairs.contains(&(i, j)) {
                    adj_dist_sum += d;
                    adj_count += 1;
                } else {
                    non_adj_dist_sum += d;
                    non_adj_count += 1;
                }
            }
        }
        let avg_adj = adj_dist_sum / (adj_count.max(1) as f64);
        let avg_non_adj = non_adj_dist_sum / (non_adj_count.max(1) as f64);
        assert!(
            avg_adj < avg_non_adj * 0.72,
            "gluing partner strips must be placed much closer in 2D than non-partners (avg_adj={avg_adj:.1}mm vs avg_non_adj={avg_non_adj:.1}mm)"
        );
    }

    #[test]
    fn local_cut_and_join_updates_only_touched_islands_without_moving_others() {
        let vase = build_sculpted_vase_mesh(6, 8, 30.0, 120.0);
        let mut engine = CommandEngine::default();
        engine
            .execute(Command::LoadMesh {
                name: "Vase".to_string(),
                mesh: vase.clone(),
            })
            .expect("load");
        let mut cfg = engine.document().config;
        cfg.strategy = crate::UnfoldStrategy::RingsZ;
        cfg.auto_align_islands = true;
        cfg.flaps.side_rule = crate::FlapSideRule::OneSideTop;
        engine.execute(Command::UpdateConfig(cfg)).expect("unfold");

        let pat_before = engine.document().pattern.as_ref().expect("pat").clone();
        assert!(pat_before.islands.len() >= 4, "need >= 4 strips to verify untouched islands");

        // Record exact 2D sheet coordinates of every face on untouched islands (indices >= 2).
        let target_island_id = 0usize;
        let cut_target_edge = pat_before.islands[target_island_id]
            .edges
            .iter()
            .find(|e| e.kind != crate::PatternEdgeKind::Cut)
            .expect("island 0 must have a joined fold edge")
            .mesh_edge_id;

        let untouched_before: Vec<(usize, [foldcraft_math::Vec2; 3])> = pat_before.islands[2..]
            .iter()
            .flat_map(|isl| {
                isl.faces
                    .iter()
                    .map(|f| (f.face_id, isl.face_sheet_vertices(f)))
            })
            .collect();

        // 1. Local CUT on island 0 -> must leave every face on untouched islands at the EXACT same 2D coords!
        engine
            .execute(Command::ToggleCutEdge(cut_target_edge))
            .expect("local cut");
        assert_isometric_and_overlap_free(&vase, engine.document());
        let pat_after_cut = engine.document().pattern.as_ref().expect("pat");
        assert!(pat_after_cut.cut_edges.contains(&cut_target_edge));

        for &(fid, expected_tri) in &untouched_before {
            let isl = pat_after_cut
                .islands
                .iter()
                .find(|i| i.faces.iter().any(|f| f.face_id == fid))
                .expect("untouched face exists");
            let face = isl.faces.iter().find(|f| f.face_id == fid).expect("face");
            let actual = isl.face_sheet_vertices(face);
            for k in 0..3 {
                assert!(
                    actual[k].distance(expected_tri[k]) < 1e-6,
                    "local Cut must not move untouched island face {fid}!"
                );
            }
        }

        // 2. Local JOIN right back on `cut_target_edge` -> merges only the touched parts, others stay unmoved!
        engine
            .execute(Command::ToggleCutEdge(cut_target_edge))
            .expect("local join");
        assert_isometric_and_overlap_free(&vase, engine.document());
        let pat_after_join = engine.document().pattern.as_ref().expect("pat");
        assert!(pat_after_join.joined_edges.contains(&cut_target_edge));

        for &(fid, expected_tri) in &untouched_before {
            let isl = pat_after_join
                .islands
                .iter()
                .find(|i| i.faces.iter().any(|f| f.face_id == fid))
                .expect("untouched face exists");
            let face = isl.faces.iter().find(|f| f.face_id == fid).expect("face");
            let actual = isl.face_sheet_vertices(face);
            for k in 0..3 {
                assert!(
                    actual[k].distance(expected_tri[k]) < 1e-6,
                    "local Join must not move untouched island face {fid}!"
                );
            }
        }
    }

    #[test]
    fn dynamic_flap_height_adapts_to_part_size_and_respects_max_height() {
        let flap_height = |flap: &crate::GlueFlap| -> f64 {
            let b0 = flap.polygon[0];
            let b1 = flap.polygon[3];
            let tip = (flap.polygon[1] + flap.polygon[2]) * 0.5;
            let dir = (b1 - b0).normalized().expect("edge dir");
            (tip - b0).perp_dot(dir).abs()
        };

        // Small 8 mm cube vs large 50 mm cube with max flap height = 8.0 mm
        let mut small_eng = CommandEngine::default();
        small_eng
            .execute(Command::LoadMesh {
                name: "small".to_string(),
                mesh: primitives::cube(8.0).expect("small cube"),
            })
            .expect("load");
        let mut cfg = UnfoldConfig::default();
        cfg.flaps.width_mm = 8.0;
        cfg.flaps.dynamic_height = true;
        small_eng.execute(Command::UpdateConfig(cfg)).expect("unfold");

        let small_pat = small_eng.document().pattern.as_ref().expect("small pat");
        let small_max_h = small_pat
            .islands
            .iter()
            .flat_map(|i| &i.flaps)
            .map(flap_height)
            .fold(0.0_f64, f64::max);
        assert!(
            small_max_h > 1.5 && small_max_h <= 3.0,
            "8mm cube dynamic flap height should scale down to ~2.8mm (got {small_max_h:.2}mm)"
        );

        let mut large_eng = CommandEngine::default();
        large_eng
            .execute(Command::LoadMesh {
                name: "large".to_string(),
                mesh: primitives::cube(50.0).expect("large cube"),
            })
            .expect("load");
        large_eng.execute(Command::UpdateConfig(cfg)).expect("unfold");

        let large_pat = large_eng.document().pattern.as_ref().expect("large pat");
        let large_max_h = large_pat
            .islands
            .iter()
            .flat_map(|i| &i.flaps)
            .map(flap_height)
            .fold(0.0_f64, f64::max);
        assert!(
            (large_max_h - 8.0).abs() < 0.05,
            "50mm cube should reach configured max height 8.0mm (got {large_max_h:.2}mm)"
        );
        assert!(
            small_max_h < large_max_h * 0.5,
            "small part flaps must be dynamically smaller than large part flaps"
        );
    }

    #[test]
    fn multi_flap_selection_swaps_all_selected_flaps_in_single_undo_step() {
        let mut engine = CommandEngine::default();
        engine
            .execute(Command::LoadMesh {
                name: "ico".to_string(),
                mesh: primitives::icosahedron(35.0).expect("ico"),
            })
            .expect("load");
        let cfg = UnfoldConfig {
            strategy: crate::UnfoldStrategy::Strips,
            ..UnfoldConfig::default()
        };
        engine.execute(Command::UpdateConfig(cfg)).expect("unfold");

        let pat0 = engine.document().pattern.as_ref().expect("pat");
        let occs0 = collect_cut_occurrences(&pat0.islands);
        let target_edges: Vec<usize> = occs0
            .iter()
            .filter(|(_, o)| o.len() == 2 && o[0].0 != o[1].0)
            .take(3)
            .map(|(&eid, _)| eid)
            .collect();
        assert_eq!(target_edges.len(), 3);

        let owner_before: Vec<Option<usize>> = target_edges
            .iter()
            .map(|&eid| {
                pat0.islands
                    .iter()
                    .find(|i| i.flaps.iter().any(|f| f.mesh_edge_id == eid))
                    .map(|i| i.id)
            })
            .collect();

        let undo_before = engine.undo_labels().len();
        engine
            .execute(Command::ApplyMultiFlapAction {
                edge_ids: target_edges.clone(),
                action: MultiFlapAction::SwapSide,
            })
            .expect("multi swap");
        assert_eq!(engine.undo_labels().len(), undo_before + 1);

        let pat1 = engine.document().pattern.as_ref().expect("pat1");
        for (&eid, &prev_owner) in target_edges.iter().zip(&owner_before) {
            let new_owner = pat1
                .islands
                .iter()
                .find(|i| i.flaps.iter().any(|f| f.mesh_edge_id == eid))
                .map(|i| i.id);
            assert!(new_owner.is_some());
            assert_ne!(
                new_owner, prev_owner,
                "SwapSide must move flap for edge {eid} to the opposite island"
            );
        }

        // Undo restores all 3 flaps atomically
        engine.undo().expect("undo");
        let pat_undo = engine.document().pattern.as_ref().expect("pat_undo");
        for (&eid, &prev_owner) in target_edges.iter().zip(&owner_before) {
            let restored = pat_undo
                .islands
                .iter()
                .find(|i| i.flaps.iter().any(|f| f.mesh_edge_id == eid))
                .map(|i| i.id);
            assert_eq!(restored, prev_owner);
        }
    }

    /// Builds a curved, organically warped quad carapace shell (`cols` x `rows` non-planar quads)
    /// where almost every quad diagonal has a non-zero dihedral angle (2°-14°), modeling a crab shell.
    fn build_curved_quad_carapace(
        cols: usize,
        rows: usize,
        with_explicit_quads: bool,
    ) -> (crate::Mesh, Vec<[usize; 2]>) {
        use foldcraft_math::Vec3;
        let mut verts = Vec::new();
        for r in 0..=rows {
            let rv = (r as f64 / rows as f64) * 2.0 - 1.0; // -1..1
            for c in 0..=cols {
                let cu = (c as f64 / cols as f64) * 2.0 - 1.0; // -1..1
                // Gently domed organic shell with slight saddle/twist so quads are non-planar
                let px = cu * 48.0 * (1.0 - 0.14 * rv * rv);
                let py = rv * 64.0 * (1.0 - 0.08 * cu * cu);
                let pz = 22.0 * (1.0 - 0.55 * cu * cu - 0.45 * rv * rv)
                    + 3.5 * (cu * 2.1).sin() * (rv * 1.8).cos();
                verts.push(Vec3::new(px, py, pz));
            }
        }
        let stride = cols + 1;
        let mut faces = Vec::new();
        let mut quad_pairs = Vec::new();
        for r in 0..rows {
            for c in 0..cols {
                let v0 = r * stride + c;
                let v1 = v0 + 1;
                let v2 = (r + 1) * stride + c + 1;
                let v3 = (r + 1) * stride + c;
                let f0 = faces.len();
                faces.push([v0, v1, v2]);
                faces.push([v0, v2, v3]);
                quad_pairs.push([f0, f0 + 1]);
            }
        }
        let mesh = if with_explicit_quads {
            crate::Mesh::from_indexed_with_materials_and_quads(
                verts,
                faces,
                Vec::new(),
                &[],
                &[],
                &quad_pairs,
            )
            .expect("valid explicit quad carapace")
        } else {
            crate::Mesh::from_indexed(verts, faces).expect("valid triangulated carapace")
        };
        (mesh, quad_pairs)
    }

    /// Builds a curved, tapering segmented tubular quad leg (`length_segs` x `radial_segs` quads)
    /// modeling a crab leg with realistic 3D bends and radial taper.
    fn build_bent_tubular_quad_leg(
        length_segs: usize,
        radial_segs: usize,
        with_explicit_quads: bool,
    ) -> (crate::Mesh, Vec<[usize; 2]>) {
        use foldcraft_math::Vec3;
        let mut verts = Vec::new();
        for i in 0..=length_segs {
            let t = i as f64 / length_segs as f64;
            // Curved 3D leg centerline with a realistic arch/knee bend
            let cx = t * 120.0;
            let cy = 12.0 * (t * std::f64::consts::PI).sin();
            let cz = 22.0 * (t * std::f64::consts::PI * 0.85).sin() - 18.0 * t * t;
            let center = Vec3::new(cx, cy, cz);

            let t_next = (t + 0.01).min(1.0);
            let t_prev = (t - 0.01).max(0.0);
            let p_at = |s: f64| {
                Vec3::new(
                    s * 120.0,
                    12.0 * (s * std::f64::consts::PI).sin(),
                    22.0 * (s * std::f64::consts::PI * 0.85).sin() - 18.0 * s * s,
                )
            };
            let tangent = (p_at(t_next) - p_at(t_prev))
                .normalized()
                .expect("leg tangent");
            let up = Vec3::new(0.0, 0.0, 1.0);
            let side = tangent.cross(up).normalized().expect("leg side");
            let binorm = side.cross(tangent).normalized().expect("leg binorm");

            // Smooth taper from root radius 11mm to tip radius 6.5mm
            let radius = 11.0 - 4.5 * t;
            for j in 0..radial_segs {
                let a = (j as f64 / radial_segs as f64) * std::f64::consts::TAU;
                let offset = side * (radius * a.cos()) + binorm * (radius * a.sin());
                verts.push(center + offset);
            }
        }
        let mut faces = Vec::new();
        let mut quad_pairs = Vec::new();
        for i in 0..length_segs {
            for j in 0..radial_segs {
                let j_next = (j + 1) % radial_segs;
                let v0 = i * radial_segs + j;
                let v1 = i * radial_segs + j_next;
                let v2 = (i + 1) * radial_segs + j_next;
                let v3 = (i + 1) * radial_segs + j;
                let f0 = faces.len();
                faces.push([v0, v1, v2]);
                faces.push([v0, v2, v3]);
                quad_pairs.push([f0, f0 + 1]);
            }
        }
        let mesh = if with_explicit_quads {
            crate::Mesh::from_indexed_with_materials_and_quads(
                verts,
                faces,
                Vec::new(),
                &[],
                &[],
                &quad_pairs,
            )
            .expect("valid explicit quad leg")
        } else {
            crate::Mesh::from_indexed(verts, faces).expect("valid triangulated leg")
        };
        (mesh, quad_pairs)
    }

    #[test]
    fn curved_organic_quad_carapace_unfolds_into_parallel_linear_quad_strips() {
        for with_explicit_quads in [true, false] {
            let mode_label = if with_explicit_quads {
                "explicit OBJ quads"
            } else {
                "geometric STL fallback"
            };

            let (carapace, cap_quads) = build_curved_quad_carapace(6, 8, with_explicit_quads);
            let mut engine = CommandEngine::default();
            engine
                .execute(Command::LoadMesh {
                    name: "Carapace".to_string(),
                    mesh: carapace.clone(),
                })
                .expect("load carapace");
            let mut cfg = engine.document().config;
            cfg.strategy = crate::UnfoldStrategy::Strips;
            cfg.strip_max_bend_deg = 25.0;
            cfg.auto_align_islands = true;
            cfg.flaps.side_rule = crate::FlapSideRule::OneSideTop;
            engine
                .execute(Command::UpdateConfig(cfg))
                .expect("unfold carapace");
            assert_isometric_and_overlap_free(&carapace, engine.document());

            let pat = engine.document().pattern.as_ref().expect("pat");
            let mut owner_of = vec![usize::MAX; carapace.faces().len()];
            for isl in &pat.islands {
                for f in &isl.faces {
                    owner_of[f.face_id] = isl.id;
                }
            }
            let torn_quads = cap_quads
                .iter()
                .filter(|&&[fa, fb]| owner_of[fa] != owner_of[fb])
                .count();
            assert_eq!(
                torn_quads, 0,
                "carapace ({mode_label}) must never split a quad across strips (torn: {torn_quads})"
            );
            assert!(
                pat.islands.len() <= 8,
                "carapace ({mode_label}) should form <= 8 parallel linear quad-strips (got {}: {:?})",
                pat.islands.len(),
                pat.islands.iter().map(|i| i.faces.len() / 2).collect::<Vec<_>>()
            );
            assert!(
                pat.islands.iter().all(|i| i.faces.len() >= 8),
                "carapace ({mode_label}) strips should each span multiple quads (quad counts: {:?})",
                pat.islands.iter().map(|i| i.faces.len() / 2).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn bent_tubular_quad_leg_unfolds_into_longitudinal_linear_quad_strips() {
        for with_explicit_quads in [true, false] {
            let mode_label = if with_explicit_quads {
                "explicit OBJ quads"
            } else {
                "geometric STL fallback"
            };

            let (leg, leg_quads) = build_bent_tubular_quad_leg(8, 6, with_explicit_quads);
            let mut engine = CommandEngine::default();
            engine
                .execute(Command::LoadMesh {
                    name: "CrabLeg".to_string(),
                    mesh: leg.clone(),
                })
                .expect("load leg");
            let mut cfg = engine.document().config;
            cfg.strategy = crate::UnfoldStrategy::Strips;
            cfg.strip_max_bend_deg = 25.0;
            cfg.auto_align_islands = true;
            cfg.flaps.side_rule = crate::FlapSideRule::OneSideTop;
            engine
                .execute(Command::UpdateConfig(cfg))
                .expect("unfold leg");
            assert_isometric_and_overlap_free(&leg, engine.document());

            let leg_pat = engine.document().pattern.as_ref().expect("leg pat");
            let mut leg_owner = vec![usize::MAX; leg.faces().len()];
            for isl in &leg_pat.islands {
                for f in &isl.faces {
                    leg_owner[f.face_id] = isl.id;
                }
            }
            let leg_torn = leg_quads
                .iter()
                .filter(|&&[fa, fb]| leg_owner[fa] != leg_owner[fb])
                .count();
            assert_eq!(
                leg_torn, 0,
                "leg ({mode_label}) must never split a quad across strips (torn: {leg_torn})"
            );
            assert_eq!(
                leg_pat.islands.len(),
                6,
                "bent 6-sided x 8-long tubular leg ({mode_label}) should unfold into 6 longitudinal linear quad-strips (got {}: quad counts {:?})",
                leg_pat.islands.len(),
                leg_pat
                    .islands
                    .iter()
                    .map(|i| i.faces.len() / 2)
                    .collect::<Vec<_>>()
            );
            for isl in &leg_pat.islands {
                assert_eq!(
                    isl.faces.len(),
                    16,
                    "each leg strip ({mode_label}) should span all 8 quads (16 tris), got {}",
                    isl.faces.len()
                );
                let b = isl.faces_sheet_bbox();
                let long_side = b.width().max(b.height());
                let short_side = b.width().min(b.height()).max(1e-3);
                assert!(
                    long_side / short_side >= 3.0,
                    "leg strip {} ({mode_label}) should be linear (aspect {:.2}, bbox {:.1}x{:.1}mm)",
                    isl.id,
                    long_side / short_side,
                    b.width(),
                    b.height()
                );
            }
        }
    }

    #[test]
    fn thin_parallel_leg_strips_auto_merge_while_wide_carapace_stays_untouched() {
        use foldcraft_math::Vec3;

        // Build a slender, arched 8-sided x 10-long crab leg (individual strip width ~2.5 mm)
        let length_segs = 10usize;
        let radial_segs = 8usize;
        let p_at = |s: f64| {
            Vec3::new(
                s * 85.0,
                4.0 * (s * std::f64::consts::PI).sin(),
                10.0 * (s * std::f64::consts::PI * 0.8).sin() - 8.0 * s * s,
            )
        };
        let mut verts = Vec::new();
        for i in 0..=length_segs {
            let t = i as f64 / length_segs as f64;
            let c = p_at(t);
            let tang = (p_at((t + 0.01).min(1.0)) - p_at((t - 0.01).max(0.0)))
                .normalized()
                .expect("tang");
            let side = tang.cross(Vec3::new(0.0, 0.0, 1.0)).normalized().expect("side");
            let binorm = side.cross(tang).normalized().expect("binorm");
            let rad = 4.2 - 2.0 * t;
            for j in 0..radial_segs {
                let a = (j as f64 / radial_segs as f64) * std::f64::consts::TAU;
                verts.push(c + side * (rad * a.cos()) + binorm * (rad * a.sin()));
            }
        }
        let mut faces = Vec::new();
        let mut quad_pairs = Vec::new();
        for i in 0..length_segs {
            for j in 0..radial_segs {
                let jn = (j + 1) % radial_segs;
                let v0 = i * radial_segs + j;
                let v1 = i * radial_segs + jn;
                let v2 = (i + 1) * radial_segs + jn;
                let v3 = (i + 1) * radial_segs + j;
                let f0 = faces.len();
                faces.push([v0, v1, v2]);
                faces.push([v0, v2, v3]);
                quad_pairs.push([f0, f0 + 1]);
            }
        }
        let thin_leg = crate::Mesh::from_indexed_with_materials_and_quads(
            verts,
            faces,
            Vec::new(),
            &[],
            &[],
            &quad_pairs,
        )
        .expect("thin leg mesh");

        let mut engine = CommandEngine::default();
        engine
            .execute(Command::LoadMesh {
                name: "ThinLeg".to_string(),
                mesh: thin_leg.clone(),
            })
            .expect("load");

        // 1. With min_strip_width_mm = 0.0 (disabled): 8 separate thin 1-quad strips.
        let mut cfg = engine.document().config;
        cfg.strategy = crate::UnfoldStrategy::Strips;
        cfg.strip_max_bend_deg = 25.0;
        cfg.min_strip_width_mm = 0.0;
        engine.execute(Command::UpdateConfig(cfg)).expect("unfold 0");
        assert_isometric_and_overlap_free(&thin_leg, engine.document());
        let pat0 = engine.document().pattern.as_ref().expect("pat0");
        assert_eq!(pat0.islands.len(), 8);

        // 2. With min_strip_width_mm = 9.0: thin 2.5mm strips automatically merge side-by-side
        //    (with knee-bend splits where needed), reducing island count / widening strips cleanly.
        cfg.min_strip_width_mm = 9.0;
        engine.execute(Command::UpdateConfig(cfg)).expect("unfold 9");
        assert_isometric_and_overlap_free(&thin_leg, engine.document());
        let pat9 = engine.document().pattern.as_ref().expect("pat9");
        let merged_face_counts: Vec<usize> = pat9.islands.iter().map(|i| i.faces.len()).collect();
        let multi_strip_islands = pat9.islands.iter().filter(|i| i.faces.len() > 20).count();
        assert!(
            pat9.islands.len() < 8 && multi_strip_islands >= 2,
            "thin 2.5mm leg strips should merge side-by-side into wider bands (got {} islands, face counts: {:?})",
            pat9.islands.len(),
            merged_face_counts
        );

        // 3. Wide carapace (~16 mm strips) stays completely untouched by min_strip_width_mm = 9.0!
        let (carapace, _) = build_curved_quad_carapace(6, 8, true);
        engine
            .execute(Command::LoadMesh {
                name: "WideCarapace".to_string(),
                mesh: carapace.clone(),
            })
            .expect("load carapace");
        cfg.min_strip_width_mm = 0.0;
        engine.execute(Command::UpdateConfig(cfg)).expect("unfold cap 0");
        let cap_count_0 = engine.document().pattern.as_ref().expect("p").islands.len();
        cfg.min_strip_width_mm = 9.0;
        engine.execute(Command::UpdateConfig(cfg)).expect("unfold cap 9");
        assert_isometric_and_overlap_free(&carapace, engine.document());
        let cap_count_9 = engine.document().pattern.as_ref().expect("p").islands.len();
        assert_eq!(
            cap_count_0, cap_count_9,
            "wide carapace strips (>= 15mm) must remain untouched when min_strip_width_mm = 9mm"
        );
    }

    #[test]
    fn short_segmented_edges_receive_glue_flaps() {
        use foldcraft_math::Vec3;

        // Build two 12mm-wide adjacent strips meeting along 2.5mm-long segmented edges (like #310/#311
        // on a segmented crab leg where short < 4mm edges previously got zero glue flaps).
        let segs = 10usize;
        let seg_len = 2.5_f64;
        let strip_w = 12.0_f64;
        let mut verts = Vec::new();
        for i in 0..=segs {
            let y = i as f64 * seg_len;
            verts.push(Vec3::new(-strip_w, y, 0.0));
            verts.push(Vec3::new(0.0, y, 4.0));
            verts.push(Vec3::new(strip_w, y, 0.0));
        }
        let mut faces = Vec::new();
        let mut quad_pairs = Vec::new();
        for i in 0..segs {
            let r0 = i * 3;
            let r1 = (i + 1) * 3;
            let f0 = faces.len();
            faces.push([r0, r0 + 1, r1 + 1]);
            faces.push([r0, r1 + 1, r1]);
            quad_pairs.push([f0, f0 + 1]);

            let f2 = faces.len();
            faces.push([r0 + 1, r0 + 2, r1 + 2]);
            faces.push([r0 + 1, r1 + 2, r1 + 1]);
            quad_pairs.push([f2, f2 + 1]);
        }
        let mesh = crate::Mesh::from_indexed_with_materials_and_quads(
            verts,
            faces,
            Vec::new(),
            &[],
            &[],
            &quad_pairs,
        )
        .expect("segmented leg strips");

        let mut engine = CommandEngine::default();
        engine
            .execute(Command::LoadMesh {
                name: "ShortEdges".to_string(),
                mesh: mesh.clone(),
            })
            .expect("load");
        let mut cfg = engine.document().config;
        cfg.strategy = crate::UnfoldStrategy::Strips;
        cfg.min_strip_width_mm = 0.0; // keep as 2 separate 12mm strips joined along 2.5mm edges
        cfg.flaps.side_rule = crate::FlapSideRule::OneSideTop;
        engine.execute(Command::UpdateConfig(cfg)).expect("unfold");
        assert_isometric_and_overlap_free(&mesh, engine.document());

        let pat = engine.document().pattern.as_ref().expect("pat");
        assert_eq!(pat.islands.len(), 2);
        let total_flaps: usize = pat.islands.iter().map(|i| i.flaps.len()).sum();
        assert_eq!(
            total_flaps, segs,
            "all {segs} short 2.5mm seam edges must receive glue flaps (got {total_flaps})"
        );
    }

    #[test]
    fn small_detail_islands_automatically_attach_to_larger_neighbors() {
        use foldcraft_math::Vec3;

        // Main large 60mm x 30mm panel plus a tiny 2-quad (4mm x 3mm) detail tab folded 65° off its side
        // (separated by a sharp bend that strips cut, then auto-attached by small-island absorption).
        let mut verts = Vec::new();
        // Main strip: 4 quads x 15mm long x 20mm wide
        for i in 0..=4 {
            let x = f64::from(i) * 15.0;
            verts.push(Vec3::new(x, 0.0, 0.0));
            verts.push(Vec3::new(x, 20.0, 0.0));
        }
        // Tiny 2-quad nub (2mm x 3mm each) sticking upward off edge (v2 -> v4) at 70°
        let b0 = verts.len();
        verts.push(Vec3::new(15.0, 22.0, 4.0));
        verts.push(Vec3::new(22.5, 20.0, 0.0));
        verts.push(Vec3::new(22.5, 22.0, 4.0));
        verts.push(Vec3::new(30.0, 22.0, 4.0));

        let mut faces = Vec::new();
        let mut quad_pairs = Vec::new();
        for i in 0..4 {
            let a = i * 2;
            let b = a + 2;
            let c = a + 3;
            let d = a + 1;
            let f0 = faces.len();
            faces.push([a, b, c]);
            faces.push([a, c, d]);
            quad_pairs.push([f0, f0 + 1]);
        }
        // Two tiny quads attached to the top edge of quad #1 (vertices 3 and 5 -> x=15..30, y=20)
        // Use a single 3mm x 3mm tiny quad plus a second 3mm x 3mm tiny quad extending from it:
        let f_q1 = faces.len();
        faces.push([3, 5, b0 + 3]);
        faces.push([3, b0 + 3, b0]);
        quad_pairs.push([f_q1, f_q1 + 1]);
        // Unused vertices b0+1, b0+2 are harmless in Mesh; add a second tiny quad stacked on b0..b0+3
        let b1 = verts.len();
        verts.push(Vec3::new(15.0, 24.0, 8.0));
        verts.push(Vec3::new(30.0, 24.0, 8.0));
        let f_q2 = faces.len();
        faces.push([b0, b0 + 3, b1 + 1]);
        faces.push([b0, b1 + 1, b1]);
        quad_pairs.push([f_q2, f_q2 + 1]);

        let mesh = crate::Mesh::from_indexed_with_materials_and_quads(
            verts,
            faces,
            Vec::new(),
            &[],
            &[],
            &quad_pairs,
        )
        .expect("panel with small detail tab");

        let mut engine = CommandEngine::default();
        engine
            .execute(Command::LoadMesh {
                name: "DetailAttach".to_string(),
                mesh: mesh.clone(),
            })
            .expect("load");
        let mut cfg = engine.document().config;
        cfg.strategy = crate::UnfoldStrategy::Strips;
        cfg.strip_max_bend_deg = 25.0;
        cfg.min_strip_width_mm = 8.0;
        engine.execute(Command::UpdateConfig(cfg)).expect("unfold");
        assert_isometric_and_overlap_free(&mesh, engine.document());

        let pat = engine.document().pattern.as_ref().expect("pat");
        assert_eq!(
            pat.islands.len(),
            1,
            "small 2-quad detail piece should automatically attach to the adjacent main strip (got {} islands)",
            pat.islands.len()
        );
    }

    #[test]
    fn small_island_merge_parameters_control_multi_cell_attachment() {
        use foldcraft_math::Vec3;

        // Large 60mm x 20mm horizontal strip plus a 6-quad (10mm x 12mm total) vertical tab
        // folded sharply off its top edge (75°). It has 6 logical quads, so:
        // - max_cells = 0 or max_mm = 0.0 -> stays detached (2 islands)
        // - max_cells = 4 -> stays detached (old hardcoded limit!)
        // - max_cells = 12, max_mm = 25.0 -> attaches cleanly (1 island, overlap-free!)
        let mut verts = Vec::new();
        for i in 0..=4 {
            let x = f64::from(i) * 15.0;
            verts.push(Vec3::new(x, 0.0, 0.0));
            verts.push(Vec3::new(x, 20.0, 0.0));
        }
        // 6-quad detail strip (2 cols x 3 rows, each 5mm x 4mm -> 10mm x 12mm) attached along (x=15..25, y=20)
        let mut faces = Vec::new();
        let mut quad_pairs = Vec::new();
        for i in 0..4 {
            let a = i * 2;
            let b = a + 2;
            let c = a + 3;
            let d = a + 1;
            let f0 = faces.len();
            faces.push([a, b, c]);
            faces.push([a, c, d]);
            quad_pairs.push([f0, f0 + 1]);
        }
        // Attach a 1 col x 6 rows vertical tab (15mm x ~12.4mm, 6 quads) rising at ~75° off quad #1 top edge (v3 -> v5).
        let mut rows = [[0usize; 2]; 7];
        rows[0] = [3, 5]; // shared with main strip quad #1 top edge (x=15..30, y=20, z=0)
        for (r, row) in rows.iter_mut().enumerate().skip(1) {
            let t = r as f64;
            let v_left = verts.len();
            verts.push(Vec3::new(15.0, 20.0 + t * 0.5, t * 2.0));
            let v_right = verts.len();
            verts.push(Vec3::new(30.0, 20.0 + t * 0.5, t * 2.0));
            *row = [v_left, v_right];
        }
        for r in 0..6 {
            let [a, b] = rows[r];
            let [d, c] = rows[r + 1];
            let f0 = faces.len();
            faces.push([a, b, c]);
            faces.push([a, c, d]);
            quad_pairs.push([f0, f0 + 1]);
        }

        let mesh = crate::Mesh::from_indexed_with_materials_and_quads(
            verts,
            faces,
            Vec::new(),
            &[],
            &[],
            &quad_pairs,
        )
        .expect("strip with 6-quad detail tab");

        let mut engine = CommandEngine::default();
        engine
            .execute(Command::LoadMesh {
                name: "SixQuadTab".to_string(),
                mesh: mesh.clone(),
            })
            .expect("load");

        // 1) Disabled (max_cells = 0): tab stays detached.
        let mut cfg = engine.document().config;
        cfg.strategy = crate::UnfoldStrategy::Strips;
        cfg.strip_max_bend_deg = 25.0;
        cfg.min_strip_width_mm = 0.0;
        cfg.small_island_max_mm = 25.0;
        cfg.small_island_max_cells = 0;
        engine.execute(Command::UpdateConfig(cfg)).expect("unfold off");
        let off_count = engine.document().pattern.as_ref().expect("pat").islands.len();
        assert_eq!(off_count, 2, "expected 2 islands when small-island merge is off");

        // 2) Old 4-cell cap: 6-quad tab still stays detached.
        cfg.small_island_max_cells = 4;
        engine.execute(Command::UpdateConfig(cfg)).expect("unfold cap4");
        assert_eq!(
            engine.document().pattern.as_ref().expect("pat").islands.len(),
            2,
            "6-quad tab must stay detached when max_cells = 4"
        );

        // 3) max_cells = 12, max_mm = 25.0: 6-quad tab attaches cleanly.
        cfg.small_island_max_cells = 12;
        cfg.small_island_max_mm = 25.0;
        engine.execute(Command::UpdateConfig(cfg)).expect("unfold cap12");
        assert_isometric_and_overlap_free(&mesh, engine.document());
        assert_eq!(
            engine.document().pattern.as_ref().expect("pat").islands.len(),
            1,
            "6-quad tab should attach cleanly when max_cells = 12 and max_mm = 25.0"
        );
    }

    #[test]
    fn knife_cut_splits_oversized_textured_plate_with_manifold_uvs_flaps_and_undo() {
        // Textured cube scaled to 300 mm -> single faces (300×300 mm) exceed A4 and share boundary edges with neighbors.
        let mesh = primitives::textured_cube(300.0).expect("textured cube");
        let orig_verts = mesh.vertices().len();
        let orig_faces = mesh.faces().len();

        let mut engine = CommandEngine::default();
        engine
            .execute(Command::LoadMesh {
                name: "BigBox".to_string(),
                mesh,
            })
            .expect("load");
        engine.execute(Command::UnfoldAll).expect("unfold");

        let before_islands = engine.document().pattern.as_ref().expect("pat").islands.len();
        let bbox = engine.document().pattern.as_ref().expect("pat").islands[0].sheet_bbox();
        let mid_x = bbox.center().x;

        // Slice vertically straight through the middle of island 0 (crossing giant 300mm triangles!)
        engine
            .execute(Command::KnifeCut2D {
                start_mm: Vec2::new(mid_x, bbox.min.y - 5.0),
                end_mm: Vec2::new(mid_x, bbox.max.y + 5.0),
                island_id: Some(0),
            })
            .expect("knife cut");

        let new_mesh = engine.document().mesh.as_ref().expect("new mesh");
        let new_pat = engine.document().pattern.as_ref().expect("new pat");

        // 1. Island cleanly split into at least 2 parts
        assert!(
            new_pat.islands.len() > before_islands,
            "expected knife cut to split island into multiple parts"
        );
        // 2. Mesh remains 100% closed manifold (every edge has 2 incident faces, zero T-junctions!)
        assert!(new_mesh.vertices().len() > orig_verts);
        assert!(new_mesh.faces().len() > orig_faces);
        assert!(
            new_mesh.edges().iter().all(|e| e.face_b.is_some()),
            "subdivided closed cube must remain a 100% watertight manifold with zero T-junctions"
        );
        // 3. Every subdivided face retains valid UV coordinates
        for fid in 0..new_mesh.faces().len() {
            assert!(
                new_mesh.face_uvs(fid).is_some(),
                "subdivided face {fid} lost UV coordinates"
            );
        }
        // 4. Newly created cut edges receive matching pair IDs and glue flaps
        assert!(
            !engine.document().forced_cuts.is_empty(),
            "knife cut must record new cut edges in forced_cuts"
        );
        assert!(
            new_pat.total_flap_count() > 0,
            "split halves must have glue flaps along cut seams"
        );
        // 5. Undo restores the exact original 3D mesh and 2D pattern
        engine.undo().expect("undo knife cut");
        assert_eq!(
            engine.document().mesh.as_ref().expect("mesh").vertices().len(),
            orig_verts
        );
        assert_eq!(
            engine.document().mesh.as_ref().expect("mesh").faces().len(),
            orig_faces
        );
        assert_eq!(
            engine.document().pattern.as_ref().expect("pat").islands.len(),
            before_islands
        );
    }

    #[test]
    fn dirty_tracking_undo_cap_and_arc_mesh_sharing_work() {
        let mesh = primitives::cube(40.0).expect("cube");
        let mut engine = CommandEngine::default();
        assert!(!engine.is_dirty());

        engine
            .execute(Command::LoadMesh {
                name: "DirtyTest".to_string(),
                mesh,
            })
            .expect("load");
        engine.execute(Command::UnfoldAll).expect("unfold");
        assert!(engine.is_dirty());

        engine.mark_saved();
        assert!(!engine.is_dirty());

        let mesh_ptr_before = std::sync::Arc::as_ptr(engine.document().mesh.as_ref().expect("mesh"));

        // Perform 95 island moves -> dirty becomes true, undo stack is capped at 80, Arc<Mesh> is NEVER cloned
        for _ in 0..95 {
            engine
                .execute(Command::MoveIsland {
                    island_id: 0,
                    delta_mm: Vec2::new(1.0, 0.5),
                })
                .expect("move");
        }
        assert!(engine.is_dirty());
        assert!(
            engine.undo_labels().len() <= 80,
            "undo stack must be capped at MAX_UNDO_STEPS (got {})",
            engine.undo_labels().len()
        );
        let mesh_ptr_after = std::sync::Arc::as_ptr(engine.document().mesh.as_ref().expect("mesh"));
        assert_eq!(
            mesh_ptr_before, mesh_ptr_after,
            "non-topology edits must share the same Arc<Mesh> allocation"
        );
    }

    #[test]
    fn auto_split_for_page_slices_oversized_island_until_pieces_fit_a4() {
        let mesh = primitives::cube(360.0).expect("huge cube");
        let mut engine = CommandEngine::default();
        engine
            .execute(Command::LoadMesh {
                name: "HugeCube".to_string(),
                mesh,
            })
            .expect("load");
        engine.execute(Command::UnfoldAll).expect("unfold");

        let cfg = engine.document().config;
        let printable_w = cfg.page_width_mm - 2.0 * cfg.page_margin_mm;
        let printable_h = cfg.page_height_mm - 2.0 * cfg.page_margin_mm;

        let before = engine.document().pattern.as_ref().expect("pat").islands.len();
        engine
            .execute(Command::AutoSplitForPage(None))
            .expect("auto split");
        let pat = engine.document().pattern.as_ref().expect("pat");
        assert!(
            pat.islands.len() > before,
            "auto split should break oversized cube into more parts"
        );
        for island in &pat.islands {
            let bb = island.sheet_bbox();
            let fits = (bb.width() <= printable_w + 1.0 && bb.height() <= printable_h + 1.0)
                || (bb.height() <= printable_w + 1.0 && bb.width() <= printable_h + 1.0);
            assert!(
                fits,
                "island {} ({:.1}x{:.1} mm) still exceeds printable area ({:.1}x{:.1} mm)",
                island.id,
                bb.width(),
                bb.height(),
                printable_w,
                printable_h
            );
        }
    }

    #[test]
    fn seam_aligned_packer_faces_gluing_edges_and_respects_spacing() {
        let vase = build_sculpted_vase_mesh(10, 12, 42.0, 260.0);
        let mut engine = CommandEngine::default();
        engine
            .execute(Command::LoadMesh {
                name: "VasePack".to_string(),
                mesh: vase,
            })
            .expect("load");
        let mut cfg = engine.document().config;
        cfg.strategy = crate::UnfoldStrategy::RingsZ;
        cfg.strip_max_bend_deg = 25.0;
        cfg.auto_align_islands = true;
        cfg.island_spacing_mm = 12.0;
        engine.execute(Command::UpdateConfig(cfg)).expect("unfold");

        let large_bbox = engine
            .document()
            .pattern
            .as_ref()
            .expect("pat")
            .sheet_bbox;
        let large_area = large_bbox.width() * large_bbox.height();

        // Add a manual cut, then tighten spacing via SetIslandSpacing without losing the cut.
        let joined_edge = *engine
            .document()
            .pattern
            .as_ref()
            .expect("pat")
            .joined_edges
            .iter()
            .next()
            .expect("joined edge");
        engine
            .execute(Command::ToggleCutEdge(joined_edge))
            .expect("manual cut");
        engine
            .execute(Command::SetIslandSpacing(2.0))
            .expect("tighten spacing");

        let pat = engine.document().pattern.as_ref().expect("pat");
        assert!(engine.document().forced_cuts.contains(&joined_edge));
        assert!((engine.document().config.island_spacing_mm - 2.0).abs() < 1e-6);
        assert!(
            pat.overlapping_islands(1e-3).is_empty(),
            "tightened islands must not overlap"
        );
        let tight_area = pat.sheet_bbox.width() * pat.sheet_bbox.height();
        assert!(
            tight_area < large_area,
            "smaller spacing should save paper: {tight_area:.1} vs {large_area:.1}"
        );

        // Verify shared cut seams tend to face each other (negative dot product of outward normals).
        let mut occs: std::collections::HashMap<usize, Vec<(Vec2, Vec2)>> =
            std::collections::HashMap::new();
        for isl in &pat.islands {
            for e in &isl.edges {
                if e.kind != crate::PatternEdgeKind::Cut {
                    continue;
                }
                let p0 = isl.to_sheet(e.p0);
                let p1 = isl.to_sheet(e.p1);
                let Some(dir) = (p1 - p0).normalized() else {
                    continue;
                };
                let mid = (p0 + p1) * 0.5;
                let perp = Vec2::new(-dir.y, dir.x);
                let out = if let Some(flap) = isl.flaps.iter().find(|f| f.mesh_edge_id == e.mesh_edge_id) {
                    let c = flap.polygon.iter().copied().fold(Vec2::ZERO, |acc, v| acc + isl.to_sheet(v))
                        * (1.0 / flap.polygon.len() as f64);
                    if (c - mid).dot(perp) >= 0.0 { perp } else { -perp }
                } else {
                    let c = isl.sheet_bbox().center();
                    if (c - mid).dot(perp) < 0.0 { perp } else { -perp }
                };
                occs.entry(e.mesh_edge_id).or_default().push((mid, out));
            }
        }
        let mut dot_sum = 0.0;
        let mut dot_cnt = 0usize;
        for pair in occs.values() {
            if pair.len() == 2 {
                dot_sum += pair[0].1.dot(pair[1].1);
                dot_cnt += 1;
            }
        }
        assert!(dot_cnt > 0);
        let avg_dot = dot_sum / dot_cnt as f64;
        assert!(
            avg_dot < 0.0,
            "expected average outward-normal dot < 0 (facing seams), got {avg_dot:.3}"
        );
    }
}


