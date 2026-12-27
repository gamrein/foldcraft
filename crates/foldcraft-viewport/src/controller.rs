//! GUI-agnostic desktop application controller coordinating `CommandEngine`,
//! 3D/2D viewport cameras, interactive Cut/Join, 2D island move/rotate drags,
//! bidirectional hover synchronization, paper settings, file I/O, and status feedback.

use std::fs;
use std::path::{Path, PathBuf};

use foldcraft_core::{
    Command, CommandEngine, Document, FlapConfig, FlapPlacement, FlapSideRule, IslandFlapAction,
    MultiFlapAction, ScaleAxis, UnfoldStrategy, find_edge_loop, find_seam_chain, primitives,
};
use foldcraft_io::{
    DxfExportOptions, GuidePdfOptions, GuidePdfSummary, PdfExportOptions, PdfExportSummary,
    SvgExportOptions, load_mesh_file, load_project_file, save_project_file, write_dxf_file,
    write_guide_pdf_file, write_pdf_file_with_materials, write_svg_file_with_materials,
};
use foldcraft_math::{Transform2D, Vec2};

use crate::persistence::{
    MAX_RECENT_FILES, default_autosave_path, default_recent_files_store_path,
    default_unfold_presets_path, load_recent_files_from_path, normalize_recent_path,
    save_recent_files_to_path,
};
use crate::presets::{
    UnfoldPreset, builtin_unfold_presets, load_custom_presets_from_path, sanitize_preset_name,
    save_custom_presets_to_path,
};
use crate::{
    AssemblyAnimState, InteractionState, IslandAlignMode, OrbitCamera3D, PaperPreset, Rect2,
    Scene2D, Scene3D, SheetCamera2D, ToolMode, UiTheme, View2DOptions, View3DOptions,
    build_scene_2d_full, build_scene_3d_assembly, build_scene_3d_cached_with_quads,
    compute_split_face_vertices, pick_2d_cut_edges_in_rect, pick_2d_edge,
    pick_2d_face_and_island, pick_2d_flap, pick_2d_islands_in_rect, pick_2d_rotation_handle,
    pick_3d_edge, pick_3d_face, sheet_pages_bbox,
};

/// Built-in 3D models available from the desktop File/Samples menu.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampleModel {
    Cube,
    TexturedCube,
    Tetrahedron,
    Pyramid,
    Icosahedron,
    LPrism,
}

impl SampleModel {
    pub const ALL: [Self; 6] = [
        Self::TexturedCube,
        Self::Cube,
        Self::Tetrahedron,
        Self::Pyramid,
        Self::Icosahedron,
        Self::LPrism,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Cube => "Würfel (40 mm)",
            Self::TexturedCube => "Texturierter Würfel (45 mm)",
            Self::Tetrahedron => "Tetraeder (60 mm)",
            Self::Pyramid => "Pyramide (50 mm)",
            Self::Icosahedron => "Ikosaeder (70 mm)",
            Self::LPrism => "L-Prisma (Berg- & Talfalten)",
        }
    }
}

/// Active drag session for smooth 60fps 2D island (single or group) manipulation before committing one Undo record.
#[derive(Debug, Clone)]
struct IslandDragSession {
    islands: Vec<(usize, Transform2D)>,
    rotating: bool,
    pivot_mm: Vec2,
    start_angle_rad: f64,
    start_cursor_mm: Vec2,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SplitCacheKey {
    mesh_generation: u64,
    seam_gap_bits: u32,
    face_count: usize,
    joined_count: usize,
    joined_hash: u64,
}

/// Complete stateful controller behind the FoldCraft desktop application.
#[derive(Debug, Clone)]
pub struct AppController {
    pub engine: CommandEngine,
    pub camera_3d: OrbitCamera3D,
    pub camera_2d: SheetCamera2D,
    pub view_3d: View3DOptions,
    pub view_2d: View2DOptions,
    pub pdf_options: PdfExportOptions,
    /// Options for the printable PDF assembly guide (`Bauanleitung`).
    pub guide_options: GuidePdfOptions,
    /// Interactive 3D assembly step mode & fly-in animation state.
    pub assembly_anim: AssemblyAnimState,
    /// Export SVG with Inkscape/Cricut/Silhouette layer attributes and without fills/labels/background.
    pub svg_plotter_mode: bool,
    pub interaction: InteractionState,
    pub paper_preset: PaperPreset,
    pub scale_axis: ScaleAxis,
    pub theme: UiTheme,
    /// Monotonically incremented whenever mesh materials/textures change (for GPU texture cache invalidation).
    pub mesh_generation: u64,
    /// Component indices (into `mesh.components()`) currently hidden in the 3D viewport.
    pub hidden_components: std::collections::BTreeSet<usize>,
    pub target_height_mm: f64,
    pub status_message: String,
    /// Path of the currently open or last saved `.foldcraft` project (enables direct 1-click "Speichern").
    pub current_project_path: Option<PathBuf>,
    /// Most recently used folder for pre-populating Open/Save dialogs.
    pub last_directory: Option<PathBuf>,
    /// Recently saved or opened files (most recent first, persisted across sessions).
    recent_files: Vec<PathBuf>,
    recent_store_path: Option<PathBuf>,
    /// User-saved unfolding presets persisted beside `recent_files.txt`.
    custom_presets: Vec<UnfoldPreset>,
    presets_store_path: Option<PathBuf>,
    /// Backup `.foldcraft` path automatically written before destructive/major operations.
    autosave_path: Option<PathBuf>,
    needs_fit_2d: bool,
    active_drag: Option<IslandDragSession>,
    marquee_start_px: Option<Vec2>,
    island_marquee_start_px: Option<Vec2>,
    knife_start_px: Option<Vec2>,
    split_verts_cache: Option<(SplitCacheKey, Vec<[foldcraft_math::Vec3; 3]>)>,
    quad_diag_cache: Option<((u64, u64, usize), Vec<bool>)>,
}

impl Default for AppController {
    fn default() -> Self {
        let store_path = default_recent_files_store_path();
        let presets_store_path = default_unfold_presets_path();
        let autosave_path = default_autosave_path();
        let recent_files = store_path
            .as_deref()
            .map_or_default(load_recent_files_from_path);
        let custom_presets = presets_store_path
            .as_deref()
            .map_or_default(load_custom_presets_from_path);
        let mut ctrl = Self {
            engine: CommandEngine::default(),
            camera_3d: OrbitCamera3D::default(),
            camera_2d: SheetCamera2D::default(),
            view_3d: View3DOptions::default(),
            view_2d: View2DOptions::default(),
            pdf_options: PdfExportOptions::default(),
            guide_options: GuidePdfOptions::default(),
            assembly_anim: AssemblyAnimState::default(),
            svg_plotter_mode: false,
            interaction: InteractionState::default(),
            paper_preset: PaperPreset::A4,
            scale_axis: ScaleAxis::Height,
            theme: UiTheme::Dark,
            mesh_generation: 0,
            hidden_components: std::collections::BTreeSet::new(),
            target_height_mm: 70.0,
            status_message: "Bereit".to_string(),
            current_project_path: None,
            last_directory: recent_files
                .first()
                .and_then(|p| p.parent())
                .map(Path::to_path_buf),
            recent_files,
            recent_store_path: store_path,
            custom_presets,
            presets_store_path,
            autosave_path,
            needs_fit_2d: true,
            active_drag: None,
            marquee_start_px: None,
            island_marquee_start_px: None,
            knife_start_px: None,
            split_verts_cache: None,
            quad_diag_cache: None,
        };
        ctrl.load_sample(SampleModel::Icosahedron);
        ctrl
    }
}

impl AppController {
    pub fn document(&self) -> &Document {
        self.engine.document()
    }

    pub fn set_tool(&mut self, tool: ToolMode) {
        self.cancel_island_drag();
        self.interaction.tool = tool;
        self.status_message = format!("Werkzeug: {}", tool.label());
    }

    pub fn is_dragging_island(&self) -> bool {
        self.active_drag.is_some()
    }

    pub fn is_rotating_island(&self) -> bool {
        self.active_drag.as_ref().is_some_and(|s| s.rotating)
    }

    pub fn is_dragging_flap_marquee(&self) -> bool {
        self.marquee_start_px.is_some()
    }

    pub fn is_dragging_island_marquee(&self) -> bool {
        self.island_marquee_start_px.is_some()
    }

    pub fn is_dragging_knife(&self) -> bool {
        self.knife_start_px.is_some()
    }

    /// Returns `true` if there are unsaved modifications since the last load or save.
    pub fn is_dirty(&self) -> bool {
        self.engine.is_dirty()
    }

    /// Overrides the autosave backup path (useful for deterministic tests).
    pub fn set_autosave_path(&mut self, path: Option<PathBuf>) {
        self.autosave_path = path;
    }

    /// Returns the active autosave backup path if configured.
    pub fn autosave_path(&self) -> Option<&Path> {
        self.autosave_path.as_deref()
    }

    /// Returns `true` if an autosave backup file currently exists on disk.
    pub fn has_autosave(&self) -> bool {
        self.autosave_path.as_deref().is_some_and(Path::exists)
    }

    /// Writes an automatic `.foldcraft` safety snapshot before major destructive operations
    /// when the document has unsaved edits.
    pub fn maybe_autosave_before_major_change(&mut self) {
        if !self.is_dirty() || self.engine.document().mesh.is_none() {
            return;
        }
        let Some(path) = self.autosave_path.as_deref() else {
            return;
        };
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = fs::create_dir_all(parent);
        }
        let _ = save_project_file(path, self.engine.document());
    }

    /// Restores the last autosave backup file into the active workspace.
    pub fn restore_autosave(&mut self) -> Result<(), String> {
        let path = self
            .autosave_path
            .clone()
            .ok_or_else(|| "Kein Autosave-Pfad konfiguriert".to_string())?;
        if !path.exists() {
            return Err("Keine Autosave-Sicherung vorhanden".to_string());
        }
        self.cancel_island_drag();
        self.interaction.selected_island = None;
        self.interaction.selected_islands.clear();
        self.interaction.selected_flap_edges.clear();
        self.clear_hover();

        let doc = load_project_file(&path)
            .map_err(|e| format!("Autosave laden fehlgeschlagen: {e}"))?;
        let name = doc.name.clone();
        if let Some(mesh) = doc.mesh.as_ref() {
            let size = mesh.bbox().size();
            self.target_height_mm = if size.z > 1e-6 {
                size.z * doc.config.scale
            } else {
                80.0
            };
        }
        self.paper_preset =
            paper_preset_for_dims(doc.config.page_width_mm, doc.config.page_height_mm);
        self.pdf_options.color_flaps = doc.config.flaps.color_flaps;
        self.engine = CommandEngine::new(doc);
        // Mark restored autosave as dirty (via one virtual untouched note? Wait — keep current_project_path unchanged so Save prompts if needed).
        self.mesh_generation = self.mesh_generation.wrapping_add(1);
        self.fit_3d_camera();
        self.needs_fit_2d = true;
        self.status_message = format!("Autosave wiederhergestellt: {name}");
        Ok(())
    }

    /// Loads one of the built-in procedural 3D models and unfolds it immediately.
    pub fn load_sample(&mut self, sample: SampleModel) {
        self.maybe_autosave_before_major_change();
        self.cancel_island_drag();
        self.interaction.selected_island = None;
        self.interaction.selected_islands.clear();
        self.interaction.selected_flap_edges.clear();
        self.clear_hover();
        self.current_project_path = None;

        let result = match sample {
            SampleModel::Cube => primitives::cube(40.0),
            SampleModel::TexturedCube => primitives::textured_cube(45.0),
            SampleModel::Tetrahedron => primitives::tetrahedron(60.0),
            SampleModel::Pyramid => primitives::pyramid(50.0, 50.0),
            SampleModel::Icosahedron => primitives::icosahedron(35.0),
            SampleModel::LPrism => primitives::l_prism(25.0),
        };
        match result {
            Ok(mesh) => {
                let name = sample.label().to_string();
                let size = mesh.bbox().size();
                self.target_height_mm = if size.z > 1e-6 { size.z } else { 60.0 };
                let _ = self.engine.execute(Command::LoadMesh { name, mesh });
                let _ = self.engine.execute(Command::UnfoldAll);
                self.engine.mark_saved();
                self.mesh_generation = self.mesh_generation.wrapping_add(1);
                self.fit_3d_camera();
                self.needs_fit_2d = true;
                self.status_message = format!("Beispiel geladen: {}", sample.label());
            }
            Err(err) => {
                self.status_message = format!("Fehler beim Erzeugen des Beispiels: {err}");
            }
        }
    }

    /// Returns the list of recently saved or opened files (most recent first).
    pub fn recent_files(&self) -> &[PathBuf] {
        &self.recent_files
    }

    /// Overrides the recent-files persistence file path (useful for deterministic tests).
    pub fn set_recent_files_store_path(&mut self, store_path: Option<PathBuf>) {
        self.recent_files = store_path
            .as_deref()
            .map_or_default(load_recent_files_from_path);
        self.recent_store_path = store_path;
    }

    /// Records `path` at the top of the recent files list and persists it to disk.
    pub fn record_recent_file(&mut self, path: &Path) {
        let normalized = normalize_recent_path(path);
        self.recent_files.retain(|p| p != &normalized && p != path);
        self.recent_files.insert(0, normalized);
        self.recent_files.truncate(MAX_RECENT_FILES);
        self.persist_recent_files();
    }

    /// Removes a missing or unwanted entry from the recent files list and persists the change.
    pub fn remove_recent_file(&mut self, path: &Path) {
        self.recent_files.retain(|p| p != path);
        self.persist_recent_files();
    }

    /// Clears all entries from the recent files list and persists the empty list.
    pub fn clear_recent_files(&mut self) {
        self.recent_files.clear();
        self.persist_recent_files();
    }

    /// Opens a file from the recent-files list, automatically pruning it if it no longer exists.
    pub fn open_recent_file(&mut self, path: &Path) -> Result<(), String> {
        if !path.exists() {
            self.remove_recent_file(path);
            let msg = format!("Datei nicht gefunden (aus Liste entfernt): {}", path.display());
            self.status_message.clone_from(&msg);
            return Err(msg);
        }
        self.open_mesh_file(path)
    }

    fn persist_recent_files(&self) {
        if let Some(store_path) = self.recent_store_path.as_deref() {
            let _ = save_recent_files_to_path(store_path, &self.recent_files);
        }
    }

    /// Loads a `.step`, `.stp`, `.3mf`, `.obj`, `.stl`, `.gltf`, `.glb`, or `.foldcraft` file from disk.
    pub fn open_mesh_file(&mut self, path: &Path) -> Result<(), String> {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map_or_default(str::to_ascii_lowercase);
        if ext == "foldcraft" {
            return self.open_project_file(path);
        }

        self.maybe_autosave_before_major_change();
        self.cancel_island_drag();
        self.interaction.selected_island = None;
        self.interaction.selected_islands.clear();
        self.interaction.selected_flap_edges.clear();
        self.clear_hover();

        let mesh = load_mesh_file(path).map_err(|e| format!("Import fehlgeschlagen: {e}"))?;
        let comp_info = if mesh.has_components() {
            format!(" · {} Komponente(n)", mesh.components().len())
        } else {
            String::new()
        };
        let mat_info = if mesh.has_textures() {
            format!(" · {} Material(ien) mit Textur", mesh.materials().len())
        } else if mesh.has_materials() {
            format!(" · {} Material(ien)", mesh.materials().len())
        } else {
            String::new()
        };
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Modell")
            .to_string();
        let size = mesh.bbox().size();
        self.target_height_mm = if size.z > 1e-6 { size.z } else { 80.0 };

        self.engine
            .execute(Command::LoadMesh {
                name: name.clone(),
                mesh,
            })
            .map_err(|e| e.to_string())?;
        let cad_plate_info = if matches!(ext.as_str(), "3mf" | "step" | "stp") {
            self.engine.set_scale_without_unfold(1.0);
            let _ = self.engine.execute(Command::AutoDetectCadComponents {
                max_thickness_mm: 2.5,
            });
            let detected = self.engine.document().component_modes.len();
            if detected > 0 {
                format!(" · {detected} CAD-Teil(e) erkannt (Platten/Röhren)")
            } else {
                String::new()
            }
        } else {
            String::new()
        };
        self.engine.mark_saved();
        self.hidden_components.clear();

        let normalized = normalize_recent_path(path);
        self.current_project_path = None;
        self.last_directory = normalized.parent().map(Path::to_path_buf);
        self.record_recent_file(&normalized);
        self.mesh_generation = self.mesh_generation.wrapping_add(1);
        self.fit_3d_camera();
        self.needs_fit_2d = true;
        self.status_message = format!(
            "Geladen: {name}{comp_info}{cad_plate_info}{mat_info} – bereit zum Abwickeln ({})",
            normalized.display()
        );
        Ok(())
    }

    /// Saves the complete current `Document` (mesh, textures, exact unfolded islands, seams,
    /// flaps, transforms) to a `.foldcraft` file and remembers it as the active project path.
    pub fn save_project_file(&mut self, path: &Path) -> Result<(), String> {
        self.commit_island_drag();
        let raw_target = if path.extension().is_none() {
            path.with_extension("foldcraft")
        } else {
            path.to_path_buf()
        };
        let target = normalize_recent_path(&raw_target);
        save_project_file(&target, self.engine.document())
            .map_err(|e| format!("Projekt speichern fehlgeschlagen: {e}"))?;
        self.engine.mark_saved();
        self.current_project_path = Some(target.clone());
        self.last_directory = target.parent().map(Path::to_path_buf);
        self.record_recent_file(&target);
        self.status_message = format!("Projekt gespeichert: {}", target.display());
        Ok(())
    }

    /// Saves directly to `current_project_path` without opening a dialog.
    ///
    /// Returns `Ok(true)` if saved directly, or `Ok(false)` if no project path is set yet
    /// (caller should then show a "Save As" file dialog).
    pub fn save_current_project(&mut self) -> Result<bool, String> {
        let Some(path) = self.current_project_path.clone() else {
            return Ok(false);
        };
        self.save_project_file(&path)?;
        Ok(true)
    }

    /// Loads a `.foldcraft` project file, restoring mesh, textures, exact unfolded islands,
    /// manual seams, flaps, and 2D layout.
    pub fn open_project_file(&mut self, path: &Path) -> Result<(), String> {
        self.maybe_autosave_before_major_change();
        self.cancel_island_drag();
        self.interaction.selected_island = None;
        self.interaction.selected_islands.clear();
        self.interaction.selected_flap_edges.clear();
        self.clear_hover();

        let normalized = normalize_recent_path(path);
        let doc = load_project_file(&normalized)
            .map_err(|e| format!("Projekt laden fehlgeschlagen: {e}"))?;
        let name = doc.name.clone();
        if let Some(mesh) = doc.mesh.as_ref() {
            let size = mesh.bbox().size();
            self.target_height_mm = if size.z > 1e-6 {
                size.z * doc.config.scale
            } else {
                80.0
            };
        }
        self.paper_preset =
            paper_preset_for_dims(doc.config.page_width_mm, doc.config.page_height_mm);
        self.pdf_options.color_flaps = doc.config.flaps.color_flaps;
        self.engine = CommandEngine::new(doc);
        self.engine.mark_saved();
        self.current_project_path = Some(normalized.clone());
        self.last_directory = normalized.parent().map(Path::to_path_buf);
        self.record_recent_file(&normalized);
        self.mesh_generation = self.mesh_generation.wrapping_add(1);
        self.fit_3d_camera();
        self.needs_fit_2d = true;
        self.status_message = format!("Projekt geöffnet: {name} ({})", normalized.display());
        Ok(())
    }

    /// Exports the currently unfolded 2D pattern (including materials & baked UV textures) as a 1:1 mm SVG.
    pub fn export_svg_file(&mut self, path: &Path) -> Result<(), String> {
        let doc = self.engine.document();
        let pattern = doc
            .pattern
            .as_ref()
            .ok_or_else(|| "Kein abgewickeltes Schnittmuster vorhanden".to_string())?;
        let materials = doc.mesh.as_deref().map_or(&[][..], foldcraft_core::Mesh::materials);
        let opts = SvgExportOptions {
            show_cut_lines: self.pdf_options.show_cut_lines,
            cut_stroke_mm: self.pdf_options.cut_stroke_mm,
            cut_color_gray: self.pdf_options.cut_color_gray,
            fold_stroke_mm: self.pdf_options.fold_stroke_mm,
            show_fold_lines: self.pdf_options.show_fold_lines,
            show_flat_edges: self.view_2d.show_flat_edges,
            fill_faces: self.view_2d.fill_islands,
            show_textures: self.view_2d.show_textures && self.pdf_options.show_textures,
            bleed_mm: self.pdf_options.bleed_mm,
            texture_dpi: self.pdf_options.texture_dpi,
            show_flaps: self.view_2d.show_flaps && doc.config.flaps.enabled,
            color_flaps: doc.config.flaps.color_flaps,
            show_island_labels: self.pdf_options.show_island_labels,
            show_component_names: self.pdf_options.show_component_names,
            show_edge_ids: self.pdf_options.show_edge_ids,
            show_assembly_guides: self.pdf_options.show_assembly_guides,
            plotter_mode: self.svg_plotter_mode,
            ..SvgExportOptions::default()
        };
        write_svg_file_with_materials(path, pattern, materials, &doc.name, &opts)
            .map_err(|e| format!("SVG-Export fehlgeschlagen: {e}"))?;
        self.status_message = format!("SVG exportiert: {}", path.display());
        Ok(())
    }

    /// Exports the currently unfolded 2D pattern as an ASCII DXF R12 file with semantic layers.
    pub fn export_dxf_file(&mut self, path: &Path) -> Result<(), String> {
        let doc = self.engine.document();
        let pattern = doc
            .pattern
            .as_ref()
            .ok_or_else(|| "Kein abgewickeltes Schnittmuster vorhanden".to_string())?;
        let opts = DxfExportOptions {
            show_flaps: self.view_2d.show_flaps && doc.config.flaps.enabled,
            show_flat_edges: self.view_2d.show_flat_edges,
        };
        write_dxf_file(path, pattern, &opts)
            .map_err(|e| format!("DXF-Export fehlgeschlagen: {e}"))?;
        self.status_message = format!("DXF exportiert: {}", path.display());
        Ok(())
    }

    /// Exports the currently unfolded 2D pattern (including materials & baked UV textures) as a 1:1 mm multi-page PDF.
    pub fn export_pdf_file(&mut self, path: &Path) -> Result<PdfExportSummary, String> {
        let doc = self.engine.document();
        let pattern = doc
            .pattern
            .as_ref()
            .ok_or_else(|| "Kein abgewickeltes Schnittmuster vorhanden".to_string())?;
        let materials = doc.mesh.as_deref().map_or(&[][..], foldcraft_core::Mesh::materials);
        let mut opts = self.pdf_options.clone();
        opts.fill_faces = self.view_2d.fill_islands;
        opts.show_textures = self.view_2d.show_textures && self.pdf_options.show_textures;
        opts.show_flaps = self.view_2d.show_flaps && doc.config.flaps.enabled;
        opts.color_flaps = doc.config.flaps.color_flaps;
        opts.min_fold_angle_deg = self.view_2d.min_fold_angle_deg;

        let summary =
            write_pdf_file_with_materials(path, pattern, materials, &doc.config, &doc.name, &opts)
                .map_err(|e| format!("PDF-Export fehlgeschlagen: {e}"))?;
        self.status_message = format!(
            "PDF exportiert ({} Seite(n)): {}",
            summary.page_count,
            path.display()
        );
        Ok(summary)
    }

    /// Exports a colored printable A4 PDF assembly guide (`Bauanleitung`) for the current model.
    pub fn export_guide_pdf_file(&mut self, path: &Path) -> Result<GuidePdfSummary, String> {
        let doc = self.engine.document();
        let mesh = doc
            .mesh
            .as_deref()
            .ok_or_else(|| "Kein 3D-Modell geladen".to_string())?;
        let pattern = doc
            .pattern
            .as_ref()
            .ok_or_else(|| "Kein abgewickeltes Schnittmuster vorhanden".to_string())?;

        let summary = write_guide_pdf_file(
            path,
            mesh,
            pattern,
            &doc.config,
            &doc.name,
            &self.guide_options,
        )
        .map_err(|e| format!("Bauanleitung-Export fehlgeschlagen: {e}"))?;
        self.status_message = format!(
            "Bauanleitung exportiert ({} Seite(n), {} Schritte): {}",
            summary.page_count,
            summary.step_count,
            path.display()
        );
        Ok(summary)
    }

    /// Applies custom paper dimensions and printable margin in millimeters.
    pub fn set_custom_paper_mm(&mut self, width_mm: f64, height_mm: f64, margin_mm: f64) {
        self.cancel_island_drag();
        self.paper_preset = PaperPreset::Custom;
        let mut cfg = self.engine.document().config;
        cfg.page_width_mm = width_mm.clamp(50.0, 2000.0);
        cfg.page_height_mm = height_mm.clamp(50.0, 2000.0);
        cfg.page_margin_mm = margin_mm.clamp(0.0, cfg.page_width_mm.min(cfg.page_height_mm) * 0.35);
        if let Err(err) = self.engine.execute(Command::UpdateConfig(cfg)) {
            self.status_message = format!("Papierformat-Fehler: {err}");
        } else {
            self.needs_fit_2d = true;
            self.status_message = format!(
                "Papierformat: {:.0}×{:.0} mm (Rand {:.0} mm)",
                cfg.page_width_mm, cfg.page_height_mm, cfg.page_margin_mm
            );
        }
    }

    /// Re-runs automatic unfolding on the current mesh.
    pub fn reunfold(&mut self) {
        self.maybe_autosave_before_major_change();
        self.cancel_island_drag();
        match self.engine.execute(Command::UnfoldAll) {
            Ok(()) => {
                self.clamp_selected_island();
                self.needs_fit_2d = true;
                self.status_message = "Modell neu abgewickelt".to_string();
            }
            Err(err) => {
                self.status_message = format!("Abwicklung fehlgeschlagen: {err}");
            }
        }
    }

    /// Clears all manual cuts and joins and restores the default automatic spanning tree.
    pub fn reset_seams(&mut self) {
        self.maybe_autosave_before_major_change();
        self.cancel_island_drag();
        match self.engine.execute(Command::ResetSeams) {
            Ok(()) => {
                self.clamp_selected_island();
                self.needs_fit_2d = true;
                self.status_message = "Alle manuellen Schnittnähte zurückgesetzt".to_string();
            }
            Err(err) => {
                self.status_message = format!("Zurücksetzen fehlgeschlagen: {err}");
            }
        }
    }

    /// Cycles glue flap placement (`Auto -> SideB -> None -> SideA`) for a cut edge.
    pub fn cycle_edge_flap(&mut self, edge_id: usize) {
        self.cancel_island_drag();
        let is_cut = self
            .engine
            .document()
            .pattern
            .as_ref()
            .is_some_and(|p| p.cut_edges.contains(&edge_id));
        if !is_cut {
            self.status_message = format!("Kante #{edge_id} ist eine Faltkante (keine Schnittnaht)");
            return;
        }
        match self.engine.execute(Command::CycleEdgeFlap(edge_id)) {
            Ok(()) => {
                let placement = self
                    .engine
                    .document()
                    .flap_overrides
                    .get(&edge_id)
                    .copied()
                    .unwrap_or(FlapPlacement::Auto);
                self.status_message =
                    format!("Klebelasche an Kante #{edge_id}: {}", placement.label());
            }
            Err(err) => {
                self.status_message = format!("Laschen-Fehler: {err}");
            }
        }
    }

    /// Updates global glue flap configuration (width, angle, style, enabled) in place.
    pub fn update_flap_config(&mut self, flap_cfg: FlapConfig) {
        self.cancel_island_drag();
        match self.engine.execute(Command::UpdateFlapConfig(flap_cfg)) {
            Ok(()) => {
                let count = self
                    .engine
                    .document()
                    .pattern
                    .as_ref()
                    .map_or(0, foldcraft_core::UnfoldedPattern::total_flap_count);
                self.status_message = format!(
                    "Klebelaschen aktualisiert: {} ({:.1} mm, {:.0}° · {} Laschen)",
                    flap_cfg.style.label(),
                    flap_cfg.width_mm,
                    flap_cfg.angle_deg,
                    count
                );
            }
            Err(err) => {
                self.status_message = format!("Laschen-Einstellung fehlgeschlagen: {err}");
            }
        }
    }

    /// Resets all manual per-edge flap overrides back to automatic collision-free placement.
    pub fn reset_flaps(&mut self) {
        self.cancel_island_drag();
        match self.engine.execute(Command::ResetFlaps) {
            Ok(()) => {
                self.status_message = "Alle Klebelaschen auf Automatik zurückgesetzt".to_string();
            }
            Err(err) => {
                self.status_message = format!("Zurücksetzen fehlgeschlagen: {err}");
            }
        }
    }

    /// Switches unfolding strategy (Compact, Strips, Rings Z/Y/X) and re-unfolds.
    pub fn set_unfold_strategy(&mut self, strategy: UnfoldStrategy) {
        self.cancel_island_drag();
        let mut cfg = self.engine.document().config;
        if cfg.strategy == strategy {
            return;
        }
        cfg.strategy = strategy;
        if strategy.is_strip_like() {
            cfg.auto_align_islands = true;
        }
        match self.engine.execute(Command::UpdateConfig(cfg)) {
            Ok(()) => {
                self.clamp_selected_island();
                self.needs_fit_2d = true;
                let islands = self
                    .engine
                    .document()
                    .pattern
                    .as_ref()
                    .map_or(0, |p| p.islands.len());
                self.status_message = format!(
                    "Abwicklungs-Modus: {} → {islands} Insel(n)",
                    strategy.label()
                );
            }
            Err(err) => {
                self.status_message = format!("Abwicklungs-Fehler: {err}");
            }
        }
    }

    /// Toggles automatic horizontal alignment of unfolded islands along their longest axis.
    pub fn set_auto_align(&mut self, enabled: bool) {
        self.cancel_island_drag();
        let mut cfg = self.engine.document().config;
        cfg.auto_align_islands = enabled;
        match self.engine.execute(Command::UpdateConfig(cfg)) {
            Ok(()) => {
                self.needs_fit_2d = true;
                self.status_message = if enabled {
                    "Streifen werden automatisch waagerecht ausgerichtet".to_string()
                } else {
                    "Automatische Streifen-Ausrichtung deaktiviert".to_string()
                };
            }
            Err(err) => {
                self.status_message = format!("Einstellungs-Fehler: {err}");
            }
        }
    }

    /// Sets the maximum allowed 2D bend ("Knick") angle in degrees along unfolded strips/rings.
    pub fn set_strip_max_bend_deg(&mut self, max_bend_deg: f64) {
        self.cancel_island_drag();
        let clamped = max_bend_deg.clamp(0.0, 180.0);
        let mut cfg = self.engine.document().config;
        if (cfg.strip_max_bend_deg - clamped).abs() < 1e-6 {
            return;
        }
        cfg.strip_max_bend_deg = clamped;
        match self.engine.execute(Command::UpdateConfig(cfg)) {
            Ok(()) => {
                self.clamp_selected_island();
                self.needs_fit_2d = true;
                let islands = self
                    .engine
                    .document()
                    .pattern
                    .as_ref()
                    .map_or(0, |p| p.islands.len());
                self.status_message =
                    format!("Max. Streifen-Knickwinkel: {clamped:.0}° → {islands} Insel(n)");
            }
            Err(err) => {
                self.status_message = format!("Knickwinkel-Fehler: {err}");
            }
        }
    }

    /// Sets the minimum target ribbon width (mm) for automatically merging thin parallel strips.
    pub fn set_min_strip_width_mm(&mut self, min_width_mm: f64) {
        self.cancel_island_drag();
        let clamped = min_width_mm.clamp(0.0, 100.0);
        let mut cfg = self.engine.document().config;
        if (cfg.min_strip_width_mm - clamped).abs() < 1e-6 {
            return;
        }
        cfg.min_strip_width_mm = clamped;
        match self.engine.execute(Command::UpdateConfig(cfg)) {
            Ok(()) => {
                self.clamp_selected_island();
                self.needs_fit_2d = true;
                let islands = self
                    .engine
                    .document()
                    .pattern
                    .as_ref()
                    .map_or(0, |p| p.islands.len());
                self.status_message = if clamped <= 0.1 {
                    format!("Auto-Merge dünner Streifen deaktiviert → {islands} Insel(n)")
                } else {
                    format!("Mindest-Streifenbreite: {clamped:.0} mm → {islands} Insel(n)")
                };
            }
            Err(err) => {
                self.status_message = format!("Streifenbreiten-Fehler: {err}");
            }
        }
    }

    /// Applies strategy, flap side rule, bend limit, min strip width, and auto-align in a single
    /// atomic unfold & undo step (used by the manual "Neu abwickeln" button in the desktop app).
    #[allow(clippy::too_many_arguments)]
    pub fn apply_unfold_settings(
        &mut self,
        strategy: UnfoldStrategy,
        side_rule: FlapSideRule,
        max_bend_deg: f64,
        min_strip_width_mm: f64,
        small_island_max_mm: f64,
        small_island_max_cells: usize,
        auto_align: bool,
    ) {
        self.maybe_autosave_before_major_change();
        self.cancel_island_drag();
        let mut cfg = self.engine.document().config;
        cfg.strategy = strategy;
        cfg.flaps.side_rule = side_rule;
        cfg.strip_max_bend_deg = max_bend_deg.clamp(0.0, 180.0);
        cfg.min_strip_width_mm = min_strip_width_mm.clamp(0.0, 100.0);
        cfg.small_island_max_mm = small_island_max_mm.clamp(0.0, 200.0);
        cfg.small_island_max_cells = small_island_max_cells.min(128);
        cfg.auto_align_islands = auto_align;
        match self.engine.execute(Command::UpdateConfig(cfg)) {
            Ok(()) => {
                self.clamp_selected_island();
                self.needs_fit_2d = true;
                let (islands, flaps) = self.engine.document().pattern.as_ref().map_or((0, 0), |p| {
                    let f: usize = p.islands.iter().map(|i| i.flaps.len()).sum();
                    (p.islands.len(), f)
                });
                self.status_message = format!(
                    "Neu abgewickelt ({}): {islands} Insel(n), {flaps} Lasche(n)",
                    strategy.label()
                );
            }
            Err(err) => {
                self.status_message = format!("Abwicklungs-Fehler: {err}");
            }
        }
    }

    /// Updates the coplanar / quad-merging dihedral threshold (in degrees) in the active config.
    pub fn set_flat_angle_threshold_deg(&mut self, deg: f64) {
        let clamped = deg.clamp(0.1, 45.0);
        let mut cfg = self.engine.document().config;
        cfg.flat_angle_threshold_deg = clamped;
        match self.engine.execute(Command::UpdateConfig(cfg)) {
            Ok(()) => {
                self.clamp_selected_island();
                self.needs_fit_2d = true;
                self.status_message = format!("Flach-Winkel (Quads): {clamped:.1}°");
            }
            Err(err) => {
                self.status_message = format!("Flach-Winkel fehlgeschlagen: {err}");
            }
        }
    }

    /// Updates automatic small-island attachment thresholds (`max_mm` and `max_cells`).
    pub fn set_small_island_merge(&mut self, max_mm: f64, max_cells: usize) {
        let clamped_mm = max_mm.clamp(0.0, 200.0);
        let clamped_cells = max_cells.min(128);
        let mut cfg = self.engine.document().config;
        if (cfg.small_island_max_mm - clamped_mm).abs() < 1e-6
            && cfg.small_island_max_cells == clamped_cells
        {
            return;
        }
        cfg.small_island_max_mm = clamped_mm;
        cfg.small_island_max_cells = clamped_cells;
        match self.engine.execute(Command::UpdateConfig(cfg)) {
            Ok(()) => {
                self.clamp_selected_island();
                self.needs_fit_2d = true;
                let islands = self
                    .engine
                    .document()
                    .pattern
                    .as_ref()
                    .map_or(0, |p| p.islands.len());
                self.status_message = if clamped_mm <= 0.1 || clamped_cells == 0 {
                    format!("Mini-Insel-Zusammenführung aus → {islands} Insel(n)")
                } else {
                    format!(
                        "Mini-Inseln bis {clamped_mm:.0} mm / {clamped_cells} Zellen → {islands} Insel(n)"
                    )
                };
            }
            Err(err) => {
                self.status_message = format!("Mini-Insel-Fehler: {err}");
            }
        }
    }

    /// One-click preset for productive papercraft: Strips + Auto-Align + One-Sided Top Flaps.
    pub fn apply_strip_one_side_preset(&mut self) {
        self.maybe_autosave_before_major_change();
        self.cancel_island_drag();
        let mut cfg = self.engine.document().config;
        cfg.strategy = UnfoldStrategy::Strips;
        cfg.auto_align_islands = true;
        cfg.flaps.enabled = true;
        cfg.flaps.side_rule = FlapSideRule::OneSideTop;
        match self.engine.execute(Command::UpdateConfig(cfg)) {
            Ok(()) => {
                self.clamp_selected_island();
                self.needs_fit_2d = true;
                let (islands, flaps) = self
                    .engine
                    .document()
                    .pattern
                    .as_ref()
                    .map_or((0, 0), |p| (p.islands.len(), p.total_flap_count()));
                self.status_message = format!(
                    "Streifen + Einseitige Laschen (Oben): {islands} Streifen, {flaps} Laschen"
                );
            }
            Err(err) => {
                self.status_message = format!("Preset-Fehler: {err}");
            }
        }
    }

    /// Returns all built-in unfolding presets followed by user-saved custom presets.
    pub fn unfold_presets(&self) -> Vec<UnfoldPreset> {
        let mut out = builtin_unfold_presets();
        out.extend(self.custom_presets.iter().cloned());
        out
    }

    /// Saves or overwrites a user-defined unfolding preset on disk (rejecting built-in names).
    pub fn save_custom_unfold_preset(&mut self, mut preset: UnfoldPreset) -> Result<(), String> {
        let clean_name = sanitize_preset_name(&preset.name);
        if clean_name.is_empty() {
            return Err("Bitte einen Namen für das Preset eingeben.".to_string());
        }
        if builtin_unfold_presets()
            .iter()
            .any(|b| b.name.eq_ignore_ascii_case(&clean_name))
        {
            return Err(format!(
                "„{clean_name}“ ist ein vorgefertigtes Preset – bitte einen anderen Namen wählen."
            ));
        }
        preset.name.clone_from(&clean_name);
        preset.builtin = false;
        if let Some(existing) = self
            .custom_presets
            .iter_mut()
            .find(|p| p.name.eq_ignore_ascii_case(&clean_name))
        {
            *existing = preset;
        } else {
            self.custom_presets.push(preset);
        }
        if let Some(path) = self.presets_store_path.as_deref() {
            save_custom_presets_to_path(path, &self.custom_presets)
                .map_err(|e| format!("Preset konnte nicht gespeichert werden: {e}"))?;
        }
        self.status_message = format!("Preset „{clean_name}“ gespeichert");
        Ok(())
    }

    /// Deletes a user-defined unfolding preset by name. Returns `true` if one was removed.
    pub fn delete_custom_unfold_preset(&mut self, name: &str) -> bool {
        let before = self.custom_presets.len();
        self.custom_presets
            .retain(|p| !p.name.eq_ignore_ascii_case(name));
        if self.custom_presets.len() == before {
            return false;
        }
        if let Some(path) = self.presets_store_path.as_deref() {
            let _ = save_custom_presets_to_path(path, &self.custom_presets);
        }
        self.status_message = format!("Preset „{name}“ gelöscht");
        true
    }

    /// Prepares controller state before spawning a background engine command (autosave + cancel drag).
    pub fn prepare_background_command(&mut self) {
        self.maybe_autosave_before_major_change();
        self.cancel_island_drag();
    }

    /// Commits a finished background `CommandEngine` snapshot while preserving undo/redo history.
    pub fn finish_background_command(&mut self, new_engine: CommandEngine, status_message: String) {
        self.engine = new_engine;
        self.clamp_selected_island();
        self.needs_fit_2d = true;
        self.status_message = status_message;
    }

    /// Updates the automatic one-sided glue flap rule in place.
    pub fn set_flap_side_rule(&mut self, rule: FlapSideRule) {
        let mut flap_cfg = self.engine.document().config.flaps;
        if flap_cfg.side_rule == rule {
            return;
        }
        flap_cfg.side_rule = rule;
        self.update_flap_config(flap_cfg);
    }

    /// Cycles glue flap placement for the entire contiguous seam chain containing `edge_id`.
    pub fn cycle_seam_chain_flaps(&mut self, edge_id: usize) {
        self.cancel_island_drag();
        let chain_len = self
            .engine
            .document()
            .pattern
            .as_ref()
            .map_or(0, |p| find_seam_chain(&p.islands, edge_id).len());
        if chain_len == 0 {
            self.status_message = format!("Kante #{edge_id} ist keine Schnittnaht");
            return;
        }
        match self.engine.execute(Command::CycleSeamChainFlaps(edge_id)) {
            Ok(()) => {
                let placement = self
                    .engine
                    .document()
                    .flap_overrides
                    .get(&edge_id)
                    .copied()
                    .unwrap_or(FlapPlacement::Auto);
                self.status_message = format!(
                    "Naht-Kette ({chain_len} Kanten): {}",
                    placement.label()
                );
            }
            Err(err) => {
                self.status_message = format!("Naht-Ketten-Fehler: {err}");
            }
        }
    }

    /// Applies a one-click batch flap action (`AllOn`, `AllOff`, `FlipAll`, `OnlyTop`...) to an island.
    pub fn apply_island_flaps(&mut self, island_id: usize, action: IslandFlapAction) {
        self.cancel_island_drag();
        match self.engine.execute(Command::SetIslandFlaps {
            island_id,
            action,
        }) {
            Ok(()) => {
                let flaps = self
                    .engine
                    .document()
                    .pattern
                    .as_ref()
                    .and_then(|p| p.islands.get(island_id))
                    .map_or(0, |i| i.flaps.len());
                self.status_message = format!(
                    "Insel #{}: {} ({flaps} Laschen aktiv)",
                    island_id + 1,
                    action.label()
                );
            }
            Err(err) => {
                self.status_message = format!("Insel-Laschen-Fehler: {err}");
            }
        }
    }

    /// Aligns all islands horizontally along their longest axis and re-packs cleanly.
    pub fn align_islands(&mut self) {
        self.cancel_island_drag();
        match self.engine.execute(Command::AlignIslands) {
            Ok(()) => {
                self.needs_fit_2d = true;
                self.status_message = "Alle Streifen waagerecht ausgerichtet & gepackt".to_string();
            }
            Err(err) => {
                self.status_message = format!("Ausrichten fehlgeschlagen: {err}");
            }
        }
    }

    /// Re-packs all 2D islands cleanly using multi-page flap-aware shelf packing.
    pub fn auto_pack_islands(&mut self) {
        self.cancel_island_drag();
        match self.engine.execute(Command::AutoPackIslands) {
            Ok(()) => {
                self.needs_fit_2d = true;
                self.status_message = "Inseln überlappungsfrei über Seiten angeordnet".to_string();
            }
            Err(err) => {
                self.status_message = format!("Auto-Pack fehlgeschlagen: {err}");
            }
        }
    }

    /// Updates minimum island clearance (mm) and re-packs islands without losing manual edits.
    pub fn set_island_spacing_mm(&mut self, spacing_mm: f64) {
        self.cancel_island_drag();
        let clamped = spacing_mm.clamp(0.0, 50.0);
        match self.engine.execute(Command::SetIslandSpacing(clamped)) {
            Ok(()) => {
                self.needs_fit_2d = true;
                self.status_message =
                    format!("Insel-Abstand: {clamped:.1} mm (neu angeordnet)");
            }
            Err(err) => {
                self.status_message = format!("Abstand-Fehler: {err}");
            }
        }
    }

    /// Cuts or joins an entire 3D edge loop starting at `edge_id` in one Undo step.
    pub fn toggle_edge_loop(&mut self, edge_id: usize) {
        self.cancel_island_drag();
        let flat_rad = self
            .engine
            .document()
            .config
            .flat_angle_threshold_deg
            .to_radians();
        let loop_len = self
            .engine
            .document()
            .mesh
            .as_ref()
            .map_or(0, |m| find_edge_loop(m, edge_id, flat_rad).len());
        let was_joined = self
            .engine
            .document()
            .pattern
            .as_ref()
            .is_some_and(|p| p.joined_edges.contains(&edge_id));

        match self.engine.execute(Command::ToggleEdgeLoop(edge_id)) {
            Ok(()) => {
                self.clamp_selected_island();
                let island_count = self
                    .engine
                    .document()
                    .pattern
                    .as_ref()
                    .map_or(0, |p| p.islands.len());
                let action = if was_joined { "getrennt (Cut)" } else { "verbunden (Join)" };
                self.status_message = format!(
                    "Kanten-Schleife ({loop_len} Kanten) {action} → {island_count} Insel(n)"
                );
            }
            Err(err) => {
                self.status_message = format!("Kanten-Schleife fehlgeschlagen: {err}");
            }
        }
    }

    /// Toggles Cut/Join on a 3D mesh edge and reports the resulting seam status.
    pub fn toggle_edge_seam(&mut self, edge_id: usize) {
        self.cancel_island_drag();
        let was_joined = self
            .engine
            .document()
            .pattern
            .as_ref()
            .is_some_and(|p| p.joined_edges.contains(&edge_id));

        match self.engine.execute(Command::ToggleCutEdge(edge_id)) {
            Ok(()) => {
                self.clamp_selected_island();
                let is_joined = self
                    .engine
                    .document()
                    .pattern
                    .as_ref()
                    .is_some_and(|p| p.joined_edges.contains(&edge_id));
                let island_count = self
                    .engine
                    .document()
                    .pattern
                    .as_ref()
                    .map_or(0, |p| p.islands.len());

                if was_joined && !is_joined {
                    self.status_message =
                        format!("Kante #{edge_id} getrennt (Cut) → {island_count} Insel(n)");
                } else if !was_joined && is_joined {
                    self.status_message =
                        format!("Kante #{edge_id} verbunden (Join) → {island_count} Insel(n)");
                } else if !was_joined {
                    self.status_message = format!(
                        "Kante #{edge_id} konnte wegen 2D-Überlappung oder Rand nicht verbunden werden"
                    );
                }
            }
            Err(err) => {
                self.status_message = format!("Cut/Join fehlgeschlagen: {err}");
            }
        }
    }

    /// Rotates all currently selected 2D island(s) by `degrees` (around their combined center when multiple are selected).
    pub fn rotate_selected_island_deg(&mut self, degrees: f64) {
        let selected = self.interaction.all_selected_islands();
        if selected.is_empty() {
            self.status_message = "Keine Insel ausgewählt".to_string();
            return;
        }
        let delta_rad = degrees.to_radians();
        if selected.len() == 1 {
            let island_id = selected[0];
            match self.engine.execute(Command::RotateIsland {
                island_id,
                delta_rad,
            }) {
                Ok(()) => {
                    self.status_message =
                        format!("Insel #{} um {degrees:+.0}° gedreht", island_id + 1);
                }
                Err(err) => {
                    self.status_message = format!("Drehen fehlgeschlagen: {err}");
                }
            }
            return;
        }

        let Some(pat) = self.engine.document().pattern.as_ref() else {
            return;
        };
        let mut group_bbox = foldcraft_math::BBox2::empty();
        let mut initial: Vec<(usize, Transform2D)> = Vec::with_capacity(selected.len());
        for &iid in &selected {
            if let Some(island) = pat.islands.iter().find(|i| i.id == iid) {
                let bb = island.sheet_bbox();
                if bb.is_valid() {
                    group_bbox.expand_point(bb.min);
                    group_bbox.expand_point(bb.max);
                }
                initial.push((iid, island.transform));
            }
        }
        if initial.is_empty() || !group_bbox.is_valid() {
            return;
        }
        let pivot = group_bbox.center();
        let updated: Vec<(usize, Transform2D)> = initial
            .into_iter()
            .map(|(iid, start_tr)| {
                let mut next = start_tr;
                next.rotation_rad = start_tr.rotation_rad + delta_rad;
                let offset = start_tr.translation - pivot;
                next.translation = pivot + offset.rotate(delta_rad);
                (iid, next)
            })
            .collect();
        let count = updated.len();
        match self.engine.execute(Command::SetIslandTransforms(updated)) {
            Ok(()) => {
                self.status_message = format!("{count} Inseln um {degrees:+.0}° gedreht");
            }
            Err(err) => {
                self.status_message = format!("Drehen fehlgeschlagen: {err}");
            }
        }
    }

    /// Applies an `IslandFlapAction` to all currently selected islands.
    pub fn apply_selected_islands_flaps(&mut self, action: IslandFlapAction) {
        let selected = self.interaction.all_selected_islands();
        if selected.is_empty() {
            self.status_message = "Keine Insel ausgewählt".to_string();
            return;
        }
        for iid in selected {
            self.apply_island_flaps(iid, action);
        }
    }

    /// Aligns or evenly distributes all currently selected 2D islands in one atomic Undo/Redo step.
    #[allow(clippy::too_many_lines)]
    pub fn align_selected_islands(&mut self, mode: IslandAlignMode) {
        let selected = self.interaction.all_selected_islands();
        let min_count = match mode {
            IslandAlignMode::DistributeH | IslandAlignMode::DistributeV => 3,
            _ => 2,
        };
        if selected.len() < min_count {
            self.status_message = format!("Mindestens {min_count} Inseln auswählen");
            return;
        }
        let Some(pat) = self.engine.document().pattern.as_ref() else {
            return;
        };

        let mut items: Vec<(usize, Transform2D, foldcraft_math::BBox2)> =
            Vec::with_capacity(selected.len());
        let mut group = foldcraft_math::BBox2::empty();
        for &iid in &selected {
            if let Some(island) = pat.islands.iter().find(|i| i.id == iid) {
                let bb = island.sheet_bbox();
                if bb.is_valid() {
                    group.expand_point(bb.min);
                    group.expand_point(bb.max);
                    items.push((iid, island.transform, bb));
                }
            }
        }
        if items.len() < min_count || !group.is_valid() {
            return;
        }

        let updates: Vec<(usize, Transform2D)> = match mode {
            IslandAlignMode::Left => items
                .into_iter()
                .map(|(iid, mut tr, bb)| {
                    tr.translation.x += group.min.x - bb.min.x;
                    (iid, tr)
                })
                .collect(),
            IslandAlignMode::Right => items
                .into_iter()
                .map(|(iid, mut tr, bb)| {
                    tr.translation.x += group.max.x - bb.max.x;
                    (iid, tr)
                })
                .collect(),
            IslandAlignMode::CenterX => {
                let cx = group.center().x;
                items
                    .into_iter()
                    .map(|(iid, mut tr, bb)| {
                        tr.translation.x += cx - bb.center().x;
                        (iid, tr)
                    })
                    .collect()
            }
            IslandAlignMode::Top => items
                .into_iter()
                .map(|(iid, mut tr, bb)| {
                    tr.translation.y += group.min.y - bb.min.y;
                    (iid, tr)
                })
                .collect(),
            IslandAlignMode::Bottom => items
                .into_iter()
                .map(|(iid, mut tr, bb)| {
                    tr.translation.y += group.max.y - bb.max.y;
                    (iid, tr)
                })
                .collect(),
            IslandAlignMode::CenterY => {
                let cy = group.center().y;
                items
                    .into_iter()
                    .map(|(iid, mut tr, bb)| {
                        tr.translation.y += cy - bb.center().y;
                        (iid, tr)
                    })
                    .collect()
            }
            IslandAlignMode::DistributeH => {
                items.sort_by(|a, b| a.2.min.x.total_cmp(&b.2.min.x));
                let total_w: f64 = items.iter().map(|(_, _, bb)| bb.width()).sum();
                let span = group.width();
                let gap = (span - total_w) / ((items.len() - 1) as f64);
                let mut cursor_x = group.min.x;
                items
                    .into_iter()
                    .map(|(iid, mut tr, bb)| {
                        tr.translation.x += cursor_x - bb.min.x;
                        cursor_x += bb.width() + gap;
                        (iid, tr)
                    })
                    .collect()
            }
            IslandAlignMode::DistributeV => {
                items.sort_by(|a, b| a.2.min.y.total_cmp(&b.2.min.y));
                let total_h: f64 = items.iter().map(|(_, _, bb)| bb.height()).sum();
                let span = group.height();
                let gap = (span - total_h) / ((items.len() - 1) as f64);
                let mut cursor_y = group.min.y;
                items
                    .into_iter()
                    .map(|(iid, mut tr, bb)| {
                        tr.translation.y += cursor_y - bb.min.y;
                        cursor_y += bb.height() + gap;
                        (iid, tr)
                    })
                    .collect()
            }
        };

        let count = updates.len();
        match self.engine.execute(Command::SetIslandTransforms(updates)) {
            Ok(()) => {
                self.status_message = format!("{count} Inseln: {}", mode.label());
            }
            Err(err) => {
                self.status_message = format!("Ausrichten fehlgeschlagen: {err}");
            }
        }
    }

    /// Rotates each selected island around its center so its longest exterior cut edge lies flat horizontally.
    pub fn align_selected_island_to_longest_edge(&mut self) {
        let selected = self.interaction.all_selected_islands();
        if selected.is_empty() {
            self.status_message = "Keine Insel ausgewählt".to_string();
            return;
        }
        let Some(pat) = self.engine.document().pattern.as_ref() else {
            return;
        };

        let mut updates: Vec<(usize, Transform2D)> = Vec::with_capacity(selected.len());
        for &iid in &selected {
            let Some(island) = pat.islands.iter().find(|i| i.id == iid) else {
                continue;
            };
            let longest = island
                .edges
                .iter()
                .filter(|e| e.kind == foldcraft_core::PatternEdgeKind::Cut)
                .map(|e| {
                    let a = island.to_sheet(e.p0);
                    let b = island.to_sheet(e.p1);
                    let d = b - a;
                    (d.length_sq(), d)
                })
                .max_by(|a, b| a.0.total_cmp(&b.0));
            let Some((len_sq, dir)) = longest else {
                continue;
            };
            if len_sq < 1e-6 {
                continue;
            }
            let mut angle = dir.y.atan2(dir.x);
            // Snap to nearest horizontal orientation (-90°..=+90°) so the island flips minimally.
            if angle > std::f64::consts::FRAC_PI_2 {
                angle -= std::f64::consts::PI;
            } else if angle < -std::f64::consts::FRAC_PI_2 {
                angle += std::f64::consts::PI;
            }
            let delta = -angle;
            let pivot = island.sheet_bbox().center();
            let mut next = island.transform;
            next.rotation_rad += delta;
            let offset = island.transform.translation - pivot;
            next.translation = pivot + offset.rotate(delta);
            updates.push((iid, next));
        }

        if updates.is_empty() {
            return;
        }
        let count = updates.len();
        match self.engine.execute(Command::SetIslandTransforms(updates)) {
            Ok(()) => {
                self.status_message = if count == 1 {
                    "Insel an längster Kante waagerecht ausgerichtet".to_string()
                } else {
                    format!("{count} Inseln waagerecht an längster Kante ausgerichtet")
                };
            }
            Err(err) => {
                self.status_message = format!("Ausrichten fehlgeschlagen: {err}");
            }
        }
    }

    /// Returns the number of islands that cannot fit on a single printable page (even rotated 90°).
    pub fn oversized_island_count(&self) -> usize {
        let Some(pat) = self.engine.document().pattern.as_ref() else {
            return 0;
        };
        pat.islands
            .iter()
            .filter(|i| self.is_island_oversized_for_page(i.id))
            .count()
    }

    /// Automatically bisects oversized island(s) until every piece fits on a printable page.
    pub fn auto_split_for_page(&mut self, only_selected: bool) {
        let target = if only_selected {
            let Some(sel) = self.interaction.selected_island else {
                self.status_message = "Keine Insel ausgewählt".to_string();
                return;
            };
            Some(sel)
        } else {
            None
        };
        self.maybe_autosave_before_major_change();
        self.cancel_island_drag();
        let before = self
            .engine
            .document()
            .pattern
            .as_ref()
            .map_or(0, |p| p.islands.len());
        match self.engine.execute(Command::AutoSplitForPage(target)) {
            Ok(()) => {
                let after = self
                    .engine
                    .document()
                    .pattern
                    .as_ref()
                    .map_or(0, |p| p.islands.len());
                self.clamp_selected_island();
                self.set_single_selected_island(None);
                self.clear_hover();
                let added = after.saturating_sub(before);
                self.status_message = format!(
                    "Auto-Split abgeschlossen (+{added} Teil(e) · jetzt {after} Inseln)"
                );
            }
            Err(foldcraft_core::CoreError::NoCutIntersection) => {
                self.status_message = "Alle Teile passen bereits auf eine Druckseite".to_string();
            }
            Err(err) => {
                self.status_message = format!("Auto-Split fehlgeschlagen: {err}");
            }
        }
    }

    /// Switches paper format (A4, A3, Letter) and re-packs islands via the command engine.
    pub fn set_paper_preset(&mut self, preset: PaperPreset) {
        if self.paper_preset == preset {
            return;
        }
        self.cancel_island_drag();
        self.paper_preset = preset;
        let (w, h) = preset.dimensions_mm();
        let mut cfg = self.engine.document().config;
        cfg.page_width_mm = w;
        cfg.page_height_mm = h;
        if let Err(err) = self.engine.execute(Command::UpdateConfig(cfg)) {
            self.status_message = format!("Papierformat-Fehler: {err}");
        } else {
            self.needs_fit_2d = true;
            self.status_message = format!("Papierformat: {}", preset.label());
        }
    }

    /// Scales the 3D model so its height matches `height_mm` and re-unfolds.
    pub fn apply_target_height_mm(&mut self, height_mm: f64) {
        self.apply_target_dimension(ScaleAxis::Height, height_mm);
    }

    /// Scales the 3D model so the chosen axis (`Height`, `Width`, `Depth`) matches `target_mm`.
    pub fn apply_target_dimension(&mut self, axis: ScaleAxis, target_mm: f64) {
        self.maybe_autosave_before_major_change();
        self.cancel_island_drag();
        self.scale_axis = axis;
        self.target_height_mm = target_mm;
        match self
            .engine
            .execute(Command::SetTargetDimension { axis, target_mm })
        {
            Ok(()) => {
                self.needs_fit_2d = true;
                self.status_message = format!("{} auf {target_mm:.1} mm skaliert", axis.label());
            }
            Err(err) => {
                self.status_message = format!("Maßstab-Fehler: {err}");
            }
        }
    }

    pub fn undo(&mut self) {
        self.cancel_island_drag();
        match self.engine.undo() {
            Ok(label) => {
                self.clamp_selected_island();
                self.status_message = format!("Rückgängig: {label}");
            }
            Err(err) => {
                self.status_message = format!("{err}");
            }
        }
    }

    pub fn redo(&mut self) {
        self.cancel_island_drag();
        match self.engine.redo() {
            Ok(label) => {
                self.clamp_selected_island();
                self.status_message = format!("Wiederhergestellt: {label}");
            }
            Err(err) => {
                self.status_message = format!("{err}");
            }
        }
    }

    pub fn clear_hover(&mut self) {
        self.interaction.hovered_edge = None;
        self.interaction.hovered_face = None;
        self.interaction.hovered_island = None;
        self.interaction.hovered_rotate_handle = None;
    }

    /// Updates synchronized hover state from pointer position inside the 3D viewport.
    pub fn hover_3d(&mut self, cursor_px: Vec2, vp_3d: Rect2, scene_3d: &Scene3D) {
        let Some(mesh) = self.engine.document().mesh.as_ref() else {
            self.clear_hover();
            return;
        };
        let edge_tol = if matches!(self.interaction.tool, ToolMode::CutJoin | ToolMode::EditFlaps) {
            11.0
        } else {
            7.5
        };
        let effective_cull = self.view_3d.backface_culling && self.view_3d.opacity >= 0.995;
        let hovered_edge = pick_3d_edge(
            mesh,
            &self.camera_3d,
            vp_3d,
            cursor_px,
            effective_cull,
            edge_tol,
        );
        let hovered_face = pick_3d_face(scene_3d, cursor_px);
        let fallback_face = hovered_face
            .or_else(|| hovered_edge.and_then(|eid| mesh.edges().get(eid).map(|e| e.face_a)));
        let hovered_island = fallback_face.and_then(|fid| {
            self.engine.document().pattern.as_ref().and_then(|pat| {
                pat.islands
                    .iter()
                    .find(|i| i.faces.iter().any(|f| f.face_id == fid))
                    .map(|i| i.id)
            })
        });

        self.interaction.hovered_edge = hovered_edge;
        self.interaction.hovered_face = hovered_face;
        self.interaction.hovered_island = hovered_island;
        self.interaction.hovered_rotate_handle = None;
    }

    /// Updates synchronized hover state from pointer position inside the 2D sheet viewport.
    pub fn hover_2d(&mut self, cursor_px: Vec2, vp_2d: Rect2) {
        let Some(pat) = self.engine.document().pattern.as_ref() else {
            self.clear_hover();
            return;
        };
        let selected_ids = self.interaction.all_selected_islands();
        self.interaction.hovered_rotate_handle = pick_2d_rotation_handle(
            pat,
            &selected_ids,
            &self.camera_2d,
            vp_2d,
            cursor_px,
            11.0,
            &self.interaction.live_island_overrides,
        );

        let edge_tol = if matches!(self.interaction.tool, ToolMode::CutJoin | ToolMode::EditFlaps) {
            11.0
        } else {
            7.5
        };
        let picked_flap = if self.interaction.tool == ToolMode::EditFlaps && self.view_2d.show_flaps
        {
            pick_2d_flap(
                pat,
                &self.camera_2d,
                vp_2d,
                cursor_px,
                self.interaction.live_island_override,
            )
        } else {
            None
        };
        let picked_edge = picked_flap.or_else(|| {
            pick_2d_edge(
                pat,
                &self.camera_2d,
                vp_2d,
                cursor_px,
                edge_tol,
                self.interaction.live_island_override,
            )
        });
        let picked_face = pick_2d_face_and_island(
            pat,
            &self.camera_2d,
            vp_2d,
            cursor_px,
            self.interaction.live_island_override,
        );

        self.interaction.hovered_edge = picked_edge.map(|(_, eid)| eid);
        self.interaction.hovered_face = picked_face.map(|(_, fid)| fid);
        self.interaction.hovered_island = picked_face
            .map(|(iid, _)| iid)
            .or_else(|| picked_edge.map(|(iid, _)| iid));
    }

    /// Clears the current single or multi-island selection.
    pub fn clear_selection(&mut self) {
        let had_any = self.interaction.selected_island.take().is_some()
            || !self.interaction.selected_islands.is_empty();
        self.interaction.selected_islands.clear();
        self.interaction.hovered_rotate_handle = None;
        if had_any {
            self.status_message = "Auswahl aufgehoben".to_string();
        }
    }

    /// Clears all multi-selected flap cut edges.
    pub fn clear_flap_selection(&mut self) {
        self.cancel_flap_marquee();
        if !self.interaction.selected_flap_edges.is_empty() {
            self.interaction.selected_flap_edges.clear();
            self.status_message = "Klebelaschen-Auswahl aufgehoben".to_string();
        }
    }

    /// Toggles a single cut seam edge in the multi-selected flap set.
    pub fn toggle_flap_edge_selection(&mut self, edge_id: usize) {
        let is_cut = self
            .engine
            .document()
            .pattern
            .as_ref()
            .is_some_and(|p| p.cut_edges.contains(&edge_id));
        if !is_cut {
            return;
        }
        if !self.interaction.selected_flap_edges.remove(&edge_id) {
            self.interaction.selected_flap_edges.insert(edge_id);
        }
        let count = self.interaction.selected_flap_edges.len();
        self.status_message = if count == 0 {
            "Klebelaschen-Auswahl aufgehoben".to_string()
        } else {
            format!("{count} Klebelasche(n) ausgewählt (Space = Seite wechseln)")
        };
    }

    /// Toggles an entire contiguous seam chain in the multi-selected flap set.
    pub fn toggle_seam_chain_selection(&mut self, edge_id: usize) {
        let chain = self
            .engine
            .document()
            .pattern
            .as_ref()
            .map_or_else(Vec::new, |p| find_seam_chain(&p.islands, edge_id));
        if chain.is_empty() {
            return;
        }
        let all_selected = chain
            .iter()
            .all(|eid| self.interaction.selected_flap_edges.contains(eid));
        if all_selected {
            for eid in chain {
                self.interaction.selected_flap_edges.remove(&eid);
            }
        } else {
            for eid in chain {
                self.interaction.selected_flap_edges.insert(eid);
            }
        }
        let count = self.interaction.selected_flap_edges.len();
        self.status_message = if count == 0 {
            "Klebelaschen-Auswahl aufgehoben".to_string()
        } else {
            format!("{count} Klebelasche(n) ausgewählt (Space = Seite wechseln)")
        };
    }

    /// Starts a 2D marquee rectangle selection for multi-selecting flaps.
    pub fn begin_flap_marquee(&mut self, start_px: Vec2) {
        self.marquee_start_px = Some(start_px);
        self.interaction.marquee_rect_2d = Some(Rect2::new(start_px.x, start_px.y, 0.0, 0.0));
    }

    /// Updates the live 2D marquee selection rectangle while dragging.
    pub fn update_flap_marquee(&mut self, current_px: Vec2) {
        let Some(start) = self.marquee_start_px else {
            return;
        };
        let min_x = start.x.min(current_px.x);
        let min_y = start.y.min(current_px.y);
        let w = (current_px.x - start.x).abs();
        let h = (current_px.y - start.y).abs();
        self.interaction.marquee_rect_2d = Some(Rect2::new(min_x, min_y, w, h));
    }

    /// Finalizes the 2D marquee drag and selects all cut seams/flaps inside the rectangle.
    pub fn commit_flap_marquee(&mut self, vp_2d: Rect2, additive: bool) {
        self.marquee_start_px = None;
        let Some(rect) = self.interaction.marquee_rect_2d.take() else {
            return;
        };
        if rect.width < 3.0 && rect.height < 3.0 {
            return;
        }
        let Some(pat) = self.engine.document().pattern.as_ref() else {
            return;
        };
        let picked = pick_2d_cut_edges_in_rect(
            pat,
            &self.camera_2d,
            vp_2d,
            rect,
            self.interaction.live_island_override,
        );
        if !additive {
            self.interaction.selected_flap_edges.clear();
        }
        for eid in picked {
            self.interaction.selected_flap_edges.insert(eid);
        }
        let count = self.interaction.selected_flap_edges.len();
        self.status_message = if count == 0 {
            "Keine Klebelaschen im Auswahlrahmen".to_string()
        } else {
            format!("{count} Klebelasche(n) ausgewählt (Space = Seite wechseln)")
        };
    }

    pub fn cancel_flap_marquee(&mut self) {
        self.marquee_start_px = None;
        self.interaction.marquee_rect_2d = None;
    }

    /// Applies a batch flap action (`SwapSide`, `Cycle`, `TurnOff`, `ResetAuto`) to all
    /// currently multi-selected cut edges in one atomic Undo/Redo step.
    pub fn apply_multi_flap_action(&mut self, action: MultiFlapAction) {
        if self.interaction.selected_flap_edges.is_empty() {
            self.status_message = "Keine Klebelaschen ausgewählt".to_string();
            return;
        }
        self.cancel_island_drag();
        let edge_ids: Vec<usize> = self
            .interaction
            .selected_flap_edges
            .iter()
            .copied()
            .collect();
        let count = edge_ids.len();
        match self.engine.execute(Command::ApplyMultiFlapAction {
            edge_ids,
            action,
        }) {
            Ok(()) => {
                self.status_message = format!("{count} Klebelasche(n): {}", action.label());
            }
            Err(err) => {
                self.status_message = format!("Laschen-Aktion fehlgeschlagen: {err}");
            }
        }
    }

    fn set_single_selected_island(&mut self, island_id: Option<usize>) {
        self.interaction.selected_island = island_id;
        self.interaction.selected_islands.clear();
        if let Some(iid) = island_id {
            self.interaction.selected_islands.insert(iid);
        }
    }

    fn select_island_from_hover_ex(&mut self, additive: bool) {
        let hovered = self.interaction.hovered_island;
        if additive {
            if let Some(iid) = hovered {
                if !self.interaction.selected_islands.remove(&iid) {
                    self.interaction.selected_islands.insert(iid);
                    self.interaction.selected_island = Some(iid);
                } else if self.interaction.selected_island == Some(iid) {
                    self.interaction.selected_island =
                        self.interaction.selected_islands.iter().next().copied();
                }
            }
        } else {
            self.set_single_selected_island(hovered);
        }

        let count = self.interaction.all_selected_islands().len();
        if count == 0 {
            self.status_message = "Auswahl aufgehoben".to_string();
        } else if count == 1
            && let Some(iid) = self.interaction.selected_island
        {
            let face_count = self
                .engine
                .document()
                .pattern
                .as_ref()
                .and_then(|p| p.islands.iter().find(|i| i.id == iid))
                .map_or(0, |i| i.faces.len());
            self.status_message = format!("Teil #{} ausgewählt ({face_count} Flächen)", iid + 1);
        } else {
            self.status_message = format!("{count} Inseln ausgewählt");
        }
    }

    /// Handles a primary click inside the 3D viewport according to the active tool.
    pub fn click_3d(&mut self, cursor_px: Vec2, vp_3d: Rect2, scene_3d: &Scene3D) {
        self.click_3d_with_mods(cursor_px, vp_3d, scene_3d, false, false);
    }

    /// Handles a primary click inside the 3D viewport with optional `shift_held` modifier.
    pub fn click_3d_ex(
        &mut self,
        cursor_px: Vec2,
        vp_3d: Rect2,
        scene_3d: &Scene3D,
        shift_held: bool,
    ) {
        self.click_3d_with_mods(cursor_px, vp_3d, scene_3d, shift_held, false);
    }

    /// Handles a primary click inside the 3D viewport with `shift_held` and `ctrl_held` modifiers.
    pub fn click_3d_with_mods(
        &mut self,
        cursor_px: Vec2,
        vp_3d: Rect2,
        scene_3d: &Scene3D,
        shift_held: bool,
        ctrl_held: bool,
    ) {
        self.hover_3d(cursor_px, vp_3d, scene_3d);
        match self.interaction.tool {
            ToolMode::CutJoin => {
                if let Some(eid) = self.interaction.hovered_edge {
                    if shift_held {
                        self.toggle_edge_loop(eid);
                    } else {
                        self.toggle_edge_seam(eid);
                    }
                }
            }
            ToolMode::EditFlaps => {
                if let Some(eid) = self.interaction.hovered_edge {
                    if ctrl_held {
                        if shift_held {
                            self.toggle_seam_chain_selection(eid);
                        } else {
                            self.toggle_flap_edge_selection(eid);
                        }
                    } else if shift_held {
                        self.cycle_seam_chain_flaps(eid);
                    } else {
                        self.cycle_edge_flap(eid);
                    }
                } else if !ctrl_held {
                    self.clear_flap_selection();
                }
            }
            ToolMode::Navigate | ToolMode::MoveRotateIsland | ToolMode::KnifeCut => {
                self.select_island_from_hover_ex(ctrl_held || shift_held);
            }
        }
    }

    /// Handles a primary click inside the 2D viewport according to the active tool.
    pub fn click_2d(&mut self, cursor_px: Vec2, vp_2d: Rect2) {
        self.click_2d_with_mods(cursor_px, vp_2d, false, false);
    }

    /// Handles a primary click inside the 2D viewport with optional `shift_held` modifier.
    pub fn click_2d_ex(&mut self, cursor_px: Vec2, vp_2d: Rect2, shift_held: bool) {
        self.click_2d_with_mods(cursor_px, vp_2d, shift_held, false);
    }

    /// Handles a primary click inside the 2D viewport with `shift_held` and `ctrl_held` modifiers.
    pub fn click_2d_with_mods(
        &mut self,
        cursor_px: Vec2,
        vp_2d: Rect2,
        shift_held: bool,
        ctrl_held: bool,
    ) {
        self.hover_2d(cursor_px, vp_2d);
        match self.interaction.tool {
            ToolMode::CutJoin => {
                if let Some(eid) = self.interaction.hovered_edge {
                    if shift_held {
                        self.toggle_edge_loop(eid);
                    } else {
                        self.toggle_edge_seam(eid);
                    }
                }
            }
            ToolMode::EditFlaps => {
                if let Some(eid) = self.interaction.hovered_edge {
                    if ctrl_held {
                        if shift_held {
                            self.toggle_seam_chain_selection(eid);
                        } else {
                            self.toggle_flap_edge_selection(eid);
                        }
                    } else if shift_held {
                        self.cycle_seam_chain_flaps(eid);
                    } else {
                        self.cycle_edge_flap(eid);
                    }
                } else if !ctrl_held {
                    self.clear_flap_selection();
                }
            }
            ToolMode::Navigate | ToolMode::MoveRotateIsland | ToolMode::KnifeCut => {
                // Clicking directly on a green rotation handle keeps the current selection intact.
                if self.interaction.hovered_rotate_handle.is_none() {
                    self.select_island_from_hover_ex(ctrl_held || shift_held);
                }
            }
        }
    }

    /// Starts an interactive 2D knife-cut line drag at `start_px`.
    pub fn begin_knife_cut(&mut self, start_px: Vec2) {
        self.knife_start_px = Some(start_px);
        self.interaction.knife_line_2d = Some((start_px, start_px));
    }

    /// Updates the live 2D knife-cut line while dragging (`snap_15_deg` snaps to 15° steps: 0°/45°/90°).
    pub fn update_knife_cut(&mut self, current_px: Vec2, snap_15_deg: bool) {
        let Some(start) = self.knife_start_px else {
            return;
        };
        let end = if snap_15_deg {
            let delta = current_px - start;
            let len = delta.length();
            if len > 2.0 {
                let step = std::f64::consts::FRAC_PI_6 * 0.5; // 15°
                let snapped = (delta.y.atan2(delta.x) / step).round() * step;
                start + Vec2::new(snapped.cos() * len, snapped.sin() * len)
            } else {
                current_px
            }
        } else {
            current_px
        };
        self.interaction.knife_line_2d = Some((start, end));
    }

    /// Commits the finished 2D knife-cut drag, subdividing crossed 2D/3D faces cleanly in one Undo step.
    pub fn commit_knife_cut(&mut self, vp_2d: Rect2) {
        self.knife_start_px = None;
        let Some((start_px, end_px)) = self.interaction.knife_line_2d.take() else {
            return;
        };
        if (end_px - start_px).length() < 6.0 {
            return;
        }
        let start_mm = self.camera_2d.screen_to_mm(start_px, vp_2d);
        let end_mm = self.camera_2d.screen_to_mm(end_px, vp_2d);
        self.execute_knife_cut_mm(start_mm, end_mm, None);
    }

    pub fn cancel_knife_cut(&mut self) {
        self.knife_start_px = None;
        self.interaction.knife_line_2d = None;
    }

    /// Executes a 2D/3D knife cut along `[start_mm, end_mm]` (optionally restricted to one island).
    pub fn execute_knife_cut_mm(
        &mut self,
        start_mm: Vec2,
        end_mm: Vec2,
        island_id: Option<usize>,
    ) {
        self.maybe_autosave_before_major_change();
        self.cancel_island_drag();
        let before_islands = self
            .engine
            .document()
            .pattern
            .as_ref()
            .map_or(0, |p| p.islands.len());
        match self.engine.execute(Command::KnifeCut2D {
            start_mm,
            end_mm,
            island_id,
        }) {
            Ok(()) => {
                let after_islands = self
                    .engine
                    .document()
                    .pattern
                    .as_ref()
                    .map_or(0, |p| p.islands.len());
                self.clamp_selected_island();
                self.set_single_selected_island(None);
                self.clear_hover();
                let added = after_islands.saturating_sub(before_islands);
                if added > 0 {
                    self.status_message = format!(
                        "Fläche manuell geschnitten (+{added} Teil(e) · jetzt {after_islands} Inseln)"
                    );
                } else {
                    self.status_message = "Schnittlinie eingefügt".to_string();
                }
            }
            Err(err) => {
                self.status_message = format!("{err}");
            }
        }
    }

    /// Bisects the currently selected island cleanly through its exact center (vertically or horizontally).
    pub fn split_selected_island_bisect(&mut self, vertical: bool) {
        let Some(sel_id) = self.interaction.selected_island else {
            self.status_message = "Keine Insel ausgewählt".to_string();
            return;
        };
        let Some(bbox) = self
            .engine
            .document()
            .pattern
            .as_ref()
            .and_then(|p| p.islands.iter().find(|i| i.id == sel_id))
            .map(foldcraft_core::UnfoldedIsland::sheet_bbox)
            .filter(|b| b.is_valid())
        else {
            return;
        };
        let center = bbox.center();
        let pad = 2.0;
        let (start_mm, end_mm) = if vertical {
            (
                Vec2::new(center.x, bbox.min.y - pad),
                Vec2::new(center.x, bbox.max.y + pad),
            )
        } else {
            (
                Vec2::new(bbox.min.x - pad, center.y),
                Vec2::new(bbox.max.x + pad, center.y),
            )
        };
        self.execute_knife_cut_mm(start_mm, end_mm, Some(sel_id));
    }

    /// Returns `true` if `island_id` cannot fit inside the printable area of a single page
    /// (even if rotated 90°).
    pub fn is_island_oversized_for_page(&self, island_id: usize) -> bool {
        let doc = self.engine.document();
        let Some(island) = doc
            .pattern
            .as_ref()
            .and_then(|p| p.islands.iter().find(|i| i.id == island_id))
        else {
            return false;
        };
        let bbox = island.sheet_bbox();
        if !bbox.is_valid() {
            return false;
        }
        let printable_w = (doc.config.page_width_mm - 2.0 * doc.config.page_margin_mm).max(1.0);
        let printable_h = (doc.config.page_height_mm - 2.0 * doc.config.page_margin_mm).max(1.0);
        let w = bbox.width();
        let h = bbox.height();
        let fits_normal = w <= printable_w + 0.5 && h <= printable_h + 0.5;
        let fits_rotated = h <= printable_w + 0.5 && w <= printable_h + 0.5;
        !fits_normal && !fits_rotated
    }

    /// Starts a 2D marquee rectangle selection for multi-selecting islands on empty background.
    pub fn begin_island_marquee(&mut self, start_px: Vec2) {
        self.island_marquee_start_px = Some(start_px);
        self.interaction.island_marquee_rect_2d =
            Some(Rect2::new(start_px.x, start_px.y, 0.0, 0.0));
    }

    /// Updates the live 2D island marquee rectangle while dragging.
    pub fn update_island_marquee(&mut self, current_px: Vec2) {
        let Some(start) = self.island_marquee_start_px else {
            return;
        };
        let min_x = start.x.min(current_px.x);
        let min_y = start.y.min(current_px.y);
        let w = (current_px.x - start.x).abs();
        let h = (current_px.y - start.y).abs();
        self.interaction.island_marquee_rect_2d = Some(Rect2::new(min_x, min_y, w, h));
    }

    /// Finalizes the 2D island marquee drag and selects all islands intersecting the rectangle.
    pub fn commit_island_marquee(&mut self, vp_2d: Rect2, additive: bool) {
        self.island_marquee_start_px = None;
        let Some(rect) = self.interaction.island_marquee_rect_2d.take() else {
            return;
        };
        if rect.width < 3.0 && rect.height < 3.0 {
            return;
        }
        let Some(pat) = self.engine.document().pattern.as_ref() else {
            return;
        };
        let picked = pick_2d_islands_in_rect(
            pat,
            &self.camera_2d,
            vp_2d,
            rect,
            &self.interaction.live_island_overrides,
        );
        if !additive {
            self.interaction.selected_islands.clear();
            self.interaction.selected_island = None;
        }
        for iid in picked {
            self.interaction.selected_islands.insert(iid);
        }
        if self
            .interaction
            .selected_island
            .is_none_or(|id| !self.interaction.selected_islands.contains(&id))
        {
            self.interaction.selected_island =
                self.interaction.selected_islands.iter().next().copied();
        }
        let count = self.interaction.selected_islands.len();
        self.status_message = if count == 0 {
            "Keine Inseln im Auswahlrahmen".to_string()
        } else if count == 1
            && let Some(iid) = self.interaction.selected_island
        {
            format!("Teil #{} ausgewählt", iid + 1)
        } else {
            format!("{count} Inseln ausgewählt")
        };
    }

    pub fn cancel_island_marquee(&mut self) {
        self.island_marquee_start_px = None;
        self.interaction.island_marquee_rect_2d = None;
    }

    /// Attempts to begin an interactive 2D island move or rotate drag at `cursor_px`.
    ///
    /// First checks if the cursor grabbed any selected island's green rotation handle;
    /// otherwise checks if an island was grabbed (dragging all selected islands together
    /// when the grabbed island is already part of a multi-selection).
    ///
    /// Returns `true` if a handle or island was grabbed (otherwise caller may start marquee selection or pan).
    pub fn begin_island_drag(
        &mut self,
        cursor_px: Vec2,
        vp_2d: Rect2,
        rotating: bool,
    ) -> bool {
        let Some(pat) = self.engine.document().pattern.as_ref() else {
            return false;
        };

        let existing_selection = self.interaction.all_selected_islands();
        let grabbed_handle = pick_2d_rotation_handle(
            pat,
            &existing_selection,
            &self.camera_2d,
            vp_2d,
            cursor_px,
            11.0,
            &[],
        );

        let (drag_ids, effective_rotating): (Vec<usize>, bool) = if let Some(hid) = grabbed_handle
        {
            // Grabbed the green rotation handle! Rotate all selected islands together (or this island).
            let ids = if existing_selection.len() > 1 {
                existing_selection
            } else {
                vec![hid]
            };
            (ids, true)
        } else {
            let picked = pick_2d_face_and_island(pat, &self.camera_2d, vp_2d, cursor_px, None)
                .map(|(iid, _)| iid)
                .or_else(|| {
                    pick_2d_edge(pat, &self.camera_2d, vp_2d, cursor_px, 6.0, None)
                        .map(|(iid, _)| iid)
                });
            let Some(island_id) = picked else {
                return false;
            };
            if self.interaction.is_island_selected(island_id) && existing_selection.len() > 1 {
                self.interaction.selected_island = Some(island_id);
                (existing_selection, rotating)
            } else {
                self.interaction.selected_island = Some(island_id);
                self.interaction.selected_islands.clear();
                self.interaction.selected_islands.insert(island_id);
                (vec![island_id], rotating)
            }
        };

        let mut initial_transforms: Vec<(usize, Transform2D)> =
            Vec::with_capacity(drag_ids.len());
        let mut group_bbox = foldcraft_math::BBox2::empty();
        for &iid in &drag_ids {
            if let Some(island) = pat.islands.iter().find(|i| i.id == iid) {
                let bb = island.sheet_bbox();
                if bb.is_valid() {
                    group_bbox.expand_point(bb.min);
                    group_bbox.expand_point(bb.max);
                }
                initial_transforms.push((iid, island.transform));
            }
        }
        if initial_transforms.is_empty() || !group_bbox.is_valid() {
            return false;
        }

        let cursor_mm = self.camera_2d.screen_to_mm(cursor_px, vp_2d);
        let pivot_mm = group_bbox.center();
        let rel = cursor_mm - pivot_mm;
        let start_angle_rad = rel.y.atan2(rel.x);

        self.interaction.live_island_override = initial_transforms.first().copied();
        self.interaction
            .live_island_overrides
            .clone_from(&initial_transforms);
        self.active_drag = Some(IslandDragSession {
            islands: initial_transforms,
            rotating: effective_rotating,
            pivot_mm,
            start_angle_rad,
            start_cursor_mm: cursor_mm,
        });
        true
    }

    /// Updates the live preview transform(s) while dragging or rotating island(s).
    pub fn update_island_drag(&mut self, cursor_px: Vec2, vp_2d: Rect2) {
        self.update_island_drag_ex(cursor_px, vp_2d, false);
    }

    /// Updates the live preview transform(s) while dragging or rotating, optionally snapping rotation to 15° steps.
    pub fn update_island_drag_ex(&mut self, cursor_px: Vec2, vp_2d: Rect2, snap_15_deg: bool) {
        let Some(session) = self.active_drag.as_ref() else {
            return;
        };
        let cursor_mm = self.camera_2d.screen_to_mm(cursor_px, vp_2d);
        let mut updated = Vec::with_capacity(session.islands.len());

        if session.rotating {
            let rel = cursor_mm - session.pivot_mm;
            let delta_rad = if rel.length() > 1.0 {
                let raw = rel.y.atan2(rel.x) - session.start_angle_rad;
                if snap_15_deg {
                    let step = std::f64::consts::FRAC_PI_6 * 0.5; // 15°
                    (raw / step).round() * step
                } else {
                    raw
                }
            } else {
                0.0
            };
            for &(iid, start_tr) in &session.islands {
                let mut next = start_tr;
                next.rotation_rad = start_tr.rotation_rad + delta_rad;
                let offset = start_tr.translation - session.pivot_mm;
                next.translation = session.pivot_mm + offset.rotate(delta_rad);
                updated.push((iid, next));
            }
        } else {
            let delta_mm = cursor_mm - session.start_cursor_mm;
            for &(iid, start_tr) in &session.islands {
                let mut next = start_tr;
                next.translation = start_tr.translation + delta_mm;
                updated.push((iid, next));
            }
        }

        self.interaction.live_island_override = updated.first().copied();
        self.interaction.live_island_overrides = updated;
    }

    /// Commits the finished island (single or group) drag as one atomic Undo/Redo command.
    pub fn commit_island_drag(&mut self) {
        let Some(session) = self.active_drag.take() else {
            return;
        };
        self.interaction.live_island_override = None;
        let final_transforms = std::mem::take(&mut self.interaction.live_island_overrides);
        if final_transforms.is_empty() || final_transforms == session.islands {
            return;
        }

        let count = final_transforms.len();
        let first_id = final_transforms[0].0;
        let cmd = if count == 1 {
            Command::SetIslandTransform {
                island_id: final_transforms[0].0,
                transform: final_transforms[0].1,
            }
        } else {
            Command::SetIslandTransforms(final_transforms)
        };

        match self.engine.execute(cmd) {
            Ok(()) => {
                let action = if session.rotating {
                    "gedreht"
                } else {
                    "verschoben"
                };
                self.status_message = if count == 1 {
                    format!("Insel #{} {action}", first_id + 1)
                } else {
                    format!("{count} Inseln {action}")
                };
            }
            Err(err) => {
                self.status_message = format!("Transformation fehlgeschlagen: {err}");
            }
        }
    }

    pub fn cancel_island_drag(&mut self) {
        self.active_drag = None;
        self.interaction.live_island_override = None;
        self.interaction.live_island_overrides.clear();
        self.cancel_flap_marquee();
        self.cancel_island_marquee();
        self.cancel_knife_cut();
    }

    /// Fits the 3D camera to the currently loaded mesh bounding box.
    pub fn fit_3d_camera(&mut self) {
        self.assembly_anim.clear_camera_goal();
        if let Some(mesh) = self.engine.document().mesh.as_ref() {
            self.camera_3d.fit_bbox(mesh.bbox());
        }
    }

    /// Fits the 2D camera to the active paper sheet(s) in `viewport_2d`.
    pub fn fit_2d_camera(&mut self, viewport_2d: Rect2) {
        let doc = self.engine.document();
        let (_, _, pages_bbox) = sheet_pages_bbox(doc.pattern.as_ref(), &doc.config);
        self.camera_2d.fit_bounds(pages_bbox, viewport_2d);
        self.needs_fit_2d = false;
    }

    /// Toggles the interactive 3D assembly step guide (`Schritt-Modus + Einflug-Animation`).
    pub fn toggle_assembly_mode(&mut self) {
        self.assembly_anim.active = !self.assembly_anim.active;
        self.assembly_anim.playing = false;
        if self.assembly_anim.active {
            self.refresh_assembly_plan();
            self.assembly_anim.set_step(0, true);
            self.sync_selection_to_assembly_step();
            if self.assembly_anim.auto_camera {
                self.assembly_focus_current_step();
            }
            self.status_message = "3D-Bauanleitung aktiv (Schritt 1, Einflug-Animation)".to_string();
        } else {
            self.assembly_anim.clear_camera_goal();
            self.status_message = "3D-Bauanleitung beendet".to_string();
        }
    }

    /// Rebuilds the cached assembly plan if the document mesh or seams changed.
    pub fn refresh_assembly_plan(&mut self) {
        let doc = self.engine.document();
        if let (Some(mesh), Some(pat)) = (doc.mesh.as_deref(), doc.pattern.as_ref()) {
            self.assembly_anim
                .ensure_plan(mesh, pat, &doc.config, self.mesh_generation);
        }
    }

    /// Smoothly aims the 3D camera at the current assembly step's part and active green seam.
    pub fn assembly_focus_current_step(&mut self) {
        let (target, yaw, pitch, dist) = {
            let doc = self.engine.document();
            let (Some(mesh), Some(pat), Some(step)) = (
                doc.mesh.as_deref(),
                doc.pattern.as_ref(),
                self.assembly_anim.current_step_info(),
            ) else {
                return;
            };
            let Some(island) = pat.islands.get(step.island_idx) else {
                return;
            };
            let bbox = mesh.bbox();
            let model_center = bbox.center();
            let model_diag = bbox.size().length().max(1.0);
            let scale_inv = 1.0 / doc.config.scale.max(1e-6);
            let seat = step.centroid_3d * scale_inv;

            let verts = mesh.vertices();
            let faces = mesh.faces();
            let mesh_edges = mesh.edges();
            let active_pairs: std::collections::BTreeSet<usize> =
                step.active_pair_ids.iter().copied().collect();

            let mut seam_sum = foldcraft_math::Vec3::ZERO;
            let mut seam_count = 0usize;
            for e in &island.edges {
                if e.pair_id.is_some_and(|pid| active_pairs.contains(&pid))
                    && let Some(me) = mesh_edges.get(e.mesh_edge_id)
                {
                    seam_sum += verts[me.v0] + verts[me.v1];
                    seam_count += 2;
                }
            }
            let focus_target = if seam_count > 0 {
                let seam_center = seam_sum * (1.0 / seam_count as f64);
                seat * 0.55 + seam_center * 0.45
            } else {
                seat
            };

            let mut part_bbox = foldcraft_math::BBox3::empty();
            for f in &island.faces {
                if let Some(&[i0, i1, i2]) = faces.get(f.face_id) {
                    part_bbox.expand_point(verts[i0]);
                    part_bbox.expand_point(verts[i1]);
                    part_bbox.expand_point(verts[i2]);
                }
            }
            let part_radius = if part_bbox.is_valid() {
                (part_bbox.size().length() * 0.5).max(model_diag * 0.08)
            } else {
                model_diag * 0.2
            };

            let outward = (seat - model_center)
                .normalized()
                .unwrap_or(step.attach_direction_3d);
            let view_dir = (step.attach_direction_3d * 0.65
                + outward * 0.35
                + foldcraft_math::Vec3::new(0.0, 0.0, 0.22))
            .normalized()
            .unwrap_or(foldcraft_math::Vec3::new(0.7, 0.6, 0.4));

            let yaw = view_dir.y.atan2(view_dir.x);
            let pitch = view_dir.z.clamp(-0.92, 0.92).asin().clamp(-1.35, 1.35);
            let half_fov = (self.camera_3d.fov_y_rad * 0.5).max(0.1);
            let raw_dist = (part_radius * 2.4) / half_fov.sin();
            let dist = raw_dist.clamp(model_diag * 0.65, model_diag * 2.4);
            (focus_target, yaw, pitch, dist)
        };
        self.assembly_anim.set_camera_goal(target, yaw, pitch, dist);
    }

    /// Advances the fly-in animation clock and any active auto-camera transition.
    /// Returns `true` when the viewport should repaint.
    pub fn assembly_tick(&mut self, dt_secs: f32) -> bool {
        let prev_step = self.assembly_anim.current_step;
        let anim_repaint = self.assembly_anim.advance(dt_secs);
        if self.assembly_anim.active && self.assembly_anim.current_step != prev_step {
            self.sync_selection_to_assembly_step();
            if self.assembly_anim.auto_camera {
                self.assembly_focus_current_step();
            }
        }
        let cam_repaint = self
            .assembly_anim
            .advance_camera(&mut self.camera_3d, dt_secs);
        anim_repaint || cam_repaint
    }

    /// Jumps to a specific 0-based assembly step and starts its fly-in animation.
    pub fn assembly_set_step(&mut self, step_idx: usize) {
        self.refresh_assembly_plan();
        self.assembly_anim.set_step(step_idx, true);
        self.sync_selection_to_assembly_step();
        if self.assembly_anim.auto_camera {
            self.assembly_focus_current_step();
        }
    }

    /// Steps backward in the 3D assembly guide and replays the fly-in animation.
    pub fn assembly_step_prev(&mut self) {
        let prev = self.assembly_anim.current_step.saturating_sub(1);
        self.assembly_set_step(prev);
    }

    /// Steps forward in the 3D assembly guide and replays the fly-in animation.
    pub fn assembly_step_next(&mut self) {
        let next = self.assembly_anim.current_step + 1;
        self.assembly_set_step(next);
    }

    /// Starts or resumes automatic step-by-step fly-in playback (never pauses).
    pub fn assembly_play(&mut self) {
        self.refresh_assembly_plan();
        let total = self.assembly_anim.plan().map_or(0, |p| p.steps.len());
        if total == 0 {
            return;
        }
        if self.assembly_anim.paused && self.assembly_anim.progress < 1.0 {
            self.assembly_anim.paused = false;
            self.assembly_anim.playing = true;
            return;
        }
        if self.assembly_anim.current_step + 1 >= total && self.assembly_anim.progress >= 1.0 {
            self.assembly_anim.set_step(0, true);
            self.sync_selection_to_assembly_step();
        } else if self.assembly_anim.progress >= 1.0 {
            self.assembly_anim.replay_current_step();
        }
        self.assembly_anim.paused = false;
        self.assembly_anim.playing = true;
    }

    /// Starts or pauses automatic step-by-step fly-in playback (used by Spacebar shortcut).
    pub fn assembly_toggle_play(&mut self) {
        if self.assembly_anim.playing {
            self.assembly_anim.playing = false;
            self.assembly_anim.paused = true;
        } else {
            self.assembly_play();
        }
    }

    /// Toggles freezing/resuming the active 3D assembly animation at its current frame.
    pub fn assembly_toggle_pause(&mut self) {
        if self.assembly_anim.paused {
            self.assembly_anim.paused = false;
        } else {
            self.assembly_anim.paused = true;
            self.assembly_anim.playing = false;
        }
    }

    fn sync_selection_to_assembly_step(&mut self) {
        if let Some(step) = self.assembly_anim.current_step_info() {
            let isl_id = step.island_id;
            self.interaction.selected_island = Some(isl_id);
            self.interaction.selected_islands.clear();
            self.interaction.selected_islands.insert(isl_id);
        }
    }

    /// Toggles visibility of a named component in the 3D viewport.
    pub fn toggle_component_visibility(&mut self, comp_id: usize) {
        if !self.hidden_components.remove(&comp_id) {
            self.hidden_components.insert(comp_id);
        }
    }

    /// Shows all components in the 3D viewport.
    pub fn show_all_components(&mut self) {
        self.hidden_components.clear();
    }

    /// Selects all unfolded islands belonging to `comp_id` (and ensures it is visible).
    pub fn select_component(&mut self, comp_id: usize) {
        self.hidden_components.remove(&comp_id);
        let doc = self.engine.document();
        let (Some(mesh), Some(pat)) = (doc.mesh.as_deref(), doc.pattern.as_ref()) else {
            if let Some(mesh) = doc.mesh.as_deref()
                && let Some(name) = mesh.components().get(comp_id)
            {
                self.status_message = format!("Komponente: {name}");
            }
            return;
        };
        let mut matched = Vec::new();
        for island in &pat.islands {
            if island
                .faces
                .iter()
                .any(|f| mesh.face_component_index(f.face_id) == Some(comp_id))
            {
                matched.push(island.id);
            }
        }
        self.interaction.selected_islands.clear();
        for &id in &matched {
            self.interaction.selected_islands.insert(id);
        }
        self.interaction.selected_island = matched.first().copied();
        let name = mesh
            .components()
            .get(comp_id)
            .map_or("Komponente", String::as_str);
        self.status_message = format!("Komponente „{name}“ ausgewählt ({} Insel(n))", matched.len());
    }

    /// Sets the CAD unfolding mode (`Solid3D`, `FlatPlate`, `DoubleFoldPlate`) for one component.
    pub fn set_component_mode(
        &mut self,
        comp_id: usize,
        mode: foldcraft_core::ComponentUnfoldMode,
    ) {
        self.cancel_island_drag();
        match self.engine.execute(Command::SetComponentMode {
            component_id: comp_id,
            mode,
        }) {
            Ok(()) => {
                self.clamp_selected_island();
                self.needs_fit_2d = true;
                let name = self
                    .engine
                    .document()
                    .mesh
                    .as_ref()
                    .and_then(|m| m.components().get(comp_id))
                    .map_or("Komponente", String::as_str);
                self.status_message = format!("„{name}“ → {}", mode.label());
            }
            Err(err) => {
                self.status_message = format!("Komponenten-Modus fehlgeschlagen: {err}");
            }
        }
    }

    /// Cycles a component's CAD unfolding mode (`3D -> Platte (1×) -> Klapp (2×) -> 3D`).
    pub fn cycle_component_mode(&mut self, comp_id: usize) {
        let next = self.engine.document().component_mode(comp_id).next();
        self.set_component_mode(comp_id, next);
    }

    /// Sets the cardboard lamination backing (`Paper`, `Cardboard10/15/20`) for one named component.
    pub fn set_component_backing(
        &mut self,
        comp_id: usize,
        backing: foldcraft_core::ComponentBacking,
    ) {
        self.cancel_island_drag();
        match self.engine.execute(Command::SetComponentBacking {
            component_id: comp_id,
            backing,
        }) {
            Ok(()) => {
                self.clamp_selected_island();
                self.needs_fit_2d = true;
                let cname = self
                    .engine
                    .document()
                    .mesh
                    .as_ref()
                    .and_then(|m| m.components().get(comp_id))
                    .cloned()
                    .unwrap_or_else(|| format!("#{comp_id}"));
                self.status_message = format!("Träger '{cname}': {}", backing.label());
            }
            Err(err) => {
                self.status_message = format!("Karton-Träger fehlgeschlagen: {err}");
            }
        }
    }

    /// Cycles a component's cardboard backing (`Pap -> K1.0 -> K1.5 -> K2.0 -> Pap`).
    pub fn cycle_component_backing(&mut self, comp_id: usize) {
        let next = self.engine.document().component_backing(comp_id).next();
        self.set_component_backing(comp_id, next);
    }

    /// Automatically classifies thin planar CAD components (`<= max_thickness_mm`), rolled tubes, and cardboard backings.
    pub fn auto_detect_cad_plates(&mut self, max_thickness_mm: f64) {
        self.cancel_island_drag();
        match self
            .engine
            .execute(Command::AutoDetectCadComponents { max_thickness_mm })
        {
            Ok(()) => {
                self.clamp_selected_island();
                self.needs_fit_2d = true;
                let n = self.engine.document().component_modes.len();
                let nb = self.engine.document().component_backings.len();
                self.status_message = format!(
                    "CAD-Teile erkannt (Platten ≤ {max_thickness_mm:.1} mm + Röhren): {n} Teile, {nb}× Karton"
                );
            }
            Err(err) => {
                self.status_message = format!("CAD-Erkennung fehlgeschlagen: {err}");
            }
        }
    }

    /// Appends `count` parametric hollow spacer/washer rings as `FlatPlate` components
    /// (automatically matched to the nearest cardboard backing thickness).
    pub fn add_washer(
        &mut self,
        outer_diam_mm: f64,
        inner_diam_mm: f64,
        thickness_mm: f64,
        count: usize,
        segments: usize,
    ) {
        self.cancel_island_drag();
        match self.engine.execute(Command::AddWasher {
            outer_diam_mm,
            inner_diam_mm,
            thickness_mm,
            count,
            segments,
        }) {
            Ok(()) => {
                self.mesh_generation = self.mesh_generation.wrapping_add(1);
                self.clamp_selected_island();
                self.fit_3d_camera();
                self.needs_fit_2d = true;
                self.status_message = format!(
                    "{count}× Unterlegscheibe Ø{outer_diam_mm:.1}/Ø{inner_diam_mm:.1} × {thickness_mm:.1} mm hinzugefügt"
                );
            }
            Err(err) => {
                self.status_message = format!("Scheibe konnte nicht erstellt werden: {err}");
            }
        }
    }

    fn ensure_quad_diag_cache(&mut self) {
        let doc = self.engine.document();
        if let Some(mesh) = doc.mesh.as_deref() {
            let flat_rad = doc.config.flat_angle_threshold_deg.to_radians();
            let key = (self.mesh_generation, flat_rad.to_bits(), mesh.edges().len());
            let needs_rebuild = self
                .quad_diag_cache
                .as_ref()
                .is_none_or(|(cached_key, _)| *cached_key != key);
            if needs_rebuild {
                let mask = foldcraft_core::quad_diagonal_edge_mask(mesh, flat_rad);
                self.quad_diag_cache = Some((key, mask));
            }
        } else {
            self.quad_diag_cache = None;
        }
    }

    /// Builds the 3D scene using cached seam-gap split vertices (or the interactive assembly
    /// step guide with fly-in animation when `assembly_anim.active` is `true`).
    pub fn build_scene_3d_for_viewport(&mut self, vp_3d: Rect2) -> Scene3D {
        self.view_3d.model_scale = self.engine.document().config.scale;
        self.view_3d.dark_theme = self.theme == UiTheme::Dark;

        if self.assembly_anim.active {
            let doc = self.engine.document();
            if let (Some(mesh), Some(pat)) = (doc.mesh.as_deref(), doc.pattern.as_ref()) {
                let plan = self
                    .assembly_anim
                    .ensure_plan(mesh, pat, &doc.config, self.mesh_generation)
                    .clone();
                let mut scene = build_scene_3d_assembly(
                    mesh,
                    pat,
                    &doc.config,
                    &plan,
                    &self.assembly_anim,
                    &self.camera_3d,
                    vp_3d,
                    &self.view_3d,
                );
                if !self.hidden_components.is_empty() {
                    scene.triangles.retain(|tri| {
                        !mesh
                            .face_component_index(tri.face_id)
                            .is_some_and(|cid| self.hidden_components.contains(&cid))
                    });
                }
                return scene;
            }
        }

        let seam_gap = self.view_3d.seam_gap;
        if seam_gap > 1e-3 {
            let doc = self.engine.document();
            if let (Some(mesh), Some(pat)) = (doc.mesh.as_ref(), doc.pattern.as_ref()) {
                let mut h = 0xcbf2_9ce4_8422_2325_u64;
                for &eid in &pat.joined_edges {
                    h ^= eid as u64;
                    h = h.wrapping_mul(0x0100_0000_01b3);
                }
                let key = SplitCacheKey {
                    mesh_generation: self.mesh_generation,
                    seam_gap_bits: seam_gap.to_bits(),
                    face_count: mesh.faces().len(),
                    joined_count: pat.joined_edges.len(),
                    joined_hash: h,
                };
                let needs_rebuild = self
                    .split_verts_cache
                    .as_ref()
                    .is_none_or(|(cached_key, _)| *cached_key != key);
                if needs_rebuild {
                    let verts = compute_split_face_vertices(mesh, pat, seam_gap);
                    self.split_verts_cache = Some((key, verts));
                }
            } else {
                self.split_verts_cache = None;
            }
        } else {
            self.split_verts_cache = None;
        }

        if !self.view_3d.show_quad_diagonals {
            self.ensure_quad_diag_cache();
        }

        let cached_slice = self
            .split_verts_cache
            .as_ref()
            .map(|(_, verts)| verts.as_slice());
        let cached_quad_slice = if self.view_3d.show_quad_diagonals {
            None
        } else {
            self.quad_diag_cache
                .as_ref()
                .map(|(_, mask)| mask.as_slice())
        };
        let doc = self.engine.document();
        let mut scene = build_scene_3d_cached_with_quads(
            doc.mesh.as_deref(),
            doc.pattern.as_ref(),
            cached_slice,
            cached_quad_slice,
            &self.camera_3d,
            vp_3d,
            &self.view_3d,
            &self.interaction,
        );
        if !self.hidden_components.is_empty()
            && let Some(mesh) = doc.mesh.as_deref()
        {
            scene.triangles.retain(|tri| {
                !mesh
                    .face_component_index(tri.face_id)
                    .is_some_and(|cid| self.hidden_components.contains(&cid))
            });
        }
        scene
    }

    /// Builds only the 2D pattern sheet scene (fitting camera if needed) without rebuilding 3D.
    pub fn build_scene_2d_for_viewport(&mut self, vp_2d: Rect2) -> Scene2D {
        if self.needs_fit_2d && vp_2d.width > 10.0 && vp_2d.height > 10.0 {
            self.fit_2d_camera(vp_2d);
        }
        let doc = self.engine.document();
        let materials = doc
            .mesh
            .as_deref()
            .map_or(&[][..], foldcraft_core::Mesh::materials);
        build_scene_2d_full(
            doc.pattern.as_ref(),
            materials,
            &doc.config,
            &self.camera_2d,
            vp_2d,
            &self.view_2d,
            &self.interaction,
        )
    }

    /// Builds both viewport scenes with synchronized hover/selection highlights and warnings.
    pub fn build_scenes(&mut self, vp_3d: Rect2, vp_2d: Rect2) -> (Scene3D, Scene2D) {
        let scene_3d = self.build_scene_3d_for_viewport(vp_3d);
        let scene_2d = self.build_scene_2d_for_viewport(vp_2d);
        (scene_3d, scene_2d)
    }

    fn clamp_selected_island(&mut self) {
        let pat = self.engine.document().pattern.as_ref();
        let count = pat.map_or(0, |p| p.islands.len());
        self.interaction.selected_islands.retain(|&id| id < count);
        if let Some(sel) = self.interaction.selected_island
            && sel >= count
        {
            self.interaction.selected_island =
                self.interaction.selected_islands.iter().next().copied();
        }
        if let Some(p) = pat {
            self.interaction
                .selected_flap_edges
                .retain(|eid| p.cut_edges.contains(eid));
        } else {
            self.interaction.selected_flap_edges.clear();
        }
    }
}

fn paper_preset_for_dims(width_mm: f64, height_mm: f64) -> PaperPreset {
    for preset in [PaperPreset::A4, PaperPreset::A3, PaperPreset::Letter] {
        let (pw, ph) = preset.dimensions_mm();
        if (width_mm - pw).abs() < 0.5 && (height_mm - ph).abs() < 0.5 {
            return preset;
        }
    }
    PaperPreset::Custom
}

